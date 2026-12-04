#!/usr/bin/env python3
"""Sub-Row Weight-Chunk Dropout (1x15 POP15_4, 1x64, 1x128) + Static vs Token Dropout + Transient Timing-Glitch Study!

Directly answers the ASIC hardware pane & Matt's follow-up on `2.1M_Zybo_V3_A4`:
  1. Sub-row weight-chunk clamping (`1x15 POP15_4`, `1x64`, `1x128` partial-sum chunks zeroed INSIDE a row)
     vs. full-row clamping across p = 0.5%, 1%, 2%, 5%, 10%, 20% (N=5 permanent static chip maps).
  2. Static-mask per-chip dropout (`FT_BootClamp`) vs. Standard token-level dropout (`FT_TokenDrop`)
     vs. Sub-row chunk-aware training (`FT_SubRowChunk`) on permanent static silicon faults.
  3. Transient timing-glitch bit-flip noise (high-speed unclamped 4-phase latch waferscale mode:
     TC4 vs Gray4 1-bit flips at p = 1e-4, 3e-4, 1e-3, 3e-3, 1e-2).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from demo_lowv_waferscale_fault_v3 import (
    StaticFaultInjector,
    collect_29_files,
    eval_29_fast_exact_sram,
    get_faultable_layers,
)
from train_v3_canonical import PRESETS_V3, BitLinearA, HashFormerV3, compute_copy_lru


def apply_subrow_chunk_mask_to_model(
    model: HashFormerV3,
    base_state: dict,
    chunk_size: int,
    p_drop: float,
    seed: int,
):
    """Permanently zero independent `1 x chunk_size` weight chunks inside each BitLinearA row!
    Models 1x15 POP15_4 blocks or 1x64 / 1x128 partial-sum chunks clamped to 0 at boot."""
    model.load_state_dict(base_state)
    if p_drop <= 0.0:
        return
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for name, mod in get_faultable_layers(model, include_head=False):
            out_f, in_f = mod.weight.shape
            n_ch = math.ceil(in_f / chunk_size)
            keep_ch = (rng.random((out_f, n_ch)) >= p_drop).astype(np.float32)
            mask = np.repeat(keep_ch, chunk_size, axis=1)[:, :in_f]
            mod.weight.mul_(torch.from_numpy(mask).to(mod.weight.device, dtype=mod.weight.dtype))


class TransientGlitchInjector:
    """Injects random transient 1-bit timing-glitch flips into A4 (INT4 [-7,+7]) quantized outputs
    of faultable BitLinearA layers (supports TC4 two's-complement & Gray4 encodings)."""

    # Gray4 <-> signed [-7, +7] lookup tables (mapped via offset +7 -> 0..14)
    _G4 = torch.tensor([0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8], dtype=torch.int64)
    _IG4 = torch.tensor([0, 1, 3, 2, 7, 6, 4, 5, 15, 14, 12, 13, 8, 9, 11, 10], dtype=torch.int64)

    def __init__(self, layers: list[tuple[str, BitLinearA]]):
        self.layers = layers
        self.handles = []
        self.p_flip = 0.0
        self.encoding = "gray4"  # "tc4" or "gray4"
        for name, mod in layers:
            self.handles.append(mod.register_forward_hook(self._hook))

    def _hook(self, _mod, _inp, out):
        if self.p_flip <= 0.0:
            return out
        # Quantize to INT4 [-7, +7] scale, flip 1 random bit with probability p_flip, dequantize!
        sc = out.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 7.0
        q = torch.clamp(torch.round(out / sc), -7, 7).to(torch.int64)
        flip_mask = (torch.rand_like(out, dtype=torch.float32) < self.p_flip)
        if not flip_mask.any():
            return out
        bit_pos = torch.randint(0, 4, q.shape, device=q.device)
        bit_xor = (1 << bit_pos)
        if self.encoding == "gray4":
            g4 = self._G4.to(q.device)
            ig4 = self._IG4.to(q.device)
            u = (q + 7).clamp(0, 15)
            uf = ig4[(g4[u] ^ bit_xor) & 15]
            qf = (uf - 7).clamp(-7, 7)
        else:
            # 4-bit two's complement
            u = q & 15
            uf = u ^ bit_xor
            qf = torch.where(uf >= 8, uf - 16, uf).clamp(-7, 7)
        # Preserve exact uncorrupted `out` where flip_mask is False; inject 1-bit flip ONLY on glitched lanes!
        q_glitched = qf.to(out.dtype) * sc.to(out.dtype)
        y = torch.where(flip_mask, q_glitched, out)
        return out + (y - out).detach()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def finetune_arm(
    base_state: dict,
    arm_kind: str,
    steps: int,
    lr_max: float,
    corp_mm: np.memmap,
    bs: int = 64,
    L: int = 512,
) -> HashFormerV3:
    """Fine-tune 2.1M_Zybo_V3_A4 under:
      - `token_drop`: standard per-token resampled dropout (NOT static per chip!)
      - `subrow_chunk`: static per-step 1x15 POP15_4 / 1x64 / 1x128 weight-chunk dropout + row dropout!
    """
    t0 = time.perf_counter()
    torch.manual_seed(42); np.random.seed(42)
    cfg = PRESETS_V3["2.1M_Zybo_V3_A4"]
    model = HashFormerV3(**cfg).cuda()
    model.load_state_dict(base_state)
    layers = get_faultable_layers(model, include_head=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    handles = []
    state = {"p_tok": 0.0, "chunk_masks": {}}

    if arm_kind == "token_drop":
        def _mk_tok():
            def _h(_m, _i, out):
                p = state["p_tok"]
                if p <= 0.0:
                    return out
                # Standard per-token resampled dropout (no 1/(1-p) rescale, matching zero-clamped hw)
                m = (torch.rand_like(out, dtype=torch.float32) >= p).to(out.dtype)
                return out * m
            return _h
        for _, mod in layers:
            handles.append(mod.register_forward_hook(_mk_tok()))
    elif arm_kind == "subrow_chunk":
        # Sub-row weight chunk mask applied directly to effective quantized weights during forward via pre-hook!
        def _mk_pre(nm):
            def _pre(mod, inp):
                cm = state["chunk_masks"].get(nm)
                if cm is not None:
                    mod._orig_w_backup = mod.weight.data.clone()
                    mod.weight.data.mul_(cm)
            return _pre
        def _mk_post(nm):
            def _post(mod, _inp, out):
                if hasattr(mod, "_orig_w_backup"):
                    mod.weight.data.copy_(mod._orig_w_backup)
                    del mod._orig_w_backup
                return out
            return _post
        for nm, mod in layers:
            handles.append(mod.register_forward_pre_hook(_mk_pre(nm)))
            handles.append(mod.register_forward_hook(_mk_post(nm)))

    tau_t = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(float(model.key_bits) - 0.4, device="cuda", dtype=torch.float32)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261210 if arm_kind == "token_drop" else 20261211)

    print(f"\n=== FT [{arm_kind}] on 2.1M_Zybo_V3_A4 | {steps} steps (bs={bs}, L={L}, lr={lr_max}) ===", flush=True)
    model.train()
    ema = None
    warmup = min(300, max(1, steps // 15))
    for step in range(1, steps + 1):
        cur_lr = (lr_max * step / warmup) if step <= warmup else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        tau_t.fill_(0.35 - 0.15 * (step / steps))

        b_sel = rng.integers(0, n_blks, size=bs)
        offs = rng.integers(0, 4096 - L + 1, size=bs)
        offs[: bs // 2] = 0
        raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
        xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
        xt = torch.from_numpy(xin).cuda(non_blocking=True)
        yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
        c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)

        if arm_kind == "token_drop":
            state["p_tok"] = 0.0 if rng.random() < 0.20 else float(rng.uniform(0.01, 0.15))
        elif arm_kind == "subrow_chunk":
            state["chunk_masks"].clear()
            r = rng.random()
            if r >= 0.20:
                # 20% clean, 35% 1x15 POP15_4 chunks, 25% 1x64/1x128 chunks, 20% full-row!
                if r < 0.55:
                    csz, p = 15, float(rng.uniform(0.01, 0.20))
                elif r < 0.80:
                    csz, p = (64 if rng.random() < 0.5 else 128), float(rng.uniform(0.01, 0.16))
                else:
                    csz, p = 99999, float(rng.uniform(0.005, 0.12))
                for nm, mod in layers:
                    out_f, in_f = mod.weight.shape
                    c_eff = min(csz, in_f)
                    n_ch = math.ceil(in_f / c_eff)
                    keep_ch = (rng.random((out_f, n_ch)) >= p).astype(np.float32)
                    m = np.repeat(keep_ch, c_eff, axis=1)[:, :in_f]
                    state["chunk_masks"][nm] = torch.from_numpy(m).to(mod.weight.device, dtype=mod.weight.dtype)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _ = model(xt, tau=tau_t, null_thresh=nl_t, hard_select=True, exact_sram=False, copy_precomp=c_pre)
            ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
            loss = ce + 0.05 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_s = ce.item() / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % max(1, steps // 6) == 0 or step == steps:
            el = time.perf_counter() - t0; sps = step / max(1e-3, el)
            print(f"  [FT:{arm_kind:12s}] {step:5d}/{steps} | ema={ema:.4f} | {sps:.2f} step/s | ETA {(steps-step)/max(1e-3,sps)/60:.1f}m", flush=True)

    for h in handles:
        h.remove()
    return model


def eval_subrow_and_glitches(label: str, state_dict: dict, suites: dict, n_maps: int = 5, n_blocks: int = 8) -> dict:
    cfg = PRESETS_V3["2.1M_Zybo_V3_A4"]
    model = HashFormerV3(**cfg).cuda()
    model.load_state_dict(state_dict)
    clean_r = eval_29_fast_exact_sram(model, suites, n_blocks=n_blocks)
    clean_bpb = clean_r["avg3"]
    print(f"\n--- Sub-Row Chunk & Glitch Eval [{label}] (clean avg3={clean_bpb:.4f}) ---", flush=True)

    res = {"clean_avg3": clean_bpb, "subrow_chunks": {}, "full_row_clamp": {}, "tile32_clamp": {}, "transient_glitch": {}}

    # 1. Sub-row weight chunks: 1x15 (POP15_4), 1x64, 1x128
    for csz, cname in ((15, "chunk_1x15_POP15"), (64, "chunk_1x64"), (128, "chunk_1x128")):
        res["subrow_chunks"][cname] = {}
        for p in (0.005, 0.02, 0.05, 0.10, 0.20):
            vals = []
            for mi in range(n_maps):
                apply_subrow_chunk_mask_to_model(model, state_dict, csz, p, seed=30000 + csz * 100 + mi * 37)
                vals.append(eval_29_fast_exact_sram(model, suites, n_blocks=n_blocks)["avg3"])
            m_v, s_v, w_v = round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4), round(float(np.max(vals)), 4)
            res["subrow_chunks"][cname][f"{p*100:.1f}%"] = {"mean": m_v, "std": s_v, "worst": w_v, "delta": round(m_v - clean_bpb, 4)}
            print(f"  [{label:14s}] {cname:17s} p={p*100:4.1f}%: avg3={m_v:.4f} ±{s_v:.4f} (worst={w_v:.4f}, Δ={m_v-clean_bpb:+.4f})", flush=True)

    # Restore clean weights
    model.load_state_dict(state_dict)

    # 2. Full-row & 32-row tile clamp (for direct head-to-head vs sub-row & FT_TokenDrop!)
    inj = StaticFaultInjector(get_faultable_layers(model, include_head=False))
    for p in (0.005, 0.02, 0.05, 0.10, 0.20):
        vals = []
        for mi in range(n_maps):
            inj.set_eval_map("row_clamp", p, seed=40000 + int(p * 1000) + mi * 37)
            vals.append(eval_29_fast_exact_sram(model, suites, n_blocks=n_blocks)["avg3"])
        m_v, s_v, w_v = round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4), round(float(np.max(vals)), 4)
        res["full_row_clamp"][f"{p*100:.1f}%"] = {"mean": m_v, "std": s_v, "worst": w_v, "delta": round(m_v - clean_bpb, 4)}
        print(f"  [{label:14s}] {'full_row':17s} p={p*100:4.1f}%: avg3={m_v:.4f} ±{s_v:.4f} (worst={w_v:.4f}, Δ={m_v-clean_bpb:+.4f})", flush=True)
    for k in (1, 2, 4, 8):
        vals = []
        for mi in range(n_maps):
            inj.set_eval_map("tile32_clamp", k, seed=50000 + k * 100 + mi * 37)
            vals.append(eval_29_fast_exact_sram(model, suites, n_blocks=n_blocks)["avg3"])
        m_v, w_v = round(float(np.mean(vals)), 4), round(float(np.max(vals)), 4)
        res["tile32_clamp"][f"tile32_{k}"] = {"mean": m_v, "worst": w_v, "delta": round(m_v - clean_bpb, 4)}
    inj.remove()

    # 3. Transient timing-glitch 1-bit flips (Gray4 vs TC4)
    ginj = TransientGlitchInjector(get_faultable_layers(model, include_head=False))
    for enc in ("gray4", "tc4"):
        ginj.encoding = enc
        res["transient_glitch"][enc] = {}
        for pf in (1e-4, 1e-3, 3e-3, 1e-2):
            ginj.p_flip = pf
            torch.manual_seed(12345)
            v = eval_29_fast_exact_sram(model, suites, n_blocks=n_blocks)["avg3"]
            res["transient_glitch"][enc][f"{pf:.0e}"] = {"avg3": v, "delta": round(v - clean_bpb, 4)}
            print(f"  [{label:14s}] glitch_{enc:5s} p={pf:.0e}: avg3={v:.4f} (Δ={v-clean_bpb:+.4f})", flush=True)
    ginj.remove()

    del model
    gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default=str(RESULTS_DIR / "HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt"))
    ap.add_argument("--bootclamp_ckpt", default=str(RESULTS_DIR / "HashFormerV3_2.1M_Zybo_A4_FaultAware_BootClamp.pt"))
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--steps_ft", type=int, default=6000)
    ap.add_argument("--n_maps", type=int, default=5)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "subrow_chunks_and_mechanisms_2.1M_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    suites = collect_29_files()
    corp_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    sd_raw = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_state = sd_raw["model"] if isinstance(sd_raw, dict) and "model" in sd_raw else sd_raw

    out_all = {"model": "2.1M_Zybo_V3_A4", "n_maps": args.n_maps, "arms": {}}
    out_path = Path(args.out_json)

    # 1. Baseline zero-shot
    out_all["arms"]["Baseline_ZeroShot"] = eval_subrow_and_glitches("Baseline", base_state, suites, args.n_maps)
    out_path.write_text(json.dumps(out_all, indent=2))

    # 2. FT_BootClamp (if already produced by demo_lowv_waferscale_fault_v3.py!)
    bc_path = Path(args.bootclamp_ckpt)
    if bc_path.exists():
        bc_raw = torch.load(bc_path, map_location="cpu", weights_only=False)
        bc_state = bc_raw["model"] if isinstance(bc_raw, dict) and "model" in bc_raw else bc_raw
        out_all["arms"]["FT_BootClamp_Static"] = eval_subrow_and_glitches("FT_BootClamp", bc_state, suites, args.n_maps)
        out_path.write_text(json.dumps(out_all, indent=2))

    # 3. Standard Token-Level Dropout FT (direct comparison vs Static-Mask FT_BootClamp!)
    m_tok = finetune_arm(base_state, "token_drop", steps=args.steps_ft, lr_max=6.0e-4, corp_mm=corp_mm)
    tok_state = {k: v.cpu() for k, v in m_tok.state_dict().items()}
    del m_tok; gc.collect(); torch.cuda.empty_cache()
    out_all["arms"]["FT_TokenDropout"] = eval_subrow_and_glitches("FT_TokenDrop", tok_state, suites, args.n_maps)
    out_path.write_text(json.dumps(out_all, indent=2))

    # 4. Sub-Row Weight-Chunk Fault-Aware FT (1x15 POP15_4 + 1x64 + 1x128 + full-row!)
    m_sr = finetune_arm(base_state, "subrow_chunk", steps=args.steps_ft, lr_max=6.0e-4, corp_mm=corp_mm)
    sr_state = {k: v.cpu() for k, v in m_sr.state_dict().items()}
    torch.save({"model": sr_state, "cfg": PRESETS_V3["2.1M_Zybo_V3_A4"]}, RESULTS_DIR / "HashFormerV3_2.1M_Zybo_A4_FaultAware_SubRowChunk.pt")
    del m_sr; gc.collect(); torch.cuda.empty_cache()
    out_all["arms"]["FT_SubRowChunk"] = eval_subrow_and_glitches("FT_SubRowChunk", sr_state, suites, args.n_maps)
    out_path.write_text(json.dumps(out_all, indent=2))

    print(f"\n=== SUB-ROW CHUNKS & MECHANISMS STUDY COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
