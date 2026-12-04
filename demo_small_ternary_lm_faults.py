#!/usr/bin/env python3
"""Small Ternary (W1.58 x A4 + ReLU^2 + SubLN) Transformer LM Fault-Tolerance Demo for Waferscale LLMs!

Trains a compact 4-layer BitNet-style ternary Transformer LM (`d=384, n_layers=4, n_heads=6, d_ff=1536`,
~11M ternary weights + GPT-2 vocab=50304) on local `data/_tok_gpt2_fineweb_tr_200mb.uint16.bin` and
evaluates WikiText validation Perplexity (`data/_tok_gpt2_wiki_val_8mb.uint16.bin`) under:
  1. Sub-row weight-chunk clamping: `1x15 POP15_4`, `1x64`, `1x128` (p = 0.5%, 2%, 5%, 10%, 20%)
  2. Full-row static clamping (p = 0.5%, 2%, 5%, 10%, 20%)
  3. Waferscale 32-row tile clamping (1, 2, 4, 8 tiles) & contiguous power-island knockout (1%, 2%, 5%)
  4. Unclamped stuck-at-rail spikes (p = 0.5%, 2%, 5%)
  5. Transient 4-phase latch timing-glitch 1-bit flips (Gray4 vs TC4 at p = 1e-4, 1e-3, 3e-3, 1e-2)
Compares Clean-Trained Baseline vs. Static-Mask Fault-Aware Trained (same compute budget)!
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
from ema_hashformer_test import RMSNorm
from train_v3_canonical import BitLinearA


class TernaryLMBlock(nn.Module):
    def __init__(self, d_model: int = 384, n_heads: int = 6, d_ff: int = 1536):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = BitLinearA(d_model, 3 * d_model, act_bits=4)
        self.n_attn_sub = RMSNorm(d_model)
        self.o_proj = BitLinearA(d_model, d_model, act_bits=4)
        self.n2 = RMSNorm(d_model)
        self.w1 = BitLinearA(d_model, d_ff, act_bits=4)
        self.n_ff_sub = RMSNorm(d_ff)
        self.w2 = BitLinearA(d_ff, d_model, act_bits=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ao = ao.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.o_proj(self.n_attn_sub(ao))
        u = self.n_ff_sub(F.relu(self.w1(self.n2(x))).square())
        x = x + self.w2(u)
        return x


class SmallTernaryLM(nn.Module):
    def __init__(self, vocab: int = 50304, d_model: int = 384, n_layers: int = 4, n_heads: int = 6, d_ff: int = 1536, max_len: int = 512):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([TernaryLMBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.lm_head.weight = self.emb.weight  # tied embeddings

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, L = idx.shape
        pos = torch.arange(L, device=idx.device).unsqueeze(0)
        x = self.emb(idx) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))

    def faultable_layers(self) -> list[tuple[str, BitLinearA]]:
        return [(n, m) for n, m in self.named_modules() if isinstance(m, BitLinearA)]


@torch.inference_mode()
def eval_val_ppl(model: SmallTernaryLM, val_tokens: np.ndarray, seq_len: int = 512, n_seqs: int = 64) -> float:
    model.eval()
    tot_loss = 0.0
    n_tot = 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n_seqs, 16):
            bs = min(16, n_seqs - i)
            seqs = np.stack([val_tokens[(i + k) * seq_len : (i + k + 1) * seq_len + 1] for k in range(bs)], axis=0).astype(np.int64)
            xt = torch.from_numpy(seqs[:, :-1]).cuda()
            yt = torch.from_numpy(seqs[:, 1:]).cuda()
            logits = model(xt)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yt.reshape(-1)).item()
            tot_loss += loss * bs
            n_tot += bs
    return round(math.exp(tot_loss / max(1, n_tot)), 3)


def apply_static_weight_mask(model: SmallTernaryLM, base_sd: dict, kind: str, sev: float, seed: int):
    model.load_state_dict(base_sd)
    if kind == "clean" or sev <= 0:
        return
    rng = np.random.default_rng(seed)
    layers = model.faultable_layers()
    with torch.no_grad():
        if kind.startswith("chunk_"):
            csz = int(kind.split("_")[1])
            for _, mod in layers:
                of, inf = mod.weight.shape
                c_eff = min(csz, inf)
                n_ch = math.ceil(inf / c_eff)
                keep = (rng.random((of, n_ch)) >= sev).astype(np.float32)
                m = np.repeat(keep, c_eff, axis=1)[:, :inf]
                mod.weight.mul_(torch.from_numpy(m).to(mod.weight.device, dtype=mod.weight.dtype))
        elif kind == "full_row":
            for _, mod in layers:
                of = mod.out_features
                keep = (rng.random((of, 1)) >= sev).astype(np.float32)
                mod.weight.mul_(torch.from_numpy(keep).to(mod.weight.device, dtype=mod.weight.dtype))
        elif kind == "tile32":
            all_t = []
            for nm, mod in layers:
                for ti in range(max(1, mod.out_features // 32)):
                    all_t.append((mod, ti * 32, min(mod.out_features, (ti + 1) * 32)))
            k = min(int(round(sev)), len(all_t))
            for idx in rng.choice(len(all_t), size=k, replace=False):
                mod, r0, r1 = all_t[idx]
                mod.weight[r0:r1].zero_()
        elif kind == "island":
            tot_r = sum(m.out_features for _, m in layers)
            rem = max(32, int(round(tot_r * sev)))
            for li in rng.permutation(len(layers)):
                if rem <= 0: break
                _, mod = layers[li]
                span = min(rem, max(32, mod.out_features // 4))
                r0 = int(rng.integers(0, max(1, mod.out_features - span + 1)))
                mod.weight[r0 : r0 + span].zero_()
                rem -= span


def eval_lm_fault_suite(label: str, base_sd: dict, val_toks: np.ndarray, n_maps: int = 5) -> dict:
    model = SmallTernaryLM().cuda()
    model.load_state_dict(base_sd)
    clean_ppl = eval_val_ppl(model, val_toks)
    print(f"\n--- Small Ternary LM Fault Sweep [{label}] (clean WikiText PPL = {clean_ppl:.3f}) ---", flush=True)
    res = {"clean_ppl": clean_ppl, "points": {}}

    tests = [
        ("chunk_15", 0.005, "chunk_1x15_0.5%"),
        ("chunk_15", 0.02, "chunk_1x15_2%"),
        ("chunk_15", 0.05, "chunk_1x15_5%"),
        ("chunk_15", 0.10, "chunk_1x15_10%"),
        ("chunk_15", 0.20, "chunk_1x15_20%"),
        ("chunk_64", 0.02, "chunk_1x64_2%"),
        ("chunk_64", 0.05, "chunk_1x64_5%"),
        ("chunk_64", 0.10, "chunk_1x64_10%"),
        ("chunk_128", 0.02, "chunk_1x128_2%"),
        ("chunk_128", 0.05, "chunk_1x128_5%"),
        ("chunk_128", 0.10, "chunk_1x128_10%"),
        ("full_row", 0.005, "row_0.5%"),
        ("full_row", 0.02, "row_2%"),
        ("full_row", 0.05, "row_5%"),
        ("full_row", 0.10, "row_10%"),
        ("full_row", 0.20, "row_20%"),
        ("tile32", 1, "tile32_1"),
        ("tile32", 4, "tile32_4"),
        ("tile32", 8, "tile32_8"),
        ("island", 0.01, "island_1%"),
        ("island", 0.02, "island_2%"),
        ("island", 0.05, "island_5%"),
    ]
    for kind, sev, pname in tests:
        ppls = []
        for mi in range(n_maps):
            apply_static_weight_mask(model, base_sd, kind, sev, seed=70000 + abs(hash(pname)) % 1000 + mi * 41)
            ppls.append(eval_val_ppl(model, val_toks))
        m_p, w_p = round(float(np.mean(ppls)), 3), round(float(np.max(ppls)), 3)
        pct = round(100.0 * (m_p - clean_ppl) / clean_ppl, 2)
        res["points"][pname] = {"mean_ppl": m_p, "worst_ppl": w_p, "pct_increase": pct}
        print(f"  [{label:14s}] {pname:17s}: PPL={m_p:7.3f} (worst={w_p:7.3f}, {pct:+6.2f}%)", flush=True)

    # Also test unclamped stuck-at-rail (0.5%, 2%, 5%) & transient timing glitches (Gray4 / TC4)
    model.load_state_dict(base_sd)
    from demo_lowv_waferscale_fault_v3 import StaticFaultInjector
    from demo_subrow_chunks_and_mechanisms import TransientGlitchInjector

    inj = StaticFaultInjector(model.faultable_layers())
    for p in (0.005, 0.02, 0.05):
        ppls = []
        for mi in range(n_maps):
            inj.set_eval_map("unclamped_row", p, seed=80000 + int(p * 1000) + mi * 41)
            ppls.append(eval_val_ppl(model, val_toks))
        m_p, w_p = round(float(np.mean(ppls)), 3), round(float(np.max(ppls)), 3)
        pct = round(100.0 * (m_p - clean_ppl) / clean_ppl, 2)
        res["points"][f"unclamped_{p*100:.1f}%"] = {"mean_ppl": m_p, "worst_ppl": w_p, "pct_increase": pct}
        print(f"  [{label:14s}] unclamped_{p*100:4.1f}%  : PPL={m_p:7.3f} (worst={w_p:7.3f}, {pct:+6.2f}%)", flush=True)
    inj.remove()

    ginj = TransientGlitchInjector(model.faultable_layers())
    for enc in ("gray4", "tc4"):
        ginj.encoding = enc
        for pf in (1e-4, 1e-3, 3e-3, 1e-2):
            ginj.p_flip = pf
            torch.manual_seed(42)
            v = eval_val_ppl(model, val_toks)
            pct = round(100.0 * (v - clean_ppl) / clean_ppl, 2)
            res["points"][f"glitch_{enc}_{pf:.0e}"] = {"mean_ppl": v, "pct_increase": pct}
            print(f"  [{label:14s}] glitch_{enc:5s}_{pf:.0e}: PPL={v:7.3f} ({pct:+6.2f}%)", flush=True)
    ginj.remove()

    del model; gc.collect(); torch.cuda.empty_cache()
    return res


def train_lm(tr_toks: np.ndarray, steps: int = 4000, fault_aware: bool = False, init_sd: dict | None = None, lr_max: float = 1.5e-3) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(42); np.random.seed(42)
    model = SmallTernaryLM().cuda()
    if init_sd is not None:
        model.load_state_dict(init_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    layers = model.faultable_layers()
    handles = []
    cmasks = {}
    if fault_aware:
        def _mk_pre(nm):
            def _pre(mod, inp):
                cm = cmasks.get(nm)
                if cm is not None:
                    mod._wb = mod.weight.data.clone()
                    mod.weight.data.mul_(cm)
            return _pre
        def _mk_post(nm):
            def _post(mod, _inp, out):
                if hasattr(mod, "_wb"):
                    mod.weight.data.copy_(mod._wb)
                    del mod._wb
                return out
            return _post
        for nm, mod in layers:
            handles.append(mod.register_forward_pre_hook(_mk_pre(nm)))
            handles.append(mod.register_forward_hook(_mk_post(nm)))

    bs, L = 16, 512
    n_tok = len(tr_toks) - L - 2
    rng = np.random.default_rng(20261212 if not fault_aware else 20261213)
    tag = "LM_FaultAware" if fault_aware else "LM_CleanBase"
    print(f"\n=== Training {tag} (d=384, 4L, W1.58xA4+ReLU^2) | {steps} steps (bs={bs}, L={L}) ===", flush=True)

    model.train()
    ema = None
    warmup = min(250, max(1, steps // 15))
    for step in range(1, steps + 1):
        cur_lr = (lr_max * step / warmup) if step <= warmup else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups: pg["lr"] = cur_lr

        offs = rng.integers(0, n_tok, size=bs)
        seqs = np.stack([tr_toks[o : o + L + 1] for o in offs], axis=0).astype(np.int64)
        xt = torch.from_numpy(seqs[:, :-1]).cuda(non_blocking=True)
        yt = torch.from_numpy(seqs[:, 1:]).cuda(non_blocking=True)

        if fault_aware:
            cmasks.clear()
            r = rng.random()
            if r >= 0.20:
                if r < 0.50:
                    csz, p = 15, float(rng.uniform(0.01, 0.20))
                elif r < 0.75:
                    csz, p = (64 if rng.random() < 0.5 else 128), float(rng.uniform(0.01, 0.16))
                else:
                    csz, p = 99999, float(rng.uniform(0.005, 0.12))
                for nm, mod in layers:
                    of, inf = mod.weight.shape
                    c_eff = min(csz, inf)
                    n_ch = math.ceil(inf / c_eff)
                    keep = (rng.random((of, n_ch)) >= p).astype(np.float32)
                    m = np.repeat(keep, c_eff, axis=1)[:, :inf]
                    cmasks[nm] = torch.from_numpy(m).to(mod.weight.device, dtype=mod.weight.dtype)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xt)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = loss.item()
        ema = lv if ema is None else 0.96 * ema + 0.04 * lv
        if step % max(1, steps // 6) == 0 or step == steps:
            el = time.perf_counter() - t0; sps = step / max(1e-3, el)
            print(f"  [{tag:13s}] {step:5d}/{steps} | loss={ema:.3f} (ppl={math.exp(min(20,ema)):.1f}) | {sps:.1f} step/s | ETA {(steps-step)/max(1e-3,sps)/60:.1f}m", flush=True)

    for h in handles: h.remove()
    sd = {k: v.cpu() for k, v in model.state_dict().items()}
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps_base", type=int, default=3500)
    ap.add_argument("--steps_ft", type=int, default=2000)
    ap.add_argument("--n_maps", type=int, default=5)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "small_ternary_lm_fault_demo_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    tr_toks = np.memmap(DATA_DIR / "_tok_gpt2_fineweb_tr_200mb.uint16.bin", dtype=np.uint16, mode="r")
    val_toks = np.memmap(DATA_DIR / "_tok_gpt2_wiki_val_8mb.uint16.bin", dtype=np.uint16, mode="r")
    out_path = Path(args.out_json)

    sd_base = train_lm(tr_toks, steps=args.steps_base, fault_aware=False, lr_max=1.8e-3)
    res_base = eval_lm_fault_suite("LM_Baseline", sd_base, val_toks, n_maps=args.n_maps)
    out = {"model": "SmallTernaryLM (d=384, 4L, W1.58xA4+ReLU^2)", "gpu": torch.cuda.get_device_name(0), "arms": {"Baseline": res_base}}
    out_path.write_text(json.dumps(out, indent=2))

    sd_ft = train_lm(tr_toks, steps=args.steps_ft, fault_aware=True, init_sd=sd_base, lr_max=6.0e-4)
    res_ft = eval_lm_fault_suite("LM_FaultAware", sd_ft, val_toks, n_maps=args.n_maps)
    out["arms"]["FaultAware_SubRow_Row"] = res_ft
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== SMALL TERNARY LM FAULT DEMO COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
