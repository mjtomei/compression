#!/usr/bin/env python3
"""Strict Dense (E=1) vs. Block-Routed Power-Gated MoE (E=16-64 Separate PG_HDR Experts) Showdown!

Requested by `compression-fc` (%430) & Matt: trains matched DENSE (E=1) baselines on the EXACT same
corpus (`_corpus_v2_real_2.5gb.bin`), step budget (1000-1200 MB), and hardware co-design tricks
(`sp65` + `Chunk32` Group-L1 ReLU^2 + `ShiftNorm`/po2-rescale) across:
  - D1: Dense WG 96x192 2Hop (exact iso-active-MACs to U2v2 E=32)
  - D2: Dense WG 256x640 2Hop (iso-bpb bracket vs U2v2 / U5v2)
  - D3: Dense HFV3-Mini 1L d=162 ff=768 (exact iso-active-MACs to H4v2 E=16)
  - D4: Dense HFV3-Mini 1L d=162 ShiftOnly (exact iso-active-MACs to H4v2_ShiftOnly E=16)
  - D5: Dense HFV3 1L d=384 ff=1536 (~2.1M active/total params, sp65+C32 — 2M Dense scale!)
  - D6: Dense HFV3 1L d=384 ff=1536 ShiftOnly (~2.1M Dense with ShiftOnly — 100% fair to Dense!)

Evaluates every Dense model on all 29 official real files (Bit-Exact 4KB AC + 512B/128B) and builds
a unified Iso-BPB Dense-vs-MoE Signoff Energy Table (7nm 0.40V LAGS + PG_HDR + 1.05-1.15x top-level
PG/routing overhead on separate E experts, plus 3nm est pJ/bit!).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from hbm_moe_models import (
    HashFormerV3MiniMoE,
    WireGatherMoE,
    collect_29_files,
    set_weight_sparsity,
)
from train_moe_v2_signoff_suite import eval_29_suites
from train_v3_canonical import compute_copy_lru


DENSE_ARMS = [
    {
        "tag": "D1_Dense_WG_96x192_2Hop_sp65_C32",
        "bracket": "IsoActive_U2v2",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=12, hidden_dims=(192, 192), n_experts=1, head_type="nibble", shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.015,
        "train_mb": 1000.0,
        "lr": 3.2e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "D2_Dense_WG_256x640_2Hop_sp65_C32",
        "bracket": "IsoBPB_U2v2",
        "family": "wg",
        "cfg": dict(n_taps=16, d_nb=16, hidden_dims=(640, 448), n_experts=1, head_type="full256", shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.015,
        "train_mb": 1000.0,
        "lr": 2.4e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "D3_Dense_HFV3_1L_d162_sp65_C32",
        "bracket": "IsoActive_H4v2",
        "family": "hf_mini",
        "cfg": dict(d_model=162, n_heads=8, d_ff=768, n_experts=1, key_bits=9, val_bits=16, use_stride_lut=True, shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "train_mb": 1200.0,
        "lr": 2.4e-3,
        "bs": 32,
        "ga": 2,
    },
    {
        "tag": "D4_Dense_HFV3_1L_d162_ShiftOnly_sp65",
        "bracket": "IsoActive_H4v2_ShiftOnly",
        "family": "hf_mini",
        "cfg": dict(d_model=162, n_heads=8, d_ff=768, n_experts=1, key_bits=9, val_bits=16, use_stride_lut=True, shift_only=True),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "train_mb": 1200.0,
        "lr": 2.4e-3,
        "bs": 32,
        "ga": 2,
    },
    {
        "tag": "D5_Dense_HFV3_1L_d384_2M_sp65_C32",
        "bracket": "Dense_2M_IsoBPB_H4v2",
        "family": "hf_mini",
        "cfg": dict(d_model=384, n_heads=8, d_ff=1536, n_experts=1, key_bits=9, val_bits=16, use_stride_lut=True, shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "train_mb": 1200.0,
        "lr": 2.0e-3,
        "bs": 32,
        "ga": 2,
    },
    {
        "tag": "D6_Dense_HFV3_1L_d384_2M_ShiftOnly_sp65",
        "bracket": "Dense_2M_ShiftOnly",
        "family": "hf_mini",
        "cfg": dict(d_model=384, n_heads=8, d_ff=1536, n_experts=1, key_bits=9, val_bits=16, use_stride_lut=True, shift_only=True),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "train_mb": 1200.0,
        "lr": 2.0e-3,
        "bs": 32,
        "ga": 2,
    },
]


def train_dense_arm(arm: dict, corp_mm: np.memmap, suites: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path, steps_override: int | None = None) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    cfg = arm["cfg"]
    fam = arm["family"]
    bs, ga, L = arm["bs"], arm["ga"], 512
    total_steps = steps_override if steps_override else int(round((arm["train_mb"] * 1e6) / (bs * ga * L)))
    lr_max = arm["lr"]
    target_sp = float(arm["target_sp"])
    c32_lam = float(arm["c32_lambda"])

    torch.manual_seed(42); np.random.seed(42)
    model = (WireGatherMoE(**cfg) if fam == "wg" else HashFormerV3MiniMoE(**cfg)).cuda()
    set_weight_sparsity(model, target_sp)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    is_hf = (fam == "hf_mini")
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    soft_steps = int(total_steps * 0.60) if is_hf else 0

    fn_soft = fn_hard = fn_wg = None
    if use_compile:
        if is_hf:
            class _HFWrap(torch.nn.Module):
                def __init__(self, m, hs): super().__init__(); self.m = m; self.hs = hs
                def forward(self, x, cp, tau, nl, temp):
                    preds, aux, st = self.m(x, copy_precomp=cp, tau=tau, null_thresh=nl, hard_select=self.hs, temp=temp, update_bias=False)
                    return preds, aux, st["chunk32_l1"]
            fn_soft = torch.compile(_HFWrap(model, False))
            fn_hard = torch.compile(_HFWrap(model, True))
        else:
            class _WGWrap(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x, y, cp, temp):
                    preds, aux, st = self.m(x, y, copy_precomp=cp, temp=temp, update_bias=False)
                    return preds, aux, st["chunk32_l1"]
            fn_wg = torch.compile(_WGWrap(model))

    tau_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261216 + abs(hash(tag)) % 100000)

    print(
        f"\n=== [DENSE-E1:{tag}] bracket={arm['bracket']} | sp={target_sp:.2f} shift={cfg.get('shift_only', False)} | "
        f"{total_steps} steps ({total_steps*bs*ga*L/1e6:.0f} MB, bs={bs}, ga={ga}) ===",
        flush=True,
    )

    model.train()
    ema = None
    warmup = min(500, max(1, total_steps // 20))
    for step in range(1, total_steps + 1):
        cur_lr = (lr_max * step / warmup) if step <= warmup else lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
        for pg in opt.param_groups: pg["lr"] = cur_lr
        if is_hf:
            if step <= soft_steps:
                tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps))); hs_i = 0
            else:
                tau_t.fill_(0.45 - 0.25 * ((step - soft_steps) / max(1, total_steps - soft_steps))); hs_i = 1
        c32_w = c32_lam * min(1.0, max(0.0, (step - warmup) / max(1, total_steps * 0.25)))

        opt.zero_grad(set_to_none=True)
        sl = sc32 = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=model.copy_key_bits, copy_ways=model.copy_ways)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_hf:
                    if use_compile:
                        preds, aux, c32_l1 = (fn_soft if hs_i == 0 else fn_hard)(xt, c_pre, tau_t, nl_t, temp_t)
                    else:
                        preds, aux, st = model(xt, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t, hard_select=(hs_i == 1), temp=temp_t, update_bias=False)
                        c32_l1 = st["chunk32_l1"]
                    ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                else:
                    if use_compile:
                        preds, aux, c32_l1 = fn_wg(xt, yt, c_pre, temp_t)
                    else:
                        preds, aux, st = model(xt, yt, copy_precomp=c_pre, temp=temp_t, update_bias=False)
                        c32_l1 = st["chunk32_l1"]
                    if is_nib:
                        ce = (
                            F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                            + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                        )
                    else:
                        ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.015 * aux + c32_w * c32_l1) / ga
            loss.backward()
            sl += ce.item() / ga; sc32 += c32_l1.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % max(1, total_steps // 10) == 0 or step == total_steps:
            el = time.perf_counter() - t0; sps = step / max(1e-3, el)
            print(f"  [{tag:38s}] {step:6d}/{total_steps} | ema={ema:.4f} c32={sc32:.2f} | {sps:.1f} step/s | ETA {(total_steps-step)/max(1e-3,sps)/60:.1f}m", flush=True)

    if use_compile:
        del fn_soft, fn_hard, fn_wg
        torch._dynamo.reset()
    gc.collect(); torch.cuda.empty_cache()

    ev = eval_29_suites(model, suites)
    hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])
    torch.save({"model": model.state_dict(), "arm": arm, "hw": hw}, ckpt_dir / f"{tag}.pt")
    model.export_expert0_w158_npz(npz_dir / f"{tag}_sp65.npz")

    ac = ev["ac_4kb_16blk"]
    el_tot = round(time.perf_counter() - t0, 1)
    print(
        f"==> [{tag}] 4KB AC: Sil={ac['Silesia-12']['mean_bpb']:.4f} Mod={ac['Modern-7']['mean_bpb']:.4f} Orig={ac['Orig-10']['mean_bpb']:.4f} | "
        f"avg3={ac['avg3']:.4f} ({8/ac['avg3']:.2f}x) | 512B={ev['sub_512b']['avg3']:.4f} 128B={ev['sub_128b']['avg3']:.4f}\n"
        f"    Signoff (7nm 0.40V LAGS): Read={hw['signoff_7nm_read_nj_b']:.3f} nJ/B (Leak={hw['signoff_7nm_leak_nj_b']:.3f}) | "
        f"3nm={hw['signoff_3nm_est_pj_bit']:.2f} pJ/b | Die={hw['signoff_7nm_die_mm2']:.2f} mm2 | "
        f"w_z={hw['w_zero_pct']} act_z={hw['act_zero_pct']} c32_z={hw['chunk32_zero_pct']} | {el_tot:.0f}s",
        flush=True,
    )

    row = {
        "tag": tag, "bracket": arm["bracket"], "family": fam, "cfg": cfg,
        "target_sp": target_sp, "c32_lambda": c32_lam,
        "steps": total_steps, "train_mb": round(total_steps * bs * ga * L / 1e6, 1),
        "hw": hw, "eval": ev, "elapsed_s": el_tot,
    }
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_2.5gb.bin"))
    ap.add_argument("--arms", default=",".join(a["tag"] for a in DENSE_ARMS))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps_override", type=int, default=None)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "dense_vs_moe_v2_showdown_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    corpus_p = Path(args.corpus)
    if not corpus_p.exists():
        corpus_p = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corpus_p, dtype=np.uint8, mode="r")
    suites = collect_29_files()
    ckpt_dir = RESULTS_DIR / "hbm_moe_v2"
    npz_dir = RESULTS_DIR / "hbm_moe_v2_npz"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json)

    results = json.loads(out_json.read_text()).get("results", []) if out_json.exists() else []
    done = {r["tag"] for r in results}
    wanted = {t.strip() for t in args.arms.split(",") if t.strip()}
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | corpus={corpus_p.name} | compile={args.compile} | already_done={sorted(done)}", flush=True)

    for arm in DENSE_ARMS:
        if arm["tag"] not in wanted or arm["tag"] in done:
            continue
        row = train_dense_arm(arm, corp_mm, suites, args.compile, ckpt_dir, npz_dir, args.steps_override)
        results.append(row)
        out_json.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
        print(f"Saved incremental Dense E=1 showdown ({len(results)}/{len(DENSE_ARMS)}) -> {out_json}", flush=True)

    print("\n=== ALL 6 DENSE (E=1) SHOWDOWN BASELINES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
