#!/usr/bin/env python3
"""Stage-1-Matching FT_BootClamp Final-40% Fault-Training Phase for All 10 Fold-0 Held-Out Checkpoints.

Resumes from existing `ft_bootclamp=False` Fold-0 checkpoints (`results/e1_fold0_ckpts/F0_{cpu,gpu}_{tag}.pt`,
kept 100% untouched!) and runs the exact Stage-1-matching final-40% `FT_BootClamp` fault-training phase
(row_p_max=0.055, tile32_prob=spec['ft_tile32_prob'], clean_prob=0.20, include_head=False, cosine LR
continuation from t_frac=0.60 -> 1.00, hard_select=True for HFV3) strictly on the Fold-0 TRAIN split
(ZERO held-out workload leakage!).

Saves all 10 fault-trained checkpoints into `results/e1_fold0_ckpts_ft/F0_{cpu,gpu}_{tag}_ft.pt`.
"""
import argparse
import gc
import json
import math
import sys
import time
import types
from pathlib import Path

for _mod in ("lz4", "lz4.block", "zstandard"):
    try:
        __import__(_mod)
    except ImportError:
        _m = types.ModuleType(_mod)
        if _mod == "zstandard":
            _m.ZstdCompressionDict = object
        sys.modules[_mod] = _m

import numpy as np
import torch
import torch.nn.functional as F

from build_hbm_real_mem_pages import WORKLOADS as CPU_WORKLOADS
from hbm_moe_models import set_ft_bootclamp_eval, set_ft_bootclamp_train, set_weight_sparsity
from train_hbm_phy_7nm_gpu_pareto import (
    GPU_STRATIFIED_5_FOLDS,
    load_gpu_manifest,
    load_gpu_train_pool,
)
from train_hbm_phy_7nm_memtrace_pareto import (
    MODELS_SPEC,
    SPEC_BY_TAG,
    STRATIFIED_5_FOLDS as CPU_STRATIFIED_5_FOLDS,
    build_model,
    load_train_pool as load_cpu_train_pool,
    make_compiled_wrappers,
    sample_balanced_batch,
)
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru

ROOT = Path(__file__).resolve().parent
SRC_CKPT_DIR = ROOT / "results" / "e1_fold0_ckpts"
DST_CKPT_DIR = ROOT / "results" / "e1_fold0_ckpts_ft"


def run_ft_phase_40pct(
    model,
    spec: dict,
    train_pool: list[np.ndarray],
    ft_mb: float,
    seed: int,
    label: str,
) -> float:
    """Run exact Stage-1-matching final-40% FT_BootClamp phase (t_frac: 0.60 -> 1.00)."""
    t0 = time.perf_counter()
    fam = spec["family"]
    cfg = spec["cfg"]
    bs, ga = spec["bs"], spec["ga"]
    lr_max = spec["lr"]
    c32_lam = spec["c32_lambda"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = int(round(ft_mb * 1e6 / bytes_per_step))

    use_c = (fam == "lean_k2")
    fn_a, fn_b = make_compiled_wrappers(model, spec, use_compile=use_c)
    set_weight_sparsity(model, 0.65)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    set_ft_bootclamp_train(
        model,
        enabled=True,
        row_p_max=0.055,
        tile32_prob=spec["ft_tile32_prob"],
        clean_prob=0.20,
        include_head=False,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max * 0.35, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    rng = np.random.default_rng(seed)
    log_every = max(1, steps // 5)

    tau_t = torch.tensor(0.388, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.8, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    model.train()
    ema = None

    for step in range(1, steps + 1):
        # Exact continuation of Stage-1 cosine curve over final 40% (t_frac: 0.60 -> 1.00)
        t_frac = 0.60 + 0.40 * (step / max(1, steps))
        cur_lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t_frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if fam == "hfv3":
            tau_t.fill_(max(0.18, 0.70 - 0.52 * t_frac))
            nl_t.fill_(8.8)

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            raw = sample_balanced_batch(train_pool, bs, L, rng, even_offs=(fam == "lean_k2"))
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            if fam == "lean_k2":
                cp = compute_copy_lru_k2(
                    yt, ngrams=cfg["copy_ngrams"],
                    copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l0_hi, l0_lo, l1_hi, l1_lo = fn_a(yt, cp)
                    ce0 = (
                        F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                        + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
                    )
                    ce1 = (
                        F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                        + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
                    )
                    ce = 0.5 * (ce0 + ce1)
                    loss = ce / ga
            else:
                xin = np.empty((bs, L), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = raw[:, :-1]
                xt = torch.from_numpy(xin).cuda(non_blocking=True)
                cp = compute_copy_lru(
                    xt, ngrams=(2, 3, 4, 6),
                    copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Always hard_select=True in final 40% matching Stage 1 (soft_steps=55%)!
                    if fn_b is not None:
                        preds, _, c32_l1 = fn_b(xt, cp, tau_t, nl_t, temp_t)
                    else:
                        preds, _, st = model(
                            xt, copy_precomp=cp, tau=tau_t, null_thresh=nl_t,
                            hard_select=True, temp=temp_t, update_bias=False, collect_stats=False,
                        )
                        c32_l1 = st["chunk32_l1"]
                    ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                    loss = (ce + c32_lam * c32_l1) / ga

            loss.backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t0
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{label:36s}] {step:5d}/{steps} | ema={ema:.4f} | {sps:.1f} st/s | ETA {eta:.1f}m", flush=True)

    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    del opt, fn_a, fn_b
    return round(time.perf_counter() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    DST_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tags = args.models if args.models else [m["tag"] for m in MODELS_SPEC]
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Fold-0 FT_BootClamp Final-40% Fault Training on {gpu_name} ===", flush=True)

    summary = {}
    for corpus in args.corpora:
        if corpus == "cpu":
            heldout_wls = list(CPU_STRATIFIED_5_FOLDS[0])
            train_wls = [w for w in CPU_WORKLOADS if w not in heldout_wls]
            assert set(heldout_wls).isdisjoint(set(train_wls))
            train_pool = load_cpu_train_pool(train_wls)
        else:
            _, all_gpu_wls, _ = load_gpu_manifest()
            heldout_wls = list(GPU_STRATIFIED_5_FOLDS[0])
            train_wls = [w for w in all_gpu_wls if w not in heldout_wls]
            assert set(heldout_wls).isdisjoint(set(train_wls))
            train_pool = load_gpu_train_pool(train_wls)

        print(f"\n--- Corpus: {corpus.upper()} (train={len(train_wls)} WLs, heldout={heldout_wls}) ---", flush=True)
        for idx, tag in enumerate(tags):
            spec = SPEC_BY_TAG[tag]
            src_p = SRC_CKPT_DIR / f"F0_{corpus}_{tag}.pt"
            dst_p = DST_CKPT_DIR / f"F0_{corpus}_{tag}_ft.pt"
            assert src_p.exists(), f"Missing base Fold-0 ckpt: {src_p}"
            if dst_p.exists():
                print(f"  [SKIP] {dst_p.name} already exists", flush=True)
                continue

            torch._dynamo.reset()
            seed = (8100 if corpus == "cpu" else 8200) + idx
            torch.manual_seed(seed)
            np.random.seed(seed)

            ck = torch.load(src_p, map_location="cpu", weights_only=False)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

            model = build_model(spec)
            model.load_state_dict(sd, strict=True)
            ft_mb = round(0.40 * spec["loo_mb"], 1)

            dt = run_ft_phase_40pct(
                model=model,
                spec=spec,
                train_pool=train_pool,
                ft_mb=ft_mb,
                seed=seed,
                label=f"FT40_{corpus}_{tag}",
            )
            torch.save(
                {
                    "tag": tag,
                    "spec": spec,
                    "corpus": corpus,
                    "ft_bootclamp": True,
                    "ft_phase_mb": ft_mb,
                    "ft_train_s": dt,
                    "heldout_workloads": heldout_wls,
                    "train_workloads": train_wls,
                    "source_ckpt": src_p.name,
                    "state_dict": model.state_dict(),
                },
                dst_p,
            )
            summary[f"{corpus}_{tag}"] = {"ckpt": dst_p.name, "ft_mb": ft_mb, "train_s": dt}
            print(f"  [SAVED] {dst_p.name} ({dt:.1f}s)", flush=True)

            del model, ck, sd
            gc.collect()
            torch.cuda.empty_cache()
            torch._dynamo.reset()

    print("\n=== ALL FOLD-0 FT_BOOTCLAMP TRAINING COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
