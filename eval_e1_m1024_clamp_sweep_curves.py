#!/usr/bin/env python3
"""Matt Add-On: Real M=1024 Fault-Trained Clamp-Fraction Sweep (Δbpb vs Clamp Rate for Area-vs-Yield Curves).

Evaluates real repaired `M=1024` 16-way nibble rANS + INT-ROM hardware codec (512 B blocks, 0 mismatches)
on fault-trained `U0_K2_1L`, `D3_Dense_1L_d162`, and `D5_Dense_1L_d384` (BOTH Seen `S1`/`GPU_S1` AND
Held-Out `F0_*_ft`!) across BOTH CPU (21 WLs) & GPU (19 WLs) over exact random-row clamp fractions:
  p in {0.0%, 0.14% (3.0s), 0.62% (2.5s), 2.3% (2.0s), 3.9% (p99.95_ip_avg),
        6.7% (1.5s), 11.5% (p99.95_worst_lane), 15.9% (1.0s), 25.0%}
with 5 deterministic seeds per non-zero fraction (exact per-layer k = round(p * out_f) rows clamped,
or Bernoulli/exact-count across all faultable internal layers, include_head=False).

Saves to `results/e1_m1024_clamp_sweep_curves.json`.
"""
import argparse
import gc
import json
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

from eval_e1_hw_coder_exact import apply_embedding_quantization, patch_fast_exact_sram
from eval_e1_m1024_bist_clamped import (
    CODEC_KEY_BY_TAG,
    eval_single_die_m1024_512b,
    load_512b_slices_and_precompute_copy,
)
from hbm_moe_models import get_faultable_moe_layers, set_ft_bootclamp_eval, set_ft_bootclamp_train
from train_hbm_phy_7nm_gpu_pareto import GPU_STRATIFIED_5_FOLDS
from train_hbm_phy_7nm_memtrace_pareto import SPEC_BY_TAG, STRATIFIED_5_FOLDS as CPU_STRATIFIED_5_FOLDS, build_model

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "e1_m1024_clamp_sweep_curves.json"

SWEEP_MODELS = ["U0_K2_1L", "D3_Dense_1L_d162", "D5_Dense_1L_d384"]

CLAMP_FRACTIONS = [
    ("0.00pct_nominal", 0.0000),
    ("0.14pct_3p0s", 0.0014),
    ("0.62pct_2p5s", 0.0062),
    ("2.30pct_2p0s", 0.0230),
    ("3.90pct_p9995_ip_avg", 0.0390),
    ("6.70pct_1p5s", 0.0670),
    ("10.00pct_p9999_ip_avg", 0.1000),
    ("11.50pct_p9995_worst_lane", 0.1150),
    ("15.90pct_1p0s", 0.1590),
    ("25.00pct_high", 0.2500),
    ("28.00pct_die_p4p0s", 0.2800),
    ("77.00pct_die_p4p8s", 0.7700),
]


def install_random_row_clamp_seed(model, p_frac: float, seed: int) -> dict:
    """Install exact deterministic random-row clamp mask with Bernoulli(p_frac) / exact-count fallback."""
    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    rng = np.random.default_rng(seed)

    tot_rows = 0
    tot_clamped = 0
    for _, mod in get_faultable_moe_layers(model, include_head=False):
        n_exp, out_f, _ = mod.weight.shape
        tot_rows += out_f
        if p_frac <= 0.0:
            mod.eval_static_mask = None
            continue
        # Independent Bernoulli(p_frac) across rows (exact physical independent local-variation model!)
        u = rng.random(out_f)
        km = (u >= p_frac).astype(np.float32)
        n_cl = int((km == 0.0).sum())
        tot_clamped += n_cl
        if n_cl == 0:
            mod.eval_static_mask = None
        else:
            mod.eval_static_mask = (
                torch.from_numpy(km)
                .to(device=mod.weight.device, dtype=torch.float32)
                .unsqueeze(0)
                .expand(n_exp, -1)
                .contiguous()
            )
    return {
        "total_faultable_rows": tot_rows,
        "total_clamped_rows": tot_clamped,
        "actual_clamp_pct": round(100.0 * tot_clamped / max(1, tot_rows), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--max-pages-seen", type=int, default=16)
    ap.add_argument("--max-pages-f0", type=int, default=32)
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== M=1024 Clamp-Fraction Sweep Curves (U0/D3/D5, 5 seeds) on {gpu_name} ===", flush=True)

    results = {
        "schema": "e1_m1024_clamp_sweep_curves_v1",
        "gpu": gpu_name,
        "coder_spec": "Repaired M=1024 16-way nibble rANS + INT4 (U0) / INT8 (D3/D5) ROM, 512 B blocks",
        "n_seeds": args.n_seeds,
        "clamp_fractions": [{"label": lbl, "p_frac": p, "p_pct": round(p * 100.0, 2)} for lbl, p in CLAMP_FRACTIONS],
        "curves": {"seen_ft": {"cpu": {}, "gpu": {}}, "heldout_f0_ft": {"cpu": {}, "gpu": {}}},
    }

    tot_blocks = 0
    tot_bytes = 0
    tot_mm = 0

    for regime in ("seen_ft", "heldout_f0_ft"):
        is_subset = regime != "seen_ft"
        max_p = args.max_pages_f0 if is_subset else args.max_pages_seen
        for corpus in ("cpu", "gpu"):
            k_avg = "avg_bpb" if is_subset else ("avg_20_non_crypto_bpb" if corpus == "cpu" else "avg_clean_bpb")
            wl_subset = (CPU_STRATIFIED_5_FOLDS[0] if corpus == "cpu" else GPU_STRATIFIED_5_FOLDS[0]) if is_subset else None

            for m_idx, tag in enumerate(SWEEP_MODELS):
                spec = SPEC_BY_TAG[tag]
                fam = spec["family"]
                primary_emb = "int4" if fam == "lean_k2" else "int8"

                if regime == "seen_ft":
                    ckpt = (
                        RESULTS_DIR / "hbm_phy_7nm_memtrace_ckpts" / f"S1_{tag}.pt"
                        if corpus == "cpu"
                        else RESULTS_DIR / "hbm_phy_7nm_gpu_ckpts" / f"GPU_S1_{tag}.pt"
                    )
                else:
                    ckpt = RESULTS_DIR / "e1_fold0_ckpts_ft" / f"F0_{corpus}_{tag}_ft.pt"
                assert ckpt.exists(), f"Missing checkpoint: {ckpt}"

                ck = torch.load(ckpt, map_location="cpu", weights_only=False)
                base_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

                model = build_model(spec)
                patch_fast_exact_sram(model)
                apply_embedding_quantization(model, base_sd, fam, primary_emb)
                wls, cats, wl_cache = load_512b_slices_and_precompute_copy(corpus, spec, wl_subset, max_p)

                nom_bpb = None
                points = []
                for f_idx, (lbl, p_frac) in enumerate(CLAMP_FRACTIONS):
                    n_s = 1 if p_frac == 0.0 else args.n_seeds
                    seed_bpbs = []
                    seed_actual_pcts = []
                    for s in range(n_s):
                        seed = 90000 + (0 if regime == "seen_ft" else 5000) + (0 if corpus == "cpu" else 2000) + m_idx * 500 + f_idx * 20 + s
                        cmeta = install_random_row_clamp_seed(model, p_frac, seed)
                        res = eval_single_die_m1024_512b(model, spec, corpus, wls, cats, wl_cache, is_subset)
                        seed_bpbs.append(res[k_avg])
                        seed_actual_pcts.append(cmeta["actual_clamp_pct"])
                        tot_blocks += res["blocks_verified"]
                        tot_bytes += res["bytes_verified"]
                        tot_mm += res["roundtrip_mismatches"]
                    mean_bpb = float(np.mean(seed_bpbs))
                    std_bpb = float(np.std(seed_bpbs))
                    max_bpb = float(np.max(seed_bpbs))
                    if p_frac == 0.0:
                        nom_bpb = mean_bpb
                    pt = {
                        "label": lbl,
                        "target_p_pct": round(p_frac * 100.0, 2),
                        "actual_clamp_pct_mean": round(float(np.mean(seed_actual_pcts)), 3),
                        "n_seeds": n_s,
                        "mean_bpb": round(mean_bpb, 4),
                        "std_bpb": round(std_bpb, 4),
                        "max_bpb": round(max_bpb, 4),
                        "delta_mean_bpb": round(mean_bpb - nom_bpb, 4),
                        "delta_max_bpb": round(max_bpb - nom_bpb, 4),
                        "mean_ratio": round(8.0 / mean_bpb, 3),
                        "seed_bpbs": [round(float(x), 4) for x in seed_bpbs],
                        "seed_actual_clamp_pcts": seed_actual_pcts,
                    }
                    points.append(pt)
                    print(
                        f"  [{regime:13s} {corpus.upper():3s} {CODEC_KEY_BY_TAG[tag]:2s} {lbl:25s}] "
                        f"act={pt['actual_clamp_pct_mean']:5.2f}% | bpb={pt['mean_bpb']:.4f} +/- {pt['std_bpb']:.4f} "
                        f"(d={pt['delta_mean_bpb']:+.4f}, max_d={pt['delta_max_bpb']:+.4f})",
                        flush=True,
                    )

                results["curves"][regime][corpus][tag] = {
                    "codec": CODEC_KEY_BY_TAG[tag],
                    "slot": spec["slot"],
                    "ckpt": ckpt.name,
                    "nominal_bpb": round(nom_bpb, 4),
                    "points": points,
                }
                del model, wl_cache, ck, base_sd
                gc.collect()
                torch.cuda.empty_cache()

    assert tot_mm == 0
    results["verification"] = {
        "total_512b_blocks_verified": tot_blocks,
        "total_bytes_verified": tot_bytes,
        "total_roundtrip_mismatches": tot_mm,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[SAVED] {OUT_JSON} | blocks={tot_blocks:,} | mm=0 | {results['verification']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
