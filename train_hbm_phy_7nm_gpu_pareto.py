#!/usr/bin/env python3
"""Real-7nm Pure In-Order Dense (E=1, sp65) HBM3E Pareto Retrained on 100% Real 19-WL GPU HBM Corpus!

Trains & evaluates all 5 locked Pure-Dense models (`#1 U0_K2_1L`, `#5a D1_K2_2L_6KB`,
`#5c D2_Dense_1L_HFV3`, `#6a D3_Dense_1L_d162`, `#7 D5_Dense_1L_d384`) on the clean 19-workload
GPU HBM corpus (`/home/matt/compression/data/hbm_real_gpu_pages/`, 632.9 MB = 154,514 unique
non-trivial 4 KB pages, 0% SHA-256 overlap, 18 non-adversarial + 1 cuRAND control):

  - STAGE 1 (`--stage 1`): GPU Intra-Workload Training (`750 MB` balanced across all 19 GPU workloads,
    with `FT_BootClamp` active in final 40% of steps) + Bit-Exact `4 KB` (64 strided pages) & `512 B`
    (32x8 slices) Binary AC + 10-Seed `FT_BootClamp` (`f=1.2% @ 3.0s`, `f=4.0% @ 2.5s`) + `sp65` `.npz` packs.
  - STAGE 2 (`--stage 2 --model <tag>`): Zero-Leakage Domain-Stratified 5-Fold Inter-Workload CV
    (every GPU workload 100% unseen, balanced across all 5 GPU categories + cuRAND control!).
  - MERGE (`--merge`): Combines `%441`'s 10 classical/GPU baselines + Stage 1 + Stage 2 into
    `results/hbm_phy_7nm_gpu_pareto_results.json`.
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

from delta_ternary_bench import RESULTS_DIR
from hbm_moe_models import (
    HashFormerV3MiniMoE,
    byte_probs_to_bit_probs,
    nibble_probs_to_bit_probs,
    set_ft_bootclamp_eval,
    set_ft_bootclamp_train,
    set_weight_sparsity,
)
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_lean_dense import LeanWireGatherDense
from train_hbm_phy_7nm_memtrace_pareto import (
    FAULT_SPECS,
    MODELS_SPEC,
    SPEC_BY_TAG,
    build_model,
    eval_model_on_pages_ac,
    make_compiled_wrappers,
    reinit_model_in_place,
    train_model_on_pool,
)
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru


GPU_PAGES_DIR = Path("/home/matt/compression/data/hbm_real_gpu_pages")

GPU_STRATIFIED_5_FOLDS = [
    ["gpu_llm_bf16_weights", "gpu_train_bf16_grads", "gpu_hpc_fft_fp32", "gpu_dit_diffusion_fp16"],
    ["gpu_llm_bf16_kvcache", "gpu_train_bwd_activations", "gpu_hpc_spmv_csr", "gpu_vit_conv_fp16"],
    ["gpu_llm_bf16_activations", "gpu_train_adamw_moments", "gpu_hpc_stencil3d_fp32", "gpu_gfx_bvh_raytrace"],
    ["gpu_llm_fp8_weights_kv", "gpu_train_fp32_master_wt", "gpu_graph_bfs_pr", "gpu_gfx_gbuffer_rgba_z"],
    ["gpu_llm_int4_awq_gptq", "gpu_vector_ivfpq_hnsw", "gpu_adversarial_rng_curand"],
]


def strided_indices(n_total: int, n_pick: int) -> np.ndarray:
    if n_total <= n_pick:
        return np.arange(n_total, dtype=np.int64)
    return np.linspace(0, n_total - 1, n_pick, dtype=np.int64)


def load_gpu_manifest() -> tuple[dict, list[str], dict[str, str]]:
    m = json.loads((GPU_PAGES_DIR / "manifest.json").read_text())
    cats = {w: info["category"] for w, info in m["workloads"].items()}
    wls = sorted(cats.keys())
    return m, wls, cats


def aggregate_gpu_metrics(per_wl: dict[str, float], cats: dict[str, str]) -> dict:
    by_cat = {}
    for w, v in per_wl.items():
        by_cat.setdefault(cats[w], []).append(v)
    cat_means = {c: round(float(np.mean(vs)), 4) for c, vs in sorted(by_cat.items())}
    clean_vals = [v for w, v in per_wl.items() if cats[w] != "gpu_adversarial"]
    all_vals = list(per_wl.values())
    avg_c = float(np.mean(clean_vals))
    avg_a = float(np.mean(all_vals))
    return {
        "n_non_adversarial": len(clean_vals),
        "avg_clean_bpb": round(avg_c, 4),
        "avg_clean_ratio": round(8.0 / avg_c, 3),
        "avg_all_bpb": round(avg_a, 4),
        "avg_all_ratio": round(8.0 / avg_a, 3),
        "by_category_bpb": cat_means,
        "per_workload_bpb": {w: round(float(v), 4) for w, v in sorted(per_wl.items())},
    }


def load_gpu_train_pool(wl_list: list[str]) -> list[np.ndarray]:
    return [np.fromfile(GPU_PAGES_DIR / f"{w}_train_4kb.bin", dtype=np.uint8).reshape(-1, 4096) for w in wl_list]


def load_gpu_eval_pages(wls: list[str], n_eval_4k: int = 64, n_eval_512_pages: int = 32) -> tuple[dict, dict]:
    eval4, eval512 = {}, {}
    for w in wls:
        te = np.fromfile(GPU_PAGES_DIR / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        eval4[w] = te[strided_indices(len(te), n_eval_4k)]
        eval512[w] = te[strided_indices(len(te), n_eval_512_pages)]
    return eval4, eval512


@torch.inference_mode()
def eval_10seed_fault_grid_gpu(label: str, model, spec: dict, wls: list[str], cats: dict[str, str], eval4: dict, eval512: dict) -> dict:
    """10-seed permanent fault-map eval @ f=1.2% (3.0s) & f=4.0% (2.5s) across all 19 GPU workloads (32p 4KB + 16p 512B)."""
    set_ft_bootclamp_train(model, enabled=False)
    fam = spec["family"]
    cfg = spec["cfg"]
    cached = []
    for w in wls:
        p4 = eval4[w][strided_indices(len(eval4[w]), 32)]
        p5 = eval512[w][strided_indices(len(eval512[w]), 16)].reshape(-1, 512)
        yt4 = torch.from_numpy(p4.astype(np.int64)).cuda()
        yt5 = torch.from_numpy(p5.astype(np.int64)).cuda()
        if fam == "lean_k2":
            cp4 = compute_copy_lru_k2(yt4, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cp5 = compute_copy_lru_k2(yt5, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cached.append((w, p4, yt4, cp4, p5, yt5, cp5, None, None))
        else:
            x4 = np.empty((len(p4), 4096), dtype=np.int64); x4[:, 0] = 256; x4[:, 1:] = p4[:, :-1]
            x5 = np.empty((len(p5), 512), dtype=np.int64); x5[:, 0] = 256; x5[:, 1:] = p5[:, :-1]
            xt4 = torch.from_numpy(x4).cuda(); xt5 = torch.from_numpy(x5).cuda()
            cp4 = compute_copy_lru(xt4, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cp5 = compute_copy_lru(xt5, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cached.append((w, p4, yt4, cp4, p5, yt5, cp5, xt4, xt5))

    def _run_one_map():
        r4_wl, r5_wl = {}, {}
        model.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for w, p4, yt4, cp4, p5, yt5, cp5, xt4, xt5 in cached:
                tot4 = 0
                for i in range(0, len(p4), 8):
                    if fam == "lean_k2":
                        cp_s = tuple(t[i : i + 8] for t in cp4)
                        preds, _ = model(yt4[i : i + 8], copy_precomp=cp_s, collect_stats=False)
                        p0_hi = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                        p0_lo = torch.softmax(preds[1].float(), dim=-1).cpu().numpy()
                        p1_hi = torch.softmax(preds[2].float(), dim=-1).cpu().numpy()
                        p1_lo = torch.softmax(preds[3].float(), dim=-1).cpu().numpy()
                        for bi in range(len(p0_hi)):
                            ph = np.empty((4096, 16), dtype=np.float32); pl = np.empty((4096, 16), dtype=np.float32)
                            ph[0::2], ph[1::2] = p0_hi[bi], p1_hi[bi]
                            pl[0::2], pl[1::2] = p0_lo[bi], p1_lo[bi]
                            bp = nibble_probs_to_bit_probs(ph, pl, p4[i + bi])
                            ac_b, _ = binary_ac_encode_block(p4[i + bi], bp)
                            tot4 += min(ac_b, 4096)
                    else:
                        cp_s = tuple(t[i : i + 8] for t in cp4)
                        preds, _, _ = model(xt4[i : i + 8], yt4[i : i + 8], copy_precomp=cp_s, exact_sram=True, collect_stats=False)
                        probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                        for bi in range(len(probs)):
                            bp = byte_probs_to_bit_probs(probs[bi], p4[i + bi])
                            ac_b, _ = binary_ac_encode_block(p4[i + bi], bp)
                            tot4 += min(ac_b, 4096)
                r4_wl[w] = (tot4 * 8.0 + len(p4) * 32.0) / (len(p4) * 4096.0)

                tot5 = 0
                for i in range(0, len(p5), 64):
                    if fam == "lean_k2":
                        cp_s = tuple(t[i : i + 64] for t in cp5)
                        preds, _ = model(yt5[i : i + 64], copy_precomp=cp_s, collect_stats=False)
                        p0_hi = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                        p0_lo = torch.softmax(preds[1].float(), dim=-1).cpu().numpy()
                        p1_hi = torch.softmax(preds[2].float(), dim=-1).cpu().numpy()
                        p1_lo = torch.softmax(preds[3].float(), dim=-1).cpu().numpy()
                        for bi in range(len(p0_hi)):
                            ph = np.empty((512, 16), dtype=np.float32); pl = np.empty((512, 16), dtype=np.float32)
                            ph[0::2], ph[1::2] = p0_hi[bi], p1_hi[bi]
                            pl[0::2], pl[1::2] = p0_lo[bi], p1_lo[bi]
                            bp = nibble_probs_to_bit_probs(ph, pl, p5[i + bi])
                            ac_b, _ = binary_ac_encode_block(p5[i + bi], bp)
                            tot5 += min(ac_b, 512)
                    else:
                        cp_s = tuple(t[i : i + 64] for t in cp5)
                        preds, _, _ = model(xt5[i : i + 64], yt5[i : i + 64], copy_precomp=cp_s, exact_sram=True, collect_stats=False)
                        probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                        for bi in range(len(probs)):
                            bp = byte_probs_to_bit_probs(probs[bi], p5[i + bi])
                            ac_b, _ = binary_ac_encode_block(p5[i + bi], bp)
                            tot5 += min(ac_b, 512)
                r5_wl[w] = (tot5 * 8.0 + len(p5) * 16.0) / (len(p5) * 512.0)

        nc4 = float(np.mean([v for w, v in r4_wl.items() if cats[w] != "gpu_adversarial"]))
        nc5 = float(np.mean([v for w, v in r5_wl.items() if cats[w] != "gpu_adversarial"]))
        return nc4, nc5

    out = {}
    c4 = c5 = None
    for fname, ftype, sev, n_seeds, seed_base in FAULT_SPECS:
        v4s, v5s, cl = [], [], []
        for si in range(n_seeds):
            meta = set_ft_bootclamp_eval(model, fault_type=ftype, severity=sev, seed=seed_base + si, include_head=False)
            nc4, nc5 = _run_one_map()
            v4s.append(nc4); v5s.append(nc5); cl.append(meta["clamped_rows_pct"])
        m4, s4, mx4 = float(np.mean(v4s)), float(np.std(v4s)), float(np.max(v4s))
        m5, s5, mx5 = float(np.mean(v5s)), float(np.std(v5s)), float(np.max(v5s))
        if c4 is None:
            c4, c5 = m4, m5
        out[fname] = {
            "n_seeds": n_seeds,
            "clamped_rows_pct_mean": round(float(np.mean(cl)), 3),
            "avg18_4kb_mean": round(m4, 4), "avg18_4kb_std": round(s4, 4), "avg18_4kb_max": round(mx4, 4),
            "avg18_4kb_delta_mean": round(m4 - c4, 4), "avg18_4kb_delta_max": round(mx4 - c4, 4),
            "avg18_512b_mean": round(m5, 4), "avg18_512b_std": round(s5, 4), "avg18_512b_max": round(mx5, 4),
            "avg18_512b_delta_mean": round(m5 - c5, 4), "avg18_512b_delta_max": round(mx5 - c5, 4),
        }
        print(
            f"  [GPU-FT:{label:18s} | {fname:18s}] cl={np.mean(cl):.2f}% | "
            f"4KB avg18={m4:.4f}+/-{s4:.4f} (dM={m4-c4:+.4f}, dMx={mx4-c4:+.4f}) | "
            f"512B avg18={m5:.4f} (dM={m5-c5:+.4f}, dMx={mx5-c5:+.4f})",
            flush=True,
        )
    set_ft_bootclamp_eval(model, "clean", 0.0)
    del cached
    torch.cuda.empty_cache()
    return out


def run_stage1(args):
    _, wls, cats = load_gpu_manifest()
    out_path = RESULTS_DIR / "hbm_phy_7nm_gpu_stage1.json"
    ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_gpu_ckpts"
    npz_dir = RESULTS_DIR / "hbm_phy_7nm_gpu_npz"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    train_pool = load_gpu_train_pool(wls)
    eval4, eval512 = load_gpu_eval_pages(wls, 64, 32)

    state = {"schema": "hbm_phy_7nm_gpu_stage1_1.0", "gpu": torch.cuda.get_device_name(0), "models": {}}
    if out_path.exists() and not args.steps:
        try:
            state = json.loads(out_path.read_text())
        except Exception:
            pass

    sel = [s.strip() for s in args.only.split(",") if s.strip()]
    for spec in MODELS_SPEC:
        tag = spec["tag"]
        if sel and tag not in sel:
            continue
        if tag in state["models"] and not args.steps:
            print(f"[SKIP GPU Stage 1] {tag} already completed", flush=True)
            continue

        print(f"\n==================== GPU STAGE 1 (INTRA + FT_BootClamp): {spec['slot']} {tag} ====================", flush=True)
        torch.manual_seed(42); np.random.seed(42)
        model = build_model(spec)
        tr_mb = 750.0
        tr_s = train_model_on_pool(
            model, spec, train_pool, train_mb=tr_mb, use_compile=args.compile,
            ft_bootclamp=True, seed=20260701 + abs(hash(tag)) % 1000, label=f"GPU_S1_{tag}", steps_override=args.steps,
        )

        torch.save({"tag": tag, "spec": spec, "state_dict": model.state_dict()}, ckpt_dir / f"GPU_S1_{tag}.pt")
        if spec["family"] == "lean_k2":
            model.export_w158_npz(npz_dir / f"{tag}_gpu_sp65.npz")
        else:
            model.export_expert0_w158_npz(npz_dir / f"{tag}_gpu_sp65.npz")

        r4, r5 = {}, {}
        z_acc, c32_acc, hit_acc = [], [], []
        for w in wls:
            b4, b5, st = eval_model_on_pages_ac(model, spec, eval4[w], eval512[w], collect_stats=True)
            r4[w] = b4; r5[w] = b5
            if "act_zeros_pct" in st: z_acc.append(st["act_zeros_pct"])
            if "chunk32_zeros_pct" in st: c32_acc.append(st["chunk32_zeros_pct"])
            hit_acc.append(st.get("copy_hit_pct", 0.0))

        mean_z = [round(float(np.mean([x[i] for x in z_acc])), 1) for i in range(len(z_acc[0]))]
        mean_c32 = [round(float(np.mean([x[i] for x in c32_acc])), 1) for i in range(len(c32_acc[0]))] if c32_acc else []
        hw = model.hw_report(mean_z) if spec["family"] == "lean_k2" else model.hw_report(mean_z, mean_c32)

        agg4 = aggregate_gpu_metrics(r4, cats)
        agg5 = aggregate_gpu_metrics(r5, cats)
        print(
            f"==> [GPU_S1:{tag}] 4KB: avg18={agg4['avg_clean_bpb']:.4f} ({agg4['avg_clean_ratio']:.3f}x) "
            f"avg19={agg4['avg_all_bpb']:.4f} rng={agg4['per_workload_bpb']['gpu_adversarial_rng_curand']:.4f} | "
            f"512B: avg18={agg5['avg_clean_bpb']:.4f} ({agg5['avg_clean_ratio']:.3f}x) | "
            f"act_z={mean_z} c32_z={mean_c32} | tr={tr_s}s",
            flush=True,
        )

        ft_grid = eval_10seed_fault_grid_gpu(tag, model, spec, wls, cats, eval4, eval512)

        state["models"][tag] = {
            "tag": tag, "slot": spec["slot"], "family": spec["family"], "cfg": spec["cfg"],
            "train_mb": tr_mb, "train_s": tr_s,
            "act_zeros_pct": mean_z, "chunk32_zeros_pct": mean_c32,
            "copy_hit_pct": round(float(np.mean(hit_acc)), 1),
            "hw": hw, "intra_eval_4kb": agg4, "intra_eval_512b": agg5,
            "ft_bootclamp_10seed": ft_grid,
        }
        out_path.write_text(json.dumps(state, indent=2))
        print(f"Saved GPU Stage 1 incremental ({len(state['models'])}/5 models) -> {out_path}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()

    print("\n=== GPU STAGE 1 COMPLETE ===", flush=True)


def run_stage2(args):
    _, wls, cats = load_gpu_manifest()
    tag = args.model
    assert tag in SPEC_BY_TAG, f"Unknown model: {tag}"
    spec = SPEC_BY_TAG[tag]
    if args.mode in ("loo19", "strat5"):
        mode = args.mode
    else:
        # Exact Option C strategy matching CPU traces:
        # 19-fold LOO on U0/D1/D2; Domain-Stratified 5-Fold on D3/D5
        mode = "strat5" if tag in ("D3_Dense_1L_d162", "D5_Dense_1L_d384") else "loo19"
    out_path = RESULTS_DIR / f"hbm_phy_7nm_gpu_{mode}_{tag}.json"

    all_train = {w: np.fromfile(GPU_PAGES_DIR / f"{w}_train_4kb.bin", dtype=np.uint8).reshape(-1, 4096) for w in wls}
    eval4, eval512 = load_gpu_eval_pages(wls, 64, 32)

    loo_mb = spec["loo_mb"]
    state = {
        "schema": f"hbm_phy_7nm_gpu_{mode}_1.0",
        "tag": tag, "slot": spec["slot"], "mode": mode,
        "gpu": torch.cuda.get_device_name(0),
        "loo_mb": loo_mb,
        "folds_done": {},
    }
    if out_path.exists() and not args.steps:
        try:
            state = json.loads(out_path.read_text())
        except Exception:
            pass

    folds = [(f"fold{i}", grp) for i, grp in enumerate(GPU_STRATIFIED_5_FOLDS)] if mode == "strat5" else [(w, [w]) for w in wls]

    model = build_model(spec)
    compiled_fns = make_compiled_wrappers(model, spec, args.compile)

    t_all = time.perf_counter()
    for fi, (fold_name, held_out_wls) in enumerate(folds):
        if fold_name in state["folds_done"] and not args.steps:
            print(f"[SKIP GPU Stage 2 {tag}] {fold_name} already done", flush=True)
            continue

        held_set = set(held_out_wls)
        train_wls = [w for w in wls if w not in held_set]
        assert len(held_set.intersection(train_wls)) == 0, "Leakage!"
        train_pool = [all_train[w] for w in train_wls]

        reinit_model_in_place(model, spec, seed=5200 + fi)
        tr_s = train_model_on_pool(
            model, spec, train_pool, train_mb=loo_mb, use_compile=args.compile,
            ft_bootclamp=False, seed=20260900 + fi * 19, label=f"GPU_S2_{tag}_{fold_name}",
            compiled_fns=compiled_fns, steps_override=args.steps,
        )

        fold_res = {"held_out": held_out_wls, "n_train_workloads": len(train_wls), "train_s": tr_s, "per_workload": {}}
        for hw_w in held_out_wls:
            b4, b5, _ = eval_model_on_pages_ac(model, spec, eval4[hw_w], eval512[hw_w], collect_stats=False)
            fold_res["per_workload"][hw_w] = {"bpb_4kb": round(b4, 4), "bpb_512b": round(b5, 4)}
            print(f"  ==> [GPU-{mode.upper()}:{tag} | {hw_w:26s}] UNSEEN 4KB={b4:.4f} ({8/b4:.3f}x) | 512B={b5:.4f} ({8/b5:.3f}x) | {tr_s}s", flush=True)

        state["folds_done"][fold_name] = fold_res
        r4_all, r5_all = {}, {}
        for fr in state["folds_done"].values():
            for w_k, w_v in fr["per_workload"].items():
                r4_all[w_k] = w_v["bpb_4kb"]
                r5_all[w_k] = w_v["bpb_512b"]
        if len(r4_all) == len(wls):
            state["inter_eval_4kb"] = aggregate_gpu_metrics(r4_all, cats)
            state["inter_eval_512b"] = aggregate_gpu_metrics(r5_all, cats)
            state["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
            print(
                f"\n*** [GPU {tag} {mode.upper()} COMPLETE] UNSEEN 4KB: avg18={state['inter_eval_4kb']['avg_clean_bpb']:.4f} "
                f"({state['inter_eval_4kb']['avg_clean_ratio']:.3f}x) avg19={state['inter_eval_4kb']['avg_all_bpb']:.4f} | "
                f"512B: avg18={state['inter_eval_512b']['avg_clean_bpb']:.4f} ({state['inter_eval_512b']['avg_clean_ratio']:.3f}x) ***",
                flush=True,
            )
        out_path.write_text(json.dumps(state, indent=2))

    del model, compiled_fns
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()


def merge_all():
    out_path = RESULTS_DIR / "hbm_phy_7nm_gpu_pareto_results.json"
    merged = {
        "schema": "hbm_phy_7nm_gpu_pareto_1.0",
        "manifest": json.loads((GPU_PAGES_DIR / "manifest.json").read_text()) if (GPU_PAGES_DIR / "manifest.json").exists() else None,
        "classical_and_gpu_baselines": None,
        "stage1_intra_and_ft": None,
        "stage2_inter_cv": {},
    }
    cp = RESULTS_DIR / "hbm_phy_7nm_gpu_classical_baselines.json"
    if cp.exists():
        merged["classical_and_gpu_baselines"] = json.loads(cp.read_text())
    s1 = RESULTS_DIR / "hbm_phy_7nm_gpu_stage1.json"
    if s1.exists():
        merged["stage1_intra_and_ft"] = json.loads(s1.read_text())
    for spec in MODELS_SPEC:
        tag = spec["tag"]
        for mode in ("loo19", "strat5"):
            p = RESULTS_DIR / f"hbm_phy_7nm_gpu_{mode}_{tag}.json"
            if p.exists():
                key = tag if tag not in merged["stage2_inter_cv"] else f"{tag}_{mode}"
                merged["stage2_inter_cv"][key] = json.loads(p.read_text())
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"MERGED master GPU Pareto JSON -> {out_path} (stage2 keys: {list(merged['stage2_inter_cv'].keys())})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=None)
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--mode", type=str, choices=["auto", "loo19", "strat5"], default="auto")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge_all()
        return
    if args.stage == 1:
        run_stage1(args)
    elif args.stage == 2:
        run_stage2(args)
    else:
        raise SystemExit("Specify --stage 1, --stage 2 --model <tag>, or --merge")


if __name__ == "__main__":
    main()
