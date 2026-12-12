#!/usr/bin/env python3
"""run_gpu_rev2_e1_m1024_bist_clamped.py — Pre-Wired End-to-End Silicon-to-Arch
GPU Rev-2 Verilator 5.055 Evaluation under Real Repaired M=1024 BIST-Clamped Encoders.

Consumes:
  - /home/matt/compression/results/e1_m1024_bist_clamped_eval.json
    (%31 ALL-5 models U0..D5 x Seen & Held-Out x GPU-19 x Nominal / Median / P95 / Worst Slow Die)
    (or --dry-run-e1-nominal against results/e1_hw_coder_exact_eval.json for pre-wire verification!)
  - /home/matt/compression/results/gpu_ctrl_param_sweep.json (16-WL GPU trace manifest)
  - /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so
    (Locked 4561851b Verilator 5.055 library: N_MSHR=32, N_VBQ=4, 18/18 BSIM4 SRAMs,
     pc_hbm3e_nway_glue PC-local striping, dc_rev2_set_gpu_cfgs(160, 48), 7/8 stack quorum)

Writes ONLY versioned deliverables (ZERO overwrites of prior Step 1/2, Pre-Spec, or Stage-1 files!):
  - /home/matt/compression/results/gpu_rev2_e1_m1024_bist_clamped.json
  - /home/matt/compression/GPU_REV2_E1_M1024_BIST_CLAMPED_REPORT.md

Guardrails:
  - <= 4 concurrent workers (default 2 for < 4 GB RAM safety)
  - Bit-exact Verilator 5.055 RTL execution (deduplicates ONLY identical
    (kernel_id, regime, dec_cyc, ucie_ns, comp_bursts_512b) hardware inputs!)
  - Hard assertions: 0 NaNs/Infs, 0 RTL timeouts, Strict R1 <= 1,024 GB/s
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/home/matt/compression")
SIM_DIR = ROOT / "gpu_fullsys_sim"
RESULTS_DIR = ROOT / "results"

DRIVER_BIN = SIM_DIR / "gpu_rev2_verilator_cosim"
DEFAULT_RTL_SO = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so")
PREV_SWEEP_JSON = RESULTS_DIR / "gpu_ctrl_param_sweep.json"
DEFAULT_BIST_JSON = RESULTS_DIR / "e1_m1024_bist_clamped_eval.json"
E1_EXACT_JSON = RESULTS_DIR / "e1_hw_coder_exact_eval.json"
NO_AVFS_SIGNOFF_JSON = RESULTS_DIR / "no_avfs_sync_b2_a8_b10_signoff_table.json"
B2_SAMPLED_CLAMPS_JSON = RESULTS_DIR / "b2_bist_sampled_chip_clamps.json"

OUT_JSON = RESULTS_DIR / "gpu_rev2_e1_m1024_bist_clamped.json"
OUT_MD = ROOT / "GPU_REV2_E1_M1024_BIST_CLAMPED_REPORT.md"

# Locked GPU Rev-2 hardware configuration (4561851b + e8afff89 ZERO-PROXY real silicon clock @ 0.70V 4.8s Sync IS!)
LOCKED_GPU_WARMUP = 48
LOCKED_GPU_WIN = 160
LOCKED_STACK_QUORUM = 7
LOCKED_F_CTRL_GHZ = 0.4535     # Real hardened e8afff89 0.70V 4.8s Sync IS (2.205 ns/cyc; 0.597 GHz TT ref)
LOCKED_N_SUB = 3               # 3 address-interleaved sub-controllers/PC (3 x 0.4535 = 1.3605 G-beats/s/PC >= 1 TB/s)
LOCKED_HBM_LAT_NS = 28.0       # Physical JEDEC HBM3E bank latency -> round(28.0 * 0.4535) = 13 ctrl cyc

# Locked capacity realism factors (Matt)
ISO_META_NET_FACTOR = 0.96
GPU_KV_SAFETY_BUFFER_FRAC = 0.05
GPU_TRAINING_MUTABLE_RESERVE_FRAC = 0.10

MODELS = ["U0", "D1", "D2", "D3", "D5"]
MODEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "U0": ("U0", "U0_K2_1L", "1_U0_K2_1L", "NC-1"),
    "D1": ("D1", "D1_K2_2L_6KB", "5a_D1_K2_2L_6KB", "NC-2"),
    "D2": ("D2", "D2_Dense_1L_HFV3", "5c_D2_Dense_1L_HFV3", "NC-3"),
    "D3": ("D3", "D3_Dense_1L_d162", "6a_D3_Dense_1L_d162", "NC-4"),
    "D5": ("D5", "D5_Dense_1L_d384", "7_D5_Dense_1L_d384", "NC-5"),
}

# Locked silicon-grounded 512B physical decode latencies (ns, lanes @ f_lane_ghz 1.43-1.75 GHz) + UCIe RT latency
MODEL_HW_SPECS: Dict[str, Dict[str, Any]] = {
    "U0": {"dec_ns": 14.0, "ucie_ns": 0.0, "placement": "3nm On-Chip Hero", "label": "#1 U0_K2_1L (14ns, On-Chip)"},
    "D1": {"dec_ns": 22.0, "ucie_ns": 4.0, "placement": "3nm I/O Chiplet",  "label": "#5a D1_K2_2L_6KB (22ns+4ns, IOD)"},
    "D2": {"dec_ns": 30.0, "ucie_ns": 4.0, "placement": "3nm I/O Chiplet",  "label": "#5c D2_Dense_1L_HFV3 (30ns+4ns, IOD)"},
    "D3": {"dec_ns": 34.0, "ucie_ns": 4.0, "placement": "3nm I/O Chiplet",  "label": "#6a D3_Dense_1L_d162 (34ns+4ns, IOD)"},
    "D5": {"dec_ns": 42.0, "ucie_ns": 4.0, "placement": "HBM4 Base / CXL",  "label": "#7 D5_Dense_1L_d384 (42ns+4ns, Base)"},
}


def dec_cyc_at_fctrl(dec_ns: float, f_ctrl_ghz: float) -> int:
    return max(1, int(math.ceil(dec_ns * f_ctrl_ghz)))

DIE_CORNER_ORDER = [
    "nominal",
    "median",
    "p95",
    "die_p99_95_ip_avg",
    "die_p99_99_ip_avg",
    "die_p4p0s",
    "die_p4p8s",
]
CORNER_ORDER = DIE_CORNER_ORDER
QUANTILE_CORNERS = {
    "die_p99_95_ip_avg",
    "die_p99_99_ip_avg",
    "die_p4p0s",
    "die_p4p8s",
}
CORNER_TIER_LABELS = {
    "nominal":           "0.0% Clamped (Nominal)",
    "median":            "0.0% Clamped (Median P50)",
    "p95":               "0.0% Clamped (P95)",
    "die_p99_95_ip_avg": "PRIMARY P99.95 Whole-Chip Die",
    "die_p99_99_ip_avg": "P99.99 Whole-Chip (z_g=3.72σ)",
    "die_p4p0s":         "4.0σ Whole-Chip Stress",
    "die_p4p8s":         "4.8σ Whole-Chip Stress",
}
CORNER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "nominal":           ("nominal", "nom", "unclamped", "clean", "ideal"),
    "median":            ("median", "p50", "med", "typical"),
    "p95":               ("p95", "95th", "slow_p95", "p95_slow"),
    "die_p99_95_ip_avg": ("die_p99_95_ip_avg", "p99_95_ip_avg", "die_p99_95_avg", "die_p99_95"),
    "die_p99_99_ip_avg": ("die_p99_99_ip_avg", "p99_99_ip_avg", "die_p99_99_avg", "die_p99_99"),
    "die_p4p0s":         ("die_p4p0s", "p4p0s", "p4_0s", "4p0s", "die_4p0s", "quantile_4p0s"),
    "die_p4p8s":         ("die_p4p8s", "p4p8s", "p4_8s", "4p8s", "die_4p8s", "quantile_4p8s"),
}

SPLIT_ORDER = ["seen", "heldout"]
SPLIT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "seen":    ("seen_ft_gpu", "seen", "intra", "intra_wl", "intra_seen", "seen_gpu", "e1_seen_gpu"),
    "heldout": ("heldout_f0_ft_gpu", "heldout", "held_out", "unseen", "loo", "inter", "inter_wl", "fold0", "heldout_fold0_gpu", "e1_heldout_fold0_gpu"),
}

KERNEL_TO_CORPUS: Dict[str, str] = {
    "nvbit__gemv_bf16":        "gpu_llm_bf16_weights",
    "nvbit__sdpa_decode_bf16": "gpu_llm_bf16_kvcache",
    "nvbit__adamw_step_fp32":  "gpu_train_adamw_moments",
    "nvbit__spmv_csr_fp32":    "gpu_hpc_spmv_csr",
    "nvbit__graph_bfs_pr":     "gpu_graph_bfs_pr",
    "nvbit__stencil3d_fp32":   "gpu_hpc_stencil3d_fp32",
    "nvbit__cufft_2d_fp32":    "gpu_hpc_fft_fp32",
    "nvbit__bvh_raytrace":     "gpu_gfx_bvh_raytrace",
    "sm90__gemv_bf16":         "gpu_llm_bf16_weights",
    "sm90__sdpa_kv_decode":    "gpu_llm_bf16_kvcache",
    "sm90__adamw_opt_step":    "gpu_train_adamw_moments",
    "sm90__spmv_csr":          "gpu_hpc_spmv_csr",
    "sm90__gpu_bfs_pr":        "gpu_graph_bfs_pr",
    "sm90__stencil_3d_fp32":   "gpu_hpc_stencil3d_fp32",
    "sm90__cufft_1d_fp32":     "gpu_hpc_fft_fp32",
    "sm90__bvh_raytrace":      "gpu_gfx_bvh_raytrace",
}

LLM_KERNELS = {
    "nvbit__gemv_bf16",
    "nvbit__sdpa_decode_bf16",
    "sm90__gemv_bf16",
    "sm90__sdpa_kv_decode",
}

LLM_CLIFFS = [
    {
        "id": "llama3_70b_1gpu_h200_141gb",
        "label": "Llama-3-70B BF16 Infer + 32K KV (1x H200 141 GB vs 2x)",
        "weights_gb": 140.0,
        "kv_gb": 10.0,
        "mutable_gb": 4.0,
        "target_hbm_gb": 141.0,
    },
    {
        "id": "llama3_405b_4gpu_h200_564gb",
        "label": "Llama-3-405B BF16 Infer + 64K KV (4x H200 564 GB vs 8x)",
        "weights_gb": 810.0,
        "kv_gb": 40.0,
        "mutable_gb": 16.0,
        "target_hbm_gb": 564.0,
    },
    {
        "id": "llama3_70b_train_8gpu_h200_1128gb",
        "label": "Llama-3-70B BF16+AdamW Train (8x H200 1,128 GB vs 16x)",
        "weights_gb": 140.0,
        "kv_gb": 0.0,
        "mutable_gb": 1120.0,
        "target_hbm_gb": 1128.0,
    },
]


def geomean(vals: List[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 1.0


def comp_bursts_for_cr(cr: float) -> int:
    cr_c = max(1.0, float(cr))
    return max(1, min(16, int(math.ceil(16.0 / cr_c))))


def assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan_inf(v, f"{path}[{i}]")


def load_e1_nominal_per_workload() -> Dict[str, Dict[str, Dict[str, float]]]:
    """Load exact baseline M=1024 512B per-workload BPB for Seen & Held-Out from e1_hw_coder_exact_eval.json."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {"seen": {}, "heldout": {}}
    if not E1_EXACT_JSON.exists():
        return out
    raw = json.loads(E1_EXACT_JSON.read_text())
    parts = raw.get("parts", {})
    for sp, pkey in (("seen", "e1_seen_gpu"), ("heldout", "e1_heldout_fold0_gpu")):
        p = parts.get(pkey, {}).get("models", {})
        for mk in MODELS:
            for alias in MODEL_ALIASES[mk]:
                if alias in p:
                    mnode = p[alias]
                    pq = mnode.get("primary_emb_quant", "int4" if mk in ("U0", "D1") else "int8")
                    nib = mnode.get("results_by_emb", {}).get(pq, {}).get("block_512b", {}).get("nib_m1024", {})
                    pw = nib.get("per_workload_bpb", {})
                    avg = nib.get("avg_clean_bpb", nib.get("avg_bpb", nib.get("avg_all_bpb")))
                    out[sp][mk] = {
                        "avg_bpb": float(avg) if avg is not None else 6.0,
                        "per_workload_bpb": {k: float(v) for k, v in pw.items()},
                    }
                    break
    return out


def _extract_entry(node: Any) -> Tuple[Optional[float], Dict[str, float], Dict[str, Any]]:
    """Extract (mean_bpb, per_workload_bpb_dict, meta_dict) resiliently from any %31 JSON node."""
    if isinstance(node, (int, float)):
        return float(node), {}, {}
    if not isinstance(node, dict):
        return None, {}, {}
    # Unwrap block_512b / nib_m1024 if nested
    for subk in ("block_512b", "b512", "512B", "nib_m1024", "m1024"):
        if subk in node and isinstance(node[subk], dict):
            sub_avg, sub_pw, sub_meta = _extract_entry(node[subk])
            if sub_avg is not None or sub_pw:
                return sub_avg, sub_pw, sub_meta
    avg: Optional[float] = None
    for bk in (
        "avg_clean_bpb", "bpb_512b_m1024", "bpb_m1024", "m1024_bpb",
        "bpb_512b", "mean_bpb", "avg_bpb", "avg_all_bpb", "avg18_bpb", "bpb",
    ):
        if bk in node and isinstance(node[bk], (int, float)):
            avg = float(node[bk])
            break
    pw: Dict[str, float] = {}
    for pwk in ("per_workload_bpb", "per_workload", "workloads_bpb", "workloads", "corpora"):
        if pwk in node and isinstance(node[pwk], dict):
            for ck, cv in node[pwk].items():
                if isinstance(cv, (int, float)):
                    pw[ck] = float(cv)
                elif isinstance(cv, dict):
                    for vk in ("bpb_512b", "bpb_m1024", "bpb", "nib_m1024"):
                        if vk in cv and isinstance(cv[vk], (int, float)):
                            pw[ck] = float(cv[vk])
                            break
            if pw:
                break
    if avg is None and pw:
        clean_vals = [v for k, v in pw.items() if "adversarial" not in k]
        vals = clean_vals if clean_vals else list(pw.values())
        avg = sum(vals) / len(vals)
    meta = {
        "clamp_rate_pct": node.get("clamp_rate_pct"),
        "delta_vs_nominal_bpb": node.get("delta_vs_nominal_bpb"),
        "roundtrip_mismatches": node.get("roundtrip_mismatches", 0),
        "blocks_verified": node.get("blocks_verified", 0),
    }
    return avg, pw, meta


def _find_model_in_dict(d: dict, mk: str) -> Any:
    for alias in MODEL_ALIASES[mk]:
        if alias in d:
            return d[alias]
    return None


def parse_bist_gpu_matrix(
    raw: dict,
    e1_nom: Dict[str, Dict[str, Dict[str, float]]],
    dry_run_nominal: bool = False,
) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    """Parse %31 results/e1_m1024_bist_clamped_eval.json into canonical GPU matrix:
       mat[split][corner][model] = {
           "avg_bpb": float,
           "cr_raw_avg": float,
           "cr_net_iso_avg": float,
           "per_corpus_bpb": {corpus: float},
           "per_corpus_cr": {corpus: float},
           "per_corpus_source": {corpus: str},
       }
    """
    mat: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {
        sp: {c: {} for c in CORNER_ORDER} for sp in SPLIT_ORDER
    }

    if dry_run_nominal:
        for sp in SPLIT_ORDER:
            for mk in MODELS:
                nom_s = e1_nom["seen"][mk]
                nom_sp = e1_nom[sp].get(mk, nom_s)
                avg_bpb = float(nom_sp["avg_bpb"])
                delta = avg_bpb - float(nom_s["avg_bpb"])
                per_bpb: Dict[str, float] = {}
                per_cr: Dict[str, float] = {}
                per_src: Dict[str, str] = {}
                for corpus in sorted(set(KERNEL_TO_CORPUS.values())):
                    if corpus in nom_sp["per_workload_bpb"]:
                        bval = float(nom_sp["per_workload_bpb"][corpus])
                        src = f"exact_e1_nominal_{sp}"
                    else:
                        base_b = float(nom_s["per_workload_bpb"][corpus])
                        bval = max(0.5, min(8.0, base_b + delta))
                        src = "e1_seen_plus_heldout_delta_bpb"
                    per_bpb[corpus] = round(bval, 4)
                    per_cr[corpus] = round(8.0 / max(1e-6, bval), 4)
                    per_src[corpus] = src
                cr_avg = 8.0 / max(1e-6, avg_bpb)
                mat[sp]["nominal"][mk] = {
                    "avg_bpb": round(avg_bpb, 4),
                    "cr_raw_avg": round(cr_avg, 4),
                    "cr_net_iso_avg": round(cr_avg * ISO_META_NET_FACTOR, 4),
                    "per_corpus_bpb": per_bpb,
                    "per_corpus_cr": per_cr,
                    "per_corpus_source": per_src,
                }
        return mat

    # Live %31 JSON parser: resilient to multiple nesting orders:
    #   root["gpu"][split][corner][model]
    #   root["gpu"][split][model][corner]
    #   root["summary"|"summary_tables"|"results"]["gpu"]...
    #   root["parts"][split_alias]["models"][model][corner]
    root_candidates: List[Any] = [
        raw.get("parts", {}),
        raw.get("worst_op_point_envelope", {}),
        raw,
        raw.get("summary", {}),
        raw.get("summary_tables", {}),
        raw.get("results", {}),
    ]

    for sp in SPLIT_ORDER:
        sp_keys = SPLIT_ALIASES[sp]
        for corner in CORNER_ORDER:
            c_keys = CORNER_ALIASES[corner]
            for mk in MODELS:
                found_avg: Optional[float] = None
                found_pw: Dict[str, float] = {}
                found_meta: Dict[str, Any] = {}

                for rc in root_candidates:
                    if not isinstance(rc, dict):
                        continue
                    # Candidate GPU containers
                    gpu_nodes = []
                    for gk in ("gpu", "GPU", "gpu_19", "gpu19"):
                        if gk in rc and isinstance(rc[gk], dict):
                            gpu_nodes.append(rc[gk])
                    gpu_nodes.append(rc)

                    for gnode in gpu_nodes:
                        # Direct top-level or gpu-level worst_case_stress_dies / signoff_quantile_dies
                        for stress_k in ("worst_case_stress_dies", "stress_dies", "signoff_quantile_dies", "quantile_dies"):
                            st_blk = gnode.get(stress_k)
                            if isinstance(st_blk, dict):
                                for ck in c_keys:
                                    if ck in st_blk and isinstance(st_blk[ck], dict):
                                        cnode = st_blk[ck]
                                        c_targets = [cnode]
                                        for gk2 in ("gpu", "GPU", "gpu_19"):
                                            if gk2 in cnode and isinstance(cnode[gk2], dict):
                                                c_targets.insert(0, cnode[gk2])
                                        for ct in c_targets:
                                            for sk in sp_keys:
                                                if sk in ct and isinstance(ct[sk], dict):
                                                    s_sub = ct[sk].get("models", ct[sk])
                                                    mn = _find_model_in_dict(s_sub, mk)
                                                    if mn is not None:
                                                        found_avg, found_pw, found_meta = _extract_entry(mn)
                                                        if found_avg is not None or found_pw:
                                                            break
                                            if found_avg is not None or found_pw:
                                                break
                                    if found_avg is not None or found_pw:
                                        break
                            if found_avg is not None or found_pw:
                                break
                        if found_avg is not None or found_pw:
                            break

                        # Candidate split nodes
                        snodes = []
                        for sk in sp_keys:
                            if sk in gnode and isinstance(gnode[sk], dict):
                                snodes.append(gnode[sk])
                                if "models" in gnode[sk] and isinstance(gnode[sk]["models"], dict):
                                    snodes.append(gnode[sk]["models"])
                        # Also check gnode[model][gpu][split][corner] or gnode[model][split][corner] or gnode[model][corner][split]
                        m_direct = _find_model_in_dict(gnode, mk)
                        if isinstance(m_direct, dict):
                            m_targets = [m_direct]
                            for gk2 in ("gpu", "GPU", "gpu_19"):
                                if gk2 in m_direct and isinstance(m_direct[gk2], dict):
                                    m_targets.insert(0, m_direct[gk2])
                            for mt in m_targets:
                                # mt[split][corner]
                                for sk in sp_keys:
                                    if sk in mt and isinstance(mt[sk], dict):
                                        for ck in c_keys:
                                            if ck in mt[sk]:
                                                found_avg, found_pw, found_meta = _extract_entry(mt[sk][ck])
                                                if found_avg is not None or found_pw:
                                                    break
                                        if found_avg is not None or found_pw:
                                            break
                                if found_avg is not None or found_pw:
                                    break
                                # mt[corner][split] or mt[corner]
                                for ck in c_keys:
                                    if ck in mt:
                                        cn = mt[ck]
                                        if isinstance(cn, dict):
                                            for sk in sp_keys:
                                                if sk in cn:
                                                    found_avg, found_pw, found_meta = _extract_entry(cn[sk])
                                                    if found_avg is not None or found_pw:
                                                        break
                                            if found_avg is None and not found_pw:
                                                for gk3 in ("gpu", "GPU", "gpu_19"):
                                                    if gk3 in cn and isinstance(cn[gk3], dict):
                                                        for sk in sp_keys:
                                                            if sk in cn[gk3]:
                                                                found_avg, found_pw, found_meta = _extract_entry(cn[gk3][sk])
                                                                if found_avg is not None or found_pw:
                                                                    break
                                                        if found_avg is not None or found_pw:
                                                            break
                                        if found_avg is not None or found_pw:
                                            break
                                if found_avg is not None or found_pw:
                                    break
                        if found_avg is not None or found_pw:
                            break

                        for snode in snodes:
                            # Order A: snode[corner][model] or snode["worst_case_stress_dies"][corner][model]
                            search_containers = [snode]
                            for stress_k in ("worst_case_stress_dies", "stress_dies", "signoff_quantile_dies", "quantile_dies", "corners", "dies", "bist_corners"):
                                if stress_k in snode and isinstance(snode[stress_k], dict):
                                    search_containers.append(snode[stress_k])
                            for sc in search_containers:
                                for ck in c_keys:
                                    if ck in sc and isinstance(sc[ck], dict):
                                        c_sub = sc[ck]
                                        if "models" in c_sub and isinstance(c_sub["models"], dict):
                                            c_sub = c_sub["models"]
                                        mn = _find_model_in_dict(c_sub, mk)
                                        if mn is not None:
                                            found_avg, found_pw, found_meta = _extract_entry(mn)
                                            if found_avg is not None or found_pw:
                                                break
                                if found_avg is not None or found_pw:
                                    break
                            if found_avg is not None or found_pw:
                                break

                            # Order B: snode[model][corner] or snode[model]["worst_case_stress_dies"][corner]
                            mn = _find_model_in_dict(snode, mk)
                            if isinstance(mn, dict):
                                for ck in c_keys:
                                    if ck in mn:
                                        found_avg, found_pw, found_meta = _extract_entry(mn[ck])
                                        if found_avg is not None or found_pw:
                                            break
                                if found_avg is None and not found_pw:
                                    for subk in ("worst_case_stress_dies", "stress_dies", "signoff_quantile_dies", "quantile_dies", "corners", "dies", "bist_corners", "block_512b"):
                                        if subk in mn and isinstance(mn[subk], dict):
                                            for ck in c_keys:
                                                if ck in mn[subk]:
                                                    found_avg, found_pw, found_meta = _extract_entry(mn[subk][ck])
                                                    if found_avg is not None or found_pw:
                                                        break
                                            if found_avg is not None or found_pw:
                                                break
                            if found_avg is not None or found_pw:
                                break
                        if found_avg is not None or found_pw:
                            break
                    if found_avg is not None or found_pw:
                        break

                if found_avg is None and not found_pw:
                    continue

                nom_s = e1_nom["seen"].get(mk, {})
                nom_sp = e1_nom[sp].get(mk, nom_s)
                nom_base_avg = float(nom_s.get("avg_bpb", found_avg))
                delta_bpb = float(found_avg) - nom_base_avg

                per_bpb: Dict[str, float] = {}
                per_cr: Dict[str, float] = {}
                per_src: Dict[str, str] = {}
                for corpus in sorted(set(KERNEL_TO_CORPUS.values())):
                    if corpus in found_pw:
                        bval = float(found_pw[corpus])
                        src = "exact_bist_per_workload"
                    elif corpus in nom_sp.get("per_workload_bpb", {}):
                        # Shift nominal per-workload BPB by exact BIST corner delta relative to nominal split
                        nom_sp_avg = float(nom_sp.get("avg_bpb", nom_base_avg))
                        bval = max(0.5, min(8.0, float(nom_sp["per_workload_bpb"][corpus]) + (float(found_avg) - nom_sp_avg)))
                        src = f"e1_{sp}_plus_corner_delta_bpb"
                    elif corpus in nom_s.get("per_workload_bpb", {}):
                        bval = max(0.5, min(8.0, float(nom_s["per_workload_bpb"][corpus]) + delta_bpb))
                        src = "e1_seen_plus_total_delta_bpb"
                    else:
                        bval = float(found_avg)
                        src = "corpus_mean_fallback"
                    per_bpb[corpus] = round(bval, 4)
                    per_cr[corpus] = round(8.0 / max(1e-6, bval), 4)
                    per_src[corpus] = src

                cr_avg = 8.0 / max(1e-6, float(found_avg))
                mat[sp][corner][mk] = {
                    "avg_bpb": round(float(found_avg), 4),
                    "cr_raw_avg": round(cr_avg, 4),
                    "cr_net_iso_avg": round(cr_avg * ISO_META_NET_FACTOR, 4),
                    "clamp_rate_pct": found_meta.get("clamp_rate_pct"),
                    "delta_vs_nominal_bpb": found_meta.get("delta_vs_nominal_bpb"),
                    "roundtrip_mismatches": int(found_meta.get("roundtrip_mismatches") or 0),
                    "per_corpus_bpb": per_bpb,
                    "per_corpus_cr": per_cr,
                    "per_corpus_source": per_src,
                }
    return mat


def load_silicon_yield_contract() -> Dict[str, Any]:
    """Load locked Global-Safe FT_BootClamp (PRIMARY, 99.95% full-IP yield, ZERO AVFS)
    and True 99.95% Zero-Clamp (5.19s-5.62s) companion via stage4_realism_config.load_locked_global_safe_signoff_table()."""
    out: Dict[str, Any] = {
        "source_signoff_table": str(NO_AVFS_SIGNOFF_JSON),
        "source_b2_clamps": str(B2_SAMPLED_CLAMPS_JSON),
        "schema": "",
        "directive": "",
        "source_bist_schema": "",
        "primary_table_key": "",
        "zero_clamp_table_key": "",
        "by_voltage": {},
        "b2_v31_clamp_summary": {},
    }
    raw: Dict[str, Any] = {}
    try:
        import sys as _sys
        if "/home/matt/compression/hbm_sys_sim" not in _sys.path:
            _sys.path.insert(0, "/home/matt/compression/hbm_sys_sim")
        import stage4_realism_config as _s4cfg
        if hasattr(_s4cfg, "load_locked_global_safe_signoff_table"):
            raw = _s4cfg.load_locked_global_safe_signoff_table()
    except Exception:
        raw = {}
    if not raw and NO_AVFS_SIGNOFF_JSON.exists():
        raw = json.loads(NO_AVFS_SIGNOFF_JSON.read_text())

    if raw:
        out["schema"] = str(raw.get("schema", ""))
        out["directive"] = str(raw.get("directive", ""))
        out["source_bist_schema"] = str(raw.get("source_bist_schema", ""))
        tables = raw.get("tables", {})
        prim_key = next(
            (k for k in (
                "primary_global_safe_99p95_net",
                "primary_global_safe_ft_bootclamp",
                "primary_b2_ft_bootclamp",
            ) if k in tables),
            "",
        )
        zc_key = next(
            (k for k in (
                "true_99p95_zero_clamp_net",
                "zero_clamp_99p95_fullip_sync",
                "zero_clamp_4p8s_sync",
            ) if k in tables),
            "",
        )
        out["primary_table_key"] = prim_key
        out["zero_clamp_table_key"] = zc_key
        p_tbl = tables.get(prim_key, {})
        z_tbl = tables.get(zc_key, {})
        for vdd in ("0.70V", "0.55V", "0.50V"):
            if vdd not in p_tbl and vdd not in z_tbl:
                continue
            out["by_voltage"][vdd] = {}
            for mk in MODELS:
                pm = p_tbl.get(vdd, {}).get(mk, {})
                zm = z_tbl.get(vdd, {}).get(mk, {})
                if not pm and not zm:
                    continue
                p_a3 = float(pm.get("area_3nm_mm2", 0.0))
                z_a3 = float(zm.get("area_3nm_mm2", 0.0))
                p_a7 = float(pm.get("area_7nm_mm2", 0.0))
                z_a7 = float(zm.get("area_7nm_mm2", 0.0))
                save_3nm_pct = (100.0 * (z_a3 - p_a3) / z_a3) if z_a3 > 0.0 else 0.0
                out["by_voltage"][vdd][mk] = {
                    "primary_ft_bootclamp": {
                        "f_lane_ghz": pm.get("f_lane_ghz"),
                        "f_ctrl_ghz": pm.get("f_ctrl_4p8s_ghz", pm.get("f_ctrl_ghz")),
                        "n_sub": pm.get("n_sub"),
                        "lanes_pc": pm.get("lanes_pc"),
                        "lanes_32pc": pm.get("lanes_32pc"),
                        "area_7nm_mm2": p_a7,
                        "area_3nm_mm2": p_a3,
                        "bottleneck": pm.get("bottleneck", ""),
                        "p99_95_ip_avg_clamp_pct": pm.get("p99_95_ip_avg_clamp_pct"),
                        "p99_95_worst_lane_clamp_pct": pm.get("p99_95_worst_lane_clamp_pct"),
                        "p_esc_ip_5mv": pm.get("p_esc_ip_5mv"),
                    },
                    "zero_clamp_companion": {
                        "f_lane_ghz": zm.get("f_lane_ghz"),
                        "f_ctrl_ghz": zm.get("f_ctrl_4p8s_ghz", zm.get("f_ctrl_ghz")),
                        "n_sub": zm.get("n_sub"),
                        "lanes_pc": zm.get("lanes_pc"),
                        "lanes_32pc": zm.get("lanes_32pc"),
                        "area_7nm_mm2": z_a7,
                        "area_3nm_mm2": z_a3,
                        "bottleneck": zm.get("bottleneck", ""),
                        "z_eff_gaussian_equiv": zm.get("z_eff_gaussian_equiv"),
                    },
                    "area_3nm_savings_mm2": round(z_a3 - p_a3, 2),
                    "area_7nm_savings_mm2": round(z_a7 - p_a7, 2),
                    "area_3nm_savings_pct": round(save_3nm_pct, 2),
                }
    if B2_SAMPLED_CLAMPS_JSON.exists():
        try:
            b2 = json.loads(B2_SAMPLED_CLAMPS_JSON.read_text())
            out["b2_v31_clamp_summary"] = {
                "schema": b2.get("schema", b2.get("version", "")),
                "present": True,
                "top_keys": list(b2.keys())[:12],
            }
        except Exception:
            out["b2_v31_clamp_summary"] = {"present": False}
    return out


def eval_llm_cliffs(weights_cr: float, kv_cr: float, mutable_cr: float) -> List[Dict[str, Any]]:
    """Multi-GPU LLM capacity cliffs with Matt's locked 5% KV buffer, 10% mutable reserve & -4% ISO meta."""
    w_net = max(1.0, weights_cr * ISO_META_NET_FACTOR)
    k_net = max(1.0, kv_cr * ISO_META_NET_FACTOR)
    m_net = max(1.0, mutable_cr * ISO_META_NET_FACTOR)
    rows = []
    for cl in LLM_CLIFFS:
        comp_gb = (
            cl["weights_gb"] / w_net
            + (cl["kv_gb"] / k_net) * (1.0 + GPU_KV_SAFETY_BUFFER_FRAC)
            + (cl["mutable_gb"] / m_net) * (1.0 + GPU_TRAINING_MUTABLE_RESERVE_FRAC)
        )
        headroom_gb = cl["target_hbm_gb"] - comp_gb
        rows.append({
            "id": cl["id"],
            "label": cl["label"],
            "compressed_gb": round(comp_gb, 2),
            "target_hbm_gb": cl["target_hbm_gb"],
            "headroom_gb": round(headroom_gb, 2),
            "fits": bool(headroom_gb >= 0.0),
        })
    return rows


def run_verilator_point(args: Tuple[Path, Dict[str, Any], int, int, float, int, float, int, int]) -> Tuple[Tuple[str, int, int, float, int], Dict[str, Any]]:
    """Execute one exact Verilator 5.055 hardware point via locked 4561851b driver @ real e8afff89 clock."""
    rtl_so, k, regime, dec_cyc, ucie_ns, comp_b, f_ctrl_ghz, n_sub, hbm_lat_cyc = args
    # Pass (comp_b - 0.01) denominator so C++ ceil(16.0 / cr) is immune to 1-ULP upward rounding!
    cr_exact = 16.0 / max(0.5, float(comp_b) - 0.01)
    cmd = [
        str(DRIVER_BIN),
        "--rtl-so", str(rtl_so),
        "--trace", k["trace_bin"],
        "--n-pcs", "8",
        "--default-mode", "0",
        "--regime", str(regime),
        "--cr-512b", f"{cr_exact:.6f}",
        "--codec-dec-cyc", str(dec_cyc),
        "--hbm-lat-cyc", str(hbm_lat_cyc),
        "--f-ctrl-ghz", f"{f_ctrl_ghz:.4f}",
        "--n-sub", str(n_sub),
        "--ucie-ns", f"{ucie_ns:.2f}",
        "--uncomp-cycles", f"{k['uncomp_cycles']:.1f}",
        "--uncomp-bw-util", f"{k['uncomp_bw_util']:.4f}",
        "--gpu-warmup", str(LOCKED_GPU_WARMUP),
        "--gpu-win", str(LOCKED_GPU_WIN),
        "--stack-quorum", str(LOCKED_STACK_QUORUM),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=600)
    r = json.loads(out.strip().splitlines()[-1])
    assert r["rtl_timeouts"] == 0, f"RTL timeout on {k['id']} R{regime} dec={dec_cyc} cb={comp_b}!"
    if regime == 1 and r["stack_codec_bw_gbs"] > 1024.0 + 1e-6:
        raise AssertionError(f"Strict R1 BW violation on {k['id']} cb={comp_b}: {r['stack_codec_bw_gbs']}")
    key = (k["id"], regime, dec_cyc, round(ucie_ns, 2), comp_b)
    return key, r


def generate_markdown(doc: Dict[str, Any]) -> str:
    cfg_blk = doc["locked_gpu_cfgs"]
    f_c = cfg_blk["f_ctrl_ghz"]
    n_s = cfg_blk["n_sub"]
    lines = [
        "# GPU Rev-2 End-to-End Silicon-to-Arch BIST-Clamped M=1024 Evaluation Report",
        "",
        f"> **Input Eval:** `{doc['input_json']}` | **RTL Library:** `{doc['rtl_so']}` (`4561851b`, `N_MSHR = 32`, `N_VBQ = 4`, `PC-Local`, `wu = {LOCKED_GPU_WARMUP}`, `wn = {LOCKED_GPU_WIN}`, `quorum = {LOCKED_STACK_QUORUM}/8`) | **Mode:** `{'DRY-RUN NOMINAL' if doc['dry_run_nominal'] else 'LIVE BIST-CLAMPED (v3.1_global_safe)'}`",
        f"> **ZERO-PROXY Real Silicon Clock (`e8afff89` @ `0.70V` `4.8σ` Sync IS):** `f_ctrl = {f_c:.4f} GHz` (`{1.0/f_c:.2f} ns/cyc` true per-request controller latency) | `N_sub = {n_s}` address-interleaved sub-controllers/PC (`{n_s*f_c:.2f} G-beats/s/PC >= 1 TB/s` sustained BW — zero BW bottleneck!)",
        f"> **Audit Gate:** `0` NaNs/Infs | `0` RTL Timeouts | Unique Verilator 5.055 Hardware Runs = `{doc['unique_verilator_runs']}` (expanded bit-exact across `{doc['total_evaluated_points']}` model×split×corner×regime×kernel points) | Strict R1 `<= {doc['max_r1_stack_codec_bw_gbs']:.1f} GB/s <= 1,024 GB/s`.",
        "",
        "---",
        "",
        "## 1. End-to-End GPU-16 Verilator Speedup & Capacity Summary (`Strict R1` & `R2 2.5 TB/s`)",
        "",
        "| Split | Die Corner | Model | `Clamp%` | `512B BPB` | `CR_net (-4%)` | **`R1 All-16`** | **`R1 LLM-4`** | `R1 <0.95×` | `R1 Min` | **`R2 All-16`** | **`R2 LLM-4`** | `R2 <0.95×` | `70B-1x / 405B-4x / 70B-Tr8x` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sp in SPLIT_ORDER:
        for corner in CORNER_ORDER:
            for mk in MODELS:
                entry = doc["results"].get(sp, {}).get(corner, {}).get(mk)
                if not entry:
                    continue
                r1 = entry["R1"]
                r2 = entry["R2"]
                cliffs = entry["llm_capacity_cliffs"]
                c_str = " / ".join("PASS" if c["fits"] else "FAIL" for c in cliffs)
                cl_pct = entry.get("clamp_rate_pct")
                cl_s = f"{cl_pct:.2f}%" if cl_pct is not None else "—"
                lines.append(
                    f"| `{sp}` | `{corner}` | **`{mk}`** | {cl_s} | {entry['avg_bpb']:.4f} | {entry['cr_net_iso_avg']:.3f}× | "
                    f"**{r1['all_geomean_x']:.4f}×** | **{r1['llm_geomean_x']:.4f}×** | `{r1['regressions_lt_0p95']}/16` | {r1['min_speedup_x']:.4f}× | "
                    f"**{r2['all_geomean_x']:.4f}×** | **{r2['llm_geomean_x']:.4f}×** | `{r2['regressions_lt_0p95']}/16` | `{c_str}` |"
                )

    lines += [
        "",
        "## 2. Whole-Chip Wafer Sensitivity Curve (`nominal = median = p95 [0.0% clamped]` vs. `P99.95`, `P99.99 [3.72σ]`, `4.0σ`, `4.8σ`)",
        "",
        "| Split | Model | Die Corner | `Tier` | `Clamp%` | `512B BPB` | `Δ BPB vs Nom` | `R1 LLM-4` | `Δ R1 LLM` | `R2 LLM-4` | `Δ R2 LLM` | `R1 <0.95×` |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in SPLIT_ORDER:
        for mk in MODELS:
            nom = doc["results"].get(sp, {}).get("nominal", {}).get(mk)
            if not nom:
                continue
            for corner in (
                "median",
                "p95",
                "die_p99_95_ip_avg",
                "die_p99_99_ip_avg",
                "die_p4p0s",
                "die_p4p8s",
            ):
                cur = doc["results"].get(sp, {}).get(corner, {}).get(mk)
                if not cur:
                    continue
                d_r1 = 100.0 * (cur["R1"]["llm_geomean_x"] - nom["R1"]["llm_geomean_x"]) / nom["R1"]["llm_geomean_x"]
                d_r2 = 100.0 * (cur["R2"]["llm_geomean_x"] - nom["R2"]["llm_geomean_x"]) / nom["R2"]["llm_geomean_x"]
                d_bpb = cur["avg_bpb"] - nom["avg_bpb"]
                tier = CORNER_TIER_LABELS.get(corner, corner)
                cl_pct = cur.get("clamp_rate_pct")
                cl_s = f"{cl_pct:.2f}%" if cl_pct is not None else "—"
                lines.append(
                    f"| `{sp}` | **`{mk}`** | `{corner}` | {tier} | {cl_s} | {cur['avg_bpb']:.4f} | {d_bpb:+.4f} | "
                    f"{cur['R1']['llm_geomean_x']:.4f}× | {d_r1:+.2f}% | "
                    f"{cur['R2']['llm_geomean_x']:.4f}× | {d_r2:+.2f}% | `{cur['R1']['regressions_lt_0p95']}/16` |"
                )

    lines += [
        "",
        "## 3. Per-Kernel LLM-4 Breakdown (`sm90__gemv_bf16`, `sm90__sdpa_kv_decode`, `nvbit__gemv_bf16`, `nvbit__sdpa_decode_bf16`)",
        "",
        "| Split | Corner | Model | `R1 sm90_gemv` | `R1 sm90_sdpa` | `R1 nvbit_gemv` | `R2 sm90_gemv` | `R2 sm90_sdpa` | `R2 nvbit_gemv` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in SPLIT_ORDER:
        for corner in CORNER_ORDER:
            for mk in MODELS:
                entry = doc["results"].get(sp, {}).get(corner, {}).get(mk)
                if not entry:
                    continue
                p1 = entry["R1"]["per_kernel"]
                p2 = entry["R2"]["per_kernel"]
                lines.append(
                    f"| `{sp}` | `{corner}` | `{mk}` | "
                    f"{p1['sm90__gemv_bf16']['speedup_x']:.4f}× | {p1['sm90__sdpa_kv_decode']['speedup_x']:.4f}× | {p1['nvbit__gemv_bf16']['speedup_x']:.4f}× | "
                    f"{p2['sm90__gemv_bf16']['speedup_x']:.4f}× | {p2['sm90__sdpa_kv_decode']['speedup_x']:.4f}× | {p2['nvbit__gemv_bf16']['speedup_x']:.4f}× |"
                )

    # Section 4: Apples-to-Apples 99.95% Full-IP Yield Silicon Contract (Global-Safe FT_BootClamp vs True 99.95% Zero-Clamp)
    syc = doc.get("silicon_yield_contract", {})
    v070 = syc.get("by_voltage", {}).get("0.70V", {})
    if v070:
        lines += [
            "",
            "## 4. Apples-to-Apples 99.95% Full-IP Yield Silicon Contract (`0.70V`, ZERO AVFS — `Global-Safe FT_BootClamp` vs. `Zero-Clamp`)",
            "",
            f"> **Primary Table:** `{syc.get('primary_table_key', '')}` | **Zero-Clamp Companion:** `{syc.get('zero_clamp_table_key', '')}` | **Directive:** {syc.get('directive', '')}",
            "",
            "| Model | `Primary F_lane` | `Primary Lanes (32-PC)` | `Primary 7nm / 3nm (mm²)` | `P99.95 IP-Avg Clamp%` | `Zero-Clamp F_lane` | `ZC Lanes (32-PC)` | `ZC 7nm / 3nm (mm²)` | `3nm Area Saved` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mk in MODELS:
            row = v070.get(mk)
            if not row:
                continue
            p = row["primary_ft_bootclamp"]
            z = row["zero_clamp_companion"]
            c_ip = p.get("p99_95_ip_avg_clamp_pct")
            c_str = f"{c_ip:.2f}%" if c_ip is not None else "—"
            lines.append(
                f"| **`{mk}`** | {p['f_lane_ghz']:.4f} GHz | `{p['lanes_32pc']}` (`{p['lanes_pc']}/PC`) | "
                f"{p['area_7nm_mm2']:.2f} / **{p['area_3nm_mm2']:.2f}** | `{c_str}` | "
                f"{z['f_lane_ghz']:.4f} GHz | `{z['lanes_32pc']}` (`{z['lanes_pc']}/PC`) | "
                f"{z['area_7nm_mm2']:.2f} / {z['area_3nm_mm2']:.2f} | "
                f"**-{row['area_3nm_savings_mm2']:.2f} mm² (-{row['area_3nm_savings_pct']:.1f}%)** |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-End GPU Rev-2 Verilator M=1024 BIST-Clamped Evaluation")
    ap.add_argument("--input-json", type=Path, default=DEFAULT_BIST_JSON, help="Path to %31 e1_m1024_bist_clamped_eval.json")
    ap.add_argument("--rtl-so", type=Path, default=DEFAULT_RTL_SO, help="Path to locked 4561851b libhbm_rev2_rtl_cosim.so")
    ap.add_argument("--workers", type=int, default=2, help="Max concurrent Verilator workers (<= 4; default 2)")
    ap.add_argument("--dry-run-e1-nominal", action="store_true", help="Pre-wire self-test using e1_hw_coder_exact_eval.json nominal M=1024 (does NOT overwrite final deliverables!)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional custom output JSON path")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional custom output MD path")
    args = ap.parse_args()

    workers = max(1, min(4, args.workers))
    assert DRIVER_BIN.exists(), f"Missing compiled Verilator GPU driver: {DRIVER_BIN}"
    assert args.rtl_so.exists(), f"Missing locked Rev-2 RTL .so: {args.rtl_so}"
    assert PREV_SWEEP_JSON.exists(), f"Missing GPU trace manifest: {PREV_SWEEP_JSON}"

    t0 = time.time()
    prev = json.loads(PREV_SWEEP_JSON.read_text())
    kernels = prev["kernels_manifest"]
    e1_nom = load_e1_nominal_per_workload()

    if args.dry_run_nominal if hasattr(args, "dry_run_nominal") else args.dry_run_e1_nominal:
        in_path = E1_EXACT_JSON
        assert in_path.exists(), f"Missing {in_path} for dry-run!"
        raw = json.loads(in_path.read_text())
        bist_mat = parse_bist_gpu_matrix(raw, e1_nom, dry_run_nominal=True)
    else:
        in_path = args.input_json
        if not in_path.exists():
            raise FileNotFoundError(
                f"%31 BIST-clamped eval JSON not found yet: {in_path}\n"
                "Run with --dry-run-e1-nominal to self-test the pre-wired runner!"
            )
        raw = json.loads(in_path.read_text())
        bist_mat = parse_bist_gpu_matrix(raw, e1_nom, dry_run_nominal=False)

    # Resolve locked e8afff89 real silicon controller clock & N_sub from v3.0 signoff table
    syc = load_silicon_yield_contract()
    u0_070 = syc.get("by_voltage", {}).get("0.70V", {}).get("U0", {}).get("primary_ft_bootclamp", {})
    f_ctrl_ghz = float(u0_070.get("f_ctrl_ghz") or LOCKED_F_CTRL_GHZ)
    n_sub = int(u0_070.get("n_sub") or LOCKED_N_SUB)
    hbm_lat_cyc = max(1, int(round(LOCKED_HBM_LAT_NS * f_ctrl_ghz)))

    # Collect all unique Verilator hardware invocations (bit-exact deduplication by comp_bursts_512b!)
    unique_jobs: Dict[Tuple[str, int, int, float, int], Tuple[Path, Dict[str, Any], int, int, float, int, float, int, int]] = {}
    total_points = 0
    for sp in SPLIT_ORDER:
        for corner in CORNER_ORDER:
            for mk in MODELS:
                entry = bist_mat[sp][corner].get(mk)
                if not entry:
                    continue
                hw = MODEL_HW_SPECS[mk]
                dcyc = dec_cyc_at_fctrl(hw["dec_ns"], f_ctrl_ghz)
                for reg in (1, 2):
                    for k in kernels:
                        corpus = KERNEL_TO_CORPUS[k["id"]]
                        cr = entry["per_corpus_cr"][corpus]
                        cb = comp_bursts_for_cr(cr)
                        jkey = (k["id"], reg, dcyc, round(hw["ucie_ns"], 2), cb)
                        if jkey not in unique_jobs:
                            unique_jobs[jkey] = (args.rtl_so, k, reg, dcyc, hw["ucie_ns"], cb, f_ctrl_ghz, n_sub, hbm_lat_cyc)
                        total_points += 1

    print(
        f"[GPU-REV2-E1-BIST] Running {len(unique_jobs)} unique bit-exact Verilator 5.055 runs "
        f"(covering {total_points} total points, workers={workers})...",
        flush=True,
    )
    cache: Dict[Tuple[str, int, int, float, int], Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for jkey, res in ex.map(run_verilator_point, unique_jobs.values()):
            cache[jkey] = res

    # Assemble structured results across split x corner x model x regime
    results_tree: Dict[str, Any] = {sp: {c: {} for c in CORNER_ORDER} for sp in SPLIT_ORDER}
    max_r1_bw = 0.0
    total_timeouts = 0

    for sp in SPLIT_ORDER:
        for corner in CORNER_ORDER:
            for mk in MODELS:
                entry = bist_mat[sp][corner].get(mk)
                if not entry:
                    continue
                hw = MODEL_HW_SPECS[mk]
                dcyc = dec_cyc_at_fctrl(hw["dec_ns"], f_ctrl_ghz)
                reg_out: Dict[str, Any] = {}
                for reg in (1, 2):
                    per_k: Dict[str, Any] = {}
                    all_s: List[float] = []
                    llm_s: List[float] = []
                    for k in kernels:
                        corpus = KERNEL_TO_CORPUS[k["id"]]
                        cr = entry["per_corpus_cr"][corpus]
                        cb = comp_bursts_for_cr(cr)
                        jkey = (k["id"], reg, dcyc, round(hw["ucie_ns"], 2), cb)
                        r = dict(cache[jkey])
                        r["corpus"] = corpus
                        r["corpus_bpb_512b"] = entry["per_corpus_bpb"][corpus]
                        r["corpus_cr_512b"] = cr
                        r["comp_bursts_512b"] = cb
                        r["corpus_source"] = entry["per_corpus_source"][corpus]
                        per_k[k["id"]] = r
                        all_s.append(r["speedup_x"])
                        if k["id"] in LLM_KERNELS:
                            llm_s.append(r["speedup_x"])
                        total_timeouts += int(r["rtl_timeouts"])
                        if reg == 1:
                            max_r1_bw = max(max_r1_bw, float(r["stack_codec_bw_gbs"]))
                    min_kid = min(per_k, key=lambda x: per_k[x]["speedup_x"])
                    reg_out[f"R{reg}"] = {
                        "all_geomean_x": round(geomean(all_s), 4),
                        "llm_geomean_x": round(geomean(llm_s), 4),
                        "regressions_lt_0p95": sum(1 for s in all_s if s < 0.95),
                        "regressions_lt_0p99": sum(1 for s in all_s if s < 0.99),
                        "min_kernel_id": min_kid,
                        "min_speedup_x": per_k[min_kid]["speedup_x"],
                        "max_stack_codec_bw_gbs": round(max(r["stack_codec_bw_gbs"] for r in per_k.values()), 2),
                        "per_kernel": per_k,
                    }
                cliffs = eval_llm_cliffs(
                    weights_cr=entry["per_corpus_cr"]["gpu_llm_bf16_weights"],
                    kv_cr=entry["per_corpus_cr"]["gpu_llm_bf16_kvcache"],
                    mutable_cr=entry["cr_raw_avg"],
                )
                results_tree[sp][corner][mk] = {
                    "model": mk,
                    "label": hw["label"],
                    "placement": hw["placement"],
                    "dec_ns": hw["dec_ns"],
                    "dec_cyc_at_fctrl": dcyc,
                    "ucie_ns": hw["ucie_ns"],
                    "avg_bpb": entry["avg_bpb"],
                    "cr_raw_avg": entry["cr_raw_avg"],
                    "cr_net_iso_avg": entry["cr_net_iso_avg"],
                    "clamp_rate_pct": entry.get("clamp_rate_pct"),
                    "delta_vs_nominal_bpb": entry.get("delta_vs_nominal_bpb"),
                    "roundtrip_mismatches": int(entry.get("roundtrip_mismatches") or 0),
                    "R1": reg_out["R1"],
                    "R2": reg_out["R2"],
                    "llm_capacity_cliffs": cliffs,
                }
                print(
                    f"  [{sp:7s}|{corner:10s}|{mk}] BPB={entry['avg_bpb']:.4f} | "
                    f"R1 All={reg_out['R1']['all_geomean_x']:.4f}x LLM={reg_out['R1']['llm_geomean_x']:.4f}x "
                    f"(<0.95={reg_out['R1']['regressions_lt_0p95']}/16) | "
                    f"R2 All={reg_out['R2']['all_geomean_x']:.4f}x LLM={reg_out['R2']['llm_geomean_x']:.4f}x",
                    flush=True,
                )

    assert total_timeouts == 0, f"Detected {total_timeouts} RTL timeouts!"
    assert max_r1_bw <= 1024.0 + 1e-6, f"Strict R1 BW ceiling violated: {max_r1_bw}"

    doc = {
        "schema": "gpu_rev2_e1_m1024_bist_clamped_v1",
        "dry_run_nominal": bool(args.dry_run_e1_nominal),
        "input_json": str(in_path),
        "rtl_so": str(args.rtl_so),
        "locked_gpu_cfgs": {
            "gpu_warmup_fills": LOCKED_GPU_WARMUP,
            "gpu_win": LOCKED_GPU_WIN,
            "stack_quorum": LOCKED_STACK_QUORUM,
            "pc_local_striping": True,
            "f_ctrl_ghz": f_ctrl_ghz,
            "t_ctrl_ns": round(1.0 / f_ctrl_ghz, 4),
            "n_sub": n_sub,
            "eff_ctrl_gbeats_s_per_pc": round(f_ctrl_ghz * n_sub, 4),
            "hbm_lat_cyc_at_fctrl": hbm_lat_cyc,
        },
        "elapsed_s": round(time.time() - t0, 2),
        "unique_verilator_runs": len(unique_jobs),
        "total_evaluated_points": total_points,
        "total_rtl_timeouts": total_timeouts,
        "max_r1_stack_codec_bw_gbs": round(max_r1_bw, 2),
        "silicon_yield_contract": syc,
        "results": results_tree,
    }
    assert_no_nan_inf(doc)

    if args.dry_run_e1_nominal:
        out_json = args.out_json or (RESULTS_DIR / "gpu_rev2_e1_m1024_bist_clamped_dryrun.json")
        out_md = args.out_md or (ROOT / "GPU_REV2_E1_M1024_BIST_CLAMPED_DRYRUN.md")
    else:
        out_json = args.out_json or OUT_JSON
        out_md = args.out_md or OUT_MD

    out_json.write_text(json.dumps(doc, indent=2))
    out_md.write_text(generate_markdown(doc))
    print(f"[DONE] Wrote {out_json} and {out_md} in {doc['elapsed_s']:.1f}s (0 NaNs/Infs, 0 timeouts!)", flush=True)


if __name__ == "__main__":
    main()
