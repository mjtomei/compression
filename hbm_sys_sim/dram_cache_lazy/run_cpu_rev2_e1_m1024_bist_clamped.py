#!/usr/bin/env python3
"""Pre-Wired End-to-End Silicon-to-Arch Runner: E1 M=1024 BIST-Clamped BSIM4 Die-Yield CPU Rev-2 Matrix.

Consumes %31's `results/e1_m1024_bist_clamped_eval.json` (ALL 5 models U0..D5 x Seen & Held-Out x CPU-21
under exact %52 K=20 BSIM4 BIST clamp masks: Nominal / Median / P95 / Worst Slow Die) and evaluates
closed-loop 64-core O3 CPU performance via the locked Rev-2 Verilator 5.055 Scaled-DBC driver:
  - Locked RTL   : pc_hbm3e_ctrl_rev2.v (sha256 9ea53754, N_MSHR=32, N_VBQ=4, pure 512B)
  - Locked Bridge: libhbm_rev2_rtl_cosim.so (sha256 c3602a4b, Bridge-R2-04a/04b strict 32 KB/set)
  - Scaled-DBC   : active_recs=4096, max_rtl_pcs=4 (128 KB real DBC = 1.56-1.91% of HBM, 4KB-coherent PC routing)
  - Backing Tiers: Local DDR5 (100 ns RTT, 256 GB/s) & Pooled CXL 3.0 (300 ns RTT, 64 GB/s) @ 2.0x oversub
  - Shared Fixed Baselines (run once per WL x Backing): Uncomp_DM_1w64B_SD & Uncomp_Q4_64T

ZERO overwrites of any prior report/JSON! Writes ONLY:
  - /home/matt/compression/results/cpu_rev2_e1_m1024_bist_clamped.json
  - /home/matt/compression/CPU_REV2_E1_M1024_BIST_CLAMPED_REPORT.md
  - /home/matt/compression/results/.cpu_rev2_e1_m1024_bist_clamped_done
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR.parent))  # /home/matt/compression/hbm_sys_sim for stage4_realism_config

import stage4_realism_config as s4cfg
from run_cpu_rev2_4561851b_unified_all21 import (
    ALL_21_WLS,
    BACKING_TIERS,
    DRIVER_SO,
    PAGE_DISTS,
    ROOT,
    RTL_SO_PATH,
    RTL_V_PATH,
    TRACES_NPZ,
    Rev2Stage1RtlCosimOutput,
    make_loo_burst_cdf_512,
    out_to_dict,
    sha256_file,
)
from run_cpu_rev2_scaled_dbc_all21_2x import get_lib_ex, gmean

DEFAULT_EVAL_JSON = s4cfg.E1_M1024_BIST_CLAMPED_EVAL_JSON
BIST_CLAMPS_JSON = s4cfg.B2_BIST_SAMPLED_CHIPS_JSON
NO_AVFS_SIGNOFF_JSON = ROOT / "results/no_avfs_sync_b2_a8_b10_signoff_table.json"
OUT_JSON = ROOT / "results/cpu_rev2_e1_m1024_bist_clamped.json"
OUT_MD = ROOT / "CPU_REV2_E1_M1024_BIST_CLAMPED_REPORT.md"
SENTINEL = ROOT / "results/.cpu_rev2_e1_m1024_bist_clamped_done"
CKPT_DIR = Path("/home/matt/.gemini/antigravity-cli/brain/ab460672-525d-44a2-b4e7-6c6d0143c9de/scratch/rev2_e1_bist_ckpt")

# Locked 0.70V NO-AVFS Global-Safe + Real e8afff89 Silicon Controller Clock (0.4535 GHz, N_sub=3)
# (canonical_tag, short_tag, label, f_ctrl_ghz_default, dec_ns, ucie_ns)
DEFAULT_F_CTRL_GHZ = 0.4535  # Real hardened e8afff89 0.70V 4.8s Sync IS (2.205 ns/cyc; 0.597 GHz TT ref)
DEFAULT_N_SUB = 3            # N_sub=3 address-interleaved sub-controllers/PC (3 x 0.4535 = 1.36 G-beats/s/PC >= 1 TB/s)
DEFAULT_N_RTL_INSTS = 6      # 2 PCs x N_sub=3 = 6 real Verilated sub-controllers (192 KB DBC = 2.3-2.8% of HBM!)

MODEL_SPECS: list[tuple[str, str, str, float, float, float]] = [
    ("U0_K2_1L",         "U0", "#1 U0 K2-1L (0.70V On-Chip, 14ns, 0ns UCIe)",    DEFAULT_F_CTRL_GHZ, 14.0, 0.0),
    ("D1_K2_2L_6KB",     "D1", "#5a D1 K2-2L (0.70V On-Chip, 20ns, 0ns UCIe)",   DEFAULT_F_CTRL_GHZ, 20.0, 0.0),
    ("D2_Dense_1L_HFV3", "D2", "#5c D2 Dense-1L (0.70V Chiplet, 30ns, 4ns)",    DEFAULT_F_CTRL_GHZ, 30.0, 4.0),
    ("D3_Dense_1L_d162", "D3", "#6a D3 Dense-1L (0.70V Chiplet, 32ns, 4ns)",    DEFAULT_F_CTRL_GHZ, 32.0, 4.0),
    ("D5_Dense_1L_d384", "D5", "#6c D5 Dense-1L (0.70V Chiplet, 32ns, 4ns)",    DEFAULT_F_CTRL_GHZ, 32.0, 4.0),
]
MODEL_BY_ALIAS: dict[str, tuple[str, str, str, float, float, float]] = {}
for spec in MODEL_SPECS:
    MODEL_BY_ALIAS[spec[0].lower()] = spec
    MODEL_BY_ALIAS[spec[1].lower()] = spec

DIE_CORNER_ORDER = list(s4cfg.DIE_CORNER_ORDER)
DIE_CORNERS = DIE_CORNER_ORDER
DIE_ALIASES = {
    "nominal":           ("nominal", "nom", "unclamped", "ideal", "baseline", "no_clamp", "bist_nominal", "0pct"),
    "median":            ("median", "med", "p50", "typical", "typ", "die_median", "50th"),
    "p95":               ("p95", "95th", "pct95", "die_p95", "p95_slow", "slow_p95"),
    "die_p99_95_ip_avg": ("die_p99_95_ip_avg", "p99_95_ip_avg", "p99_95_avg", "die_p99_95_avg", "p99_95", "die_p99_95"),
    "die_p99_99_ip_avg": ("die_p99_99_ip_avg", "p99_99_ip_avg", "p99_99_avg", "die_p99_99_avg", "p99_99", "die_p99_99", "3p72s"),
    "die_p4p0s":         ("die_p4p0s", "p4p0s", "4p0s", "4.0s", "4p0sigma", "4.0sigma"),
    "die_p4p8s":         ("die_p4p8s", "p4p8s", "4p8s", "4.8s", "4p8sigma", "4.8sigma", "x7p93e-7", "signoff_4p8s"),
}

SPLIT_ALIASES = {
    "seen":    ("seen", "seen_cpu", "e1_seen_cpu", "cpu_seen", "in_dist", "train_seen"),
    "heldout": ("heldout", "held_out", "heldout_cpu", "cpu_heldout", "loo", "loo21", "e1_heldout_fold0_cpu", "heldout_fold0", "unseen"),
}


def _match_key(d: dict[str, Any], aliases: tuple[str, ...]) -> str | None:
    low_map = {str(k).lower(): k for k in d.keys()}
    for a in aliases:
        if a in low_map:
            return low_map[a]
    for k_low, k_orig in low_map.items():
        for a in aliases:
            if a in k_low:
                return k_orig
    return None


def _extract_bpb_map_from_node(node: Any, wls: list[str]) -> tuple[dict[str, float], str] | None:
    """Extract {wl: bpb_512b} from a leaf or subtree of %31's E1 JSON."""
    if node is None:
        return None
    if isinstance(node, (int, float)):
        v = float(node)
        if 0.05 <= v <= 16.0:
            return ({w: v for w in wls}, "scalar_model_bpb")
        return None
    if not isinstance(node, dict):
        return None

    # 1) Direct per-workload dict (e.g. per_workload_bpb / per_workload / workloads / direct wl keys)
    for subk in ("per_workload_bpb", "per_workload_512b_bpb", "per_workload", "workloads", "by_workload"):
        if subk in node and isinstance(node[subk], dict):
            sub = node[subk]
            out: dict[str, float] = {}
            for w in wls:
                if w not in sub:
                    continue
                val = sub[w]
                if isinstance(val, (int, float)):
                    out[w] = float(val)
                elif isinstance(val, dict):
                    for bk in ("bpb_512b", "nib_m1024_bpb", "m1024_bpb", "bpb", "hw_bpb", "clamped_bpb"):
                        if bk in val and isinstance(val[bk], (int, float)):
                            out[w] = float(val[bk])
                            break
            if len(out) == len(wls):
                return (out, f"exact_{subk}_{len(out)}wl")
            if len(out) >= 1:
                # Exact subset (e.g., Fold-0 5-WL held-out): preserve ONLY real evaluated workloads (zero synthetic padding!)
                return (out, f"exact_subset_{subk}_{len(out)}wl")

    # Direct {wl: float} mapping at current level
    direct_hits = [w for w in wls if w in node and isinstance(node[w], (int, float))]
    if len(direct_hits) >= 1:
        out = {w: float(node[w]) for w in direct_hits}
        tag = "exact_direct" if len(out) == len(wls) else f"exact_subset_direct_{len(out)}wl"
        return (out, tag)

    # 2) Recurse cleanly into known E1 512B / M=1024 subtrees
    for container in ("block_512b", "512b", "nib_m1024", "m1024", "hw_m1024", "repaired_m1024", "int4", "primary", "results_by_emb"):
        if container in node and isinstance(node[container], dict):
            if container == "results_by_emb":
                for emb in ("int4", "int8", "float"):
                    if emb in node[container]:
                        res = _extract_bpb_map_from_node(node[container][emb], wls)
                        if res is not None:
                            return res
            else:
                res = _extract_bpb_map_from_node(node[container], wls)
                if res is not None:
                    return res

    # 3) Fallback to aggregate model-level 512B bpb scalar if present
    for bk in (
        "nib_m1024_bpb_512b", "m1024_bpb_512b", "bpb_512b", "avg_21_all_bpb",
        "avg_bpb_512b", "avg_bpb", "mean_bpb_512b", "mean_bpb", "bpb",
    ):
        if bk in node and isinstance(node[bk], (int, float)):
            v = float(node[bk])
            if 0.05 <= v <= 16.0:
                return ({w: v for w in wls}, f"agg_{bk}")

    return None


def parse_e1_bist_eval_json(eval_path: Path, models: list[str], splits: list[str], dies: list[str], wls: list[str]) -> dict:
    """Flexible loader supporting any nesting of (corpus/split/model/die) in %31's E1 BIST eval JSON."""
    raw = json.loads(eval_path.read_text())
    parsed: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    pd_npz = np.load(PAGE_DISTS)

    # Prioritize Matt's single conservative envelope container `worst_op_point_envelope` + CPU subtrees
    root_candidates = []
    for ck in ("worst_op_point_envelope", "envelopes", "conservative_envelope", "cpu", "cpu_21", "cpu21", "results", "evaluations", "models", "parts", "summary_tables"):
        if ck in raw and isinstance(raw[ck], dict):
            root_candidates.append(raw[ck])
            for sub_c in ("cpu", "cpu_21", "worst_op_point_envelope"):
                if sub_c in raw[ck] and isinstance(raw[ck][sub_c], dict):
                    root_candidates.append(raw[ck][sub_c])
    root_candidates.append(raw)

    def find_cell(m_canon: str, m_short: str, split: str, die: str) -> tuple[dict[str, float], str] | None:
        m_aliases = (m_canon.lower(), m_short.lower())
        s_aliases = SPLIT_ALIASES[split]
        d_aliases = DIE_ALIASES[die]
        # Try all 6 possible nesting orders among (split, model, die)
        orders = [
            ("split", "model", "die"),
            ("model", "split", "die"),
            ("die", "split", "model"),
            ("die", "model", "split"),
            ("model", "die", "split"),
            ("split", "die", "model"),
        ]
        alias_map = {"model": m_aliases, "split": s_aliases, "die": d_aliases}
        for root in root_candidates:
            for order in orders:
                cur: Any = root
                ok = True
                for dim in order:
                    if not isinstance(cur, dict):
                        ok = False
                        break
                    # Unwrap intermediate wrappers (including explicit worst_case_stress_dies!) if present
                    k = _match_key(cur, alias_map[dim])
                    if k is None:
                        for wrap in (
                            "worst_op_point_envelope", "envelopes", "models", "codecs", "dies", "corners", "die_corners",
                            "signoff_quantile_dies", "quantile_dies", "signoff_dies", "px_dies",
                            "worst_case_stress_dies", "stress_dies", "wc_dies", "typical_dies", "k20_dies",
                            "splits", "cpu", "cpu_21", "block_512b",
                        ):
                            if wrap in cur and isinstance(cur[wrap], dict):
                                k2 = _match_key(cur[wrap], alias_map[dim])
                                if k2 is not None:
                                    cur = cur[wrap]
                                    k = k2
                                    break
                    if k is None:
                        ok = False
                        break
                    cur = cur[k]
                if ok:
                    res = _extract_bpb_map_from_node(cur, wls)
                    if res is not None:
                        return res
        return None

    missing = []
    for m_canon in models:
        spec = MODEL_BY_ALIAS[m_canon.lower()]
        mc, ms = spec[0], spec[1]
        parsed[mc] = {}
        for split in splits:
            parsed[mc][split] = {}
            for die in dies:
                res = find_cell(mc, ms, split, die)
                if res is None:
                    missing.append((mc, split, die))
                    continue
                bpb_map, src = res
                # If only a model-level aggregate scalar was reported, scale each WL's Seen 512B shape
                # proportionally so the 21-WL mean matches the exact BIST-clamped bpb_512b!
                if src.startswith("agg_") or src == "scalar_model_bpb":
                    tgt_mean = float(np.mean(list(bpb_map.values())))
                    base_bpbs = {w: float(pd_npz[f"{mc}__{w}__512b"].mean()) / 64.0 for w in wls}
                    base_mean = max(1e-6, float(np.mean(list(base_bpbs.values()))))
                    ratio = tgt_mean / base_mean
                    bpb_map = {w: min(8.0, max(0.125, base_bpbs[w] * ratio)) for w in wls}
                    src = f"{src}__wl_shape_scaled"
                parsed[mc][split][die] = {
                    "bpb_512b_by_wl": bpb_map,
                    "mean_bpb_512b": round(float(np.mean(list(bpb_map.values()))), 4),
                    "mean_cr_512b": round(8.0 / max(1e-6, float(np.mean(list(bpb_map.values())))), 3),
                    "source": src,
                }
    return {"cells": parsed, "missing": missing, "eval_schema": raw.get("schema", "unknown")}


def eval_baselines_one_wl(args_tuple: tuple[str, int, int, float]) -> tuple[str, dict]:
    """Run the two fixed uncompressed baselines (DM 1w_64B+SD & Uncomp_Q4_64T) once per WL at exact f_ctrl_ghz."""
    wl, active_recs, max_rtl_pcs, f_ctrl_ghz = args_tuple
    try:
        os.nice(10)
    except OSError:
        pass
    lib = get_lib_ex()
    tr = np.load(TRACES_NPZ)
    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(tr[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(tr[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(tr[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))

    sub = all_a[:, :active_recs]
    u_512b = int(len(np.unique(sub >> np.uint64(9))))
    u_4kb = int(len(np.unique(sub >> np.uint64(12))))
    sec_per_4k = float(u_512b) / max(1.0, float(u_4kb))

    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))
    cdf_uncomp = np.full(1024, 16, dtype=np.uint16)

    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    bk_out = {}
    for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in BACKING_TIERS:
        bmap = {}
        for ckey, mode_cfg, dec_ns, ucie_ns, r1_bus in [
            ("Uncomp_DM_1w64B_SD", 0, 30.0, 0.0, 0),
            ("Uncomp_Q4_64T",      1,  4.0, 4.0, 1),
        ]:
            out = Rev2Stage1RtlCosimOutput()
            rc = lib.run_cpu_rev2_stage1_rtl_cosim_ex(
                rtl_so_b, p_a, p_w, p_b, p_z,
                n_cores, seg_len, active_recs, exp_inst,
                mode_cfg, 0, 2.0, bw_gbs, rtt_ns, f_ctrl_ghz, dec_ns, ucie_ns, r1_bus, 1,
                cdf_uncomp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf_uncomp),
                42, max_rtl_pcs, ctypes.byref(out),
            )
            assert rc == 0, f"Baseline rc={rc} on {wl}/{bkey}/{ckey}"
            d = out_to_dict(out)
            assert d["rtl_timeouts"] == 0 and d["hw_n_mshr"] == 32
            assert d["codec_clk_en_wall_pct"] == 0.0 and d["total_codec_clk_en_cyc"] == 0
            if ckey == "Uncomp_Q4_64T":
                assert d["lazy_comp_triggers"] == 0 and d["way_comp_non_dbc_hit_pct"] == 0.0
            assert d["backing_rd_bw_gbs"] <= bw_cap and d["backing_wr_bw_gbs"] <= bw_cap
            d["dbc_pct_of_hbm"] = round(100.0 * float(max_rtl_pcs * 32768) / max(1.0, float(d["target_hbm_bytes"])), 3)
            bmap[ckey] = d
        bk_out[bkey] = bmap
    return wl, {"sec_per_4k": round(sec_per_4k, 3), "exp_inst": exp_inst, "backing": bk_out}


def eval_compressed_wl_model_bundle(args_tuple: tuple) -> tuple[str, str, dict]:
    """Evaluate all requested (split, die, mode) runs for ONE (workload, model) pair (optimal 8-worker load balance!)."""
    wl, mc, jobs, active_recs, max_rtl_pcs = args_tuple
    try:
        os.nice(10)
    except OSError:
        pass
    lib = get_lib_ex()
    tr = np.load(TRACES_NPZ)
    pd = np.load(PAGE_DISTS)

    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(tr[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(tr[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(tr[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))

    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))

    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    base_shape = pd[f"{mc}__{wl}__512b"].astype(np.float64)
    run_cache: dict[tuple, dict] = {}
    out_map: dict[str, Any] = {}
    n_unique_sims = 0
    t0 = time.time()
    for job in jobs:
        _mc, split, die, mode_name, bpb_512b, fghz, dec_ns, ucie_ns = job
        cell_key = f"{mc}__{split}__{die}__{mode_name}"
        dedup_key = (mc, mode_name, round(float(bpb_512b), 6), round(float(fghz), 4), round(float(dec_ns), 3), round(float(ucie_ns), 3))
        if dedup_key in run_cache:
            out_map[cell_key] = {
                bkey: dict(v, deduplicated_from_identical_bpb=True)
                for bkey, v in run_cache[dedup_key].items()
            }
            continue

        cdf = make_loo_burst_cdf_512(base_shape, bpb_512b)
        mode_cfg = 1 if mode_name == "Q4_64T" else 2
        n_wp = 1 if mode_cfg == 1 else 2

        bk_res = {}
        for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in BACKING_TIERS:
            out = Rev2Stage1RtlCosimOutput()
            rc = lib.run_cpu_rev2_stage1_rtl_cosim_ex(
                rtl_so_b, p_a, p_w, p_b, p_z,
                n_cores, seg_len, active_recs, exp_inst,
                mode_cfg, 0, 2.0, bw_gbs, rtt_ns, fghz, dec_ns, ucie_ns, 1, n_wp,
                cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
                42, max_rtl_pcs, ctypes.byref(out),
            )
            assert rc == 0, f"Driver rc={rc} on {wl}/{cell_key}/{bkey}"
            d = out_to_dict(out)
            assert d["rtl_timeouts"] == 0, f"RTL TIMEOUT on {wl}/{cell_key}/{bkey}!"
            assert d["hw_n_mshr"] == 32
            assert d["backing_rd_bw_gbs"] <= bw_cap and d["backing_wr_bw_gbs"] <= bw_cap
            d["bpb_512b_input"] = round(float(bpb_512b), 4)
            d["cr_512b_input"] = round(8.0 / max(1e-6, float(bpb_512b)), 3)
            d["dbc_pct_of_hbm"] = round(100.0 * float(max_rtl_pcs * 32768) / max(1.0, float(d["target_hbm_bytes"])), 3)
            d["deduplicated_from_identical_bpb"] = False
            bk_res[bkey] = d
            n_unique_sims += 1
        run_cache[dedup_key] = bk_res
        out_map[cell_key] = bk_res

    print(f"  [{wl:22s} | {mc:16s}] {n_unique_sims:2d} unique sims ({len(jobs)*2:2d} cells) in {time.time()-t0:5.1f}s", flush=True)
    return wl, mc, out_map


def load_locked_99_95_silicon_contract(
    signoff_path: Path = NO_AVFS_SIGNOFF_JSON,
    bist_clamps_path: Path = BIST_CLAMPS_JSON,
) -> dict[str, Any]:
    """Pull live locked Global-Safe FT_BootClamp (PRIMARY, 99.95% full-IP yield, ZERO AVFS)
    and True 99.95% Zero-Clamp (5.25s-5.62s) baseline from no_avfs_sync_b2_a8_b10_signoff_table.json,
    stage4_realism_config.py, and b2_bist_sampled_chip_clamps.json (v3.1_global_safe).
    """
    out: dict[str, Any] = {
        "ocv_basis_mode": s4cfg.OCV_BASIS_MODE,
        "avfs_enabled": bool(s4cfg.AVFS_ENABLED),
        "e1_locked_coder_m": int(s4cfg.E1_LOCKED_CODER_M),
        "envelope_key": s4cfg.BIST_CLAMP_ENVELOPE_KEY,
        "signoff_table_path": str(signoff_path),
        "signoff_table_sha256": sha256_file(signoff_path) if signoff_path.exists() else None,
        "bist_clamps_path": str(bist_clamps_path),
        "bist_clamps_sha256": sha256_file(bist_clamps_path) if bist_clamps_path.exists() else None,
        "bist_clamps_schema_version": None,
        "primary_table_key": None,
        "zero_clamp_table_key": None,
        "directive": None,
        "by_codec_070v": {},
        "by_voltage_primary": {},
        "by_voltage_zero_clamp": {},
    }

    signoff_raw = (
        s4cfg.load_locked_global_safe_signoff_table()
        if hasattr(s4cfg, "load_locked_global_safe_signoff_table")
        else (json.loads(signoff_path.read_text()) if signoff_path.exists() else {})
    ) or {}
    out["directive"] = signoff_raw.get("directive")
    out["signoff_schema"] = signoff_raw.get("schema")
    out["source_bist_schema"] = signoff_raw.get("source_bist_schema")
    out["apples_to_apples_area_savings"] = signoff_raw.get("apples_to_apples_area_savings_vs_true_99p95_zc")
    tables = signoff_raw.get("tables", {}) if isinstance(signoff_raw, dict) else {}

    prim_key = None
    for cand in (
        "primary_global_safe_99p95_net",
        "primary_global_safe_ft_bootclamp",
        "global_safe_ft_bootclamp",
        "primary_b2_ft_bootclamp",
    ):
        if cand in tables:
            prim_key = cand
            break
    if prim_key is None:
        for k in tables:
            if "primary" in k.lower() or "bootclamp" in k.lower():
                prim_key = k
                break

    zc_key = None
    for cand in (
        "true_99p95_zero_clamp_net",
        "zero_clamp_99_95_full_ip",
        "true_99_95_zero_clamp",
        "zero_clamp_4p8s_sync",
    ):
        if cand in tables:
            zc_key = cand
            break
    if zc_key is None:
        for k in tables:
            if "zero_clamp" in k.lower() or "zeroclamp" in k.lower():
                zc_key = k
                break

    out["primary_table_key"] = prim_key
    out["zero_clamp_table_key"] = zc_key
    if prim_key and isinstance(tables.get(prim_key), dict):
        out["by_voltage_primary"] = tables[prim_key]
    if zc_key and isinstance(tables.get(zc_key), dict):
        out["by_voltage_zero_clamp"] = tables[zc_key]

    bist_raw = json.loads(bist_clamps_path.read_text()) if bist_clamps_path.exists() else {}
    out["bist_clamps_schema_version"] = bist_raw.get("schema_version") or bist_raw.get("version")
    env_map = bist_raw.get(s4cfg.BIST_CLAMP_ENVELOPE_KEY, {}) if isinstance(bist_raw, dict) else {}

    prim_070 = out["by_voltage_primary"].get("0.70V", {}) if isinstance(out["by_voltage_primary"], dict) else {}
    zc_070 = out["by_voltage_zero_clamp"].get("0.70V", {}) if isinstance(out["by_voltage_zero_clamp"], dict) else {}

    for mc, ms, *_ in MODEL_SPECS:
        p_row = prim_070.get(ms) or prim_070.get(mc) or {}
        z_row = zc_070.get(ms) or zc_070.get(mc) or {}
        e_row = env_map.get(ms) or env_map.get(mc) or {}
        ip_sum = e_row.get("ip_level_summary", {}) if isinstance(e_row, dict) else {}
        eq_p99 = (ip_sum.get("exact_correlated_quantiles") or {}).get("P99_95") or {}

        p_a3 = p_row.get("area_3nm_mm2")
        z_a3 = z_row.get("area_3nm_mm2")
        area_save_pct = (
            round(100.0 * (float(z_a3) - float(p_a3)) / float(z_a3), 2)
            if (p_a3 and z_a3 and float(z_a3) > 0)
            else None
        )
        # Prefer v3.1_global_safe exact 0.70V table clamp% first, then v3.1 envelope quantiles, then v3.0 fallback
        ip_avg_pct = (
            p_row.get("p99_95_ip_avg_clamp_pct")
            if p_row.get("p99_95_ip_avg_clamp_pct") is not None
            else eq_p99.get("single_lane_pct", (ip_sum.get("die_p99_95_ip_avg") or {}).get("clamp_rate_pct"))
        )
        wl_pct = (
            p_row.get("p99_95_worst_lane_clamp_pct")
            if p_row.get("p99_95_worst_lane_clamp_pct") is not None
            else eq_p99.get("worst_lane_of_N_pct", (ip_sum.get("die_p99_95_worst_lane") or {}).get("clamp_rate_worst_lane_pct"))
        )

        out["by_codec_070v"][mc] = {
            "short": ms,
            "primary_ft_bootclamp": {
                "f_lane_ghz": p_row.get("f_lane_ghz"),
                "f_ctrl_ghz": p_row.get("f_ctrl_4p8s_ghz") or p_row.get("f_ctrl_ghz"),
                "n_sub": p_row.get("n_sub"),
                "lanes_pc": p_row.get("lanes_pc"),
                "lanes_32pc": p_row.get("lanes_32pc"),
                "area_7nm_mm2": p_row.get("area_7nm_mm2"),
                "area_3nm_mm2": p_a3,
                "bottleneck": p_row.get("bottleneck"),
            },
            "zero_clamp_99_95_baseline": {
                "f_lane_ghz": z_row.get("f_lane_ghz"),
                "lanes_pc": z_row.get("lanes_pc"),
                "lanes_32pc": z_row.get("lanes_32pc"),
                "area_7nm_mm2": z_row.get("area_7nm_mm2"),
                "area_3nm_mm2": z_a3,
                "sigma_or_bottleneck": z_row.get("sigma_eff") or z_row.get("sigma") or z_row.get("bottleneck"),
            },
            "area_saved_vs_zero_clamp_pct": area_save_pct,
            "bist_envelope": {
                "selected_worst_op_point": e_row.get("selected_worst_op_point"),
                "n_lanes_1tbs_at_worst_op": e_row.get("n_lanes_1tbs_at_worst_op"),
                "p99_95_ip_avg_clamp_pct": ip_avg_pct,
                "p99_95_worst_lane_clamp_pct": wl_pct,
            },
        }
    return out


def build_report(payload: dict) -> str:
    m = payload["meta"]
    s = payload["summary"]
    sc = payload.get("silicon_signoff_contract", {})
    lines = [
        "# CPU Rev-2 End-to-End Silicon-to-Arch Report: E1 M=1024 BIST-Clamped BSIM4 Die Yield",
        "",
        f"- **RTL:** `{m['rtl_v_path']}` (`sha256: {m['rtl_v_sha256'][:12]}...`, `N_MSHR=32`, `N_VBQ=4`)",
        f"- **Bridge `.so`:** `{m['rtl_so_path']}` (`sha256: {m['rtl_so_sha256'][:12]}...`, `Bridge-R2-04a/04b`)",
        f"- **E1 Input JSON:** `{m['eval_json_path']}` (`sha256: {m['eval_json_sha256'][:12]}...`)",
        f"- **99.95% Full-IP Yield Contract:** `{sc.get('ocv_basis_mode')}` (`AVFS={sc.get('avfs_enabled')}`, `b2_bist_sampled_chip_clamps`: `{sc.get('bist_clamps_schema_version')}`, primary=`{sc.get('primary_table_key')}`, zero-clamp=`{sc.get('zero_clamp_table_key')}`)",
        f"- **Envelope Basis:** Whole-chip wafer sensitivity curve across 7 exact corners (`nominal = median = p95` @ `0.0%` clamped deduplicated to 1 exact sim + 4 slow-wafer corners `die_p99_95_ip_avg` [primary P99.95], `die_p99_99_ip_avg` [3.72σ], `die_p4p0s` [4.0σ], `die_p4p8s` [4.8σ] = 5 unique Verilator points/split).",
        f"- **Locked Silicon Controller Clock (ZERO PROXY):** `f_ctrl = {m['f_ctrl_ghz']:.4f} GHz` (`{1.0/m['f_ctrl_ghz']:.3f} ns/cycle` true `e8afff89` 0.70V 4.8σ Sync IS; `0.597 GHz` TT ref) × `N_sub = {m['n_sub']}` address-interleaved sub-controllers/PC (`{m['n_sub']*m['f_ctrl_ghz']:.2f} G-beats/s/PC ≥ 1 TB/s` sustained BW).",
        f"- **Scaled-DBC Config:** `active_recs={m['active_recs']}`, `n_rtl_insts={m['max_rtl_pcs']}` (`{m['max_rtl_pcs']//max(1,m['n_sub'])} PCs × N_sub={m['n_sub']}`, `{m['max_rtl_pcs']*32} KB` real BSIM4 DBC = `{m['dbc_pct_of_hbm_range']}` of HBM), 4 KB-coherent RTL PC routing, `2.0×` oversubscription",
        f"- **Verification Sign-Off:** `{m['unique_verilator_runs']}` unique live Verilator 5.055 runs (`{m['total_runs']}` logical cells) · `{m['total_accesses']:,}` accesses · `{m['total_rtl_cycles']:,}` RTL cycles · **`{m['total_timeouts']}` timeouts** · DM/Q4U `codec_clk_en = 0.0000%`",
        "",
    ]

    # Section 1: Locked Apples-to-Apples 99.95% Full-IP Yield Physical Silicon Table (0.70V, ZERO AVFS)
    by_c = sc.get("by_codec_070v", {})
    if by_c:
        lines.append("## 1. Locked Apples-to-Apples 99.95% Full-IP Yield Silicon Contract (`0.70V`, ZERO AVFS)")
        lines.append("")
        lines.append(
            "| Codec | Primary `FT_BootClamp` `Fmax` | Lanes/PC (32PC) | Primary `7nm / 3nm` (mm²) | `Zero-Clamp 99.95%` `Fmax` | Zero-Clamp Lanes/PC | Zero-Clamp `7nm / 3nm` (mm²) | Area Saved | BIST Env (`OpPt` · `P99.95 Avg/WL Clamp%`) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for mc in m["models"]:
            row = by_c.get(mc)
            if not row:
                continue
            p = row["primary_ft_bootclamp"]
            z = row["zero_clamp_99_95_baseline"]
            be = row["bist_envelope"]
            def _f(v, fmt="{:.4f}"):
                return fmt.format(v) if v is not None else "—"
            p_lanes = f"{p['lanes_pc']} ({p['lanes_32pc']})" if p.get("lanes_pc") is not None else "—"
            z_lanes = f"{z['lanes_pc']} ({z['lanes_32pc']})" if z.get("lanes_pc") is not None else "—"
            p_area = f"{_f(p.get('area_7nm_mm2'), '{:.2f}')} / **{_f(p.get('area_3nm_mm2'), '{:.2f}')}**"
            z_area = f"{_f(z.get('area_7nm_mm2'), '{:.2f}')} / {_f(z.get('area_3nm_mm2'), '{:.2f}')}"
            sav = f"**-{row['area_saved_vs_zero_clamp_pct']:.1f}%**" if row.get("area_saved_vs_zero_clamp_pct") is not None else "—"
            be_str = f"`{be.get('selected_worst_op_point') or '—'}` · {_f(be.get('p99_95_ip_avg_clamp_pct'), '{:.2f}%')} / {_f(be.get('p99_95_worst_lane_clamp_pct'), '{:.2f}%')}"
            lines.append(
                f"| `{mc}` | {_f(p.get('f_lane_ghz'))} GHz | {p_lanes} | {p_area} | "
                f"{_f(z.get('f_lane_ghz'))} GHz | {z_lanes} | {z_area} | {sav} | {be_str} |"
            )
        lines.append("")
    for bkey, _bw, _rtt, _cap, blbl in BACKING_TIERS:
        lines.append(f"## {blbl} — Whole-Chip Wafer Sensitivity Curve (`0.0%` Nom/Med/P95 → `P99.95` → `3.72σ` → `4.0σ` → `4.8σ`, `2.0×` Scaled-DBC)")
        lines.append("")
        lines.append("| Model | Split | Mode | Nominal (`vsDM`/`vsQ4U`/`CR`) | Median | P95 | `P99.95 IP-Avg` (Primary) | `P99.99` (3.72σ) | `die_p4p0s` (4.0σ) | `die_p4p8s` (4.8σ) | `P99.95/Nom` | `4.0σ/Nom` | `4.8σ/Nom` |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for mc in m["models"]:
            for split in m["splits"]:
                for mode_name in m["modes"]:
                    cells = {}
                    for die in m["dies"]:
                        ck = f"{mc}__{split}__{die}__{mode_name}"
                        if ck in s["by_backing"][bkey]["cells"]:
                            cells[die] = s["by_backing"][bkey]["cells"][ck]
                    if not cells:
                        continue
                    def fc(dkey: str, full: bool = False) -> str:
                        c = cells.get(dkey)
                        if not c:
                            return "—"
                        if full:
                            return f"**{c['gmean_vs_dm']:.3f}×**/{c['gmean_vs_uncomp_q4']:.3f}×/{c['mean_cr_512b']:.2f}×"
                        return f"{c['gmean_vs_uncomp_q4']:.3f}×/{c['mean_cr_512b']:.2f}×"
                    def ret(dkey: str) -> str:
                        nom = cells.get("nominal")
                        c = cells.get(dkey)
                        if not (nom and c):
                            return "—"
                        return f"**{100.0 * c['gmean_vs_dm'] / nom['gmean_vs_dm']:.2f}%**"
                    nom = cells.get("nominal")
                    sp_lbl = f"{split} ({nom['n_wls']}WL)" if nom else split
                    lines.append(
                        f"| `{mc}` | `{sp_lbl}` | `{mode_name}` | {fc('nominal', True)} | {fc('median')} | {fc('p95')} | "
                        f"{fc('die_p99_95_ip_avg')} | {fc('die_p99_99_ip_avg')} | {fc('die_p4p0s')} | {fc('die_p4p8s')} | "
                        f"{ret('die_p99_95_ip_avg')} | {ret('die_p4p0s')} | {ret('die_p4p8s')} |"
                    )
        lines.append("")

    # Per-workload Whole-Chip Wafer Sensitivity Curve on flagship D2
    flag_m = "D2_Dense_1L_HFV3" if "D2_Dense_1L_HFV3" in m["models"] else m["models"][0]
    flag_mode = m["modes"][0]
    lines.append(f"## Per-Workload Whole-Chip Wafer Sensitivity: `{flag_m}` (`{flag_mode}`, Seen, CXL 3.0 2.0×)")
    lines.append("")
    lines.append("| Workload | sec/4K | `Q4U` (vsDM) | Nom/Med/P95 (`vsQ4U`/`CR`/`WC%`) | `P99.95 IP-Avg` | `P99.99 (3.72σ)` | `die_p4p0s (4.0σ)` | `die_p4p8s (4.8σ)` |")
    lines.append("|---|---:|---:|---|---|---|---|---|")
    for wl in m["workloads"]:
        w = payload["workloads"][wl]
        q4u_dm = w["baselines"]["cxl3"]["Uncomp_Q4_64T"]["speedup_vs_dm"]
        def fmt(sp: str, die: str, show_wc: bool = False) -> str:
            ck = f"{flag_m}__{sp}__{die}__{flag_mode}"
            if ck not in w["cells"]:
                return "—"
            c = w["cells"][ck]["cxl3"]
            if show_wc:
                return f"{c['speedup_vs_uncomp_q4']:.3f}×/{c['cr_512b_input']:.2f}×/{c['way_comp_non_dbc_hit_pct']:.1f}%"
            return f"{c['speedup_vs_uncomp_q4']:.3f}×/{c['cr_512b_input']:.2f}×"
        lines.append(
            f"| `{wl}` | {w['sec_per_4k']:.2f} | {q4u_dm:.2f}× | "
            f"{fmt('seen', 'nominal', True)} | {fmt('seen', 'die_p99_95_ip_avg')} | "
            f"{fmt('seen', 'die_p99_99_ip_avg')} | {fmt('seen', 'die_p4p0s')} | {fmt('seen', 'die_p4p8s')} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_selftest() -> None:
    """Fast 2-WL end-to-end self-test verifying schema parser + Verilator driver without writing final outputs."""
    print("=== Running E1 BIST-Clamped Runner Self-Test (2 WLs x U0/D2 x Nom/Worst, scratch only!) ===", flush=True)
    pd = np.load(PAGE_DISTS)
    test_wls = ["audio_whisper_cpp", "gapbs_pr"]
    # Build synthetic BIST-clamped eval JSON matching %31's exact layout (Nominal vs Worst Slow +0.08 bpb)
    syn = {"schema": "selftest_e1_m1024_bist_v1", "worst_op_point_envelope": {}}
    for mc, *_ in MODEL_SPECS[:3]:
        syn["worst_op_point_envelope"][mc] = {}
        for sp, delta_sp in [("seen", 0.0), ("heldout", 0.25)]:
            syn["worst_op_point_envelope"][mc][sp] = {}
            for die, delta_die in [
                ("nominal", 0.0), ("median", 0.0), ("p95", 0.0),
                ("die_p99_95_ip_avg", 0.02), ("die_p99_99_ip_avg", 0.04),
                ("die_p4p0s", 0.06), ("die_p4p8s", 0.10),
            ]:
                syn["worst_op_point_envelope"][mc][sp][die] = {
                    "per_workload_bpb": {
                        w: round(min(8.0, float(pd[f"{mc}__{w}__512b"].mean()) / 64.0 + delta_sp + delta_die), 4)
                        for w in ALL_21_WLS
                    }
                }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_eval = CKPT_DIR / "_selftest_eval.json"
    tmp_eval.write_text(json.dumps(syn))
    parsed = parse_e1_bist_eval_json(tmp_eval, ["U0_K2_1L", "D2_Dense_1L_HFV3"], ["seen", "heldout"], DIE_CORNER_ORDER, ALL_21_WLS)
    assert not parsed["missing"], f"Self-test missing cells: {parsed['missing']}"
    print(f"  Schema parser OK: {len(parsed['cells'])} models x 2 splits x 7 whole-chip wafer corners parsed cleanly!", flush=True)

    # Run 1 real Verilator workload (baselines + D2 nominal/median/p95 dedup + die_p4p8s)
    _, base = eval_baselines_one_wl(("audio_whisper_cpp", 4096, DEFAULT_N_RTL_INSTS, DEFAULT_F_CTRL_GHZ))
    spec_d2 = MODEL_BY_ALIAS["d2"]
    jobs = [
        ("D2_Dense_1L_HFV3", "seen", d, "Q4_64T", parsed["cells"]["D2_Dense_1L_HFV3"]["seen"][d]["bpb_512b_by_wl"]["audio_whisper_cpp"], DEFAULT_F_CTRL_GHZ, spec_d2[4], spec_d2[5])
        for d in ("nominal", "median", "p95", "die_p4p8s")
    ]
    _, _, cres = eval_compressed_wl_model_bundle(("audio_whisper_cpp", "D2_Dense_1L_HFV3", jobs, 4096, DEFAULT_N_RTL_INSTS))
    assert cres["D2_Dense_1L_HFV3__seen__median__Q4_64T"]["cxl3"]["deduplicated_from_identical_bpb"] is True
    assert cres["D2_Dense_1L_HFV3__seen__p95__Q4_64T"]["cxl3"]["deduplicated_from_identical_bpb"] is True
    q4u_cxl = base["backing"]["cxl3"]["Uncomp_Q4_64T"]["agg_ipc"]
    nom_cxl = cres["D2_Dense_1L_HFV3__seen__nominal__Q4_64T"]["cxl3"]["agg_ipc"]
    p48_cxl = cres["D2_Dense_1L_HFV3__seen__die_p4p8s__Q4_64T"]["cxl3"]["agg_ipc"]
    print(f"  Verilator Scaled-DBC self-test PASS! audio_whisper_cpp CXL 2.0x: Q4U={q4u_cxl:.2f}, D2_Nom/Med/P95={nom_cxl:.2f} ({nom_cxl/q4u_cxl:.3f}x), D2_4.8s={p48_cxl:.2f} ({p48_cxl/q4u_cxl:.3f}x)", flush=True)
    tmp_eval.unlink(missing_ok=True)
    print("SELF-TEST 100% PASS (zero production files touched)!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    ap.add_argument("--models", default="U0,D1,D2,D3,D5", help="Comma-separated models (U0,D1,D2,D3,D5)")
    ap.add_argument("--splits", default="seen,heldout", help="Comma-separated splits (seen,heldout)")
    ap.add_argument(
        "--dies",
        default=",".join(DIE_CORNER_ORDER),
        help="Comma-separated BSIM4 die corners (default: 7 conservative-envelope corners)",
    )
    ap.add_argument("--modes", default="Q4_64T", help="Comma-separated controller modes (Q4_64T or Q4_64T,DualMode)")
    ap.add_argument("--active-recs", type=int, default=4096)
    ap.add_argument("--n-sub", type=int, default=None, help="Sub-controllers per PC (default: live from signoff table = 3)")
    ap.add_argument("--f-ctrl-ghz", type=float, default=None, help="Controller clock GHz (default: live from signoff table = 0.4535)")
    ap.add_argument("--max-rtl-pcs", type=int, default=DEFAULT_N_RTL_INSTS, help="Total Verilated sub-controller instances (default: 6 = 2 PCs x N_sub=3)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--inspect-schema", action="store_true", help="Parse and print extracted bpb table without running Verilator")
    ap.add_argument("--selftest", action="store_true", help="Run fast 2-WL dry-run self-test without touching outputs")
    ap.add_argument("--no-ckpt", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    try:
        os.nice(10)
    except OSError:
        pass

    if not args.eval_json.exists():
        print(f"[WAITING] Input file not yet landed: {args.eval_json}", file=sys.stderr)
        sys.exit(2)

    models = [MODEL_BY_ALIAS[x.strip().lower()][0] for x in args.models.split(",") if x.strip()]
    splits = [x.strip().lower() for x in args.splits.split(",") if x.strip()]
    dies = [x.strip().lower() for x in args.dies.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]

    parsed = parse_e1_bist_eval_json(args.eval_json, models, splits, dies, ALL_21_WLS)
    print(f"=== Parsed {args.eval_json} (schema={parsed['eval_schema']}) ===", flush=True)
    for mc in models:
        for sp in splits:
            row = [f"{die}:{parsed['cells'][mc][sp][die]['mean_bpb_512b']:.3f}bpb({parsed['cells'][mc][sp][die]['mean_cr_512b']:.2f}x)[{parsed['cells'][mc][sp][die]['source']}]"
                   for die in dies if die in parsed["cells"][mc][sp]]
            print(f"  {mc:18s} | {sp:7s} | " + " | ".join(row), flush=True)
    if parsed["missing"]:
        print(f"  [WARN] Missing {len(parsed['missing'])} cells: {parsed['missing'][:10]}", file=sys.stderr)
    if args.inspect_schema:
        return
    assert not parsed["missing"], f"Missing required cells in {args.eval_json}: {parsed['missing']}"

    silicon_contract = load_locked_99_95_silicon_contract()
    sc_u0 = silicon_contract.get("by_codec_070v", {}).get("U0_K2_1L", {}).get("primary_ft_bootclamp", {})
    f_ctrl_ghz = float(args.f_ctrl_ghz if args.f_ctrl_ghz is not None else (sc_u0.get("f_ctrl_ghz") or DEFAULT_F_CTRL_GHZ))
    n_sub = int(args.n_sub if args.n_sub is not None else (sc_u0.get("n_sub") or DEFAULT_N_SUB))

    rtl_v_sha = sha256_file(RTL_V_PATH)
    rtl_so_sha = sha256_file(RTL_SO_PATH)
    drv_so_sha = sha256_file(DRIVER_SO)
    eval_sha = sha256_file(args.eval_json)
    tag = f"{rtl_v_sha[:8]}_{rtl_so_sha[:8]}_{drv_so_sha[:8]}_{eval_sha[:8]}_r{args.active_recs}_p{args.max_rtl_pcs}_f{int(round(f_ctrl_ghz*10000))}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Locked silicon controller clock: f_ctrl={f_ctrl_ghz:.4f} GHz ({1.0/f_ctrl_ghz:.3f} ns/cyc), N_sub={n_sub}, n_rtl_insts={args.max_rtl_pcs}", flush=True)

    t0 = time.time()
    # Step 1: Shared uncompressed baselines (DM + Uncomp_Q4_64T) once per WL
    baselines: dict[str, dict] = {}
    base_todo = []
    for wl in ALL_21_WLS:
        bp = CKPT_DIR / f"base_{wl}_{rtl_v_sha[:8]}_{rtl_so_sha[:8]}_{drv_so_sha[:8]}_r{args.active_recs}_p{args.max_rtl_pcs}_f{int(round(f_ctrl_ghz*10000))}.json"
        if not args.no_ckpt and bp.exists():
            baselines[wl] = json.loads(bp.read_text())
        else:
            base_todo.append((wl, args.active_recs, args.max_rtl_pcs, f_ctrl_ghz))
    if base_todo:
        print(f"Running {len(base_todo)*4} shared baseline runs across {min(args.workers, len(base_todo))} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(base_todo))) as ex:
            for wl, bres in ex.map(eval_baselines_one_wl, base_todo):
                baselines[wl] = bres
                bp = CKPT_DIR / f"base_{wl}_{rtl_v_sha[:8]}_{rtl_so_sha[:8]}_{drv_so_sha[:8]}_r{args.active_recs}_p{args.max_rtl_pcs}_f{int(round(f_ctrl_ghz*10000))}.json"
                bp.write_text(json.dumps(bres, indent=2))

    # Step 2: Compressed cells across all 21 WLs x 5 models (per-(wl, model) checkpointing & load balance!)
    comp_results: dict[str, dict] = {wl: {} for wl in ALL_21_WLS}
    comp_todo = []
    for wl in ALL_21_WLS:
        for mc in models:
            spec = MODEL_BY_ALIAS[mc.lower()]
            cp = CKPT_DIR / f"cm_{wl}_{mc}_{tag}_{'_'.join(splits)}_{'_'.join(dies)}_{'_'.join(modes)}.json"
            if not args.no_ckpt and cp.exists():
                comp_results[wl].update(json.loads(cp.read_text()))
                continue
            jobs = []
            for sp in splits:
                for die in dies:
                    bpb_map = parsed["cells"][mc][sp][die]["bpb_512b_by_wl"]
                    if wl not in bpb_map:
                        continue  # Exact subset only (e.g. Fold-0 5 real held-out WLs, zero synthetic padding!)
                    bpb = bpb_map[wl]
                    for mode_name in modes:
                        jobs.append((mc, sp, die, mode_name, bpb, f_ctrl_ghz, spec[4], spec[5]))
            if jobs:
                comp_todo.append((wl, mc, jobs, args.active_recs, args.max_rtl_pcs))

    if comp_todo:
        n_bundles = len(comp_todo)
        print(f"Running {n_bundles} (WL, model) compressed bundles across {min(args.workers, n_bundles)} workers...", flush=True)
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=min(args.workers, n_bundles)) as ex:
            futs = {ex.submit(eval_compressed_wl_model_bundle, item): (item[0], item[1]) for item in comp_todo}
            for fut in as_completed(futs):
                wl, mc, res = fut.result()
                comp_results[wl].update(res)
                cp = CKPT_DIR / f"cm_{wl}_{mc}_{tag}_{'_'.join(splits)}_{'_'.join(dies)}_{'_'.join(modes)}.json"
                cp.write_text(json.dumps(res, indent=2))
                done_cnt += 1
                if done_cnt % 15 == 0 or done_cnt == n_bundles:
                    print(f"  [PROGRESS] {done_cnt}/{n_bundles} (WL, model) bundles complete ({time.time()-t0:.0f}s elapsed)", flush=True)

    # Step 3: Attach speedups vs BOTH locked baselines + global summary & invariants
    workloads_out = {}
    tot_runs = unique_runs = tot_acc = tot_cyc = tot_to = 0
    dbc_pcts = []
    for wl in ALL_21_WLS:
        b = baselines[wl]
        c = comp_results[wl]
        for bkey in ("ddr5", "cxl3"):
            dm_ipc = max(1e-9, b["backing"][bkey]["Uncomp_DM_1w64B_SD"]["agg_ipc"])
            q4u_ipc = max(1e-9, b["backing"][bkey]["Uncomp_Q4_64T"]["agg_ipc"])
            for bck in ("Uncomp_DM_1w64B_SD", "Uncomp_Q4_64T"):
                d = b["backing"][bkey][bck]
                d["speedup_vs_dm"] = round(d["agg_ipc"] / dm_ipc, 4)
                d["speedup_vs_uncomp_q4"] = round(d["agg_ipc"] / q4u_ipc, 4)
                tot_runs += 1
                unique_runs += 1
                tot_acc += d["total_accesses"]
                tot_cyc += d["total_rtl_cyc"]
                tot_to += d["rtl_timeouts"]
                dbc_pcts.append(d["dbc_pct_of_hbm"])
            for ck, bkmap in c.items():
                d = bkmap[bkey]
                d["speedup_vs_dm"] = round(d["agg_ipc"] / dm_ipc, 4)
                d["speedup_vs_uncomp_q4"] = round(d["agg_ipc"] / q4u_ipc, 4)
                tot_runs += 1
                if not d.get("deduplicated_from_identical_bpb", False):
                    unique_runs += 1
                    tot_acc += d["total_accesses"]
                    tot_cyc += d["total_rtl_cyc"]
                tot_to += d["rtl_timeouts"]
                dbc_pcts.append(d["dbc_pct_of_hbm"])
        workloads_out[wl] = {"sec_per_4k": b["sec_per_4k"], "exp_inst": b["exp_inst"], "baselines": b["backing"], "cells": c}

    dense_wls = [w for w in ALL_21_WLS if workloads_out[w]["sec_per_4k"] >= 3.0]
    summary = {"dense_wls_ge3sec": dense_wls, "by_backing": {}}
    for bkey in ("ddr5", "cxl3"):
        cells_sum = {}
        for mc in models:
            for sp in splits:
                for die in dies:
                    for mode_name in modes:
                        ck = f"{mc}__{sp}__{die}__{mode_name}"
                        cell_wls = [w for w in ALL_21_WLS if ck in workloads_out[w]["cells"]]
                        if not cell_wls:
                            continue
                        runs = [workloads_out[w]["cells"][ck][bkey] for w in cell_wls]
                        d_cell_wls = [w for w in cell_wls if w in dense_wls]
                        d_runs = [workloads_out[w]["cells"][ck][bkey] for w in d_cell_wls]
                        q4u_miss_all = sum(workloads_out[w]["baselines"][bkey]["Uncomp_Q4_64T"]["backing_misses"] for w in cell_wls)
                        q4u_miss_d8 = sum(workloads_out[w]["baselines"][bkey]["Uncomp_Q4_64T"]["backing_misses"] for w in d_cell_wls)
                        cells_sum[ck] = {
                            "n_wls": len(cell_wls),
                            "wls": cell_wls,
                            "gmean_vs_dm": round(gmean([r["speedup_vs_dm"] for r in runs]), 4),
                            "gmean_vs_uncomp_q4": round(gmean([r["speedup_vs_uncomp_q4"] for r in runs]), 4),
                            "dense_gmean_vs_uncomp_q4": round(gmean([r["speedup_vs_uncomp_q4"] for r in d_runs]), 4) if d_runs else 0.0,
                            "mean_cr_512b": round(8.0 / max(1e-6, float(np.mean([r["bpb_512b_input"] for r in runs]))), 3),
                            "mean_hit_pct": round(float(np.mean([r["dram_cache_hit_pct"] for r in runs])), 2),
                            "mean_way_comp_non_dbc_pct": round(float(np.mean([r["way_comp_non_dbc_hit_pct"] for r in runs])), 2),
                            "miss_reduction_pct_vs_q4u": round(100.0 * (1.0 - sum(r["backing_misses"] for r in runs) / max(1, q4u_miss_all)), 2),
                            "dense_miss_reduction_pct_vs_q4u": round(100.0 * (1.0 - sum(r["backing_misses"] for r in d_runs) / max(1, q4u_miss_d8)), 2) if d_runs else 0.0,
                            "n_beat_uncomp_q4": int(sum(1 for r in runs if r["speedup_vs_uncomp_q4"] > 1.0)),
                        }
        summary["by_backing"][bkey] = {
            "Uncomp_Q4_64T_gmean_vs_dm": round(gmean([workloads_out[w]["baselines"][bkey]["Uncomp_Q4_64T"]["speedup_vs_dm"] for w in ALL_21_WLS]), 4),
            "cells": cells_sum,
        }

    payload = {
        "meta": {
            "study": "CPU Rev-2 E1 M=1024 BIST-Clamped BSIM4 Die-Yield End-to-End Arch Matrix",
            "rtl_v_path": str(RTL_V_PATH),
            "rtl_v_sha256": rtl_v_sha,
            "rtl_so_path": str(RTL_SO_PATH),
            "rtl_so_sha256": rtl_so_sha,
            "driver_so_sha256": drv_so_sha,
            "eval_json_path": str(args.eval_json),
            "eval_json_sha256": eval_sha,
            "f_ctrl_ghz": f_ctrl_ghz,
            "ctrl_cyc_ns": round(1.0 / f_ctrl_ghz, 4),
            "n_sub": n_sub,
            "active_recs": args.active_recs,
            "max_rtl_pcs": args.max_rtl_pcs,
            "dbc_pct_of_hbm_range": f"{min(dbc_pcts):.2f}%–{max(dbc_pcts):.2f}%",
            "models": models,
            "splits": splits,
            "dies": dies,
            "modes": modes,
            "workloads": ALL_21_WLS,
            "total_runs": tot_runs,
            "unique_verilator_runs": unique_runs,
            "total_accesses": tot_acc,
            "total_rtl_cycles": tot_cyc,
            "total_timeouts": tot_to,
            "wall_sec": round(time.time() - t0, 2),
        },
        "silicon_signoff_contract": silicon_contract,
        "summary": summary,
        "workloads": workloads_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    OUT_MD.write_text(build_report(payload))
    SENTINEL.touch()
    print(f"\nDONE! Wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) & {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
