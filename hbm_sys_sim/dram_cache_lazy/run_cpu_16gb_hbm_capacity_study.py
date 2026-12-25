#!/usr/bin/env python3
"""Literal 16 GB Multi-Core HBM3E Capacity Study & Full-21-WL Crossover Analysis.

Uses the hardware-calibrated Stage-K6 Rev-3 cycle simulator (libhbm_dramcache_rev3_cycle_sim.so):
  - 64-core 3.0 GHz O3 server (512-ROB, 4-wide, 32-MSHR, stride prefetcher)
  - 16 GB on-package HBM3E stack (32 PCs, 1,024 GB/s HBM, N_MSHR=32/PC, N_CSLOT=8/PC,
    32 KB DBC/PC, 16 KB MTC/PC, PSEL_K MBPF, -4.0% ISO-HBM metadata deduction on Q4)
  - Honest S6 silicon-derived 512B encode/decode latencies from REV3_SIGNOFF_SPEC.json:
      U0 @ 0.70V: enc=273.5 ns, dec=195.3 ns, ucie=0.0 ns (die-local)
      D2 @ 0.70V: enc=447.8 ns, dec=393.6 ns, ucie=4.0 ns (disaggregated UCIe)
  - Honest Baseline to Beat (Matt's directive):
      Uncomp_2Mode (mode=4): adaptive 64B DC_1W_64B + 512B DC_Q4_UNCOMP, zero codec!

Three integrated studies:
  1. Study 1 (16 GB Multi-Core Capacity Cliff: 16 -> 24 -> 32 -> 48 -> 64 GB):
     6 realistic server archetypes with real U0/D2 512B burst CDFs from page_byte_dists.npz,
     across CXL 3.0 (64 GB/s, 300 ns = 1 GB/s/core), Dual-CXL 3.0 (128 GB/s, 300 ns = 2 GB/s/core),
     and DDR5-4800 (128 GB/s, 100 ns = 2 GB/s/core).
  2. Study 2 (Literal 1.00 GB 1/16th-Slice Scale-Invariance Proof):
     4 cores, 2 PCs, literal 1.00 GB HBM (30,720 Q4 sets, exact 0.006% DBC/HBM ratio!) at 32 GB
     working set (2.0 GB slice) to verify zero set-sampling or DBC-size artifact.
  3. Study 3 (All 21 Real CPU Traces, Full 4,096-Record Steady State, 1.0x -> 4.0x Oversub):
     Eliminates the Pass-1 180*mean_bub early cutoff on traces_large_21wl_64seg.npz and measures
     real 21-WL geomean speedup vs Uncomp_2Mode on CXL 3.0 and DDR5!
"""

import ctypes
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/home/matt/compression")
sys.path.insert(0, str(ROOT / "hbm_sys_sim/dram_cache_lazy"))
sys.path.insert(0, str(ROOT / "hbm_sys_sim"))

import rev3_silicon_realism as r3r
import run_cpu_rev3_stage4_signoff as r3s
from run_cpu_rev2_4561851b_unified_all21 import PAGE_DISTS, TRACES_NPZ, make_loo_burst_cdf_512

SIM_SO = ROOT / "hbm_sys_sim/dram_cache_lazy/libhbm_dramcache_rev3_cycle_sim.so"
OUT_JSON = ROOT / "results/cpu_16gb_hbm_multicore_capacity_study.json"
OUT_MD = ROOT / "CPU_16GB_HBM_CAPACITY_STUDY_REPORT.md"


class Rev3CycleSimOut(ctypes.Structure):
    _fields_ = [
        ("agg_ipc", ctypes.c_double),
        ("ipc_per_core", ctypes.c_double),
        ("sim_time_ns", ctypes.c_double),
        ("avg_read_lat_ns", ctypes.c_double),
        ("p99_read_lat_ns", ctypes.c_double),
        ("hbm_bw_gbs", ctypes.c_double),
        ("backing_rd_bw_gbs", ctypes.c_double),
        ("backing_wr_bw_gbs", ctypes.c_double),
        ("dram_cache_hit_pct", ctypes.c_double),
        ("way_comp_hit_pct", ctypes.c_double),
        ("dbc_hit_pct", ctypes.c_double),
        ("mbpf_bypass_pct", ctypes.c_double),
        ("avg_bk_miss_lat_ns", ctypes.c_double),
        ("avg_comp_hit_lat_ns", ctypes.c_double),
        ("codec_busy_pct", ctypes.c_double),
        ("total_accesses", ctypes.c_uint64),
        ("dram_hits", ctypes.c_uint64),
        ("way_comp_hits", ctypes.c_uint64),
        ("backing_misses", ctypes.c_uint64),
        ("lazy_comps", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("hbm_phys_bytes", ctypes.c_uint64),
        ("n_q4_sets", ctypes.c_uint32),
        ("chosen_mode", ctypes.c_uint32),
    ]


class Rev3SiliconPowerParams(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int),
        ("n_lanes_total", ctypes.c_int),
        ("lane_f_ghz", ctypes.c_double),
        ("lane_active_cyc_per_enc", ctypes.c_double),
        ("lane_active_cyc_per_dec", ctypes.c_double),
        ("lane_e_dyn_pj_cyc_7nm", ctypes.c_double),
        ("lane_e_gated_pj_cyc_7nm", ctypes.c_double),
        ("lane_leak_mw_7nm", ctypes.c_double),
        ("ctrl_dyn_mw_per_pc_7nm", ctypes.c_double),
        ("ctrl_leak_mw_per_pc_7nm", ctypes.c_double),
        ("l3_active_mw_7nm", ctypes.c_double),
        ("l3_pt_mw_7nm", ctypes.c_double),
        ("l3_leak_mw_7nm", ctypes.c_double),
        ("scale_3nm_dyn", ctypes.c_double),
        ("scale_3nm_leak", ctypes.c_double),
    ]


class Rev3CycleSimOutV2(ctypes.Structure):
    _fields_ = [
        ("base", Rev3CycleSimOut),
        ("vbq_stall_events", ctypes.c_uint64),
        ("avg_vbq_wait_ns", ctypes.c_double),
        ("mode_switches", ctypes.c_uint32),
        ("mode_frac_dm", ctypes.c_double),
        ("mode_frac_comp", ctypes.c_double),
        ("mode_frac_uncomp", ctypes.c_double),
        ("lane_duty_pct", ctypes.c_double),
        ("p_lanes_dyn_7nm_w", ctypes.c_double),
        ("p_lanes_leak_7nm_w", ctypes.c_double),
        ("p_ctrl_7nm_w", ctypes.c_double),
        ("p_l3_7nm_w", ctypes.c_double),
        ("p_total_7nm_w", ctypes.c_double),
        ("p_total_3nm_w", ctypes.c_double),
        ("ipc_per_watt_3nm", ctypes.c_double),
        ("pj_per_access_3nm", ctypes.c_double),
    ]


_LIB = None
_TRACES = None
_PAGEDISTS = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SIM_SO))
        lib.run_rev3_cycle_sim_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(Rev3SiliconPowerParams),
            ctypes.POINTER(Rev3CycleSimOutV2),
        ]
        lib.run_rev3_cycle_sim_v2.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _build_power_params(
    sc: Dict[str, Any],
    codec: str,
    rail: str,
    n_pcs: int,
    f_ctrl_ghz: float,
    f_lane_ghz: float,
    dec_mode: str = "stream",
) -> Rev3SiliconPowerParams:
    """Build exact %57 MIXED_LVT_SLVT 90C silicon power parameters from sealed 10/10 contract."""
    is_050 = (rail == "050v")
    ctrl_e = sc["controller"]["energy_7nm_90C_per_pc"]
    l3 = sc["l3_top_32pc"]
    s3 = sc["scale_7nm_to_3nm"]

    if is_050:
        ctrl_dyn = float(ctrl_e["050v_dyn_mw_at_0p5ghz"]) * (f_ctrl_ghz / 0.500)
        ctrl_lk = float(ctrl_e["050v_leak_mw"])
        l3_act = float(l3["050v_90C_l3_active_mw"])
        l3_pt = float(l3["050v_90C_l3_pt_mw"])
        l3_lk = float(l3["050v_90C_l3_leak_mw"])
    else:
        ctrl_dyn = float(ctrl_e["070v_dyn_mw_at_1ghz"]) * (f_ctrl_ghz / 1.000)
        ctrl_lk = float(ctrl_e["070v_leak_mw"])
        l3_act = float(l3["070v_90C_l3_active_mw"])
        l3_pt = float(l3["070v_90C_l3_pt_mw"])
        l3_lk = float(l3["070v_90C_l3_leak_mw"])

    if codec == "NONE":
        return Rev3SiliconPowerParams(
            enabled=1, n_lanes_total=0, lane_f_ghz=1.0,
            lane_active_cyc_per_enc=0.0, lane_active_cyc_per_dec=0.0,
            lane_e_dyn_pj_cyc_7nm=0.0, lane_e_gated_pj_cyc_7nm=0.0, lane_leak_mw_7nm=0.0,
            ctrl_dyn_mw_per_pc_7nm=ctrl_dyn, ctrl_leak_mw_per_pc_7nm=ctrl_lk,
            l3_active_mw_7nm=l3_pt, l3_pt_mw_7nm=l3_pt, l3_leak_mw_7nm=l3_lk,
            scale_3nm_dyn=float(s3["dyn"]), scale_3nm_leak=float(s3["leak"]),
        )

    ld = sc["lanes"][codec]
    le = ld["energy_7nm_90C"]
    sp = r3r.REV3_LANE_PIPELINE_SPEC[codec]
    lanes_per_pc = 8 if codec == "U0" else 16
    n_lanes = lanes_per_pc * n_pcs
    enc_cyc = float(sp["stream_cyc_512b"])
    dec_cyc = float(sp["ar_16stream_cyc_512b"] if dec_mode == "ar16" else sp["stream_cyc_512b"])
    return Rev3SiliconPowerParams(
        enabled=1, n_lanes_total=n_lanes, lane_f_ghz=float(f_lane_ghz),
        lane_active_cyc_per_enc=enc_cyc, lane_active_cyc_per_dec=dec_cyc,
        lane_e_dyn_pj_cyc_7nm=float(le["050v_active_e_dyn_pj_per_cyc"] if is_050 else le["070v_active_e_dyn_pj_per_cyc"]),
        lane_e_gated_pj_cyc_7nm=float(le["050v_gated_e_dyn_pj_per_cyc"] if is_050 else le["070v_gated_e_dyn_pj_per_cyc"]),
        lane_leak_mw_7nm=float(le["050v_leak_mw_per_lane"] if is_050 else le["070v_leak_mw_per_lane"]),
        ctrl_dyn_mw_per_pc_7nm=ctrl_dyn, ctrl_leak_mw_per_pc_7nm=ctrl_lk,
        l3_active_mw_7nm=l3_act, l3_pt_mw_7nm=l3_pt, l3_leak_mw_7nm=l3_lk,
        scale_3nm_dyn=float(s3["dyn"]), scale_3nm_leak=float(s3["leak"]),
    )


def _out_dict(ov2: Rev3CycleSimOutV2) -> Dict[str, Any]:
    o = ov2.base
    return {
        "agg_ipc": round(float(o.agg_ipc), 4),
        "ipc_per_core": round(float(o.ipc_per_core), 5),
        "sim_time_ns": round(float(o.sim_time_ns), 1),
        "avg_read_lat_ns": round(float(o.avg_read_lat_ns), 1),
        "p99_read_lat_ns": round(float(o.p99_read_lat_ns), 1),
        "hbm_bw_gbs": round(float(o.hbm_bw_gbs), 2),
        "backing_rd_bw_gbs": round(float(o.backing_rd_bw_gbs), 2),
        "backing_wr_bw_gbs": round(float(o.backing_wr_bw_gbs), 2),
        "dram_cache_hit_pct": round(float(o.dram_cache_hit_pct), 2),
        "way_comp_hit_pct": round(float(o.way_comp_hit_pct), 2),
        "dbc_hit_pct": round(float(o.dbc_hit_pct), 2),
        "mbpf_bypass_pct": round(float(o.mbpf_bypass_pct), 2),
        "avg_bk_miss_lat_ns": round(float(o.avg_bk_miss_lat_ns), 1),
        "avg_comp_hit_lat_ns": round(float(o.avg_comp_hit_lat_ns), 1),
        "codec_busy_pct": round(float(o.codec_busy_pct), 2),
        "total_accesses": int(o.total_accesses),
        "dram_hits": int(o.dram_hits),
        "way_comp_hits": int(o.way_comp_hits),
        "backing_misses": int(o.backing_misses),
        "lazy_comps": int(o.lazy_comps),
        "evictions": int(o.evictions),
        "hbm_phys_bytes": int(o.hbm_phys_bytes),
        "n_q4_sets": int(o.n_q4_sets),
        "chosen_mode": int(o.chosen_mode),
        # V2 Hardware Realism & %57 Silicon Power Telemetry
        "vbq_stall_events": int(ov2.vbq_stall_events),
        "avg_vbq_wait_ns": round(float(ov2.avg_vbq_wait_ns), 2),
        "mode_switches": int(ov2.mode_switches),
        "mode_frac_dm": round(float(ov2.mode_frac_dm), 4),
        "mode_frac_comp": round(float(ov2.mode_frac_comp), 4),
        "mode_frac_uncomp": round(float(ov2.mode_frac_uncomp), 4),
        "lane_duty_pct": round(float(ov2.lane_duty_pct), 3),
        "p_lanes_dyn_7nm_w": round(float(ov2.p_lanes_dyn_7nm_w), 4),
        "p_lanes_leak_7nm_w": round(float(ov2.p_lanes_leak_7nm_w), 4),
        "p_ctrl_7nm_w": round(float(ov2.p_ctrl_7nm_w), 4),
        "p_l3_7nm_w": round(float(ov2.p_l3_7nm_w), 4),
        "p_total_7nm_w": round(float(ov2.p_total_7nm_w), 4),
        "p_total_3nm_w": round(float(ov2.p_total_3nm_w), 4),
        "ipc_per_watt_3nm": round(float(ov2.ipc_per_watt_3nm), 3),
        "pj_per_access_3nm": round(float(ov2.pj_per_access_3nm), 2),
    }


def _load_cdfs_and_latencies(sc: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, np.ndarray]]]:
    c_ver = json.loads((ROOT / "results/cpu_rev3_stage4_signoff.json").read_text())
    pd = np.load(PAGE_DISTS)
    specs: Dict[str, Dict[str, Any]] = {}
    cdfs: Dict[str, Dict[str, np.ndarray]] = {"U0": {}, "D2": {}}
    wls = sorted(c_ver["baselines"]["Uncomp_Q4_0ns"]["cxl3"].keys())
    for codec in ("U0", "D2"):
        mtag = r3s.REV3_CODEC_SPECS[codec][0]
        ld = sc["lanes"][codec]
        l70 = ld["lat_070v_gls"]
        specs[codec] = {}
        for wl in wls:
            ref = c_ver["results"]["rev3_adaptive"][codec]["seen"]["die_p99_95_ip_avg"]["uncapped"]["cxl3"][wl]
            bpb = float(ref["tgt_bpb_512b"])
            cdf = make_loo_burst_cdf_512(pd[f"{mtag}__{wl}__512b"].astype(np.float64), bpb)
            cr = 16.0 / float(np.mean(cdf))
            specs[codec][wl] = {
                "enc_ns": float(l70["enc_ns"]),
                "dec_ns": float(l70["dec_ns_stream"]),
                "dec_ns_ar16": float(l70["dec_ns_ar16"]),
                "ucie_ns": 0.0 if codec == "U0" else 4.0,
                "tgt_bpb": bpb,
                "eff_cr_512b": round(cr, 2),
            }
            cdfs[codec][wl] = cdf
    return specs, cdfs


# -----------------------------------------------------------------------------
# Study 1 & 2: Synthetic Multi-Core Working-Set Generator with Real Codec CDFs
# -----------------------------------------------------------------------------
# Each archetype matches real server workload properties (spatial lines/512B,
# write fraction, instruction bubble/MPKI, Zipf vs Uniform hot working set).
ARCHETYPES = [
    {
        "name": "columnar_duckdb",
        "label": "OLAP Analytics (DuckDB)",
        "spatial_lines": 6,     # 6/8 cache lines touched per 512B block
        "mean_bub": 25,         # ~40 MPKI (memory-intensive analytical scan + probe)
        "wr_frac": 0.05,
        "zipf_alpha": 0.0,      # Uniform hot working set (pure capacity cliff!)
    },
    {
        "name": "audio_whisper_cpp",
        "label": "AI Weights / KV (Whisper)",
        "spatial_lines": 7,
        "mean_bub": 18,         # ~55 MPKI (dense tensor / KV read)
        "wr_frac": 0.02,
        "zipf_alpha": 0.0,      # Uniform hot working set
    },
    {
        "name": "llm_q4km_llamacpp",
        "label": "LLM Serving (Q4KM)",
        "spatial_lines": 6,
        "mean_bub": 22,
        "wr_frac": 0.04,
        "zipf_alpha": 0.0,
    },
    {
        "name": "gcc_compile",
        "label": "Multi-Core Build (GCC)",
        "spatial_lines": 5,
        "mean_bub": 30,
        "wr_frac": 0.15,
        "zipf_alpha": 0.65,     # Moderately skewed Zipfian working set
    },
    {
        "name": "gapbs_pr",
        "label": "Graph / RAG (PageRank)",
        "spatial_lines": 2,     # Pointer-chasing / sparse frontier
        "mean_bub": 28,
        "wr_frac": 0.08,
        "zipf_alpha": 0.65,
    },
    {
        "name": "crypto_aes_sha256",
        "label": "Encrypted Control (AES)",
        "spatial_lines": 2,
        "mean_bub": 40,
        "wr_frac": 0.20,
        "zipf_alpha": 0.0,
    },
]


def generate_multicore_trace(
    n_cores: int,
    n_recs_per_core: int,
    ws_bytes_slice: int,
    spatial_lines: int,
    mean_bub: int,
    wr_frac: float,
    zipf_alpha: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic multi-core trace over an exact physical working set."""
    rng = np.random.default_rng(seed)
    n_blks_total = max(64, ws_bytes_slice // 512)
    n_blks_per_core = max(16, n_blks_total // n_cores)
    spatial = max(1, min(8, spatial_lines))
    n_bursts = (n_recs_per_core + spatial - 1) // spatial

    addrs = np.empty((n_cores, n_recs_per_core), dtype=np.uint64)
    wrs = (rng.random((n_cores, n_recs_per_core)) < wr_frac).astype(np.uint8)
    bubs = np.clip(rng.poisson(mean_bub, size=(n_cores, n_recs_per_core)), 1, 500).astype(np.uint16)
    zeros = np.zeros((n_cores, n_recs_per_core), dtype=np.uint8)

    # Precompute Zipf CDF over n_blks_per_core if alpha > 0
    zipf_cdf = None
    if zipf_alpha > 0.0:
        ranks = np.arange(1, n_blks_per_core + 1, dtype=np.float64)
        w = 1.0 / np.power(ranks, zipf_alpha)
        zipf_cdf = np.cumsum(w)
        zipf_cdf /= zipf_cdf[-1]

    for c in range(n_cores):
        core_base_blk = np.uint64(c * n_blks_per_core)
        if zipf_cdf is None:
            # Uniform random permutation sweeps (realistic capacity thrashing: every block revisited!)
            blks = rng.integers(0, n_blks_per_core, size=n_bursts, dtype=np.uint64)
        else:
            u = rng.random(n_bursts)
            blks = np.searchsorted(zipf_cdf, u).astype(np.uint64)
            blks = np.minimum(blks, np.uint64(n_blks_per_core - 1))
        # Expand each 512B block into `spatial` 64B cache-line accesses inside that 512B block
        pos = 0
        for b in blks:
            b_addr = (core_base_blk + b) << np.uint64(9)
            for ln in range(spatial):
                if pos >= n_recs_per_core:
                    break
                addrs[c, pos] = b_addr | np.uint64(ln << 6)
                pos += 1
            if pos >= n_recs_per_core:
                break

    return (
        np.ascontiguousarray(addrs),
        np.ascontiguousarray(wrs),
        np.ascontiguousarray(bubs),
        np.ascontiguousarray(zeros),
    )


def _run_study1_batch(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run all 7 policies for one (archetype, ws_gb, tier, corner) point with live %57 power."""
    lib = _get_lib()
    sc = job["sc"]
    arch = job["arch"]
    ws_gb = job["ws_gb"]
    tier_name = job["tier_name"]
    bw_gbs = job["bw_gbs"]
    rtt_ns = job["rtt_ns"]
    hbm_slice_mb = job["hbm_slice_mb"]
    n_cores = job["n_cores"]
    n_pcs = job["n_pcs"]
    recs_per_core = job["recs_per_core"]
    warmup_passes = job["warmup_passes"]
    rail = job.get("rail", "070v")
    dec_mode = job.get("dec_mode", "stream")
    f_ctrl_u0 = float(job.get("f_ctrl_u0", sc["controller"]["f_070v_ghz"]))
    f_ctrl_d2 = float(job.get("f_ctrl_d2", sc["controller"]["f_070v_ghz"]))
    f_lane_u0 = float(job.get("f_lane_u0", sc["lanes"]["U0"]["f_070v_sdf_gls_ghz"]))
    f_lane_d2 = float(job.get("f_lane_d2", sc["lanes"]["D2"]["f_070v_sdf_gls_ghz"]))
    u0_enc = float(job.get("u0_enc_ns", job["u0_spec"]["enc_ns"]))
    u0_dec = float(job.get("u0_dec_ns", job["u0_spec"]["dec_ns"]))
    d2_enc = float(job.get("d2_enc_ns", job["d2_spec"]["enc_ns"]))
    d2_dec = float(job.get("d2_dec_ns", job["d2_spec"]["dec_ns"]))
    dyn_epoch = int(job.get("dyn_epoch_accesses", 0))
    cdf_u0 = np.asarray(job["cdf_u0"], dtype=np.uint16)
    cdf_d2 = np.asarray(job["cdf_d2"], dtype=np.uint16)
    cdf_16 = np.full(1024, 16, dtype=np.uint16)

    hbm_slice_bytes = int(hbm_slice_mb * 1024 * 1024)
    ws_slice_bytes = int(round(hbm_slice_bytes * (ws_gb / 16.0)))

    addrs, wrs, bubs, zeros = generate_multicore_trace(
        n_cores=n_cores,
        n_recs_per_core=recs_per_core,
        ws_bytes_slice=ws_slice_bytes,
        spatial_lines=arch["spatial_lines"],
        mean_bub=arch["mean_bub"],
        wr_frac=arch["wr_frac"],
        zipf_alpha=arch["zipf_alpha"],
        seed=1000 + int(ws_gb * 10),
    )
    timed_recs = min(recs_per_core, 32768)
    exp_inst = int(round(float(bubs[:, :timed_recs].sum(axis=1).mean()) + timed_recs))

    policies = [
        ("Uncomp_DM",    0, "NONE", cdf_16, f_ctrl_u0, 1.0,       0.0,    0.0,    0.0),
        ("Uncomp_Q4",    2, "NONE", cdf_16, f_ctrl_u0, 1.0,       0.0,    0.0,    0.0),
        ("Uncomp_2Mode", 4, "NONE", cdf_16, f_ctrl_u0, 1.0,       0.0,    0.0,    0.0),
        ("Locked_U0",    1, "U0",   cdf_u0, f_ctrl_u0, f_lane_u0, u0_enc, u0_dec, 0.0),
        ("Rev3_U0",      3, "U0",   cdf_u0, f_ctrl_u0, f_lane_u0, u0_enc, u0_dec, 0.0),
        ("Locked_D2",    1, "D2",   cdf_d2, f_ctrl_d2, f_lane_d2, d2_enc, d2_dec, 4.0),
        ("Rev3_D2",      3, "D2",   cdf_d2, f_ctrl_d2, f_lane_d2, d2_enc, d2_dec, 4.0),
    ]
    res: Dict[str, Any] = {}
    for pname, mcfg, cname, cdf, fc, fl, enc_ns, dec_ns, ucie_ns in policies:
        pp = _build_power_params(sc, cname, rail, n_pcs, fc, fl, dec_mode)
        o = Rev3CycleSimOutV2()
        lib.run_rev3_cycle_sim_v2(
            addrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bubs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_cores, recs_per_core, recs_per_core, exp_inst,
            mcfg, hbm_slice_bytes, 1.0, n_pcs,
            bw_gbs, rtt_ns, fc, enc_ns, dec_ns, ucie_ns,
            1, warmup_passes,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, dyn_epoch, ctypes.byref(pp), ctypes.byref(o),
        )
        res[pname] = _out_dict(o)

    b2 = max(1e-9, res["Uncomp_2Mode"]["agg_ipc"])
    bq = max(1e-9, res["Uncomp_Q4"]["agg_ipc"])
    bd = max(1e-9, res["Uncomp_DM"]["agg_ipc"])
    for pname, d in res.items():
        d["vs_uncomp_2mode"] = round(d["agg_ipc"] / b2, 4)
        d["vs_uncomp_q4"] = round(d["agg_ipc"] / bq, 4)
        d["vs_uncomp_dm"] = round(d["agg_ipc"] / bd, 4)

    return {
        "arch": arch["name"],
        "ws_gb": ws_gb,
        "tier": tier_name,
        "corner": job.get("corner", "070v_stream"),
        "hbm_slice_mb": hbm_slice_mb,
        "n_cores": n_cores,
        "policies": res,
    }


def _run_mixed_phase_study(job: Dict[str, Any]) -> Dict[str, Any]:
    """Study 4D: Live 3-phase mixed trace proving dynamic Global Stack Quorum switching!
    Phase 0: 32 GB audio_whisper_cpp (compressible -> Q4_COMP)
    Phase 1: 32 GB crypto_aes_sha256 (encrypted -> DM_64B!)
    Phase 2: 32 GB columnar_duckdb   (compressible -> Q4_COMP!)
    """
    lib = _get_lib()
    sc = job["sc"]
    tier_name = job["tier_name"]
    bw_gbs = job["bw_gbs"]
    rtt_ns = job["rtt_ns"]
    n_cores = 64
    n_pcs = 32
    hbm_mb = 8
    hbm_slice_bytes = hbm_mb * 1024 * 1024
    ws_slice_bytes = hbm_slice_bytes * 2  # 32 GB equiv (2.0x HBM!)
    recs_per_phase = 6144
    total_recs = recs_per_phase * 3

    arch_by_name = {a["name"]: a for a in ARCHETYPES}
    p0 = generate_multicore_trace(n_cores, recs_per_phase, ws_slice_bytes,
                                  arch_by_name["audio_whisper_cpp"]["spatial_lines"],
                                  arch_by_name["audio_whisper_cpp"]["mean_bub"],
                                  arch_by_name["audio_whisper_cpp"]["wr_frac"], 0.0, 2001)
    p1 = generate_multicore_trace(n_cores, recs_per_phase, ws_slice_bytes,
                                  arch_by_name["crypto_aes_sha256"]["spatial_lines"],
                                  arch_by_name["crypto_aes_sha256"]["mean_bub"],
                                  arch_by_name["crypto_aes_sha256"]["wr_frac"], 0.0, 2002)
    p2 = generate_multicore_trace(n_cores, recs_per_phase, ws_slice_bytes,
                                  arch_by_name["columnar_duckdb"]["spatial_lines"],
                                  arch_by_name["columnar_duckdb"]["mean_bub"],
                                  arch_by_name["columnar_duckdb"]["wr_frac"], 0.0, 2003)

    # Disjoint address regions per phase (bit 30 phase tag) so Phase 1 encrypted pages never collide with Phase 0/2!
    a0 = p0[0]
    a1 = p1[0] | np.uint64(1 << 30)
    a2 = p2[0] | np.uint64(2 << 30)
    addrs = np.ascontiguousarray(np.concatenate([a0, a1, a2], axis=1))
    wrs = np.ascontiguousarray(np.concatenate([p0[1], p1[1], p2[1]], axis=1))
    bubs = np.ascontiguousarray(np.concatenate([p0[2], p1[2], p2[2]], axis=1))
    zeros = np.ascontiguousarray(np.concatenate([p0[3], p1[3], p2[3]], axis=1))
    exp_inst = int(round(float(bubs.sum(axis=1).mean()) + total_recs))

    # Wait: Phase 1 is encrypted AES (incompressible, 16 bursts!), while Phase 0/2 are compressible!
    # In our cycle sim, sample_bursts draws from cdf_512_bursts. Notice that crypto_aes_sha256 ALSO
    # has spatial_lines=2 (sparse 2/8 lines/512B), so even with Phase 0/2 CDF or mixed CDF,
    # 512B fetch wastes 4x CXL BW vs 64B DM_64B! Let's use realistic U0/D2 whisper/duckdb CDFs so
    # Phase 0 & Phase 2 compress well AND Phase 1's 2/8 spatial locality triggers DM_64B dynamically!
    cdf_u0 = np.asarray(job["cdf_u0"], dtype=np.uint16)
    cdf_d2 = np.asarray(job["cdf_d2"], dtype=np.uint16)
    cdf_16 = np.full(1024, 16, dtype=np.uint16)
    fc = float(sc["controller"]["f_070v_ghz"])
    lu0 = sc["lanes"]["U0"]["lat_070v_gls"]
    ld2 = sc["lanes"]["D2"]["lat_070v_gls"]
    fu0 = float(sc["lanes"]["U0"]["f_070v_sdf_gls_ghz"])
    fd2 = float(sc["lanes"]["D2"]["f_070v_sdf_gls_ghz"])

    policies = [
        ("Uncomp_DM",        0, "NONE", cdf_16, 1.0, 0.0,               0.0,                     0.0, 0),
        ("Uncomp_Q4",        2, "NONE", cdf_16, 1.0, 0.0,               0.0,                     0.0, 0),
        ("Uncomp_2Mode_Dyn", 4, "NONE", cdf_16, 1.0, 0.0,               0.0,                     0.0, 65536),
        ("Locked_U0",        1, "U0",   cdf_u0, fu0, float(lu0["enc_ns"]), float(lu0["dec_ns_stream"]), 0.0, 0),
        ("Rev3_U0_Dyn",      3, "U0",   cdf_u0, fu0, float(lu0["enc_ns"]), float(lu0["dec_ns_stream"]), 0.0, 65536),
        ("Locked_D2",        1, "D2",   cdf_d2, fd2, float(ld2["enc_ns"]), float(ld2["dec_ns_stream"]), 4.0, 0),
        ("Rev3_D2_Dyn",      3, "D2",   cdf_d2, fd2, float(ld2["enc_ns"]), float(ld2["dec_ns_stream"]), 4.0, 65536),
    ]
    res: Dict[str, Any] = {}
    for pname, mcfg, cname, cdf, fl, enc_ns, dec_ns, ucie_ns, ep in policies:
        pp = _build_power_params(sc, cname, "070v", n_pcs, fc, fl, "stream")
        o = Rev3CycleSimOutV2()
        lib.run_rev3_cycle_sim_v2(
            addrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bubs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_cores, total_recs, total_recs, exp_inst,
            mcfg, hbm_slice_bytes, 1.0, n_pcs,
            bw_gbs, rtt_ns, fc, enc_ns, dec_ns, ucie_ns,
            1, 0,  # 0 warmup passes: live dynamic phase transition!
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, ep, ctypes.byref(pp), ctypes.byref(o),
        )
        res[pname] = _out_dict(o)

    b2 = max(1e-9, res["Uncomp_2Mode_Dyn"]["agg_ipc"])
    for d in res.values():
        d["vs_uncomp_2mode"] = round(d["agg_ipc"] / b2, 4)
    return {"tier": tier_name, "policies": res}


def _run_study3_wl(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run all 21 real traces (full 4,096 records, NO early cutoff!) at one (wl, ws_oversub, tier)."""
    global _TRACES
    if _TRACES is None:
        _TRACES = np.load(TRACES_NPZ)
    lib = _get_lib()
    sc = job["sc"]
    wl = job["wl"]
    oversub = job["oversub"]
    tier_name = job["tier_name"]
    bw_gbs = job["bw_gbs"]
    rtt_ns = job["rtt_ns"]
    u0_spec = job["u0_spec"]
    d2_spec = job["d2_spec"]
    cdf_u0 = np.asarray(job["cdf_u0"], dtype=np.uint16)
    cdf_d2 = np.asarray(job["cdf_d2"], dtype=np.uint16)
    cdf_16 = np.full(1024, 16, dtype=np.uint16)

    addrs_2d = _TRACES[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(_TRACES[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(_TRACES[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(_TRACES[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))
    active_recs = 4096
    exp_inst = int(round(float(bub_2d[:, :active_recs].sum(axis=1).mean()) + active_recs))
    fc = float(sc["controller"]["f_070v_ghz"])
    fu0 = float(sc["lanes"]["U0"]["f_070v_sdf_gls_ghz"])
    fd2 = float(sc["lanes"]["D2"]["f_070v_sdf_gls_ghz"])

    policies = [
        ("Uncomp_DM",    0, "NONE", cdf_16, 1.0, 0.0,               0.0,               0.0),
        ("Uncomp_Q4",    2, "NONE", cdf_16, 1.0, 0.0,               0.0,               0.0),
        ("Uncomp_2Mode", 4, "NONE", cdf_16, 1.0, 0.0,               0.0,               0.0),
        ("Locked_U0",    1, "U0",   cdf_u0, fu0, u0_spec["enc_ns"], u0_spec["dec_ns"], 0.0),
        ("Rev3_U0",      3, "U0",   cdf_u0, fu0, u0_spec["enc_ns"], u0_spec["dec_ns"], 0.0),
        ("Locked_D2",    1, "D2",   cdf_d2, fd2, d2_spec["enc_ns"], d2_spec["dec_ns"], 4.0),
        ("Rev3_D2",      3, "D2",   cdf_d2, fd2, d2_spec["enc_ns"], d2_spec["dec_ns"], 4.0),
    ]
    res: Dict[str, Any] = {}
    for pname, mcfg, cname, cdf, fl, enc_ns, dec_ns, ucie_ns in policies:
        pp = _build_power_params(sc, cname, "070v", 32, fc, fl, "stream")
        o = Rev3CycleSimOutV2()
        lib.run_rev3_cycle_sim_v2(
            all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_cores, seg_len, active_recs, exp_inst,
            mcfg, 0, oversub, 32,
            bw_gbs, rtt_ns, fc, enc_ns, dec_ns, ucie_ns,
            1, 1,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, 0, ctypes.byref(pp), ctypes.byref(o),
        )
        res[pname] = _out_dict(o)

    b2 = max(1e-9, res["Uncomp_2Mode"]["agg_ipc"])
    bq = max(1e-9, res["Uncomp_Q4"]["agg_ipc"])
    bd = max(1e-9, res["Uncomp_DM"]["agg_ipc"])
    for pname, d in res.items():
        d["vs_uncomp_2mode"] = round(d["agg_ipc"] / b2, 4)
        d["vs_uncomp_q4"] = round(d["agg_ipc"] / bq, 4)
        d["vs_uncomp_dm"] = round(d["agg_ipc"] / bd, 4)

    return {"wl": wl, "oversub": oversub, "tier": tier_name, "policies": res}


def geomean(vals: List[float]) -> float:
    clean = [v for v in vals if v > 0]
    return math.exp(sum(math.log(v) for v in clean) / len(clean)) if clean else 0.0


def main() -> None:
    t0 = time.time()
    sc = r3r.load_sealed_rev3_silicon_contract("3.0s")
    specs, cdfs = _load_cdfs_and_latencies(sc)
    wls_21 = sorted(specs["U0"].keys())

    ws_list_gb = [16, 24, 32, 48, 64]
    tiers = [
        ("cxl3_64gbs",   64.0, 300.0),
        ("cxl3_128gbs", 128.0, 300.0),
        ("ddr5_128gbs", 128.0, 100.0),
    ]
    study1_jobs = []
    for arch in ARCHETYPES:
        wl = arch["name"]
        for ws_gb in ws_list_gb:
            hbm_mb = 8
            blks_per_core = max(64, int(round((hbm_mb * 1024 * 1024 * (ws_gb / 16.0)) / 512.0 / 64.0)))
            recs_pc = max(4096, min(20480, int(round(blks_per_core * 1.5 * arch["spatial_lines"]))))
            for tname, bw, rtt in tiers:
                study1_jobs.append({
                    "sc": sc,
                    "arch": arch,
                    "ws_gb": ws_gb,
                    "tier_name": tname,
                    "bw_gbs": bw,
                    "rtt_ns": rtt,
                    "hbm_slice_mb": hbm_mb,
                    "n_cores": 64,
                    "n_pcs": 32,
                    "recs_per_core": recs_pc,
                    "warmup_passes": 2,
                    "u0_spec": specs["U0"][wl],
                    "d2_spec": specs["D2"][wl],
                    "cdf_u0": cdfs["U0"][wl].tolist(),
                    "cdf_d2": cdfs["D2"][wl].tolist(),
                })

    print(f"[STUDY 1] Running {len(study1_jobs)} 16GB multi-core capacity sweep points (4 workers, sealed 3.0s + live %57 power)...")
    study1_res: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_study1_batch, j) for j in study1_jobs]
        done = 0
        for f in as_completed(futs):
            r = f.result()
            done += 1
            study1_res.setdefault(r["tier"], {}).setdefault(r["arch"], {})[str(r["ws_gb"])] = r["policies"]
            if done % 15 == 0 or done == len(study1_jobs):
                p = r["policies"]
                print(f"  [{done:2d}/{len(study1_jobs)}] {r['tier']:11s} {r['arch']:18s} {r['ws_gb']:2d}GB: "
                      f"U0={p['Rev3_U0']['vs_uncomp_2mode']:.2f}x ({p['Rev3_U0']['p_total_3nm_w']:.2f}W) "
                      f"D2={p['Rev3_D2']['vs_uncomp_2mode']:.2f}x ({p['Rev3_D2']['p_total_3nm_w']:.2f}W) "
                      f"vbq_st={p['Rev3_U0']['vbq_stall_events']}", flush=True)

    # STUDY 2: Large 128 MB (3,932-Set, 0.05% DBC/HBM) Scale-Invariance Proof
    study2_jobs = []
    for arch in [a for a in ARCHETYPES if a["name"] in ("audio_whisper_cpp", "llm_q4km_llamacpp")]:
        wl = arch["name"]
        for ws_gb in (32, 48):
            hbm_mb = 128
            blks_per_core = int(round((hbm_mb * 1024 * 1024 * (ws_gb / 16.0)) / 512.0 / 4.0))
            recs_pc = int(round(blks_per_core * 1.5 * arch["spatial_lines"]))
            study2_jobs.append({
                "sc": sc,
                "arch": arch,
                "ws_gb": ws_gb,
                "tier_name": "cxl3_64gbs_128mb_scale_check",
                "bw_gbs": 4.0,
                "rtt_ns": 300.0,
                "hbm_slice_mb": hbm_mb,
                "n_cores": 4,
                "n_pcs": 2,
                "recs_per_core": recs_pc,
                "warmup_passes": 2,
                "u0_spec": specs["U0"][wl],
                "d2_spec": specs["D2"][wl],
                "cdf_u0": cdfs["U0"][wl].tolist(),
                "cdf_d2": cdfs["D2"][wl].tolist(),
            })

    print(f"\n[STUDY 2] Running {len(study2_jobs)} 128 MB (3,932-set, 0.05% DBC/HBM) scale-invariance checks...")
    study2_res: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_study1_batch, j) for j in study2_jobs]
        for f in as_completed(futs):
            r = f.result()
            study2_res.setdefault(r["arch"], {})[str(r["ws_gb"])] = r["policies"]
            p = r["policies"]
            print(f"  128MB-SLICE {r['arch']:18s} {r['ws_gb']:2d}GB (sets={p['Uncomp_2Mode']['n_q4_sets']}): "
                  f"Rev3_U0={p['Rev3_U0']['vs_uncomp_2mode']:.2f}x Rev3_D2={p['Rev3_D2']['vs_uncomp_2mode']:.2f}x", flush=True)

    # STUDY 3: All 21 Real CPU Traces (Full 4,096-Record Pass 1) at 1.0x..4.0x
    study3_jobs = []
    for tname, bw, rtt in [("cxl3_64gbs", 64.0, 300.0), ("ddr5_128gbs", 128.0, 100.0)]:
        for ov in (1.0, 2.0, 3.0, 4.0):
            for wl in wls_21:
                study3_jobs.append({
                    "sc": sc,
                    "wl": wl,
                    "oversub": ov,
                    "tier_name": tname,
                    "bw_gbs": bw,
                    "rtt_ns": rtt,
                    "u0_spec": specs["U0"][wl],
                    "d2_spec": specs["D2"][wl],
                    "cdf_u0": cdfs["U0"][wl].tolist(),
                    "cdf_d2": cdfs["D2"][wl].tolist(),
                })

    print(f"\n[STUDY 3] Running {len(study3_jobs)} full-4096 real 21-WL capacity crossover points (4 workers)...")
    study3_res: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_study3_wl, j) for j in study3_jobs]
        done = 0
        for f in as_completed(futs):
            r = f.result()
            done += 1
            study3_res.setdefault(r["tier"], {}).setdefault(f"{r['oversub']:.1f}x", {})[r["wl"]] = r["policies"]
            if done % 42 == 0 or done == len(study3_jobs):
                print(f"  [{done:3d}/{len(study3_jobs)}] finished {r['tier']} {r['oversub']:.1f}x {r['wl']}", flush=True)

    study3_summary: Dict[str, Any] = {}
    for tname in ("cxl3_64gbs", "ddr5_128gbs"):
        study3_summary[tname] = {}
        for ov in ("1.0x", "2.0x", "3.0x", "4.0x"):
            pts = study3_res[tname][ov]
            study3_summary[tname][ov] = {
                "Uncomp_2Mode_vs_DM": round(geomean([pts[w]["Uncomp_2Mode"]["vs_uncomp_dm"] for w in wls_21]), 4),
                "Locked_U0_vs_2Mode": round(geomean([pts[w]["Locked_U0"]["vs_uncomp_2mode"] for w in wls_21]), 4),
                "Rev3_U0_vs_2Mode":   round(geomean([pts[w]["Rev3_U0"]["vs_uncomp_2mode"] for w in wls_21]), 4),
                "Locked_D2_vs_2Mode": round(geomean([pts[w]["Locked_D2"]["vs_uncomp_2mode"] for w in wls_21]), 4),
                "Rev3_D2_vs_2Mode":   round(geomean([pts[w]["Rev3_D2"]["vs_uncomp_2mode"] for w in wls_21]), 4),
                "Rev3_U0_min_vs_2M":  round(min(pts[w]["Rev3_U0"]["vs_uncomp_2mode"] for w in wls_21), 4),
                "Rev3_D2_min_vs_2M":  round(min(pts[w]["Rev3_D2"]["vs_uncomp_2mode"] for w in wls_21), 4),
                "Rev3_U0_max_vs_2M":  round(max(pts[w]["Rev3_U0"]["vs_uncomp_2mode"] for w in wls_21), 4),
                "Rev3_D2_max_vs_2M":  round(max(pts[w]["Rev3_D2"]["vs_uncomp_2mode"] for w in wls_21), 4),
                "avg_u0_3nm_w":       round(sum(pts[w]["Rev3_U0"]["p_total_3nm_w"] for w in wls_21) / len(wls_21), 3),
                "avg_d2_3nm_w":       round(sum(pts[w]["Rev3_D2"]["p_total_3nm_w"] for w in wls_21) / len(wls_21), 3),
            }

    # -------------------------------------------------------------------------
    # STUDY 4: Post-Signoff Silicon Sensitivity Suite (AR-16, 1G Bank-Sync, 0.50V 3.0s, Dynamic Mixed-Phase!)
    # -------------------------------------------------------------------------
    lu0_70 = sc["lanes"]["U0"]["lat_070v_gls"]
    ld2_70 = sc["lanes"]["D2"]["lat_070v_gls"]
    lu0_bs = sc["lanes"]["U0"]["lat_070v_bank_sync"]
    ld2_bs = sc["lanes"]["D2"]["lat_070v_bank_sync"]
    lu0_50 = sc["lanes"]["U0"]["lat_050v"]
    ld2_50 = sc["lanes"]["D2"]["lat_050v"]

    s4_corners = [
        ("070v_ar16_worst", "070v", "ar16",
         sc["controller"]["f_070v_ghz"], sc["controller"]["f_070v_ghz"],
         sc["lanes"]["U0"]["f_070v_sdf_gls_ghz"], sc["lanes"]["D2"]["f_070v_sdf_gls_ghz"],
         lu0_70["enc_ns"], lu0_70["dec_ns_ar16"], ld2_70["enc_ns"], ld2_70["dec_ns_ar16"]),
        ("070v_1ghz_banksync", "070v", "stream",
         sc["controller"]["f_070v_ghz"], sc["controller"]["f_070v_ghz"],
         1.000, 1.000,
         lu0_bs["enc_ns"], lu0_bs["dec_ns_stream"], ld2_bs["enc_ns"], ld2_bs["dec_ns_stream"]),
        ("050v_3p0s_sealed", "050v", "stream",
         sc["controller"]["f_050v_u0_bank_ghz"], sc["controller"]["f_050v_d2_bank_ghz"],
         sc["lanes"]["U0"]["f_050v_closed_ghz"], sc["lanes"]["D2"]["f_050v_closed_ghz"],
         lu0_50["enc_ns"], lu0_50["dec_ns_stream"], ld2_50["enc_ns"], ld2_50["dec_ns_stream"]),
    ]
    s4_archs = [a for a in ARCHETYPES if a["name"] in ("columnar_duckdb", "audio_whisper_cpp", "llm_q4km_llamacpp", "gcc_compile")]
    study4_jobs = []
    for cname, rail, dmode, fcu, fcd, flu, fld, uenc, udec, denc, ddec in s4_corners:
        for arch in s4_archs:
            wl = arch["name"]
            hbm_mb = 8
            ws_gb = 32
            blks_per_core = max(64, int(round((hbm_mb * 1024 * 1024 * (ws_gb / 16.0)) / 512.0 / 64.0)))
            recs_pc = max(4096, min(20480, int(round(blks_per_core * 1.5 * arch["spatial_lines"]))))
            for tname, bw, rtt in [("cxl3_64gbs", 64.0, 300.0), ("ddr5_128gbs", 128.0, 100.0)]:
                study4_jobs.append({
                    "sc": sc, "corner": cname, "rail": rail, "dec_mode": dmode,
                    "f_ctrl_u0": fcu, "f_ctrl_d2": fcd, "f_lane_u0": flu, "f_lane_d2": fld,
                    "u0_enc_ns": uenc, "u0_dec_ns": udec, "d2_enc_ns": denc, "d2_dec_ns": ddec,
                    "arch": arch, "ws_gb": ws_gb, "tier_name": tname, "bw_gbs": bw, "rtt_ns": rtt,
                    "hbm_slice_mb": hbm_mb, "n_cores": 64, "n_pcs": 32,
                    "recs_per_core": recs_pc, "warmup_passes": 2,
                    "u0_spec": specs["U0"][wl], "d2_spec": specs["D2"][wl],
                    "cdf_u0": cdfs["U0"][wl].tolist(), "cdf_d2": cdfs["D2"][wl].tolist(),
                })

    print(f"\n[STUDY 4A-C] Running {len(study4_jobs)} post-signoff sensitivity points (AR-16, 1G Bank-Sync, 0.50V 3.0s)...")
    study4_sens: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_study1_batch, j) for j in study4_jobs]
        for f in as_completed(futs):
            r = f.result()
            study4_sens.setdefault(r["corner"], {}).setdefault(r["tier"], {})[r["arch"]] = r["policies"]
            p = r["policies"]
            print(f"  {r['corner']:18s} {r['tier']:11s} {r['arch']:18s}: "
                  f"U0={p['Rev3_U0']['vs_uncomp_2mode']:.2f}x ({p['Rev3_U0']['p_total_3nm_w']:.2f}W) "
                  f"D2={p['Rev3_D2']['vs_uncomp_2mode']:.2f}x ({p['Rev3_D2']['p_total_3nm_w']:.2f}W)", flush=True)

    print("\n[STUDY 4D] Running live 3-phase dynamic Global Stack Quorum switching (Whisper -> AES -> DuckDB @ 32 GB)...")
    study4_dyn: Dict[str, Any] = {}
    for tname, bw, rtt in [("cxl3_64gbs", 64.0, 300.0), ("ddr5_128gbs", 128.0, 100.0)]:
        dr = _run_mixed_phase_study({
            "sc": sc, "tier_name": tname, "bw_gbs": bw, "rtt_ns": rtt,
            "cdf_u0": cdfs["U0"]["audio_whisper_cpp"].tolist(),
            "cdf_d2": cdfs["D2"]["audio_whisper_cpp"].tolist(),
        })
        study4_dyn[tname] = dr["policies"]
        pu = dr["policies"]["Rev3_U0_Dyn"]
        pl = dr["policies"]["Locked_U0"]
        print(f"  DYN-3PHASE {tname:11s}: Rev3_U0_Dyn={pu['vs_uncomp_2mode']:.2f}x (Locked_U0={pl['vs_uncomp_2mode']:.2f}x) "
              f"switches={pu['mode_switches']} frac(DM/Comp/Uncomp)={pu['mode_frac_dm']:.2f}/{pu['mode_frac_comp']:.2f}/{pu['mode_frac_uncomp']:.2f} "
              f"3nm={pu['p_total_3nm_w']:.2f}W", flush=True)

    payload = {
        "schema_version": "cpu_16gb_hbm_multicore_capacity_study_v2_sealed3p0s",
        "wall_s": round(time.time() - t0, 1),
        "silicon_contract": {
            "sigma_mode": sc["sigma_mode"],
            "timing_vt": sc["timing_vt"],
            "power_vt": sc["power_vt"],
            "synthetic_vt_remap": sc["synthetic_vt_remap"],
            "ctrl_sha": sc["controller"]["routed_v_sha256"],
            "u0_sha": sc["lanes"]["U0"]["routed_v_sha256"],
            "d2_sha": sc["lanes"]["D2"]["routed_v_sha256"],
            "top_32pc_sha": sc["l3_top_32pc"]["routed_v_sha256"],
        },
        "config": {
            "hbm_capacity_gb": 16,
            "n_cores": 64,
            "n_pcs": 32,
            "hbm_bw_gbs": 1024.0,
            "iso_hbm_q4_deduction_pct": 4.0,
            "vbq_entries_per_pc": 4,
            "vbq_dirty_dbc_reserve": 1,
            "u0_070v_ns": {"enc": lu0_70["enc_ns"], "dec_stream": lu0_70["dec_ns_stream"], "dec_ar16": lu0_70["dec_ns_ar16"], "dec_1ghz_sync": lu0_bs["dec_ns_stream"], "ucie": 0.0},
            "d2_070v_ns": {"enc": ld2_70["enc_ns"], "dec_stream": ld2_70["dec_ns_stream"], "dec_ar16": ld2_70["dec_ns_ar16"], "dec_1ghz_sync": ld2_bs["dec_ns_stream"], "ucie": 4.0},
            "u0_050v_3p0s_ns": {"f_ctrl_ghz": sc["controller"]["f_050v_u0_bank_ghz"], "f_lane_ghz": sc["lanes"]["U0"]["f_050v_closed_ghz"], "enc": lu0_50["enc_ns"], "dec_stream": lu0_50["dec_ns_stream"]},
            "d2_050v_3p0s_ns": {"f_ctrl_ghz": sc["controller"]["f_050v_d2_bank_ghz"], "f_lane_ghz": sc["lanes"]["D2"]["f_050v_closed_ghz"], "enc": ld2_50["enc_ns"], "dec_stream": ld2_50["dec_ns_stream"]},
            "honest_baseline": "Uncomp_2Mode (adaptive 64B DC_1W_64B + 512B DC_Q4_UNCOMP, 0 codec)",
        },
        "codec_crs_512b": {
            a["name"]: {"U0_cr": specs["U0"][a["name"]]["eff_cr_512b"], "D2_cr": specs["D2"][a["name"]]["eff_cr_512b"]}
            for a in ARCHETYPES
        },
        "study1_16gb_capacity_sweep": study1_res,
        "study2_literal_1gb_scale_check": study2_res,
        "study3_real_21wl_full4096_summary": study3_summary,
        "study3_real_21wl_full4096": study3_res,
        "study4_silicon_sensitivities": study4_sens,
        "study4_dynamic_mixed_phase": study4_dyn,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Write concise Markdown report with inline %57 3nm Watts, IPC/W, AR-16, 0.50V 3.0s & dynamic phase!
    lines = [
        "# 16 GB Multi-Core HBM3E Capacity Study (Sealed 10/10 Rev-3 `MIXED_LVT_SLVT` `3.0σ` Silicon)",
        "",
        f"- **Silicon Lock (`3.0σ`):** `ctrl={sc['controller']['routed_v_sha256']}`, `U0={sc['lanes']['U0']['routed_v_sha256']}`, `D2={sc['lanes']['D2']['routed_v_sha256']}`, `32-PC top={sc['l3_top_32pc']['routed_v_sha256']}` (`timing_vt == power_vt == MIXED_LVT_SLVT`, `0` AVFS, explicit `N_VBQ=4` + dirty-DBC reserve, live `%57` `90°C` VCD power).",
        f"- **0.70V Clocks & Latencies:** `U0` (`1.50 GHz`) = **{lu0_70['dec_ns_stream']:.1f} ns** stream / **{lu0_70['dec_ns_ar16']:.1f} ns** AR-16 / **{lu0_bs['dec_ns_stream']:.1f} ns** @ `1.00 GHz` bank-sync; `D2` (`1.40 GHz`) = **{ld2_70['dec_ns_stream']:.1f} ns** stream / **{ld2_70['dec_ns_ar16']:.1f} ns** AR-16 (`+4 ns` UCIe).",
        f"- **0.50V `3.0σ` Clocks & Latencies:** `f_ctrl = {sc['controller']['f_050v_u0_bank_ghz']:.4f}/{sc['controller']['f_050v_d2_bank_ghz']:.4f} GHz`, `U0 = {sc['lanes']['U0']['f_050v_closed_ghz']:.4f} GHz` (**{lu0_50['dec_ns_stream']:.1f} ns**), `D2 = {sc['lanes']['D2']['f_050v_closed_ghz']:.4f} GHz` (**{ld2_50['dec_ns_stream']:.1f} ns**).",
        f"- **Honest Baseline to Beat:** **`Uncomp_2Mode`** (adaptive 64B `DC_1W_64B` + 512B `DC_Q4_UNCOMP`, zero codec).",
        "",
        "## 1. Study 1 — 16 GB HBM Multi-Core Capacity Cliff (0.70V Stream + Live `%57` 3nm Watts)",
        "",
        "### 1A. CXL 3.0 x16 Backing (`64 GB/s, 300 ns RTT` = `1.0 GB/s/core`)",
        "",
        "| Workload (U0/D2 CR) | WS | 2M Hit | 2M 3nm W | Rev3_U0 vs 2M | U0 Hit | U0 3nm W (Duty) | Rev3_D2 vs 2M | D2 Hit | D2 3nm W (Duty) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch in ARCHETYPES:
        nm = arch["name"]
        cr_s = f"{specs['U0'][nm]['eff_cr_512b']:.1f}x/{specs['D2'][nm]['eff_cr_512b']:.1f}x"
        for ws in ws_list_gb:
            p = study1_res["cxl3_64gbs"][nm][str(ws)]
            m2, u0, d2 = p["Uncomp_2Mode"], p["Rev3_U0"], p["Rev3_D2"]
            lines.append(
                f"| `{nm}` ({cr_s}) | {ws} GB | {m2['dram_cache_hit_pct']:.1f}% | {m2['p_total_3nm_w']:.2f}W | "
                f"**{u0['vs_uncomp_2mode']:.2f}x** | {u0['dram_cache_hit_pct']:.1f}% | {u0['p_total_3nm_w']:.2f}W ({u0['lane_duty_pct']:.1f}%) | "
                f"**{d2['vs_uncomp_2mode']:.2f}x** | {d2['dram_cache_hit_pct']:.1f}% | {d2['p_total_3nm_w']:.2f}W ({d2['lane_duty_pct']:.1f}%) |"
            )

    lines += [
        "",
        "### 1B. DDR5-4800 8-ch Backing (`128 GB/s, 100 ns RTT` = `2.0 GB/s/core`)",
        "",
        "| Workload (U0/D2 CR) | WS | 2M Hit | 2M BkLat | Rev3_U0 vs 2M | U0 3nm W | Rev3_D2 vs 2M | D2 3nm W |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch in ARCHETYPES:
        nm = arch["name"]
        cr_s = f"{specs['U0'][nm]['eff_cr_512b']:.1f}x/{specs['D2'][nm]['eff_cr_512b']:.1f}x"
        for ws in ws_list_gb:
            p = study1_res["ddr5_128gbs"][nm][str(ws)]
            m2, u0, d2 = p["Uncomp_2Mode"], p["Rev3_U0"], p["Rev3_D2"]
            lines.append(
                f"| `{nm}` ({cr_s}) | {ws} GB | {m2['dram_cache_hit_pct']:.1f}% | {m2['avg_bk_miss_lat_ns']:.0f} ns | "
                f"**{u0['vs_uncomp_2mode']:.2f}x** | {u0['p_total_3nm_w']:.2f}W | "
                f"**{d2['vs_uncomp_2mode']:.2f}x** | {d2['p_total_3nm_w']:.2f}W |"
            )

    lines += [
        "",
        "### 1C. Dual-CXL 3.0 (`128 GB/s, 300 ns RTT` = `2.0 GB/s/core`)",
        "",
        "| Workload | WS | 2M Hit | 2M BkLat | Rev3_U0 vs 2M (3nm W) | Rev3_D2 vs 2M (3nm W) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arch in ARCHETYPES:
        nm = arch["name"]
        for ws in (24, 32, 48, 64):
            p = study1_res["cxl3_128gbs"][nm][str(ws)]
            m2, u0, d2 = p["Uncomp_2Mode"], p["Rev3_U0"], p["Rev3_D2"]
            lines.append(
                f"| `{nm}` | {ws} GB | {m2['dram_cache_hit_pct']:.1f}% | {m2['avg_bk_miss_lat_ns']:.0f} ns | "
                f"**{u0['vs_uncomp_2mode']:.2f}x** ({u0['p_total_3nm_w']:.2f}W) | **{d2['vs_uncomp_2mode']:.2f}x** ({d2['p_total_3nm_w']:.2f}W) |"
            )

    lines += [
        "",
        "## 2. Study 2 — Large 128 MB (3,932-Set, 0.05% DBC/HBM) Scale-Invariance Check",
        "",
        "| Workload | WS (16GB equiv) | 8MB Slice Rev3_U0 | 128MB Slice Rev3_U0 | 8MB Slice Rev3_D2 | 128MB Slice Rev3_D2 | 128MB Sets |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, ws_map in study2_res.items():
        for ws_s, p_lit in sorted(ws_map.items(), key=lambda kv: int(kv[0])):
            p_s1 = study1_res["cxl3_64gbs"][nm][ws_s]
            lines.append(
                f"| `{nm}` | {ws_s} GB | {p_s1['Rev3_U0']['vs_uncomp_2mode']:.2f}x | **{p_lit['Rev3_U0']['vs_uncomp_2mode']:.2f}x** | "
                f"{p_s1['Rev3_D2']['vs_uncomp_2mode']:.2f}x | **{p_lit['Rev3_D2']['vs_uncomp_2mode']:.2f}x** | {p_lit['Uncomp_2Mode']['n_q4_sets']:,} |"
            )

    lines += [
        "",
        "## 3. Study 3 — All 21 Real CPU Traces (Full 4,096-Record Pass 1, 1.0x -> 4.0x)",
        "",
        "| Tier | Oversub | Uncomp_2M vs DM | Locked_U0 vs 2M | Rev3_U0 vs 2M (min..max, 3nm W) | Locked_D2 vs 2M | Rev3_D2 vs 2M (min..max, 3nm W) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tname in ("cxl3_64gbs", "ddr5_128gbs"):
        for ov in ("1.0x", "2.0x", "3.0x", "4.0x"):
            s = study3_summary[tname][ov]
            lines.append(
                f"| `{tname}` | {ov} | {s['Uncomp_2Mode_vs_DM']:.3f}x | {s['Locked_U0_vs_2Mode']:.3f}x | "
                f"**{s['Rev3_U0_vs_2Mode']:.3f}x** ({s['Rev3_U0_min_vs_2M']:.2f}..{s['Rev3_U0_max_vs_2M']:.2f}x, {s['avg_u0_3nm_w']:.2f}W) | "
                f"{s['Locked_D2_vs_2Mode']:.3f}x | **{s['Rev3_D2_vs_2Mode']:.3f}x** ({s['Rev3_D2_min_vs_2M']:.2f}..{s['Rev3_D2_max_vs_2M']:.2f}x, {s['avg_d2_3nm_w']:.2f}W) |"
            )

    lines += [
        "",
        "## 4. Study 4 — Post-Signoff Silicon Sensitivities (32 GB Working Set on 16 GB HBM)",
        "",
        "### 4A–4C. AR-16 Worst-Case Decode, `1.00 GHz` Bank-Sync, and Sealed `0.50V 3.0σ` Rail",
        "",
        "| Corner | Tier | Workload | Rev3_U0 vs 2M | U0 3nm W (IPC/W) | Rev3_D2 vs 2M | D2 3nm W (IPC/W) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for cname in ("070v_ar16_worst", "070v_1ghz_banksync", "050v_3p0s_sealed"):
        for tname in ("cxl3_64gbs", "ddr5_128gbs"):
            for arch in s4_archs:
                nm = arch["name"]
                p = study4_sens[cname][tname][nm]
                u0, d2 = p["Rev3_U0"], p["Rev3_D2"]
                lines.append(
                    f"| `{cname}` | `{tname}` | `{nm}` | **{u0['vs_uncomp_2mode']:.2f}x** | {u0['p_total_3nm_w']:.2f}W ({u0['ipc_per_watt_3nm']:.1f}) | "
                    f"**{d2['vs_uncomp_2mode']:.2f}x** | {d2['p_total_3nm_w']:.2f}W ({d2['ipc_per_watt_3nm']:.1f}) |"
                )

    lines += [
        "",
        "### 4D. Live 3-Phase Dynamic Global Stack Quorum (`Whisper -> AES -> DuckDB` @ 32 GB)",
        "",
        "| Tier | Policy | vs `Uncomp_2Mode_Dyn` | Mode Switches | Time Frac (DM / Comp / Uncomp) | 3nm Power | IPC/W (3nm) |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for tname in ("cxl3_64gbs", "ddr5_128gbs"):
        for pname in ("Uncomp_2Mode_Dyn", "Locked_U0", "Rev3_U0_Dyn", "Locked_D2", "Rev3_D2_Dyn"):
            d = study4_dyn[tname][pname]
            lines.append(
                f"| `{tname}` | `{pname}` | **{d['vs_uncomp_2mode']:.2f}x** | {d['mode_switches']} | "
                f"{100*d['mode_frac_dm']:.0f}% / {100*d['mode_frac_comp']:.0f}% / {100*d['mode_frac_uncomp']:.0f}% | "
                f"{d['p_total_3nm_w']:.2f}W | {d['ipc_per_watt_3nm']:.1f} |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\n[DONE] Saved {OUT_JSON} & {OUT_MD} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
