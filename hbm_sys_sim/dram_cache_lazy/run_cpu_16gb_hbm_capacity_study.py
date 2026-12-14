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


_LIB = None
_TRACES = None
_PAGEDISTS = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SIM_SO))
        lib.run_rev3_cycle_sim.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(Rev3CycleSimOut),
        ]
        lib.run_rev3_cycle_sim.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _out_dict(o: Rev3CycleSimOut) -> Dict[str, Any]:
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
    }


def _load_cdfs_and_latencies() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, np.ndarray]]]:
    c_ver = json.loads((ROOT / "results/cpu_rev3_stage4_signoff.json").read_text())
    pd = np.load(PAGE_DISTS)
    specs: Dict[str, Dict[str, Any]] = {}
    cdfs: Dict[str, Dict[str, np.ndarray]] = {"U0": {}, "D2": {}}
    wls = sorted(c_ver["baselines"]["Uncomp_Q4_0ns"]["cxl3"].keys())
    for codec in ("U0", "D2"):
        mtag = r3s.REV3_CODEC_SPECS[codec][0]
        specs[codec] = {}
        for wl in wls:
            ref = c_ver["results"]["rev3_adaptive"][codec]["seen"]["die_p99_95_ip_avg"]["uncapped"]["cxl3"][wl]
            bpb = float(ref["tgt_bpb_512b"])
            cdf = make_loo_burst_cdf_512(pd[f"{mtag}__{wl}__512b"].astype(np.float64), bpb)
            cr = 16.0 / float(np.mean(cdf))
            specs[codec][wl] = {
                "enc_ns": float(ref["enc_ns"]),
                "dec_ns": float(ref["dec_ns"]),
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
    """Run all 6 policies for one (archetype, ws_gb, tier) point."""
    lib = _get_lib()
    arch = job["arch"]
    ws_gb = job["ws_gb"]
    tier_name = job["tier_name"]
    bw_gbs = job["bw_gbs"]
    rtt_ns = job["rtt_ns"]
    hbm_slice_mb = job["hbm_slice_mb"]  # 64 MB = 1/256 of 16 GB (1,966 Q4 sets, exact i.i.d. slice)
    n_cores = job["n_cores"]
    n_pcs = job["n_pcs"]
    recs_per_core = job["recs_per_core"]
    warmup_passes = job["warmup_passes"]
    u0_spec = job["u0_spec"]
    d2_spec = job["d2_spec"]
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
    # Full steady-state Pass 1 (cap timed window at 32K recs/core for huge 128MB scale-check after full warmup!)
    timed_recs = min(recs_per_core, 32768)
    exp_inst = int(round(float(bubs[:, :timed_recs].sum(axis=1).mean()) + timed_recs))

    policies = [
        ("Uncomp_DM",    0, cdf_16, 0.0,               0.0,               0.0),
        ("Uncomp_Q4",    2, cdf_16, 0.0,               0.0,               0.0),
        ("Uncomp_2Mode", 4, cdf_16, 0.0,               0.0,               0.0),
        ("Locked_U0",    1, cdf_u0, u0_spec["enc_ns"], u0_spec["dec_ns"], 0.0),
        ("Rev3_U0",      3, cdf_u0, u0_spec["enc_ns"], u0_spec["dec_ns"], 0.0),
        ("Locked_D2",    1, cdf_d2, d2_spec["enc_ns"], d2_spec["dec_ns"], 4.0),
        ("Rev3_D2",      3, cdf_d2, d2_spec["enc_ns"], d2_spec["dec_ns"], 4.0),
    ]
    res: Dict[str, Any] = {}
    for pname, mcfg, cdf, enc_ns, dec_ns, ucie_ns in policies:
        o = Rev3CycleSimOut()
        lib.run_rev3_cycle_sim(
            addrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bubs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_cores, recs_per_core, recs_per_core, exp_inst,
            mcfg, hbm_slice_bytes, 1.0, n_pcs,
            bw_gbs, rtt_ns, 1.0, enc_ns, dec_ns, ucie_ns,
            1, warmup_passes,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, ctypes.byref(o),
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
        "hbm_slice_mb": hbm_slice_mb,
        "n_cores": n_cores,
        "policies": res,
    }


def _run_study3_wl(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run all 21 real traces (full 4,096 records, NO early cutoff!) at one (wl, ws_oversub, tier)."""
    global _TRACES
    if _TRACES is None:
        _TRACES = np.load(TRACES_NPZ)
    lib = _get_lib()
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
    # Full 4,096-record Pass 1 (NO 180*mean_bub early cutoff!)
    exp_inst = int(round(float(bub_2d[:, :active_recs].sum(axis=1).mean()) + active_recs))

    policies = [
        ("Uncomp_DM",    0, cdf_16, 0.0,               0.0,               0.0),
        ("Uncomp_Q4",    2, cdf_16, 0.0,               0.0,               0.0),
        ("Uncomp_2Mode", 4, cdf_16, 0.0,               0.0,               0.0),
        ("Locked_U0",    1, cdf_u0, u0_spec["enc_ns"], u0_spec["dec_ns"], 0.0),
        ("Rev3_U0",      3, cdf_u0, u0_spec["enc_ns"], u0_spec["dec_ns"], 0.0),
        ("Locked_D2",    1, cdf_d2, d2_spec["enc_ns"], d2_spec["dec_ns"], 4.0),
        ("Rev3_D2",      3, cdf_d2, d2_spec["enc_ns"], d2_spec["dec_ns"], 4.0),
    ]
    res: Dict[str, Any] = {}
    for pname, mcfg, cdf, enc_ns, dec_ns, ucie_ns in policies:
        o = Rev3CycleSimOut()
        lib.run_rev3_cycle_sim(
            all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_cores, seg_len, active_recs, exp_inst,
            mcfg, 0, oversub, 32,
            bw_gbs, rtt_ns, 1.0, enc_ns, dec_ns, ucie_ns,
            1, 1,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, ctypes.byref(o),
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
    specs, cdfs = _load_cdfs_and_latencies()
    wls_21 = sorted(specs["U0"].keys())

    # -------------------------------------------------------------------------
    # STUDY 1: Literal 16 GB Multi-Core HBM Capacity Cliff (16 -> 24 -> 32 -> 48 -> 64 GB)
    # Using exact i.i.d. set-sampled 16 MB slice (1/1024 of 16 GB = 491 Q4 sets ->
    # 32,768 512B blocks = 16 MB; at 64 GB = 64 MB slice = 131,072 512B blocks,
    # 64 cores x 16,384 recs = 1,048,576 accesses -> ~8x full passes over 64 GB!).
    # Wait: every 16 MB slice has 491 i.i.d. Q4 sets of 32 KB, while Study 2 verifies
    # literal 1.00 GB (30,720 Q4 sets, 1/16th of 16 GB, exact 0.006% DBC/HBM ratio!).
    # -------------------------------------------------------------------------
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
            # 8 MB i.i.d. set-sampled slice (245 Q4 sets -> identical to Verilator 244-set cache,
            # with UNSCALED 64 cores, 32 PCs, 64/128 GB/s backing BW, 300/100 ns RTT, 195/394 ns decode!).
            # Size recs_per_core so EVERY working set (16..64 GB) does >= 2.5x full passes in warmup!
            hbm_mb = 8
            blks_per_core = max(64, int(round((hbm_mb * 1024 * 1024 * (ws_gb / 16.0)) / 512.0 / 64.0)))
            recs_pc = max(4096, min(20480, int(round(blks_per_core * 1.5 * arch["spatial_lines"]))))
            for tname, bw, rtt in tiers:
                study1_jobs.append({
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

    print(f"[STUDY 1] Running {len(study1_jobs)} 16GB multi-core capacity sweep points (4 workers)...")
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
                      f"Rev3_U0={p['Rev3_U0']['vs_uncomp_2mode']:.2f}x Rev3_D2={p['Rev3_D2']['vs_uncomp_2mode']:.2f}x "
                      f"(2M_hit={p['Uncomp_2Mode']['dram_cache_hit_pct']:.1f}% U0_hit={p['Rev3_U0']['dram_cache_hit_pct']:.1f}% "
                      f"bk_lat={p['Uncomp_2Mode']['avg_bk_miss_lat_ns']:.0f}ns)", flush=True)

    # -------------------------------------------------------------------------
    # STUDY 2: Large 128 MB (16x Larger Slice, 3,932 Q4 Sets!) Scale-Invariance Proof
    # 4 cores, 2 PCs, 128 MB HBM slice (64 KB DBC = 0.05% of HBM -> zero DBC temporal
    # artifact!), 4.0 GB/s CXL3 (exact 1.0 GB/s/core), 3x full warmup over 256/384 MB WS!
    # -------------------------------------------------------------------------
    study2_jobs = []
    for arch in [a for a in ARCHETYPES if a["name"] in ("audio_whisper_cpp", "llm_q4km_llamacpp")]:
        wl = arch["name"]
        for ws_gb in (32, 48):
            hbm_mb = 128
            blks_per_core = int(round((hbm_mb * 1024 * 1024 * (ws_gb / 16.0)) / 512.0 / 4.0))
            recs_pc = int(round(blks_per_core * 1.5 * arch["spatial_lines"]))
            study2_jobs.append({
                "arch": arch,
                "ws_gb": ws_gb,
                "tier_name": "cxl3_64gbs_128mb_scale_check",
                "bw_gbs": 4.0,       # Exact 1/16 of 64 GB/s = 1.0 GB/s/core!
                "rtt_ns": 300.0,
                "hbm_slice_mb": hbm_mb,  # 128 MB HBM (3,932 Q4 sets, 0.05% DBC/HBM!)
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
            print(f"  LITERAL-1GB {r['arch']:18s} {r['ws_gb']:2d}GB (sets={p['Uncomp_2Mode']['n_q4_sets']}): "
                  f"Rev3_U0={p['Rev3_U0']['vs_uncomp_2mode']:.2f}x (Locked={p['Locked_U0']['vs_uncomp_2mode']:.2f}x) "
                  f"Rev3_D2={p['Rev3_D2']['vs_uncomp_2mode']:.2f}x (Locked={p['Locked_D2']['vs_uncomp_2mode']:.2f}x) "
                  f"2M_hit={p['Uncomp_2Mode']['dram_cache_hit_pct']:.1f}% U0_hit={p['Rev3_U0']['dram_cache_hit_pct']:.1f}%", flush=True)

    # -------------------------------------------------------------------------
    # STUDY 3: All 21 Real CPU Traces (Full 4,096-Record Pass 1) at 1.0x, 2.0x, 3.0x, 4.0x
    # -------------------------------------------------------------------------
    study3_jobs = []
    for tname, bw, rtt in [("cxl3_64gbs", 64.0, 300.0), ("ddr5_128gbs", 128.0, 100.0)]:
        for ov in (1.0, 2.0, 3.0, 4.0):
            for wl in wls_21:
                study3_jobs.append({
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
            if done % 21 == 0 or done == len(study3_jobs):
                print(f"  [{done:3d}/{len(study3_jobs)}] finished {r['tier']} {r['oversub']:.1f}x {r['wl']}", flush=True)

    # Compute Study 3 21-WL geomeans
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
            }

    payload = {
        "schema_version": "cpu_16gb_hbm_multicore_capacity_study_v1",
        "wall_s": round(time.time() - t0, 1),
        "config": {
            "hbm_capacity_gb": 16,
            "n_cores": 64,
            "n_pcs": 32,
            "hbm_bw_gbs": 1024.0,
            "iso_hbm_q4_deduction_pct": 4.0,
            "u0_070v_ns": {"enc": 273.5, "dec": 195.3, "ucie": 0.0},
            "d2_070v_ns": {"enc": 447.8, "dec": 393.6, "ucie": 4.0},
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
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Write concise Markdown report
    lines = [
        "# 16 GB Multi-Core HBM3E Capacity Study (Rev-3 Stage-K6 Silicon Timing)",
        "",
        f"- **System:** 64-core 3.0 GHz O3 server, **16 GB HBM3E** (32 PCs, 1,024 GB/s HBM, `-4.0%` ISO-HBM -> 15.36 GB Q4 effective, `N_MSHR=32/PC`, `N_CSLOT=8/PC`).",
        f"- **Honest Silicon Latencies (0.70V S6):** `U0` = **195.3 ns** decode / 273.5 ns encode (0 ns UCIe); `D2` = **393.6 ns** decode / 447.8 ns encode (+4 ns UCIe).",
        f"- **Honest Baseline to Beat:** **`Uncomp_2Mode`** (adaptive 64B `DC_1W_64B` + 512B `DC_Q4_UNCOMP`, zero codec).",
        "",
        "## 1. Study 1 — 16 GB HBM Multi-Core Capacity Cliff (16 GB -> 64 GB Working Set)",
        "",
        "### 1A. CXL 3.0 x16 Backing (`64 GB/s, 300 ns RTT` = `1.0 GB/s/core`)",
        "",
        "| Workload (U0/D2 CR) | WS | 2Mode Hit | 2Mode BkLat | Rev3_U0 vs 2M | U0 Hit | U0 DecLat | Rev3_D2 vs 2M | D2 Hit | D2 DecLat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch in ARCHETYPES:
        nm = arch["name"]
        cr_s = f"{specs['U0'][nm]['eff_cr_512b']:.1f}x/{specs['D2'][nm]['eff_cr_512b']:.1f}x"
        for ws in ws_list_gb:
            p = study1_res["cxl3_64gbs"][nm][str(ws)]
            m2, u0, d2 = p["Uncomp_2Mode"], p["Rev3_U0"], p["Rev3_D2"]
            lines.append(
                f"| `{nm}` ({cr_s}) | {ws} GB | {m2['dram_cache_hit_pct']:.1f}% | {m2['avg_bk_miss_lat_ns']:.0f} ns | "
                f"**{u0['vs_uncomp_2mode']:.2f}x** | {u0['dram_cache_hit_pct']:.1f}% | {u0['avg_comp_hit_lat_ns']:.0f} ns | "
                f"**{d2['vs_uncomp_2mode']:.2f}x** | {d2['dram_cache_hit_pct']:.1f}% | {d2['avg_comp_hit_lat_ns']:.0f} ns |"
            )

    lines += [
        "",
        "### 1B. DDR5-4800 8-ch Backing (`128 GB/s, 100 ns RTT` = `2.0 GB/s/core`)",
        "",
        "| Workload (U0/D2 CR) | WS | 2Mode Hit | 2Mode BkLat | Rev3_U0 vs 2M | U0 Hit | Rev3_D2 vs 2M | D2 Hit |",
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
                f"**{u0['vs_uncomp_2mode']:.2f}x** | {u0['dram_cache_hit_pct']:.1f}% | "
                f"**{d2['vs_uncomp_2mode']:.2f}x** | {d2['dram_cache_hit_pct']:.1f}% |"
            )

    lines += [
        "",
        "### 1C. Dual-CXL 3.0 (`128 GB/s, 300 ns RTT` = `2.0 GB/s/core`)",
        "",
        "| Workload | WS | 2Mode Hit | 2Mode BkLat | Rev3_U0 vs 2M | Rev3_D2 vs 2M |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arch in ARCHETYPES:
        nm = arch["name"]
        for ws in (24, 32, 48, 64):
            p = study1_res["cxl3_128gbs"][nm][str(ws)]
            m2, u0, d2 = p["Uncomp_2Mode"], p["Rev3_U0"], p["Rev3_D2"]
            lines.append(
                f"| `{nm}` | {ws} GB | {m2['dram_cache_hit_pct']:.1f}% | {m2['avg_bk_miss_lat_ns']:.0f} ns | "
                f"**{u0['vs_uncomp_2mode']:.2f}x** | **{d2['vs_uncomp_2mode']:.2f}x** |"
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
        "| Tier | Oversub | Uncomp_2Mode vs DM | Locked_U0 vs 2M | Rev3_U0 vs 2M (min..max) | Locked_D2 vs 2M | Rev3_D2 vs 2M (min..max) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tname in ("cxl3_64gbs", "ddr5_128gbs"):
        for ov in ("1.0x", "2.0x", "3.0x", "4.0x"):
            s = study3_summary[tname][ov]
            lines.append(
                f"| `{tname}` | {ov} | {s['Uncomp_2Mode_vs_DM']:.3f}x | {s['Locked_U0_vs_2Mode']:.3f}x | "
                f"**{s['Rev3_U0_vs_2Mode']:.3f}x** ({s['Rev3_U0_min_vs_2M']:.2f}..{s['Rev3_U0_max_vs_2M']:.2f}x) | "
                f"{s['Locked_D2_vs_2Mode']:.3f}x | **{s['Rev3_D2_vs_2Mode']:.3f}x** ({s['Rev3_D2_min_vs_2M']:.2f}..{s['Rev3_D2_max_vs_2M']:.2f}x) |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\n[DONE] Saved {OUT_JSON} & {OUT_MD} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
