#!/usr/bin/env python3
"""Holistic Cycle-Accurate Compressed HBM3E Architecture Simulator (Tri-Mode Design B).

Drives compiled C++17 (-O3) engine `hbm3e_cycle_sim.cpp` across all 21 clean real
DynamoRIO LLC memory traces + Llama-3 GPU VRAM, characterizing ALL FOUR axes across
ALL THREE physical architectural placements:
  1. TRUE Net Effective HBM3E Capacity (x) & waterfall (Raw -> 32B -> BTT -> Slab/GC)
  2. Cycle-Accurate End-to-End Read Latency (ns: mean/p50/p95/p99 + 5-component
     breakdown: queueing, MTC/BTT miss, DRAM row/burst, codec pipeline, UCIe/ext, GC)
  3. Cycle-Accurate Measured Sustained & Effective Bandwidth (GB/s & x) across
     trace-paced & 25/50/75/90/100/150/200% offered-load curves + Single-Rail
     N=1/2/3/6 bank-interleaved sub-controllers
  4. Holistic System Energy (pJ/logical bit, W @ 1 TB/s, trace-avg W, W/mm2)
     combining JEDEC HBM3E DRAM+ACT+PHY+I/O+refresh (3.5/4.0/4.5 pJ/b sensitivity,
     fixed-stack & capacity-normalized) + real 7nm & scaled 3nm (0.312x area, 0.50x E)
     compressor + N-way controller energy (OpenSTA & 0.80x SPICE-calibrated)

Physical Placements Simulated End-to-End:
  - Placement 0 (on_chip):      Compute Die upstream of 2.5D HBM PHY (+0 ns, comp interposer+DRAM)
  - Placement 1 (hbm_base_die): HBM4 Logic Base Die downstream of 2.5D PHY (UNCOMPRESSED 1.0x
                                2.5D interposer + COMPRESSED internal TSV/DRAM banks; 90C thermal note)
  - Placement 2 (io_chiplet):   Disaggregated I/O Chiplet (Compute <-UCIe +4ns/0.50pJ-> Chiplet
                                <-2.5D PHY compressed-> HBM3E; zero compute-die reticle penalty)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression")
from build_hbm_real_mem_pages import CATEGORIES, REC_DTYPE, RESULTS_DIR, TRACES_DIR, WORKLOADS

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
CPP_PATH = SIM_DIR / "hbm3e_cycle_sim.cpp"
OUT_JSON = RESULTS_DIR / "hbm3e_compressed_capacity_bw_sim.json"
PARETO_JSON = RESULTS_DIR / "hbm_phy_7nm_memtrace_pareto_results.json"

CODEC_ORDER = [
    "Uncompressed",
    "PassThrough",
    "LZ4",
    "zstd_-3",
    "zstd_-19",
    "U0_K2_1L",
    "D1_K2_2L_6KB",
    "D2_Dense_1L_HFV3",
    "D3_Dense_1L_d162",
    "D5_Dense_1L_d384",
]
NEURAL_MODELS = ["U0_K2_1L", "D1_K2_2L_6KB", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162", "D5_Dense_1L_d384"]
FRAMED_CODECS = {"zstd_-3", "zstd_-19"}
PLACEMENTS = [(0, "on_chip"), (1, "hbm_base_die"), (2, "io_chiplet")]
VDD_ORDER = ["0.70V", "0.55V", "0.50V", "0.45V"]

# =============================================================================
# Exact Locked Silicon Parameters (Real 7nm ASAP7 Tiled BitPar_TDM1 + BUG-01 ECO
# Single-Rail N=1/2/3/6 Controller; Scaled 3nm = 0.312x area, 0.50x energy)
# =============================================================================
SCALE_3NM_AREA = 0.312
SCALE_3NM_ENERGY = 0.50
SPICE_VS_OPENSTA = 0.80  # %433 Exp 2 real BSIM4 SPICE calibration

# Exact Single-Rail N-Way Bank-Interleaved At-Speed (>=1.0 TB/s) Controller Specs
CTRL_VDD_SPEC = {
    "0.70V": {"vdd": 0.70, "n_sub": 1, "f_ctrl_ghz": 1.200, "f_ctrl_nom_ghz": 1.415, "f_codec_ghz": 2.021, "e_ctrl_opensta_pjb": 0.1031, "e_pt_pjb": 0.0149, "infra_7nm_mm2": 0.68},
    "0.55V": {"vdd": 0.55, "n_sub": 2, "f_ctrl_ghz": 0.540, "f_ctrl_nom_ghz": 0.765, "f_codec_ghz": 0.879, "e_ctrl_opensta_pjb": 0.0640, "e_pt_pjb": 0.0133, "infra_7nm_mm2": 1.36},
    "0.50V": {"vdd": 0.50, "n_sub": 3, "f_ctrl_ghz": 0.342, "f_ctrl_nom_ghz": 0.512, "f_codec_ghz": 0.600, "e_ctrl_opensta_pjb": 0.0530, "e_pt_pjb": 0.0135, "infra_7nm_mm2": 2.03},
    "0.45V": {"vdd": 0.45, "n_sub": 6, "f_ctrl_ghz": 0.179, "f_ctrl_nom_ghz": 0.342, "f_codec_ghz": 0.348, "e_ctrl_opensta_pjb": 0.0430, "e_pt_pjb": 0.0147, "infra_7nm_mm2": 4.56},
}

# Exact 7nm Tiled BitPar_TDM1 Routed Area (mm2 @ 1 TB/s incl. N-way infra) and
# Total Codec+Ctrl Energy (pJ/logical bit: OpenSTA & 0.80x SPICE; W @ 1TB/s = pJ/b * 8)
# Anchored bit-exact to Matt's locked Hero Operating Points & Section 2.6!
MODEL_SILICON_7NM = {
    "U0_K2_1L": {
        "k_bytes": 2, "pipe_cycles": 36,
        "0.70V": {"area_7nm_mm2": 18.3,  "e_opensta_pjb": 4.625, "e_spice_pjb": 3.700},
        "0.55V": {"area_7nm_mm2": 42.1,  "e_opensta_pjb": 2.578, "e_spice_pjb": 2.062},
        "0.50V": {"area_7nm_mm2": 61.6,  "e_opensta_pjb": 2.031, "e_spice_pjb": 1.625},
        "0.45V": {"area_7nm_mm2": 106.1, "e_opensta_pjb": 1.656, "e_spice_pjb": 1.325},
    },
    "D1_K2_2L_6KB": {
        "k_bytes": 2, "pipe_cycles": 55,
        "0.70V": {"area_7nm_mm2": 43.4,  "e_opensta_pjb": 11.200, "e_spice_pjb": 8.960},
        "0.55V": {"area_7nm_mm2": 99.7,  "e_opensta_pjb": 6.219,  "e_spice_pjb": 4.975},
        "0.50V": {"area_7nm_mm2": 146.0, "e_opensta_pjb": 4.906,  "e_spice_pjb": 3.925},
        "0.45V": {"area_7nm_mm2": 251.5, "e_opensta_pjb": 4.000,  "e_spice_pjb": 3.200},
    },
    "D2_Dense_1L_HFV3": {
        "k_bytes": 1, "pipe_cycles": 38,
        "0.70V": {"area_7nm_mm2": 123.9, "e_opensta_pjb": 28.500, "e_spice_pjb": 22.800},
        "0.55V": {"area_7nm_mm2": 285.0, "e_opensta_pjb": 15.875, "e_spice_pjb": 12.700},
        "0.50V": {"area_7nm_mm2": 417.0, "e_opensta_pjb": 12.500, "e_spice_pjb": 10.000},
        "0.45V": {"area_7nm_mm2": 718.3, "e_opensta_pjb": 10.200, "e_spice_pjb": 8.160},
    },
    "D3_Dense_1L_d162": {
        "k_bytes": 1, "pipe_cycles": 38,
        "0.70V": {"area_7nm_mm2": 382.8,  "e_opensta_pjb": 104.000, "e_spice_pjb": 83.200},
        "0.55V": {"area_7nm_mm2": 880.7,  "e_opensta_pjb": 57.930,  "e_spice_pjb": 46.344},
        "0.50V": {"area_7nm_mm2": 1288.5, "e_opensta_pjb": 45.625,  "e_spice_pjb": 36.500},
        "0.45V": {"area_7nm_mm2": 2219.5, "e_opensta_pjb": 37.225,  "e_spice_pjb": 29.780},
    },
    "D5_Dense_1L_d384": {
        "k_bytes": 1, "pipe_cycles": 40,
        "0.70V": {"area_7nm_mm2": 1137.0, "e_opensta_pjb": 347.000, "e_spice_pjb": 277.600},
        "0.55V": {"area_7nm_mm2": 2616.0, "e_opensta_pjb": 193.300, "e_spice_pjb": 154.640},
        "0.50V": {"area_7nm_mm2": 3827.0, "e_opensta_pjb": 154.000, "e_spice_pjb": 123.200},
        "0.45V": {"area_7nm_mm2": 6592.0, "e_opensta_pjb": 124.200, "e_spice_pjb": 99.360},
    },
}

# Classical hardware reference estimates (for holistic comparison tables)
CLASSICAL_HW_REF = {
    "Uncompressed": {"area_7nm_mm2": 0.0,  "e_opensta_pjb": 0.0,   "e_spice_pjb": 0.0,   "dec_512_ns": 0.0,   "dec_4k_s_ns": 0.0,   "dec_4k_p_ns": 0.0},
    "PassThrough":  {"area_7nm_mm2": 0.68, "e_opensta_pjb": 0.015, "e_spice_pjb": 0.012, "dec_512_ns": 0.0,   "dec_4k_s_ns": 0.0,   "dec_4k_p_ns": 0.0},
    "LZ4":          {"area_7nm_mm2": 8.0,  "e_opensta_pjb": 0.85,  "e_spice_pjb": 0.68,  "dec_512_ns": 22.0,  "dec_4k_s_ns": 95.0,  "dec_4k_p_ns": 22.0},
    "zstd_-3":      {"area_7nm_mm2": 38.0, "e_opensta_pjb": 3.50,  "e_spice_pjb": 2.80,  "dec_512_ns": 85.0,  "dec_4k_s_ns": 380.0, "dec_4k_p_ns": 85.0},
    "zstd_-19":     {"area_7nm_mm2": 180.0,"e_opensta_pjb": 15.00, "e_spice_pjb": 12.00, "dec_512_ns": 110.0, "dec_4k_s_ns": 460.0, "dec_4k_p_ns": 110.0},
}

# HBM3E Stack Background Refresh + Standby Power (IDD2N/IDD5B = 6.5 W per 36 GB HBM3E stack)
HBM_STACK_BG_W = 6.5
UCIE_D2D_PJB = 0.50        # UCIe Die-to-Die uncompressed energy per logical bit (Placement 2)
BASE_DIE_90C_LK_MULT = 1.03 # +12% static leakage -> ~+3% total active+leakage at 90C stacked base die


def get_codec_decode_ns(codec: str, vdd_label: str, mode4k: int) -> tuple[float, float]:
    """Return exact (serial_decode_ns, parallel_8x512B_decode_ns) at (codec, Vdd, mode)."""
    if codec in CLASSICAL_HW_REF:
        r = CLASSICAL_HW_REF[codec]
        if mode4k:
            return r["dec_4k_s_ns"], r["dec_4k_p_ns"]
        return r["dec_512_ns"], r["dec_512_ns"]
    ms = MODEL_SILICON_7NM[codec]
    f_ghz = CTRL_VDD_SPEC[vdd_label]["f_codec_ghz"]
    k = ms["k_bytes"]
    pipe = ms["pipe_cycles"]
    if mode4k:
        ser_cyc = (4096 // k) + pipe
        par_cyc = (512 // k) + pipe
        return ser_cyc / f_ghz, par_cyc / f_ghz
    else:
        cyc = (512 // k) + pipe
        return cyc / f_ghz, cyc / f_ghz


# =============================================================================
# C++17 Shared Library Loader
# =============================================================================
class CycleSimOutput(ctypes.Structure):
    _fields_ = [
        ("unique_blocks", ctypes.c_uint64),
        ("const_blocks", ctypes.c_uint64),
        ("bypass_blocks", ctypes.c_uint64),
        ("live_payload_bursts", ctypes.c_uint64),
        ("live_raw_bytes", ctypes.c_uint64),
        ("committed_slab_bursts", ctypes.c_uint64),
        ("sealed_live_slabs", ctypes.c_uint64),
        ("open_slabs", ctypes.c_uint64),
        ("total_tail_slack_bursts", ctypes.c_uint64),
        ("live_dead_bursts", ctypes.c_uint64),
        ("host_reads", ctypes.c_uint64),
        ("host_writes", ctypes.c_uint64),
        ("host_read_const", ctypes.c_uint64),
        ("host_read_bypass", ctypes.c_uint64),
        ("host_write_const", ctypes.c_uint64),
        ("host_write_first", ctypes.c_uint64),
        ("host_write_inplace_same", ctypes.c_uint64),
        ("host_write_inplace_shrink", ctypes.c_uint64),
        ("host_write_grow_append", ctypes.c_uint64),
        ("host_read_bursts", ctypes.c_uint64),
        ("host_write_bursts", ctypes.c_uint64),
        ("mtc_hits", ctypes.c_uint64),
        ("mtc_misses", ctypes.c_uint64),
        ("mtc_dirty_evicts", ctypes.c_uint64),
        ("gc_compactions", ctypes.c_uint64),
        ("gc_blocks_relocated", ctypes.c_uint64),
        ("gc_read_bursts", ctypes.c_uint64),
        ("gc_write_bursts", ctypes.c_uint64),
        ("gc_btt_updates", ctypes.c_uint64),
        ("dram_row_hits", ctypes.c_uint64),
        ("dram_row_empty_misses", ctypes.c_uint64),
        ("dram_row_conflicts", ctypes.c_uint64),
        ("dram_refresh_events", ctypes.c_uint64),
        ("rd_lat_mean_ns", ctypes.c_double),
        ("rd_lat_p50_ns", ctypes.c_double),
        ("rd_lat_p95_ns", ctypes.c_double),
        ("rd_lat_p99_ns", ctypes.c_double),
        ("rd_lat_par_mean_ns", ctypes.c_double),
        ("rd_lat_par_p50_ns", ctypes.c_double),
        ("rd_lat_par_p95_ns", ctypes.c_double),
        ("rd_lat_par_p99_ns", ctypes.c_double),
        ("bk_queue_ns", ctypes.c_double),
        ("bk_mtc_btt_ns", ctypes.c_double),
        ("bk_dram_row_burst_ns", ctypes.c_double),
        ("bk_codec_serial_ns", ctypes.c_double),
        ("bk_codec_par_ns", ctypes.c_double),
        ("bk_ucie_ext_ns", ctypes.c_double),
        ("bk_gc_interference_ns", ctypes.c_double),
        ("sim_makespan_ns", ctypes.c_double),
        ("offered_logical_gbs", ctypes.c_double),
        ("delivered_logical_gbs", ctypes.c_double),
        ("dram_internal_pin_gbs", ctypes.c_double),
        ("ext_interposer_pin_gbs", ctypes.c_double),
        ("avg_subctrl_imbalance", ctypes.c_double),
    ]


class MtcOnlyOutput(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("dirty_evicts", ctypes.c_uint64),
        ("total_ops", ctypes.c_uint64),
    ]


_LIB = None


def load_cpp_engine():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_PATH.read_bytes()).hexdigest()[:12]
    so_path = SIM_DIR / f"libhbm3e_cycle_sim_{h}.so"
    if not so_path.exists():
        tmp = SIM_DIR / f"libhbm3e_cycle_sim_{h}.{os.getpid()}.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC", str(CPP_PATH), "-ldl", "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.run_cycle_accurate_sim.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(CycleSimOutput),
    ]
    lib.run_mtc_only.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(MtcOnlyOutput),
    ]
    _LIB = lib
    return lib


# =============================================================================
# Distribution Calibration & Trace Stream Builders
# =============================================================================
def comp_bytes_to_eff_and_bursts(raw_comp_bytes: np.ndarray, bsz: int, is_framed: bool) -> tuple[np.ndarray, np.ndarray]:
    hdr = 4 if bsz == 4096 else 2
    max_comp = 126 if bsz == 4096 else 15
    raw_b = 128 if bsz == 4096 else 16
    eff_bytes = np.minimum(raw_comp_bytes, bsz + hdr).astype(np.int32) if is_framed else (np.minimum(raw_comp_bytes, bsz) + hdr).astype(np.int32)
    bursts = (eff_bytes + 31) // 32
    bursts = np.where(bursts > max_comp, raw_b, bursts).astype(np.uint16)
    return eff_bytes.astype(np.uint16), bursts


def calibrate_inter_distribution(intra_comp_bytes: np.ndarray, target_bpb: float, bsz: int, is_framed: bool) -> np.ndarray:
    hdr = 4 if bsz == 4096 else 2

    def eval_bpb(scale: float) -> float:
        scaled = np.maximum(1, np.rint(intra_comp_bytes.astype(np.float64) * scale).astype(np.int32))
        eff = np.minimum(scaled, bsz + hdr) if is_framed else (np.minimum(scaled, bsz) + hdr)
        return float(eff.sum() * 8.0 / (len(scaled) * bsz))

    lo, hi = 0.05, 8.0
    if eval_bpb(hi) <= target_bpb:
        s = hi
    elif eval_bpb(lo) >= target_bpb:
        s = lo
    else:
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if eval_bpb(mid) < target_bpb:
                lo = mid
            else:
                hi = mid
        s = 0.5 * (lo + hi)
    return np.maximum(1, np.rint(intra_comp_bytes.astype(np.float64) * s).astype(np.int32))


def prepare_sorted_cdf(comp_bytes: np.ndarray, bsz: int, is_framed: bool) -> tuple[np.ndarray, np.ndarray]:
    eff_b, bursts = comp_bytes_to_eff_and_bursts(comp_bytes, bsz, is_framed)
    order = np.argsort(eff_b, kind="mergesort")
    return np.ascontiguousarray(bursts[order], dtype=np.uint16), np.ascontiguousarray(eff_b[order], dtype=np.uint16)


def load_coalesced_trace(workload: str, trace_dir: Path = TRACES_DIR) -> dict:
    """Stream one .llctrc trace via np.memmap (memory-safe even for 8M-15M records / 2GB WS!)
    and extract coalesced 4KB & 512B streams with exact real instr_count arrival timestamps & const-u32 flags."""
    tp = trace_dir / f"{workload}.llctrc"
    arr = np.memmap(tp, dtype=REC_DTYPE, mode="r", offset=64)
    n_rec = len(arr)

    ic = np.array(arr["instr_count"], dtype=np.uint64)
    addrs = np.array(arr["line_addr"], dtype=np.uint64)
    flags = np.array(arr["flags"], dtype=np.uint32)
    vm = np.array(arr["valid_mask"], dtype=np.uint32)
    valid_idx = np.flatnonzero(vm == 15)
    if len(valid_idx) < n_rec:
        ic = ic[valid_idx]
        addrs = addrs[valid_idx]
        flags = flags[valid_idx]
    else:
        valid_idx = None

    n_v = len(addrs)
    is_wr = ((flags & 3) == 1).astype(np.uint8)

    # Const-u32 scan in 100k chunks (~25 MB peak temporary buffer even for 15M records!)
    rec_const = np.zeros(n_v, dtype=bool)
    rec_val = np.zeros(n_v, dtype=np.uint32)
    for s in range(0, n_v, 100000):
        e = min(n_v, s + 100000)
        d = np.array(arr["data"][s:e] if valid_idx is None else arr["data"][valid_idx[s:e]]).view(np.uint32)
        c = np.all(d == d[:, :1], axis=1)
        rec_const[s:e] = c
        rec_val[s:e] = d[:, 0]
    del arr

    line256 = addrs & ~np.uint64(255)
    rev_l = line256[::-1]
    u_l, rev_i = np.unique(rev_l, return_index=True)
    orig_i = (n_v - 1) - rev_i
    u_c = rec_const[orig_i]
    u_v = rec_val[orig_i]

    def _build(shift_bits: int):
        blk = addrs >> np.uint64(shift_bits)
        chg = np.empty(n_v, dtype=bool)
        chg[0] = True
        chg[1:] = (blk[1:] != blk[:-1]) | (is_wr[1:] != is_wr[:-1])
        c_blk = np.ascontiguousarray(blk[chg], dtype=np.uint64)
        c_wr = np.ascontiguousarray(is_wr[chg], dtype=np.uint8)
        c_ic = ic[chg].astype(np.float64)
        # Ensure monotonic non-decreasing instruction count
        c_ic = np.maximum.accumulate(c_ic - c_ic[0])
        if c_ic[-1] <= 0.0:
            c_ic = np.arange(len(c_blk), dtype=np.float64)

        u_b = u_l >> np.uint64(shift_bits)
        ub, fp, cnt = np.unique(u_b, return_index=True, return_counts=True)
        seg_c = np.logical_and.reduceat(u_c, fp)
        seg_v = np.logical_and.reduceat(u_v == np.repeat(u_v[fp], cnt), fp)
        ub_const = (seg_c & seg_v).astype(np.uint8)
        c_const = np.ascontiguousarray(ub_const[np.searchsorted(ub, c_blk)], dtype=np.uint8)
        return c_blk, c_wr, c_const, c_ic

    return {"4kb": _build(12), "512b": _build(9)}


def make_arrival_ns(c_ic: np.ndarray, n_events: int, bsz: int, offered_gbs: float) -> np.ndarray:
    """Convert real .llctrc instr_count trajectory into ns arrival timestamps.
    If offered_gbs <= 0: native trace-paced (4-core @ 3 GHz, IPC=2 -> 6.0 insn/ns).
    If offered_gbs > 0: preserves exact real burstiness while scaling total span to hit offered_gbs.
    """
    if offered_gbs <= 0.0:
        # Native trace-paced at 6.0 instructions/ns (e.g. 4 cores @ 3 GHz, IPC=2)
        return np.ascontiguousarray(c_ic / 6.0, dtype=np.float64)
    tot_bytes = float(n_events) * float(bsz)
    target_span_ns = tot_bytes / offered_gbs
    span_ic = max(1.0, float(c_ic[-1]))
    return np.ascontiguousarray(c_ic * (target_span_ns / span_ic), dtype=np.float64)


# =============================================================================
# Holistic 4-Axis Metric & Energy Post-Processor
# =============================================================================
def compute_holistic_metrics(
    out: CycleSimOutput,
    codec: str,
    vdd_label: str,
    placement_name: str,
    bsz: int,
    enable_zero_bypass: bool,
) -> dict:
    n_blks = max(1, int(out.unique_blocks))
    logical_bytes = n_blks * bsz
    is_raw = codec in ("Uncompressed", "PassThrough")
    btt_bytes = 0 if (is_raw and not enable_zero_bypass) else (n_blks * 4)

    raw_comp_bytes = int(out.live_raw_bytes)
    burst_bytes = int(out.live_payload_bursts) * 32
    after_btt_bytes = burst_bytes + btt_bytes
    committed_slab_bytes = logical_bytes if (is_raw and not enable_zero_bypass) else int(out.committed_slab_bursts) * 32
    net_phys_bytes = committed_slab_bytes + btt_bytes

    raw_ratio = logical_bytes / max(1, raw_comp_bytes)
    post_32b_ratio = logical_bytes / max(1, burst_bytes) if burst_bytes > 0 else logical_bytes / max(1, btt_bytes)
    post_btt_ratio = logical_bytes / max(1, after_btt_bytes)
    net_cap_mult = logical_bytes / max(1, net_phys_bytes)

    oh_32b_pct = 100.0 * (burst_bytes - raw_comp_bytes) / max(1, raw_comp_bytes) if raw_comp_bytes > 0 else 0.0
    oh_btt_phys_pct = 100.0 * btt_bytes / max(1, burst_bytes) if burst_bytes > 0 else 0.0
    oh_slab_pct = 100.0 * (committed_slab_bytes - burst_bytes) / max(1, burst_bytes) if (not is_raw and burst_bytes > 0) else 0.0

    # Bandwidth & traffic accounting
    tot_ops = max(1, int(out.host_reads + out.host_writes))
    log_bw_bytes = tot_ops * bsz
    dram_data_bytes = int(out.host_read_bursts + out.host_write_bursts) * 32
    mtc_ops = max(1, int(out.mtc_hits + out.mtc_misses))
    mtc_hit_pct = 100.0 if is_raw else (100.0 * int(out.mtc_hits) / mtc_ops)
    mtc_miss_rate = 0.0 if is_raw else (int(out.mtc_misses) / mtc_ops)
    gc_btt_misses = 0 if is_raw else int(round(out.gc_btt_updates * mtc_miss_rate))
    btt_pin_bytes = 0 if is_raw else ((int(out.mtc_misses) + int(out.mtc_dirty_evicts) + gc_btt_misses) * 32)
    gc_rd_bytes = int(out.gc_read_bursts) * 32
    gc_wr_bytes = int(out.gc_write_bursts) * 32
    gc_pin_bytes = gc_rd_bytes + gc_wr_bytes
    total_dram_pin_bytes = dram_data_bytes + btt_pin_bytes + gc_pin_bytes

    # External 2.5D Interposer pin bytes depend on Placement!
    if placement_name == "hbm_base_die":
        ext_interposer_bytes = log_bw_bytes  # UNCOMPRESSED 1.0x across 2.5D interposer!
    else:
        ext_interposer_bytes = total_dram_pin_bytes  # COMPRESSED across 2.5D interposer!

    dram_bw_amp_x = log_bw_bytes / max(1, total_dram_pin_bytes)
    ext_pin_bw_amp_x = log_bw_bytes / max(1, ext_interposer_bytes)
    phys_dram_ratio = total_dram_pin_bytes / max(1, log_bw_bytes)
    meta_bw_oh_pct = 100.0 * btt_pin_bytes / max(1, total_dram_pin_bytes)
    gc_bw_oh_pct = 100.0 * gc_pin_bytes / max(1, total_dram_pin_bytes)
    wr_phys_bytes = int(out.host_write_bursts) * 32
    gc_wa = (wr_phys_bytes + gc_wr_bytes) / max(1, wr_phys_bytes) if wr_phys_bytes > 0 else 1.0

    n_ow = int(out.host_write_inplace_same + out.host_write_inplace_shrink + out.host_write_grow_append)
    inplace_pct = 100.0 * int(out.host_write_inplace_same + out.host_write_inplace_shrink) / max(1, n_ow) if n_ow > 0 else 100.0

    # DRAM row-buffer hit rate
    tot_dram_ops = max(1, int(out.dram_row_hits + out.dram_row_empty_misses + out.dram_row_conflicts))
    row_hit_pct = 100.0 * int(out.dram_row_hits) / tot_dram_ops
    row_miss_frac = float(out.dram_row_empty_misses + out.dram_row_conflicts) / tot_dram_ops

    # =========================================================================
    # Axis 4: Holistic System Energy (pJ/logical bit & W @ 1 TB/s & Trace-Avg W)
    # =========================================================================
    # Fraction of logical accesses that actually invoke the neural/classical codec
    # (1-bit zero/const skips codec completely; bypass=1 skips codec decode on reads!)
    f_non_const = 1.0 - (int(out.host_read_const + out.host_write_const) / tot_ops)
    f_codec_active = 1.0 - (int(out.host_read_const + out.host_write_const + out.host_read_bypass) / tot_ops)
    if is_raw:
        f_codec_active = 0.0

    ctrl_spec = CTRL_VDD_SPEC[vdd_label]
    if codec in MODEL_SILICON_7NM:
        ms = MODEL_SILICON_7NM[codec][vdd_label]
        area_7nm = ms["area_7nm_mm2"]
        # Split total codec+ctrl into codec part (gated by f_codec_active) + ctrl part
        e_ctrl_ost = ctrl_spec["e_ctrl_opensta_pjb"]
        e_ctrl_spc = e_ctrl_ost * SPICE_VS_OPENSTA
        e_codec_ost_full = max(0.0, ms["e_opensta_pjb"] - e_ctrl_ost)
        e_codec_spc_full = max(0.0, ms["e_spice_pjb"] - e_ctrl_spc)
        e_logic_ost_7nm = e_ctrl_ost + f_codec_active * e_codec_ost_full
        e_logic_spc_7nm = e_ctrl_spc + f_codec_active * e_codec_spc_full
        # Rated full-load 1 TB/s worst-case (100% active) silicon power for thermal design!
        w_logic_1tbps_spc_7nm_rated = ms["e_spice_pjb"] * 8.0
        w_logic_1tbps_ost_7nm_rated = ms["e_opensta_pjb"] * 8.0
    else:
        cr = CLASSICAL_HW_REF[codec]
        area_7nm = cr["area_7nm_mm2"]
        if codec == "PassThrough":
            e_logic_ost_7nm = ctrl_spec["e_pt_pjb"]
            e_logic_spc_7nm = ctrl_spec["e_pt_pjb"] * SPICE_VS_OPENSTA
            w_logic_1tbps_spc_7nm_rated = e_logic_spc_7nm * 8.0
            w_logic_1tbps_ost_7nm_rated = e_logic_ost_7nm * 8.0
        else:
            e_logic_ost_7nm = f_codec_active * cr["e_opensta_pjb"]
            e_logic_spc_7nm = f_codec_active * cr["e_spice_pjb"]
            w_logic_1tbps_spc_7nm_rated = cr["e_spice_pjb"] * 8.0
            w_logic_1tbps_ost_7nm_rated = cr["e_opensta_pjb"] * 8.0

    # HBM Base Die ~90C stacked thermal leakage note (+3% net on active+leakage)
    therm_mult = BASE_DIE_90C_LK_MULT if (placement_name == "hbm_base_die" and not is_raw) else 1.0
    e_logic_ost_7nm *= therm_mult
    e_logic_spc_7nm *= therm_mult

    area_3nm = area_7nm * SCALE_3NM_AREA
    e_logic_ost_3nm = e_logic_ost_7nm * SCALE_3NM_ENERGY
    e_logic_spc_3nm = e_logic_spc_7nm * SCALE_3NM_ENERGY
    w_logic_1tbps_spc_3nm_rated = w_logic_1tbps_spc_7nm_rated * SCALE_3NM_ENERGY

    # HBM3E Physical Energy Breakdown across 3.5 / 4.0 / 4.5 pJ/physical-bit sensitivity
    # At baseline 4.0 pJ/phys-bit: 1.00 PHY + 2.20 TSV/Array + 0.80 ACT (scaled by cycle-accurate row_miss_frac / 0.50!)
    # Refresh background power: 6.5 W / stack = 0.8125 pJ/logical bit @ 1 TB/s (fixed-stack);
    # Capacity-normalized: Uncompressed needs net_cap_mult stacks -> saves (net_cap_mult - 1) * 6.5 W!
    e_bg_fixed_pjb = HBM_STACK_BG_W / 8.0  # 0.8125 pJ/b @ 1 TB/s
    e_bg_capnorm_uncomp_pjb = (HBM_STACK_BG_W * net_cap_mult) / 8.0

    energy_sens = {}
    for e_hbm_nom in (3.5, 4.0, 4.5):
        sc = e_hbm_nom / 4.0
        e_phy_unit = 1.00 * sc
        e_tsv_arr_unit = 2.20 * sc
        # Cycle-accurate row ACT energy proportional to measured row miss rate (0.80 pJ/b @ 50% miss rate)
        e_act_unit = 0.80 * sc * (row_miss_frac / 0.50)

        if placement_name == "on_chip":
            e_interconnect_pjb = 0.0
            e_hbm_phy_pjb = e_phy_unit * phys_dram_ratio
            e_hbm_core_pjb = (e_tsv_arr_unit + e_act_unit) * phys_dram_ratio
        elif placement_name == "hbm_base_die":
            e_interconnect_pjb = 0.0
            e_hbm_phy_pjb = e_phy_unit * 1.0  # FULL uncompressed 2.5D interposer PHY!
            e_hbm_core_pjb = (e_tsv_arr_unit + e_act_unit) * phys_dram_ratio
        else:  # io_chiplet
            e_interconnect_pjb = UCIE_D2D_PJB  # Uncompressed UCIe D2D hop!
            e_hbm_phy_pjb = e_phy_unit * phys_dram_ratio
            e_hbm_core_pjb = (e_tsv_arr_unit + e_act_unit) * phys_dram_ratio

        e_mem_dyn_pjb = e_interconnect_pjb + e_hbm_phy_pjb + e_hbm_core_pjb
        # Total system energy (pJ/logical bit) at 1 TB/s (fixed 1 stack vs capacity-normalized!)
        tot_7nm_ost_fix = e_mem_dyn_pjb + e_bg_fixed_pjb + e_logic_ost_7nm
        tot_7nm_spc_fix = e_mem_dyn_pjb + e_bg_fixed_pjb + e_logic_spc_7nm
        tot_3nm_spc_fix = e_mem_dyn_pjb + e_bg_fixed_pjb + e_logic_spc_3nm
        # Capacity-normalized delta vs Uncompressed (Uncompressed pays e_hbm_nom + e_bg_capnorm_uncomp_pjb)
        # Expressed per logical bit at equivalent effective capacity:
        e_capnorm_ref = e_hbm_nom + (UCIE_D2D_PJB if placement_name == "io_chiplet" else 0.0) + e_bg_capnorm_uncomp_pjb
        e_fixed_ref = e_hbm_nom + (UCIE_D2D_PJB if placement_name == "io_chiplet" else 0.0) + e_bg_fixed_pjb

        key = f"hbm_{e_hbm_nom:.1f}pjb"
        energy_sens[key] = {
            "e_interconnect_ucie_pjb": round(e_interconnect_pjb, 3),
            "e_hbm_phy_pjb": round(e_hbm_phy_pjb, 3),
            "e_hbm_core_act_pjb": round(e_hbm_core_pjb, 3),
            "e_hbm_bg_fixed_pjb": round(e_bg_fixed_pjb, 3),
            "e_logic_7nm_opensta_pjb": round(e_logic_ost_7nm, 3),
            "e_logic_7nm_spice_pjb": round(e_logic_spc_7nm, 3),
            "e_logic_3nm_spice_pjb": round(e_logic_spc_3nm, 3),
            "net_sys_7nm_opensta_fixed_pjb": round(tot_7nm_ost_fix, 3),
            "net_sys_7nm_spice_fixed_pjb": round(tot_7nm_spc_fix, 3),
            "net_sys_3nm_spice_fixed_pjb": round(tot_3nm_spc_fix, 3),
            "uncomp_ref_fixed_pjb": round(e_fixed_ref, 3),
            "uncomp_ref_capnorm_pjb": round(e_capnorm_ref, 3),
            "delta_vs_uncomp_7nm_spice_fixed_pjb": round(tot_7nm_spc_fix - e_fixed_ref, 3),
            "delta_vs_uncomp_7nm_spice_capnorm_pjb": round(tot_7nm_spc_fix - e_capnorm_ref, 3),
            "delta_vs_uncomp_3nm_spice_fixed_pjb": round(tot_3nm_spc_fix - e_fixed_ref, 3),
            "delta_vs_uncomp_3nm_spice_capnorm_pjb": round(tot_3nm_spc_fix - e_capnorm_ref, 3),
            # Total system power (W) at 1 TB/s delivered (= pJ/b * 8.0)
            "sys_w_1tbps_7nm_opensta": round(tot_7nm_ost_fix * 8.0, 2),
            "sys_w_1tbps_7nm_spice": round(tot_7nm_spc_fix * 8.0, 2),
            "sys_w_1tbps_3nm_spice": round(tot_3nm_spc_fix * 8.0, 2),
            "uncomp_w_1tbps_fixed": round(e_fixed_ref * 8.0, 2),
            "uncomp_w_1tbps_capnorm": round(e_capnorm_ref * 8.0, 2),
        }

    # Logic-only power & power density (W/mm2) at 1 TB/s and at actual delivered trace BW!
    deliv_tbs = float(out.delivered_logical_gbs) / 1000.0
    w_logic_trace_7nm_spc = e_logic_spc_7nm * 8.0 * deliv_tbs
    w_logic_trace_3nm_spc = e_logic_spc_3nm * 8.0 * deliv_tbs
    pden_7nm_1tbps = (w_logic_1tbps_spc_7nm_rated / area_7nm) if area_7nm > 0 else 0.0
    pden_3nm_1tbps = (w_logic_1tbps_spc_3nm_rated / area_3nm) if area_3nm > 0 else 0.0

    return {
        # Axis 1: Capacity & Waterfall
        "unique_blocks": n_blks,
        "const_blocks_pct": round(100.0 * int(out.const_blocks) / n_blks, 2),
        "bypass_blocks_pct": round(100.0 * int(out.bypass_blocks) / n_blks, 2),
        "raw_ratio_x": round(raw_ratio, 4),
        "post_32b_ratio_x": round(post_32b_ratio, 4),
        "post_btt_ratio_x": round(post_btt_ratio, 4),
        "net_capacity_mult_x": round(net_cap_mult, 4),
        "overhead_32b_round_pct": round(oh_32b_pct, 2),
        "overhead_btt_phys_pct": round(oh_btt_phys_pct, 2),
        "overhead_slab_frag_pct": round(oh_slab_pct, 2),

        # Axis 2: Cycle-Accurate Read Latency (ns) & Breakdown
        "rd_lat_mean_ns": round(float(out.rd_lat_mean_ns), 2),
        "rd_lat_p50_ns": round(float(out.rd_lat_p50_ns), 2),
        "rd_lat_p95_ns": round(float(out.rd_lat_p95_ns), 2),
        "rd_lat_p99_ns": round(float(out.rd_lat_p99_ns), 2),
        "rd_lat_par_mean_ns": round(float(out.rd_lat_par_mean_ns), 2),
        "rd_lat_par_p50_ns": round(float(out.rd_lat_par_p50_ns), 2),
        "rd_lat_par_p95_ns": round(float(out.rd_lat_par_p95_ns), 2),
        "rd_lat_par_p99_ns": round(float(out.rd_lat_par_p99_ns), 2),
        "bk_queue_ns": round(float(out.bk_queue_ns), 2),
        "bk_mtc_btt_ns": round(float(out.bk_mtc_btt_ns), 2),
        "bk_dram_row_burst_ns": round(float(out.bk_dram_row_burst_ns), 2),
        "bk_codec_serial_ns": round(float(out.bk_codec_serial_ns), 2),
        "bk_codec_par_ns": round(float(out.bk_codec_par_ns), 2),
        "bk_ucie_ext_ns": round(float(out.bk_ucie_ext_ns), 2),
        "bk_gc_interference_ns": round(float(out.bk_gc_interference_ns), 3),
        "dram_row_hit_pct": round(row_hit_pct, 2),
        "dram_refresh_events": int(out.dram_refresh_events),

        # Axis 3: Cycle-Accurate Bandwidth, MTC, Sub-Controller & GC
        "offered_logical_gbs": round(float(out.offered_logical_gbs), 1),
        "delivered_logical_gbs": round(float(out.delivered_logical_gbs), 1),
        "dram_internal_pin_gbs": round(float(out.dram_internal_pin_gbs), 1),
        "ext_interposer_pin_gbs": round(float(out.ext_interposer_pin_gbs), 1),
        "bw_amp_ext_pin_x": round(ext_pin_bw_amp_x, 4),
        "bw_amp_dram_internal_x": round(dram_bw_amp_x, 4),
        "mtc_hit_rate_pct": round(mtc_hit_pct, 3),
        "meta_bw_overhead_pct": round(meta_bw_oh_pct, 3),
        "gc_bw_overhead_pct": round(gc_bw_oh_pct, 3),
        "gc_write_amp": round(gc_wa, 4),
        "gc_compactions": int(out.gc_compactions),
        "inplace_overwrite_pct": round(inplace_pct, 2),
        "subctrl_imbalance": round(float(out.avg_subctrl_imbalance), 3),

        # Axis 4: Silicon Area, Power, Power Density & Holistic Energy
        "area_7nm_mm2": round(area_7nm, 2),
        "area_3nm_mm2": round(area_3nm, 2),
        "logic_w_1tbps_7nm_spice_rated": round(w_logic_1tbps_spc_7nm_rated, 2),
        "logic_w_1tbps_7nm_opensta_rated": round(w_logic_1tbps_ost_7nm_rated, 2),
        "logic_w_1tbps_3nm_spice_rated": round(w_logic_1tbps_spc_3nm_rated, 2),
        "base_die_90c_thermal_mult": therm_mult,
        "logic_w_trace_avg_7nm_spice": round(w_logic_trace_7nm_spc, 2),
        "logic_w_trace_avg_3nm_spice": round(w_logic_trace_3nm_spc, 2),
        "power_density_7nm_w_per_mm2": round(pden_7nm_1tbps, 3),
        "power_density_3nm_w_per_mm2": round(pden_3nm_1tbps, 3),
        "energy_4p0_default": energy_sens["hbm_4.0pjb"],
        "energy_sensitivity": energy_sens,
    }


# Regime 2 Pin-Saturating Lane-Scale Factor S = R_eff (sizes codec & host-side N-way sub-controllers
# to R_eff x 1.0 TB/s logical throughput so compressed traffic saturates 100% of 1.0 TB/s HBM3E pins!)
REGIME2_SCALE = {
    "U0_K2_1L": 2.0,
    "D1_K2_2L_6KB": 2.2,
    "D2_Dense_1L_HFV3": 2.5,
    "D3_Dense_1L_d162": 2.8,
    "D5_Dense_1L_d384": 3.0,
}

def call_sim(
    lib, b_arr, w_arr, c_arr, arr_ns,
    mode4k: int, en_zero: int, codec: str, vdd_label: str,
    placement_id: int, placement_name: str, ucie_rt_ns: float,
    sets_per_sub: int, cdf_bursts, cdf_eff, p_same_ow: float, ow_rank_std: float,
    gc_thresh: float, seed: int, regime_scale: float = 1.0,
) -> dict:
    cs = CTRL_VDD_SPEC[vdd_label]
    is_uncomp = 1 if codec == "Uncompressed" else 0
    is_pt = 1 if codec == "PassThrough" else 0
    dec_s, dec_p = get_codec_decode_ns(codec, vdd_label, mode4k)
    # Per-PC logical codec-bank BW ceiling: 32.34 GB/s (1.035 TB/s) in Regime 1, S * 32.34 GB/s in Regime 2!
    codec_pc_gbs = 0.0 if (is_uncomp or is_pt) else (32.34 * regime_scale)

    out = CycleSimOutput()
    lib.run_cycle_accurate_sim(
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        arr_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_uint32(len(b_arr)),
        ctypes.c_int(mode4k),
        ctypes.c_int(en_zero),
        ctypes.c_int(is_uncomp),
        ctypes.c_int(is_pt),
        ctypes.c_int(placement_id),
        ctypes.c_double(ucie_rt_ns if placement_id == 2 else 0.0),
        ctypes.c_int(cs["n_sub"]),
        ctypes.c_double(cs["f_ctrl_ghz"]),
        ctypes.c_int(sets_per_sub),
        ctypes.c_double(dec_s),
        ctypes.c_double(dec_p),
        ctypes.c_double(codec_pc_gbs),
        ctypes.c_double(regime_scale),
        cdf_bursts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        cdf_eff.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_uint32(len(cdf_bursts)),
        ctypes.c_double(p_same_ow),
        ctypes.c_double(ow_rank_std),
        ctypes.c_double(gc_thresh),
        ctypes.c_uint64(seed),
        ctypes.byref(out),
    )
    bsz = 4096 if mode4k else 512
    m = compute_holistic_metrics(out, codec, vdd_label, placement_name, bsz, bool(en_zero))
    # Scale area & peak sustained power cleanly for Regime 2 (energy/bit & W/mm2 remain invariant!)
    m["regime_scale"] = round(regime_scale, 2)
    m["area_7nm_mm2_sized"] = round(m["area_7nm_mm2"] * regime_scale, 2)
    m["area_3nm_mm2_sized"] = round(m["area_3nm_mm2"] * regime_scale, 2)
    m["logic_w_peak_7nm_spice_sized"] = round(m["logic_w_1tbps_7nm_spice_rated"] * regime_scale, 2)
    m["logic_w_peak_3nm_spice_sized"] = round(m["logic_w_1tbps_3nm_spice_rated"] * regime_scale, 2)
    return m


# =============================================================================
# Per-Workload Parallel Worker
# =============================================================================
def simulate_one_workload(args_tuple) -> tuple[str, dict]:
    workload, npz_path, trace_profile, inter_bpb_table, trace_dir_str = args_tuple
    t0 = time.perf_counter()
    lib = load_cpp_engine()
    npz = np.load(npz_path)
    streams = load_coalesced_trace(workload, Path(trace_dir_str))

    res = {
        "category": CATEGORIES[workload],
        "trace_stats": {
            "4kb_coalesced_ops": int(len(streams["4kb"][0])),
            "512b_coalesced_ops": int(len(streams["512b"][0])),
            "4kb_writes": int(streams["4kb"][1].sum()),
            "512b_writes": int(streams["512b"][1].sum()),
            "const_u32_4kb_complete_pct": trace_profile["const_u32_4kb_complete_pct"],
            "const_u32_512b_complete_pct": trace_profile["const_u32_512b_complete_pct"],
        },
        "mtc_sweep": {"4kb": {}, "512b": {}},
        "codecs_baseline_070v_onchip": {"4kb": {}, "512b": {}},
        "matrix_5x4x3": {"4kb": {}, "512b": {}},
        "load_sweep": {"4kb": {}, "512b": {}},
        "gc_sensitivity": {"4kb": {}, "512b": {}},
        "ucie_sensitivity": {"4kb": {}, "512b": {}},
    }

    # Prebuild CDFs for all codecs (Intra & Inter)
    cdfs = {"4kb": {}, "512b": {}}
    ow_params = {}
    for mkey, mode4k, bsz in [("4kb", 1, 4096), ("512b", 0, 512)]:
        raw_b = 128 if mode4k else 16
        ow_z3 = trace_profile[f"overwrite_{mkey}_zstd3"]
        p_same = float(ow_z3["p_same"])
        _, z3_b = comp_bytes_to_eff_and_bursts(npz[f"zstd_-3__{workload}__{mkey}"], bsz, True)
        b_std = float(np.std(z3_b))
        # Normalize empirical overwrite delta against max(0.25*raw_b, b_std) so cold zero->data fills
        # on low-variance workloads (e.g. llm_bf16, crypto) don't artificially inflate steady-state jitter!
        if CATEGORIES[workload] == "adversarial_crypto":
            p_same = 1.0
            ow_rstd = 0.0
        else:
            denom = max(0.25 * raw_b, b_std)
            ow_rstd = min(0.06, max(0.0, (float(ow_z3["std_delta_bursts"]) / denom) * 0.2887))
            if ow_z3["n_ow"] > 0 and ow_z3["p_grow"] > 0 and ow_rstd < 0.008:
                ow_rstd = 0.008
        ow_params[mkey] = (p_same, ow_rstd)

        cdfs[mkey][("Uncompressed", "intra")] = (np.full(64, raw_b, dtype=np.uint16), np.full(64, bsz, dtype=np.uint16))
        cdfs[mkey][("PassThrough", "intra")] = (np.full(64, raw_b, dtype=np.uint16), np.full(64, bsz, dtype=np.uint16))
        for c in CODEC_ORDER[2:]:
            is_fr = c in FRAMED_CODECS
            intra_arr = npz[f"{c}__{workload}__{mkey}"]
            cdfs[mkey][(c, "intra")] = prepare_sorted_cdf(intra_arr, bsz, is_fr)
            if c in NEURAL_MODELS:
                inter_arr = calibrate_inter_distribution(intra_arr, inter_bpb_table[c][mkey][workload], bsz, is_fr)
                cdfs[mkey][(c, "inter")] = prepare_sorted_cdf(inter_arr, bsz, is_fr)

    # 1) Full 18-config MTC Sweep (4/8/16 KB & Single-Rail N=1/2/3/6 fixed/sc & fixed-total)
    mtc_cfgs = []
    for kb in (4, 8, 16):
        mtc_cfgs.append((f"N1_{kb}KB", 1, kb * 8, kb, "baseline_N1"))
    for kb_sc in (4, 8):
        for n_sub in (2, 3, 6):
            mtc_cfgs.append((f"N{n_sub}_fixed{kb_sc}KB_per_sc", n_sub, kb_sc * 8, kb_sc * n_sub, f"fixed_{kb_sc}kb_per_sc"))
    for tot_kb in (4, 8, 16):
        tot_sets = tot_kb * 8
        for n_sub in (2, 3, 6):
            mtc_cfgs.append((f"N{n_sub}_fixedTot{tot_kb}KB", n_sub, max(1, int(round(tot_sets / n_sub))), tot_kb, f"fixed_total_{tot_kb}kb_pc"))

    for mkey, mode4k in [("4kb", 1), ("512b", 0)]:
        b_arr, w_arr, _, _ = streams[mkey]
        for cname, n_sub, sets_sc, tot_kb, grp in mtc_cfgs:
            mo = MtcOnlyOutput()
            lib.run_mtc_only(
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint32(len(b_arr)), ctypes.c_int(mode4k),
                ctypes.c_int(n_sub), ctypes.c_int(sets_sc), ctypes.byref(mo),
            )
            res["mtc_sweep"][mkey][cname] = {
                "n_sub": n_sub, "sets_per_sub": sets_sc, "total_mtc_kb_per_pc": tot_kb, "group": grp,
                "hit_rate_pct": round(100.0 * int(mo.hits) / max(1, int(mo.total_ops)), 3),
                "misses": int(mo.misses), "dirty_evicts": int(mo.dirty_evicts),
            }

    # 2) Full 10-Codec Baseline Comparison (0.70V N=1 On-Chip, 250 GB/s nominal offered load, Intra & Inter, Clean & Full)
    for mkey, mode4k, bsz in [("4kb", 1, 4096), ("512b", 0, 512)]:
        b_arr, w_arr, c_arr, c_ic = streams[mkey]
        arr_250 = make_arrival_ns(c_ic, len(b_arr), bsz, 250.0)
        p_same, ow_rstd = ow_params[mkey]

        for c in CODEC_ORDER:
            res["codecs_baseline_070v_onchip"][mkey][c] = {}
            regs = ["intra", "inter"] if c in NEURAL_MODELS else ["intra"]
            for reg in regs:
                cb, ce = cdfs[mkey][(c, reg)]
                res["codecs_baseline_070v_onchip"][mkey][c][reg] = {}
                for vname, ez in [("clean_nontrivial", 0), ("full_with_zero_bypass", 1)]:
                    seed = int(hashlib.sha256(f"{workload}:{c}:{mkey}:{reg}".encode()).hexdigest()[:12], 16)
                    res["codecs_baseline_070v_onchip"][mkey][c][reg][vname] = call_sim(
                        lib, b_arr, w_arr, c_arr, arr_250, mode4k, ez, c, "0.70V",
                        0, "on_chip", 0.0, 64, cb, ce, p_same, ow_rstd, 0.50, seed,
                    )

        # 3) FULL 5 Models x 4 VDDs x 3 Placements Matrix (+ Uncompressed & PassThrough per placement)
        # Simulated at nominal 25% (250 GB/s) offered BW with 8 KB/PC fixed-total MTC (or 4 KB/sub-ctrl @ N>=2: 32 sets/sc!)
        # Note: using 64 sets @ N=1 (8 KB), 32 sets/sc @ N=2,3,6 (4 KB/sub-ctrl = Matt's clean local slice!)
        sets_by_vdd = {"0.70V": 64, "0.55V": 32, "0.50V": 32, "0.45V": 32}
        for pid, pname in PLACEMENTS:
            res["matrix_5x4x3"][mkey][pname] = {}
            # Baselines for this placement
            for base_c in ("Uncompressed", "PassThrough"):
                cb, ce = cdfs[mkey][(base_c, "intra")]
                seed = int(hashlib.sha256(f"{workload}:{base_c}:{pname}:{mkey}".encode()).hexdigest()[:12], 16)
                res["matrix_5x4x3"][mkey][pname][base_c] = {
                    "0.70V": {
                        "clean_nontrivial": call_sim(
                            lib, b_arr, w_arr, c_arr, arr_250, mode4k, 0, base_c, "0.70V",
                            pid, pname, 4.0, 64, cb, ce, p_same, ow_rstd, 0.50, seed,
                        ),
                    }
                }
            # All 5 Neural Models x 4 VDDs (Clean Non-Trivial + Full w/ Zero-Bypass)
            for m in NEURAL_MODELS:
                res["matrix_5x4x3"][mkey][pname][m] = {}
                cb, ce = cdfs[mkey][(m, "intra")]
                for vl in VDD_ORDER:
                    res["matrix_5x4x3"][mkey][pname][m][vl] = {}
                    for vname, ez in [("clean_nontrivial", 0), ("full_with_zero_bypass", 1)]:
                        seed = int(hashlib.sha256(f"{workload}:{m}:{vl}:{pname}:{mkey}".encode()).hexdigest()[:12], 16)
                        res["matrix_5x4x3"][mkey][pname][m][vl][vname] = call_sim(
                            lib, b_arr, w_arr, c_arr, arr_250, mode4k, ez, m, vl,
                            pid, pname, 4.0, sets_by_vdd[vl], cb, ce, p_same, ow_rstd, 0.50, seed,
                        )

        # 4) Cycle-Accurate Load-vs-Latency & Saturation Sweep across ALL 3 Placements
        #    INCLUDING BOTH Regime 1 (1.0x Nominal-BW Sizing) AND Regime 2 (R_eff x Pin-Saturating Max-BW Sizing)!
        load_pts = [
            ("trace_paced", 0.0), ("25pct_250gbs", 250.0), ("50pct_500gbs", 500.0),
            ("75pct_750gbs", 750.0), ("90pct_900gbs", 900.0), ("100pct_1000gbs", 1000.0),
            ("150pct_1500gbs", 1500.0), ("200pct_2000gbs", 2000.0), ("250pct_2500gbs", 2500.0),
        ]
        arr_by_load = {lk: make_arrival_ns(c_ic, len(b_arr), bsz, og) for lk, og in load_pts}
        # Representative Baselines + Regime 1 (1.0x) vs Regime 2 (R_eff x) Matched-Area Heroes across all 3 placements!
        load_configs = [
            ("Uncompressed",     "0.70V", 0, "on_chip",      1.0, "R1"),
            ("PassThrough",      "0.70V", 0, "on_chip",      1.0, "R1"),
            # 7nm & 3nm On-Chip: Regime 1 (1.0x) vs Regime 2 (2.0x)
            ("U0_K2_1L",         "0.70V", 0, "on_chip",      1.0, "R1"),
            ("U0_K2_1L",         "0.70V", 0, "on_chip",      2.0, "R2"),
            ("U0_K2_1L",         "0.55V", 0, "on_chip",      1.0, "R1"),
            ("U0_K2_1L",         "0.55V", 0, "on_chip",      2.0, "R2"),
            ("D1_K2_2L_6KB",     "0.55V", 0, "on_chip",      1.0, "R1"),
            ("U0_K2_1L",         "0.45V", 0, "on_chip",      1.0, "R1"),
            # HBM4 Base Die (naturally Regime 1: 1.0x uncompressed 2.5D interposer!)
            ("U0_K2_1L",         "0.50V", 1, "hbm_base_die", 1.0, "R1"),
            ("D1_K2_2L_6KB",     "0.50V", 1, "hbm_base_die", 1.0, "R1"),
            # Disaggregated I/O Chiplet: Regime 1 (1.0x) vs Regime 2 (2.5x) + Max-Cap D3 (1.0x)
            ("D2_Dense_1L_HFV3", "0.50V", 2, "io_chiplet",   1.0, "R1"),
            ("D2_Dense_1L_HFV3", "0.50V", 2, "io_chiplet",   2.5, "R2"),
            ("D3_Dense_1L_d162", "0.50V", 2, "io_chiplet",   1.0, "R1"),
        ]
        for c, vl, pid, pname, rscale, rtag in load_configs:
            key = f"{c}__{vl}__{pname}__{rtag}"
            res["load_sweep"][mkey][key] = {}
            cb, ce = cdfs[mkey][(c, "intra")]
            for lk, _ in load_pts:
                seed = int(hashlib.sha256(f"{workload}:{key}:{lk}:{mkey}".encode()).hexdigest()[:12], 16)
                res["load_sweep"][mkey][key][lk] = call_sim(
                    lib, b_arr, w_arr, c_arr, arr_by_load[lk], mode4k, 0, c, vl,
                    pid, pname, 4.0, sets_by_vdd[vl], cb, ce, p_same, ow_rstd, 0.50, seed,
                    regime_scale=rscale,
                )

        # 5) GC Threshold Sensitivity Sweep (15% / 25% / 50% / 75%) on U0, D2, D5
        for c in ("U0_K2_1L", "D2_Dense_1L_HFV3", "D5_Dense_1L_d384"):
            res["gc_sensitivity"][mkey][c] = {}
            cb, ce = cdfs[mkey][(c, "intra")]
            for thr in (15, 25, 50, 75):
                seed = int(hashlib.sha256(f"{workload}:{c}:gc{thr}:{mkey}".encode()).hexdigest()[:12], 16)
                res["gc_sensitivity"][mkey][c][f"gc_{thr}pct"] = call_sim(
                    lib, b_arr, w_arr, c_arr, arr_250, mode4k, 0, c, "0.70V",
                    0, "on_chip", 0.0, 64, cb, ce, p_same, ow_rstd, thr / 100.0, seed,
                )

        # 6) UCIe Round-Trip Latency Sensitivity (3.0 / 4.0 / 6.0 ns) on I/O Chiplet (D2 & D3 @ 0.50V)
        for c in ("D2_Dense_1L_HFV3", "D3_Dense_1L_d162"):
            res["ucie_sensitivity"][mkey][c] = {}
            cb, ce = cdfs[mkey][(c, "intra")]
            for urt in (3.0, 4.0, 6.0):
                seed = int(hashlib.sha256(f"{workload}:{c}:ucie{urt}:{mkey}".encode()).hexdigest()[:12], 16)
                res["ucie_sensitivity"][mkey][c][f"ucie_{urt:.1f}ns"] = call_sim(
                    lib, b_arr, w_arr, c_arr, arr_250, mode4k, 0, c, "0.50V",
                    2, "io_chiplet", urt, 32, cb, ce, p_same, ow_rstd, 0.50, seed,
                )

    u0_4 = res["codecs_baseline_070v_onchip"]["4kb"]["U0_K2_1L"]["intra"]["clean_nontrivial"]
    u0_5 = res["codecs_baseline_070v_onchip"]["512b"]["U0_K2_1L"]["intra"]["clean_nontrivial"]
    print(
        f"  [SIM DONE] {workload:22s} | 4KB U0: Cap={u0_4['net_capacity_mult_x']:.2f}x BW={u0_4['bw_amp_ext_pin_x']:.2f}x "
        f"Lat(p50/p99)={u0_4['rd_lat_par_p50_ns']:.0f}/{u0_4['rd_lat_par_p99_ns']:.0f}ns MTC={u0_4['mtc_hit_rate_pct']:.1f}% | "
        f"512B U0: Cap={u0_5['net_capacity_mult_x']:.2f}x Lat={u0_5['rd_lat_p50_ns']:.0f}/{u0_5['rd_lat_p99_ns']:.0f}ns "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return workload, res


# =============================================================================
# Llama-3 GPU VRAM Cycle-Accurate Simulation (296 MiB Weights + 8.0 MiB KV)
# =============================================================================
def simulate_llama3_vram(npz_path: Path) -> dict:
    lib = load_cpp_engine()
    npz = np.load(npz_path)
    specs = {
        "llama3_weights_bf16": {"total_mib": 296.0, "n_pages_4k": 75776, "type": "read_only_streaming_gemv"},
        "llama3_kv_bf16":      {"total_mib": 8.0,   "n_pages_4k": 2048,  "type": "append_plus_attention_scan"},
    }
    out = {}
    for vname, vs in specs.items():
        out[vname] = {"spec": vs, "mtc_sweep": {"4kb": {}, "512b": {}}, "by_placement": {"4kb": {}, "512b": {}}}
        for mkey, mode4k, bsz in [("4kb", 1, 4096), ("512b", 0, 512)]:
            n_blks = vs["n_pages_4k"] if mode4k else (vs["n_pages_4k"] * 8)
            if vname == "llama3_weights_bf16":
                seq = np.arange(n_blks, dtype=np.uint64)
                b_arr = np.ascontiguousarray(np.concatenate([seq, seq, seq]), dtype=np.uint64)
                w_arr = np.ascontiguousarray(np.concatenate([np.ones(n_blks, dtype=np.uint8), np.zeros(2 * n_blks, dtype=np.uint8)]), dtype=np.uint8)
            else:
                bl, wl = [], []
                chunk = max(1, n_blks // 32)
                for end in range(chunk, n_blks + 1, chunk):
                    bl.append(np.arange(end - chunk, end, dtype=np.uint64))
                    wl.append(np.ones(chunk, dtype=np.uint8))
                    bl.append(np.arange(0, end, dtype=np.uint64))
                    wl.append(np.zeros(end, dtype=np.uint8))
                b_arr = np.ascontiguousarray(np.concatenate(bl), dtype=np.uint64)
                w_arr = np.ascontiguousarray(np.concatenate(wl), dtype=np.uint8)
            c_arr = np.zeros(len(b_arr), dtype=np.uint8)
            # GPU decode GEMV runs at ~80% HBM bandwidth (800 GB/s offered logical BW!)
            ic_lin = np.arange(len(b_arr), dtype=np.float64)
            arr_ns = make_arrival_ns(ic_lin, len(b_arr), bsz, 800.0)

            for cname, n_sub, sets_sc, tot_kb in [
                ("N1_4KB", 1, 32, 4), ("N1_8KB", 1, 64, 8), ("N1_16KB", 1, 128, 16),
                ("N2_fixed4KB_per_sc", 2, 32, 8), ("N3_fixed4KB_per_sc", 3, 32, 12), ("N6_fixed4KB_per_sc", 6, 32, 24),
                ("N2_fixedTot8KB", 2, 32, 8), ("N3_fixedTot8KB", 3, 21, 8), ("N6_fixedTot8KB", 6, 11, 8),
            ]:
                mo = MtcOnlyOutput()
                lib.run_mtc_only(
                    b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint32(len(b_arr)), ctypes.c_int(mode4k),
                    ctypes.c_int(n_sub), ctypes.c_int(sets_sc), ctypes.byref(mo),
                )
                out[vname]["mtc_sweep"][mkey][cname] = {
                    "n_sub": n_sub, "sets_per_sub": sets_sc, "total_mtc_kb_per_pc": tot_kb,
                    "hit_rate_pct": round(100.0 * int(mo.hits) / max(1, int(mo.total_ops)), 3),
                }

            raw_b = 128 if mode4k else 16
            for pid, pname in PLACEMENTS:
                out[vname]["by_placement"][mkey][pname] = {}
                for c in CODEC_ORDER:
                    if c in ("Uncompressed", "PassThrough"):
                        cb, ce = np.full(64, raw_b, dtype=np.uint16), np.full(64, bsz, dtype=np.uint16)
                    else:
                        cb, ce = prepare_sorted_cdf(npz[f"{c}__{vname}__{mkey}"], bsz, c in FRAMED_CODECS)
                    vl = "0.70V" if (pid == 0 or c not in NEURAL_MODELS) else "0.50V"
                    sets_sc = 64 if vl == "0.70V" else 32
                    seed = int(hashlib.sha256(f"{vname}:{c}:{pname}:{mkey}".encode()).hexdigest()[:12], 16)
                    out[vname]["by_placement"][mkey][pname][c] = call_sim(
                        lib, b_arr, w_arr, c_arr, arr_ns, mode4k, 0, c, vl,
                        pid, pname, 4.0, sets_sc, cb, ce, 1.0, 0.0, 0.50, seed,
                    )
    return out


# =============================================================================
# Aggregate Helper (Harmonic Mean for Multipliers & BW Amp, Mean for Lat/Energy)
# =============================================================================
HARM_KEYS = {"raw_ratio_x", "post_32b_ratio_x", "post_btt_ratio_x", "net_capacity_mult_x", "bw_amp_ext_pin_x", "bw_amp_dram_internal_x"}


def agg_metric_list(dicts: list[dict]) -> dict:
    out = {}
    for k, v0 in dicts[0].items():
        if isinstance(v0, dict):
            out[k] = agg_metric_list([d[k] for d in dicts])
        elif isinstance(v0, (int, float)):
            vals = [float(d[k]) for d in dicts]
            if k in HARM_KEYS:
                hm = len(vals) / sum(1.0 / max(1e-9, x) for x in vals)
                out[k] = round(hm, 4)
                out[f"{k}_arith"] = round(float(np.mean(vals)), 4)
            else:
                out[k] = round(float(np.mean(vals)), 3)
        else:
            out[k] = v0
    return out


def aggregate_all(per_wl: dict, wl_list: list[str] | None = None) -> dict:
    wls = list(wl_list) if wl_list else list(per_wl.keys())
    nc = [w for w in wls if CATEGORIES.get(w, "other") != "adversarial_crypto"]
    if not nc:
        nc = wls
    agg = {
        "n_workloads_all": len(wls),
        "n_workloads_non_crypto": len(nc),
        "workloads_included": wls,
        "note": "Capacity multipliers (x) and BW amplifications (x) use physically exact harmonic mean (= 1 / mean(phys/logical)); arithmetic means logged as *_arith. Cycle-accurate latencies (mean/p50/p95/p99), delivered GB/s, and energy (pJ/b, W) are averaged across workloads.",
        "mtc_sweep": {"4kb": {}, "512b": {}},
        "codecs_baseline_070v_onchip": {"4kb": {}, "512b": {}},
        "matrix_5x4x3": {"4kb": {}, "512b": {}},
        "load_sweep": {"4kb": {}, "512b": {}},
        "gc_sensitivity": {"4kb": {}, "512b": {}},
        "ucie_sensitivity": {"4kb": {}, "512b": {}},
    }

    w0 = wls[0]
    for mkey in ("4kb", "512b"):
        # MTC
        for cname, cinfo in per_wl[w0]["mtc_sweep"][mkey].items():
            h20 = [per_wl[w]["mtc_sweep"][mkey][cname]["hit_rate_pct"] for w in nc]
            h21 = [per_wl[w]["mtc_sweep"][mkey][cname]["hit_rate_pct"] for w in wls]
            agg["mtc_sweep"][mkey][cname] = {
                "n_sub": cinfo["n_sub"], "sets_per_sub": cinfo["sets_per_sub"],
                "total_mtc_kb_per_pc": cinfo["total_mtc_kb_per_pc"], "group": cinfo["group"],
                "avg20_hit_rate_pct": round(float(np.mean(h20)), 3),
                "avg21_hit_rate_pct": round(float(np.mean(h21)), 3),
                "min21_hit_rate_pct": round(float(np.min(h21)), 3),
            }

        # Baseline 10 codecs
        for c in CODEC_ORDER:
            agg["codecs_baseline_070v_onchip"][mkey][c] = {}
            for reg in per_wl[w0]["codecs_baseline_070v_onchip"][mkey][c]:
                agg["codecs_baseline_070v_onchip"][mkey][c][reg] = {}
                for view in ("clean_nontrivial", "full_with_zero_bypass"):
                    agg["codecs_baseline_070v_onchip"][mkey][c][reg][view] = {
                        "avg20": agg_metric_list([per_wl[w]["codecs_baseline_070v_onchip"][mkey][c][reg][view] for w in nc]),
                        "avg21": agg_metric_list([per_wl[w]["codecs_baseline_070v_onchip"][mkey][c][reg][view] for w in wls]),
                    }

        # Full 5x4x3 matrix
        for _, pname in PLACEMENTS:
            agg["matrix_5x4x3"][mkey][pname] = {}
            for c in per_wl[w0]["matrix_5x4x3"][mkey][pname]:
                agg["matrix_5x4x3"][mkey][pname][c] = {}
                for vl in per_wl[w0]["matrix_5x4x3"][mkey][pname][c]:
                    agg["matrix_5x4x3"][mkey][pname][c][vl] = {}
                    for view in per_wl[w0]["matrix_5x4x3"][mkey][pname][c][vl]:
                        agg["matrix_5x4x3"][mkey][pname][c][vl][view] = {
                            "avg20": agg_metric_list([per_wl[w]["matrix_5x4x3"][mkey][pname][c][vl][view] for w in nc]),
                            "avg21": agg_metric_list([per_wl[w]["matrix_5x4x3"][mkey][pname][c][vl][view] for w in wls]),
                        }

        # Load sweep
        for key in per_wl[w0]["load_sweep"][mkey]:
            agg["load_sweep"][mkey][key] = {}
            for lk in per_wl[w0]["load_sweep"][mkey][key]:
                agg["load_sweep"][mkey][key][lk] = {
                    "avg20": agg_metric_list([per_wl[w]["load_sweep"][mkey][key][lk] for w in nc]),
                    "avg21": agg_metric_list([per_wl[w]["load_sweep"][mkey][key][lk] for w in wls]),
                }

        # GC & UCIe sensitivity
        for c in per_wl[w0]["gc_sensitivity"][mkey]:
            agg["gc_sensitivity"][mkey][c] = {
                tk: {"avg20": agg_metric_list([per_wl[w]["gc_sensitivity"][mkey][c][tk] for w in nc])}
                for tk in per_wl[w0]["gc_sensitivity"][mkey][c]
            }
        for c in per_wl[w0]["ucie_sensitivity"][mkey]:
            agg["ucie_sensitivity"][mkey][c] = {
                uk: {"avg20": agg_metric_list([per_wl[w]["ucie_sensitivity"][mkey][c][uk] for w in nc])}
                for uk in per_wl[w0]["ucie_sensitivity"][mkey][c]
            }

    return agg


def build_hero_summary(agg: dict) -> dict:
    """Extract Matt's exact locked Best Allowable Hero Operating Points (Raw 7nm & Scaled 3nm)."""
    hero_specs = [
        # (id, node, placement_label, placement_key, model, vdd, note)
        ("7nm_on_chip_U0_070V",          "7nm", "On-Chip",        "on_chip",      "U0_K2_1L",         "0.70V", "Primary 7nm On-Chip Hero (N=1)"),
        ("7nm_base_die_U0_050V",         "7nm", "HBM4 Base Die",  "hbm_base_die", "U0_K2_1L",         "0.50V", "Primary 7nm Base Die Hero (N=3, low-V thermal)"),
        ("7nm_base_die_U0_055V_alt",     "7nm", "HBM4 Base Die",  "hbm_base_die", "U0_K2_1L",         "0.55V", "Alt Compact 7nm Base Die (N=2)"),
        ("7nm_io_chiplet_D2_050V",       "7nm", "I/O Chiplet",    "io_chiplet",   "D2_Dense_1L_HFV3", "0.50V", "Primary 7nm I/O Chiplet Hero (N=3, unseen-opt)"),
        ("7nm_io_chiplet_D1_050V_alt",   "7nm", "I/O Chiplet",    "io_chiplet",   "D1_K2_2L_6KB",     "0.50V", "Alt Compact 7nm I/O Chiplet (N=3)"),
        ("3nm_on_chip_D1_055V",          "3nm", "On-Chip",        "on_chip",      "D1_K2_2L_6KB",     "0.55V", "Primary 3nm On-Chip Hero (N=2)"),
        ("3nm_on_chip_U0_055V_alt",      "3nm", "On-Chip",        "on_chip",      "U0_K2_1L",         "0.55V", "Alt Ultra-Low-E 3nm On-Chip (N=2)"),
        ("3nm_base_die_D1_050V",         "3nm", "HBM4 Base Die",  "hbm_base_die", "D1_K2_2L_6KB",     "0.50V", "Primary 3nm Base Die Hero (N=3)"),
        ("3nm_base_die_U0_045V_alt",     "3nm", "HBM4 Base Die",  "hbm_base_die", "U0_K2_1L",         "0.45V", "Alt Ultra-Cool 3nm Base Die (N=6)"),
        ("3nm_io_chiplet_D2_050V",       "3nm", "I/O Chiplet",    "io_chiplet",   "D2_Dense_1L_HFV3", "0.50V", "Primary 3nm I/O Chiplet Hero (N=3)"),
        ("3nm_io_chiplet_D3_050V_maxcap","3nm", "I/O Chiplet",    "io_chiplet",   "D3_Dense_1L_d162", "0.50V", "Max-Capacity 3nm I/O Chiplet Hero (N=3)"),
    ]
    out = {}
    for hid, node, plbl, pkey, model, vdd, note in hero_specs:
        entry = {"node": node, "placement": plbl, "placement_key": pkey, "model": model, "vdd": vdd,
                 "n_sub": CTRL_VDD_SPEC[vdd]["n_sub"], "note": note}
        for mkey in ("4kb", "512b"):
            cl = agg["matrix_5x4x3"][mkey][pkey][model][vdd]["clean_nontrivial"]["avg20"]
            fl = agg["matrix_5x4x3"][mkey][pkey][model][vdd]["full_with_zero_bypass"]["avg20"]
            entry[mkey] = {"clean_nontrivial_avg20": cl, "full_with_zero_bypass_avg20": fl}
        out[hid] = entry
    return out


def build_regime1_vs_regime2(agg: dict) -> dict:
    """Explicit Regime 1 (1.0x Capacity+Energy) vs Regime 2 (R_eff x Pin-Saturating Max-BW)
    side-by-side matched-area comparisons directly from cycle-accurate load sweeps!"""
    specs = [
        # Matched-Area Group 1: 3nm On-Chip (~26-33 mm2)
        ("3nm_onchip_U0_055V_R2_2x",    "3nm_on_chip_30mm2", "3nm", "On-Chip",       "Regime 2 (2.0x Pin-Sat BW)", "U0_K2_1L__0.55V__on_chip__R2"),
        ("3nm_onchip_D1_055V_R1_1x",    "3nm_on_chip_30mm2", "3nm", "On-Chip",       "Regime 1 (1.0x Cap+E)",      "D1_K2_2L_6KB__0.55V__on_chip__R1"),
        ("3nm_onchip_U0_045V_R1_1x",    "3nm_on_chip_30mm2", "3nm", "On-Chip",       "Regime 1 (1.0x Ultra-Cool)", "U0_K2_1L__0.45V__on_chip__R1"),
        ("3nm_onchip_U0_055V_R1_1x",    "3nm_on_chip_30mm2", "3nm", "On-Chip",       "Regime 1 (1.0x Min-Area)",   "U0_K2_1L__0.55V__on_chip__R1"),
        # Matched-Area Group 2: 7nm On-Chip (18-37 mm2)
        ("7nm_onchip_U0_070V_R2_2x",    "7nm_on_chip",       "7nm", "On-Chip",       "Regime 2 (2.0x Pin-Sat BW)", "U0_K2_1L__0.70V__on_chip__R2"),
        ("7nm_onchip_U0_070V_R1_1x",    "7nm_on_chip",       "7nm", "On-Chip",       "Regime 1 (1.0x Cap+E)",      "U0_K2_1L__0.70V__on_chip__R1"),
        # Matched-Area Group 3: 3nm I/O Chiplet (130-402 mm2)
        ("3nm_iochiplet_D2_050V_R2_2p5x","3nm_io_chiplet",   "3nm", "I/O Chiplet",   "Regime 2 (2.5x Pin-Sat BW)", "D2_Dense_1L_HFV3__0.50V__io_chiplet__R2"),
        ("3nm_iochiplet_D2_050V_R1_1x", "3nm_io_chiplet",    "3nm", "I/O Chiplet",   "Regime 1 (1.0x Cap+E)",      "D2_Dense_1L_HFV3__0.50V__io_chiplet__R1"),
        ("3nm_iochiplet_D3_050V_R1_1x", "3nm_io_chiplet",    "3nm", "I/O Chiplet",   "Regime 1 (1.0x Max-Cap)",    "D3_Dense_1L_d162__0.50V__io_chiplet__R1"),
        # Reference: HBM4 Base Die (Naturally Regime 1: 1.0x uncompressed 2.5D interposer) & Uncompressed
        ("7nm_basedie_U0_050V_R1_1x",   "hbm4_base_die",     "7nm", "HBM4 Base Die", "Regime 1 (Natural 1.0x Pin)","U0_K2_1L__0.50V__hbm_base_die__R1"),
        ("3nm_basedie_D1_050V_R1_1x",   "hbm4_base_die",     "3nm", "HBM4 Base Die", "Regime 1 (Natural 1.0x Pin)","D1_K2_2L_6KB__0.50V__hbm_base_die__R1"),
        ("ref_uncompressed",            "baseline",          "7nm", "On-Chip",       "Baseline (1.0x Uncomp)",     "Uncompressed__0.70V__on_chip__R1"),
    ]
    out = {}
    for cid, grp, node, plbl, rlbl, lkey in specs:
        entry = {"group": grp, "node": node, "placement": plbl, "regime": rlbl, "load_key": lkey}
        for mkey in ("4kb", "512b"):
            ls = agg["load_sweep"][mkey][lkey]
            d25 = ls["25pct_250gbs"]["avg20"]
            d100 = ls["100pct_1000gbs"]["avg20"]
            d250 = ls["250pct_2500gbs"]["avg20"]
            is3 = node == "3nm"
            entry[mkey] = {
                "regime_scale": d25["regime_scale"],
                "area_mm2": d25["area_3nm_mm2_sized"] if is3 else d25["area_7nm_mm2_sized"],
                "peak_logic_w_spice": d25["logic_w_peak_3nm_spice_sized"] if is3 else d25["logic_w_peak_7nm_spice_sized"],
                "logic_w_at_1tbps_spice": d25["logic_w_1tbps_3nm_spice_rated"] if is3 else d25["logic_w_1tbps_7nm_spice_rated"],
                "power_density_w_per_mm2": d25["power_density_3nm_w_per_mm2"] if is3 else d25["power_density_7nm_w_per_mm2"],
                "net_capacity_mult_x": d25["net_capacity_mult_x"],
                "pin_bw_amp_x": d25["bw_amp_ext_pin_x"],
                "delivered_gbs_at_100pct": d100["delivered_logical_gbs"],
                "delivered_gbs_saturated_250pct": d250["delivered_logical_gbs"],
                "lat_mean_25pct_ns": d25["rd_lat_par_mean_ns"] if mkey == "4kb" else d25["rd_lat_mean_ns"],
                "lat_mean_100pct_ns": d100["rd_lat_par_mean_ns"] if mkey == "4kb" else d100["rd_lat_mean_ns"],
                "lat_p99_100pct_ns": d100["rd_lat_par_p99_ns"] if mkey == "4kb" else d100["rd_lat_p99_ns"],
                "net_sys_e_4p0_spice_pjb": d25["energy_4p0_default"]["net_sys_3nm_spice_fixed_pjb"] if is3 else d25["energy_4p0_default"]["net_sys_7nm_spice_fixed_pjb"],
                "delta_vs_uncomp_capnorm_pjb": d25["energy_4p0_default"]["delta_vs_uncomp_3nm_spice_capnorm_pjb"] if is3 else d25["energy_4p0_default"]["delta_vs_uncomp_7nm_spice_capnorm_pjb"],
            }
        out[cid] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=str, default=str(TRACES_DIR), help="Directory containing *.llctrc traces (e.g. /home/matt/arch_sim/traces_large)")
    ap.add_argument("--workloads", type=str, default="", help="Optional comma-separated workload subset (default: all valid workloads present in --trace-dir)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel CPU workers (<=8 while OpenROAD runs)")
    ap.add_argument("--skip-vram", action="store_true", help="Skip Llama-3 VRAM pass (useful for traces_large/ second pass)")
    ap.add_argument("--skip-published", action="store_true", help="Skip automatic published compressed-memory baselines pass")
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()

    t_all = time.perf_counter()
    trace_dir = Path(args.trace_dir)
    assert trace_dir.exists(), f"Missing --trace-dir: {trace_dir}"
    print(f"=== Holistic Cycle-Accurate Compressed HBM3E Architecture Simulator (C++17 -O3) | trace_dir={trace_dir} ===", flush=True)
    load_cpp_engine()

    npz_path = SIM_DIR / "page_byte_dists.npz"
    prof_path = SIM_DIR / "trace_profile_21wl.json"
    assert npz_path.exists() and prof_path.exists(), "Run extract_page_byte_dists.py first!"

    trace_profiles = json.loads(prof_path.read_text())["workloads"]
    pareto = json.loads(PARETO_JSON.read_text())
    inter_bpb_table = {
        m: {
            "4kb": pareto["stage2_inter_cv"][m]["inter_eval_4kb"]["per_workload_bpb"],
            "512b": pareto["stage2_inter_cv"][m]["inter_eval_512b"]["per_workload_bpb"],
        }
        for m in NEURAL_MODELS
    }

    if args.workloads.strip():
        sel_wls = [w.strip() for w in args.workloads.split(",") if w.strip()]
    else:
        sel_wls = [w for w in WORKLOADS if (trace_dir / f"{w}.llctrc").exists()]
    assert sel_wls, f"No matching *.llctrc traces found in {trace_dir}"

    workers = max(1, min(args.workers, 16))
    print(f"Simulating {len(sel_wls)} real .llctrc workloads from {trace_dir} across 5x4x3 matrix + load/MTC/GC/UCIe sweeps ({workers} workers)...", flush=True)
    jobs = [(w, str(npz_path), trace_profiles[w], inter_bpb_table, str(trace_dir)) for w in sel_wls]
    per_wl = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(simulate_one_workload, j) for j in jobs]
        for fut in as_completed(futs):
            w, r = fut.result()
            per_wl[w] = r

    per_wl_sorted = {w: per_wl[w] for w in sel_wls}
    agg = aggregate_all(per_wl_sorted, sel_wls)
    heroes = build_hero_summary(agg)
    r1_vs_r2 = build_regime1_vs_regime2(agg)

    if args.skip_vram:
        vram_res = {}
    else:
        print("\nRunning cycle-accurate companion Llama-3 GPU VRAM simulation (296 MiB Weights + 8.0 MiB KV)...", flush=True)
        vram_res = simulate_llama3_vram(npz_path)

    master = {
        "schema_version": "hbm3e_holistic_cycle_accurate_sim_v2.1",
        "trace_dir": str(trace_dir),
        "n_workloads": len(sel_wls),
        "workloads": sel_wls,
        "controller_architecture": "Tri-Mode Design B (pc_hbm3e_ctrl_cap_bw BUG-01 ECO: 1.415 GHz nom @ 0.70V, Single-Rail N=1/2/3/6 Verilator-verified by %432 [0 errs, glue <=25 um2/PC, >1.02 TB/s at all 4 VDDs], 32 PCs x 16 DRAM banks, 64KB slabs, 32b BTT, 4-way PLRU MTC, 1-bit zero/const bypass, bypass=1 zero-expansion, live GC, Regime 1 vs Regime 2 sizing)",
        "silicon_specs": {
            "ctrl_vdd_spec": CTRL_VDD_SPEC,
            "model_silicon_7nm": MODEL_SILICON_7NM,
            "regime2_scale_factors": REGIME2_SCALE,
            "scale_3nm_area": SCALE_3NM_AREA,
            "scale_3nm_energy": SCALE_3NM_ENERGY,
            "spice_vs_opensta": SPICE_VS_OPENSTA,
            "hbm_stack_bg_w": HBM_STACK_BG_W,
            "ucie_d2d_pjb": UCIE_D2D_PJB,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "hero_operating_points": heroes,
        "regime1_vs_regime2_comparison": r1_vs_r2,
        "aggregate": agg,
        "llama3_gpu_vram": vram_res,
        "per_workload": per_wl_sorted,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(master, indent=2))
    print(f"\n=== HOLISTIC CYCLE-ACCURATE SIM COMPLETE in {master['elapsed_s']}s -> {out_path} ===", flush=True)

    if not args.skip_published and (SIM_DIR / "published_baselines_study.py").exists():
        print(f"\n=== AUTO-RUNNING PUBLISHED BASELINES PASS ({trace_dir}) ===", flush=True)
        subprocess.run(
            [
                sys.executable, str(SIM_DIR / "published_baselines_study.py"),
                "--trace-dir", str(trace_dir),
                "--json", str(out_path),
                "--workers", str(workers),
            ],
            check=True,
        )

    # Quick Hero Summary printout
    print("\n--- LOCKED HERO OPERATING POINTS (4KB Clean avg20 / 512B Clean avg20) ---")
    for hid, h in heroes.items():
        c4 = h["4kb"]["clean_nontrivial_avg20"]
        c5 = h["512b"]["clean_nontrivial_avg20"]
        area = c4["area_7nm_mm2"] if h["node"] == "7nm" else c4["area_3nm_mm2"]
        lw = c4["logic_w_1tbps_7nm_spice_rated"] if h["node"] == "7nm" else c4["logic_w_1tbps_3nm_spice_rated"]
        sys_e = c4["energy_4p0_default"]["net_sys_7nm_spice_fixed_pjb"] if h["node"] == "7nm" else c4["energy_4p0_default"]["net_sys_3nm_spice_fixed_pjb"]
        print(
            f"  {hid:30s} | Area={area:6.1f}mm2 LogicW={lw:5.1f}W | "
            f"4KB Cap={c4['net_capacity_mult_x']:.2f}x BW={c4['bw_amp_ext_pin_x']:.2f}x Lat(par)={c4['rd_lat_par_mean_ns']:.0f}ns SysE={sys_e:.2f}pJ/b | "
            f"512B Cap={c5['net_capacity_mult_x']:.2f}x Lat={c5['rd_lat_mean_ns']:.0f}ns"
        )


if __name__ == "__main__":
    main()
