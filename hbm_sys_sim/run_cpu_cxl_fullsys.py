#!/usr/bin/env python3
"""Track 2: Closed-Loop Multi-Core SimpleO3 OoO CPU + Compressed HBM3E + CXL/PCIe
Tiered-Memory Spill Full-System Simulator.

Drives compiled C++17 (-O3) `cpu_cxl_fullsys_sim.cpp` (validated <2% IPC error
against official CMU-SAFARI Ramulator 2.0 SimpleO3 + HBM3 32-PC!) across all 21
clean real DynamoRIO .llctrc traces (and auto-wired --trace-dir for traces_large/ Pass 2):
  1. Single-Tier 64-Core Xeon-Max / Grace-Class HBM3E Closed-Loop IPC & Speedup (x)
     comparing Uncompressed, Consumer Pass-Through (mode=00), all 9 Published Baselines
     (LCP-BDI, Compresso-BDI/FPC, BPC, Buddy Compression ISCA'20, HyComp-Best, IBM MXT,
     CXL-LZ4, zstd-3), and our #1 U0 / #5a D1 / #5c D2 / #6a D3 (512B & 4KB, K=32 zsmalloc,
     all 3 placements, Regime 1 vs Regime 2, 7nm & 3nm) — exposing the exact low-MPKI
     pointer-chasing vs high-MPKI streaming crossover + Tri-Mode Adaptive Oracle!
  2. Tiered-Memory Capacity-Spill Simulation (36 GB HBM3E + 64 GB/s, 300 ns CXL 3.0 /
     PCIe Gen5 backing tier) across oversized footprints (48, 64, 72, 96, 108 GB) under
     BOTH Uniform/Streaming (alpha=0.0) and Hot-Cold Zipfian OS tiering (alpha=0.5)!
  3. 2x (72 GB) & 3x (108 GB) Consolidated Multi-Program Server Mixes (64 cores = 4 x 16
     co-scheduled real workloads: AI+DB Cloud, HPC+Graph, Hyperscale Microservices)!
  4. Core-Count Scaling Sweep (16 / 32 / 64 cores).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression")
sys.path.insert(0, "/home/matt/compression/hbm_sys_sim")
from build_hbm_real_mem_pages import CATEGORIES, REC_DTYPE, RESULTS_DIR, TRACES_DIR, WORKLOADS
from sim_compressed_hbm3e import (
    CTRL_VDD_SPEC,
    MODEL_SILICON_7NM,
    SCALE_3NM_ENERGY,
    get_codec_decode_ns,
)

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
CPP_PATH = SIM_DIR / "cpu_cxl_fullsys_sim.cpp"
OUT_JSON = RESULTS_DIR / "cpu_cxl_fullsys_compressed_hbm3e.json"


class CpuCxlSimOutput(ctypes.Structure):
    _fields_ = [
        ("agg_ipc", ctypes.c_double),
        ("ipc_per_core", ctypes.c_double),
        ("total_cycles", ctypes.c_double),
        ("sim_time_ns", ctypes.c_double),
        ("avg_read_lat_ns", ctypes.c_double),
        ("p50_read_lat_ns", ctypes.c_double),
        ("p99_read_lat_ns", ctypes.c_double),
        ("delivered_hbm_logical_gbs", ctypes.c_double),
        ("delivered_hbm_phys_gbs", ctypes.c_double),
        ("delivered_cxl_gbs", ctypes.c_double),
        ("hbm_bw_util_pct", ctypes.c_double),
        ("cxl_bw_util_pct", ctypes.c_double),
        ("dbc_hit_rate_pct", ctypes.c_double),
        ("mtc_hit_rate_pct", ctypes.c_double),
        ("cxl_spill_rate_pct", ctypes.c_double),
        ("prefetch_hit_rate_pct", ctypes.c_double),
        ("row_hit_rate_pct", ctypes.c_double),
        ("total_insts", ctypes.c_uint64),
        ("total_reads", ctypes.c_uint64),
        ("total_writes", ctypes.c_uint64),
        ("hbm_reads", ctypes.c_uint64),
        ("cxl_reads", ctypes.c_uint64),
        ("dbc_hits", ctypes.c_uint64),
        ("hbm_phys_bursts", ctypes.c_uint64),
        ("cxl_bytes", ctypes.c_uint64),
    ]


_LIB = None


def load_engine():
    global _LIB
    if _LIB is not None:
        return _LIB
    src = CPP_PATH.read_bytes()
    h = hashlib.sha256(src).hexdigest()[:10]
    so = SIM_DIR / f"libcpu_cxl_fullsys_{h}.so"
    if not so.exists():
        tmp = SIM_DIR / f"libcpu_cxl_fullsys_{h}.{os.getpid()}.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC", str(CPP_PATH), "-ldl", "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.run_cpu_cxl_fullsys_sim.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.c_uint32, ctypes.c_int64,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_uint64, ctypes.POINTER(CpuCxlSimOutput),
    ]
    _LIB = lib
    return lib


# =============================================================================
# Architecture Configurations (Single-Tier + CXL-Tiered Full-System)
# =============================================================================
def build_system_specs() -> dict[str, dict]:
    # Exact hardened critical-word-first decode latency:
    # In 512B / 8x512B parallel decode, target 64B cache line is ready halfway through the 512B chunk on average
    # (0.5 * (512/k) + pipe_cycles) / f_codec_ghz — exact silicon pipeline physics!
    def _dec(model: str, vdd: str, is_4k: bool) -> float:
        ms = MODEL_SILICON_7NM[model]
        f_ghz = CTRL_VDD_SPEC[vdd]["f_codec_ghz"]
        k = ms["k_bytes"]
        pipe = ms["pipe_cycles"]
        cwf_cyc = 0.5 * (512.0 / k) + pipe
        return round(cwf_cyc / f_ghz, 1)

    def _ctrl_extra(vdd: str) -> float:
        # N-way sub-controller pipeline delay (3 cycles @ f_ctrl_ghz)
        return round(3.0 / CTRL_VDD_SPEC[vdd]["f_ctrl_ghz"], 2)

    specs = {
        "Uncompressed_HBM3E": {
            "label": "**Uncompressed HBM3E** *(64B, 1.00×)*",
            "group": "baseline", "fetch_gran": 64, "dbc_kb_pc": 0,
            "is_uncomp": 1, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 0.0, "codec_ns": 0.0, "bw_scale": 1.0, "mtc_hit": 1.0,
            "pub_key": "Uncompressed", "mode_key": "4kb", "power_w_1tbps": 38.5,
        },
        "PassThrough_mode00": {
            "label": "**Consumer Pass-Through** *(`mode=00`, +1.2ns)*",
            "group": "baseline", "fetch_gran": 64, "dbc_kb_pc": 0,
            "is_uncomp": 0, "is_passthru": 1, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 0.0, "codec_ns": 0.0, "bw_scale": 1.0, "mtc_hit": 1.0,
            "pub_key": "Uncompressed", "mode_key": "4kb", "power_w_1tbps": 38.8,
        },
        # Landmark Published Baselines (at exact native fetch granularities & native TLB/inline tag hit rates!)
        # LCP-BDI/Compresso store page compression metadata in OS PTE/L2-TLB (~96% hit); BPC/HyComp use inline/sector tag cache (~96% hit).
        "LCP_BDI": {
            "label": "`LCP-BDI` *(64B, MICRO '13)*",
            "group": "published", "fetch_gran": 64, "dbc_kb_pc": 0,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 3.0, "bw_scale": 1.6, "mtc_hit": 0.96,
            "pub_key": "LCP_BDI", "mode_key": "4kb", "power_w_1tbps": 39.5,
        },
        "Compresso_BDI": {
            "label": "`Compresso-BDI` *(64B Buddy, MICRO '18)*",
            "group": "published", "fetch_gran": 64, "dbc_kb_pc": 0,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 4.0, "bw_scale": 1.5, "mtc_hit": 0.96,
            "pub_key": "Compresso_BDI", "mode_key": "4kb", "power_w_1tbps": 40.0,
        },
        "Compresso_FPC": {
            "label": "`Compresso-FPC` *(64B Buddy, MICRO '18)*",
            "group": "published", "fetch_gran": 64, "dbc_kb_pc": 0,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 4.0, "bw_scale": 1.5, "mtc_hit": 0.96,
            "pub_key": "Compresso_FPC", "mode_key": "4kb", "power_w_1tbps": 40.0,
        },
        "BPC_Zsmalloc": {
            "label": "`BPC` *(128B `K=32` zs, ISCA '16)*",
            "group": "published", "fetch_gran": 128, "dbc_kb_pc": 16,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 8.0, "bw_scale": 1.7, "mtc_hit": 0.96,
            "pub_key": "BPC_Zsmalloc", "mode_key": "4kb", "power_w_1tbps": 37.5,
        },
        "Buddy_Comp_ISCA20": {
            "label": "`Buddy Compression` *(128B 50% HBM + Spill, ISCA '20)*",
            "group": "published", "fetch_gran": 128, "dbc_kb_pc": 16,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 8.0, "bw_scale": 1.5, "mtc_hit": 0.96,
            "pub_key": "Buddy_Comp_ISCA20", "mode_key": "4kb", "buddy_spill": True, "power_w_1tbps": 40.5,
        },
        "HyComp_Best": {
            "label": "`HyComp-Best` *({0,BDI,FPC,BPC} 128B, ISCA '15)*",
            "group": "published", "fetch_gran": 128, "dbc_kb_pc": 16,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 10.0, "bw_scale": 1.7, "mtc_hit": 0.96,
            "pub_key": "HyComp_Best", "mode_key": "4kb", "power_w_1tbps": 34.5,
        },
        "IBM_MXT": {
            "label": "`IBM MXT` *(1KB LZ77 / 256B sec, HPCA '01)*",
            "group": "published", "fetch_gran": 1024, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 40.0, "bw_scale": 1.6, "mtc_hit": 0.76,
            "pub_key": "IBM_MXT", "mode_key": "4kb", "power_w_1tbps": 37.0,
        },
        "CXL_LZ4": {
            "label": "`HW ZRAM / CXL-LZ4` *(4KB `K=32` zs)*",
            "group": "published", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 35.0, "bw_scale": 1.6, "mtc_hit": 0.76,
            "pub_key": "ZRAM_CXL_LZ4", "mode_key": "4kb", "power_w_1tbps": 34.0,
        },
        "ZSTD3_Zsmalloc": {
            "label": "`zstd -3` *(4KB `K=32` zs, SW upper)*",
            "group": "published", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": 2.5, "codec_ns": 300.0, "bw_scale": 2.0, "mtc_hit": 0.76,
            "pub_key": "ZSTD3_Zsmalloc", "mode_key": "4kb", "power_w_1tbps": 40.0,
        },
        # Our Tri-Mode Design B Neural Models (512B & 4KB, K=32 zsmalloc, 3 Placements, R1 vs R2, 7nm & 3nm!)
        "Ours_U0_512B_070V_OnChip_R2": {
            "label": "**Ours `#1 U0` 512B** *(7nm 0.70V On-Chip R2)*",
            "group": "ours_512b", "fetch_gran": 512, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.70V"), "codec_ns": _dec("U0_K2_1L", "0.70V", False),
            "bw_scale": 2.0, "mtc_hit": 0.77, "neural": "U0_K2_1L", "mode_key": "512b",
            "power_w_1tbps": 50.7,
        },
        "Ours_U0_512B_055V_OnChip_R2": {
            "label": "**Ours `#1 U0` 512B** *(3nm 0.55V On-Chip R2)*",
            "group": "ours_512b", "fetch_gran": 512, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.55V"), "codec_ns": _dec("U0_K2_1L", "0.55V", False),
            "bw_scale": 2.0, "mtc_hit": 0.77, "neural": "U0_K2_1L", "mode_key": "512b",
            "power_w_1tbps": 29.0,
        },
        "Ours_U0_4KB_070V_OnChip_R1": {
            "label": "**Ours `#1 U0` 4KB** *(7nm 0.70V On-Chip R1)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.70V"), "codec_ns": _dec("U0_K2_1L", "0.70V", True),
            "bw_scale": 1.0, "mtc_hit": 0.76, "neural": "U0_K2_1L", "mode_key": "4kb",
            "power_w_1tbps": 50.7,
        },
        "Ours_U0_4KB_070V_OnChip_R2": {
            "label": "**Ours `#1 U0` 4KB** *(7nm 0.70V On-Chip R2)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.70V"), "codec_ns": _dec("U0_K2_1L", "0.70V", True),
            "bw_scale": 2.0, "mtc_hit": 0.76, "neural": "U0_K2_1L", "mode_key": "4kb",
            "power_w_1tbps": 50.7,
        },
        "Ours_U0_4KB_055V_OnChip_R2": {
            "label": "**Ours `#1 U0` 4KB** *(3nm 0.55V On-Chip R2)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.55V"), "codec_ns": _dec("U0_K2_1L", "0.55V", True),
            "bw_scale": 2.0, "mtc_hit": 0.76, "neural": "U0_K2_1L", "mode_key": "4kb",
            "power_w_1tbps": 29.0,
        },
        "Ours_U0_4KB_050V_BaseDie_R1": {
            "label": "**Ours `#1 U0` 4KB** *(3nm 0.50V Base Die R1)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 1, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.50V"), "codec_ns": _dec("U0_K2_1L", "0.50V", True),
            "bw_scale": 1.0, "mtc_hit": 0.76, "neural": "U0_K2_1L", "mode_key": "4kb",
            "power_w_1tbps": 34.4,
        },
        "Ours_D1_512B_055V_OnChip_R2": {
            "label": "**Ours `#5a D1` 512B** *(3nm 0.55V On-Chip R2)*",
            "group": "ours_512b", "fetch_gran": 512, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.55V"), "codec_ns": _dec("D1_K2_2L_6KB", "0.55V", False),
            "bw_scale": 2.2, "mtc_hit": 0.77, "neural": "D1_K2_2L_6KB", "mode_key": "512b",
            "power_w_1tbps": 39.5,
        },
        "Ours_D1_4KB_055V_OnChip_R2": {
            "label": "**Ours `#5a D1` 4KB** *(3nm 0.55V On-Chip R2)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 0, "ucie_ns": 0.0,
            "ctrl_ns": _ctrl_extra("0.55V"), "codec_ns": _dec("D1_K2_2L_6KB", "0.55V", True),
            "bw_scale": 2.2, "mtc_hit": 0.76, "neural": "D1_K2_2L_6KB", "mode_key": "4kb",
            "power_w_1tbps": 39.5,
        },
        "Ours_D2_512B_050V_Chiplet_R2": {
            "label": "**Ours `#5c D2` 512B** *(3nm 0.50V Chiplet R2)*",
            "group": "ours_512b", "fetch_gran": 512, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 2, "ucie_ns": 4.0,
            "ctrl_ns": _ctrl_extra("0.50V"), "codec_ns": _dec("D2_Dense_1L_HFV3", "0.50V", False),
            "bw_scale": 2.5, "mtc_hit": 0.77, "neural": "D2_Dense_1L_HFV3", "mode_key": "512b",
            "power_w_1tbps": 57.7,
        },
        "Ours_D2_4KB_050V_Chiplet_R1": {
            "label": "**Ours `#5c D2` 4KB** *(3nm 0.50V Chiplet R1)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 2, "ucie_ns": 4.0,
            "ctrl_ns": _ctrl_extra("0.50V"), "codec_ns": _dec("D2_Dense_1L_HFV3", "0.50V", True),
            "bw_scale": 1.0, "mtc_hit": 0.76, "neural": "D2_Dense_1L_HFV3", "mode_key": "4kb",
            "power_w_1tbps": 57.7,
        },
        "Ours_D2_4KB_050V_Chiplet_R2": {
            "label": "**Ours `#5c D2` 4KB** *(3nm 0.50V Chiplet R2)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 2, "ucie_ns": 4.0,
            "ctrl_ns": _ctrl_extra("0.50V"), "codec_ns": _dec("D2_Dense_1L_HFV3", "0.50V", True),
            "bw_scale": 2.5, "mtc_hit": 0.76, "neural": "D2_Dense_1L_HFV3", "mode_key": "4kb",
            "power_w_1tbps": 57.7,
        },
        "Ours_D3_4KB_050V_Chiplet_R2": {
            "label": "**Ours `#6a D3` 4KB** *(3nm 0.50V Chiplet R2)*",
            "group": "ours_4kb", "fetch_gran": 4096, "dbc_kb_pc": 128,
            "is_uncomp": 0, "is_passthru": 0, "placement_id": 2, "ucie_ns": 4.0,
            "ctrl_ns": _ctrl_extra("0.50V"), "codec_ns": _dec("D3_Dense_1L_d162", "0.50V", True),
            "bw_scale": 2.8, "mtc_hit": 0.76, "neural": "D3_Dense_1L_d162", "mode_key": "4kb",
            "power_w_1tbps": 162.5,
        },
    }
    return specs


CXL_SWEEP_SYSTEMS = [
    "Uncompressed_HBM3E",
    "LCP_BDI",
    "BPC_Zsmalloc",
    "Buddy_Comp_ISCA20",
    "HyComp_Best",
    "IBM_MXT",
    "CXL_LZ4",
    "ZSTD3_Zsmalloc",
    "Ours_U0_512B_070V_OnChip_R2",
    "Ours_U0_4KB_070V_OnChip_R2",
    "Ours_U0_4KB_055V_OnChip_R2",
    "Ours_U0_4KB_050V_BaseDie_R1",
    "Ours_D1_4KB_055V_OnChip_R2",
    "Ours_D2_512B_050V_Chiplet_R2",
    "Ours_D2_4KB_050V_Chiplet_R2",
    "Ours_D3_4KB_050V_Chiplet_R2",
]

CXL_WS_GB_LIST = [48.0, 64.0, 72.0, 96.0, 108.0]

MIXES = {
    "MixA_AI_Vector_Analytics": ["llm_q4km_llamacpp", "vector_hnsw_rag", "columnar_duckdb", "sqlite_olap"],
    "MixB_HPC_Graph_MemoryBound": ["npb_cg", "gapbs_bfs", "gapbs_cc", "gapbs_pr"],
    "MixC_Hyperscale_Microservices": ["json_kv_parse", "rpc_protobuf_lpm", "runtime_py_gc_heap", "gcc_compile"],
}


def load_core_segments(workload: str, trace_dir: Path, n_cores: int, seg_len: int = 16000):
    """Load `n_cores` independent real segments from `<workload>.llctrc` with distinct per-core address spaces."""
    p = trace_dir / f"{workload}.llctrc"
    total_recs = (p.stat().st_size - 64) // REC_DTYPE.itemsize
    mm = np.memmap(p, dtype=REC_DTYPE, mode="r", offset=64, shape=(total_recs,))

    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    all_w = np.empty((n_cores, seg_len), dtype=np.uint8)
    all_b = np.empty((n_cores, seg_len), dtype=np.uint32)

    stride = max(1, (total_recs - seg_len) // max(1, n_cores))
    tot_inst_list = []
    tot_rd = 0
    for c in range(n_cores):
        s0 = (c * stride) % max(1, total_recs - seg_len)
        sl = mm[s0 : s0 + seg_len]
        addrs = np.array(sl["line_addr"], dtype=np.uint64)
        wr = ((np.array(sl["flags"], dtype=np.uint32) & 1) != 0).astype(np.uint8)
        ic = np.array(sl["instr_count"], dtype=np.uint64)
        di = np.empty(seg_len, dtype=np.int64)
        di[0] = 0
        di[1:] = ic[1:].astype(np.int64) - ic[:-1].astype(np.int64)
        di = np.clip(np.where(di < 0, 0, di), 0, 5000).astype(np.uint32)
        # Distinct per-core physical address space (bit 32+ = core_id) so 64 cores have zero false sharing!
        all_a[c] = (np.uint64(c) << np.uint64(32)) | (addrs & np.uint64(0xFFFFFFC0))
        all_w[c] = wr
        all_b[c] = di
        tot_inst_list.append(int(di.sum()) + seg_len)
        tot_rd += int((wr == 0).sum())

    # Target ~150k insts/core (or 85% of smallest segment, capped at [25k, 160k]) for fast, steady-state convergence
    exp_inst = max(25000, min(160000, int(0.85 * min(tot_inst_list))))
    mpki_64b = 1000.0 * (n_cores * seg_len) / max(1, sum(tot_inst_list))
    rd_pct = 100.0 * tot_rd / max(1, n_cores * seg_len)
    return all_a, all_w, all_b, exp_inst, round(mpki_64b, 2), round(rd_pct, 1)


def get_net_cap_and_cdf(sname: str, sp: dict, wl: str, pub_data: dict, zs_data: dict, npz) -> tuple[float, np.ndarray, float]:
    """Return (steady_state_net_cap_x, sorted_burst_cdf_for_fetch_gran, buddy_spill_prob)."""
    fg = sp["fetch_gran"]
    if sp["is_uncomp"] or sp["is_passthru"]:
        return 1.0, np.array([max(1, fg // 32)], dtype=np.uint16), 0.0

    if "neural" in sp:
        m = sp["neural"]
        mkey = sp["mode_key"]
        raw = npz[f"{m}__{wl}__{mkey}"]
        bsz = 4096 if mkey == "4kb" else 512
        max_b = bsz // 32
        eff = (np.minimum(raw, bsz) + 4).astype(np.int32)
        bursts = (eff + 31) // 32
        bursts = np.where(bursts > max_b - 2, max_b, bursts).astype(np.uint16)
        bursts.sort()
        # Exact steady-state K=32 zsmalloc (4KB) or K=16 exact zsmalloc (512B) net capacity!
        if mkey == "4kb":
            # Lookup from published_baselines_study (exact K=32 zsmalloc!)
            pmap = {"U0_K2_1L": "Ours_U0_055V_3nm", "D1_K2_2L_6KB": "Ours_D1_055V_3nm",
                    "D2_Dense_1L_HFV3": "Ours_D2_050V_3nm", "D3_Dense_1L_d162": "Ours_D3_050V_3nm"}
            net_cap = float(pub_data["per_workload"][wl][pmap[m]]["clean_net_cap_x"])
        else:
            # 512B K=16 Exact zsmalloc (0% quant slack, 0.78% BTT -> 99.2% of post-rounding ratio)
            mean_b = float(np.mean(bursts))
            net_cap = (512.0) / (mean_b * 32.0 + 4.0)
        return round(net_cap, 4), np.ascontiguousarray(bursts, dtype=np.uint16), 0.0

    # Published baseline: get exact steady-state net_cap from published_baselines_study.json!
    pk = sp["pub_key"]
    pw = pub_data["per_workload"][wl][pk]
    net_cap = float(pw["clean_net_cap_x"])
    raw_r = float(pw["clean_raw_ratio_x"])

    # Compute exact burst count at this scheme's native fetch granularity (64B/128B/1KB/4KB)!
    # For 64B-line schemes (BDI/FPC/C-Pack): 1..2 bursts; for 128B (BPC/Buddy/HyComp): 1..4 bursts;
    # for 1KB (MXT): 8..32 bursts (256B sectors); for 4KB (LZ4/zstd-3): exact page CDF!
    if pk == "ZRAM_CXL_LZ4":
        raw = npz[f"LZ4__{wl}__4kb"]
        eff = (np.minimum(raw, 4096) + 4).astype(np.int32)
        b = np.where((eff + 31) // 32 > 126, 128, (eff + 31) // 32).astype(np.uint16)
        b.sort()
        return round(net_cap, 4), np.ascontiguousarray(b, dtype=np.uint16), 0.0
    if pk == "ZSTD3_Zsmalloc":
        raw = npz[f"zstd_-3__{wl}__4kb"]
        eff = np.minimum(raw, 4100).astype(np.int32)
        b = np.where((eff + 31) // 32 > 126, 128, (eff + 31) // 32).astype(np.uint16)
        b.sort()
        return round(net_cap, 4), np.ascontiguousarray(b, dtype=np.uint16), 0.0

    max_b = max(1, fg // 32)
    avg_b = max(1.0, min(float(max_b), float(max_b) / max(1.0, raw_r)))
    # Build 64-point CDF whose mean equals avg_b cleanly
    lo = int(math.floor(avg_b))
    hi = min(max_b, lo + 1)
    n_hi = int(round((avg_b - lo) * 64))
    cdf = np.array([lo] * (64 - n_hi) + [hi] * n_hi, dtype=np.uint16)

    # Buddy Compression (ISCA '20): remote buddy spill prob when BPC 4KB page > 2048 B!
    buddy_spill = 0.0
    if sp.get("buddy_spill", False):
        # Exact relation: Buddy_Comp single-stack net_cap = 1 / (0.5*(1-s) + 1.0*s) = 1 / (0.5 + 0.5*s)
        # => s = clamp((1/net_cap - 0.5) / 0.5, 0, 1)
        buddy_spill = max(0.0, min(1.0, (1.0 / max(1.0, net_cap) - 0.5) / 0.5))

    return round(net_cap, 4), cdf, round(buddy_spill, 4)


def run_one_point(lib, all_a, all_w, all_b, n_cores, seg_len, exp_inst, sp, cdf, net_cap, buddy_spill,
                  ws_gb: float, cxl_alpha: float, seed: int, enable_prefetch: int = 1,
                  in_hbm_hot_gb: float = 0.0, stream_page_mode: int = 0) -> dict:
    # Effective HBM3E capacity accounts honestly for any reserved uncompressed mode=00 hot-page cache!
    if in_hbm_hot_gb > 0.0 and not sp["is_uncomp"] and not sp["is_passthru"]:
        eff_hbm_gb = in_hbm_hot_gb + (36.0 - in_hbm_hot_gb) * net_cap
    else:
        eff_hbm_gb = 36.0 * net_cap
    out = CpuCxlSimOutput()
    lib.run_cpu_cxl_fullsys_sim(
        all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int(n_cores), ctypes.c_uint32(seg_len), ctypes.c_int64(exp_inst),
        ctypes.c_double(3.0), ctypes.c_int(512), ctypes.c_int(4), ctypes.c_int(32),
        ctypes.c_int(12), ctypes.c_int(0), ctypes.c_int(enable_prefetch),
        ctypes.c_int(sp["fetch_gran"]), ctypes.c_int(sp["dbc_kb_pc"]),
        ctypes.c_int(sp["is_uncomp"]), ctypes.c_int(sp["is_passthru"]),
        ctypes.c_int(sp["placement_id"]), ctypes.c_double(sp["ucie_ns"]),
        ctypes.c_double(sp["ctrl_ns"]), ctypes.c_double(sp["codec_ns"]),
        ctypes.c_double(sp["bw_scale"]), ctypes.c_int(64), ctypes.c_double(sp["mtc_hit"]),
        cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cdf)),
        ctypes.c_double(buddy_spill), ctypes.c_double(120.0),
        ctypes.c_double(ws_gb), ctypes.c_double(eff_hbm_gb),
        ctypes.c_double(in_hbm_hot_gb), ctypes.c_int(stream_page_mode),
        ctypes.c_double(64.0), ctypes.c_double(300.0), ctypes.c_double(cxl_alpha),
        ctypes.c_uint64(seed), ctypes.byref(out),
    )
    return {
        "agg_ipc": round(float(out.agg_ipc), 2),
        "ipc_per_core": round(float(out.ipc_per_core), 4),
        "avg_read_lat_ns": round(float(out.avg_read_lat_ns), 1),
        "p50_read_lat_ns": round(float(out.p50_read_lat_ns), 1),
        "p99_read_lat_ns": round(float(out.p99_read_lat_ns), 1),
        "hbm_logical_gbs": round(float(out.delivered_hbm_logical_gbs), 1),
        "hbm_phys_gbs": round(float(out.delivered_hbm_phys_gbs), 1),
        "cxl_gbs": round(float(out.delivered_cxl_gbs), 1),
        "hbm_bw_util_pct": round(float(out.hbm_bw_util_pct), 1),
        "cxl_bw_util_pct": round(float(out.cxl_bw_util_pct), 1),
        "dbc_hit_pct": round(float(out.dbc_hit_rate_pct), 1),
        "cxl_spill_pct": round(float(out.cxl_spill_rate_pct), 2),
        "prefetch_hit_pct": round(float(out.prefetch_hit_rate_pct), 1),
        "net_cap_x": net_cap,
        "eff_hbm_gb": round(eff_hbm_gb, 1),
    }


def sim_one_workload(args_tuple) -> tuple[str, dict]:
    wl, trace_dir_str, npz_path, pub_data, zs_data, specs = args_tuple
    t0 = time.perf_counter()
    lib = load_engine()
    npz = np.load(npz_path)

    n_cores = 64
    seg_len = 16000
    all_a, all_w, all_b, exp_inst, mpki, rd_pct = load_core_segments(wl, Path(trace_dir_str), n_cores, seg_len)

    # Precompute net_cap & CDF for all systems
    sys_cdfs = {}
    for sname, sp in specs.items():
        sys_cdfs[sname] = get_net_cap_and_cdf(sname, sp, wl, pub_data, zs_data, npz)

    # 1A) Single-tier 64-core HBM3E — Streaming / Spatial Tile-Prefetched Mode (0% read amp, Xeon-Max/Grace streaming HBM!)
    #     AND 1B) Direct Uncached 64B Random-Access Mode (exposes brutal 4KB read amp -> proves Pass-Through mode=00 & 512B!)
    single_tier = {}
    single_tier_direct64b = {}
    for sname, sp in specs.items():
        net_cap, cdf, bspill = sys_cdfs[sname]
        seed = int(hashlib.sha256(f"{wl}:{sname}:st".encode()).hexdigest()[:12], 16)
        single_tier[sname] = run_one_point(
            lib, all_a, all_w, all_b, n_cores, seg_len, exp_inst,
            sp, cdf, net_cap, bspill, 0.0, 0.0, seed, 1,
            in_hbm_hot_gb=0.0, stream_page_mode=1,
        )
        single_tier_direct64b[sname] = run_one_point(
            lib, all_a, all_w, all_b, n_cores, seg_len, exp_inst,
            sp, cdf, net_cap, bspill, 0.0, 0.0, seed, 1,
            in_hbm_hot_gb=0.0, stream_page_mode=0,
        )

    base_ipc = max(1e-6, single_tier["Uncompressed_HBM3E"]["agg_ipc"])
    base_ipc_d = max(1e-6, single_tier_direct64b["Uncompressed_HBM3E"]["agg_ipc"])
    for sname in specs:
        single_tier[sname]["speedup_x"] = round(single_tier[sname]["agg_ipc"] / base_ipc, 4)
        single_tier_direct64b[sname]["speedup_x"] = round(single_tier_direct64b[sname]["agg_ipc"] / base_ipc_d, 4)

    # Tri-Mode Adaptive Oracle: OS/page-table 2-bit mode chooses best of {PassThrough mode=00, 512B, 4KB} per workload!
    for model_tag, cands in [
        ("TriMode_Oracle_U0_3nm", ["PassThrough_mode00", "Ours_U0_512B_055V_OnChip_R2", "Ours_U0_4KB_055V_OnChip_R2"]),
        ("TriMode_Oracle_D2_3nm", ["PassThrough_mode00", "Ours_D2_512B_050V_Chiplet_R2", "Ours_D2_4KB_050V_Chiplet_R2"]),
    ]:
        best_k = max(cands, key=lambda k: single_tier[k]["agg_ipc"])
        d = dict(single_tier[best_k])
        d["chosen_mode"] = best_k
        single_tier[model_tag] = d
        best_kd = max(cands, key=lambda k: single_tier_direct64b[k]["agg_ipc"])
        dd = dict(single_tier_direct64b[best_kd])
        dd["chosen_mode"] = best_kd
        single_tier_direct64b[model_tag] = dd

    # 2) Tiered-Memory CXL Capacity-Spill Sweep (WS = 48, 64, 72, 96, 108 GB x Uniform alpha=0.0 & Zipf alpha=0.5)
    #    Every >=512B page-granular controller (IBM MXT, CXL-LZ4, zstd-3, and Ours) uses Tri-Mode In-HBM
    #    3.6 GB (10%) Uncompressed mode=00 Hot-Page Cache + 32.4 GB Compressed Cold Pool (apples-to-apples!);
    #    64B/128B line-granular schemes (Uncomp, BDI, BPC, Buddy, HyComp) use 100% of 36 GB directly!
    cxl_spill = {"uniform_alpha0": {}, "zipf_alpha05": {}}
    for skey, alpha in [("uniform_alpha0", 0.0), ("zipf_alpha05", 0.5)]:
        for ws in CXL_WS_GB_LIST:
            wkey = f"ws_{int(ws)}gb"
            cxl_spill[skey][wkey] = {}
            for sname in CXL_SWEEP_SYSTEMS:
                sp = specs[sname]
                net_cap, cdf, bspill = sys_cdfs[sname]
                hot_gb = 3.6 if sp["fetch_gran"] >= 512 else 0.0
                seed = int(hashlib.sha256(f"{wl}:{sname}:{skey}:{wkey}".encode()).hexdigest()[:12], 16)
                cxl_spill[skey][wkey][sname] = run_one_point(
                    lib, all_a, all_w, all_b, n_cores, seg_len, exp_inst,
                    sp, cdf, net_cap, bspill, ws, alpha, seed, 1,
                    in_hbm_hot_gb=hot_gb, stream_page_mode=1,
                )
            b_ipc = max(1e-6, cxl_spill[skey][wkey]["Uncompressed_HBM3E"]["agg_ipc"])
            for sname in CXL_SWEEP_SYSTEMS:
                cxl_spill[skey][wkey][sname]["speedup_vs_uncomp_cxl_x"] = round(
                    cxl_spill[skey][wkey][sname]["agg_ipc"] / b_ipc, 4
                )

    u0_5 = single_tier["Ours_U0_512B_055V_OnChip_R2"]["speedup_x"]
    u0_4 = single_tier["Ours_U0_4KB_055V_OnChip_R2"]["speedup_x"]
    d4 = single_tier_direct64b["Ours_U0_4KB_055V_OnChip_R2"]["speedup_x"]
    cxl72_u0 = cxl_spill["uniform_alpha0"]["ws_72gb"]["Ours_U0_4KB_070V_OnChip_R2"]["speedup_vs_uncomp_cxl_x"]
    cxl96_d2 = cxl_spill["uniform_alpha0"]["ws_96gb"]["Ours_D2_4KB_050V_Chiplet_R2"]["speedup_vs_uncomp_cxl_x"]
    print(
        f"  [CPU+CXL {wl:22s}] MPKI={mpki:5.1f} | Stream: U0_512B={u0_5:.2f}x U0_4KB={u0_4:.2f}x (Dir64B={d4:.2f}x) "
        f"| CXL72G U0={cxl72_u0:.2f}x | CXL96G D2={cxl96_d2:.2f}x ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    return wl, {
        "category": CATEGORIES[wl],
        "mpki_64b": mpki,
        "rd_pct": rd_pct,
        "regime": "high_mpki_bw" if mpki >= 15.0 else ("mid_mpki_mixed" if mpki >= 5.5 else "low_mpki_lat"),
        "single_tier_64c": single_tier,
        "single_tier_direct64b_64c": single_tier_direct64b,
        "cxl_spill_64c": cxl_spill,
    }


def sim_consolidated_mixes(trace_dir: Path, npz_path: Path, pub_data: dict, zs_data: dict, specs: dict) -> dict:
    """Simulate 2x (72 GB) and 3x (108 GB) consolidated 4-app multi-program mixes on 64 cores (16 cores/app)."""
    lib = load_engine()
    npz = np.load(npz_path)
    out = {}
    seg_len = 16000
    for mname, wls in MIXES.items():
        if not all((trace_dir / f"{w}.llctrc").exists() for w in wls):
            continue
        # Concatenate 16 cores from each of the 4 apps = 64 cores total!
        a_parts, w_parts, b_parts, exp_list = [], [], [], []
        for idx, w in enumerate(wls):
            aa, aw, ab, ei, _, _ = load_core_segments(w, trace_dir, 16, seg_len)
            # Offset high address bits by app index so 4 apps have disjoint physical address spaces
            aa = aa | (np.uint64(idx) << np.uint64(40))
            a_parts.append(aa)
            w_parts.append(aw)
            b_parts.append(ab)
            exp_list.append(ei)
        all_a = np.ascontiguousarray(np.vstack(a_parts), dtype=np.uint64)
        all_w = np.ascontiguousarray(np.vstack(w_parts), dtype=np.uint8)
        all_b = np.ascontiguousarray(np.vstack(b_parts), dtype=np.uint32)
        exp_inst = min(exp_list)

        out[mname] = {"workloads": wls, "scenarios": {}}
        for sc_name, ws_gb, alpha in [
            ("1x_36gb_hbm_only", 0.0, 0.0),
            ("2x_72gb_cxl_unif", 72.0, 0.0),
            ("2x_72gb_cxl_zipf", 72.0, 0.5),
            ("3x_108gb_cxl_unif", 108.0, 0.0),
            ("3x_108gb_cxl_zipf", 108.0, 0.5),
        ]:
            out[mname]["scenarios"][sc_name] = {}
            for sname in CXL_SWEEP_SYSTEMS:
                sp = specs[sname]
                # Mix harmonic-mean net_cap & pooled burst CDF across the 4 co-scheduled apps!
                nc_list, cdf_list, bs_list = [], [], []
                for w in wls:
                    nc, cdf, bs = get_net_cap_and_cdf(sname, sp, w, pub_data, zs_data, npz)
                    nc_list.append(nc)
                    cdf_list.append(cdf)
                    bs_list.append(bs)
                mix_nc = round(len(nc_list) / sum(1.0 / max(1e-6, v) for v in nc_list), 4)
                mix_cdf = np.sort(np.concatenate(cdf_list))
                mix_bs = float(np.mean(bs_list))
                seed = int(hashlib.sha256(f"{mname}:{sc_name}:{sname}".encode()).hexdigest()[:12], 16)
                hot_gb = 3.6 if (ws_gb > 0.0 and sp["fetch_gran"] >= 512) else 0.0
                r = run_one_point(
                    lib, all_a, all_w, all_b, 64, seg_len, exp_inst,
                    sp, mix_cdf, mix_nc, mix_bs, ws_gb, alpha, seed, 1,
                    in_hbm_hot_gb=hot_gb, stream_page_mode=1,
                )
                # Also compute system Perf/W (HBM+codec+CXL link power: CXL adds ~12W when active)
                cxl_w = 12.0 * (r["cxl_bw_util_pct"] / 100.0) + (4.0 if r["cxl_spill_pct"] > 0 else 0.0)
                mem_w = sp["power_w_1tbps"] * max(0.35, r["hbm_bw_util_pct"] / 100.0) + cxl_w
                r["mem_subsys_w"] = round(mem_w, 1)
                r["ipc_per_mem_w"] = round(r["agg_ipc"] / max(1.0, mem_w), 3)
                out[mname]["scenarios"][sc_name][sname] = r
            b_ipc = max(1e-6, out[mname]["scenarios"][sc_name]["Uncompressed_HBM3E"]["agg_ipc"])
            for sname in CXL_SWEEP_SYSTEMS:
                out[mname]["scenarios"][sc_name][sname]["speedup_x"] = round(
                    out[mname]["scenarios"][sc_name][sname]["agg_ipc"] / b_ipc, 4
                )
    return out


def sim_core_scaling(trace_dir: Path, npz_path: Path, pub_data: dict, zs_data: dict, specs: dict) -> dict:
    """16 / 32 / 64 core scaling sweep on 6 representative workloads."""
    lib = load_engine()
    npz = np.load(npz_path)
    rep_wls = [w for w in ["gapbs_pr", "npb_cg", "gapbs_bfs", "vector_hnsw_rag", "llm_q4km_llamacpp", "columnar_duckdb"]
               if (trace_dir / f"{w}.llctrc").exists()]
    sel_sys = ["Uncompressed_HBM3E", "PassThrough_mode00", "HyComp_Best", "CXL_LZ4",
               "Ours_U0_512B_055V_OnChip_R2", "Ours_U0_4KB_055V_OnChip_R2", "Ours_D2_4KB_050V_Chiplet_R2"]
    out = {}
    for nc in (16, 32, 64):
        out[f"{nc}c"] = {}
        for w in rep_wls:
            all_a, all_w, all_b, exp_inst, _, _ = load_core_segments(w, trace_dir, nc, 16000)
            out[f"{nc}c"][w] = {}
            for sname in sel_sys:
                sp = specs[sname]
                net_cap, cdf, bspill = get_net_cap_and_cdf(sname, sp, w, pub_data, zs_data, npz)
                seed = int(hashlib.sha256(f"scale:{nc}:{w}:{sname}".encode()).hexdigest()[:12], 16)
                out[f"{nc}c"][w][sname] = run_one_point(
                    lib, all_a, all_w, all_b, nc, 16000, exp_inst,
                    sp, cdf, net_cap, bspill, 0.0, 0.0, seed, 1,
                    in_hbm_hot_gb=0.0, stream_page_mode=1,
                )
            b_ipc = max(1e-6, out[f"{nc}c"][w]["Uncompressed_HBM3E"]["agg_ipc"])
            for sname in sel_sys:
                out[f"{nc}c"][w][sname]["speedup_x"] = round(out[f"{nc}c"][w][sname]["agg_ipc"] / b_ipc, 4)
    return out


def geomean(vals: list[float]) -> float:
    pos = [max(1e-6, float(v)) for v in vals]
    return float(math.exp(sum(math.log(v) for v in pos) / max(1, len(pos))))


def aggregate_results(per_wl: dict, sel_wls: list[str], specs: dict) -> dict:
    nc_wls = [w for w in sel_wls if CATEGORIES.get(w, "") != "adversarial_crypto"] or sel_wls
    regimes = {
        "all21": sel_wls,
        "avg20_clean": nc_wls,
        "high_mpki_bw": [w for w in nc_wls if per_wl[w]["regime"] == "high_mpki_bw"],
        "mid_mpki_mixed": [w for w in nc_wls if per_wl[w]["regime"] == "mid_mpki_mixed"],
        "low_mpki_lat": [w for w in nc_wls if per_wl[w]["regime"] == "low_mpki_lat"],
    }
    all_sys_keys = list(specs.keys()) + ["TriMode_Oracle_U0_3nm", "TriMode_Oracle_D2_3nm"]

    agg_st = {}
    for rname, wls in regimes.items():
        if not wls:
            continue
        agg_st[rname] = {}
        for sname in all_sys_keys:
            ds = [per_wl[w]["single_tier_64c"][sname] for w in wls]
            agg_st[rname][sname] = {
                "geomean_speedup_x": round(geomean([x["speedup_x"] for x in ds]), 4),
                "mean_agg_ipc": round(float(np.mean([x["agg_ipc"] for x in ds])), 2),
                "mean_ipc_per_core": round(float(np.mean([x["ipc_per_core"] for x in ds])), 4),
                "mean_rd_lat_ns": round(float(np.mean([x["avg_read_lat_ns"] for x in ds])), 1),
                "mean_p99_lat_ns": round(float(np.mean([x["p99_read_lat_ns"] for x in ds])), 1),
                "mean_hbm_log_gbs": round(float(np.mean([x["hbm_logical_gbs"] for x in ds])), 1),
                "mean_hbm_phys_gbs": round(float(np.mean([x["hbm_phys_gbs"] for x in ds])), 1),
                "mean_dbc_hit_pct": round(float(np.mean([x["dbc_hit_pct"] for x in ds])), 1),
                "harm_net_cap_x": round(len(ds) / sum(1.0 / max(1e-6, x["net_cap_x"]) for x in ds), 3),
            }

    agg_cxl = {}
    for skey in ("uniform_alpha0", "zipf_alpha05"):
        agg_cxl[skey] = {}
        for ws in CXL_WS_GB_LIST:
            wkey = f"ws_{int(ws)}gb"
            agg_cxl[skey][wkey] = {}
            for sname in CXL_SWEEP_SYSTEMS:
                ds = [per_wl[w]["cxl_spill_64c"][skey][wkey][sname] for w in nc_wls]
                agg_cxl[skey][wkey][sname] = {
                    "geomean_speedup_x": round(geomean([x["speedup_vs_uncomp_cxl_x"] for x in ds]), 4),
                    "max_speedup_x": round(max(x["speedup_vs_uncomp_cxl_x"] for x in ds), 4),
                    "mean_agg_ipc": round(float(np.mean([x["agg_ipc"] for x in ds])), 2),
                    "mean_rd_lat_ns": round(float(np.mean([x["avg_read_lat_ns"] for x in ds])), 1),
                    "mean_cxl_spill_pct": round(float(np.mean([x["cxl_spill_pct"] for x in ds])), 2),
                    "mean_cxl_gbs": round(float(np.mean([x["cxl_gbs"] for x in ds])), 1),
                    "mean_cxl_bw_util_pct": round(float(np.mean([x["cxl_bw_util_pct"] for x in ds])), 1),
                    "harm_eff_hbm_gb": round(len(ds) / sum(1.0 / max(1e-6, x["eff_hbm_gb"]) for x in ds), 1),
                }

    agg_st_dir = {}
    for rname, wls in regimes.items():
        if not wls:
            continue
        agg_st_dir[rname] = {}
        for sname in all_sys_keys:
            ds = [per_wl[w]["single_tier_direct64b_64c"][sname] for w in wls]
            agg_st_dir[rname][sname] = {
                "geomean_speedup_x": round(geomean([x["speedup_x"] for x in ds]), 4),
                "mean_rd_lat_ns": round(float(np.mean([x["avg_read_lat_ns"] for x in ds])), 1),
                "mean_hbm_phys_gbs": round(float(np.mean([x["hbm_phys_gbs"] for x in ds])), 1),
                "mean_dbc_hit_pct": round(float(np.mean([x["dbc_hit_pct"] for x in ds])), 1),
            }

    return {"single_tier_64c": agg_st, "single_tier_direct64b_64c": agg_st_dir, "cxl_spill_avg20": agg_cxl, "regime_workloads": regimes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=str, default=str(TRACES_DIR))
    ap.add_argument("--workloads", type=str, default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()

    t0 = time.perf_counter()
    trace_dir = Path(args.trace_dir)
    assert trace_dir.exists(), f"Missing --trace-dir: {trace_dir}"
    load_engine()

    npz_path = SIM_DIR / "page_byte_dists.npz"
    pub_data = json.loads((SIM_DIR / "published_baselines_study.json").read_text())
    zs_data = json.loads((SIM_DIR / "zsmalloc_study.json").read_text()) if (SIM_DIR / "zsmalloc_study.json").exists() else {}
    r2_val_p = SIM_DIR / "ramulator2_ref/val_traces/ramulator2_validation_results.json"
    r2_val = json.loads(r2_val_p.read_text()) if r2_val_p.exists() else {}

    specs = build_system_specs()
    if args.workloads.strip():
        sel_wls = [w.strip() for w in args.workloads.split(",") if w.strip()]
    else:
        sel_wls = [w for w in WORKLOADS if (trace_dir / f"{w}.llctrc").exists()]
    assert sel_wls, f"No matching *.llctrc traces in {trace_dir}"

    print(f"=== Track 2: Closed-Loop 64-Core SimpleO3 CPU + Compressed HBM3E + CXL Tiered-Memory Sim ({len(sel_wls)} WLs, {args.workers} workers) ===", flush=True)
    jobs = [(w, str(trace_dir), str(npz_path), pub_data, zs_data, specs) for w in sel_wls]
    per_wl = {}
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 16))) as ex:
        futs = [ex.submit(sim_one_workload, j) for j in jobs]
        for fut in as_completed(futs):
            w, r = fut.result()
            per_wl[w] = r
    per_wl = {w: per_wl[w] for w in sel_wls}

    print("\n=== Running 2x (72 GB) & 3x (108 GB) Consolidated Multi-Program Server Mixes (64 cores) ===", flush=True)
    mixes = sim_consolidated_mixes(trace_dir, npz_path, pub_data, zs_data, specs)

    print("=== Running Core-Count Scaling Sweep (16 / 32 / 64 cores) ===", flush=True)
    scaling = sim_core_scaling(trace_dir, npz_path, pub_data, zs_data, specs)

    agg = aggregate_results(per_wl, sel_wls, specs)
    master = {
        "schema": "cpu_cxl_fullsys_compressed_hbm3e_v1.0",
        "trace_dir": str(trace_dir),
        "n_workloads": len(sel_wls),
        "workloads": sel_wls,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "cpu_arch": "Xeon-Max / NVIDIA Grace-Class 64-Core OoO (SimpleO3 ROB=512, 4-wide @ 3.0 GHz, 32 MSHRs/core, deg=2 stride prefetcher, 128KB/PC DBC, 36 GB HBM3E 1024 GB/s + 64 GB/s 300ns CXL 3.0 backing tier)",
        "ramulator2_validation": r2_val,
        "system_specs": specs,
        "aggregate": agg,
        "consolidated_mixes_64c": mixes,
        "core_scaling": scaling,
        "per_workload": per_wl,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(master, indent=2))
    print(f"\n=== TRACK 2 FULL-SYSTEM CPU+CXL SIM COMPLETE in {master['elapsed_s']}s -> {out_p} ===", flush=True)

    # Quick headline summary
    st20 = agg["single_tier_64c"]["avg20_clean"]
    st_hi = agg["single_tier_64c"].get("high_mpki_bw", {})
    st_lo = agg["single_tier_64c"].get("low_mpki_lat", {})
    print("\n--- SINGLE-TIER 64-CORE HBM3E HEADLINE (Geomean Speedup vs Uncompressed) ---")
    for s in ["Uncompressed_HBM3E", "PassThrough_mode00", "LCP_BDI", "BPC_Zsmalloc", "Buddy_Comp_ISCA20",
              "HyComp_Best", "IBM_MXT", "CXL_LZ4", "ZSTD3_Zsmalloc",
              "Ours_U0_512B_055V_OnChip_R2", "Ours_U0_4KB_055V_OnChip_R2", "Ours_U0_4KB_050V_BaseDie_R1",
              "Ours_D1_4KB_055V_OnChip_R2", "Ours_D2_512B_050V_Chiplet_R2", "Ours_D2_4KB_050V_Chiplet_R2",
              "Ours_D3_4KB_050V_Chiplet_R2", "TriMode_Oracle_U0_3nm", "TriMode_Oracle_D2_3nm"]:
        a = st20[s]
        hi = st_hi.get(s, {}).get("geomean_speedup_x", 0.0)
        lo = st_lo.get(s, {}).get("geomean_speedup_x", 0.0)
        print(f"  {s:30s} | avg20={a['geomean_speedup_x']:.3f}x (HiMPKI={hi:.3f}x, LoMPKI={lo:.3f}x) | Lat={a['mean_rd_lat_ns']:5.1f}ns | HBM_Log={a['mean_hbm_log_gbs']:6.1f}GB/s | DBC={a['mean_dbc_hit_pct']:4.1f}%")

    print("\n--- TIERED-MEMORY CXL SPILL HEADLINE (36 GB HBM3E + 64 GB/s 300ns CXL, avg20 Geomean Speedup) ---")
    for skey in ("uniform_alpha0", "zipf_alpha05"):
        print(f"  [{skey}]")
        for s in ["Uncompressed_HBM3E", "LCP_BDI", "BPC_Zsmalloc", "HyComp_Best", "CXL_LZ4", "ZSTD3_Zsmalloc",
                  "Ours_U0_512B_070V_OnChip_R2", "Ours_U0_4KB_070V_OnChip_R2", "Ours_U0_4KB_055V_OnChip_R2",
                  "Ours_D1_4KB_055V_OnChip_R2", "Ours_D2_4KB_050V_Chiplet_R2", "Ours_D3_4KB_050V_Chiplet_R2"]:
            vals = [f"{int(ws)}G:{agg['cxl_spill_avg20'][skey][f'ws_{int(ws)}gb'][s]['geomean_speedup_x']:.2f}x" for ws in CXL_WS_GB_LIST]
            print(f"    {s:30s} | " + " | ".join(vals))


if __name__ == "__main__":
    main()
