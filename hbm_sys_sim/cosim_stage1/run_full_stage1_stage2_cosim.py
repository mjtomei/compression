#!/usr/bin/env python3
"""Full Stage-1 Closed-Loop CPU <-> FINAL Verilator 5.055 RTL Co-Sim (Regime 1 N=1 + Regime 2 N=2)
& Arch-Driven Stage-2 Real-CPU $readmemh Pin-Level Trace Generator + Post-Route GLS Verifier.

Links cpu_cxl_fullsys_sim.cpp & hbm3e_cycle_sim.cpp (via rtl_cosim_bridge.h -> cosim_stage1_abi.h)
directly against %54's FINAL signed-off Verilator 5.055 library:
  /home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so

Outputs:
  1. /home/matt/compression/results/cpu_stage1_verilator_cosim.json
  2. /home/matt/compression/cosim_stage2_traces/arch_driven/{cpu_gapbs_bfs,cpu_duckdb,cpu_mode00_pt}/
       {stimulus.hex, golden_expected.hex, meta.json}

Strictly <=1 thread, <500 MB RAM, 0 NaNs/Infs, and NEVER touches Pass 1/Pass 2 baseline
JSONs/reports or FULL_FLOW_ASAP7_REPORT.md.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
V54_SO = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so")
V54_HDR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/cosim_stage1_abi.h")
V54_GLS_BIN = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/gls_replay/sim_stage2_gls_replay")
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

VAL_TRACES = SIM_DIR / "ramulator2_ref/val_traces/val_traces_6wl.npz"
LARGE_SAMPLES = SIM_DIR / "cosim_stage2/raw_samples/cpu_large_samples.npz"
PAGE_DISTS = SIM_DIR / "page_byte_dists.npz"

STAGE1_JSON = Path("/home/matt/compression/results/cpu_stage1_verilator_cosim.json")
ARCH_STAGE2_ROOT = Path("/home/matt/compression/cosim_stage2_traces/arch_driven")


class CpuCxlSimOutput(ctypes.Structure):
    _fields_ = [
        ("agg_ipc", ctypes.c_double), ("ipc_per_core", ctypes.c_double),
        ("total_cycles", ctypes.c_double), ("sim_time_ns", ctypes.c_double),
        ("avg_read_lat_ns", ctypes.c_double), ("p50_read_lat_ns", ctypes.c_double), ("p99_read_lat_ns", ctypes.c_double),
        ("delivered_hbm_logical_gbs", ctypes.c_double), ("delivered_hbm_phys_gbs", ctypes.c_double), ("delivered_cxl_gbs", ctypes.c_double),
        ("hbm_bw_util_pct", ctypes.c_double), ("cxl_bw_util_pct", ctypes.c_double),
        ("dbc_hit_rate_pct", ctypes.c_double), ("mtc_hit_rate_pct", ctypes.c_double),
        ("cxl_spill_rate_pct", ctypes.c_double), ("prefetch_hit_rate_pct", ctypes.c_double), ("row_hit_rate_pct", ctypes.c_double),
        ("total_insts", ctypes.c_uint64), ("total_reads", ctypes.c_uint64), ("total_writes", ctypes.c_uint64),
        ("hbm_reads", ctypes.c_uint64), ("cxl_reads", ctypes.c_uint64), ("dbc_hits", ctypes.c_uint64),
        ("hbm_phys_bursts", ctypes.c_uint64), ("cxl_bytes", ctypes.c_uint64),
    ]


class CycleSimOutput(ctypes.Structure):
    _fields_ = [
        ("unique_blocks", ctypes.c_uint64), ("const_blocks", ctypes.c_uint64), ("bypass_blocks", ctypes.c_uint64),
        ("live_payload_bursts", ctypes.c_uint64), ("live_raw_bytes", ctypes.c_uint64), ("committed_slab_bursts", ctypes.c_uint64),
        ("sealed_live_slabs", ctypes.c_uint64), ("open_slabs", ctypes.c_uint64), ("total_tail_slack_bursts", ctypes.c_uint64),
        ("live_dead_bursts", ctypes.c_uint64), ("host_reads", ctypes.c_uint64), ("host_writes", ctypes.c_uint64),
        ("host_read_const", ctypes.c_uint64), ("host_read_bypass", ctypes.c_uint64), ("host_write_const", ctypes.c_uint64),
        ("host_write_first", ctypes.c_uint64), ("host_write_inplace_same", ctypes.c_uint64), ("host_write_inplace_shrink", ctypes.c_uint64),
        ("host_write_grow_append", ctypes.c_uint64), ("host_read_bursts", ctypes.c_uint64), ("host_write_bursts", ctypes.c_uint64),
        ("mtc_hits", ctypes.c_uint64), ("mtc_misses", ctypes.c_uint64), ("mtc_dirty_evicts", ctypes.c_uint64),
        ("gc_compactions", ctypes.c_uint64), ("gc_blocks_relocated", ctypes.c_uint64), ("gc_read_bursts", ctypes.c_uint64),
        ("gc_write_bursts", ctypes.c_uint64), ("gc_btt_updates", ctypes.c_uint64), ("dram_row_hits", ctypes.c_uint64),
        ("dram_row_empty_misses", ctypes.c_uint64), ("dram_row_conflicts", ctypes.c_uint64), ("dram_refresh_events", ctypes.c_uint64),
        ("rd_lat_mean_ns", ctypes.c_double), ("rd_lat_p50_ns", ctypes.c_double), ("rd_lat_p95_ns", ctypes.c_double), ("rd_lat_p99_ns", ctypes.c_double),
        ("rd_lat_par_mean_ns", ctypes.c_double), ("rd_lat_par_p50_ns", ctypes.c_double), ("rd_lat_par_p95_ns", ctypes.c_double), ("rd_lat_par_p99_ns", ctypes.c_double),
        ("bk_queue_ns", ctypes.c_double), ("bk_mtc_btt_ns", ctypes.c_double), ("bk_dram_row_burst_ns", ctypes.c_double),
        ("bk_codec_serial_ns", ctypes.c_double), ("bk_codec_par_ns", ctypes.c_double), ("bk_ucie_ext_ns", ctypes.c_double), ("bk_gc_interference_ns", ctypes.c_double),
        ("sim_makespan_ns", ctypes.c_double), ("offered_logical_gbs", ctypes.c_double), ("delivered_logical_gbs", ctypes.c_double),
        ("dram_internal_pin_gbs", ctypes.c_double), ("ext_interposer_pin_gbs", ctypes.c_double), ("avg_subctrl_imbalance", ctypes.c_double),
    ]


class CosimRtlTelemetry(ctypes.Structure):
    _fields_ = [
        ("rtl_txns", ctypes.c_uint64), ("rtl_reads", ctypes.c_uint64), ("rtl_writes", ctypes.c_uint64),
        ("rtl_mtc_hits", ctypes.c_uint64), ("rtl_mtc_misses", ctypes.c_uint64), ("rtl_bypass_txns", ctypes.c_uint64),
        ("rtl_inplace_same_class", ctypes.c_uint64), ("rtl_cross_class_reuse", ctypes.c_uint64),
        ("rtl_passthrough_txns", ctypes.c_uint64), ("rtl_backpressure_cycles", ctypes.c_uint64),
        ("rtl_total_cycles", ctypes.c_uint64), ("rtl_ctrl_queue_cycles", ctypes.c_uint64),
        ("rtl_mtc_btt_cycles", ctypes.c_uint64), ("rtl_codec_arb_cycles", ctypes.c_uint64),
        ("rtl_dram_bursts", ctypes.c_uint64),
    ]


class CosimStage2TraceStats(ctypes.Structure):
    _fields_ = [
        ("verilator_total_cycles", ctypes.c_uint64),
        ("trace_cycles", ctypes.c_uint32),
        ("trace_txns", ctypes.c_uint32),
        ("trace_reads", ctypes.c_uint32),
        ("trace_writes", ctypes.c_uint32),
        ("trace_idle_cycles", ctypes.c_uint32),
        ("trace_mtc_hits", ctypes.c_uint32),
        ("trace_mtc_misses", ctypes.c_uint32),
        ("trace_inplace", ctypes.c_uint32),
        ("trace_cross_class", ctypes.c_uint32),
        ("trace_pt_txns", ctypes.c_uint32),
        ("trace_codec_clk_en_cycles", ctypes.c_uint32),
        ("trace_mode_transitions", ctypes.c_uint32),
        ("trace_errs", ctypes.c_uint32),
        ("sub0_txns", ctypes.c_uint32),
        ("sub1_txns", ctypes.c_uint32),
    ]


def load_libs():
    cpu_lib = ctypes.CDLL(str(SIM_DIR / "libcpu_cxl_fullsys.so"))
    base_cpu_args = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.c_uint32, ctypes.c_int64,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_uint64,
    ]
    cpu_lib.run_cpu_cxl_fullsys_sim.argtypes = base_cpu_args + [ctypes.POINTER(CpuCxlSimOutput)]
    cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim_ex.argtypes = base_cpu_args + [
        ctypes.c_char_p, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(CpuCxlSimOutput), ctypes.POINTER(CosimRtlTelemetry), ctypes.POINTER(CosimStage2TraceStats),
    ]
    cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim_ex.restype = ctypes.c_int

    hbm_lib = ctypes.CDLL(str(SIM_DIR / "libhbm3e_cycle_sim.so"))
    base_hbm_args = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double), ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
    ]
    hbm_lib.run_cycle_accurate_sim.argtypes = base_hbm_args + [ctypes.POINTER(CycleSimOutput)]
    hbm_lib.run_cycle_accurate_sim_rtl_cosim.argtypes = base_hbm_args + [
        ctypes.c_char_p, ctypes.POINTER(CycleSimOutput), ctypes.POINTER(CosimRtlTelemetry)
    ]
    hbm_lib.run_cycle_accurate_sim_rtl_cosim.restype = ctypes.c_int
    return cpu_lib, hbm_lib


def build_core_slices(addrs: np.ndarray, is_wr: np.ndarray, ic: np.ndarray, n_cores: int, seg_len: int, start_offset: int = 0):
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    all_w = np.empty((n_cores, seg_len), dtype=np.uint8)
    all_b = np.empty((n_cores, seg_len), dtype=np.uint32)
    n_tot = len(addrs)
    for c in range(n_cores):
        s0 = (start_offset + c * seg_len) % max(1, n_tot - seg_len)
        sl_a = addrs[s0 : s0 + seg_len]
        sl_w = is_wr[s0 : s0 + seg_len]
        sl_ic = ic[s0 : s0 + seg_len]
        di = np.zeros(seg_len, dtype=np.int64)
        di[1:] = sl_ic[1:].astype(np.int64) - sl_ic[:-1].astype(np.int64)
        all_a[c] = (np.uint64(c) << np.uint64(32)) | (sl_a & np.uint64(0xFFFFFFC0))
        all_w[c] = sl_w.astype(np.uint8)
        all_b[c] = np.clip(np.where(di < 0, 0, di), 0, 5000).astype(np.uint32)
    return all_a, all_w, all_b


def check_no_nan_inf(obj, path="root"):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nan_inf(v, f"{path}[{i}]")


def verify_post_route_gls(stim_p: Path, exp_p: Path, n_cyc: int) -> dict:
    assert V54_GLS_BIN.exists(), f"Missing post-route GLS binary: {V54_GLS_BIN}"
    t0 = time.perf_counter()
    cmd = [VVP, str(V54_GLS_BIN), f"+STIM={stim_p}", f"+EXP={exp_p}", f"+NCYC={n_cyc}"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    dt = round(time.perf_counter() - t0, 2)
    out = p.stdout + "\n" + p.stderr
    m = re.search(r"STAGE2_REPLAY_SUMMARY\s+cycles=(\d+)\s+ctrl_mismatches=(\d+)\s+data_mismatches=(\d+)\s+xprop_viols=(\d+)", out)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"Post-route GLS replay failed on {stim_p}:\n{out[-1500:]}")
    res = {
        "gls_binary": str(V54_GLS_BIN),
        "replayed_cycles": int(m.group(1)),
        "ctrl_mismatches": int(m.group(2)),
        "data_mismatches": int(m.group(3)),
        "xprop_viols": int(m.group(4)),
        "wall_s": dt,
        "pass": (int(m.group(2)) == 0 and int(m.group(3)) == 0 and int(m.group(4)) == 0),
    }
    assert res["pass"], f"GLS mismatch on {stim_p}: {res}\n{out[:1000]}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-only", action="store_true")
    cli = ap.parse_args()
    t_all = time.perf_counter()
    cpu_lib, hbm_lib = load_libs()
    val_npz = np.load(VAL_TRACES)
    large_npz = np.load(LARGE_SAMPLES)
    dists = np.load(PAGE_DISTS)

    # Real 256-bit (32B) CPU data beat pools from legion-wsl:/home/matt/arch_sim/traces_large/
    bfs_beats_256b = np.ascontiguousarray(large_npz["gapbs_bfs__data"].reshape(-1, 32), dtype=np.uint8)
    duck_beats_256b = np.ascontiguousarray(large_npz["columnar_duckdb__data"].reshape(-1, 32), dtype=np.uint8)
    mix_beats_256b = np.ascontiguousarray(np.concatenate([bfs_beats_256b[:4096], duck_beats_256b[:4096]], axis=0), dtype=np.uint8)

    CTRL_CLK_GHZ = 1.25  # 1.25 GHz ASAP7 nominal/signed-off controller clock
    WORKLOADS = [
        ("gapbs_bfs",         "Pointer-chasing BFS graph traversal"),
        ("columnar_duckdb",   "Analytical columnar scan + index lookup"),
        ("gapbs_pr",          "Graph PageRank irregular gather"),
        ("npb_cg",            "HPC sparse conjugate gradient streaming"),
        ("llm_q4km_llamacpp", "Quantized CPU LLM streaming decode"),
        ("vector_hnsw_rag",   "HNSW ANN vector search + RAG pointer mix"),
    ]
    MODES = [
        ("mode00_passthrough", 64,   1, 0),   # Consumer Pass-Through (mode=2'b00, codec_clk_en==0!)
        ("mode01_512b_u0",     512,  0, 1),   # 512B Tier-B K=16 zsmalloc (#1 U0_K2_1L)
        ("mode10_4kb_u0",      4096, 0, 2),   # 4KB Tier-B K=32 zsmalloc (#1 U0_K2_1L)
    ]

    if cli.stage2_only and STAGE1_JSON.exists():
        report = json.loads(STAGE1_JSON.read_text())
        report["stage2_arch_driven_traces"] = {}
    else:
        report = {
            "schema": "CPU_STAGE1_VERILATOR_COSIM v1.0",
            "verilator_so": str(V54_SO),
            "verilator_abi_header": str(V54_HDR),
            "ctrl_clk_ghz": CTRL_CLK_GHZ,
            "cpu_arch": {
                "frontend": "SimpleO3 multi-core OoO (validated 1.55% MAE vs CMU-SAFARI Ramulator 2.0 HBM3)",
                "n_cores": 8,
                "cpu_ghz": 3.0,
                "rob_depth": 512,
                "issue_width": 4,
                "mshrs_per_core": 32,
                "insts_per_core": 80000,
            },
            "invariance_checks": {},
            "stage1_closed_loop_cpu": {},
            "stage1_codec_sensitivity": {},
            "stage1_hbm3e_cycle_sim": {},
            "stage2_arch_driven_traces": {},
        }

    if not cli.stage2_only:
        print("=== [1/3] Stage-1 Closed-Loop CPU <-> FINAL Verilator 5.055 Co-Sim (Regime 1 N=1 + Regime 2 N=2) ===", flush=True)
    for wl, wl_desc in ([] if cli.stage2_only else WORKLOADS):
        addrs = val_npz[f"{wl}__addr"]
        is_wr = val_npz[f"{wl}__is_wr"]
        ic = val_npz[f"{wl}__ic"]
        all_a, all_w, all_b = build_core_slices(addrs, is_wr, ic, n_cores=8, seg_len=10000)

        raw4k = dists[f"U0_K2_1L__{wl}__4kb"]
        b4k = np.sort(np.where((np.minimum(raw4k, 4096) + 35) // 32 > 126, 128, (np.minimum(raw4k, 4096) + 35) // 32)).astype(np.uint16)
        raw512 = dists[f"U0_K2_1L__{wl}__512b"]
        b512 = np.sort(np.where((np.minimum(raw512, 512) + 35) // 32 > 15, 16, (np.minimum(raw512, 512) + 35) // 32)).astype(np.uint16)
        b_pt = np.array([2], dtype=np.uint16)

        beats_pool = bfs_beats_256b if "bfs" in wl or "pr" in wl else (duck_beats_256b if "duckdb" in wl else mix_beats_256b)

        # Bit-exact Pass 1/2 invariance check when rtl_so_path == ""
        o_base, o_empty, t_empty, ts_empty = CpuCxlSimOutput(), CpuCxlSimOutput(), CosimRtlTelemetry(), CosimStage2TraceStats()
        inv_args = [
            all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            8, 10000, 80000,
            3.0, 512, 4, 32, 12, 0, 1,
            4096, 128, 0, 0, 0,
            0.0, 2.5, 118.0, 1.0, 64, -1.0,
            b4k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(b4k),
            0.0, 120.0, 0.0, 76.7, 0.0, 1, 64.0, 300.0, 0.0, 42,
        ]
        cpu_lib.run_cpu_cxl_fullsys_sim(*inv_args, ctypes.byref(o_base))
        rc0 = cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim_ex(
            *inv_args, b"", CTRL_CLK_GHZ, 0, 1, 1, None, 0, b"", b"", 0, 0, 0, 0,
            ctypes.byref(o_empty), ctypes.byref(t_empty), ctypes.byref(ts_empty),
        )
        assert rc0 == 0 and o_base.agg_ipc == o_empty.agg_ipc and o_base.total_cycles == o_empty.total_cycles
        report["invariance_checks"][wl] = {"bit_exact_disabled": True, "agg_ipc": round(o_base.agg_ipc, 4)}

        report["stage1_closed_loop_cpu"][wl] = {"description": wl_desc, "modes": {}}

        for mode_name, fg, is_pt, _mcode in MODES:
            cdf = b_pt if is_pt else (b4k if fg == 4096 else b512)
            # First run Pass 1/2 analytical baseline for side-by-side comparison (same exact trace slice!)
            o_ana = CpuCxlSimOutput()
            ana_args = [
                all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                8, 10000, 80000,
                3.0, 512, 4, 32, 12, 0, 1,
                fg, 0 if is_pt else 128, 0, is_pt, 0,
                0.0, 1.2 if is_pt else 2.5, 0.0 if is_pt else (118.0 if fg == 4096 else 18.0),
                1.0, 64, -1.0,
                cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
                0.0, 120.0, 0.0, 76.7, 0.0, 1, 64.0, 300.0, 0.0, 42,
            ]
            cpu_lib.run_cpu_cxl_fullsys_sim(*ana_args, ctypes.byref(o_ana))

            mode_entry = {
                "analytical_ref": {
                    "agg_ipc": round(o_ana.agg_ipc, 4),
                    "ipc_per_core": round(o_ana.ipc_per_core, 4),
                    "avg_read_lat_ns": round(o_ana.avg_read_lat_ns, 2),
                    "p99_read_lat_ns": round(o_ana.p99_read_lat_ns, 2),
                    "hbm_logical_gbs": round(o_ana.delivered_hbm_logical_gbs, 2),
                    "hbm_phys_gbs": round(o_ana.delivered_hbm_phys_gbs, 2),
                },
                "regimes": {},
            }

            for reg_label, regime_mode, n_way, bw_scale in [
                ("regime1_n1", 1, 1, 1.0),
                ("regime2_n2", 2, 2, 2.0),
            ]:
                o_rtl, tel, ts = CpuCxlSimOutput(), CosimRtlTelemetry(), CosimStage2TraceStats()
                rtl_args = list(ana_args)
                rtl_args[21] = bw_scale  # codec_bw_scale: 1.0 (Regime 1) vs 2.0 (Regime 2 N=2)
                t0 = time.perf_counter()
                rc = cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim_ex(
                    *rtl_args,
                    str(V54_SO).encode(), CTRL_CLK_GHZ,
                    0, regime_mode, n_way,
                    beats_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(beats_pool),
                    b"", b"", 0, 0, 0, 0,
                    ctypes.byref(o_rtl), ctypes.byref(tel), ctypes.byref(ts),
                )
                dt = max(1e-6, time.perf_counter() - t0)
                assert rc == 0, f"Stage-1 Verilator failed for {wl}/{mode_name}/{reg_label}"

                tot_mtc = tel.rtl_mtc_hits + tel.rtl_mtc_misses
                kcps = (ts.verilator_total_cycles / dt) / 1000.0
                ipc_delta_pct = 100.0 * (o_rtl.ipc_per_core - o_ana.ipc_per_core) / max(1e-6, o_ana.ipc_per_core)
                clk_en_duty = 100.0 * tel.rtl_codec_arb_cycles / max(1, tel.rtl_total_cycles)

                rec = {
                    "regime_mode": regime_mode,
                    "n_way": n_way,
                    "model_id": 0,
                    "design_id": "1_U0_K2_1L",
                    "agg_ipc": round(o_rtl.agg_ipc, 4),
                    "ipc_per_core": round(o_rtl.ipc_per_core, 4),
                    "analytical_vs_rtl_ipc_delta_pct": round(ipc_delta_pct, 2),
                    "avg_read_lat_ns": round(o_rtl.avg_read_lat_ns, 2),
                    "p50_read_lat_ns": round(o_rtl.p50_read_lat_ns, 2),
                    "p99_read_lat_ns": round(o_rtl.p99_read_lat_ns, 2),
                    "hbm_logical_gbs": round(o_rtl.delivered_hbm_logical_gbs, 2),
                    "hbm_phys_gbs": round(o_rtl.delivered_hbm_phys_gbs, 2),
                    "dbc_hit_rate_pct": round(o_rtl.dbc_hit_rate_pct, 2),
                    "rtl_txns": int(tel.rtl_txns),
                    "rtl_reads": int(tel.rtl_reads),
                    "rtl_writes": int(tel.rtl_writes),
                    "sub0_txns": int(ts.sub0_txns),
                    "sub1_txns": int(ts.sub1_txns),
                    "rtl_mtc_hit_pct": round(100.0 * tel.rtl_mtc_hits / max(1, tot_mtc), 2),
                    "rtl_mtc_hits": int(tel.rtl_mtc_hits),
                    "rtl_mtc_misses": int(tel.rtl_mtc_misses),
                    "rtl_inplace_same_class": int(tel.rtl_inplace_same_class),
                    "rtl_cross_class_reuse": int(tel.rtl_cross_class_reuse),
                    "rtl_passthrough_txns": int(tel.rtl_passthrough_txns),
                    "avg_rtl_cycles_per_txn": round(tel.rtl_total_cycles / max(1, tel.rtl_txns), 2),
                    "avg_codec_clk_en_cycles": round(tel.rtl_codec_arb_cycles / max(1, tel.rtl_txns), 2),
                    "codec_clk_en_active_pct": round(clk_en_duty, 2),
                    "rtl_dram_bursts": int(tel.rtl_dram_bursts),
                    "verilator_total_cycles": int(ts.verilator_total_cycles),
                    "wall_s": round(dt, 3),
                    "closed_loop_verilator_kcps": round(kcps, 1),
                }
                if is_pt:
                    assert tel.rtl_codec_arb_cycles == 0, f"Pass-Through codec_clk_en MUST be 0! Got {tel.rtl_codec_arb_cycles}"
                if n_way == 2:
                    assert ts.sub0_txns > 0 and ts.sub1_txns > 0, f"Regime 2 N=2 must exercise both sub0 & sub1! got {ts.sub0_txns}/{ts.sub1_txns}"
                mode_entry["regimes"][reg_label] = rec

            report["stage1_closed_loop_cpu"][wl]["modes"][mode_name] = mode_entry
            r1 = mode_entry["regimes"]["regime1_n1"]
            r2 = mode_entry["regimes"]["regime2_n2"]
            print(
                f"  [{wl:17s} | {mode_name:18s}] "
                f"R1: IPC={r1['ipc_per_core']:.3f} ({r1['analytical_vs_rtl_ipc_delta_pct']:+5.1f}% vs ana) Lat={r1['avg_read_lat_ns']:5.1f}ns "
                f"txns={r1['rtl_txns']:5d} MTC={r1['rtl_mtc_hit_pct']:5.1f}% inp={r1['rtl_inplace_same_class']:4d} clk={r1['avg_codec_clk_en_cycles']:5.1f}c | "
                f"R2(N=2): IPC={r2['ipc_per_core']:.3f} sub0/1={r2['sub0_txns']}/{r2['sub1_txns']} ({r2['closed_loop_verilator_kcps']:.0f} Kcyc/s)",
                flush=True,
            )

    # Also run multi-codec sensitivity (#1 U0, #5a D1, #5c D2) on gapbs_bfs & columnar_duckdb (4KB Regime 1 & Regime 2)
    for wl in (() if cli.stage2_only else ("gapbs_bfs", "columnar_duckdb")):
        addrs, is_wr, ic = val_npz[f"{wl}__addr"], val_npz[f"{wl}__is_wr"], val_npz[f"{wl}__ic"]
        all_a, all_w, all_b = build_core_slices(addrs, is_wr, ic, n_cores=8, seg_len=10000)
        beats_pool = bfs_beats_256b if wl == "gapbs_bfs" else duck_beats_256b
        report["stage1_codec_sensitivity"][wl] = {}
        for mid, mkey, mdist in [(0, "1_U0_K2_1L", "U0_K2_1L"), (1, "5a_D1_K2_2L", "D1_K2_2L_6KB"), (2, "5c_D2_1L_HFV3", "D2_Dense_1L_HFV3")]:
            raw4k = dists[f"{mdist}__{wl}__4kb"]
            b4k = np.sort(np.where((np.minimum(raw4k, 4096) + 35) // 32 > 126, 128, (np.minimum(raw4k, 4096) + 35) // 32)).astype(np.uint16)
            o_rtl, tel, ts = CpuCxlSimOutput(), CosimRtlTelemetry(), CosimStage2TraceStats()
            rc = cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim_ex(
                all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                8, 10000, 80000, 3.0, 512, 4, 32, 12, 0, 1,
                4096, 128, 0, 0, 0, 0.0, 2.5, 118.0, 2.0, 64, -1.0,
                b4k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(b4k),
                0.0, 120.0, 0.0, 76.7, 0.0, 1, 64.0, 300.0, 0.0, 42,
                str(V54_SO).encode(), CTRL_CLK_GHZ, mid, 2, 2,
                beats_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(beats_pool),
                b"", b"", 0, 0, 0, 0,
                ctypes.byref(o_rtl), ctypes.byref(tel), ctypes.byref(ts),
            )
            assert rc == 0
            report["stage1_codec_sensitivity"][wl][mkey] = {
                "model_id": mid, "regime_mode": 2, "n_way": 2,
                "ipc_per_core": round(o_rtl.ipc_per_core, 4),
                "avg_read_lat_ns": round(o_rtl.avg_read_lat_ns, 2),
                "avg_rtl_cycles_per_txn": round(tel.rtl_total_cycles / max(1, tel.rtl_txns), 2),
                "rtl_dram_bursts": int(tel.rtl_dram_bursts),
                "rtl_txns": int(tel.rtl_txns),
                "sub0_txns": int(ts.sub0_txns), "sub1_txns": int(ts.sub1_txns),
            }

    # Also verify hbm3e_cycle_sim.cpp Stage-1 Verilator hook on gapbs_bfs & columnar_duckdb
    for wl in (() if cli.stage2_only else ("gapbs_bfs", "columnar_duckdb")):
        addrs, is_wr = val_npz[f"{wl}__addr"], val_npz[f"{wl}__is_wr"]
        raw4k = dists[f"U0_K2_1L__{wl}__4kb"]
        b4k = np.sort(np.where((np.minimum(raw4k, 4096) + 35) // 32 > 126, 128, (np.minimum(raw4k, 4096) + 35) // 32)).astype(np.uint16)
        raw_ev = np.sort(np.minimum(raw4k, 4096)).astype(np.uint16)
        n_ev = 4000
        blk_ids = (addrs[:n_ev] >> 12).astype(np.uint64)
        wr_ev = is_wr[:n_ev].astype(np.uint8)
        cz_ev = np.zeros(n_ev, dtype=np.uint8)
        arr_ev = np.arange(n_ev, dtype=np.float64) * 16.0
        ho_base, ho_empty, ho_rtl, htel = CycleSimOutput(), CycleSimOutput(), CycleSimOutput(), CosimRtlTelemetry()
        h_args = [
            blk_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wr_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cz_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            arr_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_ev, 1, 0, 0, 0, 0, 0.0, 1, CTRL_CLK_GHZ, 64, 1500.0, 210.0, 64.0, 2.0,
            b4k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            raw_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(b4k),
            0.5, 0.02, 0.50, 42,
        ]
        hbm_lib.run_cycle_accurate_sim(*h_args, ctypes.byref(ho_base))
        assert hbm_lib.run_cycle_accurate_sim_rtl_cosim(*h_args, b"", ctypes.byref(ho_empty), ctypes.byref(htel)) == 0
        assert ho_base.rd_lat_par_mean_ns == ho_empty.rd_lat_par_mean_ns
        assert hbm_lib.run_cycle_accurate_sim_rtl_cosim(*h_args, str(V54_SO).encode(), ctypes.byref(ho_rtl), ctypes.byref(htel)) == 0
        report["stage1_hbm3e_cycle_sim"][wl] = {
            "invariance_bit_exact": True,
            "rtl_rd_lat_mean_ns": round(ho_rtl.rd_lat_par_mean_ns, 2),
            "rtl_delivered_gbs": round(ho_rtl.delivered_logical_gbs, 2),
            "rtl_txns": int(htel.rtl_txns),
            "rtl_mtc_hit_pct": round(100.0 * htel.rtl_mtc_hits / max(1, htel.rtl_mtc_hits + htel.rtl_mtc_misses), 2),
            "avg_rtl_cycles_per_txn": round(htel.rtl_total_cycles / max(1, htel.rtl_txns), 2),
        }

    # =========================================================================
    # [2/3] ARCH-DRIVEN Stage-2 Real-CPU $readmemh Windows (1,200-2,000 cycles)
    #       Recorded LIVE during closed-loop SimpleO3 CPU execution on real
    #       traces_large/{gapbs_bfs,columnar_duckdb}.llctrc records + 256b beats!
    # =========================================================================
    print("\n=== [2/3] Recording ARCH-DRIVEN Stage-2 Real-CPU $readmemh Windows (Live SimpleO3 <-> Verilator 5.055) ===", flush=True)
    ARCH_STAGE2_ROOT.mkdir(parents=True, exist_ok=True)

    # Extract real traces_large records (addr, is_wr, ic, real 256-bit data beats) from cpu_large_samples.npz
    large_bfs_a = large_npz["gapbs_bfs__addr"].astype(np.uint64)
    large_bfs_w = (large_npz["gapbs_bfs__flags"] & 1).astype(np.uint8)
    large_bfs_ic = large_npz["gapbs_bfs__ic"].astype(np.uint64)
    large_db_a = large_npz["columnar_duckdb__addr"].astype(np.uint64)
    large_db_w = (large_npz["columnar_duckdb__flags"] & 1).astype(np.uint8)
    large_db_ic = large_npz["columnar_duckdb__ic"].astype(np.uint64)

    bfs_b512 = np.sort(np.where((np.minimum(dists["U0_K2_1L__gapbs_bfs__512b"], 512) + 35) // 32 > 15, 16, (np.minimum(dists["U0_K2_1L__gapbs_bfs__512b"], 512) + 35) // 32)).astype(np.uint16)
    db_b4k = np.sort(np.where((np.minimum(dists["U0_K2_1L__columnar_duckdb__4kb"], 4096) + 35) // 32 > 126, 128, (np.minimum(dists["U0_K2_1L__columnar_duckdb__4kb"], 4096) + 35) // 32)).astype(np.uint16)

    # 3 mandatory arch-driven CPU windows (1,200-2,000 cycles each!)
    # Offsets chosen directly from active read+write+overwrite regions of real traces_large/*.llctrc!
    arch_specs = [
        (
            "cpu_gapbs_bfs",
            "Arch-driven SimpleO3 CPU GAPBS-BFS 512B (real traces_large ROB/MSHR idle bubbles, MTC misses/hits, zsmalloc overwrites, real 256b BFS payloads)",
            large_bfs_a, large_bfs_w, large_bfs_ic, bfs_beats_256b, bfs_b512,
            512, 0, 0, 1450, 0, 6, 4, 3700,
            "legion-wsl:/home/matt/arch_sim/traces_large/gapbs_bfs.llctrc",
        ),
        (
            "cpu_duckdb",
            "Arch-driven SimpleO3 CPU DuckDB mixed 4KB scan + 512B index (real traces_large ROB/MSHR bubbles, dynamic 4KB<->512B mode transitions, zsmalloc same/cross-class reuse, real 256b DuckDB payloads)",
            large_db_a, large_db_w, large_db_ic, duck_beats_256b, db_b4k,
            4096, 0, 1, 1600, 1, 4, 2, 5200,
            "legion-wsl:/home/matt/arch_sim/traces_large/columnar_duckdb.llctrc",
        ),
        (
            "cpu_mode00_pt",
            "Arch-driven SimpleO3 CPU Consumer Pass-Through mode=2'b00 + dynamic PT->512B->PT mode transition + cfg_passthrough_all=1 CSR kill-switch (codec_clk_en==0 in PT, real 256b CPU payloads)",
            large_bfs_a, large_bfs_w, large_bfs_ic, mix_beats_256b, np.array([2], dtype=np.uint16),
            64, 1, 2, 1300, 2, 2, 2, 3700,
            "legion-wsl:/home/matt/arch_sim/traces_large/{gapbs_bfs,columnar_duckdb}.llctrc",
        ),
    ]

    for (wname, wdesc, a_src, w_src, ic_src, bpool, cdf, fg, is_pt, seed_off, tgt_cyc, mix_mode, rd_lat, wr_lat, start_off, src_str) in arch_specs:
        wdir = ARCH_STAGE2_ROOT / wname
        wdir.mkdir(parents=True, exist_ok=True)
        stim_p = wdir / "stimulus.hex"
        exp_p = wdir / "golden_expected.hex"

        # 1 real SimpleO3 OoO core -> 1 HBM3E PC bank (authentic single-PC ROB/MSHR idle bubbles + real read/write/overwrite mix!)
        all_a, all_w, all_b = build_core_slices(a_src, w_src, ic_src, n_cores=1, seg_len=2000, start_offset=start_off)
        o_rtl, tel, ts = CpuCxlSimOutput(), CosimRtlTelemetry(), CosimStage2TraceStats()
        rc = cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim_ex(
            all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            1, 2000, 40000,
            3.0, 512, 4, 32, 12, 0, 1,
            fg, 0 if is_pt else 128, 0, is_pt, 0,
            0.0, 1.2 if is_pt else 2.5, 0.0 if is_pt else (118.0 if fg == 4096 else 18.0),
            1.0, 64, -1.0,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            0.0, 120.0, 0.0, 76.7, 0.0, 1, 64.0, 300.0, 0.0, 100 + seed_off,
            str(V54_SO).encode(), CTRL_CLK_GHZ,
            0, 1, 1,
            bpool.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(bpool),
            str(stim_p).encode(), str(exp_p).encode(), tgt_cyc, mix_mode,
            rd_lat, wr_lat,
            ctypes.byref(o_rtl), ctypes.byref(tel), ctypes.byref(ts),
        )
        assert rc == 0 and ts.trace_errs == 0, f"Arch-driven capture failed for {wname}: rc={rc}, errs={ts.trace_errs}"

        # Validate exact 640b (160 hex chars) / 576b (144 hex chars) $readmemh line format
        stim_lines = [ln.strip() for ln in stim_p.read_text().splitlines() if ln.strip()]
        exp_lines = [ln.strip() for ln in exp_p.read_text().splitlines() if ln.strip()]
        assert len(stim_lines) == len(exp_lines) and 1200 <= len(stim_lines) <= 2100, (
            f"Unexpected trace length for {wname}: stim={len(stim_lines)} exp={len(exp_lines)}"
        )
        assert all(len(ln) == 160 for ln in stim_lines), f"Invalid 640b stimulus width in {wname}"
        assert all(len(ln) == 144 for ln in exp_lines), f"Invalid 576b golden width in {wname}"

        # [3/3] Post-Route 4-state GLS Verification on %50 FINAL 2.89 MB routed netlist!
        gls_res = verify_post_route_gls(stim_p, exp_p, len(stim_lines))

        meta = {
            "schema": "HBM3E_STAGE2_READMEMH v1.0",
            "window": wname,
            "arch_driven": True,
            "generator": "cpu_cxl_fullsys_sim.cpp (SimpleO3 OoO) <-> libhbm_final_rtl_cosim.so (rtl_pc_trace_open_readmemh)",
            "description": wdesc,
            "design_id": "1_U0_K2_1L",
            "model_id": 0,
            "regime_mode": 1,
            "n_way": 1,
            "comp_4k_default": 67,
            "comp_512_default": 9,
            "btt_base_burst": "0x0800000",
            "slab_base_id": 4,
            "cycles": len(stim_lines),
            "txns": int(ts.trace_txns),
            "reads": int(ts.trace_reads),
            "writes": int(ts.trace_writes),
            "idle_bubble_cycles": int(ts.trace_idle_cycles),
            "idle_bubble_pct": round(100.0 * ts.trace_idle_cycles / max(1, len(stim_lines)), 2),
            "mtc_hits": int(ts.trace_mtc_hits),
            "mtc_misses": int(ts.trace_mtc_misses),
            "zsmalloc_inplaces": int(ts.trace_inplace),
            "zsmalloc_cross_class": int(ts.trace_cross_class),
            "passthrough_txns": int(ts.trace_pt_txns),
            "mode_transitions": int(ts.trace_mode_transitions),
            "codec_clk_en_cycles": int(ts.trace_codec_clk_en_cycles),
            "codec_clk_en_duty_pct": round(100.0 * ts.trace_codec_clk_en_cycles / max(1, len(stim_lines)), 2),
            "stage1_errs": int(ts.trace_errs),
            "live_cpu_ipc_per_core": round(o_rtl.ipc_per_core, 4),
            "real_cpu_source_trace": src_str,
            "real_256b_source_sha256_64kb": hashlib.sha256(bpool[:2048].tobytes()).hexdigest(),
            "stimulus_hex": {
                "file": str(stim_p),
                "width_bits": 640,
                "hex_chars_per_line": 160,
                "lines": len(stim_lines),
                "sha256": hashlib.sha256(stim_p.read_bytes()).hexdigest(),
            },
            "golden_expected_hex": {
                "file": str(exp_p),
                "width_bits": 576,
                "hex_chars_per_line": 144,
                "lines": len(exp_lines),
                "sha256": hashlib.sha256(exp_p.read_bytes()).hexdigest(),
            },
            "post_route_gls_replay": gls_res,
        }
        (wdir / "meta.json").write_text(json.dumps(meta, indent=2))
        report["stage2_arch_driven_traces"][wname] = meta
        print(
            f"  [ARCH-STAGE2 {wname:15s}] {len(stim_lines):4d} cyc | txns={ts.trace_txns:2d} (R={ts.trace_reads}/W={ts.trace_writes}) "
            f"idle={ts.trace_idle_cycles:4d}c ({meta['idle_bubble_pct']:4.1f}%) MTC={ts.trace_mtc_hits}/{ts.trace_mtc_misses} "
            f"inp={ts.trace_inplace} xcls={ts.trace_cross_class} PT={ts.trace_pt_txns} trans={ts.trace_mode_transitions} "
            f"clk_en={meta['codec_clk_en_duty_pct']:4.1f}% | POST-ROUTE GLS: PASS (0 ctrl / 0 data / 0 xprop in {gls_res['wall_s']}s)",
            flush=True,
        )

    report["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    check_no_nan_inf(report)
    STAGE1_JSON.parent.mkdir(parents=True, exist_ok=True)
    STAGE1_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n=== ALL STAGE-1 + ARCH-DRIVEN STAGE-2 + POST-ROUTE GLS PASSED (0 NaNs/Infs) in {report['total_wall_s']}s -> {STAGE1_JSON} ===")


if __name__ == "__main__":
    main()
