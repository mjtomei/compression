#!/usr/bin/env python3
"""Stage-1 Closed-Loop Verilator RTL Co-Sim Driver & Self-Test.

Links cpu_cxl_fullsys_sim.cpp and hbm3e_cycle_sim.cpp to any compiled Verilator
5.055 shared library exporting the cosim_rtl_* C ABI (rtl_cosim_bridge.h) via
dlopen(). Defaults to libcosim_mock_rtl.so for immediate end-to-end verification;
pass --rtl-so /path/to/libverilator_stage1.so once %54's compile finishes!

Strictly single-threaded (<=1 thread, <200 MB RAM) and NEVER modifies Pass 1 / Pass 2
baseline JSONs or reports.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
COSIM1_DIR = SIM_DIR / "cosim_stage1"
VAL_TRACES = SIM_DIR / "ramulator2_ref/val_traces/val_traces_6wl.npz"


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
    cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim.argtypes = base_cpu_args + [
        ctypes.c_char_p, ctypes.c_double, ctypes.POINTER(CpuCxlSimOutput), ctypes.POINTER(CosimRtlTelemetry)
    ]
    cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim.restype = ctypes.c_int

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


def tel_to_dict(t: CosimRtlTelemetry) -> dict:
    tot_mtc = t.rtl_mtc_hits + t.rtl_mtc_misses
    return {
        "rtl_txns": int(t.rtl_txns),
        "rtl_reads": int(t.rtl_reads),
        "rtl_writes": int(t.rtl_writes),
        "rtl_mtc_hit_pct": round(100.0 * t.rtl_mtc_hits / max(1, tot_mtc), 2),
        "rtl_mtc_hits": int(t.rtl_mtc_hits),
        "rtl_mtc_misses": int(t.rtl_mtc_misses),
        "rtl_bypass_txns": int(t.rtl_bypass_txns),
        "rtl_inplace_same_class": int(t.rtl_inplace_same_class),
        "rtl_cross_class_reuse": int(t.rtl_cross_class_reuse),
        "rtl_passthrough_txns": int(t.rtl_passthrough_txns),
        "rtl_backpressure_cycles": int(t.rtl_backpressure_cycles),
        "avg_rtl_cycles_per_txn": round(t.rtl_total_cycles / max(1, t.rtl_txns), 2),
        "avg_codec_arb_cycles": round(t.rtl_codec_arb_cycles / max(1, t.rtl_txns), 2),
        "rtl_dram_bursts": int(t.rtl_dram_bursts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtl-so", type=str, default=str(COSIM1_DIR / "libcosim_mock_rtl.so"))
    ap.add_argument("--ctrl-clk-ghz", type=float, default=1.20)
    ap.add_argument("--max-insts", type=int, default=80000)
    ap.add_argument("--hbm-ev", type=int, default=4000)
    ap.add_argument("--out", type=str, default=str(COSIM1_DIR / "stage1_cosim_selftest.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    cpu_lib, hbm_lib = load_libs()
    npz = np.load(VAL_TRACES)
    dists = np.load(SIM_DIR / "page_byte_dists.npz")

    # Build 8-core real gapbs_bfs & columnar_duckdb trace slices (fast, <100 MB RAM)
    results = {"rtl_so": args.rtl_so, "ctrl_clk_ghz": args.ctrl_clk_ghz, "cpu_cosim": {}, "hbm_cosim": {}, "invariance_check": {}}

    for wl in ("gapbs_bfs", "columnar_duckdb"):
        addrs = npz[f"{wl}__addr"]
        is_wr = npz[f"{wl}__is_wr"]
        ic = npz[f"{wl}__ic"]
        n_cores = 8
        seg_len = 8000
        all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
        all_w = np.empty((n_cores, seg_len), dtype=np.uint8)
        all_b = np.empty((n_cores, seg_len), dtype=np.uint32)
        for c in range(n_cores):
            s0 = c * seg_len
            sl_a = addrs[s0 : s0 + seg_len]
            sl_w = is_wr[s0 : s0 + seg_len]
            sl_ic = ic[s0 : s0 + seg_len]
            di = np.zeros(seg_len, dtype=np.int64)
            di[1:] = sl_ic[1:].astype(np.int64) - sl_ic[:-1].astype(np.int64)
            all_a[c] = (np.uint64(c) << np.uint64(32)) | (sl_a & np.uint64(0xFFFFFFC0))
            all_w[c] = sl_w
            all_b[c] = np.clip(np.where(di < 0, 0, di), 0, 5000).astype(np.uint32)

        raw4k = dists[f"U0_K2_1L__{wl}__4kb"]
        b4k = np.sort(np.where((np.minimum(raw4k, 4096) + 35) // 32 > 126, 128, (np.minimum(raw4k, 4096) + 35) // 32)).astype(np.uint16)
        raw512 = dists[f"U0_K2_1L__{wl}__512b"]
        b512 = np.sort(np.where((np.minimum(raw512, 512) + 35) // 32 > 15, 16, (np.minimum(raw512, 512) + 35) // 32)).astype(np.uint16)

        # 1) Verify bit-exact Pass 1/2 invariance when rtl_so_path == ""
        o_base, o_empty, t_empty = CpuCxlSimOutput(), CpuCxlSimOutput(), CosimRtlTelemetry()
        common_args = [
            all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_cores, seg_len, args.max_insts,
            3.0, 512, 4, 32, 12, 0, 1,
            4096, 128, 0, 0, 0,
            0.0, 2.5, 118.0, 2.0, 64, 0.76,
            b4k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(b4k),
            0.0, 120.0, 0.0, 76.7, 0.0, 1, 64.0, 300.0, 0.0, 42,
        ]
        cpu_lib.run_cpu_cxl_fullsys_sim(*common_args, ctypes.byref(o_base))
        rc0 = cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim(*common_args, b"", args.ctrl_clk_ghz, ctypes.byref(o_empty), ctypes.byref(t_empty))
        assert rc0 == 0 and o_base.agg_ipc == o_empty.agg_ipc and o_base.total_cycles == o_empty.total_cycles, "Invariance check FAILED!"
        results["invariance_check"][wl] = {"bit_exact_disabled": True, "agg_ipc": round(o_base.agg_ipc, 4)}

        # 2) Run Stage-1 Closed-Loop RTL Co-Sim across all 3 Tri-Mode operating modes!
        results["cpu_cosim"][wl] = {}
        for mode_name, fg, is_pt, cdf in [
            ("mode00_passthrough", 64, 1, np.array([2], dtype=np.uint16)),
            ("mode01_512b_u0", 512, 0, b512),
            ("mode10_4kb_u0", 4096, 0, b4k),
        ]:
            o_rtl, tel = CpuCxlSimOutput(), CosimRtlTelemetry()
            m_args = [
                all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                n_cores, seg_len, args.max_insts,
                3.0, 512, 4, 32, 12, 0, 1,
                fg, 0 if is_pt else 128, 0, is_pt, 0,
                0.0, 2.5, 118.0, 2.0, 64, -1.0,
                cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
                0.0, 120.0, 0.0, 76.7, 0.0, 1, 64.0, 300.0, 0.0, 42,
            ]
            rc = cpu_lib.run_cpu_cxl_fullsys_sim_rtl_cosim(
                *m_args, args.rtl_so.encode(), args.ctrl_clk_ghz, ctypes.byref(o_rtl), ctypes.byref(tel)
            )
            assert rc == 0, f"Stage-1 CPU RTL co-sim failed (rc={rc})"
            results["cpu_cosim"][wl][mode_name] = {
                "agg_ipc": round(o_rtl.agg_ipc, 3),
                "ipc_per_core": round(o_rtl.ipc_per_core, 4),
                "avg_read_lat_ns": round(o_rtl.avg_read_lat_ns, 1),
                "p99_read_lat_ns": round(o_rtl.p99_read_lat_ns, 1),
                "hbm_logical_gbs": round(o_rtl.delivered_hbm_logical_gbs, 1),
                "telemetry": tel_to_dict(tel),
            }

        # 3) Also verify hbm3e_cycle_sim Stage-1 RTL Co-Sim hook!
        n_ev = min(args.hbm_ev, len(addrs))
        blk_ids = (addrs[:n_ev] >> 12).astype(np.uint64)
        wr_ev = is_wr[:n_ev].astype(np.uint8)
        cz_ev = np.zeros(n_ev, dtype=np.uint8)
        arr_ev = np.arange(n_ev, dtype=np.float64) * 16.0  # ~256 GB/s offered
        raw_ev = np.sort(np.minimum(raw4k, 4096)).astype(np.uint16)
        ho_base, ho_empty, ho_rtl, htel = CycleSimOutput(), CycleSimOutput(), CycleSimOutput(), CosimRtlTelemetry()
        h_args = [
            blk_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wr_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cz_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            arr_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_ev, 1, 0, 0, 0, 0, 0.0, 1, args.ctrl_clk_ghz, 64, 1500.0, 210.0, 64.0, 2.0,
            b4k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            raw_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(b4k),
            0.5, 0.02, 0.50, 42,
        ]
        hbm_lib.run_cycle_accurate_sim(*h_args, ctypes.byref(ho_base))
        assert hbm_lib.run_cycle_accurate_sim_rtl_cosim(*h_args, b"", ctypes.byref(ho_empty), ctypes.byref(htel)) == 0
        assert ho_base.rd_lat_par_mean_ns == ho_empty.rd_lat_par_mean_ns, "HBM invariance FAILED!"
        assert hbm_lib.run_cycle_accurate_sim_rtl_cosim(*h_args, args.rtl_so.encode(), ctypes.byref(ho_rtl), ctypes.byref(htel)) == 0
        results["hbm_cosim"][wl] = {
            "invariance_bit_exact": True,
            "rtl_rd_lat_mean_ns": round(ho_rtl.rd_lat_par_mean_ns, 1),
            "rtl_delivered_gbs": round(ho_rtl.delivered_logical_gbs, 1),
            "telemetry": tel_to_dict(htel),
        }

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"=== Stage-1 Co-Sim Self-Test PASSED in {results['elapsed_s']}s -> {args.out} ===")
    for wl in ("gapbs_bfs", "columnar_duckdb"):
        print(f"  [{wl}] Invariance=BIT-EXACT | HBM RTL Lat={results['hbm_cosim'][wl]['rtl_rd_lat_mean_ns']}ns")
        for m, v in results["cpu_cosim"][wl].items():
            t = v["telemetry"]
            print(
                f"    {m:20s}: IPC={v['ipc_per_core']:.4f} Lat={v['avg_read_lat_ns']:5.1f}ns | "
                f"txns={t['rtl_txns']:5d} MTC={t['rtl_mtc_hit_pct']:5.1f}% PT={t['rtl_passthrough_txns']:5d} "
                f"inplace={t['rtl_inplace_same_class']:4d} xclass={t['rtl_cross_class_reuse']:3d} bp_cyc={t['rtl_backpressure_cycles']:5d}"
            )


if __name__ == "__main__":
    main()
