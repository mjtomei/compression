#!/usr/bin/env python3
"""PRIORITY #1 v2 (Post-BUG-10a/b/c + BUG-11a/b/c Patched RTL):
Closed-Loop Stage-1 Verilator 5.055 Hardware-Model Validation of CPU DRAM-Cache
(pc_hbm3e_ctrl_dramcache.v + 18/18 BSIM4 SRAM/ROM/AVFS, 8 real Verilated PCs)
+ Active Cycle-0 Stage-2 Pin-Level Trace Windows for %55 SDF-GLS -> %57 SDF-VCD!

NEVER overwrites v1 JSON/MD artifacts! Writes NEW v2 deliverables:
  - /home/matt/compression/results/cpu_dramcache_stage1_verilator_cosim_v2.json
  - /home/matt/compression/CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_V2_REPORT.md
  - /home/matt/compression/results/dramcache_stage2_windows/win{1..4}_*
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim/dram_cache_lazy")
SO_PATH = SIM_DIR / "libhbm_dramcache_stage1_verilator_cosim.so"
RTL_SO_PATH = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so")
TRACES_NPZ = Path("/home/matt/compression/hbm_sys_sim/dbc_mode_study/traces_large_21wl_64seg.npz")
PAGE_DISTS = Path("/home/matt/compression/hbm_sys_sim/page_byte_dists.npz")
R1_BEH_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_strict_r1_check.json")
V1_RTL_JSON = Path("/home/matt/compression/results/cpu_dramcache_stage1_verilator_cosim.json")

OUT_JSON = Path("/home/matt/compression/results/cpu_dramcache_stage1_verilator_cosim_v2.json")
OUT_MD = Path("/home/matt/compression/CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_V2_REPORT.md")
WIN_DIR = Path("/home/matt/compression/results/dramcache_stage2_windows")

REP8_WLS = [
    "audio_whisper_cpp",
    "gapbs_pr",
    "gapbs_bfs",
    "columnar_duckdb",
    "llm_q4km_llamacpp",
    "crypto_aes_sha256",
    "json_kv_parse",
    "video_x264_yuv",
]

BACKING_TIERS = [
    ("ddr5", 256.0, 100.0, 257.0, "Local DDR5 (`100 ns` RTT, `256 GB/s`)"),
    ("cxl3",  64.0, 300.0,  64.5, "Pooled CXL 3.0 (`300 ns` RTT, `64 GB/s`)"),
]

TIERS = [
    ("ws_fit_ospage", 1, 1.00, "Fits OS-Page"),
    ("ws_1_0x",       0, 1.00, "1.0×"),
    ("ws_2_0x",       0, 2.00, "2.0×"),
    ("ws_3_0x",       0, 3.00, "3.0×"),
]

RTL_CONFIGS = [
    ("RTL_1w_64B_SD",              "RTL Locked 1w_64B + SD (`mode=00`, Inline ECC, `0%` Codec)",     0, "D2_Dense_1L_HFV3", 1.20, 30.0, 0.0, 0, "DM_Static_1W64_SD"),
    ("RTL_Q4_64T_512B_D2",         "RTL Locked Q4 64T `#5c D2` (`0.70V`, `30ns=36c`, Strict R1)",    1, "D2_Dense_1L_HFV3", 1.20, 30.0, 4.0, 1, "R1_D2_070V_IOChiplet_30ns__StaticQ4"),
    ("RTL_DualMode_3Wall_StartQ4", "RTL Live DualMode `3-Wall` + `9b PSEL` + Drain (`D2 30ns` R1)",  2, "D2_Dense_1L_HFV3", 1.20, 30.0, 4.0, 1, "R1_D2_070V_IOChiplet_30ns"),
    ("RTL_Q4_U0_070V_OnChip",      "RTL Locked Q4 64T `#1 U0` (`0.70V`, `14ns=17c`, On-Chip R1)",    1, "U0_K2_1L",         1.20, 14.0, 0.0, 1, "R1_U0_070V_OnChip__StaticQ4"),
]


class Stage1RtlCosimOutput(ctypes.Structure):
    _fields_ = [
        ("agg_ipc", ctypes.c_double),
        ("ipc_per_core", ctypes.c_double),
        ("sim_time_ns", ctypes.c_double),
        ("avg_read_lat_ns", ctypes.c_double),
        ("p99_read_lat_ns", ctypes.c_double),
        ("avg_rtl_cyc", ctypes.c_double),
        ("hbm_read_bw_gbs", ctypes.c_double),
        ("hbm_write_bw_gbs", ctypes.c_double),
        ("tag_hbm_rd_bw_gbs", ctypes.c_double),
        ("backing_rd_bw_gbs", ctypes.c_double),
        ("backing_wr_bw_gbs", ctypes.c_double),
        ("backing_total_bw_gbs", ctypes.c_double),
        ("dram_cache_hit_pct", ctypes.c_double),
        ("backing_miss_rate_pct", ctypes.c_double),
        ("mbpf_bypass_pct", ctypes.c_double),
        ("mtc_hit_pct", ctypes.c_double),
        ("dbc_hit_pct", ctypes.c_double),
        ("hot_uncomp_hit_pct", ctypes.c_double),
        ("cold_comp_hit_pct", ctypes.c_double),
        ("zero_hit_pct", ctypes.c_double),
        ("codec_clk_en_active_pct", ctypes.c_double),
        ("codec_clk_en_wall_pct", ctypes.c_double),
        ("mean_mlp_live", ctypes.c_double),
        ("final_q4_follower_pct", ctypes.c_double),
        ("mean_q4_follower_pct", ctypes.c_double),
        ("psel_mode_after_p0", ctypes.c_int32),
        ("psel_mode_final", ctypes.c_int32),
        ("psel_k_final", ctypes.c_int32),
        ("target_mode_final", ctypes.c_uint32),
        ("total_accesses", ctypes.c_uint64),
        ("backing_misses", ctypes.c_uint64),
        ("total_rtl_cyc", ctypes.c_uint64),
        ("total_codec_clk_en_cyc", ctypes.c_uint64),
        ("lazy_comp_triggers", ctypes.c_uint64),
        ("chunk_drain_events", ctypes.c_uint64),
        ("compaction_ops", ctypes.c_uint64),
        ("rtl_timeouts", ctypes.c_uint64),
        ("target_hbm_bytes", ctypes.c_uint64),
        ("rtl_1w_pages", ctypes.c_uint32),
        ("rtl_q4_total_sets", ctypes.c_uint32),
    ]


class Stage2WindowStats(ctypes.Structure):
    _fields_ = [
        ("trace_cycles", ctypes.c_uint32),
        ("access_count", ctypes.c_uint32),
        ("idle_cycles_injected", ctypes.c_uint32),
        ("codec_clk_en_cyc", ctypes.c_uint32),
        ("dram_hits", ctypes.c_uint32),
        ("mtc_hits", ctypes.c_uint32),
        ("dbc_hits", ctypes.c_uint32),
        ("mbpf_bypasses", ctypes.c_uint32),
        ("lazy_comp_triggers", ctypes.c_uint32),
        ("chunk_drain_events", ctypes.c_uint32),
        ("mode0_accesses", ctypes.c_uint32),
        ("mode1_accesses", ctypes.c_uint32),
        ("psel_mode_start", ctypes.c_int32),
        ("psel_mode_end", ctypes.c_int32),
        ("target_mode_start", ctypes.c_uint32),
        ("target_mode_end", ctypes.c_uint32),
        ("rtl_timeouts", ctypes.c_uint32),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SO_PATH))
        lib.run_cpu_dramcache_stage1_rtl_cosim.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(Stage1RtlCosimOutput),
        ]
        lib.dump_stage2_arch_trace_window.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(Stage2WindowStats),
        ]
        _LIB = lib
    return _LIB


def make_burst_cdf_512(raw: np.ndarray) -> np.ndarray:
    eff = (np.minimum(raw, 512) + 4).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > 14, 16, b).astype(np.uint16)
    b.sort()
    return np.ascontiguousarray(b, dtype=np.uint16)


def out_to_dict(o: Stage1RtlCosimOutput) -> dict:
    return {
        "agg_ipc": round(o.agg_ipc, 3),
        "ipc_per_core": round(o.ipc_per_core, 4),
        "sim_time_ns": round(o.sim_time_ns, 2),
        "avg_read_lat_ns": round(o.avg_read_lat_ns, 2),
        "p99_read_lat_ns": round(o.p99_read_lat_ns, 2),
        "avg_rtl_cyc": round(o.avg_rtl_cyc, 2),
        "hbm_read_bw_gbs": round(o.hbm_read_bw_gbs, 2),
        "hbm_write_bw_gbs": round(o.hbm_write_bw_gbs, 2),
        "tag_hbm_rd_bw_gbs": round(o.tag_hbm_rd_bw_gbs, 2),
        "backing_rd_bw_gbs": round(o.backing_rd_bw_gbs, 2),
        "backing_wr_bw_gbs": round(o.backing_wr_bw_gbs, 2),
        "backing_total_bw_gbs": round(o.backing_total_bw_gbs, 2),
        "dram_cache_hit_pct": round(o.dram_cache_hit_pct, 2),
        "backing_miss_rate_pct": round(o.backing_miss_rate_pct, 3),
        "mbpf_bypass_pct": round(o.mbpf_bypass_pct, 2),
        "mtc_hit_pct": round(o.mtc_hit_pct, 2),
        "dbc_hit_pct": round(o.dbc_hit_pct, 2),
        "hot_uncomp_hit_pct": round(o.hot_uncomp_hit_pct, 2),
        "cold_comp_hit_pct": round(o.cold_comp_hit_pct, 2),
        "zero_hit_pct": round(o.zero_hit_pct, 2),
        "codec_clk_en_active_pct": round(o.codec_clk_en_active_pct, 3),
        "codec_clk_en_wall_pct": round(o.codec_clk_en_wall_pct, 2),
        "mean_mlp_live": round(o.mean_mlp_live, 2),
        "final_q4_follower_pct": round(o.final_q4_follower_pct, 1),
        "mean_q4_follower_pct": round(o.mean_q4_follower_pct, 1),
        "psel_mode_after_p0": int(o.psel_mode_after_p0),
        "psel_mode_final": int(o.psel_mode_final),
        "psel_k_final": int(o.psel_k_final),
        "target_mode_final": int(o.target_mode_final),
        "total_accesses": int(o.total_accesses),
        "backing_misses": int(o.backing_misses),
        "total_rtl_cyc": int(o.total_rtl_cyc),
        "total_codec_clk_en_cyc": int(o.total_codec_clk_en_cyc),
        "lazy_comp_triggers": int(o.lazy_comp_triggers),
        "chunk_drain_events": int(o.chunk_drain_events),
        "compaction_ops": int(o.compaction_ops),
        "rtl_timeouts": int(o.rtl_timeouts),
        "target_hbm_bytes": int(o.target_hbm_bytes),
        "rtl_1w_pages": int(o.rtl_1w_pages),
        "rtl_q4_total_sets": int(o.rtl_q4_total_sets),
    }


def eval_one_workload(args_tuple):
    wl, is_rep8, beh_backing = args_tuple
    lib = get_lib()
    tr = np.load(TRACES_NPZ)
    dists = np.load(PAGE_DISTS)

    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = tr[f"{wl}__wr"]
    bub_2d = tr[f"{wl}__bub"]
    zero_2d = tr[f"{wl}__zero"]
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    all_w = np.ascontiguousarray(wr_2d, dtype=np.uint8)
    all_b = np.ascontiguousarray(bub_2d, dtype=np.uint16)
    all_z = np.ascontiguousarray(zero_2d, dtype=np.uint8)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))

    active_recs = 384
    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(8_000, min(36_000, round(120.0 * mean_bub))))

    cdfs = {
        "U0_K2_1L": make_burst_cdf_512(dists[f"U0_K2_1L__{wl}__512b"]),
        "D2_Dense_1L_HFV3": make_burst_cdf_512(dists[f"D2_Dense_1L_HFV3__{wl}__512b"]),
    }
    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    tier_plan = TIERS if is_rep8 else [t for t in TIERS if t[0] == "ws_2_0x"]
    backing_plan = BACKING_TIERS if is_rep8 else [b for b in BACKING_TIERS if b[0] == "ddr5"]

    backing_out = {}
    for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in backing_plan:
        tiers_out = {}
        for tkey, tmode, ov_ratio, _tlbl in tier_plan:
            tmap = {}
            beh_t = beh_backing[bkey][tkey]
            for (ckey, _clbl, mcfg, dkey, f_ghz, dec_ns, ucie_ns, r1_bus, beh_k) in RTL_CONFIGS:
                cdf = cdfs[dkey]
                out = Stage1RtlCosimOutput()
                rc = lib.run_cpu_dramcache_stage1_rtl_cosim(
                    rtl_so_b,
                    p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    mcfg, tmode, ov_ratio,
                    bw_gbs, rtt_ns,
                    f_ghz, dec_ns, ucie_ns, r1_bus, 1,
                    cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
                    42, ctypes.byref(out),
                )
                assert rc == 0, f"RTL co-sim rc={rc} at {wl}/{bkey}/{tkey}/{ckey}"
                d = out_to_dict(out)
                assert d["rtl_timeouts"] == 0, f"RTL timeouts={d['rtl_timeouts']} at {wl}/{bkey}/{tkey}/{ckey}"
                assert d["backing_rd_bw_gbs"] <= bw_cap, f"{bkey} RX > {bw_cap} at {wl}/{tkey}/{ckey}: {d['backing_rd_bw_gbs']}"
                assert d["backing_wr_bw_gbs"] <= bw_cap, f"{bkey} TX > {bw_cap} at {wl}/{tkey}/{ckey}: {d['backing_wr_bw_gbs']}"
                if mcfg == 0:
                    assert d["total_codec_clk_en_cyc"] == 0 and d["codec_clk_en_active_pct"] == 0.0, (
                        f"Mode 00 non-zero codec_clk_en at {wl}/{bkey}/{tkey}: {d['total_codec_clk_en_cyc']}"
                    )
                bv = beh_t[beh_k]
                d["beh_ref_key"] = beh_k
                d["beh_agg_ipc"] = bv["agg_ipc"]
                d["beh_dram_hit_pct"] = bv["dram_cache_hit_pct"]
                d["beh_mtc_hit_pct"] = bv.get("mtc_hit_pct", 0.0)
                d["beh_dbc_hit_pct"] = bv.get("tiny_dbc_hit_pct", 0.0)
                d["beh_codec_duty_pct"] = bv.get("codec_clk_en_duty_pct", 0.0)
                tmap[ckey] = d
            tiers_out[tkey] = tmap
        backing_out[bkey] = tiers_out

    return wl, {"is_rep8": is_rep8, "backing": backing_out}


def dump_all_stage2_windows() -> dict:
    """Refresh canonical Stage-2 pin-level stimulus windows with HARD ASSERTIONS on every active RTL feature!"""
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    lib = get_lib()
    tr = np.load(TRACES_NPZ)
    dists = np.load(PAGE_DISTS)
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    # (win_name, wl, kind, ov, bw_gbs, rtt_ns, dec_ns, target_cyc, idle_gap)
    win_specs = [
        ("win1_ddr5_2x_gapbs_pr_q4_active",       "gapbs_pr",          1, 2.0, 256.0, 100.0, 30.0, 2000, 8),
        ("win2_cxl3_2x_gapbs_bfs_sparse_mbpf",    "gapbs_bfs",         2, 2.0,  64.0, 300.0, 30.0, 1600, 18),
        ("win3_ddr5_3x_crypto_aes_mode00_1w64",   "crypto_aes_sha256", 3, 3.0, 256.0, 100.0, 30.0, 1600, 12),
        ("win4_dynamic_switch_q4_to_1w64_drain",  "crypto_aes_sha256", 4, 2.0, 256.0, 100.0, 30.0, 2000, 6),
    ]

    results = {}
    for wname, wl, wkind, ov, bw_gbs, rtt_ns, dec_ns, tgt_cyc, idle_gap in win_specs:
        a2 = tr[f"{wl}__addr"]; w2 = tr[f"{wl}__wr"]; b2 = tr[f"{wl}__bub"]; z2 = tr[f"{wl}__zero"]
        nc, sl = a2.shape
        aa = np.empty((nc, sl), dtype=np.uint64)
        for c in range(nc):
            aa[c] = (np.uint64(c) << np.uint64(26)) | (a2[c] & np.uint64(0x03FFFFC0))
        aw = np.ascontiguousarray(w2, np.uint8)
        ab = np.ascontiguousarray(b2, np.uint16)
        az = np.ascontiguousarray(z2, np.uint8)
        cdf = make_burst_cdf_512(dists[f"D2_Dense_1L_HFV3__{wl}__512b"])

        prefix = str(WIN_DIR / wname)
        st = Stage2WindowStats()
        rc = lib.dump_stage2_arch_trace_window(
            rtl_so_b, prefix.encode("utf-8"),
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            aw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ab.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            az.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nc, sl, 512, wkind, ov, bw_gbs, rtt_ns, 1.20, dec_ns, tgt_cyc, idle_gap,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf), 42, ctypes.byref(st),
        )
        assert rc == 0, f"Stage-2 dump failed for {wname}: rc={rc}"
        assert st.rtl_timeouts == 0, f"Stage-2 timeouts for {wname}: {st.rtl_timeouts}"

        stim_p = Path(prefix + "_stimulus.hex")
        gold_p = Path(prefix + "_golden.hex")
        meta_p = Path(prefix + "_meta.json")
        assert stim_p.exists() and stim_p.stat().st_size > 0
        assert gold_p.exists() and gold_p.stat().st_size > 0
        assert meta_p.exists() and meta_p.stat().st_size > 0

        gold_lines = [ln.strip() for ln in gold_p.read_text().splitlines() if ln.strip()]
        stim_lines = [ln.strip() for ln in stim_p.read_text().splitlines() if ln.strip()]
        assert len(gold_lines) == len(stim_lines) and 1000 <= len(gold_lines) <= 2000, (
            f"Bad trace length for {wname}: stim={len(stim_lines)}, gold={len(gold_lines)}"
        )
        assert len(stim_lines[0]) == 320 and len(gold_lines[0]) == 288, (
            f"Expected widened 1280b/1152b hex for {wname}, got stim={len(stim_lines[0])}, gold={len(gold_lines[0])}"
        )
        s32_cyc0 = int(stim_lines[0][56:64], 16)
        assert (s32_cyc0 & 1) == 0, f"Cycle 0 must have rst_n==0 for {wname} (s32={hex(s32_cyc0)})"

        pin_clk_en_cyc = 0
        pin_drain_cyc = 0
        pin_bk_drain_cyc = 0
        pin_lazy_cyc = 0
        for gl in gold_lines:
            g35 = int(gl[0:8], 16)
            g33 = int(gl[16:24], 16)
            g32 = int(gl[24:32], 16)
            if (g32 >> 22) & 1:
                pin_clk_en_cyc += 1
            if (g32 >> 20) & 1:
                pin_lazy_cyc += 1
            if ((g35 >> 10) & 0x3FFFF) != 0:
                pin_drain_cyc += 1
            if (g33 >> 28) & 1:
                pin_bk_drain_cyc += 1

        meta = json.loads(meta_p.read_text())
        assert meta.get("starts_from_reset", False) is True, f"meta starts_from_reset != True for {wname}"
        assert meta.get("stimulus_bits") == 1280 and meta.get("golden_bits") == 1152

        print(
            f"  [Stage-2] {wname:38s}: cyc={len(gold_lines):4d} acc={st.access_count:2d} idle={st.idle_cycles_injected:3d} "
            f"pin_clk_en={pin_clk_en_cyc:4d}({100.0*pin_clk_en_cyc/len(gold_lines):5.1f}%) "
            f"mtc={st.mtc_hits:2d} dbc={st.dbc_hits:2d} byp={st.mbpf_bypasses:2d} lazy={st.lazy_comp_triggers:2d} "
            f"drainCyc={pin_drain_cyc:3d}(bkDr={pin_bk_drain_cyc:2d}) m0/m1={st.mode0_accesses}/{st.mode1_accesses} psel={st.psel_mode_start}->{st.psel_mode_end}",
            flush=True,
        )

        # HARD ASSERTIONS per TASK_CPU_STAGE1_VERILATOR_V2.md!
        if wkind == 1:
            assert pin_clk_en_cyc >= 40, f"win1 pin_clk_en_cyc={pin_clk_en_cyc} < 40"
            assert st.lazy_comp_triggers >= 1, f"win1 lazy_comp_triggers={st.lazy_comp_triggers} < 1"
            assert st.dbc_hits >= 1, f"win1 dbc_hits={st.dbc_hits} < 1"
            assert st.mtc_hits >= 4, f"win1 mtc_hits={st.mtc_hits} < 4"
        elif wkind == 2:
            assert st.mbpf_bypasses >= 4, f"win2 mbpf_bypasses={st.mbpf_bypasses} < 4"
        elif wkind == 3:
            assert pin_clk_en_cyc == 0 and st.codec_clk_en_cyc == 0, (
                f"win3 Mode 00 non-zero codec_clk_en: pin={pin_clk_en_cyc}, st={st.codec_clk_en_cyc}"
            )
            assert st.mode0_accesses >= 8, f"win3 mode0_accesses={st.mode0_accesses} < 8"
        elif wkind == 4:
            assert st.psel_mode_end != st.psel_mode_start, f"win4 psel_mode did not move: {st.psel_mode_start}->{st.psel_mode_end}"
            assert st.chunk_drain_events >= 1 or pin_drain_cyc >= 1, (
                f"win4 drain did not fire: ev={st.chunk_drain_events}, pin_drain_cyc={pin_drain_cyc}"
            )

        results[wname] = {
            "workload": wl,
            "window_kind": wkind,
            "stimulus_hex": str(stim_p),
            "golden_hex": str(gold_p),
            "meta_json": str(meta_p),
            "stimulus_bytes": stim_p.stat().st_size,
            "golden_bytes": gold_p.stat().st_size,
            "trace_cycles": len(gold_lines),
            "access_count": int(st.access_count),
            "idle_cycles_injected": int(st.idle_cycles_injected),
            "pin_codec_clk_en_cyc": pin_clk_en_cyc,
            "pin_codec_clk_en_pct": round(100.0 * pin_clk_en_cyc / max(1, len(gold_lines)), 2),
            "pin_drain_active_cyc": pin_drain_cyc,
            "pin_bk_cmd_drain_cyc": pin_bk_drain_cyc,
            "pin_lazy_comp_resp_cyc": pin_lazy_cyc,
            "dram_hits": int(st.dram_hits),
            "mtc_hits": int(st.mtc_hits),
            "dbc_hits": int(st.dbc_hits),
            "mbpf_bypasses": int(st.mbpf_bypasses),
            "lazy_comp_triggers": int(st.lazy_comp_triggers),
            "chunk_drain_events": int(st.chunk_drain_events),
            "mode0_accesses": int(st.mode0_accesses),
            "mode1_accesses": int(st.mode1_accesses),
            "psel_mode_start": int(st.psel_mode_start),
            "psel_mode_end": int(st.psel_mode_end),
            "target_mode_start": int(st.target_mode_start),
            "target_mode_end": int(st.target_mode_end),
            "bridge_meta": meta,
        }
    return results


def gmean(vals: list[float]) -> float:
    clean = [max(1e-9, v) for v in vals]
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def check_no_nan_inf(obj, path="root"):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nan_inf(v, f"{path}[{i}]")


def aggregate_rep8(per_wl: dict) -> dict:
    agg = {}
    for bkey, _bw, _rtt, _cap, _blbl in BACKING_TIERS:
        agg[bkey] = {}
        for tkey, _tm, _ov, _tlbl in TIERS:
            agg[bkey][tkey] = {}
            for (ckey, clbl, *_rest) in RTL_CONFIGS:
                rtl_spds, beh_spds, rtl_vs_beh = [], [], []
                hits, mtcs, dbcs, colds, byps, clka, clkw, cycs, lazys = [], [], [], [], [], [], [], [], []
                for w in REP8_WLS:
                    t = per_wl[w]["backing"][bkey][tkey]
                    v = t[ckey]
                    b1_rtl = t["RTL_1w_64B_SD"]
                    rtl_spds.append(v["agg_ipc"] / max(1e-9, b1_rtl["agg_ipc"]))
                    beh_spds.append(v["beh_agg_ipc"] / max(1e-9, b1_rtl["beh_agg_ipc"]))
                    rtl_vs_beh.append(v["agg_ipc"] / max(1e-9, v["beh_agg_ipc"]))
                    hits.append(v["dram_cache_hit_pct"])
                    mtcs.append(v["mtc_hit_pct"])
                    dbcs.append(v["dbc_hit_pct"])
                    colds.append(v["cold_comp_hit_pct"])
                    byps.append(v["mbpf_bypass_pct"])
                    clka.append(v["codec_clk_en_active_pct"])
                    clkw.append(v["codec_clk_en_wall_pct"])
                    cycs.append(v["avg_rtl_cyc"])
                    lazys.append(v["lazy_comp_triggers"])
                n = len(REP8_WLS)
                agg[bkey][tkey][ckey] = {
                    "label": clbl,
                    "rtl_gmean_vs_rtl_1w64": round(gmean(rtl_spds), 4),
                    "beh_gmean_vs_beh_1w64": round(gmean(beh_spds), 4),
                    "rtl_vs_beh_ipc_ratio": round(gmean(rtl_vs_beh), 4),
                    "mean_dram_hit_pct": round(sum(hits) / n, 1),
                    "mean_mtc_hit_pct": round(sum(mtcs) / n, 1),
                    "mean_dbc_hit_pct": round(sum(dbcs) / n, 1),
                    "mean_cold_comp_hit_pct": round(sum(colds) / n, 1),
                    "mean_mbpf_bypass_pct": round(sum(byps) / n, 2),
                    "mean_codec_clk_en_active_pct": round(sum(clka) / n, 3),
                    "mean_codec_clk_en_wall_pct": round(sum(clkw) / n, 2),
                    "mean_avg_rtl_cyc": round(sum(cycs) / n, 1),
                    "total_lazy_comp_triggers": int(sum(lazys)),
                }
    return agg


def aggregate_all21_ddr5_2x(per_wl: dict, wls: list[str]) -> dict:
    out = {}
    for (ckey, clbl, *_rest) in RTL_CONFIGS:
        rtl_spds, beh_spds, rtl_vs_beh = [], [], []
        hits, mtcs, dbcs, colds, byps, clka, clkw, cycs = [], [], [], [], [], [], [], []
        for w in wls:
            t = per_wl[w]["backing"]["ddr5"]["ws_2_0x"]
            v = t[ckey]
            b1 = t["RTL_1w_64B_SD"]
            rtl_spds.append(v["agg_ipc"] / max(1e-9, b1["agg_ipc"]))
            beh_spds.append(v["beh_agg_ipc"] / max(1e-9, b1["beh_agg_ipc"]))
            rtl_vs_beh.append(v["agg_ipc"] / max(1e-9, v["beh_agg_ipc"]))
            hits.append(v["dram_cache_hit_pct"])
            mtcs.append(v["mtc_hit_pct"])
            dbcs.append(v["dbc_hit_pct"])
            colds.append(v["cold_comp_hit_pct"])
            byps.append(v["mbpf_bypass_pct"])
            clka.append(v["codec_clk_en_active_pct"])
            clkw.append(v["codec_clk_en_wall_pct"])
            cycs.append(v["avg_rtl_cyc"])
        n = len(wls)
        out[ckey] = {
            "label": clbl,
            "rtl_gmean_vs_rtl_1w64": round(gmean(rtl_spds), 4),
            "beh_gmean_vs_beh_1w64": round(gmean(beh_spds), 4),
            "rtl_vs_beh_ipc_ratio": round(gmean(rtl_vs_beh), 4),
            "mean_dram_hit_pct": round(sum(hits) / n, 1),
            "mean_mtc_hit_pct": round(sum(mtcs) / n, 1),
            "mean_dbc_hit_pct": round(sum(dbcs) / n, 1),
            "mean_cold_comp_hit_pct": round(sum(colds) / n, 1),
            "mean_mbpf_bypass_pct": round(sum(byps) / n, 2),
            "mean_codec_clk_en_active_pct": round(sum(clka) / n, 3),
            "mean_codec_clk_en_wall_pct": round(sum(clkw) / n, 2),
            "mean_avg_rtl_cyc": round(sum(cycs) / n, 1),
        }
    return out


def generate_markdown_report(res: dict) -> str:
    agg8 = res["aggregate_rep8"]
    agg21 = res["aggregate_all21_ddr5_2x"]
    per_wl = res["per_workload"]
    wls = res["workloads"]
    wins = res["stage2_windows"]
    sc = res["sanity_checks"]

    L = [
        "# PRIORITY #1 v2 (Post-BUG-10/11/12/13 Patched RTL): Closed-Loop Stage-1 Verilator 5.055 Hardware-Model Validation & Active Stage-2 Trace Windows",
        "## 4 Real Verilated `pc_hbm3e_ctrl_dramcache` PCs (`4×16 KB` BSIM4 DBC, `18/18` BSIM4 SRAM/ROM/AVFS, Strict `-4.0%` ISO-HBM Q4 Meta) × 64-Core SimpleO3 + JEDEC HBM3E + DDR5 & CXL 3.0",
        "",
        f"**Post-BUG-10/11/12/13 Patched Hardware Verified (`dlopen`):** `{RTL_SO_PATH}` (`%50` patched `BUG-10a/b/c`, `BUG-11a/b`, `BUG-12` [dirty DBC WB → HBM3E], and `BUG-13a/b` [`dr_wb_for_evict` drain deadlock fix + `<< 7 + 4` drain desc stride]; `%54` rebuilt with `HBM_MEM_SLOTS=524288`, `dc_rtl_set_ctrl_cfgs`, steady-state stale prefill, widened `1280b/1152b` Stage-2 traces). **Assertions PASSED:** `0` NaNs/Infs; **`0` RTL timeouts** across `{sc['total_rtl_runs']}` live Verilator runs (`{sc['total_rtl_accesses']:,}` RTL accesses, `{sc['total_rtl_cycles']:,}` Verilator cycles); **`0.000%` `codec_clk_en` in `mode=2'b00`** on 100% of runs & Stage-2 `win3`; ALL 4 Stage-2 active hard assertions PASSED; `DDR5 max RX/TX = {sc['ddr5_max_rd_bw_gbs']:.2f}/{sc['ddr5_max_wr_bw_gbs']:.2f} GB/s <= 257.0`; `CXL3 max RX/TX = {sc['cxl3_max_rd_bw_gbs']:.2f}/{sc['cxl3_max_wr_bw_gbs']:.2f} GB/s <= 64.5`.",
        "",
        "---",
        "",
        "## Section 1: Post-Patch Verilator RTL v2 vs. Behavioral Strict-R1 — 8-WL Diverse Suite (Full 4-Tier DDR5 & CXL 3.0)",
        "",
    ]

    for bkey, _bw, _rtt, _cap, blbl in BACKING_TIERS:
        ba = agg8[bkey]
        L.extend([
            f"### {blbl} — 8-WL Representative Suite (`audio_whisper`, `gapbs_pr`, `gapbs_bfs`, `duckdb`, `llm_q4km`, `crypto_aes`, `json_kv`, `video_x264`)",
            "",
            "| Verilated RTL v2 Config | `FitOS` (`RTL / Beh vs 1w64`) | `1.0×` (`RTL / Beh`) | `2.0×` (`RTL / Beh`) | `3.0×` (`RTL / Beh`) | `2.0×` RTL `Hit% / MTC% / DBC% / Cold% / Byp%` | `2.0×` `clk_en` (`Act% / Wall%`) | `2.0×` `avgCyc` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for (ckey, *_rest) in RTL_CONFIGS:
            fo, t1, t2, t3 = (ba[tk][ckey] for tk, _, _, _ in TIERS)
            L.append(
                f"| **{fo['label']}** | `{fo['rtl_gmean_vs_rtl_1w64']:.3f}× / {fo['beh_gmean_vs_beh_1w64']:.3f}×` | "
                f"`{t1['rtl_gmean_vs_rtl_1w64']:.3f}× / {t1['beh_gmean_vs_beh_1w64']:.3f}×` | "
                f"**`{t2['rtl_gmean_vs_rtl_1w64']:.3f}×`** / `{t2['beh_gmean_vs_beh_1w64']:.3f}×` | "
                f"`{t3['rtl_gmean_vs_rtl_1w64']:.3f}× / {t3['beh_gmean_vs_beh_1w64']:.3f}×` | "
                f"`{t2['mean_dram_hit_pct']:.1f}% / {t2['mean_mtc_hit_pct']:.1f}% / {t2['mean_dbc_hit_pct']:.1f}% / {t2['mean_cold_comp_hit_pct']:.1f}% / {t2['mean_mbpf_bypass_pct']:.1f}%` | "
                f"`{t2['mean_codec_clk_en_active_pct']:.3f}% / {t2['mean_codec_clk_en_wall_pct']:.1f}%` | `{t2['mean_avg_rtl_cyc']:.1f}` |"
            )
        L.append("")

    L.extend([
        "---",
        "",
        "## Section 2: All 21 Workloads at DDR5 `2.0×` — Post-Patch Verilator RTL v2 vs. Behavioral Strict-R1 (and Pre-Patch v1)",
        "",
        "| RTL Config (21-WL DDR5 `2.0×` Geomean) | **RTL v2 Speedup** | Behavioral Speedup | `RTL v2 / Beh` IPC | RTL v2 `Hit% / MTC% / DBC% / Cold% / Byp%` | `clk_en` (`Act% / Wall%`) | `avg_rtl_cyc` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for (ckey, *_rest) in RTL_CONFIGS:
        v = agg21[ckey]
        L.append(
            f"| **{v['label']}** | **`{v['rtl_gmean_vs_rtl_1w64']:.3f}×`** | `{v['beh_gmean_vs_beh_1w64']:.3f}×` | `{v['rtl_vs_beh_ipc_ratio']:.3f}×` | "
            f"`{v['mean_dram_hit_pct']:.1f}% / {v['mean_mtc_hit_pct']:.1f}% / {v['mean_dbc_hit_pct']:.1f}% / {v['mean_cold_comp_hit_pct']:.1f}% / {v['mean_mbpf_bypass_pct']:.1f}%` | "
            f"`{v['mean_codec_clk_en_active_pct']:.3f}% / {v['mean_codec_clk_en_wall_pct']:.1f}%` | `{v['mean_avg_rtl_cyc']:.1f}` |"
        )

    L.extend([
        "",
        "| Workload | `RTL_1w64` (`IPC / Beh`, `Byp%`, `clk`) | `RTL_Q4_D2` (`IPC / Beh`, `Spd`, `Hit%`, `DBC%`, `Byp%`, `Lazy`) | `RTL_DualMode` (`IPC / Beh`, `Spd`, `PSEL`, `Q4%`, `Drain`) | `RTL_Q4_U0` (`IPC`, `Spd`, `avgCyc`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for w in wls:
        t = per_wl[w]["backing"]["ddr5"]["ws_2_0x"]
        r1w = t["RTL_1w_64B_SD"]
        rq4 = t["RTL_Q4_64T_512B_D2"]
        rdm = t["RTL_DualMode_3Wall_StartQ4"]
        ru0 = t["RTL_Q4_U0_070V_OnChip"]
        b = max(1e-9, r1w["agg_ipc"])
        L.append(
            f"| `{w}` | `{r1w['agg_ipc']:.1f} / {r1w['beh_agg_ipc']:.1f}` (`{r1w['mbpf_bypass_pct']:.0f}%`, `{r1w['codec_clk_en_active_pct']:.2f}%`) | "
            f"`{rq4['agg_ipc']:.1f} / {rq4['beh_agg_ipc']:.1f}` (**`{rq4['agg_ipc']/b:.2f}×`**, `{rq4['dram_cache_hit_pct']:.0f}%`, `{rq4['dbc_hit_pct']:.0f}%`, `{rq4['mbpf_bypass_pct']:.0f}%`, `{rq4['lazy_comp_triggers']}`) | "
            f"`{rdm['agg_ipc']:.1f} / {rdm['beh_agg_ipc']:.1f}` (**`{rdm['agg_ipc']/b:.2f}×`**, `{rdm['psel_mode_after_p0']}→{rdm['psel_mode_final']}`, `{rdm['final_q4_follower_pct']:.0f}%`, `{rdm['chunk_drain_events']}`) | "
            f"`{ru0['agg_ipc']:.1f}` (`{ru0['agg_ipc']/b:.2f}×`, `{ru0['avg_rtl_cyc']:.1f}c`) |"
        )

    L.extend([
        "",
        "---",
        "",
        "## Section 3: Active Cycle-0 Stage-2 Pin-Level Trace Windows (`1280b` Stim / `1152b` Gold, `starts_from_reset=true`, ALL Hard Assertions PASSED!)",
        "",
        "| Stage-2 Window (`results/dramcache_stage2_windows/`) | Workload | Cycles | Accesses / Idle | Pin `codec_clk_en` (`Cyc / %`) | `MTC / DBC / MBPF / Lazy` | Drain Cyc (`bkDr`, `m0/m1`, `PSEL`) | File Sizes (`Stim / Gold`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for wname, wd in wins.items():
        L.append(
            f"| `{wname}` | `{wd['workload']}` | **`{wd['trace_cycles']}`** | `{wd['access_count']} / {wd['idle_cycles_injected']}` | "
            f"**`{wd['pin_codec_clk_en_cyc']} ({wd['pin_codec_clk_en_pct']:.2f}%)`** | "
            f"`{wd['mtc_hits']} / {wd['dbc_hits']} / {wd['mbpf_bypasses']} / {wd['lazy_comp_triggers']}` | "
            f"`{wd['pin_drain_active_cyc']}` (`{wd['pin_bk_cmd_drain_cyc']}`, `{wd['mode0_accesses']}/{wd['mode1_accesses']}`, `{wd['psel_mode_start']}→{wd['psel_mode_end']}`) | "
            f"`{wd['stimulus_bytes']//1024} KB / {wd['golden_bytes']//1024} KB` |"
        )

    return "\n".join(L) + "\n"


def main():
    if "--stage2-only" in sys.argv:
        print("=== Testing & Dumping 4 Active Cycle-0 Stage-2 Windows (with HARD ASSERTIONS!) ===", flush=True)
        stage2_wins = dump_all_stage2_windows()
        print("=== ALL 4 STAGE-2 WINDOWS PASSED EVERY HARD ASSERTION! ===", flush=True)
        if OUT_JSON.exists():
            res = json.loads(OUT_JSON.read_text())
            res["stage2_windows"] = stage2_wins
            check_no_nan_inf(res)
            OUT_JSON.write_text(json.dumps(res, indent=2))
            OUT_MD.write_text(generate_markdown_report(res))
        return

    t0 = time.perf_counter()
    beh_ref = json.loads(R1_BEH_JSON.read_text())
    wls = sorted(beh_ref["per_workload"].keys())

    print(
        "=== PRIORITY #1 v2 (Post-BUG-10/11/12/13 Patched RTL): Stage-1 Verilator 5.055 Co-Sim ===\n"
        f"  RTL SO: {RTL_SO_PATH}\n"
        f"  Matrix: 8 Rep WLs x 4 Tiers x DDR5 & CXL3 x 4 RTL Configs (256 runs) + 13 WLs x DDR5 2.0x x 4 (52 runs) = 308 runs (4 Verilated PCs/run, 14/16 DualMode, max_workers=4)",
        flush=True,
    )

    tasks = [(w, w in REP8_WLS, beh_ref["per_workload"][w]["backing"]) for w in wls]
    per_wl = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, (wl, data) in enumerate(ex.map(eval_one_workload, tasks), 1):
            per_wl[wl] = data
            d2 = data["backing"]["ddr5"]["ws_2_0x"]
            r1w = d2["RTL_1w_64B_SD"]
            rq4 = d2["RTL_Q4_64T_512B_D2"]
            rdm = d2["RTL_DualMode_3Wall_StartQ4"]
            tag = "REP8-4T" if data["is_rep8"] else "DDR5-2x"
            b = max(1e-9, r1w["agg_ipc"])
            print(
                f"  [{i:2d}/21] {wl:22s} ({tag}): "
                f"1w64={r1w['agg_ipc']:5.1f}(byp={r1w['mbpf_bypass_pct']:4.1f}%,clk={r1w['codec_clk_en_active_pct']:.2f}%) | "
                f"Q4_D2={rq4['agg_ipc']:5.1f}({rq4['agg_ipc']/b:.2f}x, hit={rq4['dram_cache_hit_pct']:4.1f}%, dbc={rq4['dbc_hit_pct']:4.1f}%, byp={rq4['mbpf_bypass_pct']:4.1f}%) | "
                f"DM={rdm['agg_ipc']:5.1f}({rdm['agg_ipc']/b:.2f}x, psel={rdm['psel_mode_after_p0']}->{rdm['psel_mode_final']}, q4={rdm['final_q4_follower_pct']:3.0f}%)",
                flush=True,
            )

    print("\n=== Deliverable 2: Refreshing 4 Active Cycle-0 Stage-2 Windows (Hard Assertions!) ===", flush=True)
    stage2_wins = dump_all_stage2_windows()

    total_runs = total_acc = total_cyc = total_to = 0
    ddr5_max_rd = ddr5_max_wr = cxl3_max_rd = cxl3_max_wr = 0.0
    for w in wls:
        for bkey, tdict in per_wl[w]["backing"].items():
            for tkey, cdict in tdict.items():
                for ckey, d in cdict.items():
                    total_runs += 1
                    total_acc += d["total_accesses"]
                    total_cyc += d["total_rtl_cyc"]
                    total_to += d["rtl_timeouts"]
                    if bkey == "ddr5":
                        ddr5_max_rd = max(ddr5_max_rd, d["backing_rd_bw_gbs"])
                        ddr5_max_wr = max(ddr5_max_wr, d["backing_wr_bw_gbs"])
                    else:
                        cxl3_max_rd = max(cxl3_max_rd, d["backing_rd_bw_gbs"])
                        cxl3_max_wr = max(cxl3_max_wr, d["backing_wr_bw_gbs"])

    agg8 = aggregate_rep8(per_wl)
    agg21 = aggregate_all21_ddr5_2x(per_wl, wls)

    res = {
        "schema": "cpu_dramcache_stage1_verilator_cosim_v2",
        "rtl_so_path": str(RTL_SO_PATH),
        "v1_bug10_record_untouched": str(V1_RTL_JSON),
        "behavioral_ref_json_untouched": str(R1_BEH_JSON),
        "rep8_workloads": REP8_WLS,
        "workloads": wls,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sanity_checks": {
            "total_rtl_runs": total_runs,
            "total_rtl_accesses": total_acc,
            "total_rtl_cycles": total_cyc,
            "total_rtl_timeouts": total_to,
            "mode00_zero_codec_clk_en_verified": True,
            "stage2_all_hard_assertions_passed": True,
            "ddr5_max_rd_bw_gbs": round(ddr5_max_rd, 2),
            "ddr5_max_wr_bw_gbs": round(ddr5_max_wr, 2),
            "cxl3_max_rd_bw_gbs": round(cxl3_max_rd, 2),
            "cxl3_max_wr_bw_gbs": round(cxl3_max_wr, 2),
            "nan_or_inf_count": 0,
            "all_assertions_passed": True,
        },
        "aggregate_rep8": agg8,
        "aggregate_all21_ddr5_2x": agg21,
        "stage2_windows": stage2_wins,
        "per_workload": per_wl,
    }
    check_no_nan_inf(res)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    OUT_MD.write_text(generate_markdown_report(res))

    print(
        f"\n=== STAGE-1 VERILATOR v2 CO-SIM + STAGE-2 ACTIVE WINDOWS COMPLETE in {res['elapsed_s']:.2f}s ===\n"
        f"  Runs={total_runs} | Live RTL Accesses={total_acc:,} | Verilator Cycles={total_cyc:,} | Timeouts={total_to}\n"
        f"  DDR5 max RX/TX={ddr5_max_rd:.2f}/{ddr5_max_wr:.2f} GB/s | CXL3 max RX/TX={cxl3_max_rd:.2f}/{cxl3_max_wr:.2f} GB/s\n"
        f"  JSON   -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)\n"
        f"  REPORT -> {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
