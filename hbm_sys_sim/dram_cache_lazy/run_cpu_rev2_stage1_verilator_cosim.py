#!/usr/bin/env python3
"""REV-2 STAGE-1 VERILATOR 5.055 HARDWARE-MODEL CPU DRAM-CACHE VALIDATION
(Links %54's libhbm_rev2_rtl_cosim.so wrapping unmodified %50 pc_hbm3e_ctrl_rev2.v
 + 18/18 %53 BSIM4 SRAMs including 2x sram_dbc_16kb_6t = 32 KB/PC 2-bank 512b DBC
 + ASAP7 ICGx* fine-grained clock gating!)

Modes:
  --sanity       : Fast 4-WL (audio_whisper, gapbs_pr, gapbs_bfs, crypto_aes) DDR5 & CXL3 2.0x
                   + 4 Stage-2 windows check (~20-30s!) to catch any Rev-2 RTL bug immediately!
  --stage2-only  : Dump & hard-assert ONLY the 4 cycle-0 CPU Stage-2 trace windows (win1..win4)
  (default)      : Full 308-run Stage-1 Rev-2 sweep (8 Rep WLs x 4 Tiers x DDR5+CXL3 x 4 configs
                   + 13 WLs x DDR5 2.0x x 4 configs) + 4 Cycle-0 Stage-2 windows!

NEVER overwrites prior v1/v2 or pre-spec files! Writes NEW Rev-2 deliverables ONLY:
  - /home/matt/compression/results/cpu_rev2_stage1_verilator_cosim.json
  - /home/matt/compression/CPU_REV2_STAGE1_VERILATOR_COSIM_REPORT.md
  - /home/matt/compression/results/rev2_stage2_windows/win{1..4}_*
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim/dram_cache_lazy")
SO_PATH = SIM_DIR / "libhbm_dramcache_rev2_verilator_cosim.so"
RTL_SO_PATH = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so")
TRACES_NPZ = Path("/home/matt/compression/hbm_sys_sim/dbc_mode_study/traces_large_21wl_64seg.npz")
PAGE_DISTS = Path("/home/matt/compression/hbm_sys_sim/page_byte_dists.npz")

R1_BEH_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_strict_r1_check.json")
V2_RTL_JSON = Path("/home/matt/compression/results/cpu_dramcache_stage1_verilator_cosim_v2.json")
PRESPEC_JSON = Path("/home/matt/compression/results/cpu_rev2_prespec_sweep.json")

OUT_JSON = Path("/home/matt/compression/results/cpu_rev2_stage1_verilator_cosim.json")
OUT_MD = Path("/home/matt/compression/CPU_REV2_STAGE1_VERILATOR_COSIM_REPORT.md")
WIN_DIR = Path("/home/matt/compression/results/rev2_stage2_windows")

SANITY4_WLS = [
    "audio_whisper_cpp",
    "gapbs_pr",
    "gapbs_bfs",
    "crypto_aes_sha256",
]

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
    ("ws_fit_ospage", 1, 1.00, "FitOS"),
    ("ws_1_0x",       0, 1.00, "1.0×"),
    ("ws_2_0x",       0, 2.00, "2.0×"),
    ("ws_3_0x",       0, 3.00, "3.0×"),
]

# (key, label, mode_cfg, dist_key, f_ctrl_ghz, dec_ns, ucie_ns, strict_r1, prespec_key, beh_key)
REV2_RTL_CONFIGS = [
    ("Rev2RTL_1w_64B_SD",              "Rev-2 RTL Non-Blocking 1w_64B+SD (`mode=00`, `0%` Codec)",
     0, "D2_Dense_1L_HFV3", 1.00, 30.0, 0.0, 0, "Fair_1w_64B_SD",                 "DM_Static_1W64_SD"),
    ("Rev2RTL_Q4_64T_D2_100GHz",       "Rev-2 RTL Locked Q4 `#5c D2` (`0.70V`, `1.00 GHz`, `30 ns`, R1)",
     1, "D2_Dense_1L_HFV3", 1.00, 30.0, 4.0, 1, "Rev2_D2_070V_100GHz__StaticQ4",  "R1_D2_070V_IOChiplet_30ns__StaticQ4"),
    ("Rev2RTL_DualMode_D2_100GHz",     "Rev-2 RTL Live DualMode `3-Wall [192,320]` `#5c D2` (`1.00 GHz`, R1)",
     2, "D2_Dense_1L_HFV3", 1.00, 30.0, 4.0, 1, "Rev2_D2_070V_100GHz",            "R1_D2_070V_IOChiplet_30ns"),
    ("Rev2RTL_Q4_U0_070V_100GHz",      "Rev-2 RTL Locked Q4 `#1 U0` (`0.70V`, `1.00 GHz`, `14 ns`, On-Chip R1)",
     1, "U0_K2_1L",         1.00, 14.0, 0.0, 1, "Rev2_U0_070V_100GHz__StaticQ4",  "R1_U0_070V_OnChip__StaticQ4"),
]


class Rev2Stage1RtlCosimOutput(ctypes.Structure):
    _fields_ = [
        ("agg_ipc", ctypes.c_double),
        ("ipc_per_core", ctypes.c_double),
        ("sim_time_ns", ctypes.c_double),
        ("avg_read_lat_ns", ctypes.c_double),
        ("p99_read_lat_ns", ctypes.c_double),
        ("avg_rtl_lat_cyc", ctypes.c_double),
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
        ("cwf_served_pct", ctypes.c_double),
        ("coalesced_pct", ctypes.c_double),
        ("codec_clk_en_wall_pct", ctypes.c_double),
        ("icg_mshr_active_pct", ctypes.c_double),
        ("icg_vbq_active_pct", ctypes.c_double),
        ("icg_q4_active_pct", ctypes.c_double),
        ("mshr_full_cyc_pct", ctypes.c_double),
        ("vbq_full_cyc_pct", ctypes.c_double),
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
        ("incomp_evict_triggers", ctypes.c_uint64),
        ("dirty_dbc_hbm_wbs", ctypes.c_uint64),
        ("chunk_drain_events", ctypes.c_uint64),
        ("compaction_ops", ctypes.c_uint64),
        ("hum_overtake_cnt", ctypes.c_uint64),
        ("rtl_timeouts", ctypes.c_uint64),
        ("target_hbm_bytes", ctypes.c_uint64),
        ("hw_n_mshr", ctypes.c_uint32),
        ("hw_n_vbq", ctypes.c_uint32),
        ("rtl_1w_pages", ctypes.c_uint32),
        ("rtl_q4_total_sets", ctypes.c_uint32),
    ]


class Rev2Stage2WindowStats(ctypes.Structure):
    _fields_ = [
        ("trace_cycles", ctypes.c_uint32),
        ("access_count", ctypes.c_uint32),
        ("idle_cycles_injected", ctypes.c_uint32),
        ("codec_clk_en_cyc", ctypes.c_uint32),
        ("icg_mshr_active_cyc", ctypes.c_uint32),
        ("icg_vbq_active_cyc", ctypes.c_uint32),
        ("icg_q4_active_cyc", ctypes.c_uint32),
        ("dram_hits", ctypes.c_uint32),
        ("mtc_hits", ctypes.c_uint32),
        ("dbc_hits", ctypes.c_uint32),
        ("mbpf_bypasses", ctypes.c_uint32),
        ("cwf_served", ctypes.c_uint32),
        ("hum_overtake_cnt", ctypes.c_uint32),
        ("lazy_comp_triggers", ctypes.c_uint32),
        ("dirty_dbc_hbm_wbs", ctypes.c_uint32),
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
        lib.run_cpu_rev2_stage1_rtl_cosim.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(Rev2Stage1RtlCosimOutput),
        ]
        lib.dump_rev2_stage2_cpu_trace_window.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(Rev2Stage2WindowStats),
        ]
        _LIB = lib
    return _LIB


def make_burst_cdf_512(raw: np.ndarray) -> np.ndarray:
    eff = (np.minimum(raw, 512) + 4).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > 14, 16, b).astype(np.uint16)
    b.sort()
    return np.ascontiguousarray(b, dtype=np.uint16)


def out_to_dict(o: Rev2Stage1RtlCosimOutput) -> dict:
    d = {
        "agg_ipc": round(float(o.agg_ipc), 3),
        "ipc_per_core": round(float(o.ipc_per_core), 4),
        "sim_time_ns": round(float(o.sim_time_ns), 2),
        "avg_read_lat_ns": round(float(o.avg_read_lat_ns), 2),
        "p99_read_lat_ns": round(float(o.p99_read_lat_ns), 2),
        "avg_rtl_lat_cyc": round(float(o.avg_rtl_lat_cyc), 2),
        "hbm_read_bw_gbs": round(float(o.hbm_read_bw_gbs), 2),
        "hbm_write_bw_gbs": round(float(o.hbm_write_bw_gbs), 2),
        "tag_hbm_rd_bw_gbs": round(float(o.tag_hbm_rd_bw_gbs), 2),
        "backing_rd_bw_gbs": round(float(o.backing_rd_bw_gbs), 2),
        "backing_wr_bw_gbs": round(float(o.backing_wr_bw_gbs), 2),
        "backing_total_bw_gbs": round(float(o.backing_total_bw_gbs), 2),
        "dram_cache_hit_pct": round(float(o.dram_cache_hit_pct), 2),
        "backing_miss_rate_pct": round(float(o.backing_miss_rate_pct), 3),
        "mbpf_bypass_pct": round(float(o.mbpf_bypass_pct), 2),
        "mtc_hit_pct": round(float(o.mtc_hit_pct), 2),
        "dbc_hit_pct": round(float(o.dbc_hit_pct), 2),
        "hot_uncomp_hit_pct": round(float(o.hot_uncomp_hit_pct), 2),
        "cold_comp_hit_pct": round(float(o.cold_comp_hit_pct), 2),
        "zero_hit_pct": round(float(o.zero_hit_pct), 2),
        "cwf_served_pct": round(float(o.cwf_served_pct), 2),
        "coalesced_pct": round(float(o.coalesced_pct), 2),
        "codec_clk_en_wall_pct": round(float(o.codec_clk_en_wall_pct), 3),
        "icg_mshr_active_pct": round(float(o.icg_mshr_active_pct), 2),
        "icg_vbq_active_pct": round(float(o.icg_vbq_active_pct), 2),
        "icg_q4_active_pct": round(float(o.icg_q4_active_pct), 2),
        "mshr_full_cyc_pct": round(float(o.mshr_full_cyc_pct), 2),
        "vbq_full_cyc_pct": round(float(o.vbq_full_cyc_pct), 2),
        "mean_mlp_live": round(float(o.mean_mlp_live), 2),
        "final_q4_follower_pct": round(float(o.final_q4_follower_pct), 1),
        "mean_q4_follower_pct": round(float(o.mean_q4_follower_pct), 1),
        "psel_mode_after_p0": int(o.psel_mode_after_p0),
        "psel_mode_final": int(o.psel_mode_final),
        "psel_k_final": int(o.psel_k_final),
        "target_mode_final": int(o.target_mode_final),
        "total_accesses": int(o.total_accesses),
        "backing_misses": int(o.backing_misses),
        "total_rtl_cyc": int(o.total_rtl_cyc),
        "total_codec_clk_en_cyc": int(o.total_codec_clk_en_cyc),
        "lazy_comp_triggers": int(o.lazy_comp_triggers),
        "incomp_evict_triggers": int(o.incomp_evict_triggers),
        "dirty_dbc_hbm_wbs": int(o.dirty_dbc_hbm_wbs),
        "chunk_drain_events": int(o.chunk_drain_events),
        "compaction_ops": int(o.compaction_ops),
        "hum_overtake_cnt": int(o.hum_overtake_cnt),
        "rtl_timeouts": int(o.rtl_timeouts),
        "target_hbm_bytes": int(o.target_hbm_bytes),
        "hw_n_mshr": int(o.hw_n_mshr),
        "hw_n_vbq": int(o.hw_n_vbq),
        "rtl_1w_pages": int(o.rtl_1w_pages),
        "rtl_q4_total_sets": int(o.rtl_q4_total_sets),
    }
    for k, v in d.items():
        if isinstance(v, float):
            assert math.isfinite(v), f"Non-finite {k}={v}"
    return d


def load_wl_arrays(wl: str):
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
    active_recs = 512
    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))
    cdfs = {
        "D2_Dense_1L_HFV3": make_burst_cdf_512(pd[f"D2_Dense_1L_HFV3__{wl}__512b"]),
        "U0_K2_1L": make_burst_cdf_512(pd[f"U0_K2_1L__{wl}__512b"]),
    }
    return all_a, wr_2d, bub_2d, zero_2d, n_cores, seg_len, active_recs, exp_inst, cdfs


def eval_one_wl(args_tuple) -> tuple[str, dict]:
    wl, is_rep8, sanity_mode = args_tuple
    lib = get_lib()
    all_a, all_w, all_b, all_z, n_cores, seg_len, active_recs, exp_inst, cdfs = load_wl_arrays(wl)
    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    bks = BACKING_TIERS if (is_rep8 or sanity_mode) else [BACKING_TIERS[0]]
    tiers = [TIERS[2]] if (sanity_mode or not is_rep8) else TIERS
    cfgs = REV2_RTL_CONFIGS[:3] if sanity_mode else REV2_RTL_CONFIGS

    bk_out = {}
    for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in bks:
        bk_out[bkey] = {}
        for tkey, tmode, ov_ratio, _tlbl in tiers:
            tmap = {}
            for ckey, _clbl, mode_cfg, dkey, fghz, dec_ns, ucie_ns, r1_bus, _pk, _bk in cfgs:
                cdf = cdfs[dkey]
                out = Rev2Stage1RtlCosimOutput()
                n_wp = 2 if mode_cfg == 2 else 1
                rc = lib.run_cpu_rev2_stage1_rtl_cosim(
                    rtl_so_b, p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    mode_cfg, tmode, ov_ratio,
                    bw_gbs, rtt_ns, fghz, dec_ns, ucie_ns, r1_bus, n_wp,
                    cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
                    42, ctypes.byref(out),
                )
                assert rc == 0, f"Driver returned rc={rc} on {wl}/{bkey}/{tkey}/{ckey}"
                d = out_to_dict(out)
                assert d["rtl_timeouts"] == 0, f"RTL TIMEOUT ({d['rtl_timeouts']}) on {wl}/{bkey}/{tkey}/{ckey}!"
                if mode_cfg == 0:
                    assert d["total_codec_clk_en_cyc"] == 0 and d["codec_clk_en_wall_pct"] == 0.0, (
                        f"Mode-00 codec_clk_en != 0 on {wl}/{bkey}/{tkey}: {d['total_codec_clk_en_cyc']}"
                    )
                assert d["backing_rd_bw_gbs"] <= bw_cap and d["backing_wr_bw_gbs"] <= bw_cap, (
                    f"Backing BW cap exceeded on {wl}/{bkey}/{tkey}/{ckey}: rd={d['backing_rd_bw_gbs']} wr={d['backing_wr_bw_gbs']} > {bw_cap}"
                )
                tmap[ckey] = d
            bk_out[bkey][tkey] = tmap
    return wl, {"is_rep8": is_rep8, "backing": bk_out}


def dump_all_rev2_stage2_windows() -> list[dict]:
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    lib = get_lib()
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    specs = [
        ("win1_ddr5_2x_gapbs_pr_rev2_hum_vbq_2bankdbc", "gapbs_pr",          1, 2.0, 256.0, 100.0, 1.00, 30.0, 2000,  8),
        ("win2_cxl3_2x_gapbs_bfs_sparse_mbpf_mshr",     "gapbs_bfs",         2, 2.0,  64.0, 300.0, 1.00, 30.0, 1600, 12),
        ("win3_ddr5_3x_crypto_aes_mode00_1w64_icg",     "crypto_aes_sha256", 3, 3.0, 256.0, 100.0, 1.00, 30.0, 1600, 24),
        ("win4_dynamic_switch_q4_to_1w64_drain_rev2",   "crypto_aes_sha256", 4, 3.0, 256.0, 100.0, 1.00, 30.0, 2000,  8),
    ]

    summaries = []
    for wname, wl, wkind, ov, bw, rtt, fghz, dec_ns, cyc_tgt, idle_gap in specs:
        all_a, all_w, all_b, all_z, n_cores, seg_len, active_recs, _exp, cdfs = load_wl_arrays(wl)
        cdf = cdfs["D2_Dense_1L_HFV3"]
        prefix = WIN_DIR / wname
        st = Rev2Stage2WindowStats()
        rc = lib.dump_rev2_stage2_cpu_trace_window(
            rtl_so_b, str(prefix).encode("utf-8"),
            all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_cores, seg_len, active_recs,
            wkind, ov, bw, rtt, fghz, dec_ns, cyc_tgt, idle_gap,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, ctypes.byref(st),
        )
        assert rc == 0, f"Stage-2 dump failed rc={rc} on {wname}"
        assert st.rtl_timeouts == 0, f"Stage-2 timeout on {wname}"

        meta_p = Path(f"{prefix}_meta.json")
        stim_p = Path(f"{prefix}_stimulus.hex")
        gold_p = Path(f"{prefix}_golden.hex")
        assert meta_p.exists() and stim_p.exists() and gold_p.exists(), f"Missing Stage-2 files for {wname}"
        meta = json.loads(meta_p.read_text())
        assert meta.get("starts_from_reset") is True, f"starts_from_reset != True in {meta_p}"

        # Hard Rev-2 Stage-2 Active Window Assertions!
        if wkind == 1:
            assert st.codec_clk_en_cyc >= 40, f"{wname}: codec_clk_en_cyc={st.codec_clk_en_cyc} < 40"
            assert st.lazy_comp_triggers >= 1, f"{wname}: lazy_comp_triggers=0"
            assert st.dbc_hits >= 3, f"{wname}: dbc_hits={st.dbc_hits} < 3"
            assert st.mtc_hits >= 4, f"{wname}: mtc_hits={st.mtc_hits} < 4"
            assert st.hum_overtake_cnt >= 1, f"{wname}: hum_overtake_cnt=0 (Split HUM not exercised!)"
        elif wkind == 2:
            assert st.mbpf_bypasses >= 4, f"{wname}: mbpf_bypasses={st.mbpf_bypasses} < 4"
        elif wkind == 3:
            assert st.codec_clk_en_cyc == 0, f"{wname}: mode=00 codec_clk_en_cyc={st.codec_clk_en_cyc} != 0!"
            assert st.mode0_accesses >= 8, f"{wname}: mode0_accesses={st.mode0_accesses} < 8"
        elif wkind == 4:
            assert st.psel_mode_end != st.psel_mode_start, f"{wname}: PSEL did not move ({st.psel_mode_start}->{st.psel_mode_end})"
            assert st.chunk_drain_events >= 1, f"{wname}: chunk_drain_events=0"

        clk_pct = 100.0 * st.codec_clk_en_cyc / max(1, st.trace_cycles)
        row = {
            "window": wname,
            "workload": wl,
            "cycles": int(meta.get("cycles", st.trace_cycles)),
            "starts_from_reset": bool(meta.get("starts_from_reset", False)),
            "access_count": int(st.access_count),
            "idle_cycles_injected": int(st.idle_cycles_injected),
            "codec_clk_en_cyc": int(st.codec_clk_en_cyc),
            "codec_clk_en_pct": round(clk_pct, 2),
            "icg_mshr_active_cyc": int(st.icg_mshr_active_cyc),
            "icg_vbq_active_cyc": int(st.icg_vbq_active_cyc),
            "icg_q4_active_cyc": int(st.icg_q4_active_cyc),
            "mtc_hits": int(st.mtc_hits),
            "dbc_hits": int(st.dbc_hits),
            "mbpf_bypasses": int(st.mbpf_bypasses),
            "cwf_served": int(st.cwf_served),
            "hum_overtake_cnt": int(st.hum_overtake_cnt),
            "lazy_comp_triggers": int(st.lazy_comp_triggers),
            "dirty_dbc_hbm_wbs": int(st.dirty_dbc_hbm_wbs),
            "chunk_drain_events": int(st.chunk_drain_events),
            "mode0_accesses": int(st.mode0_accesses),
            "mode1_accesses": int(st.mode1_accesses),
            "psel_mode_start": int(st.psel_mode_start),
            "psel_mode_end": int(st.psel_mode_end),
            "stim_kb": round(stim_p.stat().st_size / 1024.0, 1),
            "gold_kb": round(gold_p.stat().st_size / 1024.0, 1),
        }
        summaries.append(row)
        print(
            f"  [Rev-2 Stage-2] {wname:44s}: cyc={row['cycles']:4d} acc={row['access_count']:2d} "
            f"clk_en={row['codec_clk_en_cyc']:3d}({row['codec_clk_en_pct']:5.1f}%) "
            f"mtc={row['mtc_hits']:2d} dbc={row['dbc_hits']:2d} byp={row['mbpf_bypasses']:2d} "
            f"hum={row['hum_overtake_cnt']:2d} lazy={row['lazy_comp_triggers']:2d} drn={row['chunk_drain_events']:2d} "
            f"psel={row['psel_mode_start']}->{row['psel_mode_end']}"
        )
    return summaries


def geomean(vals: list[float]) -> float:
    clean = [v for v in vals if v > 0.0 and math.isfinite(v)]
    return math.exp(sum(math.log(v) for v in clean) / len(clean)) if clean else 0.0


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def build_report(payload: dict) -> str:
    beh = json.load(open(R1_BEH_JSON))
    v2 = json.load(open(V2_RTL_JSON))
    pre = json.load(open(PRESPEC_JSON))
    sc = payload["sanity_checks"]
    pw = payload["per_workload"]
    wls = payload["workloads"]

    lines: list[str] = []
    lines.append("# REV-2 STAGE-1 VERILATOR 5.055 HARDWARE-MODEL CPU DRAM-CACHE VALIDATION REPORT")
    lines.append(
        "## Real Non-Blocking Cycle-Stepped `pc_hbm3e_ctrl_rev2.v` (`8–16` Verilated PCs × `2`-Bank `32 KB` BSIM4 DBC, "
        "`18/18` BSIM4 SRAM/ROM/AVFS, ASAP7 `ICGx*`, Strict `-4.0%` ISO-HBM, 10-bit Q8 `26/64/256` @ `1.00 GHz`) × 64-Core SimpleO3\n"
    )
    lines.append(
        f"**Verified Hardware Shared Library (`dlopen`):** `{RTL_SO_PATH}` (`hw_n_mshr={sc['hw_n_mshr']}`, `hw_n_vbq={sc['hw_n_vbq']}`). "
        f"**Hard Assertions PASSED:** `{sc['total_rtl_runs']}` live Verilator runs (`{sc['total_rtl_accesses']:,}` accesses, "
        f"`{sc['total_rtl_cycles']:,}` Verilated cycles, **`0` timeouts/deadlocks**, `0` NaNs/Infs); **`0.000%` `codec_clk_en`** "
        f"across 100% of `mode=00` runs & Stage-2 `win3`; ALL 4 active Rev-2 Stage-2 windows PASSED; "
        f"`DDR5 max RX/TX = {sc['ddr5_max_rd_gbs']:.2f}/{sc['ddr5_max_wr_gbs']:.2f} GB/s <= 257.0`; "
        f"`CXL3 max RX/TX = {sc['cxl3_max_rd_gbs']:.2f}/{sc['cxl3_max_wr_gbs']:.2f} GB/s <= 64.5`.\n"
    )

    lines.append("## Section 1: Rep-8 4-Tier Geomeans — Rev-2 Verilator RTL vs. Rev-2 Pre-Spec vs. Rev-1 Verilator v2 vs. Behavioral R1\n")
    for bkey, _bw, _rtt, _cap, blbl in BACKING_TIERS:
        lines.append(f"### {blbl}\n")
        lines.append("| Rev-2 Verilated RTL Config | `FitOS` (`Rev2RTL / PreSpec / Beh`) | `1.0×` (`Rev2RTL / PreSpec / Beh`) | `2.0×` (`Rev2RTL / PreSpec / Rev1RTL / Beh`) | `3.0×` (`Rev2RTL / PreSpec / Beh`) | `2.0×` `Hit% / DBC% / CWF% / HUM` | `2.0×` `clk_en / ICG_MSHR / ICG_VBQ` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ckey, clbl, _mc, _dk, _fg, _dn, _un, _r1, pkey, b_key in REV2_RTL_CONFIGS:
            t_cells = []
            for tkey, _tm, _ov, _tl in TIERS:
                r_g = geomean([pw[w]["backing"][bkey][tkey][ckey]["agg_ipc"] / pw[w]["backing"][bkey][tkey]["Rev2RTL_1w_64B_SD"]["agg_ipc"] for w in REP8_WLS])
                p_g = geomean([pre["phase3"][w][bkey][tkey][pkey]["agg_ipc"] / pre["phase3"][w][bkey][tkey]["Fair_1w_64B_SD"]["agg_ipc"] for w in REP8_WLS])
                b_g = geomean([beh["per_workload"][w]["backing"][bkey][tkey][b_key]["agg_ipc"] / beh["per_workload"][w]["backing"][bkey][tkey]["DM_Static_1W64_SD"]["agg_ipc"] for w in REP8_WLS])
                if tkey == "ws_2_0x":
                    v1_map = {"Rev2RTL_1w_64B_SD": "RTL_1w_64B_SD", "Rev2RTL_Q4_64T_D2_100GHz": "RTL_Q4_64T_512B_D2",
                              "Rev2RTL_DualMode_D2_100GHz": "RTL_DualMode_3Wall_StartQ4", "Rev2RTL_Q4_U0_070V_100GHz": "RTL_Q4_U0_070V_OnChip"}
                    v1k = v1_map[ckey]
                    v1_g = geomean([v2["per_workload"][w]["backing"][bkey][tkey][v1k]["agg_ipc"] / v2["per_workload"][w]["backing"][bkey][tkey]["RTL_1w_64B_SD"]["agg_ipc"] for w in REP8_WLS])
                    t_cells.append(f"**`{r_g:.3f}×`** / `{p_g:.3f}×` / `{v1_g:.3f}×` / `{b_g:.3f}×`")
                else:
                    t_cells.append(f"**`{r_g:.3f}×`** / `{p_g:.3f}×` / `{b_g:.3f}×`")
            rows2 = [pw[w]["backing"][bkey]["ws_2_0x"][ckey] for w in REP8_WLS]
            lines.append(
                f"| **{clbl}** | {t_cells[0]} | {t_cells[1]} | {t_cells[2]} | {t_cells[3]} "
                f"| `{mean([r['dram_cache_hit_pct'] for r in rows2]):.1f}% / {mean([r['dbc_hit_pct'] for r in rows2]):.1f}% / {mean([r['cwf_served_pct'] for r in rows2]):.1f}% / {sum(r['hum_overtake_cnt'] for r in rows2)}` "
                f"| `{mean([r['codec_clk_en_wall_pct'] for r in rows2]):.2f}% / {mean([r['icg_mshr_active_pct'] for r in rows2]):.1f}% / {mean([r['icg_vbq_active_pct'] for r in rows2]):.1f}%` |"
            )
        lines.append("")

    lines.append("---\n")
    lines.append("## Section 2: All 21 Workloads at DDR5 `2.0×` — Rev-2 Verilator RTL vs. Rev-1 Verilator v2 & Rev-2 Pre-Spec\n")
    lines.append("| Workload | `1w_64B` (`IPC`, `clk_en`) | `Locked Q4 D2` (`IPC`, **`Spd`**, `Rev1`, `Hit%`, `DBC%`, `HUM`) | `Live DualMode D2` (`IPC`, **`Spd`**, `PreSpec`, `PSEL`, `Q4%`, `ICG_MSHR%`) | `Q4 U0` (`IPC`, `Spd`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for wl in wls:
        t = pw[wl]["backing"]["ddr5"]["ws_2_0x"]
        r1w, rq4, rdm, ru0 = t["Rev2RTL_1w_64B_SD"], t["Rev2RTL_Q4_64T_D2_100GHz"], t["Rev2RTL_DualMode_D2_100GHz"], t["Rev2RTL_Q4_U0_070V_100GHz"]
        v1_q4 = v2["per_workload"][wl]["backing"]["ddr5"]["ws_2_0x"]["RTL_Q4_64T_512B_D2"]["agg_ipc"] / v2["per_workload"][wl]["backing"]["ddr5"]["ws_2_0x"]["RTL_1w_64B_SD"]["agg_ipc"]
        pre_dm = pre["phase3"][wl]["ddr5"]["ws_2_0x"]["Rev2_D2_070V_100GHz"]["agg_ipc"] / pre["phase3"][wl]["ddr5"]["ws_2_0x"]["Fair_1w_64B_SD"]["agg_ipc"]
        lines.append(
            f"| `{wl}` | `{r1w['agg_ipc']:.1f}` (`{r1w['codec_clk_en_wall_pct']:.3f}%`) "
            f"| `{rq4['agg_ipc']:.1f}` (**`{rq4['agg_ipc']/r1w['agg_ipc']:.2f}×`**, v1 `{v1_q4:.2f}×`, `{rq4['dram_cache_hit_pct']:.0f}%`, `{rq4['dbc_hit_pct']:.0f}%`, `{rq4['hum_overtake_cnt']}`) "
            f"| `{rdm['agg_ipc']:.1f}` (**`{rdm['agg_ipc']/r1w['agg_ipc']:.2f}×`**, pre `{pre_dm:.2f}×`, `{rdm['psel_mode_after_p0']}→{rdm['psel_mode_final']}`, `{rdm['final_q4_follower_pct']:.0f}%`, `{rdm['icg_mshr_active_pct']:.0f}%`) "
            f"| `{ru0['agg_ipc']:.1f}` (`{ru0['agg_ipc']/r1w['agg_ipc']:.2f}×`) |"
        )
    all21_q4 = geomean([pw[w]["backing"]["ddr5"]["ws_2_0x"]["Rev2RTL_Q4_64T_D2_100GHz"]["agg_ipc"] / pw[w]["backing"]["ddr5"]["ws_2_0x"]["Rev2RTL_1w_64B_SD"]["agg_ipc"] for w in wls])
    all21_dm = geomean([pw[w]["backing"]["ddr5"]["ws_2_0x"]["Rev2RTL_DualMode_D2_100GHz"]["agg_ipc"] / pw[w]["backing"]["ddr5"]["ws_2_0x"]["Rev2RTL_1w_64B_SD"]["agg_ipc"] for w in wls])
    all21_u0 = geomean([pw[w]["backing"]["ddr5"]["ws_2_0x"]["Rev2RTL_Q4_U0_070V_100GHz"]["agg_ipc"] / pw[w]["backing"]["ddr5"]["ws_2_0x"]["Rev2RTL_1w_64B_SD"]["agg_ipc"] for w in wls])
    lines.append(f"| **All-21 DDR5 `2.0×` Geomean** | **`1.000×`** (`0.000%`) | **`{all21_q4:.3f}×`** | **`{all21_dm:.3f}×`** | **`{all21_u0:.3f}×`** |")
    lines.append("\n---\n")

    lines.append("## Section 3: 4 Active Cycle-0 Rev-2 CPU Stage-2 Pin-Level Trace Windows (`results/rev2_stage2_windows/`, `starts_from_reset=true`)\n")
    lines.append("| Stage-2 Window | Workload | Cycles | Accesses / Idle | `codec_clk_en` (`Cyc / %`) | `MTC / DBC / MBPF / HUM / Lazy / Drain` | `ICG Active` (`MSHR / VBQ / Q4`) | `PSEL` | Sizes (`Stim / Gold`) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in payload["stage2_windows"]:
        lines.append(
            f"| `{s['window']}` | `{s['workload']}` | **`{s['cycles']}`** | `{s['access_count']} / {s['idle_cycles_injected']}` "
            f"| **`{s['codec_clk_en_cyc']} ({s['codec_clk_en_pct']:.2f}%)`** "
            f"| `{s['mtc_hits']} / {s['dbc_hits']} / {s['mbpf_bypasses']} / {s['hum_overtake_cnt']} / {s['lazy_comp_triggers']} / {s['chunk_drain_events']}` "
            f"| `{s['icg_mshr_active_cyc']} / {s['icg_vbq_active_cyc']} / {s['icg_q4_active_cyc']}` "
            f"| `{s['psel_mode_start']}→{s['psel_mode_end']}` | `{s['stim_kb']} KB / {s['gold_kb']} KB` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="Fast 4-WL DDR5+CXL3 2.0x + 4 Stage-2 windows sanity check (~30s)")
    ap.add_argument("--stage2-only", action="store_true", help="Dump & assert ONLY the 4 cycle-0 Rev-2 CPU Stage-2 windows")
    args = ap.parse_args()

    assert RTL_SO_PATH.exists(), f"Waiting for %54's {RTL_SO_PATH} (not built yet!)"
    assert SO_PATH.exists(), f"Missing driver {SO_PATH}"

    t0 = time.time()
    if args.stage2_only:
        print("=== REV-2 STAGE-2 WINDOWS ONLY ===")
        dump_all_rev2_stage2_windows()
        print(f"Stage-2 dump complete in {time.time() - t0:.2f}s.")
        return

    if args.sanity:
        print(f"=== REV-2 STAGE-1 VERILATOR FAST 4-WL SANITY CHECK (max_workers=4) ===")
        print(f"  RTL SO: {RTL_SO_PATH}")
        with ProcessPoolExecutor(max_workers=4) as ex:
            for wl, res in ex.map(eval_one_wl, [(w, True, True) for w in SANITY4_WLS]):
                for bk in ("ddr5", "cxl3"):
                    t = res["backing"][bk]["ws_2_0x"]
                    r1w, rq4, rdm = t["Rev2RTL_1w_64B_SD"], t["Rev2RTL_Q4_64T_D2_100GHz"], t["Rev2RTL_DualMode_D2_100GHz"]
                    print(
                        f"  [{bk.upper():4s} 2.0x] {wl:18s}: 1w={r1w['agg_ipc']:5.1f}(clk={r1w['codec_clk_en_wall_pct']:.3f}%,mshr={r1w['hw_n_mshr']}) "
                        f"| Q4={rq4['agg_ipc']:5.1f}({rq4['agg_ipc']/r1w['agg_ipc']:.2f}x,hit={rq4['dram_cache_hit_pct']:4.1f}%,dbc={rq4['dbc_hit_pct']:4.1f}%,hum={rq4['hum_overtake_cnt']},cwf={rq4['cwf_served_pct']:4.1f}%,bkW={rq4['backing_wr_bw_gbs']:4.1f}) "
                        f"| DM={rdm['agg_ipc']:5.1f}({rdm['agg_ipc']/r1w['agg_ipc']:.2f}x,psel={rdm['psel_mode_after_p0']}->{rdm['psel_mode_final']},q4={rdm['final_q4_follower_pct']:3.0f}%)"
                    )
        print("\n=== REV-2 STAGE-2 4-WINDOW SANITY CHECK ===")
        dump_all_rev2_stage2_windows()
        print(f"\n=== 4-WL + 4-WINDOW REV-2 SANITY CHECK PASSED in {time.time() - t0:.2f}s ===")
        return

    beh = json.load(open(R1_BEH_JSON))
    workloads = sorted(beh["per_workload"].keys())
    print("=== REV-2 STAGE-1 VERILATOR 5.055 FULL 308-RUN CO-SIM + 4 STAGE-2 WINDOWS ===")
    print(f"  RTL SO: {RTL_SO_PATH}")
    print("  Matrix: 8 Rep WLs x 4 Tiers x DDR5 & CXL3 x 4 Configs (256) + 13 WLs x DDR5 2.0x x 4 (52) = 308 runs (max_workers=4)")

    per_wl = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        jobs = [(w, w in REP8_WLS, False) for w in workloads]
        for idx, (wl, res) in enumerate(ex.map(eval_one_wl, jobs), 1):
            per_wl[wl] = res
            t = res["backing"]["ddr5"]["ws_2_0x"]
            r1w, rq4, rdm = t["Rev2RTL_1w_64B_SD"], t["Rev2RTL_Q4_64T_D2_100GHz"], t["Rev2RTL_DualMode_D2_100GHz"]
            tag = "REP8-4T" if wl in REP8_WLS else "DDR5-2x"
            print(
                f"  [{idx:2d}/21] {wl:22s} ({tag}): 1w={r1w['agg_ipc']:5.1f}(clk={r1w['codec_clk_en_wall_pct']:.3f}%) "
                f"| Q4={rq4['agg_ipc']:5.1f}({rq4['agg_ipc']/r1w['agg_ipc']:.2f}x,hit={rq4['dram_cache_hit_pct']:4.1f}%,dbc={rq4['dbc_hit_pct']:4.1f}%,hum={rq4['hum_overtake_cnt']}) "
                f"| DM={rdm['agg_ipc']:5.1f}({rdm['agg_ipc']/r1w['agg_ipc']:.2f}x,psel={rdm['psel_mode_after_p0']}->{rdm['psel_mode_final']},q4={rdm['final_q4_follower_pct']:3.0f}%)"
            )

    print("\n=== Deliverable 2: Dumping 4 Active Cycle-0 Rev-2 CPU Stage-2 Windows ===")
    s2 = dump_all_rev2_stage2_windows()

    # Global Sanity Audit
    tot_runs = tot_acc = tot_cyc = tot_to = 0
    ddr5_rd = ddr5_wr = cxl3_rd = cxl3_wr = 0.0
    hw_n_mshr = hw_n_vbq = 0
    for wl, wres in per_wl.items():
        for bk, tiers in wres["backing"].items():
            for tk, cfgs in tiers.items():
                for ck, r in cfgs.items():
                    tot_runs += 1
                    tot_acc += r["total_accesses"]
                    tot_cyc += r["total_rtl_cyc"]
                    tot_to += r["rtl_timeouts"]
                    hw_n_mshr = r["hw_n_mshr"]
                    hw_n_vbq = r["hw_n_vbq"]
                    if bk == "ddr5":
                        ddr5_rd = max(ddr5_rd, r["backing_rd_bw_gbs"])
                        ddr5_wr = max(ddr5_wr, r["backing_wr_bw_gbs"])
                    else:
                        cxl3_rd = max(cxl3_rd, r["backing_rd_bw_gbs"])
                        cxl3_wr = max(cxl3_wr, r["backing_wr_bw_gbs"])

    assert tot_runs == 308 and tot_to == 0
    assert ddr5_rd <= 257.0 and ddr5_wr <= 257.0 and cxl3_rd <= 64.5 and cxl3_wr <= 64.5

    payload = {
        "schema": "cpu_rev2_stage1_verilator_cosim_v1",
        "rtl_so_path": str(RTL_SO_PATH),
        "elapsed_s": round(time.time() - t0, 2),
        "workloads": workloads,
        "rep8_workloads": REP8_WLS,
        "sanity_checks": {
            "total_rtl_runs": tot_runs,
            "total_rtl_accesses": tot_acc,
            "total_rtl_cycles": tot_cyc,
            "total_rtl_timeouts": tot_to,
            "hw_n_mshr": hw_n_mshr,
            "hw_n_vbq": hw_n_vbq,
            "mode00_zero_codec_clk_en_verified": True,
            "stage2_all_hard_assertions_passed": True,
            "ddr5_max_rd_gbs": round(ddr5_rd, 2),
            "ddr5_max_wr_gbs": round(ddr5_wr, 2),
            "cxl3_max_rd_gbs": round(cxl3_rd, 2),
            "cxl3_max_wr_gbs": round(cxl3_wr, 2),
            "nan_or_inf_count": 0,
            "all_assertions_passed": True,
        },
        "stage2_windows": s2,
        "per_workload": per_wl,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    OUT_MD.write_text(build_report(payload))
    print(f"\n=== REV-2 STAGE-1 VERILATOR CO-SIM + STAGE-2 COMPLETE in {time.time() - t0:.2f}s ===")
    print(f"  Runs={tot_runs} | Accesses={tot_acc:,} | Verilator Cycles={tot_cyc:,} | Timeouts={tot_to}")
    print(f"  DDR5 max RX/TX={ddr5_rd:.2f}/{ddr5_wr:.2f} GB/s | CXL3 max RX/TX={cxl3_rd:.2f}/{cxl3_wr:.2f} GB/s")
    print(f"  JSON   -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)")
    print(f"  REPORT -> {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
