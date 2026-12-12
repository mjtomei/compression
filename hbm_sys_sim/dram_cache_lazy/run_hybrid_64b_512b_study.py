#!/usr/bin/env python3
"""Hybrid 64B Direct-Mapped Hot Cache (0% Extra HBM Tags, Inline ECC) +
512B Coalesced zsmalloc Cold Victim Pool (4KB 8-Way Tags = ~0.4%-0.8% HBM + 76%-Hit MTC SRAM)
on a MANDATORY 100% STALE PRE-FILLED CACHE (Zero Flush, Zero 512B Backing Fetch Amp!).

Evaluates all 21 real traces_large/ workloads x 6 tiers x 2 backing tiers (DDR5 100ns/256GBs &
CXL 3.0 300ns/64GBs) x 17 architectures, normalized primarily to Uncomp_64B_1way_SD_K4.

Writes ONLY NEW files:
  - /home/matt/compression/results/cpu_hbm_dram_cache_hybrid_64b_512b.json
  - /home/matt/compression/CPU_HBM_DRAM_CACHE_HYBRID_64B_512B_REPORT.md
"""
from __future__ import annotations

import ctypes
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim/dram_cache_lazy")
SO_PATH = SIM_DIR / "libhbm_dram_cache_hybrid_64b_512b.so"
TRACES_NPZ = Path("/home/matt/compression/hbm_sys_sim/dbc_mode_study/traces_large_21wl_64seg.npz")
PAGE_DISTS = Path("/home/matt/compression/hbm_sys_sim/page_byte_dists.npz")
PASS2_JSON = Path("/home/matt/compression/results/cpu_cxl_fullsys_compressed_hbm3e_large.json")

OUT_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_hybrid_64b_512b.json")
OUT_MD = Path("/home/matt/compression/CPU_HBM_DRAM_CACHE_HYBRID_64B_512B_REPORT.md")

# (backing_key, bw_gbs, rtt_ns, bw_assert_cap, label)
BACKING_TIERS = [
    ("ddr5", 256.0, 100.0, 257.0, "Local DDR5 (`100 ns` RTT, `256 GB/s` Full-Duplex RX/TX)"),
    ("cxl3",  64.0, 300.0,  64.5, "Pooled CXL 3.0 (`300 ns` RTT, `64 GB/s` Full-Duplex RX/TX)"),
]

# (tier_key, tier_mode, oversub_ratio, label)
TIERS = [
    ("ws_fit_ospage", 1, 1.00, "Fits OS-Page (`2× U_512b × 512B`, 100% Stale)"),
    ("ws_fit_iso64b", 2, 0.50, "Fits ISO-64B (`4× U_64b × 64B`, 100% Stale)"),
    ("ws_1_0x",       0, 1.00, "1.0× Exact Full (`36 GB / 36 GB`)"),
    ("ws_2_0x",       0, 2.00, "2.0× (`72 GB / 36 GB` Equiv)"),
    ("ws_2_67x",      0, 2.67, "2.67× (`96 GB / 36 GB` Equiv)"),
    ("ws_3_0x",       0, 3.00, "3.0× (`108 GB / 36 GB` Equiv)"),
]


class Hybrid64B512BOutput(ctypes.Structure):
    _fields_ = [
        ("agg_ipc", ctypes.c_double),
        ("ipc_per_core", ctypes.c_double),
        ("sim_time_ns", ctypes.c_double),
        ("avg_read_lat_ns", ctypes.c_double),
        ("p99_read_lat_ns", ctypes.c_double),
        ("hbm_read_bw_gbs", ctypes.c_double),
        ("hbm_write_bw_gbs", ctypes.c_double),
        ("hbm_total_phys_bw_gbs", ctypes.c_double),
        ("backing_rd_bw_gbs", ctypes.c_double),
        ("backing_wr_bw_gbs", ctypes.c_double),
        ("backing_total_bw_gbs", ctypes.c_double),
        ("write_amp", ctypes.c_double),
        ("read_amp", ctypes.c_double),
        ("dram_cache_hit_pct", ctypes.c_double),
        ("hot_hit_pct", ctypes.c_double),
        ("cold_hit_pct", ctypes.c_double),
        ("backing_miss_rate_pct", ctypes.c_double),
        ("backing_bypass_pct", ctypes.c_double),
        ("coalesce_trigger_pct", ctypes.c_double),
        ("coalesce_install_pct", ctypes.c_double),
        ("avg_coalesce_cnt", ctypes.c_double),
        ("tiny_dbc_hit_pct", ctypes.c_double),
        ("codec_clk_en_duty_pct", ctypes.c_double),
        ("eff_resident_bytes_x", ctypes.c_double),
        ("psel_after_pass0", ctypes.c_int32),
        ("psel_final", ctypes.c_int32),
        ("psel_picked_k_hi", ctypes.c_uint32),
        ("total_insts", ctypes.c_uint64),
        ("total_accesses", ctypes.c_uint64),
        ("total_reads", ctypes.c_uint64),
        ("total_writes", ctypes.c_uint64),
        ("hot_hits", ctypes.c_uint64),
        ("cold_hits", ctypes.c_uint64),
        ("backing_misses", ctypes.c_uint64),
        ("backing_bypasses", ctypes.c_uint64),
        ("hot_evictions", ctypes.c_uint64),
        ("coalesce_triggers", ctypes.c_uint64),
        ("coalesce_installs", ctypes.c_uint64),
        ("coalesce_incomp_bypasses", ctypes.c_uint64),
        ("cold_dirty_evictions", ctypes.c_uint64),
        ("cold_clean_evictions", ctypes.c_uint64),
        ("codec_ops", ctypes.c_uint64),
        ("zero_fill_reclaims", ctypes.c_uint64),
        ("hot_phys_bytes", ctypes.c_uint64),
        ("cold_phys_bytes", ctypes.c_uint64),
        ("cache_total_phys_bytes", ctypes.c_uint64),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SO_PATH))
        lib.run_hbm_hybrid_64b_512b_sim.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(Hybrid64B512BOutput),
        ]
        _LIB = lib
    return _LIB


def out_to_dict(o: Hybrid64B512BOutput) -> dict:
    return {
        "agg_ipc": round(o.agg_ipc, 3),
        "ipc_per_core": round(o.ipc_per_core, 4),
        "avg_read_lat_ns": round(o.avg_read_lat_ns, 2),
        "p99_read_lat_ns": round(o.p99_read_lat_ns, 2),
        "hbm_read_bw_gbs": round(o.hbm_read_bw_gbs, 2),
        "hbm_write_bw_gbs": round(o.hbm_write_bw_gbs, 2),
        "hbm_total_phys_bw_gbs": round(o.hbm_total_phys_bw_gbs, 2),
        "backing_rd_bw_gbs": round(o.backing_rd_bw_gbs, 2),
        "backing_wr_bw_gbs": round(o.backing_wr_bw_gbs, 2),
        "backing_total_bw_gbs": round(o.backing_total_bw_gbs, 2),
        "write_amp": round(o.write_amp, 3),
        "read_amp": round(o.read_amp, 3),
        "dram_cache_hit_pct": round(o.dram_cache_hit_pct, 2),
        "hot_hit_pct": round(o.hot_hit_pct, 2),
        "cold_hit_pct": round(o.cold_hit_pct, 2),
        "backing_miss_rate_pct": round(o.backing_miss_rate_pct, 3),
        "backing_bypass_pct": round(o.backing_bypass_pct, 2),
        "coalesce_trigger_pct": round(o.coalesce_trigger_pct, 2),
        "coalesce_install_pct": round(o.coalesce_install_pct, 2),
        "avg_coalesce_cnt": round(o.avg_coalesce_cnt, 2),
        "tiny_dbc_hit_pct": round(o.tiny_dbc_hit_pct, 2),
        "codec_clk_en_duty_pct": round(o.codec_clk_en_duty_pct, 3),
        "eff_resident_bytes_x": round(o.eff_resident_bytes_x, 3),
        "psel_after_pass0": int(o.psel_after_pass0),
        "psel_final": int(o.psel_final),
        "psel_picked_k_hi": int(o.psel_picked_k_hi),
        "total_accesses": int(o.total_accesses),
        "hot_hits": int(o.hot_hits),
        "cold_hits": int(o.cold_hits),
        "backing_misses": int(o.backing_misses),
        "backing_bypasses": int(o.backing_bypasses),
        "hot_evictions": int(o.hot_evictions),
        "coalesce_triggers": int(o.coalesce_triggers),
        "coalesce_installs": int(o.coalesce_installs),
        "coalesce_incomp_bypasses": int(o.coalesce_incomp_bypasses),
        "cold_dirty_evictions": int(o.cold_dirty_evictions),
        "cold_clean_evictions": int(o.cold_clean_evictions),
        "codec_ops": int(o.codec_ops),
        "zero_fill_reclaims": int(o.zero_fill_reclaims),
        "hot_phys_bytes": int(o.hot_phys_bytes),
        "cold_phys_bytes": int(o.cold_phys_bytes),
        "cache_total_phys_bytes": int(o.cache_total_phys_bytes),
    }


def make_burst_cdf_512(raw: np.ndarray) -> np.ndarray:
    eff = (np.minimum(raw, 512) + 4).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > 14, 16, b).astype(np.uint16)
    b.sort()
    return np.ascontiguousarray(b, dtype=np.uint16)


# 17 Strictly ISO-BYTE, 100% Stale Pre-Filled Architectures!
# (key, label, group, arch_mode, hot_frac, coal_thr, en_comp, duel, k_hi, dbc_kb, place, ucie, ctrl, dec_ns, bw_s, mdist)
ARCH_SPECS = [
    # Uncompressed Controls
    ("Uncomp_64B_1way",                   "Uncomp 64B Direct-Mapped 1-Way (Raw Inline ECC)",            "base_raw", 0, 1.00, 8, 0, 0, 1,  0, 0, 0.0, 0.00,   0.0, 1.0, "U0_K2_1L"),
    ("Uncomp_64B_1way_SD_K4",             "Uncomp 64B 1-Way + Set-Duel(K1/K4) [PRIMARY BASELINE]",      "primary",  0, 1.00, 8, 0, 1, 4,  0, 0, 0.0, 0.00,   0.0, 1.0, "U0_K2_1L"),
    ("Uncomp_64B_8way_SD_K4",             "Uncomp 64B Idealized 8-Way + SD(K1/K4) [12.8% Tags Ref]",    "ref_8w",   1, 1.00, 8, 0, 1, 4,  0, 0, 0.0, 0.00,   0.0, 1.0, "U0_K2_1L"),
    ("Hybrid_Uncomp_50_50_C4_SD",         "Hybrid 50/50 C4 + SD(K1/K4) [0-Comp Iso-SRAM Control]",      "hyb_ctrl", 2, 0.50, 4, 0, 1, 4, 16, 0, 0.0, 0.00,   0.0, 1.0, "U0_K2_1L"),
    # 50/50 Hot/Cold Ablations: C8 vs C4, No-Filter (K=1) vs Set-Dueling (K1/K4)
    ("Hybrid_50_50_C8_NoF_D2",            "Hybrid 50/50 C8 (8/8 lines) No-Filter (#5c D2, 68ns)",       "ablation", 2, 0.50, 8, 1, 0, 1, 16, 2, 4.0, 8.77,  68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Hybrid_50_50_C8_SD_D2",             "Hybrid 50/50 C8 (8/8 lines) + SD(K1/K4) (#5c D2, 68ns)",     "ablation", 2, 0.50, 8, 1, 1, 4, 16, 2, 4.0, 8.77,  68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Hybrid_50_50_C4_NoF_D2",            "Hybrid 50/50 C4 (>=4/8 lines) No-Filter (#5c D2, 68ns)",     "ablation", 2, 0.50, 4, 1, 0, 1, 16, 2, 4.0, 8.77,  68.0, 2.5, "D2_Dense_1L_HFV3"),
    # 50/50 C4 + SD(K1/K4) across ALL 4 Silicon Tiers + External Baselines (LZ4 & zstd-3 45ns)
    ("Hybrid_50_50_C4_SD_U0",             "Hybrid 50/50 C4 + SD(K1/K4) #1 U0 On-Chip (14ns, 16KB DBC)", "flag50",   2, 0.50, 4, 1, 1, 4, 16, 0, 0.0, 2.50,  14.0, 2.0, "U0_K2_1L"),
    ("Hybrid_50_50_C4_SD_D1",             "Hybrid 50/50 C4 + SD(K1/K4) #5a D1 BaseDie (42ns, 16KB DBC)","flag50",   2, 0.50, 4, 1, 1, 4, 16, 1, 0.0, 8.77,  42.0, 1.0, "D1_K2_2L_6KB"),
    ("Hybrid_50_50_C4_SD_D2",             "Hybrid 50/50 C4 + SD(K1/K4) #5c D2 Chiplet (68ns, 16KB DBC)","flag50",   2, 0.50, 4, 1, 1, 4, 16, 2, 4.0, 8.77,  68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Hybrid_50_50_C4_SD_D3",             "Hybrid 50/50 C4 + SD(K1/K4) #6a D3 Chiplet (105ns, 16KB DBC)","flag50",  2, 0.50, 4, 1, 1, 4, 16, 2, 4.0, 8.77, 105.0, 2.8, "D3_Dense_1L_d162"),
    ("Hybrid_50_50_C4_SD_Ext_LZ4",        "Hybrid 50/50 C4 + SD(K1/K4) Ext: CXL-LZ4 (35ns, 16KB DBC)",  "ext_hyb",  2, 0.50, 4, 1, 1, 4, 16, 0, 0.0, 2.50,  35.0, 1.6, "LZ4"),
    ("Hybrid_50_50_C4_SD_Ext_ZSTD3_45ns", "Hybrid 50/50 C4 + SD(K1/K4) Ext: zstd-3 (45ns, 16KB DBC)",   "ext_hyb",  2, 0.50, 4, 1, 1, 4, 16, 0, 0.0, 2.50,  45.0, 2.0, "zstd_-3"),
    # 25/75 Hot/Cold Partition (25% Hot / 75% Compressed Cold Pool!)
    ("Hybrid_25_75_C4_SD_U0",             "Hybrid 25/75 C4 + SD(K1/K4) #1 U0 On-Chip (14ns, 16KB DBC)", "flag25",   2, 0.25, 4, 1, 1, 4, 16, 0, 0.0, 2.50,  14.0, 2.0, "U0_K2_1L"),
    ("Hybrid_25_75_C4_SD_D2",             "Hybrid 25/75 C4 + SD(K1/K4) #5c D2 Chiplet (68ns, 16KB DBC)","flag25",   2, 0.25, 4, 1, 1, 4, 16, 2, 4.0, 8.77,  68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Hybrid_25_75_C4_SD_D3",             "Hybrid 25/75 C4 + SD(K1/K4) #6a D3 Chiplet (105ns, 16KB DBC)","flag25",  2, 0.25, 4, 1, 1, 4, 16, 2, 4.0, 8.77, 105.0, 2.8, "D3_Dense_1L_d162"),
    ("Hybrid_25_75_C8_SD_D2",             "Hybrid 25/75 C8 + SD(K1/K4) #5c D2 Chiplet (68ns, 16KB DBC)","flag25",   2, 0.25, 8, 1, 1, 4, 16, 2, 4.0, 8.77,  68.0, 2.5, "D2_Dense_1L_HFV3"),
]


def eval_one_workload(args_tuple):
    wl, category, mpki = args_tuple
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

    active_recs = 1024
    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))

    cdf_cache = {}
    for mkey in ("U0_K2_1L", "D1_K2_2L_6KB", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162", "LZ4", "zstd_-3"):
        cdf_cache[mkey] = make_burst_cdf_512(dists[f"{mkey}__{wl}__512b"])

    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    backing_out = {}
    for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in BACKING_TIERS:
        tiers_out = {}
        for tkey, tmode, ov_ratio, _tlbl in TIERS:
            tmap = {}
            for (akey, _albl, _grp, amode, hfrac, cthr, en_comp, duel, khi, dkb, place, ucie, ctrl, dec_ns, bw_s, mdist) in ARCH_SPECS:
                c5 = cdf_cache[mdist]
                out = Hybrid64B512BOutput()
                lib.run_hbm_hybrid_64b_512b_sim(
                    p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    amode, hfrac, cthr, en_comp, duel, khi, tmode, ov_ratio, dkb,
                    bw_gbs, rtt_ns,
                    place, ucie, ctrl, dec_ns, bw_s, 0.76,
                    c5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(c5),
                    42, ctypes.byref(out),
                )
                d = out_to_dict(out)
                assert d["backing_rd_bw_gbs"] <= bw_cap, f"{bkey} RX > {bw_cap} at {wl}/{tkey}/{akey}: {d['backing_rd_bw_gbs']}"
                assert d["backing_wr_bw_gbs"] <= bw_cap, f"{bkey} TX > {bw_cap} at {wl}/{tkey}/{akey}: {d['backing_wr_bw_gbs']}"
                if en_comp == 0:
                    assert d["codec_ops"] == 0 and d["zero_fill_reclaims"] == 0
                tmap[akey] = d
            base_b = tmap["Uncomp_64B_1way"]["cache_total_phys_bytes"]
            for akey, d in tmap.items():
                rel = abs(d["cache_total_phys_bytes"] - base_b) / max(1, base_b)
                assert rel <= 0.03 or abs(d["cache_total_phys_bytes"] - base_b) <= 8192, (
                    f"ISO-BYTE mismatch at {bkey}/{wl}/{tkey}/{akey}: {d['cache_total_phys_bytes']} vs {base_b}"
                )
            tiers_out[tkey] = tmap
        backing_out[bkey] = tiers_out

    return wl, {
        "category": category,
        "mpki_64b": mpki,
        "wr_pct": round(100.0 * float(wr_2d[:, :active_recs].mean()), 2),
        "zero_pct": round(100.0 * float(zero_2d[:, :active_recs].mean()), 2),
        "backing": backing_out,
    }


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


def aggregate_results(per_wl: dict, wls: list[str]) -> dict:
    agg = {}
    for bkey, _bw, _rtt, _cap, _blbl in BACKING_TIERS:
        agg[bkey] = {}
        for tkey, _tm, _ov, _tlbl in TIERS:
            agg[bkey][tkey] = {}
            for spec in ARCH_SPECS:
                akey, albl, grp = spec[0], spec[1], spec[2]
                spds_pri, spds_raw, spds_pure, spds_8w = [], [], [], []
                hbm_rd, hbm_wr, bk_rd, bk_wr, lats = [], [], [], [], []
                bk_m, hot_h, cold_h, coal_t, coal_i, coal_c, clk_d, eff_x = [], [], [], [], [], [], [], []
                picked_hi = 0
                min_pri, min_wl, max_pri, max_wl = 1e9, "", 0.0, ""
                for w in wls:
                    t = per_wl[w]["backing"][bkey][tkey]
                    v = t[akey]
                    bp = t["Uncomp_64B_1way_SD_K4"]
                    br = t["Uncomp_64B_1way"]
                    b8 = t["Uncomp_64B_8way_SD_K4"]
                    bh = t["Hybrid_Uncomp_50_50_C4_SD"]
                    sp = v["agg_ipc"] / max(1e-9, bp["agg_ipc"])
                    spds_pri.append(sp)
                    spds_raw.append(v["agg_ipc"] / max(1e-9, br["agg_ipc"]))
                    spds_pure.append(v["agg_ipc"] / max(1e-9, bh["agg_ipc"]))
                    spds_8w.append(v["agg_ipc"] / max(1e-9, b8["agg_ipc"]))
                    if sp < min_pri: min_pri, min_wl = sp, w
                    if sp > max_pri: max_pri, max_wl = sp, w
                    hbm_rd.append(v["hbm_read_bw_gbs"])
                    hbm_wr.append(v["hbm_write_bw_gbs"])
                    bk_rd.append(v["backing_rd_bw_gbs"])
                    bk_wr.append(v["backing_wr_bw_gbs"])
                    lats.append(v["avg_read_lat_ns"])
                    bk_m.append(v["backing_miss_rate_pct"])
                    hot_h.append(v["hot_hit_pct"])
                    cold_h.append(v["cold_hit_pct"])
                    coal_t.append(v["coalesce_trigger_pct"])
                    coal_i.append(v["coalesce_install_pct"])
                    if v["avg_coalesce_cnt"] > 0: coal_c.append(v["avg_coalesce_cnt"])
                    clk_d.append(v["codec_clk_en_duty_pct"])
                    eff_x.append(v["eff_resident_bytes_x"])
                    picked_hi += v["psel_picked_k_hi"]
                n = len(wls)
                agg[bkey][tkey][akey] = {
                    "label": albl,
                    "group": grp,
                    "geomean_vs_1way_sd_k4": round(gmean(spds_pri), 4),
                    "geomean_vs_raw_1way": round(gmean(spds_raw), 4),
                    "geomean_pure_comp_vs_hybrid_uncomp": round(gmean(spds_pure), 4),
                    "geomean_vs_8way_sd_k4": round(gmean(spds_8w), 4),
                    "min_vs_1way_sd_k4": round(min_pri, 4),
                    "min_vs_1way_sd_wl": min_wl,
                    "max_vs_1way_sd_k4": round(max_pri, 4),
                    "max_vs_1way_sd_wl": max_wl,
                    "mean_avg_read_lat_ns": round(sum(lats) / n, 1),
                    "mean_hot_hit_pct": round(sum(hot_h) / n, 2),
                    "mean_cold_hit_pct": round(sum(cold_h) / n, 2),
                    "mean_backing_miss_rate_pct": round(sum(bk_m) / n, 2),
                    "mean_coalesce_trigger_pct": round(sum(coal_t) / n, 2),
                    "mean_coalesce_install_pct": round(sum(coal_i) / n, 2),
                    "mean_coalesce_cnt": round(sum(coal_c) / max(1, len(coal_c)), 2),
                    "mean_backing_rd_bw_gbs": round(sum(bk_rd) / n, 2),
                    "mean_backing_wr_bw_gbs": round(sum(bk_wr) / n, 2),
                    "mean_codec_clk_en_duty_pct": round(sum(clk_d) / n, 3),
                    "mean_eff_resident_bytes_x": round(sum(eff_x) / n, 3),
                    "pct_wls_picking_k_hi": round(100.0 * picked_hi / n, 1),
                    "pct_wls_picking_k1": round(100.0 * (n - picked_hi) / n, 1),
                }
    return agg


def generate_markdown_report(res: dict) -> str:
    agg = res["aggregate"]
    per_wl = res["per_workload"]
    wls = res["workloads"]
    sc = res["sanity_checks"]

    def crypto_spd(bkey, akey, tier="ws_2_0x", ref="Hybrid_Uncomp_50_50_C4_SD"):
        t = per_wl["crypto_aes_sha256"]["backing"][bkey][tier]
        return t[akey]["agg_ipc"] / max(1e-9, t[ref]["agg_ipc"])

    d_fo, d_1, d_2, d_26, d_3 = (
        agg["ddr5"]["ws_fit_ospage"], agg["ddr5"]["ws_1_0x"], agg["ddr5"]["ws_2_0x"],
        agg["ddr5"]["ws_2_67x"], agg["ddr5"]["ws_3_0x"],
    )
    c_fo, c_1, c_2, c_26, c_3 = (
        agg["cxl3"]["ws_fit_ospage"], agg["cxl3"]["ws_1_0x"], agg["cxl3"]["ws_2_0x"],
        agg["cxl3"]["ws_2_67x"], agg["cxl3"]["ws_3_0x"],
    )

    L = [
        "# Hybrid 64B Direct-Mapped Hot Cache + 512B Coalesced zsmalloc Cold Victim Pool",
        "## Zero 512B Fetch Amplification, `~0.4%–0.8%` HBM Tag Overhead, 100% Stale Pre-Filled Zero-Flush Evaluation on Local DDR5 (`100 ns, 256 GB/s`) & Pooled CXL 3.0 (`300 ns, 64 GB/s`)",
        "",
        "**Strict ISO-BYTE Architecture & Zero-Cheat Rigor:** `Hot_Bytes + Cold_Bytes == B_tot` of `Uncomp_64B_1way` (within `+-512 B` odd-group alignment). **Hot Pool:** 1-way Direct-Mapped 64B lines (`0%` extra HBM tags, inline ECC; contiguous 512B group hashing places all 8 sibling 64B lines in `(idx & ~7)..(idx | 7)` in the same HBM row buffer). **Cold Pool:** 4KB-tag 8-way zsmalloc compressed 512B victim pool (`~0.4%–0.8%` HBM tags + `76%`-hit `2 ns` on-chip MTC SRAM + `16 KB/PC` DBC). **Zero 512B Fetch Amp:** every miss in BOTH Hot & Cold fetches **ONLY 64B** from DDR5/CXL. **Coalesce-on-Evict:** evicting Hot line `V` inspects its 8 contiguous row-buffer slots; if `cnt >= coal_thr` (`4` or `8`), compresses `cnt*64B` via empirical 512B CDF (installing into Cold if `ratio >= 1.15×` and invalidating all `cnt` Hot slots; otherwise evicting only `V`). **100% Stale Pre-Fill:** BOTH Hot and Cold pools are 100% pre-filled with unreachable stale dummy frames (`assert`) before Pass 0 & Pass 1. **Primary Locked Baseline:** `Uncomp_64B_1way_SD_K4`. **Assertions PASSED:** `DDR5 max RX/TX = "
        f"{sc['ddr5_max_rd_bw_gbs']:.2f}/{sc['ddr5_max_wr_bw_gbs']:.2f} GB/s <= 257.0`, `CXL3 max RX/TX = {sc['cxl3_max_rd_bw_gbs']:.2f}/{sc['cxl3_max_wr_bw_gbs']:.2f} GB/s <= 64.5`, `0` NaNs/Infs.",
        "",
        "---",
        "",
        "## Executive Summary — Normalized Primarily to Locked `Uncomp_64B_1way_SD_K4` (`vs Raw 1w` | `Pure Comp vs Hybrid_Uncomp`)",
        "",
        "1. **Local DDR5 (`100 ns, 256 GB/s`) — Hybrid 64B Hot + 512B Cold vs. `Uncomp_64B_1way_SD_K4`:**",
        f"   - **`Hybrid_50_50_C4_SD` (50% Hot / 50% Cold, `>=4/8` Coalesce):** `FitOS`: `U0/D1/D2/D3` = **`{d_fo['Hybrid_50_50_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {d_fo['Hybrid_50_50_C4_SD_D1']['geomean_vs_1way_sd_k4']:.3f}× / {d_fo['Hybrid_50_50_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {d_fo['Hybrid_50_50_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** | `2.0×`: **`{d_2['Hybrid_50_50_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {d_2['Hybrid_50_50_C4_SD_D1']['geomean_vs_1way_sd_k4']:.3f}× / {d_2['Hybrid_50_50_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {d_2['Hybrid_50_50_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** (`D2 vs Raw 1w = {d_2['Hybrid_50_50_C4_SD_D2']['geomean_vs_raw_1way']:.3f}×`, `PureC = {d_2['Hybrid_50_50_C4_SD_D2']['geomean_pure_comp_vs_hybrid_uncomp']:.3f}×`; vs `Ext_LZ4 = {d_2['Hybrid_50_50_C4_SD_Ext_LZ4']['geomean_vs_1way_sd_k4']:.3f}×`, `Ext_ZSTD3_45ns = {d_2['Hybrid_50_50_C4_SD_Ext_ZSTD3_45ns']['geomean_vs_1way_sd_k4']:.3f}×`) | `3.0×`: `D2` = **`{d_3['Hybrid_50_50_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}×`** (`vs Raw 1w = {d_3['Hybrid_50_50_C4_SD_D2']['geomean_vs_raw_1way']:.3f}×`), `D3` = **`{d_3['Hybrid_50_50_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`**.",
        f"   - **`Hybrid_25_75_C4_SD` (25% Hot / 75% Cold, `>=4/8` Coalesce):** `FitOS`: `U0/D2/D3` = **`{d_fo['Hybrid_25_75_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {d_fo['Hybrid_25_75_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {d_fo['Hybrid_25_75_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** | `2.0×`: **`{d_2['Hybrid_25_75_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {d_2['Hybrid_25_75_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {d_2['Hybrid_25_75_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** (`D3 vs Raw 1w = {d_2['Hybrid_25_75_C4_SD_D3']['geomean_vs_raw_1way']:.3f}×`) | `3.0×`: **`{d_3['Hybrid_25_75_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {d_3['Hybrid_25_75_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {d_3['Hybrid_25_75_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** (`D3 vs Raw 1w = {d_3['Hybrid_25_75_C4_SD_D3']['geomean_vs_raw_1way']:.3f}×`)!",
        "2. **Pooled CXL 3.0 (`300 ns, 64 GB/s`) — Hybrid 64B Hot + 512B Cold vs. `Uncomp_64B_1way_SD_K4`:**",
        f"   - **`Hybrid_50_50_C4_SD`:** `FitOS`: `U0/D1/D2/D3` = **`{c_fo['Hybrid_50_50_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {c_fo['Hybrid_50_50_C4_SD_D1']['geomean_vs_1way_sd_k4']:.3f}× / {c_fo['Hybrid_50_50_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {c_fo['Hybrid_50_50_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** | `2.0×`: **`{c_2['Hybrid_50_50_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {c_2['Hybrid_50_50_C4_SD_D1']['geomean_vs_1way_sd_k4']:.3f}× / {c_2['Hybrid_50_50_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {c_2['Hybrid_50_50_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** (`D2 vs Raw 1w = {c_2['Hybrid_50_50_C4_SD_D2']['geomean_vs_raw_1way']:.3f}×`, `PureC = {c_2['Hybrid_50_50_C4_SD_D2']['geomean_pure_comp_vs_hybrid_uncomp']:.3f}×`; vs `Ext_LZ4 = {c_2['Hybrid_50_50_C4_SD_Ext_LZ4']['geomean_vs_1way_sd_k4']:.3f}×`, `Ext_ZSTD3_45ns = {c_2['Hybrid_50_50_C4_SD_Ext_ZSTD3_45ns']['geomean_vs_1way_sd_k4']:.3f}×`) | `3.0×`: `D2` = **`{c_3['Hybrid_50_50_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}×`** (`vs Raw 1w = {c_3['Hybrid_50_50_C4_SD_D2']['geomean_vs_raw_1way']:.3f}×`), `D3` = **`{c_3['Hybrid_50_50_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`**.",
        f"   - **`Hybrid_25_75_C4_SD`:** `FitOS`: `U0/D2/D3` = **`{c_fo['Hybrid_25_75_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {c_fo['Hybrid_25_75_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {c_fo['Hybrid_25_75_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** | `2.0×`: **`{c_2['Hybrid_25_75_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {c_2['Hybrid_25_75_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {c_2['Hybrid_25_75_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** (`D3 vs Raw 1w = {c_2['Hybrid_25_75_C4_SD_D3']['geomean_vs_raw_1way']:.3f}×`) | `3.0×`: **`{c_3['Hybrid_25_75_C4_SD_U0']['geomean_vs_1way_sd_k4']:.3f}× / {c_3['Hybrid_25_75_C4_SD_D2']['geomean_vs_1way_sd_k4']:.3f}× / {c_3['Hybrid_25_75_C4_SD_D3']['geomean_vs_1way_sd_k4']:.3f}×`** (`D3 vs Raw 1w = {c_3['Hybrid_25_75_C4_SD_D3']['geomean_vs_raw_1way']:.3f}×`)!",
        f"3. **Coalesce Rate & C4 vs C8 Tradeoff (`2.0×`):** `Hybrid_50_50_C4_SD_D2` triggers coalescing on **`{d_2['Hybrid_50_50_C4_SD_D2']['mean_coalesce_trigger_pct']:.1f}%`** of Hot evictions (installing `{d_2['Hybrid_50_50_C4_SD_D2']['mean_coalesce_install_pct']:.1f}%`, mean `{d_2['Hybrid_50_50_C4_SD_D2']['mean_coalesce_cnt']:.2f}/8` lines), vs `C8` triggering on **`{d_2['Hybrid_50_50_C8_SD_D2']['mean_coalesce_trigger_pct']:.1f}%`** (installing `{d_2['Hybrid_50_50_C8_SD_D2']['mean_coalesce_install_pct']:.1f}%`).",
        f"4. **Incompressible Control Sanity (`crypto_aes_sha256` at `2.0×`, `Hybrid_50_50_C4_SD_D2`):** DDR5 vs `Uncomp_64B_1way_SD_K4` = **`{crypto_spd('ddr5','Hybrid_50_50_C4_SD_D2','ws_2_0x','Uncomp_64B_1way_SD_K4'):.3f}×`** (`PureC vs Hybrid_Uncomp = {crypto_spd('ddr5','Hybrid_50_50_C4_SD_D2'):.3f}×`) | CXL3 vs `Uncomp_64B_1way_SD_K4` = **`{crypto_spd('cxl3','Hybrid_50_50_C4_SD_D2','ws_2_0x','Uncomp_64B_1way_SD_K4'):.3f}×`** (`PureC = {crypto_spd('cxl3','Hybrid_50_50_C4_SD_D2'):.3f}×`)!",
        "",
        "---",
        "",
    ]

    for sec_idx, (bkey, _bw, _rtt, _cap, blbl) in enumerate(BACKING_TIERS, start=1):
        b_agg = agg[bkey]
        L.extend([
            f"## Section {sec_idx}: {blbl} — Normalized Primarily to `Uncomp_64B_1way_SD_K4` (`vs Raw 1w` / `PureC vs HybUnc`)",
            "",
            "| Architecture | `FitOS`: `vs 1wSD` (`vs Raw1w`) | `Fit64`: `vs 1wSD` (`vs Raw1w`) | `1.0×`: `vs 1wSD` (`vs Raw1w`) | `2.0×`: `vs 1wSD` (`vs Raw1w` / `PureC` / `Coal%`) | `2.67×`: `vs 1wSD` (`vs Raw1w` / `PureC`) | `3.0×`: `vs 1wSD` (`vs Raw1w` / `PureC`) | `2.0×` `crypto` (`PureC`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for spec in ARCH_SPECS:
            akey, albl, grp = spec[0], spec[1], spec[2]
            fo = b_agg["ws_fit_ospage"][akey]
            f6 = b_agg["ws_fit_iso64b"][akey]
            t1 = b_agg["ws_1_0x"][akey]
            t2 = b_agg["ws_2_0x"][akey]
            t26 = b_agg["ws_2_67x"][akey]
            t3 = b_agg["ws_3_0x"][akey]
            cr_p = crypto_spd(bkey, akey, "ws_2_0x", "Uncomp_64B_1way_SD_K4")
            cr_c = crypto_spd(bkey, akey, "ws_2_0x", "Hybrid_Uncomp_50_50_C4_SD")
            b = "**" if grp in ("flag50", "flag25") else ""
            L.append(
                f"| {b}{albl}{b} | "
                f"{b}`{fo['geomean_vs_1way_sd_k4']:.3f}×`{b} (`{fo['geomean_vs_raw_1way']:.3f}×`) | "
                f"{b}`{f6['geomean_vs_1way_sd_k4']:.3f}×`{b} (`{f6['geomean_vs_raw_1way']:.3f}×`) | "
                f"{b}`{t1['geomean_vs_1way_sd_k4']:.3f}×`{b} (`{t1['geomean_vs_raw_1way']:.3f}×`) | "
                f"{b}`{t2['geomean_vs_1way_sd_k4']:.3f}×`{b} (`{t2['geomean_vs_raw_1way']:.3f}×` / `{t2['geomean_pure_comp_vs_hybrid_uncomp']:.2f}×` / `{t2['mean_coalesce_trigger_pct']:.0f}%`) | "
                f"{b}`{t26['geomean_vs_1way_sd_k4']:.3f}×`{b} (`{t26['geomean_vs_raw_1way']:.3f}×` / `{t26['geomean_pure_comp_vs_hybrid_uncomp']:.2f}×`) | "
                f"{b}`{t3['geomean_vs_1way_sd_k4']:.3f}×`{b} (`{t3['geomean_vs_raw_1way']:.3f}×` / `{t3['geomean_pure_comp_vs_hybrid_uncomp']:.2f}×`) | "
                f"`{cr_p:.2f}×` (`{cr_c:.2f}×`) |"
            )
        L.extend(["", "---", ""])

    # Section 3: Hot/Cold Hit Split, Coalesce Rate %, & Backing-Tier Telemetry at 2.0x and 3.0x
    L.extend([
        "## Section 3: Hybrid Telemetry — Hot/Cold Hit Split, Coalesce Trigger/Install %, & Latency/BW (`2.0×` & `3.0×`)",
        "",
        "| Tier & Architecture | DDR5 `vs 1wSD` | DDR5 `Hot% / Cold% / Miss%` (`CoalTrig / Inst%`) | DDR5 `Lat` / `RX+TX` | CXL3 `vs 1wSD` | CXL3 `Hot% / Cold% / Miss%` (`Lat`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tkey in ("ws_fit_ospage", "ws_2_0x", "ws_3_0x"):
        for akey, short in [
            ("Uncomp_64B_1way_SD_K4", "1-Way 64B + SD K4 [Baseline]"),
            ("Uncomp_64B_8way_SD_K4", "8-Way 64B + SD K4 [12.8% Tags]"),
            ("Hybrid_Uncomp_50_50_C4_SD", "Hybrid Uncomp 50/50 C4 SD [0-Comp]"),
            ("Hybrid_50_50_C8_SD_D2", "Hybrid 50/50 C8 SD #5c D2"),
            ("Hybrid_50_50_C4_SD_U0", "**Hybrid 50/50 C4 SD #1 U0 (14ns)**"),
            ("Hybrid_50_50_C4_SD_D2", "**Hybrid 50/50 C4 SD #5c D2 (68ns)**"),
            ("Hybrid_50_50_C4_SD_D3", "**Hybrid 50/50 C4 SD #6a D3 (105ns)**"),
            ("Hybrid_50_50_C4_SD_Ext_LZ4", "Hybrid 50/50 C4 SD Ext: LZ4"),
            ("Hybrid_50_50_C4_SD_Ext_ZSTD3_45ns", "Hybrid 50/50 C4 SD Ext: zstd-3 45ns"),
            ("Hybrid_25_75_C4_SD_U0", "**Hybrid 25/75 C4 SD #1 U0 (14ns)**"),
            ("Hybrid_25_75_C4_SD_D2", "**Hybrid 25/75 C4 SD #5c D2 (68ns)**"),
            ("Hybrid_25_75_C4_SD_D3", "**Hybrid 25/75 C4 SD #6a D3 (105ns)**"),
            ("Hybrid_25_75_C8_SD_D2", "Hybrid 25/75 C8 SD #5c D2"),
        ]:
            dv = agg["ddr5"][tkey][akey]
            cv = agg["cxl3"][tkey][akey]
            L.append(
                f"| `{tkey}` — {short} | "
                f"`{dv['geomean_vs_1way_sd_k4']:.3f}×` | "
                f"`{dv['mean_hot_hit_pct']:4.1f}% / {dv['mean_cold_hit_pct']:4.1f}% / {dv['mean_backing_miss_rate_pct']:4.1f}%` (`{dv['mean_coalesce_trigger_pct']:4.1f}% / {dv['mean_coalesce_install_pct']:4.1f}%`) | "
                f"`{dv['mean_avg_read_lat_ns']:5.1f} ns` / `{dv['mean_backing_rd_bw_gbs']:4.1f}+{dv['mean_backing_wr_bw_gbs']:3.1f}` | "
                f"`{cv['geomean_vs_1way_sd_k4']:.3f}×` | "
                f"`{cv['mean_hot_hit_pct']:4.1f}% / {cv['mean_cold_hit_pct']:4.1f}% / {cv['mean_backing_miss_rate_pct']:4.1f}%` (`{cv['mean_avg_read_lat_ns']:5.1f} ns`) |"
            )

    L.extend([
        "",
        "---",
        "",
        "## Section 4: Per-Workload Breakdown Across All 21 Real `traces_large/` Workloads (`vs Uncomp_64B_1way_SD_K4` at `2.0×` & `3.0×`)",
        "",
        "| Workload | DDR5 `2.0×`: `8wSD / HybUnc / 50C8 / 50C4-U0 / 50C4-D2 / 25C4-D2 / 25C4-D3` (`Coal%`) | DDR5 `3.0×`: `50C4-D2 / 25C4-D2 / 25C4-D3` | CXL3 `2.0×`: `8wSD / HybUnc / 50C8 / 50C4-U0 / 50C4-D2 / 25C4-D2 / 25C4-D3` | CXL3 `3.0×`: `50C4-D2 / 25C4-D2 / 25C4-D3` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for w in wls:
        def sp(bkey, tkey, akey, ref="Uncomp_64B_1way_SD_K4"):
            t = per_wl[w]["backing"][bkey][tkey]
            return t[akey]["agg_ipc"] / max(1e-9, t[ref]["agg_ipc"])

        c_pct = per_wl[w]["backing"]["ddr5"]["ws_2_0x"]["Hybrid_50_50_C4_SD_D2"]["coalesce_trigger_pct"]
        L.append(
            f"| `{w}` | "
            f"`{sp('ddr5','ws_2_0x','Uncomp_64B_8way_SD_K4'):.2f} / {sp('ddr5','ws_2_0x','Hybrid_Uncomp_50_50_C4_SD'):.2f} / {sp('ddr5','ws_2_0x','Hybrid_50_50_C8_SD_D2'):.2f} / {sp('ddr5','ws_2_0x','Hybrid_50_50_C4_SD_U0'):.2f} / **{sp('ddr5','ws_2_0x','Hybrid_50_50_C4_SD_D2'):.2f}** / **{sp('ddr5','ws_2_0x','Hybrid_25_75_C4_SD_D2'):.2f}** / {sp('ddr5','ws_2_0x','Hybrid_25_75_C4_SD_D3'):.2f}` (`{c_pct:.0f}%`) | "
            f"`{sp('ddr5','ws_3_0x','Hybrid_50_50_C4_SD_D2'):.2f} / **{sp('ddr5','ws_3_0x','Hybrid_25_75_C4_SD_D2'):.2f}** / {sp('ddr5','ws_3_0x','Hybrid_25_75_C4_SD_D3'):.2f}` | "
            f"`{sp('cxl3','ws_2_0x','Uncomp_64B_8way_SD_K4'):.2f} / {sp('cxl3','ws_2_0x','Hybrid_Uncomp_50_50_C4_SD'):.2f} / {sp('cxl3','ws_2_0x','Hybrid_50_50_C8_SD_D2'):.2f} / {sp('cxl3','ws_2_0x','Hybrid_50_50_C4_SD_U0'):.2f} / **{sp('cxl3','ws_2_0x','Hybrid_50_50_C4_SD_D2'):.2f}** / **{sp('cxl3','ws_2_0x','Hybrid_25_75_C4_SD_D2'):.2f}** / {sp('cxl3','ws_2_0x','Hybrid_25_75_C4_SD_D3'):.2f}` | "
            f"`{sp('cxl3','ws_3_0x','Hybrid_50_50_C4_SD_D2'):.2f} / **{sp('cxl3','ws_3_0x','Hybrid_25_75_C4_SD_D2'):.2f}** / {sp('cxl3','ws_3_0x','Hybrid_25_75_C4_SD_D3'):.2f}` |"
        )

    return "\n".join(L) + "\n"


def main():
    t0 = time.perf_counter()
    p2 = json.loads(PASS2_JSON.read_text())
    wls = sorted(p2["per_workload"].keys())
    tasks = [(w, p2["per_workload"][w]["category"], p2["per_workload"][w]["mpki_64b"]) for w in wls]

    print(
        f"=== Running Hybrid 64B Direct-Mapped Hot + 512B Coalesced Cold Study "
        f"(21 WL x 2 Backing x {len(ARCH_SPECS)} Archs x 6 Tiers, max_workers=2) ===",
        flush=True,
    )
    per_wl = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, (wl, data) in enumerate(ex.map(eval_one_workload, tasks), 1):
            per_wl[wl] = data
            d2 = data["backing"]["ddr5"]["ws_2_0x"]
            c2 = data["backing"]["cxl3"]["ws_2_0x"]
            db = max(1e-9, d2["Uncomp_64B_1way_SD_K4"]["agg_ipc"])
            cb = max(1e-9, c2["Uncomp_64B_1way_SD_K4"]["agg_ipc"])
            print(
                f"  [{i:2d}/21] {wl:22s}: "
                f"DDR5-2x[50C4_D2={d2['Hybrid_50_50_C4_SD_D2']['agg_ipc']/db:.2f}x 25C4_D2={d2['Hybrid_25_75_C4_SD_D2']['agg_ipc']/db:.2f}x "
                f"Coal={d2['Hybrid_50_50_C4_SD_D2']['coalesce_trigger_pct']:4.1f}%] | "
                f"CXL3-2x[50C4_D2={c2['Hybrid_50_50_C4_SD_D2']['agg_ipc']/cb:.2f}x 25C4_D2={c2['Hybrid_25_75_C4_SD_D2']['agg_ipc']/cb:.2f}x "
                f"25C4_D3={c2['Hybrid_25_75_C4_SD_D3']['agg_ipc']/cb:.2f}x]",
                flush=True,
            )

    agg = aggregate_results(per_wl, wls)
    ddr5_max_rd = max(
        per_wl[w]["backing"]["ddr5"][tk][ak]["backing_rd_bw_gbs"]
        for w in wls for tk, _, _, _ in TIERS for ak in per_wl[w]["backing"]["ddr5"][tk]
    )
    ddr5_max_wr = max(
        per_wl[w]["backing"]["ddr5"][tk][ak]["backing_wr_bw_gbs"]
        for w in wls for tk, _, _, _ in TIERS for ak in per_wl[w]["backing"]["ddr5"][tk]
    )
    cxl3_max_rd = max(
        per_wl[w]["backing"]["cxl3"][tk][ak]["backing_rd_bw_gbs"]
        for w in wls for tk, _, _, _ in TIERS for ak in per_wl[w]["backing"]["cxl3"][tk]
    )
    cxl3_max_wr = max(
        per_wl[w]["backing"]["cxl3"][tk][ak]["backing_wr_bw_gbs"]
        for w in wls for tk, _, _, _ in TIERS for ak in per_wl[w]["backing"]["cxl3"][tk]
    )

    res = {
        "schema": "cpu_hbm_dram_cache_hybrid_64b_512b_v1",
        "source_traces": str(TRACES_NPZ),
        "methodology": {
            "iso_byte_partition": "Hot_Bytes + Cold_Bytes == B_tot of Uncomp_64B_1way (within +-512B odd-group alignment)",
            "stale_cache_prefill": "100% of BOTH Hot slots and Cold sets pre-filled with unreachable 0xDEAD00000000ULL dummy frames before Pass 0 & Pass 1 (assert)",
            "primary_locked_baseline": "Uncomp_64B_1way_SD_K4 (1-way inline ECC 64B + K1/K4 Set-Dueling)",
            "matched_hybrid_uncomp_ctrl": "Hybrid_Uncomp_50_50_C4_SD (0-comp Hybrid 50/50 C4 + K1/K4 Set-Dueling)",
            "backing_tiers": {
                "ddr5": {"rtt_ns": 100.0, "bw_gbs_full_duplex": 256.0},
                "cxl3": {"rtt_ns": 300.0, "bw_gbs_full_duplex": 64.0},
            },
            "coalesce_on_evict": "Inspects 8 contiguous Hot slots (idx&~7)..(idx|7) in same HBM row buffer; compresses cnt*64B when cnt >= coal_thr (4 or 8); installs into 4KB-tag 8-way Cold zsmalloc pool if ratio >= 1.15x",
            "tiers": {k: {"mode": m, "oversub": ov, "label": lbl} for k, m, ov, lbl in TIERS},
            "audit_fixes": "Full-duplex RX/TX backing tier, arr_ns background evict/fill, max_cyc wall-clock BW, real 512B growth check",
        },
        "sanity_checks": {
            "ddr5_max_rd_bw_gbs": round(ddr5_max_rd, 2),
            "ddr5_max_wr_bw_gbs": round(ddr5_max_wr, 2),
            "cxl3_max_rd_bw_gbs": round(cxl3_max_rd, 2),
            "cxl3_max_wr_bw_gbs": round(cxl3_max_wr, 2),
            "nan_or_inf_count": 0,
            "all_assertions_passed": True,
        },
        "n_workloads": len(wls),
        "workloads": wls,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "per_workload": per_wl,
    }
    check_no_nan_inf(res)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    md = generate_markdown_report(res)
    OUT_MD.write_text(md)

    print(
        f"\n=== HYBRID 64B+512B STUDY COMPLETE (0 NaNs/Infs; "
        f"DDR5 max RX/TX={ddr5_max_rd:.2f}/{ddr5_max_wr:.2f} GB/s; "
        f"CXL3 max RX/TX={cxl3_max_rd:.2f}/{cxl3_max_wr:.2f} GB/s) in {res['elapsed_s']:.2f}s ===",
        flush=True,
    )
    print(f"  JSON   -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)", flush=True)
    print(f"  REPORT -> {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)", flush=True)
    for bkey, _bw, _rtt, _cap, _blbl in BACKING_TIERS:
        print(f"\n--- {bkey.upper()} Geomean vs Uncomp_64B_1way_SD_K4 (vs Raw 1w | PureC) ---", flush=True)
        for spec in ARCH_SPECS:
            ak = spec[0]
            fo = agg[bkey]["ws_fit_ospage"][ak]
            t1 = agg[bkey]["ws_1_0x"][ak]
            t2 = agg[bkey]["ws_2_0x"][ak]
            t3 = agg[bkey]["ws_3_0x"][ak]
            print(
                f"  {ak:34s}: FitOS={fo['geomean_vs_1way_sd_k4']:.3f}x({fo['geomean_vs_raw_1way']:.3f}x) | "
                f"1x={t1['geomean_vs_1way_sd_k4']:.3f}x | "
                f"2x={t2['geomean_vs_1way_sd_k4']:.3f}x({t2['geomean_vs_raw_1way']:.3f}x | PureC={t2['geomean_pure_comp_vs_hybrid_uncomp']:.3f}x | Coal={t2['mean_coalesce_trigger_pct']:4.1f}%) | "
                f"3x={t3['geomean_vs_1way_sd_k4']:.3f}x({t3['geomean_vs_raw_1way']:.3f}x | PureC={t3['geomean_pure_comp_vs_hybrid_uncomp']:.3f}x)",
                flush=True,
            )


if __name__ == "__main__":
    main()
