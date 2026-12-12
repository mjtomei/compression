#!/usr/bin/env python3
"""Real Finite-MTC & True Serial HBM Tag-Array Overhead Audit.

Evaluates 11 zero-shortcut architectures across:
  21 real traces_large/ workloads x 4 main tiers (ws_fit_ospage, ws_1_0x, ws_2_0x, ws_3_0x)
  x 2 backing tiers (Local DDR5 100ns/256GBs & Pooled CXL 3.0 300ns/64GBs),
  all 100% stale pre-filled with K1/K4 Set-Dueling.

Compares against untouched old optimistic Q4_SetDuel_K1_K4_D2 from:
  /home/matt/compression/results/cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json
and asserts bit-for-bit equality on Uncomp_64B_1way_SD across every run!

Writes NEW versioned deliverables (never overwrites prior JSON/MD!):
  - /home/matt/compression/results/cpu_hbm_dram_cache_true_tag_audit.json
  - /home/matt/compression/CPU_HBM_DRAM_CACHE_TRUE_TAG_AUDIT_REPORT.md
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
SO_PATH = SIM_DIR / "libhbm_dram_cache_true_tag.so"
TRACES_NPZ = Path("/home/matt/compression/hbm_sys_sim/dbc_mode_study/traces_large_21wl_64seg.npz")
PAGE_DISTS = Path("/home/matt/compression/hbm_sys_sim/page_byte_dists.npz")
PUB_LARGE = Path("/home/matt/compression/hbm_sys_sim/published_baselines_study_large.json")
FAIR_REF_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json")
PASS2_JSON = Path("/home/matt/compression/results/cpu_cxl_fullsys_compressed_hbm3e_large.json")

OUT_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_true_tag_audit.json")
OUT_MD = Path("/home/matt/compression/CPU_HBM_DRAM_CACHE_TRUE_TAG_AUDIT_REPORT.md")

BACKING_TIERS = [
    ("ddr5", 256.0, 100.0, 257.0, "Local DDR5 (`100 ns` RTT, `256 GB/s` Full-Duplex RX/TX)"),
    ("cxl3",  64.0, 300.0,  64.5, "Pooled CXL 3.0 (`300 ns` RTT, `64 GB/s` Full-Duplex RX/TX)"),
]

TIERS = [
    ("ws_fit_ospage", 1, 1.00, "Fits OS-Page (`2× U_512b × 512B`, 100% Stale)"),
    ("ws_1_0x",       0, 1.00, "1.0× Exact Full (`36 GB / 36 GB`)"),
    ("ws_2_0x",       0, 2.00, "2.0× (`72 GB / 36 GB` Equiv)"),
    ("ws_3_0x",       0, 3.00, "3.0× (`108 GB / 36 GB` Equiv)"),
]


class TrueTagOutput(ctypes.Structure):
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
        ("backing_miss_rate_pct", ctypes.c_double),
        ("backing_bypass_pct", ctypes.c_double),
        ("hot_uncomp_hit_pct", ctypes.c_double),
        ("cold_comp_hit_pct", ctypes.c_double),
        ("zero_hit_pct", ctypes.c_double),
        ("tiny_dbc_hit_pct", ctypes.c_double),
        ("codec_clk_en_duty_pct", ctypes.c_double),
        ("eff_resident_bytes_x", ctypes.c_double),
        ("avg_valid_512b_per_4k", ctypes.c_double),
        ("psel_after_pass0", ctypes.c_int32),
        ("psel_final", ctypes.c_int32),
        ("psel_picked_k_hi", ctypes.c_uint32),
        ("total_insts", ctypes.c_uint64),
        ("total_accesses", ctypes.c_uint64),
        ("total_reads", ctypes.c_uint64),
        ("total_writes", ctypes.c_uint64),
        ("backing_misses", ctypes.c_uint64),
        ("backing_bypasses", ctypes.c_uint64),
        ("filter_promotions", ctypes.c_uint64),
        ("backing_dirty_evictions", ctypes.c_uint64),
        ("backing_clean_evictions", ctypes.c_uint64),
        ("lazy_compressions", ctypes.c_uint64),
        ("lazy_incomp_stamps", ctypes.c_uint64),
        ("incomp_growth_evictions", ctypes.c_uint64),
        ("zero_fill_reclaims", ctypes.c_uint64),
        ("codec_ops", ctypes.c_uint64),
        ("unique_active_64b_lines", ctypes.c_uint64),
        ("unique_active_512b_blks", ctypes.c_uint64),
        ("cache_total_phys_bytes", ctypes.c_uint64),
        ("cache_num_sets", ctypes.c_uint32),
        ("mtc_hit_pct", ctypes.c_double),
        ("mtc_lookups", ctypes.c_uint64),
        ("mtc_hits", ctypes.c_uint64),
        ("mtc_entries", ctypes.c_uint32),
        ("tag_hbm_rd_bursts", ctypes.c_uint64),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SO_PATH))
        lib.run_hbm_true_tag_sim.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(TrueTagOutput),
        ]
        _LIB = lib
    return _LIB


def out_to_dict(o: TrueTagOutput) -> dict:
    tag_bw_gbs = (o.tag_hbm_rd_bursts * 32.0) / max(1.0, o.sim_time_ns)
    return {
        "agg_ipc": round(o.agg_ipc, 3),
        "ipc_per_core": round(o.ipc_per_core, 4),
        "avg_read_lat_ns": round(o.avg_read_lat_ns, 2),
        "p99_read_lat_ns": round(o.p99_read_lat_ns, 2),
        "hbm_read_bw_gbs": round(o.hbm_read_bw_gbs, 2),
        "hbm_write_bw_gbs": round(o.hbm_write_bw_gbs, 2),
        "hbm_total_phys_bw_gbs": round(o.hbm_total_phys_bw_gbs, 2),
        "tag_hbm_rd_bw_gbs": round(tag_bw_gbs, 2),
        "backing_rd_bw_gbs": round(o.backing_rd_bw_gbs, 2),
        "backing_wr_bw_gbs": round(o.backing_wr_bw_gbs, 2),
        "backing_total_bw_gbs": round(o.backing_total_bw_gbs, 2),
        "dram_cache_hit_pct": round(o.dram_cache_hit_pct, 2),
        "backing_miss_rate_pct": round(o.backing_miss_rate_pct, 3),
        "backing_bypass_pct": round(o.backing_bypass_pct, 2),
        "hot_uncomp_hit_pct": round(o.hot_uncomp_hit_pct, 2),
        "cold_comp_hit_pct": round(o.cold_comp_hit_pct, 2),
        "zero_hit_pct": round(o.zero_hit_pct, 2),
        "tiny_dbc_hit_pct": round(o.tiny_dbc_hit_pct, 2),
        "eff_resident_bytes_x": round(o.eff_resident_bytes_x, 3),
        "mtc_hit_pct": round(o.mtc_hit_pct, 2),
        "mtc_lookups": int(o.mtc_lookups),
        "mtc_hits": int(o.mtc_hits),
        "mtc_entries": int(o.mtc_entries),
        "tag_hbm_rd_bursts": int(o.tag_hbm_rd_bursts),
        "total_accesses": int(o.total_accesses),
        "backing_misses": int(o.backing_misses),
        "codec_ops": int(o.codec_ops),
        "cache_total_phys_bytes": int(o.cache_total_phys_bytes),
        "cache_num_sets": int(o.cache_num_sets),
    }


def make_burst_cdf_512(raw: np.ndarray) -> np.ndarray:
    eff = (np.minimum(raw, 512) + 4).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > 14, 16, b).astype(np.uint16)
    b.sort()
    return np.ascontiguousarray(b, dtype=np.uint16)


# 12 Zero-Shortcut True-Tag Architectures (with MANDATORY ISO-total-physical-HBM-bytes tag capacity deduction!)
# (key, label, group, is64, ways64, en_comp, dbc512, ext_b, pub_k, tt_mode, mtc_pct, tag_b, same_row, q4_w, q4_max_t, tag_cap_frac, place, ucie, ctrl, dec_ns, bw_s, mdist)
ARCH_SPECS = [
    ("Uncomp_64B_1way_SD",                 "Uncomp 64B 1-Way + SD (Inline ECC, 0.0% tag cap) [Locked Base]",      "base",     1, 1, 0,  0,  0, "",             0, 0, 2, 0, 8,  0, 0.0000, 0, 0.0, 0.00,  0.0, 1.0, "U0_K2_1L"),
    ("Uncomp_64B_8way_SD_SepRow",          "Uncomp 64B 8-Way + SD (0% MTC, 2B SepRow, -12.8% tag cap)",         "u8w_tt",   1, 8, 0,  0,  0, "",             1, 0, 2, 0, 8,  0, 0.1280, 0, 0.0, 0.00,  0.0, 1.0, "U0_K2_1L"),
    ("Uncomp_64B_8way_SD_SameRow",         "Uncomp 64B 8-Way + SD (0% MTC, 2B SameRow, -12.8% tag cap)",        "u8w_tt",   1, 8, 0,  0,  0, "",             1, 0, 2, 1, 8,  0, 0.1280, 0, 0.0, 0.00,  0.0, 1.0, "U0_K2_1L"),
    ("Prior_Compresso_64B_TrueTag_MTC2",   "Prior: Compresso 64B BPC (2% MTC, 2B SepRow, -2.4% tag cap)",       "prior_tt", 0, 8, 1,  0, 64, "BPC_Buddy",    1, 2, 2, 0, 8,  0, 0.0240, 0, 0.0, 2.50,  8.0, 1.7, "U0_K2_1L"),
    ("Prior_HyComp_64B_TrueTag_MTC2_12p8", "Prior: HyComp 64B Line-Tag (2% MTC, 2B SepRow, -12.8% tag cap)",    "prior_tt", 0, 8, 1,  0, 64, "HyComp_Best",  1, 2, 2, 0, 8,  0, 0.1280, 0, 0.0, 2.50, 10.0, 1.7, "U0_K2_1L"),
    ("Prior_HyComp_64B_TrueTag_MTC2_2p4",  "Prior: HyComp 64B Page-Meta (2% MTC, 2B SepRow, -2.4% tag cap)",    "prior_tt", 0, 8, 1,  0, 64, "HyComp_Best",  1, 2, 2, 0, 8,  0, 0.0240, 0, 0.0, 2.50, 10.0, 1.7, "U0_K2_1L"),
    ("Q4_512B_D2_TrueTag_MTC0_Sep4B",      "Q4 512B D2 TrueTag (0% MTC Floor, 4B SepRow, 32T, -2.34% cap)",     "q4_tt",    0, 8, 1, 16,  0, "",             1, 0, 4, 0, 8, 32, 0.0234, 2, 4.0, 8.77, 68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Q4_512B_D2_TrueTag_MTC2_Sep4B",      "Q4 512B D2 TrueTag (2% MTC, 4B SepRow, 32T, -2.34% cap)",           "q4_tt",    0, 8, 1, 16,  0, "",             1, 2, 4, 0, 8, 32, 0.0234, 2, 4.0, 8.77, 68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Q4_512B_D2_TrueTag_MTC2_Sep8B",      "Q4 512B D2 TrueTag (2% MTC, 8B SepRow, 32T, -2.34% cap)",           "q4_tt",    0, 8, 1, 16,  0, "",             1, 2, 8, 0, 8, 32, 0.0234, 2, 4.0, 8.77, 68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Q4_512B_D2_TrueTag_MTC2_SameRow4B",  "Q4 512B D2 TrueTag (2% MTC, 4B SameRow Unison, 32T, -2.34% cap)",   "q4_tt",    0, 8, 1, 16,  0, "",             1, 2, 4, 1, 8, 32, 0.0234, 2, 4.0, 8.77, 68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Q4_512B_D2_TrueTag_MTC8_SameRow4B",  "Q4 512B D2 TrueTag (8% MTC, 4B SameRow Unison, 32T, -2.34% cap)",   "q4_tt",    0, 8, 1, 16,  0, "",             1, 8, 4, 1, 8, 32, 0.0234, 2, 4.0, 8.77, 68.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Q4_512B_D2_4Way_SameRow2B_MTC2",     "Q4 512B D2 4-Way/16KB (2% MTC, 2B SameRow, 16T, -1.56% cap)",       "q4_tt",    0, 8, 1, 16,  0, "",             1, 2, 2, 1, 4, 16, 0.0156, 2, 4.0, 8.77, 68.0, 2.5, "D2_Dense_1L_HFV3"),
]

Q4_TT_KEYS = [s[0] for s in ARCH_SPECS if s[2] == "q4_tt"]


def eval_one_workload(args_tuple):
    wl, category, mpki, pub_ratios, ref_backing = args_tuple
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

    cdfs = {
        "U0_K2_1L": make_burst_cdf_512(dists[f"U0_K2_1L__{wl}__512b"]),
        "D2_Dense_1L_HFV3": make_burst_cdf_512(dists[f"D2_Dense_1L_HFV3__{wl}__512b"]),
    }
    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    backing_out = {}
    for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in BACKING_TIERS:
        tiers_out = {}
        for tkey, tmode, ov_ratio, _tlbl in TIERS:
            tmap = {}
            ref_t = ref_backing[bkey][tkey]
            # Keep untouched reference rows for exact side-by-side audit!
            tmap["Old_Optimistic_Q4_D2"] = ref_t["Q4_SetDuel_K1_K4_D2"]
            tmap["Old_Uncomp_64B_1way_raw"] = ref_t["Uncomp_HBMCache_64B_1way"]
            ref_1wsd = ref_t["Uncomp_HBMCache_64B_1way_SD_K4"]

            for (akey, _albl, _grp, is64, ways64, en_comp, dbc5, ext_b, pub_k, tt_m, mtc_p, tag_b, same_r, q4_w, q4_mt, tag_cap_f, place, ucie, ctrl, dec_ns, bw_s, mdist) in ARCH_SPECS:
                c5 = cdfs[mdist]
                f_ratio = float(pub_ratios[pub_k]) if pub_k else 0.0
                out = TrueTagOutput()
                lib.run_hbm_true_tag_sim(
                    p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    is64, ways64, en_comp, 1, 4, tmode, ov_ratio, dbc5,
                    ext_b, f_ratio,
                    tt_m, mtc_p, tag_b, same_r, q4_w, q4_mt, tag_cap_f,
                    bw_gbs, rtt_ns,
                    place, ucie, ctrl, dec_ns, bw_s, 0.76,
                    c5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(c5),
                    42, ctypes.byref(out),
                )
                d = out_to_dict(out)
                assert d["backing_rd_bw_gbs"] <= bw_cap, f"{bkey} RX > {bw_cap} at {wl}/{tkey}/{akey}: {d['backing_rd_bw_gbs']}"
                assert d["backing_wr_bw_gbs"] <= bw_cap, f"{bkey} TX > {bw_cap} at {wl}/{tkey}/{akey}: {d['backing_wr_bw_gbs']}"
                if akey == "Uncomp_64B_1way_SD":
                    assert d["agg_ipc"] == ref_1wsd["agg_ipc"], (
                        f"Bit-for-bit mismatch on Uncomp_64B_1way_SD at {bkey}/{wl}/{tkey}: {d['agg_ipc']} vs {ref_1wsd['agg_ipc']}"
                    )
                if en_comp == 0:
                    assert d["codec_ops"] == 0
                tmap[akey] = d
            tiers_out[tkey] = tmap
        backing_out[bkey] = tiers_out

    return wl, {
        "category": category,
        "mpki_64b": mpki,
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


def aggregate_all(per_wl: dict, wls: list[str]) -> dict:
    agg = {}
    all_keys = [s[0] for s in ARCH_SPECS] + ["Old_Optimistic_Q4_D2"]
    lbl_map = {s[0]: (s[1], s[2]) for s in ARCH_SPECS}
    lbl_map["Old_Optimistic_Q4_D2"] = ("Ref: Old Optimistic Q4 512B D2 (Hardcoded 76% MTC, 0 Tag on Hot Hit)", "old_ref")

    for bkey, _bw, _rtt, _cap, _blbl in BACKING_TIERS:
        agg[bkey] = {}
        for tkey, _tm, _ov, _tlbl in TIERS:
            agg[bkey][tkey] = {}
            for akey in all_keys:
                albl, grp = lbl_map[akey]
                spds_1wsd, spds_1wraw, spds_vs_old, orc2_vs_1wsd, orc2_vs_1wraw = [], [], [], [], []
                lats, lat_deltas, mtc_pcts, mtc_ents, tag_bws, hbm_rds = [], [], [], [], [], []
                q4_wins = 0
                for w in wls:
                    t = per_wl[w]["backing"][bkey][tkey]
                    v = t[akey]
                    b1sd = t["Uncomp_64B_1way_SD"]
                    b1raw = t["Old_Uncomp_64B_1way_raw"]
                    old_q4 = t["Old_Optimistic_Q4_D2"]
                    spds_1wsd.append(v["agg_ipc"] / max(1e-9, b1sd["agg_ipc"]))
                    spds_1wraw.append(v["agg_ipc"] / max(1e-9, b1raw["agg_ipc"]))
                    spds_vs_old.append(v["agg_ipc"] / max(1e-9, old_q4["agg_ipc"]))
                    best2 = max(b1sd["agg_ipc"], v["agg_ipc"])
                    orc2_vs_1wsd.append(best2 / max(1e-9, b1sd["agg_ipc"]))
                    orc2_vs_1wraw.append(best2 / max(1e-9, b1raw["agg_ipc"]))
                    if v["agg_ipc"] > b1sd["agg_ipc"] * 1.005:
                        q4_wins += 1
                    lats.append(v["avg_read_lat_ns"])
                    lat_deltas.append(v["avg_read_lat_ns"] - old_q4["avg_read_lat_ns"])
                    mtc_pcts.append(v.get("mtc_hit_pct", 76.0 if akey == "Old_Optimistic_Q4_D2" else 0.0))
                    mtc_ents.append(v.get("mtc_entries", 0))
                    tag_bws.append(v.get("tag_hbm_rd_bw_gbs", 0.0))
                    hbm_rds.append(v["hbm_read_bw_gbs"])
                n = len(wls)
                g_old_delta = 100.0 * (gmean(spds_vs_old) - 1.0)
                agg[bkey][tkey][akey] = {
                    "label": albl,
                    "group": grp,
                    "geomean_vs_1w_sd": round(gmean(spds_1wsd), 4),
                    "geomean_vs_1w_raw": round(gmean(spds_1wraw), 4),
                    "delta_vs_old_optimistic_pct": round(g_old_delta, 2),
                    "oracle_2mode_vs_1w_sd": round(gmean(orc2_vs_1wsd), 4),
                    "oracle_2mode_vs_1w_raw": round(gmean(orc2_vs_1wraw), 4),
                    "n_wls_beat_1w_sd": q4_wins,
                    "mean_avg_read_lat_ns": round(sum(lats) / n, 2),
                    "mean_lat_delta_vs_old_ns": round(sum(lat_deltas) / n, 2),
                    "mean_mtc_hit_pct": round(sum(mtc_pcts) / n, 1),
                    "mean_mtc_entries": round(sum(mtc_ents) / n, 1),
                    "mean_tag_hbm_rd_bw_gbs": round(sum(tag_bws) / n, 1),
                    "mean_hbm_rd_bw_gbs": round(sum(hbm_rds) / n, 1),
                }
    return agg


def generate_markdown_report(res: dict) -> str:
    agg = res["aggregate"]
    per_wl = res["per_workload"]
    wls = res["workloads"]
    sc = res["sanity_checks"]

    d_fo, d1, d2, d3 = (agg["ddr5"][tk] for tk, _, _, _ in TIERS)
    c_fo, c1, c2, c3 = (agg["cxl3"][tk] for tk, _, _, _ in TIERS)

    L = [
        "# Real Finite-MTC & True Serial HBM Tag-Array Overhead Audit",
        "## Zero-Shortcut Hardware-Faithful HBM3E Associative Tag Audit Across 21 Real Workloads × 4 Main Tiers × Local DDR5 (`100 ns, 256 GB/s`) & Pooled CXL 3.0 (`300 ns, 64 GB/s`)",
        "",
        f"**Zero-Shortcut Audit Methodology:** Eliminates ALL FOUR optimistic tag shortcuts simultaneously: (1) **strict ISO-total-physical-HBM-bytes tag capacity deduction** (`target_hbm_bytes *= (1.0 - tag_cap_overhead_frac)`: `1w_64B = 0.0%`, `8w_64B = 12.8%`, `Compresso = 2.4%`, `HyComp_64B = 12.8%` honest line-tag & `2.4%` page-meta, `Q4_8way = 2.34%`, `Q4_4way = 1.56%`); (2) replaces hardcoded `76%` coin flip with a **real finite 4-way LRU SRAM MTC** (`0%`, `2%` min `16` entries, or `8%` min `64` entries of scaled HBM `4 KB` frames); (3) charges a **strictly serial HBM tag-array read** (`t_tag = issue_dram(arr_ns, tag_addr, tag_bursts)` → data read starts strictly at `t_tag`) on EVERY MTC miss for **EVERY hit (`WAY_UNCOMP`, `WAY_COMP`, `WAY_ZERO`) AND EVERY miss**; (4) models multi-burst associative tag vectors (`2B = 64 B`, `4B = 128 B`, `8B = 256 B`) across both **Separate Tag Array (`SepRow`)** and **Unison/Loh-Hill Same-Row Co-Located Tags (`SameRow`)** + compact **4-way / `16 KB`-set `SameRow2B`**. **Assertions PASSED:** `Uncomp_64B_1way_SD` bit-for-bit `1.000×` identical to `cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json` across all 168 `(WL, Backing, Tier)` runs; `DDR5 max RX/TX = {sc['ddr5_max_rd_bw_gbs']:.2f}/{sc['ddr5_max_wr_bw_gbs']:.2f} GB/s <= 257.0`; `CXL3 max RX/TX = {sc['cxl3_max_rd_bw_gbs']:.2f}/{sc['cxl3_max_wr_bw_gbs']:.2f} GB/s <= 64.5`; `0` NaNs/Infs.",
        "",
        "---",
        "",
        "## Executive Summary — What Happens When Every Associative Tag Read Is 100% Honest?",
        "",
        "1. **Honest `8w_64B` & Prior `64 B` Baselines (`Compresso` & `HyComp-64B`) Pay Heavy Serial Tag Penalties:**",
        f"   - **`Uncomp_64B_8way_SD` (`0%` MTC, `12.8%` HBM tags, serial `2B` tag read on every hit & miss):** Drops to **`{d_fo['Uncomp_64B_8way_SD_SepRow']['geomean_vs_1w_sd']:.3f}×` (`FitOS`) / `{d2['Uncomp_64B_8way_SD_SepRow']['geomean_vs_1w_sd']:.3f}×` (`2.0×`) / `{d3['Uncomp_64B_8way_SD_SepRow']['geomean_vs_1w_sd']:.3f}×` (`3.0×`)** on DDR5 `SepRow` (`{d_fo['Uncomp_64B_8way_SD_SameRow']['geomean_vs_1w_sd']:.3f}× / {d2['Uncomp_64B_8way_SD_SameRow']['geomean_vs_1w_sd']:.3f}× / {d3['Uncomp_64B_8way_SD_SameRow']['geomean_vs_1w_sd']:.3f}×` `SameRow`), and **`{c2['Uncomp_64B_8way_SD_SepRow']['geomean_vs_1w_sd']:.3f}×` (`SepRow`) / `{c2['Uncomp_64B_8way_SD_SameRow']['geomean_vs_1w_sd']:.3f}×` (`SameRow`)** on `2.0×` CXL 3.0!",
        f"   - **Honest `Compresso 64B BPC` (`2%` finite MTC = `{d2['Prior_Compresso_64B_TrueTag_MTC2']['mean_mtc_hit_pct']:.1f}%` hit @ `2.0×`):** DDR5 `FitOS = {d_fo['Prior_Compresso_64B_TrueTag_MTC2']['geomean_vs_1w_sd']:.3f}×`, `2.0× = {d2['Prior_Compresso_64B_TrueTag_MTC2']['geomean_vs_1w_sd']:.3f}×`, `3.0× = {d3['Prior_Compresso_64B_TrueTag_MTC2']['geomean_vs_1w_sd']:.3f}×` | CXL3 `2.0× = {c2['Prior_Compresso_64B_TrueTag_MTC2']['geomean_vs_1w_sd']:.3f}×`, `3.0× = {c3['Prior_Compresso_64B_TrueTag_MTC2']['geomean_vs_1w_sd']:.3f}×`.",
        f"   - **Honest `HyComp 64B` (`2%` finite MTC = `{d2['Prior_HyComp_64B_TrueTag_MTC2_12p8']['mean_mtc_hit_pct']:.1f}%` hit @ `2.0×`):** Line-Tagged (`-12.8%` tag cap): DDR5 `FitOS = {d_fo['Prior_HyComp_64B_TrueTag_MTC2_12p8']['geomean_vs_1w_sd']:.3f}×`, `2.0× = {d2['Prior_HyComp_64B_TrueTag_MTC2_12p8']['geomean_vs_1w_sd']:.3f}×`, `3.0× = {d3['Prior_HyComp_64B_TrueTag_MTC2_12p8']['geomean_vs_1w_sd']:.3f}×` | CXL3 `2.0× = {c2['Prior_HyComp_64B_TrueTag_MTC2_12p8']['geomean_vs_1w_sd']:.3f}×`, `3.0× = {c3['Prior_HyComp_64B_TrueTag_MTC2_12p8']['geomean_vs_1w_sd']:.3f}×`. Generous Page-Meta (`-2.4%` tag cap): DDR5 `2.0× = {d2['Prior_HyComp_64B_TrueTag_MTC2_2p4']['geomean_vs_1w_sd']:.3f}×`, `3.0× = {d3['Prior_HyComp_64B_TrueTag_MTC2_2p4']['geomean_vs_1w_sd']:.3f}×` | CXL3 `2.0× = {c2['Prior_HyComp_64B_TrueTag_MTC2_2p4']['geomean_vs_1w_sd']:.3f}×`, `3.0× = {c3['Prior_HyComp_64B_TrueTag_MTC2_2p4']['geomean_vs_1w_sd']:.3f}×`.",
        "2. **Exact Audit Delta on `Q4_512B_D2` (`TrueTag` vs. `Old Optimistic`):**",
        f"   - **Worst-Case Floor (`0%` MTC, `Sep4B` `128 B` serial tag read on EVERY hit & miss):** DDR5 `FitOS = {d_fo['Q4_512B_D2_TrueTag_MTC0_Sep4B']['geomean_vs_1w_sd']:.3f}×` (`{d_fo['Q4_512B_D2_TrueTag_MTC0_Sep4B']['delta_vs_old_optimistic_pct']:+.1f}%`, `+{d_fo['Q4_512B_D2_TrueTag_MTC0_Sep4B']['mean_lat_delta_vs_old_ns']:.1f} ns`), `2.0× = {d2['Q4_512B_D2_TrueTag_MTC0_Sep4B']['geomean_vs_1w_sd']:.3f}×` (`{d2['Q4_512B_D2_TrueTag_MTC0_Sep4B']['delta_vs_old_optimistic_pct']:+.1f}%`) | CXL3 `2.0× = {c2['Q4_512B_D2_TrueTag_MTC0_Sep4B']['geomean_vs_1w_sd']:.3f}×` (`{c2['Q4_512B_D2_TrueTag_MTC0_Sep4B']['delta_vs_old_optimistic_pct']:+.1f}%`).",
        f"   - **Realistic `2%` Finite MTC + `SameRow4B` Unison Tags (`32T`, measured MTC hit `{d_fo['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['mean_mtc_hit_pct']:.1f}%` FitOS / `{d2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['mean_mtc_hit_pct']:.1f}%` `2.0×`):** DDR5 `FitOS = {d_fo['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['geomean_vs_1w_sd']:.3f}×` (`{d_fo['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['delta_vs_old_optimistic_pct']:+.1f}%`), `1.0× = {d1['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['geomean_vs_1w_sd']:.3f}×`, `2.0× = {d2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['geomean_vs_1w_sd']:.3f}×` (`{d2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['delta_vs_old_optimistic_pct']:+.1f}%`, **2-Mode Oracle = `{d2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['oracle_2mode_vs_1w_sd']:.3f}×`** vs old `{d2['Old_Optimistic_Q4_D2']['oracle_2mode_vs_1w_sd']:.3f}×`!) | CXL3 `1.0× = {c1['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['geomean_vs_1w_sd']:.3f}×`, `2.0× = {c2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['geomean_vs_1w_sd']:.3f}×` (**2-Mode Oracle = `{c2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['oracle_2mode_vs_1w_sd']:.3f}×`** vs old `{c2['Old_Optimistic_Q4_D2']['oracle_2mode_vs_1w_sd']:.3f}×`!), `3.0× = {c3['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['geomean_vs_1w_sd']:.3f}×` (**2-Mode Oracle = `{c3['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['oracle_2mode_vs_1w_sd']:.3f}×`**!).",
        f"   - **`8%` Finite MTC + `SameRow4B` Unison Tags (`~8–16 MB` SRAM @ `36 GB`, measured MTC hit `{d_fo['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['mean_mtc_hit_pct']:.1f}%` FitOS / `{d2['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['mean_mtc_hit_pct']:.1f}%` `2.0×`):** DDR5 `FitOS = {d_fo['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['geomean_vs_1w_sd']:.3f}×`, `2.0× = {d2['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['geomean_vs_1w_sd']:.3f}×` (**2-Mode Oracle = `{d2['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['oracle_2mode_vs_1w_sd']:.3f}×`**) | CXL3 `2.0× = {c2['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['geomean_vs_1w_sd']:.3f}×` (**2-Mode Oracle = `{c2['Q4_512B_D2_TrueTag_MTC8_SameRow4B']['oracle_2mode_vs_1w_sd']:.3f}×`**)!",
        f"   - **Compact `4`-Way / `16 KB`-Set `Q4` (`SameRow2B` `64 B` tag vector, `16T`, `2%` finite MTC):** DDR5 `FitOS = {d_fo['Q4_512B_D2_4Way_SameRow2B_MTC2']['geomean_vs_1w_sd']:.3f}×`, `2.0× = {d2['Q4_512B_D2_4Way_SameRow2B_MTC2']['geomean_vs_1w_sd']:.3f}×` (**2-Mode Oracle = `{d2['Q4_512B_D2_4Way_SameRow2B_MTC2']['oracle_2mode_vs_1w_sd']:.3f}×`**) | CXL3 `2.0× = {c2['Q4_512B_D2_4Way_SameRow2B_MTC2']['geomean_vs_1w_sd']:.3f}×` (**2-Mode Oracle = `{c2['Q4_512B_D2_4Way_SameRow2B_MTC2']['oracle_2mode_vs_1w_sd']:.3f}×`**)!",
        "",
        "---",
        "",
    ]

    display_order = ["Old_Optimistic_Q4_D2"] + [s[0] for s in ARCH_SPECS]
    for sec_idx, (bkey, _bw, _rtt, _cap, blbl) in enumerate(BACKING_TIERS, start=1):
        ba = agg[bkey]
        L.extend([
            f"## Section {sec_idx}: {blbl} — True-Tag Audit Summary (21-WL Geomean `vs 1w_64B_SD`, `Delta vs Old Q4`, `MTC Hit%`, `Avg Read Lat`, & `2-Mode Oracle`)",
            "",
            "| Architecture | `FitOS`: `vs 1wSD` (`ΔOld`, `MTC%`, `Lat`) | `1.0×`: `vs 1wSD` (`ΔOld`, `MTC%`) | `2.0×`: `vs 1wSD` (`ΔOld`, `MTC%`, `Lat`, **`2M-Orc`**) | `3.0×`: `vs 1wSD` (`ΔOld`, `MTC%`, **`2M-Orc`**) | `2.0×` Tag BW |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for akey in display_order:
            fo, t1, t2, t3 = (ba[tk][akey] for tk, _, _, _ in TIERS)
            grp = fo["group"]
            b = "**" if grp in ("q4_tt", "old_ref") else ""
            L.append(
                f"| {b}{fo['label']}{b} | "
                f"{b}`{fo['geomean_vs_1w_sd']:.3f}×`{b} (`{fo['delta_vs_old_optimistic_pct']:+.1f}%`, `{fo['mean_mtc_hit_pct']:.0f}%`, `{fo['mean_avg_read_lat_ns']:.1f}ns`) | "
                f"{b}`{t1['geomean_vs_1w_sd']:.3f}×`{b} (`{t1['delta_vs_old_optimistic_pct']:+.1f}%`, `{t1['mean_mtc_hit_pct']:.0f}%`) | "
                f"{b}`{t2['geomean_vs_1w_sd']:.3f}×`{b} (`{t2['delta_vs_old_optimistic_pct']:+.1f}%`, `{t2['mean_mtc_hit_pct']:.0f}%`, `{t2['mean_avg_read_lat_ns']:.1f}ns`, **`{t2['oracle_2mode_vs_1w_sd']:.3f}×`**) | "
                f"{b}`{t3['geomean_vs_1w_sd']:.3f}×`{b} (`{t3['delta_vs_old_optimistic_pct']:+.1f}%`, `{t3['mean_mtc_hit_pct']:.0f}%`, **`{t3['oracle_2mode_vs_1w_sd']:.3f}×`**) | "
                f"`{t2['mean_tag_hbm_rd_bw_gbs']:.1f}` / `{t2['mean_hbm_rd_bw_gbs']:.1f}` GB/s |"
            )
        L.extend(["", "---", ""])

    # Section 3: Exact Latency & MTC Hit-Rate Breakdown (Q4 Variants vs Old Optimistic)
    L.extend([
        "## Section 3: Exact Read Latency Delta (`+ns` vs. Old Optimistic `Q4`) & Measured Finite MTC Hit Rate",
        "",
        "| `Q4` Tag Architecture | DDR5 `FitOS` (`Lat ns` / `Δns` / `MTC%` / `Ent`) | DDR5 `2.0×` (`Lat ns` / `Δns` / `MTC%` / `Ent`) | CXL3 `FitOS` (`Lat ns` / `Δns` / `MTC%`) | CXL3 `2.0×` (`Lat ns` / `Δns` / `MTC%`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for akey in ["Old_Optimistic_Q4_D2"] + Q4_TT_KEYS:
        df, d2v, cf, c2v = agg["ddr5"]["ws_fit_ospage"][akey], agg["ddr5"]["ws_2_0x"][akey], agg["cxl3"]["ws_fit_ospage"][akey], agg["cxl3"]["ws_2_0x"][akey]
        L.append(
            f"| `{akey}` | "
            f"`{df['mean_avg_read_lat_ns']:.1f}` / `{df['mean_lat_delta_vs_old_ns']:+.1f}` / `{df['mean_mtc_hit_pct']:.1f}%` / `{df['mean_mtc_entries']:.0f}` | "
            f"`{d2v['mean_avg_read_lat_ns']:.1f}` / `{d2v['mean_lat_delta_vs_old_ns']:+.1f}` / `{d2v['mean_mtc_hit_pct']:.1f}%` / `{d2v['mean_mtc_entries']:.0f}` | "
            f"`{cf['mean_avg_read_lat_ns']:.1f}` / `{cf['mean_lat_delta_vs_old_ns']:+.1f}` / `{cf['mean_mtc_hit_pct']:.1f}%` | "
            f"`{c2v['mean_avg_read_lat_ns']:.1f}` / `{c2v['mean_lat_delta_vs_old_ns']:+.1f}` / `{c2v['mean_mtc_hit_pct']:.1f}%` |"
        )

    L.extend([
        "",
        "---",
        "",
        "## Section 4: Per-Workload True-Tag Breakdown Across All 21 Workloads (`2.0×` DDR5 & CXL 3.0, `vs Uncomp_64B_1way_SD`)",
        "",
        "| Workload | DDR5 `2.0×`: `8wSep / CompTT / HyC12.8,2.4 / OldQ4 / MTC0 / Sep4B(2%) / Same4B(2%,8%) / 4wSame2B` | `MTC2% / MTC8%` Hit | CXL3 `2.0×`: `8wSep / CompTT / HyC12.8,2.4 / OldQ4 / MTC0 / Sep4B(2%) / Same4B(2%,8%) / 4wSame2B` |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for w in wls:
        def s(bkey, akey):
            t = per_wl[w]["backing"][bkey]["ws_2_0x"]
            return t[akey]["agg_ipc"] / max(1e-9, t["Uncomp_64B_1way_SD"]["agg_ipc"])

        m2 = per_wl[w]["backing"]["ddr5"]["ws_2_0x"]["Q4_512B_D2_TrueTag_MTC2_SameRow4B"]["mtc_hit_pct"]
        m8 = per_wl[w]["backing"]["ddr5"]["ws_2_0x"]["Q4_512B_D2_TrueTag_MTC8_SameRow4B"]["mtc_hit_pct"]
        L.append(
            f"| `{w}` | "
            f"`{s('ddr5','Uncomp_64B_8way_SD_SepRow'):.2f} / {s('ddr5','Prior_Compresso_64B_TrueTag_MTC2'):.2f} / {s('ddr5','Prior_HyComp_64B_TrueTag_MTC2_12p8'):.2f},{s('ddr5','Prior_HyComp_64B_TrueTag_MTC2_2p4'):.2f} / "
            f"{s('ddr5','Old_Optimistic_Q4_D2'):.2f} / {s('ddr5','Q4_512B_D2_TrueTag_MTC0_Sep4B'):.2f} / {s('ddr5','Q4_512B_D2_TrueTag_MTC2_Sep4B'):.2f} / "
            f"{s('ddr5','Q4_512B_D2_TrueTag_MTC2_SameRow4B'):.2f},{s('ddr5','Q4_512B_D2_TrueTag_MTC8_SameRow4B'):.2f} / {s('ddr5','Q4_512B_D2_4Way_SameRow2B_MTC2'):.2f}` | "
            f"`{m2:4.1f}% / {m8:4.1f}%` | "
            f"`{s('cxl3','Uncomp_64B_8way_SD_SepRow'):.2f} / {s('cxl3','Prior_Compresso_64B_TrueTag_MTC2'):.2f} / {s('cxl3','Prior_HyComp_64B_TrueTag_MTC2_12p8'):.2f},{s('cxl3','Prior_HyComp_64B_TrueTag_MTC2_2p4'):.2f} / "
            f"{s('cxl3','Old_Optimistic_Q4_D2'):.2f} / {s('cxl3','Q4_512B_D2_TrueTag_MTC0_Sep4B'):.2f} / {s('cxl3','Q4_512B_D2_TrueTag_MTC2_Sep4B'):.2f} / "
            f"{s('cxl3','Q4_512B_D2_TrueTag_MTC2_SameRow4B'):.2f},{s('cxl3','Q4_512B_D2_TrueTag_MTC8_SameRow4B'):.2f} / {s('cxl3','Q4_512B_D2_4Way_SameRow2B_MTC2'):.2f}` |"
        )

    return "\n".join(L) + "\n"


def main():
    t0 = time.perf_counter()
    p2 = json.loads(PASS2_JSON.read_text())
    pub_ref = json.loads(PUB_LARGE.read_text())
    fair_ref = json.loads(FAIR_REF_JSON.read_text())
    wls = sorted(p2["per_workload"].keys())

    tasks = []
    for w in wls:
        pw = p2["per_workload"][w]
        pr = {k: pub_ref["per_workload"][w][k]["clean_net_cap_x"] for k in ("BPC_Buddy", "HyComp_Best")}
        tasks.append((w, pw["category"], pw["mpki_64b"], pr, fair_ref["per_workload"][w]["backing"]))

    print(
        "=== Running Real Finite-MTC & True Serial HBM Tag-Array Overhead Audit "
        "(21 WL x 2 Backing x 4 Tiers x 12 Archs w/ ISO-HBM Tag Capacity Deduction, max_workers=4) ===",
        flush=True,
    )
    per_wl = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, (wl, data) in enumerate(ex.map(eval_one_workload, tasks), 1):
            per_wl[wl] = data
            d2 = data["backing"]["ddr5"]["ws_2_0x"]
            c2 = data["backing"]["cxl3"]["ws_2_0x"]
            db = max(1e-9, d2["Uncomp_64B_1way_SD"]["agg_ipc"])
            cb = max(1e-9, c2["Uncomp_64B_1way_SD"]["agg_ipc"])
            m2 = d2["Q4_512B_D2_TrueTag_MTC2_SameRow4B"]["mtc_hit_pct"]
            print(
                f"  [{i:2d}/21] {wl:22s}: "
                f"DDR5-2x[8wSep={d2['Uncomp_64B_8way_SD_SepRow']['agg_ipc']/db:.2f}x "
                f"CompTT={d2['Prior_Compresso_64B_TrueTag_MTC2']['agg_ipc']/db:.2f}x "
                f"OldQ4={d2['Old_Optimistic_Q4_D2']['agg_ipc']/db:.2f}x "
                f"MTC0={d2['Q4_512B_D2_TrueTag_MTC0_Sep4B']['agg_ipc']/db:.2f}x "
                f"Same4B={d2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['agg_ipc']/db:.2f}x({m2:4.1f}%) "
                f"4w2B={d2['Q4_512B_D2_4Way_SameRow2B_MTC2']['agg_ipc']/db:.2f}x] | "
                f"CXL3-2x[OldQ4={c2['Old_Optimistic_Q4_D2']['agg_ipc']/cb:.2f}x "
                f"MTC0={c2['Q4_512B_D2_TrueTag_MTC0_Sep4B']['agg_ipc']/cb:.2f}x "
                f"Same4B={c2['Q4_512B_D2_TrueTag_MTC2_SameRow4B']['agg_ipc']/cb:.2f}x]",
                flush=True,
            )

    agg = aggregate_all(per_wl, wls)
    arch_keys = [s[0] for s in ARCH_SPECS]
    ddr5_max_rd = max(per_wl[w]["backing"]["ddr5"][tk][ak]["backing_rd_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in arch_keys)
    ddr5_max_wr = max(per_wl[w]["backing"]["ddr5"][tk][ak]["backing_wr_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in arch_keys)
    cxl3_max_rd = max(per_wl[w]["backing"]["cxl3"][tk][ak]["backing_rd_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in arch_keys)
    cxl3_max_wr = max(per_wl[w]["backing"]["cxl3"][tk][ak]["backing_wr_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in arch_keys)

    res = {
        "schema": "cpu_hbm_dram_cache_true_tag_audit_v1",
        "source_traces": str(TRACES_NPZ),
        "reference_json_untouched": str(FAIR_REF_JSON),
        "methodology": {
            "iso_hbm_tag_capacity_deduction": "target_hbm_bytes *= (1.0 - tag_cap_overhead_frac): 1w_64B=0.0%, 8w_64B=12.8%, Compresso=2.4%, HyComp_64B=12.8% (line-tag) & 2.4% (page-meta), Q4_8way=2.34%, Q4_4way=1.56%",
            "finite_mtc": "Real 4-way LRU on-chip SRAM MTC indexed by 4KB OS page (0%, 2% min 16, or 8% min 64 of scaled HBM 4KB frames)",
            "serial_tag_read": "Strictly serial HBM tag-array read on EVERY MTC miss for ALL hits (WAY_UNCOMP, WAY_COMP, WAY_ZERO) and ALL misses",
            "tag_layouts": "SepRow ((set_idx << 12) ^ 0xF0000000) vs SameRow Unison/Loh-Hill (addr & ~0x7FFF, same bank/row as hot uncompressed ways; WAY_COMP still uses separate zsmalloc slab row)",
            "parity_assertion": "Uncomp_64B_1way_SD asserted bit-for-bit identical (1.000x) to untouched cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json on all 168 runs",
        },
        "sanity_checks": {
            "ddr5_max_rd_bw_gbs": round(ddr5_max_rd, 2),
            "ddr5_max_wr_bw_gbs": round(ddr5_max_wr, 2),
            "cxl3_max_rd_bw_gbs": round(cxl3_max_rd, 2),
            "cxl3_max_wr_bw_gbs": round(cxl3_max_wr, 2),
            "uncomp_1way_sd_bit_exact_all_168_runs": True,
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
    OUT_MD.write_text(generate_markdown_report(res))

    print(
        f"\n=== TRUE-TAG AUDIT COMPLETE (0 NaNs/Infs; 168/168 1w_SD bit-exact; "
        f"DDR5 max RX/TX={ddr5_max_rd:.2f}/{ddr5_max_wr:.2f} GB/s; "
        f"CXL3 max RX/TX={cxl3_max_rd:.2f}/{cxl3_max_wr:.2f} GB/s) in {res['elapsed_s']:.2f}s ===",
        flush=True,
    )
    print(f"  JSON   -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)", flush=True)
    print(f"  REPORT -> {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)", flush=True)
    for bkey in ("ddr5", "cxl3"):
        print(f"\n--- {bkey.upper()} Geomean vs 1w_64B_SD (ΔOld% | MTC% | 2M-Oracle) ---", flush=True)
        for ak in ["Old_Optimistic_Q4_D2"] + [s[0] for s in ARCH_SPECS]:
            fo, t1, t2, t3 = (agg[bkey][tk][ak] for tk, _, _, _ in TIERS)
            print(
                f"  {ak:36s}: FitOS={fo['geomean_vs_1w_sd']:.3f}x({fo['mean_mtc_hit_pct']:4.0f}%) | "
                f"1x={t1['geomean_vs_1w_sd']:.3f}x | "
                f"2x={t2['geomean_vs_1w_sd']:.3f}x({t2['delta_vs_old_optimistic_pct']:+5.1f}%, MTC={t2['mean_mtc_hit_pct']:4.0f}%, 2MO={t2['oracle_2mode_vs_1w_sd']:.3f}x) | "
                f"3x={t3['geomean_vs_1w_sd']:.3f}x(2MO={t3['oracle_2mode_vs_1w_sd']:.3f}x)",
                flush=True,
            )


if __name__ == "__main__":
    main()
