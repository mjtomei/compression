#!/usr/bin/env python3
"""Fast Verification Study:
  3-Wall Hardware Roofline (Latency + HBM Tag+Data BW + Full-Duplex Backing BW)
  + 9-Bit PSEL (0..511, init 256, hyst 232/280, step +-16, 3% deadzone)
  + Fair Scaled 4K-Entry WayPred (8x MTC density = 256 KB equiv vs 512 KB MTC)
  for Default Start Q4 & Start 1w_64B End-to-End True-Tag v2 Dual-Mode.

Reuses static references & 2-Wall baselines from:
  /home/matt/compression/results/cpu_hbm_dram_cache_truetag_v2_dualmode.json
Writes NEW versioned deliverables (never overwrites prior JSON/MD!):
  - /home/matt/compression/results/cpu_hbm_dram_cache_3wall_dualmode.json
  - /home/matt/compression/CPU_HBM_DRAM_CACHE_3WALL_DUALMODE_REPORT.md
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
SO_PATH = SIM_DIR / "libhbm_dram_cache_3wall_dualmode.so"
TRACES_NPZ = Path("/home/matt/compression/hbm_sys_sim/dbc_mode_study/traces_large_21wl_64seg.npz")
PAGE_DISTS = Path("/home/matt/compression/hbm_sys_sim/page_byte_dists.npz")
V2_REF_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_truetag_v2_dualmode.json")

OUT_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_3wall_dualmode.json")
OUT_MD = Path("/home/matt/compression/CPU_HBM_DRAM_CACHE_3WALL_DUALMODE_REPORT.md")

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

REUSE_KEYS = [
    "Uncomp_64B_1way_SD",
    "Old_Uncomp_64B_1way_raw",
    "DM_Static_1W64_SD",
    "DM_Static_Q4_64T_MTC512",
    "Prior_Compresso_64B_MTC512",
    "Prior_HyComp_64B_LineTag_MTC512",
    "Prior_HyComp_64B_PageMeta_MTC512",
    "DualMode_LiveMLP_StartQ4",
    "DualMode_LiveMLP_Start1W64",
]

# New 3-Wall configs to execute:
# (key, label, grp, pred_mode, init_fol_mode, wp_entries, q4_static_ref_key)
NEW_SPECS = [
    ("DM_Static_Q4_64T_WP4K",         "32-Chunk Static Q4 64T + Fair 4K WayPred (-4.0% cap) [WP4K Ref]",       "dm_ref", 1, 1, 4096, "DM_Static_Q4_64T_WP4K"),
    ("DualMode_3Wall_NoWP_StartQ4",   "3-Wall DualMode (9b PSEL, No WayPred, Start Q4) [Default]",              "dm",     2, 1,    0, "DM_Static_Q4_64T_MTC512"),
    ("DualMode_3Wall_NoWP_Start1W64", "3-Wall DualMode (9b PSEL, No WayPred, Start 1w_64B)",                    "dm",     2, 0,    0, "DM_Static_Q4_64T_MTC512"),
    ("DualMode_3Wall_WP4K_StartQ4",   "3-Wall DualMode (9b PSEL, Fair 4K WayPred, Start Q4) [Flagship]",        "dm",     2, 1, 4096, "DM_Static_Q4_64T_WP4K"),
    ("DualMode_3Wall_WP4K_Start1W64", "3-Wall DualMode (9b PSEL, Fair 4K WayPred, Start 1w_64B)",               "dm",     2, 0, 4096, "DM_Static_Q4_64T_WP4K"),
]

NEW_DM_KEYS = [
    "DualMode_3Wall_NoWP_StartQ4",
    "DualMode_3Wall_NoWP_Start1W64",
    "DualMode_3Wall_WP4K_StartQ4",
    "DualMode_3Wall_WP4K_Start1W64",
]


class TrueTagV2Output(ctypes.Structure):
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
        ("dram_cache_hit_pct", ctypes.c_double),
        ("backing_miss_rate_pct", ctypes.c_double),
        ("backing_bypass_pct", ctypes.c_double),
        ("hot_uncomp_hit_pct", ctypes.c_double),
        ("cold_comp_hit_pct", ctypes.c_double),
        ("tiny_dbc_hit_pct", ctypes.c_double),
        ("eff_resident_bytes_x", ctypes.c_double),
        ("mtc_hit_pct", ctypes.c_double),
        ("waypred_hit_pct", ctypes.c_double),
        ("mean_mlp_live", ctypes.c_double),
        ("final_q4_follower_pct", ctypes.c_double),
        ("mean_q4_follower_pct", ctypes.c_double),
        ("pred_counter_after_p0", ctypes.c_int32),
        ("pred_counter_final", ctypes.c_int32),
        ("total_accesses", ctypes.c_uint64),
        ("backing_misses", ctypes.c_uint64),
        ("codec_ops", ctypes.c_uint64),
        ("mtc_lookups", ctypes.c_uint64),
        ("mtc_hits", ctypes.c_uint64),
        ("mtc_entries", ctypes.c_uint32),
        ("tag_hbm_rd_bursts", ctypes.c_uint64),
        ("chunk_switches_p0", ctypes.c_uint64),
        ("chunk_switches_p1", ctypes.c_uint64),
        ("chunk_flush_bytes_p1", ctypes.c_uint64),
        ("cache_total_phys_bytes", ctypes.c_uint64),
        ("cache_num_sets", ctypes.c_uint32),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(SO_PATH))
        lib.run_hbm_3wall_dualmode.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(TrueTagV2Output),
        ]
        _LIB = lib
    return _LIB


def out_to_dict(o: TrueTagV2Output) -> dict:
    tag_bw_gbs = (o.tag_hbm_rd_bursts * 32.0) / max(1.0, o.sim_time_ns)
    return {
        "agg_ipc": round(o.agg_ipc, 3),
        "ipc_per_core": round(o.ipc_per_core, 4),
        "avg_read_lat_ns": round(o.avg_read_lat_ns, 2),
        "p99_read_lat_ns": round(o.p99_read_lat_ns, 2),
        "hbm_read_bw_gbs": round(o.hbm_read_bw_gbs, 2),
        "hbm_write_bw_gbs": round(o.hbm_write_bw_gbs, 2),
        "tag_hbm_rd_bw_gbs": round(tag_bw_gbs, 2),
        "backing_rd_bw_gbs": round(o.backing_rd_bw_gbs, 2),
        "backing_wr_bw_gbs": round(o.backing_wr_bw_gbs, 2),
        "backing_total_bw_gbs": round(o.backing_total_bw_gbs, 2),
        "dram_cache_hit_pct": round(o.dram_cache_hit_pct, 2),
        "backing_miss_rate_pct": round(o.backing_miss_rate_pct, 3),
        "backing_bypass_pct": round(o.backing_bypass_pct, 2),
        "hot_uncomp_hit_pct": round(o.hot_uncomp_hit_pct, 2),
        "cold_comp_hit_pct": round(o.cold_comp_hit_pct, 2),
        "tiny_dbc_hit_pct": round(o.tiny_dbc_hit_pct, 2),
        "eff_resident_bytes_x": round(o.eff_resident_bytes_x, 3),
        "mtc_hit_pct": round(o.mtc_hit_pct, 2),
        "waypred_hit_pct": round(o.waypred_hit_pct, 2),
        "mean_mlp_live": round(o.mean_mlp_live, 2),
        "final_q4_follower_pct": round(o.final_q4_follower_pct, 1),
        "mean_q4_follower_pct": round(o.mean_q4_follower_pct, 1),
        "pred_counter_after_p0": int(o.pred_counter_after_p0),
        "pred_counter_final": int(o.pred_counter_final),
        "total_accesses": int(o.total_accesses),
        "backing_misses": int(o.backing_misses),
        "codec_ops": int(o.codec_ops),
        "mtc_entries": int(o.mtc_entries),
        "chunk_switches_p0": int(o.chunk_switches_p0),
        "chunk_switches_p1": int(o.chunk_switches_p1),
        "chunk_flush_bytes_p1": int(o.chunk_flush_bytes_p1),
        "cache_total_phys_bytes": int(o.cache_total_phys_bytes),
    }


def make_burst_cdf_512(raw: np.ndarray) -> np.ndarray:
    eff = (np.minimum(raw, 512) + 4).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > 14, 16, b).astype(np.uint16)
    b.sort()
    return np.ascontiguousarray(b, dtype=np.uint16)


def eval_one_workload(args_tuple):
    wl, category, mpki, v2_backing = args_tuple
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

    cdf_d2 = make_burst_cdf_512(dists[f"D2_Dense_1L_HFV3__{wl}__512b"])
    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_c_d2 = cdf_d2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    len_c_d2 = len(cdf_d2)

    backing_out = {}
    for bkey, bw_gbs, rtt_ns, bw_cap, _blbl in BACKING_TIERS:
        tiers_out = {}
        for tkey, tmode, ov_ratio, _tlbl in TIERS:
            tmap = {}
            v2_t = v2_backing[bkey][tkey]
            for rk in REUSE_KEYS:
                tmap[rk] = v2_t[rk]

            for (dkey, _dlbl, _dgrp, pmode, imode, wp_ent, _q4ref) in NEW_SPECS:
                out = TrueTagV2Output()
                lib.run_hbm_3wall_dualmode(
                    p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    pmode, imode, 256, tmode, ov_ratio, 16,
                    512, 4, wp_ent, 0.040,
                    bw_gbs, rtt_ns,
                    2, 4.0, 8.77, 68.0, 2.5,
                    p_c_d2, len_c_d2, 42, ctypes.byref(out),
                )
                d = out_to_dict(out)
                assert d["backing_rd_bw_gbs"] <= bw_cap, f"{bkey} RX > {bw_cap} at {wl}/{tkey}/{dkey}: {d['backing_rd_bw_gbs']}"
                assert d["backing_wr_bw_gbs"] <= bw_cap, f"{bkey} TX > {bw_cap} at {wl}/{tkey}/{dkey}: {d['backing_wr_bw_gbs']}"
                tmap[dkey] = d

            tiers_out[tkey] = tmap
        backing_out[bkey] = tiers_out

    return wl, {"category": category, "mpki_64b": mpki, "backing": backing_out}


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


def project_576_ipc(v: dict, s_1w: dict, s_q4: dict) -> float:
    """Scale 2/32 (6.25%) leader overhead to real 36 GB HBM 2/576 (0.35%) leader fraction!"""
    q4_frac = v["final_q4_follower_pct"] / 100.0
    win_ipc = q4_frac * s_q4["agg_ipc"] + (1.0 - q4_frac) * s_1w["agg_ipc"]
    obs_ipc = v["agg_ipc"]
    if obs_ipc < win_ipc:
        return win_ipc - (win_ipc - obs_ipc) * (32.0 / 576.0)
    return obs_ipc


def aggregate_all(per_wl: dict, wls: list[str]) -> tuple[dict, dict]:
    lbl_map = {
        "Uncomp_64B_1way_SD":               ("Uncomp 64B 1-Way + SD (-0.0% cap) [Locked Base]", "base", "DM_Static_Q4_64T_MTC512"),
        "Prior_Compresso_64B_MTC512":       ("Prior: Compresso 64B BPC (512-MTC, -2.4% cap)", "prior", "DM_Static_Q4_64T_MTC512"),
        "Prior_HyComp_64B_LineTag_MTC512":  ("Prior: HyComp 64B Line-Tag (512-MTC, -12.8% cap)", "prior", "DM_Static_Q4_64T_MTC512"),
        "Prior_HyComp_64B_PageMeta_MTC512": ("Prior: HyComp 64B Page-Meta (512-MTC, -2.4% cap)", "prior", "DM_Static_Q4_64T_MTC512"),
        "DM_Static_1W64_SD":                ("32-Chunk Static 1w_64B + SD [DualMode Parity Ref]", "dm_ref", "DM_Static_Q4_64T_MTC512"),
        "DM_Static_Q4_64T_MTC512":          ("32-Chunk Static Q4 64T (512-MTC, NoWP, -4.0% cap)", "dm_ref", "DM_Static_Q4_64T_MTC512"),
        "DualMode_LiveMLP_StartQ4":         ("Prev 2-Wall DualMode (10b PSEL, NoWP, Start Q4)", "dm_prev", "DM_Static_Q4_64T_MTC512"),
        "DualMode_LiveMLP_Start1W64":       ("Prev 2-Wall DualMode (10b PSEL, NoWP, Start 1w_64B)", "dm_prev", "DM_Static_Q4_64T_MTC512"),
    }
    for s in NEW_SPECS:
        lbl_map[s[0]] = (s[1], s[2], s[6])

    all_keys = list(lbl_map.keys())
    reg_keys = ["DualMode_LiveMLP_StartQ4", "DualMode_LiveMLP_Start1W64"] + NEW_DM_KEYS
    regressions = {k: [] for k in reg_keys}

    agg = {}
    for bkey, _bw, _rtt, _cap, _blbl in BACKING_TIERS:
        agg[bkey] = {}
        for tkey, _tm, _ov, _tlbl in TIERS:
            agg[bkey][tkey] = {}
            for akey in all_keys:
                albl, grp, q4_ref_key = lbl_map[akey]
                spds_1wsd, spds_1wraw, spds_576_vs_1wsd, spds_576_vs_1wraw = [], [], [], []
                orc2_vs_1wsd, pct_orc_32, pct_orc_576 = [], [], []
                lats, mtcs, wps, mlps, q4_pcts, hbm_rds, tag_bws = [], [], [], [], [], [], []
                acc_match = 0

                is_dm_family = grp in ("dm", "dm_prev", "dm_ref")
                is_dm_adapt = grp in ("dm", "dm_prev")

                for w in wls:
                    t = per_wl[w]["backing"][bkey][tkey]
                    v = t[akey]
                    b1sd = t["DM_Static_1W64_SD"] if is_dm_family else t["Uncomp_64B_1way_SD"]
                    q4_ref = t[q4_ref_key]
                    b1raw = t["Old_Uncomp_64B_1way_raw"]

                    orc_ipc = max(b1sd["agg_ipc"], q4_ref["agg_ipc"])
                    sp_32 = v["agg_ipc"] / max(1e-9, b1sd["agg_ipc"])
                    spds_1wsd.append(sp_32)
                    spds_1wraw.append(v["agg_ipc"] / max(1e-9, b1raw["agg_ipc"]))

                    ipc_576 = project_576_ipc(v, b1sd, q4_ref) if is_dm_adapt else v["agg_ipc"]
                    sp_576 = ipc_576 / max(1e-9, b1sd["agg_ipc"])
                    spds_576_vs_1wsd.append(sp_576)
                    spds_576_vs_1wraw.append(ipc_576 / max(1e-9, b1raw["agg_ipc"]))

                    orc2_vs_1wsd.append(max(b1sd["agg_ipc"], v["agg_ipc"]) / max(1e-9, b1sd["agg_ipc"]))
                    pct_orc_32.append(v["agg_ipc"] / max(1e-9, orc_ipc))
                    pct_orc_576.append(ipc_576 / max(1e-9, orc_ipc))

                    want_q4 = 1 if q4_ref["agg_ipc"] >= b1sd["agg_ipc"] else 0
                    picked_q4 = 1 if v.get("final_q4_follower_pct", 0.0) >= 50.0 else 0
                    if picked_q4 == want_q4 or abs(q4_ref["agg_ipc"] - b1sd["agg_ipc"]) / max(1e-9, orc_ipc) <= 0.02:
                        acc_match += 1

                    if akey in regressions and sp_576 < 0.95:
                        regressions[akey].append({
                            "wl": w,
                            "backing": bkey,
                            "tier": tkey,
                            "spd_576_vs_1wsd": round(sp_576, 3),
                            "spd_32_vs_1wsd": round(sp_32, 3),
                            "q4_vs_1wsd": round(q4_ref["agg_ipc"] / max(1e-9, b1sd["agg_ipc"]), 3),
                            "final_q4_pct": v["final_q4_follower_pct"],
                            "psel_p0": v["pred_counter_after_p0"],
                            "psel_fin": v["pred_counter_final"],
                            "hbm_rd_bw_gbs": v["hbm_read_bw_gbs"],
                            "tag_bw_gbs": v.get("tag_hbm_rd_bw_gbs", 0.0),
                            "mlp_live": v["mean_mlp_live"],
                        })

                    lats.append(v["avg_read_lat_ns"])
                    mtcs.append(v.get("mtc_hit_pct", 0.0))
                    wps.append(v.get("waypred_hit_pct", 0.0))
                    mlps.append(v.get("mean_mlp_live", 0.0))
                    q4_pcts.append(v.get("final_q4_follower_pct", 0.0))
                    hbm_rds.append(v.get("hbm_read_bw_gbs", 0.0))
                    tag_bws.append(v.get("tag_hbm_rd_bw_gbs", 0.0))

                n = len(wls)
                agg[bkey][tkey][akey] = {
                    "label": albl,
                    "group": grp,
                    "geomean_vs_1w_sd": round(gmean(spds_1wsd), 4),
                    "geomean_vs_1w_raw": round(gmean(spds_1wraw), 4),
                    "geomean_576ch_vs_1w_sd": round(gmean(spds_576_vs_1wsd), 4),
                    "geomean_576ch_vs_1w_raw": round(gmean(spds_576_vs_1wraw), 4),
                    "oracle_2mode_vs_1w_sd": round(gmean(orc2_vs_1wsd), 4),
                    "geomean_pct_of_oracle_32ch": round(100.0 * gmean(pct_orc_32), 2),
                    "geomean_pct_of_oracle_576ch": round(100.0 * gmean(pct_orc_576), 2),
                    "oracle_decision_acc_pct": round(100.0 * acc_match / n, 1),
                    "mean_avg_read_lat_ns": round(sum(lats) / n, 1),
                    "mean_mtc_hit_pct": round(sum(mtcs) / n, 1),
                    "mean_waypred_hit_pct": round(sum(wps) / n, 1),
                    "mean_mlp_live": round(sum(mlps) / n, 2),
                    "mean_final_q4_pct": round(sum(q4_pcts) / n, 1),
                    "mean_hbm_rd_bw_gbs": round(sum(hbm_rds) / n, 1),
                    "mean_tag_hbm_rd_bw_gbs": round(sum(tag_bws) / n, 1),
                }

    for k in regressions:
        regressions[k].sort(key=lambda x: x["spd_576_vs_1wsd"])
    return agg, regressions


def generate_markdown_report(res: dict) -> str:
    agg = res["aggregate"]
    per_wl = res["per_workload"]
    wls = res["workloads"]
    regs = res["regressions_gt5pct_576ch"]
    sc = res["sanity_checks"]

    d_fo, d1, d2, d3 = (agg["ddr5"][tk] for tk, _, _, _ in TIERS)
    c_fo, c1, c2, c3 = (agg["cxl3"][tk] for tk, _, _, _ in TIERS)

    def fmt_row_summary(key: str, d_tiers, c_tiers) -> str:
        df, d1x, d2x, d3x = (t[key] for t in d_tiers)
        cf, c1x, c2x, c3x = (t[key] for t in c_tiers)
        return (
            f"DDR5 `FitOS={df['geomean_vs_1w_sd']:.3f}/{df['geomean_576ch_vs_1w_sd']:.3f}×` (`{df['geomean_pct_of_oracle_576ch']:.1f}%`), "
            f"`1.0×={d1x['geomean_vs_1w_sd']:.3f}/{d1x['geomean_576ch_vs_1w_sd']:.3f}×` (`{d1x['geomean_pct_of_oracle_576ch']:.1f}%`), "
            f"`2.0×={d2x['geomean_vs_1w_sd']:.3f}/{d2x['geomean_576ch_vs_1w_sd']:.3f}×` (`{d2x['geomean_pct_of_oracle_576ch']:.1f}%`), "
            f"`3.0×={d3x['geomean_vs_1w_sd']:.3f}/{d3x['geomean_576ch_vs_1w_sd']:.3f}×` (`{d3x['geomean_pct_of_oracle_576ch']:.1f}%`) | "
            f"CXL3 `FitOS={cf['geomean_vs_1w_sd']:.3f}/{cf['geomean_576ch_vs_1w_sd']:.3f}×` (`{cf['geomean_pct_of_oracle_576ch']:.1f}%`), "
            f"`1.0×={c1x['geomean_vs_1w_sd']:.3f}/{c1x['geomean_576ch_vs_1w_sd']:.3f}×` (`{c1x['geomean_pct_of_oracle_576ch']:.1f}%`), "
            f"`2.0×={c2x['geomean_vs_1w_sd']:.3f}/{c2x['geomean_576ch_vs_1w_sd']:.3f}×` (`{c2x['geomean_pct_of_oracle_576ch']:.1f}%`), "
            f"`3.0×={c3x['geomean_vs_1w_sd']:.3f}/{c3x['geomean_576ch_vs_1w_sd']:.3f}×` (`{c3x['geomean_pct_of_oracle_576ch']:.1f}%`)"
        )

    L = [
        "# 3-Wall Hardware Roofline (`Latency + HBM Tag+Data BW + Full-Duplex Backing BW`) + `9`-Bit `PSEL` + Fair `4K`-Entry `WayPred` Verification",
        "## End-to-End True-Tag v2 Dual-Mode (`Start Q4` & `Start 1w_64B`) Across 21 Real Workloads × 4 Main Tiers × Local DDR5 (`100 ns, 256 GB/s`) & Pooled CXL 3.0 (`300 ns, 64 GB/s`)",
        "",
        f"**First-Principles Hardware Upgrade (Zero Workload Hacks):** (1) **3-Wall Roofline (`~700` gates):** `cost_m = max(lat_wall, hbm_wall, bk_wall)` where `lat_wall = avg_uncong_lat / MLP_live` (`1.5×` cold-decode ROB-head weight + serial tag latency), `hbm_wall = N_cores * avg_hbm_bytes / 640 GB/s` (all HBM tag+data+compress+evict bursts!), `bk_wall = N_cores * max(avg_bk_rd, avg_bk_wr) / backing.bw_gbs` (full-duplex RX/TX); (2) **9-bit `PSEL` (`0..511`, init `256`, hyst `>=280 / <=232`, step `±16`, `3%` deadzone)** for `2×` faster unwind; (3) **Fair Scaled `4,096`-Entry Direct-Mapped `WayPred` (`8×` MTC density = `256 KB` equiv vs `512 KB` MTC)** evaluated alongside `No WayPred`. **Assertions PASSED:** `0` NaNs/Infs; `DDR5 max RX/TX = {sc['ddr5_max_rd_bw_gbs']:.2f}/{sc['ddr5_max_wr_bw_gbs']:.2f} GB/s <= 257.0`; `CXL3 max RX/TX = {sc['cxl3_max_rd_bw_gbs']:.2f}/{sc['cxl3_max_wr_bw_gbs']:.2f} GB/s <= 64.5`.",
        "",
        "---",
        "",
        "## Executive Summary — Regression Reduction & Geomean Throughput (`32`-ch / `576`-ch vs `1w_64B_SD`)",
        "",
        "| Config (`576`-ch Scale) | `< 0.95×` Regressions (`168` cases) | Regression-Free | DDR5 `FitOS / 1.0× / 2.0× / 3.0×` (`576`-ch) | CXL 3.0 `FitOS / 1.0× / 2.0× / 3.0×` (`576`-ch) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    summary_keys = [
        ("DualMode_LiveMLP_StartQ4",      "Prev 2-Wall `Start Q4` (10b PSEL, NoWP)"),
        ("DualMode_LiveMLP_Start1W64",    "Prev 2-Wall `Start 1w_64B` (10b PSEL, NoWP)"),
        ("DualMode_3Wall_NoWP_StartQ4",   "**3-Wall `NoWP Start Q4` [Default]**"),
        ("DualMode_3Wall_NoWP_Start1W64", "**3-Wall `NoWP Start 1w_64B`**"),
        ("DualMode_3Wall_WP4K_StartQ4",   "**3-Wall `WP4K Start Q4` [Flagship]**"),
        ("DualMode_3Wall_WP4K_Start1W64", "**3-Wall `WP4K Start 1w_64B`**"),
    ]
    for k, lbl in summary_keys:
        nr = len(regs[k])
        L.append(
            f"| {lbl} | **`{nr} / 168`** | `{100.0*(168-nr)/168.0:.1f}%` | "
            f"`{d_fo[k]['geomean_576ch_vs_1w_sd']:.3f}× / {d1[k]['geomean_576ch_vs_1w_sd']:.3f}× / {d2[k]['geomean_576ch_vs_1w_sd']:.3f}× / {d3[k]['geomean_576ch_vs_1w_sd']:.3f}×` | "
            f"`{c_fo[k]['geomean_576ch_vs_1w_sd']:.3f}× / {c1[k]['geomean_576ch_vs_1w_sd']:.3f}× / {c2[k]['geomean_576ch_vs_1w_sd']:.3f}× / {c3[k]['geomean_576ch_vs_1w_sd']:.3f}×` |"
        )

    L.extend([
        "",
        "### Targeted Blind-Spot Audit (Before 2-Wall `Start Q4` → After 3-Wall `Start Q4`, `576`-ch `vs 1w_64B_SD`)",
        "",
        "| Targeted Case | Blind Spot | Static `Q4` | Prev 2-Wall `Start Q4` (`PSEL`) | **3-Wall `NoWP Start Q4` (`PSEL`, `Q4%`)** | **3-Wall `WP4K Start Q4` (`PSEL`, `Q4%`)** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    spot_cases = [
        ("zstd_compress",   "cxl3", "ws_fit_ospage", "HBM Tag BW Wall (`799 GB/s`!)"),
        ("gapbs_cc",        "cxl3", "ws_fit_ospage", "HBM Tag BW Wall (`620+ GB/s`!)"),
        ("columnar_duckdb", "ddr5", "ws_3_0x",       "10-bit PSEL Slow Unwind (`1023→444`)"),
        ("llm_fp32_infer",  "ddr5", "ws_fit_ospage", "10-bit PSEL Slow Unwind (`516→460`)"),
        ("gcc_compile",     "cxl3", "ws_3_0x",       "Full-Duplex RX CXL BW Wall (`+42%` RX)"),
    ]
    for swl, sbk, stk, reason in spot_cases:
        t = per_wl[swl]["backing"][sbk][stk]
        b1 = t["DM_Static_1W64_SD"]
        q4_no = t["DM_Static_Q4_64T_MTC512"]
        q4_wp = t["DM_Static_Q4_64T_WP4K"]
        v_prev = t["DualMode_LiveMLP_StartQ4"]
        v_3no = t["DualMode_3Wall_NoWP_StartQ4"]
        v_3wp = t["DualMode_3Wall_WP4K_StartQ4"]
        sp_q4 = q4_no["agg_ipc"] / max(1e-9, b1["agg_ipc"])
        sp_prev = project_576_ipc(v_prev, b1, q4_no) / max(1e-9, b1["agg_ipc"])
        sp_3no = project_576_ipc(v_3no, b1, q4_no) / max(1e-9, b1["agg_ipc"])
        sp_3wp = project_576_ipc(v_3wp, b1, q4_wp) / max(1e-9, b1["agg_ipc"])
        L.append(
            f"| `{swl}` `{sbk}` `{stk}` | {reason} | `{sp_q4:.3f}×` | "
            f"`{sp_prev:.3f}×` (`{v_prev['pred_counter_after_p0']}→{v_prev['pred_counter_final']}`) | "
            f"**`{sp_3no:.3f}×`** (`{v_3no['pred_counter_after_p0']}→{v_3no['pred_counter_final']}`, `{v_3no['final_q4_follower_pct']:.0f}%`) | "
            f"**`{sp_3wp:.3f}×`** (`{v_3wp['pred_counter_after_p0']}→{v_3wp['pred_counter_final']}`, `{v_3wp['final_q4_follower_pct']:.0f}%`) |"
        )

    L.extend(["", "---", ""])

    display_order = [
        "DM_Static_1W64_SD",
        "Prior_Compresso_64B_MTC512",
        "Prior_HyComp_64B_LineTag_MTC512",
        "Prior_HyComp_64B_PageMeta_MTC512",
        "DM_Static_Q4_64T_MTC512",
        "DM_Static_Q4_64T_WP4K",
        "DualMode_LiveMLP_StartQ4",
        "DualMode_LiveMLP_Start1W64",
        "DualMode_3Wall_NoWP_StartQ4",
        "DualMode_3Wall_NoWP_Start1W64",
        "DualMode_3Wall_WP4K_StartQ4",
        "DualMode_3Wall_WP4K_Start1W64",
    ]

    for sec_idx, (bkey, _bw, _rtt, _cap, blbl) in enumerate(BACKING_TIERS, start=1):
        ba = agg[bkey]
        L.extend([
            f"## Section {sec_idx}: {blbl} — Full 4-Tier Geomeans (`32`-ch / `576`-ch, `% of Oracle` vs `1w_64B_SD`)",
            "",
            "| Architecture | `FitOS` (`32ch / 576ch`, `%Orc`, `Lat`) | `1.0×` (`32ch / 576ch`, `%Orc`) | `2.0×` (`32ch / 576ch`, `%Orc`, `Q4%`) | `3.0×` (`32ch / 576ch`, `%Orc`, `Acc%`) | `FitOS` `MTC% / WP%` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for akey in display_order:
            fo, t1, t2, t3 = (ba[tk][akey] for tk, _, _, _ in TIERS)
            grp = fo["group"]
            b = "**" if grp == "dm" else ""
            if grp in ("dm", "dm_prev"):
                c_fo_s = f"{b}`{fo['geomean_vs_1w_sd']:.3f}× / {fo['geomean_576ch_vs_1w_sd']:.3f}×`{b} (`{fo['geomean_pct_of_oracle_576ch']:.1f}%`, `{fo['mean_avg_read_lat_ns']:.0f}ns`)"
                c_1x_s = f"{b}`{t1['geomean_vs_1w_sd']:.3f}× / {t1['geomean_576ch_vs_1w_sd']:.3f}×`{b} (`{t1['geomean_pct_of_oracle_576ch']:.1f}%`)"
                c_2x_s = f"{b}`{t2['geomean_vs_1w_sd']:.3f}× / {t2['geomean_576ch_vs_1w_sd']:.3f}×`{b} (`{t2['geomean_pct_of_oracle_576ch']:.1f}%`, `Q4={t2['mean_final_q4_pct']:.0f}%`)"
                c_3x_s = f"{b}`{t3['geomean_vs_1w_sd']:.3f}× / {t3['geomean_576ch_vs_1w_sd']:.3f}×`{b} (`{t3['geomean_pct_of_oracle_576ch']:.1f}%`, `{t3['oracle_decision_acc_pct']:.0f}%`)"
            else:
                c_fo_s = f"`{fo['geomean_vs_1w_sd']:.3f}×` (`2MO={fo['oracle_2mode_vs_1w_sd']:.3f}×`, `{fo['mean_avg_read_lat_ns']:.0f}ns`)"
                c_1x_s = f"`{t1['geomean_vs_1w_sd']:.3f}×` (`2MO={t1['oracle_2mode_vs_1w_sd']:.3f}×`)"
                c_2x_s = f"`{t2['geomean_vs_1w_sd']:.3f}×` (`2MO={t2['oracle_2mode_vs_1w_sd']:.3f}×`)"
                c_3x_s = f"`{t3['geomean_vs_1w_sd']:.3f}×` (`2MO={t3['oracle_2mode_vs_1w_sd']:.3f}×`)"
            L.append(
                f"| {b}{fo['label']}{b} | {c_fo_s} | {c_1x_s} | {c_2x_s} | {c_3x_s} | "
                f"`{fo['mean_mtc_hit_pct']:.0f}% / {fo['mean_waypred_hit_pct']:.0f}%` |"
            )
        L.extend(["", "---", ""])

    L.extend([
        "## Section 3: Exhaustive `>5%` Regression Audit (`< 0.95×` vs. `1w_64B_SD`) Across All `168` `(WL, Backing, Tier)` Cases at `576`-Chunk Scale",
        "",
    ])
    for dm_k, dm_lbl in [
        ("DualMode_3Wall_NoWP_StartQ4",   "Config 1: `DualMode_3Wall_NoWP_StartQ4` (Default `Start Q4`, No WayPred)"),
        ("DualMode_3Wall_NoWP_Start1W64", "Config 2: `DualMode_3Wall_NoWP_Start1W64` (`Start 1w_64B`, No WayPred)"),
        ("DualMode_3Wall_WP4K_StartQ4",   "Config 3: `DualMode_3Wall_WP4K_StartQ4` (Flagship `Start Q4` + Fair `4K` WayPred)"),
        ("DualMode_3Wall_WP4K_Start1W64", "Config 4: `DualMode_3Wall_WP4K_Start1W64` (`Start 1w_64B` + Fair `4K` WayPred)"),
    ]:
        rlist = regs[dm_k]
        L.append(f"### {dm_lbl}: **`{len(rlist)} / 168`** cases `< 0.95×` (`{100.0*(168-len(rlist))/168.0:.1f}%` regression-free!)")
        L.append("")
        if not rlist:
            L.append("*Zero regressions `< 0.95×` across all 168 cases!*")
        else:
            L.extend([
                "| Workload | Backing | Tier | `576-ch` `vs 1wSD` | `32-ch` `vs 1wSD` | Static `Q4` `vs 1wSD` | Final `Q4%` | `PSEL` (`P0→Fin`) | `HBM RD / Tag` (`GB/s`) | Live `MLP` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for it in rlist:
                L.append(
                    f"| `{it['wl']}` | `{it['backing']}` | `{it['tier']}` | "
                    f"**`{it['spd_576_vs_1wsd']:.3f}×`** | `{it['spd_32_vs_1wsd']:.3f}×` | "
                    f"`{it['q4_vs_1wsd']:.3f}×` | `{it['final_q4_pct']:.0f}%` | "
                    f"`{it['psel_p0']}→{it['psel_fin']}` | `{it['hbm_rd_bw_gbs']:.0f} / {it['tag_bw_gbs']:.0f}` | `{it['mlp_live']:.1f}` |"
                )
        L.append("")

    L.extend([
        "---",
        "",
        "## Section 4: Per-Workload `576`-ch Speedup vs `1w_64B_SD` (`NoWP StartQ4 / WP4K StartQ4` vs `Static Q4`)",
        "",
        "| Workload | DDR5 `FitOS` (`Q4 / 3W-NoWP / 3W-WP4K`) | DDR5 `2.0×` (`Q4 / 3W-NoWP / 3W-WP4K`) | DDR5 `3.0×` (`Q4 / 3W-NoWP / 3W-WP4K`) | CXL3 `FitOS` (`Q4 / 3W-NoWP / 3W-WP4K`) | CXL3 `2.0×` (`Q4 / 3W-NoWP / 3W-WP4K`) | CXL3 `3.0×` (`Q4 / 3W-NoWP / 3W-WP4K`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for w in wls:
        def trip(bk, tk):
            t = per_wl[w]["backing"][bk][tk]
            b1 = t["DM_Static_1W64_SD"]
            q_no = t["DM_Static_Q4_64T_MTC512"]
            q_wp = t["DM_Static_Q4_64T_WP4K"]
            s_q = q_no["agg_ipc"] / max(1e-9, b1["agg_ipc"])
            s_no = project_576_ipc(t["DualMode_3Wall_NoWP_StartQ4"], b1, q_no) / max(1e-9, b1["agg_ipc"])
            s_wp = project_576_ipc(t["DualMode_3Wall_WP4K_StartQ4"], b1, q_wp) / max(1e-9, b1["agg_ipc"])
            return f"`{s_q:.2f} / {s_no:.2f} / {s_wp:.2f}`"
        L.append(
            f"| `{w}` | {trip('ddr5','ws_fit_ospage')} | {trip('ddr5','ws_2_0x')} | {trip('ddr5','ws_3_0x')} | "
            f"{trip('cxl3','ws_fit_ospage')} | {trip('cxl3','ws_2_0x')} | {trip('cxl3','ws_3_0x')} |"
        )

    return "\n".join(L) + "\n"


def main():
    t0 = time.perf_counter()
    v2 = json.loads(V2_REF_JSON.read_text())
    wls = sorted(v2["per_workload"].keys())

    tasks = []
    for w in wls:
        pw = v2["per_workload"][w]
        tasks.append((w, pw["category"], pw["mpki_64b"], pw["backing"]))

    print(
        "=== Running 3-Wall Hardware Roofline + 9-Bit PSEL + Fair 4K WayPred Verification "
        "(21 WL x 2 Backing x 4 Tiers x 5 New Configs, max_workers=4) ===",
        flush=True,
    )
    per_wl = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, (wl, data) in enumerate(ex.map(eval_one_workload, tasks), 1):
            per_wl[wl] = data
            d2 = data["backing"]["ddr5"]["ws_2_0x"]
            c_fo = data["backing"]["cxl3"]["ws_fit_ospage"]
            db = max(1e-9, d2["DM_Static_1W64_SD"]["agg_ipc"])
            cb = max(1e-9, c_fo["DM_Static_1W64_SD"]["agg_ipc"])
            d_no = project_576_ipc(d2["DualMode_3Wall_NoWP_StartQ4"], d2["DM_Static_1W64_SD"], d2["DM_Static_Q4_64T_MTC512"]) / db
            d_wp = project_576_ipc(d2["DualMode_3Wall_WP4K_StartQ4"], d2["DM_Static_1W64_SD"], d2["DM_Static_Q4_64T_WP4K"]) / db
            c_no = project_576_ipc(c_fo["DualMode_3Wall_NoWP_StartQ4"], c_fo["DM_Static_1W64_SD"], c_fo["DM_Static_Q4_64T_MTC512"]) / cb
            c_wp = project_576_ipc(c_fo["DualMode_3Wall_WP4K_StartQ4"], c_fo["DM_Static_1W64_SD"], c_fo["DM_Static_Q4_64T_WP4K"]) / cb
            wph = d2["DM_Static_Q4_64T_WP4K"]["waypred_hit_pct"]
            print(
                f"  [{i:2d}/21] {wl:22s}: "
                f"DDR5-2x[NoWP={d_no:.2f}x WP4K={d_wp:.2f}x(WP={wph:4.1f}%)] | "
                f"CXL-FitOS[NoWP={c_no:.2f}x WP4K={c_wp:.2f}x]",
                flush=True,
            )

    agg, regs = aggregate_all(per_wl, wls)
    sim_keys = [s[0] for s in NEW_SPECS]
    ddr5_max_rd = max(per_wl[w]["backing"]["ddr5"][tk][ak]["backing_rd_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)
    ddr5_max_wr = max(per_wl[w]["backing"]["ddr5"][tk][ak]["backing_wr_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)
    cxl3_max_rd = max(per_wl[w]["backing"]["cxl3"][tk][ak]["backing_rd_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)
    cxl3_max_wr = max(per_wl[w]["backing"]["cxl3"][tk][ak]["backing_wr_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)

    res = {
        "schema": "cpu_hbm_dram_cache_3wall_dualmode_v1",
        "source_traces": str(TRACES_NPZ),
        "reused_v2_ref_json_untouched": str(V2_REF_JSON),
        "methodology": {
            "roofline_3wall": "cost_m = max(avg_uncong_lat/MLP_live, N_cores*avg_hbm_bytes/640 GB/s, N_cores*max(avg_bk_rd,avg_bk_wr)/backing_bw_gbs)",
            "psel_9bit": "0..511, init 256, hyst >=280 -> Q4 / <=232 -> 1w_64B, step +-16, 3% deadzone",
            "way_pred_4k": "4096-entry direct-mapped WayPred (8x MTC density = 256 KB equiv vs 512 KB MTC)",
            "q4_truetag_v2": "64T, -4.0% total HBM meta, 512-entry 4-way LRU MTC, 4B+1B SameRow serial tag read",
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
        "regressions_gt5pct_576ch": regs,
        "per_workload": per_wl,
    }
    check_no_nan_inf(res)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    OUT_MD.write_text(generate_markdown_report(res))

    print(
        f"\n=== 3-WALL ROOFLINE + 9-BIT PSEL + FAIR 4K WAYPRED COMPLETE "
        f"(0 NaNs/Infs; DDR5 max RX/TX={ddr5_max_rd:.2f}/{ddr5_max_wr:.2f} GB/s; "
        f"CXL3 max RX/TX={cxl3_max_rd:.2f}/{cxl3_max_wr:.2f} GB/s) in {res['elapsed_s']:.2f}s ===",
        flush=True,
    )
    print(f"  JSON   -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)", flush=True)
    print(f"  REPORT -> {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)", flush=True)
    print(
        f"  Regressions <0.95x @ 576-ch: "
        f"Prev2W(Q4={len(regs['DualMode_LiveMLP_StartQ4'])},1w={len(regs['DualMode_LiveMLP_Start1W64'])}) -> "
        f"3W-NoWP(Q4={len(regs['DualMode_3Wall_NoWP_StartQ4'])},1w={len(regs['DualMode_3Wall_NoWP_Start1W64'])}) | "
        f"3W-WP4K(Q4={len(regs['DualMode_3Wall_WP4K_StartQ4'])},1w={len(regs['DualMode_3Wall_WP4K_Start1W64'])})",
        flush=True,
    )
    for bkey in ("ddr5", "cxl3"):
        print(f"\n--- {bkey.upper()} Geomean vs 1w_64B_SD (32ch / 576ch | % of Oracle) ---", flush=True)
        for ak in [
            "DualMode_LiveMLP_StartQ4", "DualMode_LiveMLP_Start1W64",
            "DualMode_3Wall_NoWP_StartQ4", "DualMode_3Wall_NoWP_Start1W64",
            "DualMode_3Wall_WP4K_StartQ4", "DualMode_3Wall_WP4K_Start1W64",
        ]:
            fo, t1, t2, t3 = (agg[bkey][tk][ak] for tk, _, _, _ in TIERS)
            print(
                f"  {ak:32s}: FitOS={fo['geomean_vs_1w_sd']:.3f}/{fo['geomean_576ch_vs_1w_sd']:.3f}x({fo['geomean_pct_of_oracle_576ch']:.1f}%) | "
                f"1x={t1['geomean_vs_1w_sd']:.3f}/{t1['geomean_576ch_vs_1w_sd']:.3f}x({t1['geomean_pct_of_oracle_576ch']:.1f}%) | "
                f"2x={t2['geomean_vs_1w_sd']:.3f}/{t2['geomean_576ch_vs_1w_sd']:.3f}x({t2['geomean_pct_of_oracle_576ch']:.1f}%) | "
                f"3x={t3['geomean_vs_1w_sd']:.3f}/{t3['geomean_576ch_vs_1w_sd']:.3f}x({t3['geomean_pct_of_oracle_576ch']:.1f}%)",
                flush=True,
            )


if __name__ == "__main__":
    main()
