#!/usr/bin/env python3
"""Fast Strict Regime-1 (1 TB/s Codec + 1 TB/s North Bus) Sufficiency Check
Across 4 Stage-4 Compliant CPU Silicon Tiers (All 3-Wall NoWP Start Q4,
Q4_64T, -4.0% HBM Meta, 512-MTC, 9-bit PSEL, codec_bw_scale=1.0, placement_id=1).

Reuses DM_Static_1W64_SD, DM_Static_Q4_64T_MTC512, and DualMode_3Wall_NoWP_StartQ4 (R2 2.5x, 68ns)
from /home/matt/compression/results/cpu_hbm_dram_cache_3wall_dualmode.json (untouched!).
Writes NEW versioned deliverables only:
  - /home/matt/compression/results/cpu_hbm_dram_cache_strict_r1_check.json
  - /home/matt/compression/CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md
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
R2_REF_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_3wall_dualmode.json")

OUT_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_strict_r1_check.json")
OUT_MD = Path("/home/matt/compression/CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md")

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

TOP5_CODEC_WLS = [
    "gapbs_pr",
    "audio_whisper_cpp",
    "video_x264_yuv",
    "llm_q4km_llamacpp",
    "gapbs_bfs",
]

# 4 Stage-4 Compliant Regime-1 Silicon Tiers:
# (key, label, dist_key, dec_ns, bw_scale, place_id, ucie_ns, ctrl_ns)
R1_TIERS = [
    ("R1_U0_070V_OnChip",        "R1 U0 0.70V On-Chip (`14 ns`, `0 ns` UCIe, `2.50 ns` ctrl, `~7.5 mm²/stk`)",      "U0_K2_1L",         14.0, 1.0, 1, 0.0, 2.50),
    ("R1_D1_050V_BaseDie",       "R1 D1 0.50V Base Die (`42 ns`, `0 ns` UCIe, `8.77 ns` ctrl, `~46 mm²/stk`)",       "D1_K2_2L_6KB",     42.0, 1.0, 1, 0.0, 8.77),
    ("R1_D2_070V_IOChiplet_30ns","R1 D2 0.70V I/O Chiplet (`30 ns`, `4 ns` UCIe, `8.77 ns` ctrl, `~40 mm²/stk`)",    "D2_Dense_1L_HFV3", 30.0, 1.0, 1, 4.0, 8.77),
    ("R1_D2_Conserv68ns",        "R1 D2 Conservative (`68 ns`, `4 ns` UCIe, `8.77 ns` ctrl, `1.0×` vs R2 `2.5×`)",   "D2_Dense_1L_HFV3", 68.0, 1.0, 1, 4.0, 8.77),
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


def out_to_dict(o: TrueTagV2Output, bw_scale: float) -> dict:
    sim_ns = max(1.0, o.sim_time_ns)
    tag_bw_gbs = (o.tag_hbm_rd_bursts * 32.0) / sim_ns
    # Each codec_op processes a 512B block across 32 PCs (1024 * bw_scale GB/s peak codec BW)
    codec_bw_gbs = (o.codec_ops * 512.0) / sim_ns
    codec_duty_pct = min(100.0, 100.0 * codec_bw_gbs / (1024.0 * bw_scale))
    return {
        "agg_ipc": round(o.agg_ipc, 3),
        "ipc_per_core": round(o.ipc_per_core, 4),
        "sim_time_ns": round(o.sim_time_ns, 2),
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
        "hot_uncomp_hit_pct": round(o.hot_uncomp_hit_pct, 2),
        "cold_comp_hit_pct": round(o.cold_comp_hit_pct, 2),
        "tiny_dbc_hit_pct": round(o.tiny_dbc_hit_pct, 2),
        "mtc_hit_pct": round(o.mtc_hit_pct, 2),
        "mean_mlp_live": round(o.mean_mlp_live, 2),
        "final_q4_follower_pct": round(o.final_q4_follower_pct, 1),
        "pred_counter_after_p0": int(o.pred_counter_after_p0),
        "pred_counter_final": int(o.pred_counter_final),
        "total_accesses": int(o.total_accesses),
        "backing_misses": int(o.backing_misses),
        "codec_ops": int(o.codec_ops),
        "codec_bw_gbs": round(codec_bw_gbs, 2),
        "codec_clk_en_duty_pct": round(codec_duty_pct, 2),
        "chunk_switches_p1": int(o.chunk_switches_p1),
        "cache_total_phys_bytes": int(o.cache_total_phys_bytes),
    }


def make_burst_cdf_512(raw: np.ndarray) -> np.ndarray:
    eff = (np.minimum(raw, 512) + 4).astype(np.int32)
    b = (eff + 31) // 32
    b = np.where(b > 14, 16, b).astype(np.uint16)
    b.sort()
    return np.ascontiguousarray(b, dtype=np.uint16)


def eval_one_workload(args_tuple):
    wl, category, mpki, r2_backing = args_tuple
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
        "D1_K2_2L_6KB": make_burst_cdf_512(dists[f"D1_K2_2L_6KB__{wl}__512b"]),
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
            r2_t = r2_backing[bkey][tkey]
            tmap["DM_Static_1W64_SD"] = r2_t["DM_Static_1W64_SD"]
            tmap["DM_Static_Q4_R2_D2_68ns"] = r2_t["DM_Static_Q4_64T_MTC512"]
            tmap["R2_D2_68ns_StartQ4"] = dict(r2_t["DualMode_3Wall_NoWP_StartQ4"])

            # Exact sim_time_ns + codec_clk_en_duty_pct for R2_D2_68ns on Top-5 codec-heavy workloads
            if wl in TOP5_CODEC_WLS:
                c_d2 = cdfs["D2_Dense_1L_HFV3"]
                out_r2 = TrueTagV2Output()
                lib.run_hbm_3wall_dualmode(
                    p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    2, 1, 256, tmode, ov_ratio, 16,
                    512, 4, 0, 0.040,
                    bw_gbs, rtt_ns,
                    2, 4.0, 8.77, 68.0, 2.5,
                    c_d2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(c_d2),
                    42, ctypes.byref(out_r2),
                )
                d_r2 = out_to_dict(out_r2, 2.5)
                assert abs(d_r2["agg_ipc"] - r2_t["DualMode_3Wall_NoWP_StartQ4"]["agg_ipc"]) <= 1e-2, (
                    f"R2 parity mismatch at {wl}/{bkey}/{tkey}: {d_r2['agg_ipc']} vs {r2_t['DualMode_3Wall_NoWP_StartQ4']['agg_ipc']}"
                )
                tmap["R2_D2_68ns_StartQ4"] = d_r2
            else:
                # Reconstruct approx sim_time_ns from exp_inst / ipc_per_core / 3.0 GHz for non-Top5
                r2_d = tmap["R2_D2_68ns_StartQ4"]
                est_ns = max(1.0, float(exp_inst) / max(1e-6, r2_d["ipc_per_core"]) / 3.0)
                cbw = (r2_d["codec_ops"] * 512.0) / est_ns
                r2_d["sim_time_ns"] = round(est_ns, 2)
                r2_d["codec_bw_gbs"] = round(cbw, 2)
                r2_d["codec_clk_en_duty_pct"] = round(min(100.0, 100.0 * cbw / (1024.0 * 2.5)), 2)

            # Run the 4 Stage-4 Regime-1 configs (both DualMode StartQ4 & matching Static Q4 for exact 576-ch!)
            for (rkey, _rlbl, dkey, dec_ns, bw_s, place_id, ucie_ns, ctrl_ns) in R1_TIERS:
                cdf = cdfs[dkey]
                p_c = cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                lc = len(cdf)
                for pmode, suffix in ((1, "__StaticQ4"), (2, "")):
                    out = TrueTagV2Output()
                    lib.run_hbm_3wall_dualmode(
                        p_a, p_w, p_b, p_z,
                        n_cores, seg_len, active_recs, exp_inst,
                        pmode, 1, 256, tmode, ov_ratio, 16,
                        512, 4, 0, 0.040,
                        bw_gbs, rtt_ns,
                        place_id, ucie_ns, ctrl_ns, dec_ns, bw_s,
                        p_c, lc, 42, ctypes.byref(out),
                    )
                    d = out_to_dict(out, bw_s)
                    assert d["backing_rd_bw_gbs"] <= bw_cap, f"{bkey} RX > {bw_cap} at {wl}/{tkey}/{rkey}{suffix}: {d['backing_rd_bw_gbs']}"
                    assert d["backing_wr_bw_gbs"] <= bw_cap, f"{bkey} TX > {bw_cap} at {wl}/{tkey}/{rkey}{suffix}: {d['backing_wr_bw_gbs']}"
                    tmap[f"{rkey}{suffix}"] = d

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
    q4_frac = v["final_q4_follower_pct"] / 100.0
    win_ipc = q4_frac * s_q4["agg_ipc"] + (1.0 - q4_frac) * s_1w["agg_ipc"]
    obs_ipc = v["agg_ipc"]
    if obs_ipc < win_ipc:
        return win_ipc - (win_ipc - obs_ipc) * (32.0 / 576.0)
    return obs_ipc


def aggregate_all(per_wl: dict, wls: list[str]) -> tuple[dict, dict]:
    eval_specs = [
        ("R2_D2_68ns_StartQ4", "Ref R2 D2 68ns (`2.5×` Codec = `2.56 TB/s`, No Bus Cap) [Prior 3-Wall Default]", "DM_Static_Q4_R2_D2_68ns"),
    ] + [(k, lbl, f"{k}__StaticQ4") for (k, lbl, *_rest) in R1_TIERS]

    regressions = {k: [] for k, _, _ in eval_specs}
    agg = {}

    for bkey, _bw, _rtt, _cap, _blbl in BACKING_TIERS:
        agg[bkey] = {}
        for tkey, _tm, _ov, _tlbl in TIERS:
            agg[bkey][tkey] = {}
            for akey, albl, sref_k in eval_specs:
                spds_32, spds_576, pct_orc_576, r1_vs_r2 = [], [], [], []
                lats, duties, cbws, q4_pcts = [], [], [], []
                max_duty = 0.0

                for w in wls:
                    t = per_wl[w]["backing"][bkey][tkey]
                    b1 = t["DM_Static_1W64_SD"]
                    q4_s = t[sref_k]
                    v = t[akey]
                    r2_v = t["R2_D2_68ns_StartQ4"]
                    r2_s = t["DM_Static_Q4_R2_D2_68ns"]

                    orc_ipc = max(b1["agg_ipc"], q4_s["agg_ipc"])
                    sp_32 = v["agg_ipc"] / max(1e-9, b1["agg_ipc"])
                    ipc_576 = project_576_ipc(v, b1, q4_s)
                    sp_576 = ipc_576 / max(1e-9, b1["agg_ipc"])
                    r2_576 = project_576_ipc(r2_v, b1, r2_s)

                    spds_32.append(sp_32)
                    spds_576.append(sp_576)
                    pct_orc_576.append(ipc_576 / max(1e-9, orc_ipc))
                    r1_vs_r2.append(ipc_576 / max(1e-9, r2_576))
                    lats.append(v["avg_read_lat_ns"])
                    duties.append(v["codec_clk_en_duty_pct"])
                    cbws.append(v["codec_bw_gbs"])
                    q4_pcts.append(v["final_q4_follower_pct"])
                    if v["codec_clk_en_duty_pct"] > max_duty:
                        max_duty = v["codec_clk_en_duty_pct"]

                    if sp_576 < 0.95:
                        regressions[akey].append({
                            "wl": w,
                            "backing": bkey,
                            "tier": tkey,
                            "spd_576_vs_1wsd": round(sp_576, 3),
                            "spd_32_vs_1wsd": round(sp_32, 3),
                            "q4_vs_1wsd": round(q4_s["agg_ipc"] / max(1e-9, b1["agg_ipc"]), 3),
                            "final_q4_pct": v["final_q4_follower_pct"],
                            "psel_p0": v["pred_counter_after_p0"],
                            "psel_fin": v["pred_counter_final"],
                            "codec_duty_pct": v["codec_clk_en_duty_pct"],
                        })

                n = len(wls)
                agg[bkey][tkey][akey] = {
                    "label": albl,
                    "geomean_32ch_vs_1w_sd": round(gmean(spds_32), 4),
                    "geomean_576ch_vs_1w_sd": round(gmean(spds_576), 4),
                    "geomean_pct_of_oracle_576ch": round(100.0 * gmean(pct_orc_576), 2),
                    "geomean_vs_r2_d2_68ns_pct": round(100.0 * (gmean(r1_vs_r2) - 1.0), 2),
                    "mean_avg_read_lat_ns": round(sum(lats) / n, 1),
                    "mean_codec_bw_gbs": round(sum(cbws) / n, 1),
                    "mean_codec_duty_pct": round(sum(duties) / n, 2),
                    "max_codec_duty_pct": round(max_duty, 2),
                    "mean_final_q4_pct": round(sum(q4_pcts) / n, 1),
                }

    for k in regressions:
        regressions[k].sort(key=lambda x: x["spd_576_vs_1wsd"])
    return agg, regressions


def generate_markdown_report(res: dict) -> str:
    agg = res["aggregate"]
    per_wl = res["per_workload"]
    regs = res["regressions_gt5pct_576ch"]
    sc = res["sanity_checks"]

    d_fo, d1, d2, d3 = (agg["ddr5"][tk] for tk, _, _, _ in TIERS)
    c_fo, c1, c2, c3 = (agg["cxl3"][tk] for tk, _, _, _ in TIERS)

    L = [
        "# Strict Regime-1 (`1 TB/s` Codec + `1 TB/s` North Bus) Sufficiency Check Across 4 Stage-4 CPU Silicon Tiers",
        "## 3-Wall Hardware Roofline (`NoWP Start Q4`, `Q4_64T`, `-4.0%` HBM Meta, `512`-MTC, `9`-bit `PSEL`) × 21 Real Workloads × Local DDR5 & Pooled CXL 3.0",
        "",
        f"**Strict Regime-1 Hardware Enforcement:** Every `R1_*` config runs with `codec_bw_scale = 1.0` (`32 GB/s/PC = 1,024 GB/s` aggregate codec throughput across 32 PCs) AND `placement_id = 1` (`ext_bus_free_ns`, `ext_x = 16.0 ns` per `512 B` decoded transfer = strict `32 GB/s/PC = 1,024 GB/s` North host bus cap + `16 ns` transfer latency on every compressed DBC-miss decode!). Compared apples-to-apples against our prior `R2_D2_68ns` (`codec_bw_scale = 2.5` = `2.56 TB/s`, `placement_id = 2` zero North bus bottleneck). **Assertions PASSED:** `0` NaNs/Infs; `DDR5 max RX/TX = {sc['ddr5_max_rd_bw_gbs']:.2f}/{sc['ddr5_max_wr_bw_gbs']:.2f} GB/s <= 257.0`; `CXL3 max RX/TX = {sc['cxl3_max_rd_bw_gbs']:.2f}/{sc['cxl3_max_wr_bw_gbs']:.2f} GB/s <= 64.5`.",
        "",
        "---",
        "",
        "## Section 1: 4-Tier DDR5 & CXL 3.0 Geomeans (`576`-ch vs `1w_64B_SD`), `R1 vs R2` Delta & Regression Safety",
        "",
        "| Silicon Tier (`3-Wall NoWP Start Q4`) | `< 0.95×` (`168` cases) | DDR5 `FitOS / 1.0× / 2.0× / 3.0×` (`576`-ch) | DDR5 `Δ vs R2 68ns` (`Fit / 1× / 2× / 3×`) | CXL 3.0 `FitOS / 1.0× / 2.0× / 3.0×` (`576`-ch) | CXL 3.0 `Δ vs R2 68ns` (`Fit / 1× / 2× / 3×`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    order = [
        "R2_D2_68ns_StartQ4",
        "R1_U0_070V_OnChip",
        "R1_D1_050V_BaseDie",
        "R1_D2_070V_IOChiplet_30ns",
        "R1_D2_Conserv68ns",
    ]
    for k in order:
        nr = len(regs[k])
        b = "**" if k != "R2_D2_68ns_StartQ4" else ""
        L.append(
            f"| {b}{d2[k]['label']}{b} | **`{nr} / 168`** (`{100.0*(168-nr)/168.0:.1f}%`) | "
            f"`{d_fo[k]['geomean_576ch_vs_1w_sd']:.3f}× / {d1[k]['geomean_576ch_vs_1w_sd']:.3f}× / {d2[k]['geomean_576ch_vs_1w_sd']:.3f}× / {d3[k]['geomean_576ch_vs_1w_sd']:.3f}×` | "
            f"`{d_fo[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}% / {d1[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}% / {d2[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}% / {d3[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}%` | "
            f"`{c_fo[k]['geomean_576ch_vs_1w_sd']:.3f}× / {c1[k]['geomean_576ch_vs_1w_sd']:.3f}× / {c2[k]['geomean_576ch_vs_1w_sd']:.3f}× / {c3[k]['geomean_576ch_vs_1w_sd']:.3f}×` | "
            f"`{c_fo[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}% / {c1[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}% / {c2[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}% / {c3[k]['geomean_vs_r2_d2_68ns_pct']:+.2f}%` |"
        )

    L.extend([
        "",
        "### Key Verdict on Strict Regime-1 Sufficiency (`R1_D2_Conserv68ns` vs. `R2_D2_68ns` Apples-to-Apples)",
        f"- **Exact `R1 (1.0× + 1 TB/s bus)` vs. `R2 (2.5×)` Delta at identical `68 ns` D2 decode:**",
        f"  - **DDR5:** `FitOS = {d_fo['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`, `1.0× = {d1['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`, `2.0× = {d2['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`, `3.0× = {d3['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`.",
        f"  - **CXL 3.0:** `FitOS = {c_fo['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`, `1.0× = {c1['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`, `2.0× = {c2['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`, `3.0× = {c3['R1_D2_Conserv68ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%`.",
        f"- **With REAL `0.70 V` `30 ns` D2 I/O Chiplet (`R1_D2_070V_IOChiplet_30ns`, strict R1 `1.0×` + `1 TB/s` bus):**",
        f"  - **DDR5:** `FitOS = {d_fo['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×`, `1.0× = {d1['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×`, `2.0× = {d2['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×` (`{d2['R1_D2_070V_IOChiplet_30ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%` vs R2 `68 ns`!), `3.0× = {d3['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×` (`{d3['R1_D2_070V_IOChiplet_30ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%` vs R2 `68 ns`!).",
        f"  - **CXL 3.0:** `FitOS = {c_fo['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×`, `1.0× = {c1['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×`, `2.0× = {c2['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×` (`{c2['R1_D2_070V_IOChiplet_30ns']['geomean_vs_r2_d2_68ns_pct']:+.2f}%` vs R2 `68 ns`!), `3.0× = {c3['R1_D2_070V_IOChiplet_30ns']['geomean_576ch_vs_1w_sd']:.3f}×`.",
        f"- **Peak Codec Engine Duty Cycle across all 21 WLs (mean / max at `2.0×` DDR5):** `R1_D2_Conserv68ns` = `{d2['R1_D2_Conserv68ns']['mean_codec_duty_pct']:.1f}%` mean / `{d2['R1_D2_Conserv68ns']['max_codec_duty_pct']:.1f}%` max (`{d2['R1_D2_Conserv68ns']['mean_codec_bw_gbs']:.1f} GB/s` mean codec BW vs `1,024 GB/s` R1 capacity!).",
        "",
        "---",
        "",
        "## Section 2: Top-5 Codec-Heavy Workloads Audit — `R1 (1.0× + 1 TB/s Bus)` vs. `R2 (2.5×)` (`2.0×` DDR5 & `2.0×` CXL 3.0)",
        "",
        "| Workload (`Tier`) | `R2 D2 68ns` (`IPC` / `Lat` / `Codec BW` / `Duty%`) | **`R1 D2 68ns` (`IPC` / `Δ%` / `Lat` / `Codec BW` / `Duty%`)** | **`R1 D2 30ns` (`IPC` / `Δ% vs R2` / `Lat` / `Duty%`)** | **`R1 D1 42ns` (`IPC` / `Lat` / `Duty%`)** | **`R1 U0 14ns` (`IPC` / `Lat` / `Duty%`)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for bkey, blbl in (("ddr5", "DDR5 `2.0×`"), ("cxl3", "CXL3 `2.0×`")):
        for w in TOP5_CODEC_WLS:
            t = per_wl[w]["backing"][bkey]["ws_2_0x"]
            r2 = t["R2_D2_68ns_StartQ4"]
            r1_68 = t["R1_D2_Conserv68ns"]
            r1_30 = t["R1_D2_070V_IOChiplet_30ns"]
            r1_d1 = t["R1_D1_050V_BaseDie"]
            r1_u0 = t["R1_U0_070V_OnChip"]
            d68 = 100.0 * (r1_68["agg_ipc"] / max(1e-9, r2["agg_ipc"]) - 1.0)
            d30 = 100.0 * (r1_30["agg_ipc"] / max(1e-9, r2["agg_ipc"]) - 1.0)
            L.append(
                f"| `{w}` ({blbl}) | `{r2['agg_ipc']:.1f}` / `{r2['avg_read_lat_ns']:.1f}ns` / `{r2['codec_bw_gbs']:.0f} GB/s` / `{r2['codec_clk_en_duty_pct']:.1f}%` | "
                f"**`{r1_68['agg_ipc']:.1f}`** (`{d68:+.1f}%`) / `{r1_68['avg_read_lat_ns']:.1f}ns` / `{r1_68['codec_bw_gbs']:.0f} GB/s` / **`{r1_68['codec_clk_en_duty_pct']:.1f}%`** | "
                f"**`{r1_30['agg_ipc']:.1f}`** (`{d30:+.1f}%`) / `{r1_30['avg_read_lat_ns']:.1f}ns` / `{r1_30['codec_clk_en_duty_pct']:.1f}%` | "
                f"`{r1_d1['agg_ipc']:.1f}` / `{r1_d1['avg_read_lat_ns']:.1f}ns` / `{r1_d1['codec_clk_en_duty_pct']:.1f}%` | "
                f"`{r1_u0['agg_ipc']:.1f}` / `{r1_u0['avg_read_lat_ns']:.1f}ns` / `{r1_u0['codec_clk_en_duty_pct']:.1f}%` |"
            )

    L.extend([
        "",
        "---",
        "",
        "## Section 3: Exhaustive `>5%` Regression Audit (`< 0.95×` vs. `1w_64B_SD`) Across All `168` Cases at `576`-ch Scale",
        "",
    ])
    for k in order:
        rlist = regs[k]
        L.append(f"### `{k}`: **`{len(rlist)} / 168`** cases `< 0.95×` (`{100.0*(168-len(rlist))/168.0:.1f}%` regression-free!)")
        L.append("")
        if not rlist:
            L.append("*Zero regressions `< 0.95×` across all 168 cases!*")
        else:
            L.extend([
                "| Workload | Backing | Tier | `576-ch` `vs 1wSD` | `32-ch` `vs 1wSD` | Static `Q4` `vs 1wSD` | Final `Q4%` | `PSEL` (`P0→Fin`) | `Codec Duty%` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for it in rlist:
                L.append(
                    f"| `{it['wl']}` | `{it['backing']}` | `{it['tier']}` | "
                    f"**`{it['spd_576_vs_1wsd']:.3f}×`** | `{it['spd_32_vs_1wsd']:.3f}×` | "
                    f"`{it['q4_vs_1wsd']:.3f}×` | `{it['final_q4_pct']:.0f}%` | "
                    f"`{it['psel_p0']}→{it['psel_fin']}` | `{it['codec_duty_pct']:.1f}%` |"
                )
        L.append("")

    return "\n".join(L) + "\n"


def main():
    t0 = time.perf_counter()
    r2_ref = json.loads(R2_REF_JSON.read_text())
    wls = sorted(r2_ref["per_workload"].keys())

    tasks = []
    for w in wls:
        pw = r2_ref["per_workload"][w]
        tasks.append((w, pw["category"], pw["mpki_64b"], pw["backing"]))

    print(
        "=== Running Strict Regime-1 (1 TB/s Codec + 1 TB/s North Bus) CPU Sufficiency Check "
        "(21 WL x 2 Backing x 4 Tiers x 4 R1 Tiers [DM+Static], max_workers=4) ===",
        flush=True,
    )
    per_wl = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, (wl, data) in enumerate(ex.map(eval_one_workload, tasks), 1):
            per_wl[wl] = data
            d2 = data["backing"]["ddr5"]["ws_2_0x"]
            r2 = d2["R2_D2_68ns_StartQ4"]
            r1 = d2["R1_D2_Conserv68ns"]
            r30 = d2["R1_D2_070V_IOChiplet_30ns"]
            d68 = 100.0 * (r1["agg_ipc"] / max(1e-9, r2["agg_ipc"]) - 1.0)
            d30 = 100.0 * (r30["agg_ipc"] / max(1e-9, r2["agg_ipc"]) - 1.0)
            print(
                f"  [{i:2d}/21] {wl:22s}: DDR5-2x R2={r2['agg_ipc']:5.1f} | "
                f"R1-68={r1['agg_ipc']:5.1f}({d68:+5.1f}%, duty={r1['codec_clk_en_duty_pct']:4.1f}%) | "
                f"R1-30={r30['agg_ipc']:5.1f}({d30:+5.1f}%)",
                flush=True,
            )

    agg, regs = aggregate_all(per_wl, wls)
    sim_keys = [f"{k}{s}" for (k, *_r) in R1_TIERS for s in ("", "__StaticQ4")]
    ddr5_max_rd = max(per_wl[w]["backing"]["ddr5"][tk][ak]["backing_rd_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)
    ddr5_max_wr = max(per_wl[w]["backing"]["ddr5"][tk][ak]["backing_wr_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)
    cxl3_max_rd = max(per_wl[w]["backing"]["cxl3"][tk][ak]["backing_rd_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)
    cxl3_max_wr = max(per_wl[w]["backing"]["cxl3"][tk][ak]["backing_wr_bw_gbs"] for w in wls for tk, _, _, _ in TIERS for ak in sim_keys)

    res = {
        "schema": "cpu_hbm_dram_cache_strict_r1_check_v1",
        "source_traces": str(TRACES_NPZ),
        "reused_r2_ref_json_untouched": str(R2_REF_JSON),
        "methodology": {
            "strict_r1_enforcement": "codec_bw_scale=1.0 (32 GB/s/PC = 1,024 GB/s aggregate codec) + placement_id=1 (ext_bus_free_ns, 16 ns / 512B = 1,024 GB/s North bus cap)",
            "dualmode_controller": "3-Wall Roofline NoWP Start Q4 (Q4_64T, -4.0% HBM meta, 512-MTC, 9-bit PSEL 0..511)",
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
        f"\n=== STRICT REGIME-1 CPU CHECK COMPLETE (0 NaNs/Infs; "
        f"DDR5 max RX/TX={ddr5_max_rd:.2f}/{ddr5_max_wr:.2f} GB/s; "
        f"CXL3 max RX/TX={cxl3_max_rd:.2f}/{cxl3_max_wr:.2f} GB/s) in {res['elapsed_s']:.2f}s ===",
        flush=True,
    )
    print(f"  JSON   -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)", flush=True)
    print(f"  REPORT -> {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)", flush=True)
    for k in ["R2_D2_68ns_StartQ4", "R1_U0_070V_OnChip", "R1_D1_050V_BaseDie", "R1_D2_070V_IOChiplet_30ns", "R1_D2_Conserv68ns"]:
        d_fo, d1, d2, d3 = (agg["ddr5"][tk][k] for tk, _, _, _ in TIERS)
        c_fo, c1, c2, c3 = (agg["cxl3"][tk][k] for tk, _, _, _ in TIERS)
        print(
            f"  {k:26s} [reg={len(regs[k]):2d}/168]: "
            f"DDR5={d_fo['geomean_576ch_vs_1w_sd']:.3f}/{d1['geomean_576ch_vs_1w_sd']:.3f}/{d2['geomean_576ch_vs_1w_sd']:.3f}/{d3['geomean_576ch_vs_1w_sd']:.3f}x "
            f"(d2={d2['geomean_vs_r2_d2_68ns_pct']:+.2f}%) | "
            f"CXL3={c_fo['geomean_576ch_vs_1w_sd']:.3f}/{c1['geomean_576ch_vs_1w_sd']:.3f}/{c2['geomean_576ch_vs_1w_sd']:.3f}/{c3['geomean_576ch_vs_1w_sd']:.3f}x "
            f"(d2={c2['geomean_vs_r2_d2_68ns_pct']:+.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
