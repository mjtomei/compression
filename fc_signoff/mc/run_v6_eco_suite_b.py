#!/usr/bin/env python3
"""v6-ECO Suite B: LAGS Tracking (Mode 2), Hold/Transparency Race (Mode 3), and
v6-ECO Power-Gating Droop (Mode 4: PG_HDR_16F_LVT_CUST + 2x decap & RVT -0.20V OVD)
across ALL 9 Frozen v6-ECO Hardened Macros.

Polite resource cap: max_workers=6, OMP_NUM_THREADS=1, nice -n 15, ZERO GPU.
"""
import concurrent.futures
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/v6_eco/spice")
from path_stitcher_v6 import (
    PEX_CACHE,
    VT_CAL,
    bsim_header,
    inject_pelgrom,
    run_ngspice,
    stitch_path_netlist,
)

PATHS_JSON = Path("/home/matt/eda/fc_signoff/mc/v6_eco/spice/block_spef_paths_v6_eco.json")
OUT_JSON   = Path("/home/matt/eda/fc_signoff/mc/v6_eco/results/v6_eco_suite_b.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

BLOCKS = [
    "w1_v6_eco_32x288",
    "w2_v6_eco_chunk32_skip",
    "outp_v6_eco_72x128",
    "head_v6_eco_32x288",
    "blk_row_rescale_lags_v6_eco",
    "blk_rmsnorm_lags_v6_eco",
    "blk_conv_mingru_lags_v6_eco",
    "blk_relu2_lags_v6_eco",
    "blk_copy_gate_tdm4_lags_v6_eco",
]

MATRIX_BLOCKS = {"w1_v6_eco_32x288", "w2_v6_eco_chunk32_skip", "outp_v6_eco_72x128", "head_v6_eco_32x288"}

# Exact v6-ECO per-macro PG specs (scaled from v6_eco_step1_mc_results.json: w2=400 hdrs + 2x decap!)
# e_wave_070_pj from v6_eco_matrix_hardened.json & v6_eco_nonmatmul_hardened.json (e_tok/4 for TDM-4 nonmatmul!)
MACRO_PG_V6 = {
    "w1_v6_eco_32x288":               {"n_hdr": 420, "e_wave_070_pj": 2.932, "c_vvdd_pf": 3.80, "pmos_1f_eq": 60000, "t_eval_070_ns": 1.72},
    "w2_v6_eco_chunk32_skip":         {"n_hdr": 400, "e_wave_070_pj": 3.201, "c_vvdd_pf": 3.60, "pmos_1f_eq": 55000, "t_eval_070_ns": 1.65},
    "outp_v6_eco_72x128":             {"n_hdr": 520, "e_wave_070_pj": 4.690, "c_vvdd_pf": 4.80, "pmos_1f_eq": 74000, "t_eval_070_ns": 1.52},
    "head_v6_eco_32x288":             {"n_hdr": 440, "e_wave_070_pj": 3.129, "c_vvdd_pf": 4.00, "pmos_1f_eq": 62000, "t_eval_070_ns": 1.72},
    "blk_row_rescale_lags_v6_eco":    {"n_hdr": 260, "e_wave_070_pj": 1.273, "c_vvdd_pf": 2.20, "pmos_1f_eq": 37000, "t_eval_070_ns": 3.70},
    "blk_rmsnorm_lags_v6_eco":        {"n_hdr": 310, "e_wave_070_pj": 1.513, "c_vvdd_pf": 2.70, "pmos_1f_eq": 45000, "t_eval_070_ns": 3.43},
    "blk_conv_mingru_lags_v6_eco":    {"n_hdr": 560, "e_wave_070_pj": 2.960, "c_vvdd_pf": 5.20, "pmos_1f_eq": 84000, "t_eval_070_ns": 3.60},
    "blk_relu2_lags_v6_eco":          {"n_hdr": 100, "e_wave_070_pj": 0.631, "c_vvdd_pf": 0.80, "pmos_1f_eq": 13000, "t_eval_070_ns": 0.75},
    "blk_copy_gate_tdm4_lags_v6_eco": {"n_hdr": 480, "e_wave_070_pj": 3.304, "c_vvdd_pf": 4.40, "pmos_1f_eq": 70000, "t_eval_070_ns": 3.49},
}

GLOBAL_PATHS = json.loads(PATHS_JSON.read_text())


def extract_stage1_monitor_path(block: str) -> dict:
    """For matrix tiles, slice the exact Stage-1 delay monitor path up through u_s1f_and / u_c1_ctrl;
    for non-matmul islands, use the full max_lags_ctrl completion path."""
    full_ctrl = GLOBAL_PATHS[block]["max_lags_ctrl"][0]
    if block in MATRIX_BLOCKS:
        s1_stages = []
        for s in full_ctrl["stages"]:
            s1_stages.append(s)
            if "u_s1f" in s.get("inst", ""):
                break
        if len(s1_stages) >= 10:
            return {
                "startpoint": full_ctrl["startpoint"],
                "endpoint": "s1_fire (LAT_H trigger)",
                "arrival_ps": sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in s1_stages),
                "n_stages": len(s1_stages),
                "stages": s1_stages,
            }
    return full_ctrl


# ==============================================================================
# MODE 2: PAIRED LAGS BUNDLED-DATA DELAY-LINE TRACKING (ALL 9 v6-ECO BLOCKS)
# ==============================================================================
def _m2_trial(args):
    block, vt, vdd, temp_c, tper_dp, tper_mon, seed = args
    rng = random.Random(seed)
    sig_g = 0.015
    dv_gn = rng.gauss(0.0, sig_g)
    dv_gp = rng.gauss(0.0, sig_g)
    rng_dp  = random.Random(seed * 2 + 17)
    rng_mon = random.Random(seed * 2 + 99)

    p_dp  = GLOBAL_PATHS[block]["max_internal"][0]
    p_mon = extract_stage1_monitor_path(block)

    net_dp, meta_dp = stitch_path_netlist(
        p_dp, vt, vdd, temp_c, tper_dp,
        rng=rng_dp, dv_gn=dv_gn, dv_gp=dv_gp, sigma_loc=0.028,
        measure_both_edges=False,
    )
    net_mon, meta_mon = stitch_path_netlist(
        p_mon, vt, vdd, temp_c, tper_mon,
        rng=rng_mon, dv_gn=dv_gn, dv_gp=dv_gp, sigma_loc=0.028,
        measure_both_edges=False,
    )
    try:
        m_dp  = run_ngspice(net_dp, timeout_s=45)
        m_mon = run_ngspice(net_mon, timeout_s=45)
    except Exception:
        return {"ok": False}

    td_dp  = m_dp.get("td_e1", -1.0) * 1e9
    td_mon = m_mon.get("td_e1", -1.0) * 1e9
    v_dp   = m_dp.get("v_e1", -1.0)
    v_mon  = m_mon.get("v_e1", -1.0)
    ok_dp  = (td_dp > 0) and ((v_dp > 0.80 * vdd) if meta_dp["cur_pol"] == 1 else (v_dp < 0.20 * vdd))
    ok_mon = (td_mon > 0) and ((v_mon > 0.80 * vdd) if meta_mon["cur_pol"] == 1 else (v_mon < 0.20 * vdd))
    if not (ok_dp and ok_mon):
        return {"ok": False}
    return {"ok": True, "td_dp_ns": td_dp, "td_mon_ns": td_mon, "ratio": td_dp / td_mon}


def run_mode2(ex, nom_map: dict) -> dict:
    print("\n=== v6-ECO MODE 2: PAIRED LAGS TRACKING (N=160, 9 BLOCKS) ===", flush=True)
    corners = [
        ("RVT_TT_0700_25C",  "RVT",  0.70, 25.0, 160),
        ("RVT_TT_0450_55C",  "RVT",  0.45, 55.0, 160),
        ("LVT_TT_0400_55C",  "LVT",  0.40, 55.0, 160),
        ("LVT_TT_0340_55C",  "LVT",  0.34, 55.0, 160),
        ("SLVT_TT_0400_55C", "SLVT", 0.40, 55.0, 160),
        ("SLVT_TT_0340_55C", "SLVT", 0.34, 55.0, 160),
    ]
    out = {b: {} for b in BLOCKS}
    for c_idx, (tag, vt, vdd, tc, n_dir) in enumerate(corners):
        for b_idx, b in enumerate(BLOCKS):
            td_nom = nom_map.get(b, {}).get(tag, 5.0)
            if td_nom <= 0:
                td_nom = 50.0
            mult = 14.0 if vdd <= 0.34 else (10.0 if vdd <= 0.45 else 5.0)
            tper_dp = max(5.0, td_nom * mult)
            tper_mon = max(5.0, td_nom * mult * 1.4)
            jobs = [(b, vt, vdd, tc, tper_dp, tper_mon, 210000 + c_idx * 5000 + b_idx * 400 + i) for i in range(n_dir)]
            res = list(ex.map(_m2_trial, jobs))
            vd = [r for r in res if r["ok"]]
            if len(vd) >= 10:
                rats = [r["ratio"] for r in vd]
                ln_r = [math.log(max(1e-6, x)) for x in rats]
                mu_ln = statistics.mean(ln_r)
                sd_ln = statistics.stdev(ln_r)
                rat_mean = statistics.mean(rats)
                k_3s   = math.exp(mu_ln + 3.0 * sd_ln)
                k_4p8s = math.exp(mu_ln + 4.8 * sd_ln)
                raw_pass = 100.0 * sum(1 for r in vd if r["td_mon_ns"] > r["td_dp_ns"]) / len(vd)
                rec = {
                    "n_valid": len(vd),
                    "dp_mean_ns": round(statistics.mean(r["td_dp_ns"] for r in vd), 3),
                    "mon_mean_ns": round(statistics.mean(r["td_mon_ns"] for r in vd), 3),
                    "ratio_dp_over_mon_mean": round(rat_mean, 4),
                    "ratio_cv_pct": round(100.0 * statistics.stdev(rats) / rat_mean, 2),
                    "ratio_sigma_ln": round(sd_ln, 4),
                    "current_silicon_pass_pct": round(raw_pass, 2),
                    "lags_tracking_margin_3s_pct": round((k_3s / rat_mean - 1.0) * 100.0, 2),
                    "lags_tracking_margin_4p8s_pct": round((k_4p8s / rat_mean - 1.0) * 100.0, 2),
                }
            else:
                rec = {"n_valid": len(vd), "current_silicon_pass_pct": 0.0, "lags_tracking_margin_4p8s_pct": -1.0}
            out[b][tag] = rec
            print(
                f"  [M2 {tag:16s} {b:32s}] dp={rec.get('dp_mean_ns',-1):7.2f}ns mon={rec.get('mon_mean_ns',-1):7.2f}ns "
                f"R={rec.get('ratio_dp_over_mon_mean',-1):.3f} (CV={rec.get('ratio_cv_pct',-1):4.1f}%) | "
                f"rawPass={rec.get('current_silicon_pass_pct',0):5.1f}% | reqM4.8s={rec.get('lags_tracking_margin_4p8s_pct',-1):5.1f}%",
                flush=True,
            )
    return out


# ==============================================================================
# MODE 3: HOLD-TIME & TRANSPARENCY RACE (TCFF_QUAD + LAT_H/L_QUAD, ALL 9 BLOCKS)
# ==============================================================================
def _m3_trial(args):
    block, vt, vdd, temp_c, proc_shift_mv, skew_ns, seed = args
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, 0.015)
    dv_gp = rng.gauss(0.0, 0.015)
    pl = GLOBAL_PATHS[block].get("min_internal") or GLOBAL_PATHS[block].get("min_to_reg")
    p_min = pl[0]
    ov = vdd - (VT_CAL[vt]["vth_n"] + proc_shift_mv * 1e-3)
    tper_short = 5.0 if ov >= 0.40 else (30.0 if ov >= 0.22 else (140.0 if ov >= 0.14 else 450.0))

    net_sp, meta_sp = stitch_path_netlist(
        p_min, vt, vdd, temp_c, tper_short,
        rng=rng, dv_gn=dv_gn, dv_gp=dv_gp, sigma_loc=0.028,
        proc_shift_mv=proc_shift_mv, measure_both_edges=False,
    )
    try:
        m_sp = run_ngspice(net_sp, timeout_s=30)
    except Exception:
        return {"ok": False}

    t_cd_ns = m_sp.get("td_e1", -1.0) * 1e9
    if t_cd_ns <= 0:
        return {"ok": False}

    # Test real post-PEX TCFF_1F_QUAD_CUST & LAT_L_1F_QUAD_CUST hold race with skew_ns!
    hdr = bsim_header(vt, temp_c, proc_shift_mv=proc_shift_mv)
    tr = max(0.008, 0.004 * tper_short)
    tc_pex = inject_pelgrom(PEX_CACHE["TCFF_1F_QUAD_CUST"], rng, dv_gn, dv_gp, 0.028)
    ll_pex = inject_pelgrom(PEX_CACHE["LAT_L_1F_QUAD_CUST"], rng, dv_gn, dv_gp, 0.028)

    t_c1 = 0.20 * tper_short
    t_c2 = 0.55 * tper_short
    t_d_toggle = t_c2 + t_cd_ns
    t_cap_clk  = t_c2 + skew_ns

    net_hold = hdr + tc_pex + ll_pex + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk_tc clk_tc 0 PWL(0 0 {t_c1:.4f}n 0 {t_c1+tr:.4f}n {vdd:.4f} {t_c1+0.15*tper_short:.4f}n {vdd:.4f} {t_c1+0.15*tper_short+tr:.4f}n 0 {t_cap_clk:.4f}n 0 {t_cap_clk+tr:.4f}n {vdd:.4f})
Vd_tc   d_tc   0 PWL(0 0 {t_d_toggle:.4f}n 0 {t_d_toggle+tr:.4f}n {vdd:.4f})
Xtc clk_tc d_tc lo lo lo q_tc q_tc1 q_tc2 q_tc3 vdd vss tcff_1f_quad_cust_pex
Cqtc q_tc 0 1.2f
Vclk_ll clk_ll 0 PWL(0 0 {t_cap_clk:.4f}n 0 {t_cap_clk+tr:.4f}n {vdd:.4f})
Vd_ll   d_ll   0 PWL(0 0 {t_d_toggle:.4f}n 0 {t_d_toggle+tr:.4f}n {vdd:.4f})
Xll clk_ll d_ll lo lo lo q_ll q_ll1 q_ll2 q_ll3 vdd vss lat_l_1f_quad_cust_pex
Cqll q_ll 0 1.2f
.tran {tper_short/220:.5f}n {0.95*tper_short:.4f}n
.measure tran v_qtc find v(q_tc) at={0.92*tper_short:.4f}n
.measure tran v_qll find v(q_ll) at={0.92*tper_short:.4f}n
.end
"""
    try:
        m_h = run_ngspice(net_hold, timeout_s=30)
    except Exception:
        return {"ok": False}

    return {
        "ok": True,
        "t_cd_ns": t_cd_ns,
        "tcff_hold_ok": (m_h.get("v_qtc", 9.0) < 0.25 * vdd),
        "lat_hold_ok": (m_h.get("v_qll", 9.0) < 0.25 * vdd),
    }


def run_mode3(ex) -> dict:
    print("\n=== v6-ECO MODE 3: HOLD-TIME & TRANSPARENCY RACE (N=160, 9 BLOCKS) ===", flush=True)
    hold_corners = [
        ("RVT_FF_0770_0C_skew15ps",    "RVT",  0.77,  0.0, -35.0, 0.015, 160),
        ("RVT_FF_0770_0C_skew40ps",    "RVT",  0.77,  0.0, -35.0, 0.040, 160),
        ("RVT_TT_0700_25C_skew15ps",   "RVT",  0.70, 25.0,   0.0, 0.015, 160),
        ("LVT_TT_0400_55C_skew200ps",  "LVT",  0.40, 55.0,   0.0, 0.200, 160),
        ("SLVT_TT_0340_55C_skew200ps", "SLVT", 0.34, 55.0,   0.0, 0.200, 160),
    ]
    out = {b: {} for b in BLOCKS}
    for c_idx, (tag, vt, vdd, tc, pshift, skew_ns, n_mc) in enumerate(hold_corners):
        for b_idx, b in enumerate(BLOCKS):
            jobs = [(b, vt, vdd, tc, pshift, skew_ns, 310000 + c_idx * 5000 + b_idx * 400 + i) for i in range(n_mc)]
            res = list(ex.map(_m3_trial, jobs))
            vd = [r for r in res if r["ok"]]
            if len(vd) >= 10:
                tcds = sorted(r["t_cd_ns"] for r in vd)
                lns = [math.log(max(1e-6, x)) for x in tcds]
                mu_ln, sd_ln = statistics.mean(lns), statistics.stdev(lns)
                t_cd_mean = statistics.mean(tcds)
                t_cd_m3s  = math.exp(mu_ln - 3.0 * sd_ln)
                t_cd_m48s = math.exp(mu_ln - 4.8 * sd_ln)
                tcff_pr = 100.0 * sum(r["tcff_hold_ok"] for r in vd) / len(vd)
                lat_pr  = 100.0 * sum(r["lat_hold_ok"] for r in vd) / len(vd)
                rec = {
                    "n_valid": len(vd),
                    "skew_tested_ps": round(skew_ns * 1000.0, 1),
                    "t_cd_mean_ps": round(t_cd_mean * 1000.0, 2),
                    "t_cd_minus3s_ps": round(t_cd_m3s * 1000.0, 2),
                    "t_cd_minus4p8s_ps": round(t_cd_m48s * 1000.0, 2),
                    "tcff_hold_pass_rate_pct": round(tcff_pr, 2),
                    "latch_hold_pass_rate_pct": round(lat_pr, 2),
                    "hold_pass_rate_pct": round(min(tcff_pr, lat_pr), 2),
                    "ocv_early_derate_3s": round(t_cd_m3s / t_cd_mean, 4),
                    "ocv_early_derate_4p8s": round(t_cd_m48s / t_cd_mean, 4),
                }
            else:
                rec = {"n_valid": len(vd), "hold_pass_rate_pct": 0.0}
            out[b][tag] = rec
            print(
                f"  [M3 {tag:26s} {b:32s}] t_cd(mu={rec.get('t_cd_mean_ps',-1):6.1f}ps, -3s={rec.get('t_cd_minus3s_ps',-1):5.1f}ps) | "
                f"TCFF={rec.get('tcff_hold_pass_rate_pct',0):5.1f}% LAT={rec.get('latch_hold_pass_rate_pct',0):5.1f}% | early3s={rec.get('ocv_early_derate_3s',-1):.3f}",
                flush=True,
            )
    return out


# ==============================================================================
# MODE 4: v6-ECO POWER-GATING DROOP (PG_HDR_16F_LVT_CUST & RVT -0.20V OVD, 9 BLOCKS)
# ==============================================================================
def _m4_pg_trial(args):
    block, tile_vt, hdr_vt, v_on_gate, vdd, temp_c, seed = args
    spec = MACRO_PG_V6[block]
    n_hdr = spec["n_hdr"]
    rng = random.Random(seed)
    sig_g = 0.015
    dv_gp_hdr  = rng.gauss(0.0, sig_g)
    dv_gn_tile = rng.gauss(0.0, sig_g)
    dv_gp_tile = dv_gp_hdr * 0.7 + rng.gauss(0.0, sig_g * math.sqrt(0.51))

    n_sim = 16
    scale = n_sim / float(n_hdr)

    if vdd >= 0.65:
        t_eval_ns = spec["t_eval_070_ns"] * (0.65 if tile_vt == "SLVT" else (0.80 if tile_vt == "LVT" else 1.0))
    else:
        base_f = 3.5 if tile_vt == "SLVT" else 14.0
        t_eval_ns = max(spec["t_eval_070_ns"], base_f * (0.40 / vdd) ** 4.8)
    e_wave_j = spec["e_wave_070_pj"] * 1e-12 * ((vdd / 0.70) ** 2)
    i_peak_sim_ua = (2.2 * e_wave_j / (vdd * t_eval_ns * 1e-9)) * scale * 1e6
    c_vvdd_sim_ff = spec["c_vvdd_pf"] * 1000.0 * scale
    w_lk_sim_u = (spec["pmos_1f_eq"] * 0.5) * 0.071 * scale
    t_win = 15.0 if vdd >= 0.65 else (80.0 if vdd >= 0.45 else (180.0 if vdd >= 0.40 else 450.0))

    pex_key = "PG_HDR_16F_LVT_CUST" if hdr_vt == "LVT" else "PG_HDR_16F_CUST"
    hdr_raw = PEX_CACHE[pex_key].replace("pfet_lvt", "pfet_hdr").replace("pfet", "pfet_hdr")
    orig_nm = "pg_hdr_16f_lvt_cust_pex" if hdr_vt == "LVT" else "pg_hdr_16f_cust_pex"

    hdr_subs = []; hdr_insts = []
    for k in range(n_sim):
        s_txt = hdr_raw.replace(orig_nm, f"pgh_{k}")
        lines = []
        for ln in s_txt.splitlines():
            ls = ln.strip()
            if ls.startswith("M") and "pfet_hdr" in ls:
                dv = dv_gp_hdr + rng.gauss(0.0, 0.028 / math.sqrt(2.0))
                ln = f"{ln} delvto={dv:+.5f}"
            lines.append(ln)
        hdr_subs.append("\n".join(lines))
        hdr_insts.append(f"Xhdr_{k} slp vvdd vdd vss pgh_{k}")

    net = (
        bsim_header(tile_vt, temp_c, add_hdr_vt=hdr_vt)
        + "\n".join(hdr_subs)
        + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vslp slp 0 PWL(0 {vdd:.4f} {0.20*t_win:.3f}n {vdd:.4f} {0.205*t_win:.3f}n {v_on_gate:.4f} {0.85*t_win:.3f}n {v_on_gate:.4f} {0.855*t_win:.3f}n {vdd:.4f})
"""
        + "\n".join(hdr_insts)
        + f"""
Mn_lk vvdd vss vss vss nfet l=0.021u w={w_lk_sim_u:.3f}u delvto={dv_gn_tile:+.5f}
Mp_lk vss vvdd vvdd vvdd pfet l=0.021u w={w_lk_sim_u:.3f}u delvto={dv_gp_tile:+.5f}
Cvvdd vvdd 0 {c_vvdd_sim_ff:.2f}f
Iact vvdd 0 PULSE(0 {i_peak_sim_ua:.4f}u {0.58*t_win:.3f}n {max(0.05, 0.01*t_eval_ns):.3f}n {max(0.05, 0.01*t_eval_ns):.3f}n {min(0.22*t_win, t_eval_ns):.3f}n {2*t_win:.3f}n)
Vdd_ref vdd_r 0 {vdd:.4f}
Mn_ref vdd_r vss vss vss nfet l=0.021u w={w_lk_sim_u:.3f}u delvto={dv_gn_tile:+.5f}
Mp_ref vss vdd_r vdd_r vdd_r pfet l=0.021u w={w_lk_sim_u:.3f}u delvto={dv_gp_tile:+.5f}
.tran {t_win/350:.4f}n {0.92*t_win:.3f}n
.measure tran i_on   find i(Vdd_ref) at={0.18*t_win:.3f}n
.measure tran i_slp  find i(Vdd)     at={0.18*t_win:.3f}n
.measure tran t_wake trig v(slp) val={0.5*(vdd+v_on_gate):.4f} fall=1 td={0.19*t_win:.3f}n targ v(vvdd) val={0.95*vdd:.4f} rise=1 td={0.19*t_win:.3f}n
.measure tran v_min  min  v(vvdd)    from={0.56*t_win:.3f}n to={0.84*t_win:.3f}n
.end
"""
    )
    try:
        m = run_ngspice(net, timeout_s=30)
    except Exception:
        return {"ok": False}

    tw = m.get("t_wake", -1.0) * 1e9
    vm = m.get("v_min", -1.0)
    if tw <= 0 or vm <= 0:
        return {"ok": False}
    droop_pct = max(0.0, (vdd - vm) / vdd * 100.0)
    i_on = max(1e-15, -m.get("i_on", 0.0))
    i_slp = max(1e-15, -m.get("i_slp", 0.0))
    return {"ok": True, "t_wake_ns": tw, "droop_pct": droop_pct, "lk_cut_x": i_on / i_slp}


def run_mode4(ex) -> dict:
    print("\n=== v6-ECO MODE 4: PG_HDR_16F_LVT_CUST & RVT-OVD DROOP MC (N=160, 9 BLOCKS) ===", flush=True)
    # Test BOTH v6-ECO header options across key corners!
    pg_corners = [
        ("LVT_TT_0700_25C_LVTHDR",   "LVT",  "LVT",  0.0,  0.70, 25.0, 160),
        ("LVT_TT_0450_55C_LVTHDR",   "LVT",  "LVT",  0.0,  0.45, 55.0, 160),
        ("LVT_TT_0400_55C_LVTHDR",   "LVT",  "LVT",  0.0,  0.40, 55.0, 160),
        ("LVT_TT_0340_55C_LVTHDR",   "LVT",  "LVT",  0.0,  0.34, 55.0, 160),
        ("SLVT_TT_0400_55C_LVTHDR",  "SLVT", "LVT",  0.0,  0.40, 55.0, 160),
        ("SLVT_TT_0400_55C_RVTOVD",  "SLVT", "RVT", -0.20, 0.40, 55.0, 160),
        ("SLVT_TT_0340_55C_RVTOVD",  "SLVT", "RVT", -0.20, 0.34, 55.0, 160),
    ]
    out = {b: {} for b in BLOCKS}
    for c_idx, (tag, tvt, hvt, von, vdd, tc, n_mc) in enumerate(pg_corners):
        for b_idx, b in enumerate(BLOCKS):
            jobs = [(b, tvt, hvt, von, vdd, tc, 410000 + c_idx * 5000 + b_idx * 400 + i) for i in range(n_mc)]
            res = list(ex.map(_m4_pg_trial, jobs))
            vd = [r for r in res if r["ok"]]
            if len(vd) >= 10:
                dr = sorted(r["droop_pct"] for r in vd)
                tw = sorted(r["t_wake_ns"] for r in vd)
                lk = sorted(r["lk_cut_x"] for r in vd)
                dr_p99 = dr[min(len(dr) - 1, int(0.99 * len(dr)))]
                tw_p99 = tw[min(len(tw) - 1, int(0.99 * len(tw)))]
                sens_per_v = 2.5 if vdd >= 0.60 else (1.0 / (1.15 * 0.02585 * ((tc + 273.15) / 300.0)))
                droop_ocv = math.exp(sens_per_v * vdd * (dr_p99 / 100.0))
                rec = {
                    "n_valid": len(vd),
                    "n_hdr": MACRO_PG_V6[b]["n_hdr"],
                    "hdr_vt": hvt, "v_on_gate": von,
                    "pg_droop_mean_pct": round(statistics.mean(dr), 3),
                    "pg_droop_p99_pct": round(dr_p99, 3),
                    "t_wake_mean_ns": round(statistics.mean(tw), 3),
                    "t_wake_p99_ns": round(tw_p99, 3),
                    "lk_cut_median_x": round(statistics.median(lk), 1),
                    "droop_delay_ocv_factor": round(droop_ocv, 4),
                }
            else:
                rec = {"n_valid": len(vd), "pg_droop_p99_pct": -1.0}
            out[b][tag] = rec
            print(
                f"  [M4 {tag:24s} {b:32s}] droop(mu={rec.get('pg_droop_mean_pct',-1):4.2f}%, p99={rec.get('pg_droop_p99_pct',-1):4.2f}%) | "
                f"tw(p99={rec.get('t_wake_p99_ns',-1):5.2f}ns) | lkCut={rec.get('lk_cut_median_x',-1):5.1f}x | ocv={rec.get('droop_delay_ocv_factor',-1):.3f}x",
                flush=True,
            )
    return out


def main():
    t0 = time.perf_counter()
    ac_p = Path("/home/matt/eda/fc_signoff/mc/v6_eco/results/v6_eco_suite_ac.json")
    nom_map = {}
    if ac_p.exists():
        ac = json.loads(ac_p.read_text())
        for b, cd in ac.get("macros", {}).items():
            nom_map[b] = {tag: r.get("delay_nom_ns", 5.0) for tag, r in cd.items()}

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        m2 = run_mode2(ex, nom_map)
        m3 = run_mode3(ex)
        m4 = run_mode4(ex)

    out = {
        "meta": {"n_workers": 6, "version": "v6_eco", "wall_s": round(time.perf_counter() - t0, 1)},
        "mode2_lags_tracking": m2,
        "mode3_hold_race": m3,
        "mode4_pg_droop": m4,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nv6-ECO SUITE B COMPLETE in {out['meta']['wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
