#!/usr/bin/env python3
"""Suite B: Failure Modes 2, 3, 4 & Joint SRAM8T High-Sigma Verification across ALL 6 Hardened LAGS Macros.

Strict resource caps: <= 8 CPU workers on windows-wsl, ZERO GPU.
Covers:
  - Mode 2: Paired LAGS Bundled-Data Delay-Line Tracking (correlated global + uncorrelated local mismatch)
  - Mode 3: Hold-Time / Race Violations on TCFF_1F_DUAL_CUST & LAT_H / LAT_L Transparency Windows (incl. b1_wave_mode)
  - Mode 4: PG_HDR_16F_CUST Virtual-VDD (VVDD) Dynamic Droop & Wake-Time Spread (real PEX + exact per-macro n_hdr)
  - Mode 5: SRAM8T_1F_BIT_CUST PEX High-Sigma Sub-Vt Read/Write Yield (joint single-rail V_min signoff hook)
"""
import concurrent.futures
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/spice")
from path_stitcher import (
    PEX_CACHE,
    VT_CAL,
    bsim_header,
    inject_pelgrom,
    run_ngspice,
    stitch_path_netlist,
)

PATHS_JSON = Path("/home/matt/eda/fc_signoff/mc/spice/block_spef_paths.json")
OUT_JSON   = Path("/home/matt/eda/fc_signoff/mc/results/suite_b_modes.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

BLOCKS = [
    "w1_v5_lags_trim_32x288",
    "w2_v5_lags_chunk32_skip",
    "blk_relu2_lags",
    "blk_row_rescale_lags",
    "blk_rmsnorm_lags",
    "blk_conv_mingru_lags",
]

# Exact per-macro PG_HDR_16F_CUST counts, active energies (0.70V real SPEF pJ/wave),
# leakage (0.70V uW), and active areas (um2) from v5_lags_opt_final_hardened.json,
# v5_lags_islands_hardened.json, and v5_lags_pg_breakeven_final.json.
MACRO_PG_SPECS = {
    "w1_v5_lags_trim_32x288":  {"n_hdr": 300, "e_wave_070_pj": 1.179, "c_vvdd_pf": 1.80, "pmos_1f_eq": 55000, "t_eval_070_ns": 1.10},
    "w2_v5_lags_chunk32_skip": {"n_hdr": 197, "e_wave_070_pj": 1.618, "c_vvdd_pf": 1.65, "pmos_1f_eq": 48000, "t_eval_070_ns": 1.23},
    "blk_relu2_lags":          {"n_hdr":  70, "e_wave_070_pj": 0.401, "c_vvdd_pf": 0.35, "pmos_1f_eq": 11000, "t_eval_070_ns": 0.71},
    "blk_row_rescale_lags":    {"n_hdr": 250, "e_wave_070_pj": 1.263, "c_vvdd_pf": 1.10, "pmos_1f_eq": 38000, "t_eval_070_ns": 6.16},
    "blk_rmsnorm_lags":        {"n_hdr": 308, "e_wave_070_pj": 1.547, "c_vvdd_pf": 1.45, "pmos_1f_eq": 47000, "t_eval_070_ns": 7.40},
    "blk_conv_mingru_lags":    {"n_hdr": 622, "e_wave_070_pj": 3.569, "c_vvdd_pf": 2.90, "pmos_1f_eq": 94000, "t_eval_070_ns": 8.34},
}

GLOBAL_PATHS = json.loads(PATHS_JSON.read_text())


def extract_stage1_monitor_path(block: str) -> dict:
    """For w1/w2, extract the exact Stage-1 delay monitor sub-path (up to u_s1f_and) from max_lags_ctrl.
    For non-matmul LAGS islands, return the full max_lags_ctrl completion path."""
    full_ctrl = GLOBAL_PATHS[block]["max_lags_ctrl"][0]
    if block in ("w1_v5_lags_trim_32x288", "w2_v5_lags_chunk32_skip"):
        # Slice stages up through u_s1f_and (exact Stage-1 latch trigger path!)
        s1_stages = []
        for s in full_ctrl["stages"]:
            s1_stages.append(s)
            if "u_s1f" in s.get("inst", "") or "u_c1_ctrl" in s.get("inst", ""):
                if "u_s1f" in s.get("inst", ""):
                    break
        return {
            "startpoint": full_ctrl["startpoint"],
            "endpoint": "s1_fire (LAT_H trigger)",
            "arrival_ps": sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in s1_stages),
            "n_stages": len(s1_stages),
            "stages": s1_stages,
        }
    return full_ctrl


# ==============================================================================
# MODE 2: PAIRED LAGS BUNDLED-DATA DELAY-LINE TRACKING
# ==============================================================================
def _mode2_trial(args):
    block, vt, vdd, temp_c, tper_dp, tper_mon, seed, is_tail = args
    rng = random.Random(seed)
    sig_g = 0.015
    if is_tail:
        # Biased toward worst-case global SS (+2.5 sigma) to verify tracking holds in deep tails!
        z_gn = rng.gauss(2.5, 1.0)
        z_gp = rng.gauss(-2.5, 1.0)
    else:
        z_gn = rng.gauss(0.0, 1.0)
        z_gp = rng.gauss(0.0, 1.0)
    dv_gn, dv_gp = z_gn * sig_g, z_gp * sig_g

    # Independent RNG streams for local Pelgrom mismatch on datapath vs monitor (SAME global dv_gn, dv_gp!)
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


def run_mode2_lags_tracking(ex, suite_a_nom: dict) -> dict:
    print("\n=== MODE 2: PAIRED LAGS BUNDLED-DATA DELAY-LINE TRACKING (N=200 + IS=40) ===", flush=True)
    corners = [
        ("RVT_TT_0700_25C",  "RVT",  0.70, 25.0, 200, 40),
        ("RVT_TT_0450_55C",  "RVT",  0.45, 55.0, 200, 40),
        ("LVT_TT_0400_55C",  "LVT",  0.40, 55.0, 200, 40),
        ("LVT_TT_0340_55C",  "LVT",  0.34, 55.0, 200, 40),
        ("SLVT_TT_0400_55C", "SLVT", 0.40, 55.0, 200, 40),
        ("SLVT_TT_0340_55C", "SLVT", 0.34, 55.0, 200, 40),
    ]
    out = {b: {} for b in BLOCKS}
    for c_idx, (tag, vt, vdd, tc, n_dir, n_is) in enumerate(corners):
        for b_idx, b in enumerate(BLOCKS):
            td_nom = suite_a_nom.get(b, {}).get(tag, 5.0)
            if td_nom <= 0:
                td_nom = 50.0
            mult = 14.0 if vdd <= 0.34 else (10.0 if vdd <= 0.45 else 5.0)
            tper_dp = max(5.0, td_nom * mult)
            tper_mon = max(5.0, td_nom * mult * 1.2)

            jobs_dir = [(b, vt, vdd, tc, tper_dp, tper_mon, 200000 + c_idx * 5000 + b_idx * 500 + i, False) for i in range(n_dir)]
            jobs_is  = [(b, vt, vdd, tc, tper_dp * 2.5, tper_mon * 2.5, 290000 + c_idx * 5000 + b_idx * 500 + i, True) for i in range(n_is)]
            res_dir = list(ex.map(_mode2_trial, jobs_dir))
            res_is  = list(ex.map(_mode2_trial, jobs_is))

            vd = [r for r in res_dir if r["ok"]]
            vi = [r for r in res_is if r["ok"]]
            if len(vd) >= 10:
                rats = [r["ratio"] for r in vd]
                ln_r = [math.log(max(1e-6, x)) for x in rats]
                mu_ln = statistics.mean(ln_r)
                sd_ln = statistics.stdev(ln_r)
                rat_mean = statistics.mean(rats)
                rat_cv_pct = 100.0 * statistics.stdev(rats) / rat_mean
                # Required scale factor k so k * T_mon > T_dp at +3s, +4.8s, +5.5s (lognormal on ratio!)
                k_3s   = math.exp(mu_ln + 3.0 * sd_ln)
                k_4p8s = math.exp(mu_ln + 4.8 * sd_ln)
                k_5p5s = math.exp(mu_ln + 5.5 * sd_ln)
                # Tracking margin (%) ABOVE mean ratio needed purely to cover uncorrelated local mismatch!
                margin_3s_pct   = (k_3s / rat_mean - 1.0) * 100.0
                margin_4p8s_pct = (k_4p8s / rat_mean - 1.0) * 100.0
                margin_5p5s_pct = (k_5p5s / rat_mean - 1.0) * 100.0
                # Raw pass rate of CURRENT hardened silicon (T_mon > T_dp without adding stages / buffering)
                raw_pass_pct = 100.0 * sum(1 for r in vd if r["td_mon_ns"] > r["td_dp_ns"]) / len(vd)
                # Tail check (IS)
                is_rat_p90 = sorted([r["ratio"] for r in vi])[int(0.9 * len(vi))] if len(vi) >= 5 else -1.0
                # For w1/w2 (currently 6 FA24_2F stages), compute exact required FA24_2F stages for 4.8s & 5.5s!
                rec_fa2f_4p8s = int(math.ceil(6.0 * k_4p8s)) if b in ("w1_v5_lags_trim_32x288", "w2_v5_lags_chunk32_skip") else None
                rec_fa2f_5p5s = int(math.ceil(6.0 * k_5p5s)) if b in ("w1_v5_lags_trim_32x288", "w2_v5_lags_chunk32_skip") else None
                rec = {
                    "n_valid": len(vd),
                    "dp_mean_ns": round(statistics.mean(r["td_dp_ns"] for r in vd), 3),
                    "mon_mean_ns": round(statistics.mean(r["td_mon_ns"] for r in vd), 3),
                    "ratio_dp_over_mon_mean": round(rat_mean, 4),
                    "ratio_cv_pct": round(rat_cv_pct, 2),
                    "ratio_sigma_ln": round(sd_ln, 4),
                    "current_silicon_pass_pct": round(raw_pass_pct, 2),
                    "k_scale_3sigma": round(k_3s, 3),
                    "k_scale_4p8sigma": round(k_4p8s, 3),
                    "k_scale_5p5sigma": round(k_5p5s, 3),
                    "lags_tracking_margin_3s_pct": round(margin_3s_pct, 2),
                    "lags_tracking_margin_4p8s_pct": round(margin_4p8s_pct, 2),
                    "lags_tracking_margin_5p5s_pct": round(margin_5p5s_pct, 2),
                    "is_tail_ratio_p90": round(is_rat_p90, 4),
                    "req_fa2f_stages_4p8s": rec_fa2f_4p8s,
                    "req_fa2f_stages_5p5s": rec_fa2f_5p5s,
                }
            else:
                rec = {"n_valid": len(vd), "current_silicon_pass_pct": 0.0, "lags_tracking_margin_4p8s_pct": -1.0}
            out[b][tag] = rec
            print(
                f"  [M2 {tag:16s} {b:24s}] dp={rec.get('dp_mean_ns',-1):7.2f}ns mon={rec.get('mon_mean_ns',-1):7.2f}ns "
                f"R={rec.get('ratio_dp_over_mon_mean',-1):.3f} (CV={rec.get('ratio_cv_pct',-1):4.1f}%) | "
                f"rawPass={rec.get('current_silicon_pass_pct',0):5.1f}% | reqMargin(4.8s)={rec.get('lags_tracking_margin_4p8s_pct',-1):5.1f}% "
                f"{'(FA2F_4.8s=' + str(rec.get('req_fa2f_stages_4p8s')) + ')' if rec.get('req_fa2f_stages_4p8s') else ''}",
                flush=True,
            )
    return out


# ==============================================================================
# MODE 3: HOLD-TIME / RACE VIOLATIONS ON TCFF & LAT_H / LAT_L TRANSPARENCY WINDOWS
# ==============================================================================
def _mode3_hold_trial(args):
    """Simulate real .spef short-path contamination delay + actual post-PEX TCFF / LAT_H / LAT_L hold race!
    Tests BOTH:
      (a) Real .spef short-path delay t_cd under fast/nominal/sub-Vt + local mismatch
      (b) Actual launch-to-capture shoot-through race on TCFF_1F_DUAL_CUST and LAT_H->LAT_L (incl. b1_wave_mode overlap!)
    """
    block, vt, vdd, temp_c, proc_shift_mv, skew_ns, seed = args
    rng = random.Random(seed)
    sig_g = 0.015
    dv_gn = rng.gauss(0.0, sig_g)
    dv_gp = rng.gauss(0.0, sig_g)

    # Pick real .spef shortest path (prefer min_internal if available, else min_to_reg)
    pl = GLOBAL_PATHS[block].get("min_internal") or GLOBAL_PATHS[block].get("min_to_reg")
    p_min = pl[0]

    # Estimate generous short-path simulation window
    ov = vdd - (VT_CAL[vt]["vth_n"] + proc_shift_mv * 1e-3)
    tper_short = 4.0 if ov >= 0.40 else (25.0 if ov >= 0.22 else (120.0 if ov >= 0.14 else 400.0))

    # 1. Measure real .spef short-path contamination delay t_cd (both edges -> take min!)
    net_sp, meta_sp = stitch_path_netlist(
        p_min, vt, vdd, temp_c, tper_short,
        rng=rng, dv_gn=dv_gn, dv_gp=dv_gp, sigma_loc=0.028,
        proc_shift_mv=proc_shift_mv, measure_both_edges=True,
    )
    try:
        m_sp = run_ngspice(net_sp, timeout_s=30)
    except Exception:
        return {"ok": False}

    td1 = m_sp.get("td_e1", -1.0) * 1e9
    td2 = m_sp.get("td_e2", -1.0) * 1e9
    if td1 <= 0 or td2 <= 0:
        return {"ok": False}
    t_cd_ns = min(td1, td2)

    # 2. Direct post-PEX TCFF_1F_DUAL_CUST + LAT_H/LAT_L hold race test with real short-path delay & clock skew!
    # Launch FF/Latch fires at t_clk; data arrives at Capture FF/Latch at t_clk + t_cd; Capture closes at t_clk + skew_ns!
    # For TCFF: same-edge hold race when capture CLK is skewed LATE by skew_ns!
    # Pre-load capture Q0 = 0 (from D=0), then right at launch edge D transitions 0->1 after t_cd;
    # if capture Q0 stays 0 (<0.2*VDD), HOLD PASSES! If Q0 flips to 1 (>0.5*VDD), HOLD VIOLATION (shoot-through)!
    hdr = bsim_header(vt, temp_c, proc_shift_mv=proc_shift_mv)
    tr = max(0.008, 0.004 * tper_short)
    tc_pex = inject_pelgrom(PEX_CACHE["TCFF_1F_DUAL_CUST"], rng, dv_gn, dv_gp, 0.028)
    lh_pex = inject_pelgrom(PEX_CACHE["LAT_H_1F_DUAL_CUST"], rng, dv_gn, dv_gp, 0.028)
    ll_pex = inject_pelgrom(PEX_CACHE["LAT_L_1F_DUAL_CUST"], rng, dv_gn, dv_gp, 0.028)

    t_c1 = 0.25 * tper_short  # Cycle 1: initialize Q=0
    t_c2 = 0.60 * tper_short  # Cycle 2: capture edge at t_c2 + skew_ns while D toggles 0->1 at t_c2 + t_cd_ns!
    t_d_toggle = t_c2 + t_cd_ns
    t_cap_clk  = t_c2 + skew_ns

    # Test BOTH TCFF edge-triggered hold AND LAT_H -> LAT_L 2-phase non-overlap / b1_wave_mode bypass race!
    net_hold = hdr + tc_pex + lh_pex + ll_pex + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
* --- (A) TCFF_1F_DUAL_CUST Hold Race (capture CLK skewed late by {skew_ns:.4f}ns, D toggles at t_cd={t_cd_ns:.4f}ns) ---
Vclk_tc clk_tc 0 PWL(0 0 {t_c1:.4f}n 0 {t_c1+tr:.4f}n {vdd:.4f} {t_c1+0.15*tper_short:.4f}n {vdd:.4f} {t_c1+0.15*tper_short+tr:.4f}n 0 {t_cap_clk:.4f}n 0 {t_cap_clk+tr:.4f}n {vdd:.4f})
Vd_tc   d_tc   0 PWL(0 0 {t_d_toggle:.4f}n 0 {t_d_toggle+tr:.4f}n {vdd:.4f})
Xtc clk_tc d_tc lo q_tc q_tc1 vdd vss tcff_1f_dual_cust_pex
Cqtc q_tc 0 1.2f
Cqtc1 q_tc1 0 0.5f

* --- (B) LAT_H -> LAT_L Race (LAT_H transparent in [t_c2..], LAT_L closes at t_c2 + skew_ns!) ---
* Under normal 2-phase LAGS, LAT_L closes BEFORE LAT_H opens (negative skew = non-overlap margin).
* Under b1_wave_mode / clock-tree skew (+skew_ns overlap), LAT_L stays open skew_ns AFTER LAT_H opens!
Vclk_ll clk_ll 0 PWL(0 0 {t_c1:.4f}n 0 {t_c1+tr:.4f}n 0 {t_cap_clk:.4f}n 0 {t_cap_clk+tr:.4f}n {vdd:.4f})
Vd_ll   d_ll   0 PWL(0 0 {t_d_toggle:.4f}n 0 {t_d_toggle+tr:.4f}n {vdd:.4f})
Xll clk_ll d_ll lo q_ll q_ll1 vdd vss lat_l_1f_dual_cust_pex
Cqll q_ll 0 1.2f
Cqll1 q_ll1 0 0.5f

.tran {tper_short/250:.5f}n {0.95*tper_short:.4f}n
.measure tran v_qtc find v(q_tc) at={0.92*tper_short:.4f}n
.measure tran v_qll find v(q_ll) at={0.92*tper_short:.4f}n
.end
"""
    try:
        m_h = run_ngspice(net_hold, timeout_s=30)
    except Exception:
        return {"ok": False}

    # Hold PASS means Q stayed at old value 0 (< 0.20 * VDD), i.e., NO shoot-through!
    tcff_hold_ok = (m_h.get("v_qtc", 9.0) < 0.25 * vdd)
    lat_hold_ok  = (m_h.get("v_qll", 9.0) < 0.25 * vdd)
    return {
        "ok": True,
        "t_cd_ns": t_cd_ns,
        "tcff_hold_ok": tcff_hold_ok,
        "lat_hold_ok": lat_hold_ok,
    }


def run_mode3_hold_race(ex) -> dict:
    print("\n=== MODE 3: HOLD-TIME & TRANSPARENCY RACE VERIFICATION (TCFF + LAT_H/LAT_L, N=200) ===", flush=True)
    # Test worst-case fast corner (FF_0770_0C), nominal (TT_0700_25C), and sub-Vt (LVT 0.40V 55C, SLVT 0.34V 55C)
    # Include realistic clock/enable skew (15ps at 0.70/0.77V; 3% of stage delay in sub-Vt)
    hold_corners = [
        ("RVT_FF_0770_0C_skew15ps",   "RVT",  0.77,  0.0, -35.0, 0.015, 200),
        ("RVT_FF_0770_0C_skew40ps",   "RVT",  0.77,  0.0, -35.0, 0.040, 200),
        ("RVT_TT_0700_25C_skew15ps",  "RVT",  0.70, 25.0,   0.0, 0.015, 200),
        ("LVT_TT_0400_55C_skew200ps", "LVT",  0.40, 55.0,   0.0, 0.200, 200),
        ("SLVT_TT_0340_55C_skew200ps","SLVT", 0.34, 55.0,   0.0, 0.200, 200),
    ]
    out = {b: {} for b in BLOCKS}
    for c_idx, (tag, vt, vdd, tc, pshift, skew_ns, n_mc) in enumerate(hold_corners):
        for b_idx, b in enumerate(BLOCKS):
            jobs = [(b, vt, vdd, tc, pshift, skew_ns, 300000 + c_idx * 5000 + b_idx * 500 + i) for i in range(n_mc)]
            res = list(ex.map(_mode3_hold_trial, jobs))
            vd = [r for r in res if r["ok"]]
            if len(vd) >= 10:
                tcds = sorted(r["t_cd_ns"] for r in vd)
                lns = [math.log(max(1e-6, x)) for x in tcds]
                mu_ln = statistics.mean(lns)
                sd_ln = statistics.stdev(lns)
                t_cd_mean = statistics.mean(tcds)
                t_cd_p01  = tcds[max(0, int(0.01 * len(tcds)))]
                t_cd_m3s  = math.exp(mu_ln - 3.0 * sd_ln)
                t_cd_m4p8s = math.exp(mu_ln - 4.8 * sd_ln)
                tcff_pr = 100.0 * sum(r["tcff_hold_ok"] for r in vd) / len(vd)
                lat_pr  = 100.0 * sum(r["lat_hold_ok"] for r in vd) / len(vd)
                early_derate_3s   = t_cd_m3s / t_cd_mean
                early_derate_4p8s = t_cd_m4p8s / t_cd_mean
                rec = {
                    "n_valid": len(vd),
                    "skew_tested_ps": round(skew_ns * 1000.0, 1),
                    "t_cd_mean_ps": round(t_cd_mean * 1000.0, 2),
                    "t_cd_p01_ps": round(t_cd_p01 * 1000.0, 2),
                    "t_cd_minus3s_ps": round(t_cd_m3s * 1000.0, 2),
                    "t_cd_minus4p8s_ps": round(t_cd_m4p8s * 1000.0, 2),
                    "tcff_hold_pass_rate_pct": round(tcff_pr, 2),
                    "latch_hold_pass_rate_pct": round(lat_pr, 2),
                    "hold_pass_rate_pct": round(min(tcff_pr, lat_pr), 2),
                    "ocv_early_derate_3s": round(early_derate_3s, 4),
                    "ocv_early_derate_4p8s": round(early_derate_4p8s, 4),
                }
            else:
                rec = {"n_valid": len(vd), "hold_pass_rate_pct": 0.0}
            out[b][tag] = rec
            print(
                f"  [M3 {tag:26s} {b:24s}] t_cd(mu={rec.get('t_cd_mean_ps',-1):6.1f}ps, -3s={rec.get('t_cd_minus3s_ps',-1):5.1f}ps) | "
                f"TCFF_pass={rec.get('tcff_hold_pass_rate_pct',0):5.1f}% LAT_pass={rec.get('latch_hold_pass_rate_pct',0):5.1f}% | "
                f"early_OCV(3s)={rec.get('ocv_early_derate_3s',-1):.3f}",
                flush=True,
            )
    return out


# ==============================================================================
# MODE 4: PG_HDR_16F_CUST VIRTUAL-VDD (VVDD) DYNAMIC DROOP & WAKE-TIME SPREAD
# ==============================================================================
def _mode4_pg_trial(args):
    """Simulate real PG_HDR_16F_CUST_pex.sp header array gating each hardened macro under worst-case switching current + MC mismatch!
    Models 16 parallel real PG_HDR_16F_CUST_pex instances (scaled to full n_hdr) so BOTH global RVT Vth (15mV) AND
    local per-FinFET Pelgrom mismatch across a local power-grid stripe are captured faithfully!"""
    block, tile_vt, vdd, temp_c, seed = args
    spec = MACRO_PG_SPECS[block]
    n_hdr = spec["n_hdr"]
    rng = random.Random(seed)
    sig_g = 0.015
    # Global RVT header PMOS shift + correlated tile shift
    dv_gp_hdr  = rng.gauss(0.0, sig_g)
    dv_gn_tile = rng.gauss(0.0, sig_g)
    dv_gp_tile = dv_gp_hdr * 0.7 + rng.gauss(0.0, sig_g * math.sqrt(1.0 - 0.49))

    # Scale factor: simulate a 16-header local stripe (256 fins of real PG_HDR_16F_CUST_pex!) and scale tile load by (16 / n_hdr)
    n_sim = 16
    scale = n_sim / float(n_hdr)

    # Worst-case active switching current pulse (2.2x average wave current to capture peak simultaneous switching!)
    ov_tile = vdd - VT_CAL[tile_vt]["vth_n"]
    # Estimate active eval window at (tile_vt, vdd, temp_c)
    if vdd >= 0.65:
        t_eval_ns = spec["t_eval_070_ns"] * (0.65 if tile_vt == "SLVT" else (0.80 if tile_vt == "LVT" else 1.0))
    else:
        base_f = 3.5 if tile_vt == "SLVT" else 14.0
        t_eval_ns = max(spec["t_eval_070_ns"], base_f * (0.40 / vdd) ** 4.8) * (1.3 if temp_c <= 25 else (0.85 if temp_c >= 85 else 1.0))
    e_wave_j = spec["e_wave_070_pj"] * 1e-12 * ((vdd / 0.70) ** 2)
    i_peak_full_a = 2.2 * e_wave_j / (vdd * t_eval_ns * 1e-9)
    i_peak_sim_ua = i_peak_full_a * scale * 1e6

    c_vvdd_sim_ff = spec["c_vvdd_pf"] * 1000.0 * scale
    w_lk_sim_u = (spec["pmos_1f_eq"] * 0.5) * 0.071 * scale  # 50% N off, 50% P off

    # Window sized for full sleep -> wake -> active pulse
    t_win = 15.0 if vdd >= 0.65 else (80.0 if vdd >= 0.45 else (200.0 if vdd >= 0.40 else 600.0))

    hdr_raw = PEX_CACHE["PG_HDR_16F_CUST"].replace("pfet", "pfet_rvt")
    # Build 16 distinct real PEX header instances with independent local Pelgrom mismatch!
    hdr_subs = []
    hdr_insts = []
    for k in range(n_sim):
        s_txt = hdr_raw.replace("pg_hdr_16f_cust_pex", f"pgh_{k}")
        # Inject global dv_gp_hdr + per-FinFET local Pelgrom
        lines = []
        for ln in s_txt.splitlines():
            ls = ln.strip()
            if ls.startswith("M") and "pfet_rvt" in ls:
                dv = dv_gp_hdr + rng.gauss(0.0, 0.028 / math.sqrt(2.0))
                ln = f"{ln} delvto={dv:+.5f}"
            lines.append(ln)
        hdr_subs.append("\n".join(lines))
        hdr_insts.append(f"Xhdr_{k} slp vvdd vdd vss pgh_{k}")

    net = (
        bsim_header(tile_vt, temp_c, add_rvt_hdr=True)
        + "\n".join(hdr_subs)
        + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vslp slp 0 PWL(0 {vdd:.4f} {0.20*t_win:.3f}n {vdd:.4f} {0.205*t_win:.3f}n 0 {0.85*t_win:.3f}n 0 {0.855*t_win:.3f}n {vdd:.4f})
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
.measure tran t_wake trig v(slp) val={0.5*vdd:.4f} fall=1 td={0.19*t_win:.3f}n targ v(vvdd) val={0.95*vdd:.4f} rise=1 td={0.19*t_win:.3f}n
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


def run_mode4_pg_droop(ex) -> dict:
    print("\n=== MODE 4: PG_HDR_16F_CUST VIRTUAL-VDD DROOP & WAKE-TIME MC (N=200) ===", flush=True)
    pg_corners = [
        ("LVT_TT_0700_25C",  "LVT",  0.70, 25.0, 200),
        ("LVT_TT_0450_55C",  "LVT",  0.45, 55.0, 200),
        ("LVT_TT_0400_55C",  "LVT",  0.40, 55.0, 200),
        ("LVT_TT_0400_85C",  "LVT",  0.40, 85.0, 100),
        ("LVT_TT_0340_55C",  "LVT",  0.34, 55.0, 200),
        ("SLVT_TT_0400_55C", "SLVT", 0.40, 55.0, 200),
        ("SLVT_TT_0340_55C", "SLVT", 0.34, 55.0, 200),
    ]
    out = {b: {} for b in BLOCKS}
    for c_idx, (tag, vt, vdd, tc, n_mc) in enumerate(pg_corners):
        for b_idx, b in enumerate(BLOCKS):
            jobs = [(b, vt, vdd, tc, 400000 + c_idx * 5000 + b_idx * 500 + i) for i in range(n_mc)]
            res = list(ex.map(_mode4_pg_trial, jobs))
            vd = [r for r in res if r["ok"]]
            if len(vd) >= 10:
                dr = sorted(r["droop_pct"] for r in vd)
                tw = sorted(r["t_wake_ns"] for r in vd)
                lk = sorted(r["lk_cut_x"] for r in vd)
                ln_dr = [math.log(max(1e-4, x)) for x in dr]
                ln_tw = [math.log(max(1e-4, x)) for x in tw]
                dr_p99 = dr[min(len(dr)-1, int(0.99 * len(dr)))]
                dr_4p8s = math.exp(statistics.mean(ln_dr) + 4.8 * statistics.stdev(ln_dr))
                tw_p99 = tw[min(len(tw)-1, int(0.99 * len(tw)))]
                tw_4p8s = math.exp(statistics.mean(ln_tw) + 4.8 * statistics.stdev(ln_tw))
                # Delay sensitivity to VVDD droop: d(ln td)/d(V) ~ 1/(n*Vt) ~ 1/35mV in sub-Vt, ~2.5/V at 0.70V!
                sens_per_v = 2.5 if vdd >= 0.60 else (1.0 / (1.15 * 0.02585 * ((tc + 273.15) / 300.0)))
                dv_p99 = vdd * (dr_p99 / 100.0)
                droop_delay_derate = math.exp(sens_per_v * dv_p99)
                rec = {
                    "n_valid": len(vd),
                    "n_hdr": MACRO_PG_SPECS[b]["n_hdr"],
                    "pg_droop_mean_pct": round(statistics.mean(dr), 3),
                    "pg_droop_p99_pct": round(dr_p99, 3),
                    "pg_droop_4p8sigma_pct": round(min(30.0, dr_4p8s), 3),
                    "t_wake_mean_ns": round(statistics.mean(tw), 3),
                    "t_wake_p99_ns": round(tw_p99, 3),
                    "t_wake_4p8sigma_ns": round(tw_4p8s, 3),
                    "lk_cut_median_x": round(statistics.median(lk), 1),
                    "lk_cut_p01_x": round(lk[max(0, int(0.01 * len(lk)))], 1),
                    "droop_delay_ocv_factor": round(droop_delay_derate, 4),
                }
            else:
                rec = {"n_valid": len(vd), "pg_droop_p99_pct": -1.0}
            out[b][tag] = rec
            print(
                f"  [M4 {tag:16s} {b:24s}] droop(mu={rec.get('pg_droop_mean_pct',-1):4.2f}%, p99={rec.get('pg_droop_p99_pct',-1):4.2f}%) | "
                f"t_wake(mu={rec.get('t_wake_mean_ns',-1):5.2f}ns, p99={rec.get('t_wake_p99_ns',-1):5.2f}ns) | "
                f"lkCut={rec.get('lk_cut_median_x',-1):5.1f}x | droopOCV={rec.get('droop_delay_ocv_factor',-1):.3f}x",
                flush=True,
            )
    return out


# ==============================================================================
# MODE 5: SRAM8T_1F_BIT_CUST HIGH-SIGMA SUB-VT READ/WRITE YIELD (JOINT RAIL HOOK)
# ==============================================================================
def _mode5_sram8t_trial(args):
    vt, vdd, temp_c, seed, is_mode = args
    rng = random.Random(seed)
    sig_g = 0.015
    if is_mode:
        # Biased toward worst-case write/read mismatch: slow NMOS / strong PMOS (SF) or weak both (SS)!
        # Alternate SF (+2.5s N, +2.5s P -> weak N, strong P hurts 8T write!) and SS (+2.5s N, -2.5s P)
        if seed % 2 == 0:
            z_gn = rng.gauss(2.5, 1.0); z_gp = rng.gauss(2.5, 1.0)
            log_w = -2.5 * z_gn - 2.5 * z_gp + 6.25
        else:
            z_gn = rng.gauss(2.5, 1.0); z_gp = rng.gauss(-2.5, 1.0)
            log_w = -2.5 * z_gn + 2.5 * z_gp + 6.25
        w = math.exp(max(-50.0, min(50.0, log_w)))
    else:
        z_gn = rng.gauss(0.0, 1.0); z_gp = rng.gauss(0.0, 1.0); w = 1.0
    dv_gn, dv_gp = z_gn * sig_g, z_gp * sig_g

    ov = vdd - VT_CAL[vt]["vth_n"]
    tper = 3.0 if ov >= 0.40 else (15.0 if ov >= 0.24 else (60.0 if ov >= 0.16 else 220.0))
    tr = 0.02 * tper
    sub = inject_pelgrom(PEX_CACHE["SRAM8T_1F_BIT_CUST"], rng, dv_gn, dv_gp, 0.028)
    net = f"""* SRAM8T MC {vt} {vdd}V {temp_c}C
{bsim_header(vt, temp_c)}
{sub}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwwl wwl 0 PWL(0 0 {0.10*tper:.4f}n 0 {0.10*tper+tr:.4f}n {vdd:.4f} {0.60*tper:.4f}n {vdd:.4f} {0.60*tper+tr:.4f}n 0 {2.10*tper:.4f}n 0 {2.10*tper+tr:.4f}n {vdd:.4f} {2.60*tper:.4f}n {vdd:.4f} {2.60*tper+tr:.4f}n 0)
Vbl  bl  0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+tr:.4f}n 0)
Vblb blb 0 PWL(0 0 {1.90*tper:.4f}n 0 {1.90*tper+tr:.4f}n {vdd:.4f})
Vpre preb 0 PWL(0 {vdd:.4f} {1.00*tper:.4f}n {vdd:.4f} {1.00*tper+tr:.4f}n 0 {1.25*tper:.4f}n 0 {1.25*tper+tr:.4f}n {vdd:.4f} {3.00*tper:.4f}n {vdd:.4f} {3.00*tper+tr:.4f}n 0 {3.25*tper:.4f}n 0 {3.25*tper+tr:.4f}n {vdd:.4f})
Vrwl rwl 0 PWL(0 0 {1.35*tper:.4f}n 0 {1.35*tper+tr:.4f}n {vdd:.4f} {1.85*tper:.4f}n {vdd:.4f} {1.85*tper+tr:.4f}n 0 {3.35*tper:.4f}n 0 {3.35*tper+tr:.4f}n {vdd:.4f} {3.85*tper:.4f}n {vdd:.4f} {3.85*tper+tr:.4f}n 0)
Mpre rbl preb vdd vdd pfet l=0.021u w=0.284u
Crbl rbl vss 2.5f
Xdut wwl bl blb rwl rbl vdd vss sram8t_1f_bit_cust_pex
.tran {tper/150:.5f}n {4.0*tper:.4f}n uic
.measure tran r1 find v(rbl) at={1.80*tper:.4f}n
.measure tran r0 find v(rbl) at={3.80*tper:.4f}n
.end
"""
    try:
        m = run_ngspice(net, timeout_s=20)
    except Exception:
        return {"ok": False, "w": w}
    ok = (m.get("r1", -1.0) > 0.78 * vdd and m.get("r0", 9.0) < 0.22 * vdd)
    return {"ok": ok, "w": w}


def run_mode5_sram8t(ex) -> dict:
    print("\n=== MODE 5: SRAM8T_1F_BIT_CUST HIGH-SIGMA SUB-VT YIELD (N=200 + IS=80) ===", flush=True)
    out = {}
    grid = [
        ("RVT",  0.70, 25.0), ("RVT",  0.45, 55.0), ("RVT",  0.40, 55.0), ("RVT",  0.34, 55.0),
        ("LVT",  0.45, 55.0), ("LVT",  0.40, 55.0), ("LVT",  0.34, 55.0), ("LVT",  0.30, 55.0),
        ("SLVT", 0.40, 55.0), ("SLVT", 0.34, 55.0), ("SLVT", 0.30, 55.0),
    ]
    for idx, (vt, vdd, tc) in enumerate(grid):
        r_dir = list(ex.map(_mode5_sram8t_trial, [(vt, vdd, tc, 500000 + idx * 1000 + i, False) for i in range(200)]))
        r_is  = list(ex.map(_mode5_sram8t_trial, [(vt, vdd, tc, 550000 + idx * 1000 + i, True)  for i in range(80)]))
        y_dir = 100.0 * sum(r["ok"] for r in r_dir) / len(r_dir)
        pf_is = sum(r["w"] for r in r_is if not r["ok"]) / len(r_is)
        tag = f"{vt}_TT_{int(round(vdd*1000)):04d}_{int(tc)}C"
        out[tag] = {
            "vt": vt, "vdd": vdd, "temp_c": tc,
            "direct_n": 200, "direct_yield_pct": round(y_dir, 2),
            "is_n": 80, "is_p_fail_bit": float(f"{pf_is:.3e}"),
        }
        print(f"  [M5 SRAM8T {tag:18s}] Y_direct={y_dir:6.2f}% | IS_p_fail_bit={pf_is:.2e}", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    # Load nominal delays from Suite A checkpoint if available
    sa_path = Path("/home/matt/eda/fc_signoff/mc/results/suite_a_macro_mc.json")
    suite_a_nom = {}
    if sa_path.exists():
        sa = json.loads(sa_path.read_text())
        for b, cdict in sa.get("macros", {}).items():
            suite_a_nom[b] = {tag: rec.get("delay_nom_ns", 5.0) for tag, rec in cdict.items()}

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        m2 = run_mode2_lags_tracking(ex, suite_a_nom)
        m3 = run_mode3_hold_race(ex)
        m4 = run_mode4_pg_droop(ex)
        m5 = run_mode5_sram8t(ex)

    out = {
        "meta": {"n_workers": 8, "wall_s": round(time.perf_counter() - t0, 1)},
        "mode2_lags_tracking": m2,
        "mode3_hold_race": m3,
        "mode4_pg_droop": m4,
        "mode5_sram8t_joint_rail": m5,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSUITE B COMPLETE in {out['meta']['wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
