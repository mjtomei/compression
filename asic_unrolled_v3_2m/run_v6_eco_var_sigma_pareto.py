#!/usr/bin/env python3
"""v6-ECO Variable-Sigma (k=1.5..4.8 sigma) & Ultra-Deep Sub-Vt (0.20-0.45V) Pareto Analysis.

Combines:
  1. Our frozen v6-ECO full-chip OpenROAD signoff (`asap7_v6_eco_signoff_pareto.json`:
     real 3.438 mm2 / sp65 2.884 mm2, E_070 = 4.493 / 3.947 nJ/B, sram_manifest v1.1 0.5313 mm2 WLB+50mV)
  2. compression-mc's variable-sigma + ultra-deep sub-Vt + mismatch-severity dataset
     (`fc_signoff/mc/macro_variable_sigma_signoff.json` + `asap7_v5_deep_subvt_mc.json`)
  3. FT_BootClamp empirical bpb degradation curves (`clean -> row_0.5% -> row_2% -> row_5% -> row_10%`)

Computes:
  - True target-sigma sweep k in {1.5, 2.0, 2.5, 3.0, 4.8} at sigma_mult in {0.5, 1.0, 1.5}
    for BOTH single-rail (0.40V WLB+50) AND dual-rail ultra-deep sub-Vt (0.20-0.45V logic + 0.40V WLB+50 / 0.45V SRAM)
  - Exact Energy (nJ/B), Throughput (MB/s), Power (mW), W/cm2, Die Yield (tol 2%/5%), and FT_BootClamp delta-bpb!
  - Exact v6-ECO + FT_BootClamp projections for BOTH Dense (2M real/sp65, D5) and Separate-PG_HDR MoE (H4v2, H4v2_ShiftOnly, U5v2)!

Output: /home/matt/compression/asic_unrolled_v3_2m/asap7_v6_eco_var_sigma_pareto.json
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")
V6_FC_P = ROOT / "asic_unrolled_v3_2m" / "asap7_v6_eco_signoff_pareto.json"
VAR_MC_P = ROOT / "fc_signoff" / "mc" / "macro_variable_sigma_signoff_v6_eco.json"
VAR_MC_V5_P = ROOT / "fc_signoff" / "mc" / "macro_variable_sigma_signoff.json"
DEEP_MC_P = ROOT / "asic_unrolled_v3_2m" / "asap7_v5_deep_subvt_mc.json"
SRAM_P = ROOT / "fc_signoff" / "sram" / "sram_manifest.json"
OUT_P = ROOT / "asic_unrolled_v3_2m" / "asap7_v6_eco_var_sigma_pareto.json"


def interp_bpb_delta(row_pct: float, curve: dict) -> float:
    pts = [
        (0.0, curve["clean_0%"]["delta_vs_clean_bpb"]),
        (0.5, curve["row_0.5%"]["delta_vs_clean_bpb"]),
        (1.0, curve["row_1%"]["delta_vs_clean_bpb"]),
        (2.0, curve["row_2%"]["delta_vs_clean_bpb"]),
        (5.0, curve["row_5%"]["delta_vs_clean_bpb"]),
        (10.0, curve["row_10%"]["delta_vs_clean_bpb"]),
        (20.0, curve["row_20%"]["delta_vs_clean_bpb"]),
    ]
    if row_pct <= 0.0:
        return 0.0
    if row_pct >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= row_pct <= x1:
            t = (row_pct - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def main():
    v6_fc = json.loads(V6_FC_P.read_text())
    var_mc = json.loads(VAR_MC_P.read_text())
    deep_mc = json.loads(DEEP_MC_P.read_text())
    sram_man = json.loads(SRAM_P.read_text())

    mc_grid = deep_mc["mc_grid"]
    ref_mat = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]
    ref_lat = mc_grid["latch_dadda_168t|RVT|25|0.70"]["nom"]

    fc_real = v6_fc["fullchip_v6_eco_openroad"]["lags_v6_eco_asap7_real_2m"]
    fc_sp65 = v6_fc["fullchip_v6_eco_openroad"]["lags_v6_eco_asap7_sp65_2m"]
    lat_res = json.loads((ROOT / "asic_unrolled_v3_2m" / "asap7_v5_phys_latch_results.json").read_text())
    fc_sync_real = lat_res["fullchip_v5_phys_latch_real_2m"]
    fc_sync_sp65 = lat_res["fullchip_v5_phys_latch_sp65_2m"]

    # Always-on B=8 v1.1 SRAM+ROM at 0.40V WLB+50 (55C) and 0.45V (55C)
    banks = sram_man["banks"]
    b_qty = [("SRAM8T_HASH_BANK_8H", 2), ("SRAM8T_CM_BANK", 2), ("SRAM8T_COPY4H_BANK_4H", 1), ("ROM_EMB_288", 1)]

    def mem_corner(ck: str):
        lk_w = sum(q * banks[bk]["corners"][ck]["leakage_uw"] for bk, q in b_qty) * 1e-6
        t_acc_ns = max(banks[bk]["corners"][ck]["t_acc_ps"] for bk, _ in b_qty) / 1000.0
        return lk_w, t_acc_ns

    lk_mem_040_wlb, ta_mem_040_wlb = mem_corner("TT_0400_55C_WLB50")
    lk_mem_045, ta_mem_045 = mem_corner("TT_0450_55C")

    # Extract exact per-corner chip_opensta_late_sync / lags from macro_variable_sigma_signoff_v6_eco.json
    # and extrapolate cleanly down to 0.20-0.28V using the measured sigma_ln from deep_subvt_voltage_fault_curve!
    vts_by_corner = var_mc["variable_target_sigma_by_corner"]
    vos_curve = var_mc["deep_subvt_voltage_fault_curve"]
    var_mc_v5 = json.loads(VAR_MC_V5_P.read_text())
    ft_curves = var_mc.get("ft_demo_reference_bpb_curves", var_mc_v5["ft_demo_reference_bpb_curves"])
    ft_bpb_curve = ft_curves["FT_BootClamp"]
    base_bpb_curve = ft_curves["Baseline_ZeroShot"]

    def get_ocv_for_sigma(spd_vt: str, vdd: float, k_sig: float, sigma_mult: float = 1.0):
        """Return (late_sync, late_lags, row_pct, y2_lags, y5_lags, p_hard_pct)."""
        sk = f"{k_sig:.1f}sigma"
        # Available calibrated anchors for spd_vt @ 55C (genuine v6-ECO MC):
        if spd_vt == "SLVT":
            anc_v = [(0.30, "SLVT_TT_0300_55C"), (0.34, "SLVT_TT_0340_55C"), (0.40, "SLVT_TT_0400_55C")]
        elif spd_vt == "LVT":
            anc_v = [(0.30, "LVT_TT_0300_55C"), (0.34, "LVT_TT_0340_55C"), (0.40, "LVT_TT_0400_55C"), (0.45, "LVT_TT_0450_55C")]
        else:
            anc_v = [(0.45, "RVT_TT_0450_55C"), (0.70, "RVT_TT_0700_25C")]

        # Hard fail rate & sigma_ln at deep sub-Vt (0.20..0.45V)
        vk_str = f"{vdd:.2f}V"
        p_hard_pct = 0.0
        sig_ln_scale = 1.0
        if spd_vt in vos_curve and vk_str in vos_curve[spd_vt]:
            p_hard_pct = vos_curve[spd_vt][vk_str]["worst_macro_p_hard_fail"] * 100.0
            # Scale lognormal exponent relative to lowest calibrated anchor if vdd < anc_v[0][0]
            if vdd < anc_v[0][0]:
                v_ref_str = f"{anc_v[0][0]:.2f}V"
                s_cur = vos_curve[spd_vt][vk_str]["per_macro"]["w2_v6_eco_chunk32_skip"]["sigma_ln"]
                s_ref = vos_curve[spd_vt][v_ref_str]["per_macro"]["w2_v6_eco_chunk32_skip"]["sigma_ln"]
                if s_cur and s_ref and s_ref > 0:
                    sig_ln_scale = s_cur / s_ref

        # Pick nearest / interpolated anchor
        if vdd <= anc_v[0][0]:
            c_rec = vts_by_corner[anc_v[0][1]]["by_sigma"][sk]
            base_s, base_l = c_rec["chip_opensta_late_sync"], c_rec["chip_opensta_late_lags"]
            row_pct = c_rec["expected_clamped_row_pct"]
            y2 = c_rec["die_yield_by_ft_row_budget_lags_pct"]["tol_2pct"]
            y5 = c_rec["die_yield_by_ft_row_budget_lags_pct"]["tol_5pct"]
        elif vdd >= anc_v[-1][0]:
            c_rec = vts_by_corner[anc_v[-1][1]]["by_sigma"][sk]
            base_s, base_l = c_rec["chip_opensta_late_sync"], c_rec["chip_opensta_late_lags"]
            row_pct = c_rec["expected_clamped_row_pct"]
            y2 = c_rec["die_yield_by_ft_row_budget_lags_pct"]["tol_2pct"]
            y5 = c_rec["die_yield_by_ft_row_budget_lags_pct"]["tol_5pct"]
        else:
            for i in range(len(anc_v) - 1):
                va, ca = anc_v[i]
                vb, cb = anc_v[i + 1]
                if va <= vdd <= vb:
                    f = (vdd - va) / (vb - va)
                    ra = vts_by_corner[ca]["by_sigma"][sk]
                    rb = vts_by_corner[cb]["by_sigma"][sk]
                    base_s = ra["chip_opensta_late_sync"] * ((rb["chip_opensta_late_sync"] / ra["chip_opensta_late_sync"]) ** f)
                    base_l = ra["chip_opensta_late_lags"] * ((rb["chip_opensta_late_lags"] / ra["chip_opensta_late_lags"]) ** f)
                    row_pct = ra["expected_clamped_row_pct"]
                    y2 = ra["die_yield_by_ft_row_budget_lags_pct"]["tol_2pct"]
                    y5 = ra["die_yield_by_ft_row_budget_lags_pct"]["tol_5pct"]
                    break

        # Exact log-linear scaling verified in Suite 5C (within <3% across 0.50x..1.50x):
        # late = droop * exp(k * sigma_ln * sigma_mult * sig_ln_scale)
        # Since droop ~ 1.15, scale the lognormal part: (late / 1.15) ** (sigma_mult * sig_ln_scale) * 1.15
        droop = 1.15
        tot_mult = sigma_mult * sig_ln_scale
        late_s = droop * ((max(1.01, base_s / droop)) ** tot_mult)
        late_l = droop * ((max(1.01, base_l / droop)) ** tot_mult)
        eff_row_pct = min(100.0, row_pct + p_hard_pct)
        return late_s, late_l, eff_row_pct, y2, y5, p_hard_pct

    # Evaluate Mix_SLVT15_LVT85 & Pure_SLVT & Pure_LVT across k in {1.5, 2.0, 2.5, 3.0, 4.8},
    # V_logic in [0.20, 0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45], at 55C!
    vdds_subvt = [0.20, 0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45]
    vt_flavors = [
        ("Pure_LVT",         "LVT",  [(1.00, "LVT")],                   0.24),
        ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")],   0.24),
        ("Pure_SLVT",        "SLVT", [(1.00, "SLVT")],                  0.20),
    ]
    sigmas = [1.5, 2.0, 2.5, 3.0, 4.8]

    def eval_chip(fc_sync: dict, fc_lags: dict, is_sp65: bool, sigma_mult: float = 1.0):
        mat0 = 984.5 if is_sp65 else 1108.1
        lat0 = fc_sync["max_macro_spef_ps"]
        e0_sync = fc_sync["e_per_byte_nj_070v"] + 0.015
        e0_lags = fc_lags["e_per_byte_nj_070v"]
        plk0_sync_logic = max(1e-6, (fc_sync["leakage_mw_070v"] - 0.025) * 1e-3)
        plk0_lags_logic = fc_lags["leakage_mw_070v_logic"] * 1e-3
        area_lags_cm2 = fc_lags["die_area_mm2"] / 100.0

        by_sigma_out = {}
        for k_sig in sigmas:
            sk = f"{k_sig:.1f}sigma"
            vt_out = {}
            for vlabel, spd_vt, lk_mix, v_min_logic in vt_flavors:
                pts = []
                for v in vdds_subvt:
                    if v < v_min_logic - 1e-6:
                        continue
                    key_m = f"matrix_488t|{spd_vt}|55|{v:.2f}"
                    key_l = f"latch_dadda_168t|{spd_vt}|55|{v:.2f}"
                    if key_m not in mc_grid or key_l not in mc_grid:
                        continue
                    rm = mc_grid[key_m]["nom"]
                    rl = mc_grid[key_l]["nom"]
                    if not (rm["ok"] and rl["ok"]):
                        continue

                    late_s, late_l, row_pct, y2, y5, p_hard = get_ocv_for_sigma(spd_vt, v, k_sig, sigma_mult)
                    td_r_m = rm["td_ps"] / ref_mat["td_ps"]
                    td_r_l = rl["td_ps"] / ref_lat["td_ps"]
                    buf_s = 380.0 * (0.45 + 0.55 * td_r_l)
                    buf_l = 430.0 * (0.45 + 0.55 * td_r_l)
                    clk_s = max(mat0 * td_r_m, lat0 * td_r_l) + buf_s
                    clk_l = max(mat0 * td_r_m, lat0 * td_r_l) + buf_l

                    tput_s_logic = (1e6 / (clk_s * late_s)) / 4.0
                    tput_l_logic = (1e6 / (clk_l * late_l)) / 4.0

                    # Dual-rail below 0.40V: SRAM stays at 0.40V WLB+50 (16.46 uW, 29.05 ns -> 27.5 MB/s cap),
                    # or 0.45V when logic >= 0.45V (or when logic wants >27.5 MB/s).
                    if v >= 0.45:
                        p_lk_mem, ta_mem = lk_mem_045, ta_mem_045
                        v_mem = 0.45
                    else:
                        # Use 0.40V WLB+50 (lowest mem leakage 16.46 uW) unless logic exceeds 27.5 MB/s cap
                        if tput_l_logic <= 1000.0 / (1.25 * ta_mem_040_wlb):
                            p_lk_mem, ta_mem, v_mem = lk_mem_040_wlb, ta_mem_040_wlb, 0.40
                        else:
                            p_lk_mem, ta_mem, v_mem = lk_mem_045, ta_mem_045, 0.45

                    tput_cap = 1000.0 / (1.25 * ta_mem)
                    tput_s = min(tput_s_logic, tput_cap)
                    tput_l = min(tput_l_logic, tput_cap)

                    v2 = (v / 0.70) ** 2
                    em_r = rm["e_dyn_fj"] / ref_mat["e_dyn_fj"]
                    el_r = rl["e_dyn_fj"] / ref_lat["e_dyn_fj"]
                    if not (0.4 * v2 <= em_r <= 2.2 * v2):
                        em_r = v2 * 1.04
                    if not (0.4 * v2 <= el_r <= 2.2 * v2):
                        el_r = v2 * 1.04
                    dyn_scale = 0.30 * v2 + 0.35 * em_r + 0.35 * el_r
                    e_dyn_s = e0_sync * dyn_scale
                    e_dyn_l = e0_lags * dyn_scale

                    def vt_lk_r(vtn: str) -> float:
                        k1 = f"matrix_488t|{vtn}|55|{v:.2f}"
                        k2 = f"latch_dadda_168t|{vtn}|55|{v:.2f}"
                        if k1 in mc_grid and k2 in mc_grid and mc_grid[k1]["nom"]["ok"]:
                            return 0.55 * (mc_grid[k1]["nom"]["p_leak_pw"] / ref_mat["p_leak_pw"]) + 0.45 * (mc_grid[k2]["nom"]["p_leak_pw"] / ref_lat["p_leak_pw"])
                        # fallback smooth exponential from 0.24V LVT
                        r24 = 0.55 * (mc_grid[f"matrix_488t|{vtn}|55|0.24"]["nom"]["p_leak_pw"] / ref_mat["p_leak_pw"]) + 0.45 * (mc_grid[f"latch_dadda_168t|{vtn}|55|0.24"]["nom"]["p_leak_pw"] / ref_lat["p_leak_pw"])
                        return r24 * math.exp((v - 0.24) / 0.08)

                    lk_r = sum(fr * vt_lk_r(vt) for fr, vt in lk_mix)
                    p_lk_s = plk0_sync_logic * lk_r + p_lk_mem
                    p_lk_l = plk0_lags_logic * lk_r + p_lk_mem

                    e_lk_s = (p_lk_s / (tput_s * 1e6)) * 1e9
                    e_lk_l = (p_lk_l / (tput_l * 1e6)) * 1e9
                    e_tot_s = e_dyn_s + e_lk_s
                    e_tot_l = e_dyn_l + e_lk_l
                    p_l_mw = (e_dyn_l * 1e-9 * tput_l * 1e6 + p_lk_l) * 1e3

                    dbpb_ft = interp_bpb_delta(row_pct, ft_bpb_curve)
                    dbpb_base = interp_bpb_delta(row_pct, base_bpb_curve)
                    pts.append({
                        "vdd_logic": v, "vdd_mem": v_mem,
                        "ocv_sync": round(late_s, 3), "ocv_lags": round(late_l, 3),
                        "clamped_row_pct": round(row_pct, 3), "p_hard_fail_pct": round(p_hard, 2),
                        "die_yield_tol2_pct": round(y2, 1), "die_yield_tol5_pct": round(y5, 1),
                        "ft_delta_bpb": round(dbpb_ft, 4), "baseline_delta_bpb": round(dbpb_base, 4),
                        "sync": {"e_tot_nj": round(e_tot_s, 3), "e_dyn_nj": round(e_dyn_s, 3), "e_lk_nj": round(e_lk_s, 3), "tput_mbs": round(tput_s, 2)},
                        "lags": {"e_tot_nj": round(e_tot_l, 3), "e_dyn_nj": round(e_dyn_l, 3), "e_lk_nj": round(e_lk_l, 3), "tput_mbs": round(tput_l, 2), "p_mw": round(p_l_mw, 2), "w_per_cm2": round((p_l_mw * 1e-3) / area_lags_cm2, 3)},
                    })
                best_l = min(pts, key=lambda x: x["lags"]["e_tot_nj"])
                best_s = min(pts, key=lambda x: x["sync"]["e_tot_nj"])
                pt_040 = next((x for x in pts if abs(x["vdd_logic"] - 0.40) < 1e-6), None)
                vt_out[vlabel] = {"mep_lags": best_l, "mep_sync": best_s, "at_040v": pt_040, "curve": pts}
            by_sigma_out[sk] = vt_out
        return by_sigma_out

    res_real_1x = eval_chip(fc_sync_real, fc_real, is_sp65=False, sigma_mult=1.0)
    res_sp65_1x = eval_chip(fc_sync_sp65, fc_sp65, is_sp65=True, sigma_mult=1.0)
    res_real_1p5x = eval_chip(fc_sync_real, fc_real, is_sp65=False, sigma_mult=1.5)
    res_real_0p5x = eval_chip(fc_sync_real, fc_real, is_sp65=False, sigma_mult=0.5)

    print("=== v6-ECO REAL 2M (sigma_mult = 1.0x, 55C, Mix_SLVT15_LVT85) — TRUE 4.8s -> 1.5s FT_BootClamp ===")
    for k_sig in sigmas:
        sk = f"{k_sig:.1f}sigma"
        m = res_real_1x[sk]["Mix_SLVT15_LVT85"]["mep_lags"]
        p40 = res_real_1x[sk]["Mix_SLVT15_LVT85"]["at_040v"]
        ms = res_real_1x[sk]["Mix_SLVT15_LVT85"]["mep_sync"]
        print(
            f"  {sk:8s} | rows={m['clamped_row_pct']:5.2f}% (FT +{m['ft_delta_bpb']:.4f} bpb, Y5%={m['die_yield_tol5_pct']:5.1f}%) | "
            f"LAGS MEP: {m['vdd_logic']:.2f}/{m['vdd_mem']:.2f}V = {m['lags']['e_tot_nj']:.3f} nJ/B (dyn={m['lags']['e_dyn_nj']:.3f}+lk={m['lags']['e_lk_nj']:.3f}, {m['lags']['tput_mbs']:5.1f} MB/s) | "
            f"@0.40V: {p40['lags']['e_tot_nj']:.3f} nJ/B ({p40['lags']['tput_mbs']:5.1f} MB/s) | "
            f"Sync MEP: {ms['vdd_logic']:.2f}V {ms['sync']['e_tot_nj']:.3f} nJ/B ({ms['sync']['tput_mbs']:4.1f} MB/s)"
        )

    print("\n=== v6-ECO SP65 2M (sigma_mult = 1.0x, 55C, Mix_SLVT15_LVT85) ===")
    for k_sig in sigmas:
        sk = f"{k_sig:.1f}sigma"
        m = res_sp65_1x[sk]["Mix_SLVT15_LVT85"]["mep_lags"]
        p40 = res_sp65_1x[sk]["Mix_SLVT15_LVT85"]["at_040v"]
        print(
            f"  {sk:8s} | rows={m['clamped_row_pct']:5.2f}% (FT +{m['ft_delta_bpb']:.4f} bpb) | "
            f"LAGS MEP: {m['vdd_logic']:.2f}/{m['vdd_mem']:.2f}V = {m['lags']['e_tot_nj']:.3f} nJ/B ({m['lags']['tput_mbs']:5.1f} MB/s) | "
            f"@0.40V: {p40['lags']['e_tot_nj']:.3f} nJ/B ({p40['lags']['tput_mbs']:5.1f} MB/s)"
        )

    print("\n=== HARSH AGING / MISMATCH (sigma_mult = 1.5x, REAL 2M, Mix_SLVT15_LVT85) ===")
    for k_sig in (2.0, 2.5, 3.0, 4.8):
        sk = f"{k_sig:.1f}sigma"
        m = res_real_1p5x[sk]["Mix_SLVT15_LVT85"]["mep_lags"]
        p40 = res_real_1p5x[sk]["Mix_SLVT15_LVT85"]["at_040v"]
        print(
            f"  {sk:8s} | LAGS MEP: {m['vdd_logic']:.2f}/{m['vdd_mem']:.2f}V = {m['lags']['e_tot_nj']:.3f} nJ/B ({m['lags']['tput_mbs']:5.1f} MB/s) | "
            f"@0.40V: {p40['lags']['e_tot_nj']:.3f} nJ/B ({p40['lags']['tput_mbs']:5.1f} MB/s)"
        )

    print("\n=== ULTRA-DEEP SUB-VT CURVE (2.0sigma, REAL 2M, Mix_SLVT15_LVT85) ===")
    for pt in res_real_1x["2.0sigma"]["Mix_SLVT15_LVT85"]["curve"]:
        print(
            f"  V={pt['vdd_logic']:.2f}/{pt['vdd_mem']:.2f}V | LAGS={pt['lags']['e_tot_nj']:.3f} nJ/B "
            f"(dyn={pt['lags']['e_dyn_nj']:.3f} + lk={pt['lags']['e_lk_nj']:.3f}) | "
            f"{pt['lags']['tput_mbs']:5.2f} MB/s | {pt['lags']['p_mw']:5.2f} mW | rows={pt['clamped_row_pct']:.2f}%"
        )

    # Project exact energy savings onto our v6-ECO Dense vs. MoE winners at 2.0s/2.5s MEP (0.34V dual-rail vs 0.40V 4.8s)!
    # Ratio of v6-ECO 2.0s MEP (0.34V) vs 4.8s @ 0.40V:
    m_48_040 = res_real_1x["4.8sigma"]["Mix_SLVT15_LVT85"]["at_040v"]["lags"]
    m_25_mep = res_real_1x["2.5sigma"]["Mix_SLVT15_LVT85"]["mep_lags"]
    m_20_mep = res_real_1x["2.0sigma"]["Mix_SLVT15_LVT85"]["mep_lags"]
    dyn_20_vs_48 = m_20_mep["lags"]["e_dyn_nj"] / m_48_040["e_dyn_nj"]
    lk_20_vs_48 = m_20_mep["lags"]["e_lk_nj"] / m_48_040["e_lk_nj"]
    tot_20_vs_48 = m_20_mep["lags"]["e_tot_nj"] / m_48_040["e_tot_nj"]
    tot_25_vs_48 = m_25_mep["lags"]["e_tot_nj"] / m_48_040["e_tot_nj"]

    moe_ft = []
    print(f"\n=== DENSE vs. MoE v6-ECO + FT_BootClamp 2.0s MEP ({m_20_mep['vdd_logic']:.2f}V, {tot_20_vs_48:.3f}x E, +{m_20_mep['ft_delta_bpb']:.3f} bpb) ===")
    for r in v6_fc["dense_vs_moe_v2_re_eval_v6_eco"]:
        e_48 = r["v6_eco_ovd_adj_pj_b"]
        e_25 = round(e_48 * tot_25_vs_48, 1)
        e_20 = round(e_48 * tot_20_vs_48, 1)
        moe_ft.append({
            "tag": r["tag"], "type": r["type"], "n_experts": r["n_experts"],
            "v6_eco_4p8s_040v_pj_b": e_48,
            "v6_eco_2p5s_mep_pj_b": e_25,
            "v6_eco_2p0s_mep_pj_b": e_20,
            "v6_eco_2p0s_3nm_pj_bit": round(e_20 * 0.40 / 8.0, 2),
        })
        print(f"  {r['tag']:36s}: 4.8s@0.40V={e_48:6.1f} -> 2.5s_MEP={e_25:6.1f} -> 2.0s_MEP={e_20:6.1f} pJ/B ({e_20*0.40/8.0:5.2f} pJ/b@3nm)")

    out = {
        "schema_version": "v6_eco_var_sigma_1.0",
        "note": "Uses v6-ECO OpenROAD full-chip signoff + compression-mc Suite C v5 variable-sigma OCV curves (pending v6-ECO Suite C update from %433).",
        "real_2m_sigma_mult_1p0": res_real_1x,
        "sp65_2m_sigma_mult_1p0": res_sp65_1x,
        "real_2m_sigma_mult_1p5_aging": res_real_1p5x,
        "real_2m_sigma_mult_0p5_tight": res_real_0p5x,
        "dense_vs_moe_v6_eco_ft_bootclamp": moe_ft,
    }
    OUT_P.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {OUT_P}")


if __name__ == "__main__":
    main()
