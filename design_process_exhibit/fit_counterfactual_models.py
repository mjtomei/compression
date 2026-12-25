#!/usr/bin/env python3
"""
Complexity-Adjusted Parametric Effort Model (Model 1), Three-Point PERT & Uncertainty
Propagation (Model 2), Amdahl/Brooks Critical-Path Calendar Model (Model 3), and
Empirical OLS Calibration Fit against Published Agile/Academic ASIC Tapeouts.

Complexity is explicitly factored along TWO orthogonal axes:
  1. Horizontal Subsystem Breadth (F_breadth): single specialized IP (0.50-0.65) vs.
     full multi-core SoC (1.00-1.55).
  2. Vertical Physical/Circuit/Signoff Depth (D_vert = F_node * F_hier * F_custom * F_verif):
     process node & sub-Vt physics, physical hierarchy depth, custom cells/SRAM/MC,
     and verification/signoff depth.
  Plus Flow Reuse (F_reuse) and Prototype-vs-Tapeout Scope (F_scope).

Published calibration anchors (verified):
  - Liew et al. (DAC 2022), "Hammer: A Modular and Reusable Physical Design Flow Tool":
      * Domain-specific research test chips (low/high): 4 - 8 person-months PD
      * WaterSerpent (22-core 16nm FinFET, 3L hier, mature Hammer reuse): 10 person-months PD
      * Eagle (9-core 16nm FinFET, 3L hier, initial low-reuse baseline): 22 person-months PD
  - Carloni et al. (Columbia ESP / EPOCHS-1, 12nm, 4 RISC-V + 23 accels): <30 pm pre-Si (~28 pm)
  - Wentzlaff / Balkind et al. (Princeton Piton, 32nm SOI, 25-core): 8m RTL/Verif + 6m PD (~67 FTE pm total; ~24 FTE pm PD @ 0.6 FTE)
  - Davidson et al. (UCSD/Michigan/Cornell/BSG Celerity, 16nm, 511-core): 9m x ~20 grad/faculty (~100 FTE pm @ 0.56 FTE)
  - Foster / Wilson Research Group / Siemens EDA (2020 & 2024): 53-57% (56% in 2020) verif share; 47% debug share (2024)
"""
import json
import math
import numpy as np

OUT_JSON = "/home/matt/compression/design_process_exhibit/data/fitted_parametric_model.json"
PM_TO_PW = 52.0 / 12.0  # 4.3333 pw per person-month


def complexity_index(breadth_f, node_f, hier_levels, custom_f, verif_f, reuse_f, scope_f=1.0):
    """
    Two-axis multiplicative Complexity Index:
      I_comp = F_breadth * [F_node * F_hier * F_custom * F_verif] * F_reuse * F_scope
    where F_hier = 1.0 + 0.20 * (hier_levels - 1)  [1L=1.00, 2L=1.20, 3L=1.40, 4L=1.60].
    """
    f_hier = 1.0 + 0.20 * (hier_levels - 1)
    d_vert = node_f * f_hier * custom_f * verif_f
    return round(breadth_f * d_vert * reuse_f * scope_f, 4), round(d_vert, 4)


def run_empirical_fits():
    # --- Fit A: Published Physical Design (PD) Effort (person-months) ---
    pd_benchmarks = [
        {
            "name": "Hammer Small Test-Chip (Low)",
            "source": "Liew et al., DAC 2022",
            "pm": 4.0,
            "breadth_f": 0.45, "node_f": 1.10, "hier": 2, "custom_f": 1.00, "verif_f": 1.00, "reuse_f": 0.50, "scope_f": 1.00,
            "notes": "Single domain-specific accel IP, 28/16nm, 2L hier, high Hammer reuse",
        },
        {
            "name": "Hammer Small Test-Chip (High)",
            "source": "Liew et al., DAC 2022",
            "pm": 8.0,
            "breadth_f": 0.55, "node_f": 1.25, "hier": 2, "custom_f": 1.00, "verif_f": 1.00, "reuse_f": 0.65, "scope_f": 1.00,
            "notes": "Domain-specific accel IP, 16nm FinFET, 2L hier, moderate Hammer reuse",
        },
        {
            "name": "WaterSerpent (22-core 16nm)",
            "source": "Liew et al., DAC 2022",
            "pm": 10.0,
            "breadth_f": 1.00, "node_f": 1.25, "hier": 3, "custom_f": 1.05, "verif_f": 1.05, "reuse_f": 0.50, "scope_f": 1.00,
            "notes": "22-core tiled RISC-V SoC, 16nm, 3L hier, mature Hammer plugin reuse",
        },
        {
            "name": "Eagle (9-core 16nm Baseline)",
            "source": "Liew et al., DAC 2022",
            "pm": 22.0,
            "breadth_f": 1.00, "node_f": 1.25, "hier": 3, "custom_f": 1.10, "verif_f": 1.05, "reuse_f": 0.95, "scope_f": 1.00,
            "notes": "9-core SoC + vector/accel, 16nm, 3L hier, initial low-reuse baseline",
        },
        {
            "name": "Piton (25-core 32nm PD Phase)",
            "source": "Wentzlaff/Balkind, HotChips",
            "pm": 24.0,
            "breadth_f": 1.15, "node_f": 1.00, "hier": 3, "custom_f": 1.10, "verif_f": 1.10, "reuse_f": 1.00, "scope_f": 1.00,
            "notes": "25-core manycore + chipset, 32nm SOI, 3L hier, 6m x ~6-8 PhDs @ ~0.6 FTE",
        },
    ]
    for b in pd_benchmarks:
        ic, dv = complexity_index(b["breadth_f"], b["node_f"], b["hier"], b["custom_f"], b["verif_f"], b["reuse_f"], b["scope_f"])
        b["I_comp"] = ic
        b["D_vert"] = dv
        b["pw"] = round(b["pm"] * PM_TO_PW, 1)

    x_pd = np.array([math.log(b["I_comp"]) for b in pd_benchmarks])
    y_pd = np.array([math.log(b["pm"]) for b in pd_benchmarks])
    beta_pd, ln_alpha_pd = np.polyfit(x_pd, y_pd, 1)
    alpha_pd = math.exp(ln_alpha_pd)
    yhat_pd = alpha_pd * (np.array([b["I_comp"] for b in pd_benchmarks]) ** beta_pd)
    ss_res_pd = float(np.sum((y_pd - np.log(yhat_pd)) ** 2))
    ss_tot_pd = float(np.sum((y_pd - np.mean(y_pd)) ** 2))
    r2_pd = 1.0 - ss_res_pd / ss_tot_pd
    rmse_log_pd = math.sqrt(ss_res_pd / max(1, len(pd_benchmarks) - 2))

    for b, yh in zip(pd_benchmarks, yhat_pd):
        b["pred_pm"] = round(float(yh), 2)
        b["resid_pct"] = round(100.0 * (float(yh) - b["pm"]) / b["pm"], 1)

    # Evaluate PD fit on OUR specialized HBM codec IP (WP-4 + WP-8, through Dec 25 Rev-3 10/10 MIXED_LVT_SLVT closure):
    # Horizontal breadth: 0.45 (single codec IP family + controller; 32-PC chip top closed for NC-1/U0 only, plus D2 1-PC bank, D3 2-lane tile & D5 1-lane tile — narrower than a multi-core SoC)
    # Vertical depth: 7nm sub-Vt dual-VT (1.48), 4L/5L hier (1.60), custom/587-baked (1.20), A7 16-blk Dual-VT + 177/177 GLS + PDN + antenna (1.22) -> D_vert = 3.47
    # Reuse: scripted OpenROAD templates (0.58 linear B1 w/ Rev-3 dual-VT + PDN + antenna; 0.92 path-matched B0 w/ 3 full physical gens Rev-1->Rev-2->Rev-3 & 21 layout/ECO passes)
    # Scope: open-source ASAP7 prototype w/ 10/10 SHA-locked blocks (32-PC 50.14M-equiv top for NC-1/U0 only; D2 1-PC bank; D3 2-lane; D5 1-lane), interior M5-M9 PDN, repair_antennas & 16/16 Dual-VT LEC/LVS (0.78 vs commercial foundry tapeout)
    our_pd_I_lin, our_pd_D = complexity_index(0.45, 1.48, 4, 1.20, 1.22, 0.58, 0.78)
    our_pd_I_path, _ = complexity_index(0.45, 1.48, 4, 1.20, 1.22, 0.92, 0.78)
    pred_pd_lin_pm = alpha_pd * (our_pd_I_lin ** beta_pd)
    pred_pd_path_pm = alpha_pd * (our_pd_I_path ** beta_pd)

    # Direct-reported-only Hammer PD fit (n=4, zero FTE conversion assumptions)
    hm_only = [b for b in pd_benchmarks if "Liew" in b["source"]]
    x_hm = np.array([math.log(b["I_comp"]) for b in hm_only])
    y_hm = np.array([math.log(b["pm"]) for b in hm_only])
    beta_hm, ln_alpha_hm = np.polyfit(x_hm, y_hm, 1)
    alpha_hm = math.exp(ln_alpha_hm)
    yhat_hm = alpha_hm * (np.array([b["I_comp"] for b in hm_only]) ** beta_hm)
    ss_res_hm = float(np.sum((y_hm - np.log(yhat_hm)) ** 2))
    ss_tot_hm = float(np.sum((y_hm - np.mean(y_hm)) ** 2))
    r2_hm = 1.0 - ss_res_hm / ss_tot_hm
    rmse_log_hm = math.sqrt(ss_res_hm / max(1, len(hm_only) - 2))
    pred_hm_lin_pm = alpha_hm * (our_pd_I_lin ** beta_hm)
    pred_hm_path_pm = alpha_hm * (our_pd_I_path ** beta_hm)

    # --- Fit B: Published Full Pre-Silicon Hardware Effort (RTL + Verif + PD, excl. bring-up) ---
    soc_benchmarks = [
        {
            "name": "Hammer Small Agile SoC (Mid)",
            "source": "Liew et al., DAC 2022 + Wilson 56% verif",
            "pm": 14.0,
            "breadth_f": 0.50, "node_f": 1.20, "hier": 2, "custom_f": 1.00, "verif_f": 1.00, "reuse_f": 0.55, "scope_f": 1.00,
            "notes": "~6 pm PD + ~8 pm RTL/verif (6-8 mo small-team tapeout)",
        },
        {
            "name": "EPOCHS-1 (12nm ESP, 23 Accels)",
            "source": "Carloni et al., Columbia ESP",
            "pm": 28.0,
            "breadth_f": 1.15, "node_f": 1.25, "hier": 3, "custom_f": 1.10, "verif_f": 1.05, "reuse_f": 0.42, "scope_f": 1.00,
            "notes": "4 RISC-V + 23 HLS accels, 35 clk/23 pwr domains, heavy ESP/HLS reuse (<30 pm)",
        },
        {
            "name": "Piton (32nm 25-core Pre-Si)",
            "source": "Wentzlaff/Balkind, HotChips",
            "pm": 67.0,
            "breadth_f": 1.15, "node_f": 1.00, "hier": 3, "custom_f": 1.10, "verif_f": 1.15, "reuse_f": 0.95, "scope_f": 1.00,
            "notes": "14m pre-Si (8m RTL/Verif + 6m PD) x ~8 avg PhDs @ 0.6 FTE",
        },
        {
            "name": "Celerity (16nm 511-core Pre-Si)",
            "source": "Davidson et al., IEEE Micro",
            "pm": 100.0,
            "breadth_f": 1.50, "node_f": 1.25, "hier": 4, "custom_f": 1.15, "verif_f": 1.15, "reuse_f": 0.78, "scope_f": 1.00,
            "notes": "511-core 3-tier SoC (Rocket+496-core+HLS NN), 9m x ~20 grad/faculty @ 0.56 FTE",
        },
    ]
    for b in soc_benchmarks:
        ic, dv = complexity_index(b["breadth_f"], b["node_f"], b["hier"], b["custom_f"], b["verif_f"], b["reuse_f"], b["scope_f"])
        b["I_comp"] = ic
        b["D_vert"] = dv
        b["pw"] = round(b["pm"] * PM_TO_PW, 1)

    x_s = np.array([math.log(b["I_comp"]) for b in soc_benchmarks])
    y_s = np.array([math.log(b["pm"]) for b in soc_benchmarks])
    beta_s, ln_alpha_s = np.polyfit(x_s, y_s, 1)
    alpha_s = math.exp(ln_alpha_s)
    yhat_s = alpha_s * (np.array([b["I_comp"] for b in soc_benchmarks]) ** beta_s)
    ss_res_s = float(np.sum((y_s - np.log(yhat_s)) ** 2))
    ss_tot_s = float(np.sum((y_s - np.mean(y_s)) ** 2))
    r2_s = 1.0 - ss_res_s / ss_tot_s
    rmse_log_s = math.sqrt(ss_res_s / max(1, len(soc_benchmarks) - 2))

    for b, yh in zip(soc_benchmarks, yhat_s):
        b["pred_pm"] = round(float(yh), 2)
        b["resid_pct"] = round(100.0 * (float(yh) - b["pm"]) / b["pm"], 1)

    # Evaluate Full-Hardware fit on OUR Silicon/Circuit/RTL/Verif/Signoff stack (WP-2 + WP-3 + WP-4 + WP-5 + WP-8, through Dec 25 Rev-3):
    # Horizontal breadth: 0.45 (single codec IP + controller, not a general-purpose multi-core SoC)
    # Vertical depth: 7nm sub-Vt dual-VT (1.48), 4L/5L hier (1.60), 124-cell SPICE + 8T SRAM + 4.8sigma ngspice-42 Sync IS (1.48), A7 16-blk + 177/177 GLS + 108/108 strict-VT power + timed round-trip (1.22) -> D_vert = 4.28
    # Reuse: scripted OpenROAD/Python generators (0.56 linear B1; 0.90 path-matched B0 w/ 3 full gens Rev-1->Rev-2->Rev-3, 10 reversals & 30 tracked bugs/cliffs)
    # Scope: open-source ASAP7 prototype w/ 10/10 Rev-3 dual-VT + PDN + antenna + 16/16 LEC/LVS + timed lossless round-trip (0.78 vs commercial foundry tapeout)
    our_hw_I_lin, our_hw_D = complexity_index(0.45, 1.48, 4, 1.48, 1.22, 0.56, 0.78)
    our_hw_I_path, _ = complexity_index(0.45, 1.48, 4, 1.48, 1.22, 0.90, 0.78)
    pred_hw_lin_pm = alpha_s * (our_hw_I_lin ** beta_s)
    pred_hw_path_pm = alpha_s * (our_hw_I_path ** beta_s)

    return {
        "complexity_index_definition": {
            "formula": "I_comp = F_breadth * D_vert * F_reuse * F_scope,  where D_vert = F_node * (1 + 0.20*(H - 1)) * F_custom * F_verif",
            "two_axes": "Separates Horizontal Subsystem Breadth (F_breadth: 0.45 for a single specialized codec IP with 32-PC chip top closed for NC-1/U0 only + D2 bank / D3 dual / D5 lane, vs 1.00-1.50 for multi-core SoCs) from Vertical Physical/Circuit/Signoff Depth (D_vert: 3.47-4.28 for 7nm sub-Vt dual-VT, 4L/5L hierarchy, 124-cell SPICE rechar + 4.8sigma ngspice-42 Sync IS, custom 8T SRAM, interior PDN, antenna repair, and 177/177 SDF-GLS / 16-blk A7).",
        },
        "pd_fit": {
            "formula": f"E_PD (pm) = {alpha_pd:.2f} * (I_comp)^{beta_pd:.3f}",
            "alpha": round(alpha_pd, 3),
            "beta": round(beta_pd, 3),
            "r_squared_log": round(r2_pd, 4),
            "rmse_log": round(rmse_log_pd, 4),
            "n_points": len(pd_benchmarks),
            "benchmarks": pd_benchmarks,
            "our_project_pd_prediction": {
                "B1_linear": {
                    "I_comp": our_pd_I_lin,
                    "D_vert": our_pd_D,
                    "pred_pm": round(pred_pd_lin_pm, 2),
                    "pred_pw": round(pred_pd_lin_pm * PM_TO_PW, 1),
                    "band_1sigma_pw": [
                        round(pred_pd_lin_pm * math.exp(-rmse_log_pd) * PM_TO_PW, 1),
                        round(pred_pd_lin_pm * math.exp(rmse_log_pd) * PM_TO_PW, 1),
                    ],
                },
                "B0_path_matched": {
                    "I_comp": our_pd_I_path,
                    "D_vert": our_pd_D,
                    "pred_pm": round(pred_pd_path_pm, 2),
                    "pred_pw": round(pred_pd_path_pm * PM_TO_PW, 1),
                    "band_1sigma_pw": [
                        round(pred_pd_path_pm * math.exp(-rmse_log_pd) * PM_TO_PW, 1),
                        round(pred_pd_path_pm * math.exp(rmse_log_pd) * PM_TO_PW, 1),
                    ],
                },
            },
        },
        "pd_fit_hammer_direct_only": {
            "note": "Sensitivity fit using ONLY the 4 directly reported person-month values from Liew et al. (DAC 2022), excluding FTE-converted Piton PD.",
            "formula": f"E_PD_direct (pm) = {alpha_hm:.2f} * (I_comp)^{beta_hm:.3f}",
            "alpha": round(alpha_hm, 3),
            "beta": round(beta_hm, 3),
            "r_squared_log": round(r2_hm, 4),
            "rmse_log": round(rmse_log_hm, 4),
            "n_points": len(hm_only),
            "our_project_pd_prediction": {
                "B1_linear_pw": round(pred_hm_lin_pm * PM_TO_PW, 1),
                "B0_path_matched_pw": round(pred_hm_path_pm * PM_TO_PW, 1),
            },
        },
        "full_hw_fit": {
            "formula": f"E_HW (pm) = {alpha_s:.2f} * (I_comp)^{beta_s:.3f}",
            "alpha": round(alpha_s, 3),
            "beta": round(beta_s, 3),
            "r_squared_log": round(r2_s, 4),
            "rmse_log": round(rmse_log_s, 4),
            "n_points": len(soc_benchmarks),
            "benchmarks": soc_benchmarks,
            "our_project_hw_prediction": {
                "scope_note": "Covers hardware implementation WPs (WP-2 124-cell SPICE/MC + WP-3 8T SRAM + WP-4 P&R + WP-5 RTL/Verif/GLS + WP-8 A7), excluding ML research (WP-1), full-system arch sim (WP-6), and monograph/audit (WP-7).",
                "B1_linear": {
                    "I_comp": our_hw_I_lin,
                    "D_vert": our_hw_D,
                    "pred_pm": round(pred_hw_lin_pm, 2),
                    "pred_pw": round(pred_hw_lin_pm * PM_TO_PW, 1),
                    "band_1sigma_pw": [
                        round(pred_hw_lin_pm * math.exp(-rmse_log_s) * PM_TO_PW, 1),
                        round(pred_hw_lin_pm * math.exp(rmse_log_s) * PM_TO_PW, 1),
                    ],
                },
                "B0_path_matched": {
                    "I_comp": our_hw_I_path,
                    "D_vert": our_hw_D,
                    "pred_pm": round(pred_hw_path_pm, 2),
                    "pred_pw": round(pred_hw_path_pm * PM_TO_PW, 1),
                    "band_1sigma_pw": [
                        round(pred_hw_path_pm * math.exp(-rmse_log_s) * PM_TO_PW, 1),
                        round(pred_hw_path_pm * math.exp(rmse_log_s) * PM_TO_PW, 1),
                    ],
                },
            },
        },
    }


def build_parametric_unit_rate_model():
    """
    Model 1: Explicit Measured-Artifact x Unit-Rate x Complexity-Multiplier table.
    Every N is measured from /home/matt/compression; rates r = (O, M, P) in pw/unit.
    """
    wps = [
        {
            "wp": "WP-1",
            "name": "ML Architecture Exploration, Pivots & 40-Fold Corpus Validation",
            "C_wp": 1.15,
            "C_rationale": "HW-constrained arithmetic (W1.58xA4+ReLU^2+ExactNorm+FT_BootClamp) adds 1.15x coupling vs unconstrained ML.",
            "items": [
                {"item": "Major ML architecture generations/pivots (DiffLogic/LUT -> HashFormerV1..V3 -> MoE -> Pure-Dense)", "N": 4, "unit": "arch pivots", "r": (0.75, 1.25, 2.25), "in_B1_N": 1},
                {"item": "Hardware-aware & fault-tolerant training mechanisms (ExactNorm+ShiftRescale, FT_BootClamp, 5-pt ladder)", "N": 3, "unit": "mechanisms", "r": (0.40, 0.70, 1.20), "in_B1_N": 3},
                {"item": "Clean deduplicated real-memtrace corpora + 40-fold LOO (21 CPU + 19 GPU)", "N": 2, "unit": "corpora+LOO", "r": (0.50, 0.85, 1.50), "in_B1_N": 2},
                {"item": "Bit-exact E1 M=1024 HW coder & BIST-clamped round-trip eval (25.18 GB + 2.02M blocks)", "N": 1, "unit": "suite", "r": (0.40, 0.75, 1.30), "in_B1_N": 1},
                {"item": "External neural baseline benchmarks on exact CPU-21 binary corpus + held-out WL audit", "N": 1, "unit": "audit suite", "r": (0.25, 0.45, 0.80), "in_B1_N": 1},
            ],
        },
        {
            "wp": "WP-2",
            "name": "124-Cell Multi-V SPICE Rechar (103 Stock + 21 Custom) & High-Sigma BSIM4 MC",
            "C_wp": 1.35,
            "C_rationale": "7nm sub-Vt (0.70->0.34V) multi-corner BSIM4 physics & rare-event 4.8sigma importance sampling (1.35x vs nominal).",
            "items": [
                {"item": "Multi-V SPICE .lib char flow + collision-free Dual-VT MIXED_LVT_SLVT libs & per-VT 55/90C leakage scaling", "N": 1.5, "unit": "flows", "r": (1.00, 1.60, 2.50), "in_B1_N": 1.5},
                {"item": "Stock ASAP7 std cells (103) + custom GDS cells (21) characterized (amortized scripted rate)", "N": 124, "unit": "cells", "r": (0.015, 0.025, 0.040), "in_B1_N": 124},
                {"item": "BSIM4 Monte Carlo campaigns (2k + 144k IS + B2 + Rev-3 S9 8k SPICE clamps + 12-blk direct ngspice-42 4.8sigma Sync IS)", "N": 3, "unit": "MC campaigns", "r": (0.80, 1.40, 2.25), "in_B1_N": 2},
            ],
        },
        {
            "wp": "WP-3",
            "name": "Custom 6T -> 8T -> Compact v2 8T SRAM/ROM Compiler & 48-Corner Char",
            "C_wp": 1.30,
            "C_rationale": "Sub-Vt 0.50V read-stability / SNM physics + capacitive WL boost driver (1.30x vs nominal SRAM).",
            "items": [
                {"item": "Distinct custom bitcell topologies designed, laid out & BSIM4-verified (6T HD, 8T Pass 1, Compact v2 8T)", "N": 3, "unit": "bitcells", "r": (0.75, 1.35, 2.25), "in_B1_N": 1},
                {"item": "Parameterized SRAM/ROM/replica array compiler & macro instances (amortized across 39 compiled macros)", "N": 3, "unit": "array passes", "r": (0.45, 0.90, 1.55), "in_B1_N": 1.5},
            ],
        },
        {
            "wp": "WP-4",
            "name": "Macro Hardening, 587 Baked Macros & Rev-1->Rev-2->Rev-3 Physical MIXED_LVT_SLVT Layout/ECOs",
            "C_wp": 1.25,
            "C_rationale": "4L/5L hierarchy (1.60) x 7nm sub-Vt dual-VT (1.48) x custom/587-baked (1.20) x OpenROAD reuse (0.60) x open-source scope (0.78) ~ 1.25x.",
            "items": [
                {"item": "Unique macro/lane/bank/top P&R templates (Gen-1..BitPar, Rev-2+8T+ICGx4+PDN, Rev-3 repiped M=1024/bootclamp leaves, 10/10 MIXED_LVT_SLVT blocks: D5 1-lane, D3 2-lane, D2 1-PC 5L bank, U0 1-PC bank & SINGLE NC-1/U0-only 50.14M-equiv 32-PC top)", "N": 13, "unit": "unique templates", "r": (0.45, 0.75, 1.25), "in_B1_N": 7},
                {"item": "Sharded trained GPU-weight-baked macro compiler & QA (587 instances; amortized scripted rate)", "N": 587, "unit": "baked macros", "r": (0.0025, 0.0045, 0.0080), "in_B1_N": 587},
                {"item": "Substantial physical re-layout / PDN / antenna / ICGx4 / 0-LVT-DFF swapMaster ECO passes (20 passes across Rev-1->Rev-2 PDN->Rev-3 10/10 sealed)", "N": 20, "unit": "ECO passes", "r": (0.30, 0.55, 0.95), "in_B1_N": 4},
            ],
        },
        {
            "wp": "WP-5",
            "name": "Controller RTL/PnR (Rev-1->2->3 ECO11b), 177/177 SDF-GLS, 108/108 Strict-VT Power & Lossless Round-Trip",
            "C_wp": 1.25,
            "C_rationale": "4-state 3D-SPEF SDF-GLS across 10/10 Rev-3 hierarchy (50.14M-equiv top) + strict-VT power + timed lossless round-trip + Wilson 47% debug reality (1.25x).",
            "items": [
                {"item": "Full HBM3E controller RTL + PnR generations (Rev-1 Tri-Mode; Unified 512B Rev-2; Rev-3 Stage-K6 ECO11b 1.3375G/0.9283G MIXED_LVT_SLVT)", "N": 3, "unit": "controllers", "r": (1.20, 2.00, 3.20), "in_B1_N": 1},
                {"item": "Independent verification & power harnesses (32-PC, Rev-2 GLS+37-app VCD, check_rev3_signoff.py + 177/177 Rev-3 GLS, 108/108 --strict-vt power + 169 leaves, 36/36+15/15 timed lossless round-trip)", "N": 9, "unit": "signoff suites", "r": (0.60, 1.10, 1.85), "in_B1_N": 6.5},
                {"item": "Tracked post-route / RTL bug-debug & physical cliff closures (BUG-01..18, BUG-R2-01..09, R2-B06b, M5-M9 PDN, 1-fin LVT DFF cliff)", "N": 30, "unit": "bugs closed", "r": (0.06, 0.12, 0.22), "in_B1_N": 10},
            ],
        },
        {
            "wp": "WP-6",
            "name": "Computer Architecture Invention, 5-Hero Lock, 16GB HBM Capacity Cliff & Stage-K6 Verilator Co-Sim",
            "C_wp": 1.20,
            "C_rationale": "Dual-platform (64c CPU 16GB HBM+DDR5/CXL + GPU serving/training + CXL AIC) + cycle-accurate RTL Verilator ABI & BW-limiter co-design (1.20x).",
            "items": [
                {"item": "System memory architectures & specs (Regime-1/2, CPU 10-variant, GPU HBM, Rev-2, Right-Sized 5-Hero v5.0, Rev-3 Stage-K6 16GB HBM + Q4 64B/512B baseline)", "N": 5.5, "unit": "arch specs", "r": (0.75, 1.30, 2.10), "in_B1_N": 3.0},
                {"item": "Full-system simulator builds & patches (Ramulator2/O3+CXL, Accel-Sim SM90+NVBit, Stage 1-4 Verilator ABI)", "N": 3, "unit": "sim stacks", "r": (0.90, 1.65, 2.65), "in_B1_N": 2.5},
                {"item": "Major closed-loop campaigns (cache-line, Stage-4 zero-proxy, 1,888-run BW-limiter, 1,642-run Rev-3 Stage-K6 + 64c 16GB capacity cliff)", "N": 4, "unit": "major campaigns", "r": (0.45, 0.80, 1.30), "in_B1_N": 2.5},
            ],
        },
        {
            "wp": "WP-7",
            "name": "Cross-Layer Coordination, Rework Handoffs, Monograph, Dual Paper Outlines & GitHub/Audit Closure",
            "C_wp": 1.15,
            "C_rationale": "4-discipline cross-layer integration across 40 iterations & 10 reversals (Brooks coordination overhead 1.15x).",
            "items": [
                {"item": "Cross-layer design reviews & reversal handoffs across 4 stack levels (40 iterations / 10 reversals incl. Rev-2->Rev-3)", "N": 10, "unit": "major reviews", "r": (0.25, 0.50, 0.90), "in_B1_N": 2},
                {"item": "Monograph (LaTeX + HTML/SVG explorer), Rev-3 Arch+Circuits paper outlines/schematics, GitHub Pages & WEAKNESSES.md audit", "N": 1.6, "unit": "deliverables", "r": (2.50, 4.30, 7.20), "in_B1_N": 1.3},
            ],
        },
        {
            "wp": "WP-8",
            "name": "A7 Open-Source Dual-VT Physical & Formal Signoff (Rev-2 + Rev-3 16/16 LEC/LVS, Interior M5-M9 PDN, repair_antennas)",
            "C_wp": 0.90,
            "C_rationale": "Open-source tool scope discount (0.90x vs commercial Calibre/PrimeTime/RedHawk; closes 16/16 Dual-VT LEC/LVS, interior PDN & chip-wide antenna repair; DFT omitted).",
            "items": [
                {"item": "Open-source signoff pillars across Rev-2 & Rev-3 16-block matrix (16/16 Dual-VT LEC, 16/16 KLayout Dual-VT LVS, 5-corner Dual-VT OpenSTA, interior M5-M9 PDN <5% IR, chip-wide repair_antennas)", "N": 10, "unit": "signoff pillars", "r": (0.55, 0.95, 1.55), "in_B1_N": 7.5},
            ],
        },
    ]

    wp_results = []
    for w in wps:
        o_b0 = sum(it["N"] * it["r"][0] for it in w["items"]) * w["C_wp"]
        m_b0 = sum(it["N"] * it["r"][1] for it in w["items"]) * w["C_wp"]
        p_b0 = sum(it["N"] * it["r"][2] for it in w["items"]) * w["C_wp"]
        pert_b0 = (o_b0 + 4 * m_b0 + p_b0) / 6.0
        sig_b0 = (p_b0 - o_b0) / 6.0

        o_b1 = sum(it["in_B1_N"] * it["r"][0] for it in w["items"]) * w["C_wp"]
        m_b1 = sum(it["in_B1_N"] * it["r"][1] for it in w["items"]) * w["C_wp"]
        p_b1 = sum(it["in_B1_N"] * it["r"][2] for it in w["items"]) * w["C_wp"]
        pert_b1 = (o_b1 + 4 * m_b1 + p_b1) / 6.0
        sig_b1 = (p_b1 - o_b1) / 6.0

        wp_results.append({
            "wp": w["wp"],
            "name": w["name"],
            "C_wp": w["C_wp"],
            "C_rationale": w["C_rationale"],
            "items": w["items"],
            "B0": {"O": round(o_b0, 2), "M": round(m_b0, 2), "P": round(p_b0, 2), "PERT": round(pert_b0, 2), "sigma": round(sig_b0, 2)},
            "B1": {"O": round(o_b1, 2), "M": round(m_b1, 2), "P": round(p_b1, 2), "PERT": round(pert_b1, 2), "sigma": round(sig_b1, 2)},
        })
    return wp_results


def critical_path_calendar(E_tot_pw, T_serial_wk, N_team, c_comm):
    """
    Model 3: Amdahl / Brooks Critical-Path Calendar Formula:
      eta(N) = 1 / (1 + c_comm * (N - 1))
      T_cal = T_serial + max(0, E_tot - 1.5 * T_serial) / (N_team * eta(N))
    """
    eta = 1.0 / (1.0 + c_comm * (N_team - 1))
    e_par = max(0.0, E_tot_pw - 1.5 * T_serial_wk)
    t_cal = T_serial_wk + e_par / (N_team * eta)
    return round(t_cal, 2), round(eta, 3)


def main():
    fits = run_empirical_fits()
    wps = build_parametric_unit_rate_model()

    def agg(key):
        O = sum(w[key]["O"] for w in wps)
        M = sum(w[key]["M"] for w in wps)
        P = sum(w[key]["P"] for w in wps)
        PERT = sum(w[key]["PERT"] for w in wps)
        sig_indep = math.sqrt(sum(w[key]["sigma"] ** 2 for w in wps))
        return {
            "correlated_low_O_pw": round(O, 1),
            "mode_M_pw": round(M, 1),
            "PERT_expected_pw": round(PERT, 1),
            "correlated_high_P_pw": round(P, 1),
            "PERT_sigma_indep_pw": round(sig_indep, 2),
            "PERT_95pct_indep_pw": [round(PERT - 2 * sig_indep, 1), round(PERT + 2 * sig_indep, 1)],
        }

    tot_b0 = agg("B0")
    tot_b1 = agg("B1")

    pd_b0_pw = wps[3]["B0"]["PERT"] + wps[7]["B0"]["PERT"]  # WP-4 + WP-8
    pd_b1_pw = wps[3]["B1"]["PERT"] + wps[7]["B1"]["PERT"]
    hw_b0_pw = sum(wps[i]["B0"]["PERT"] for i in (1, 2, 3, 4, 7))  # WP-2..5 + WP-8
    hw_b1_pw = sum(wps[i]["B1"]["PERT"] for i in (1, 2, 3, 4, 7))

    N_team = 5.5
    cal_b0_low, eta_lo = critical_path_calendar(tot_b0["correlated_low_O_pw"], 10.5, N_team, 0.05)
    cal_b0_pert, eta_ba = critical_path_calendar(tot_b0["PERT_expected_pw"], 15.0, N_team, 0.07)
    cal_b0_high, eta_hi = critical_path_calendar(tot_b0["correlated_high_P_pw"], 21.0, N_team, 0.10)

    cal_b1_low, _ = critical_path_calendar(tot_b1["correlated_low_O_pw"], 4.5, N_team, 0.05)
    cal_b1_pert, _ = critical_path_calendar(tot_b1["PERT_expected_pw"], 6.5, N_team, 0.07)
    cal_b1_high, _ = critical_path_calendar(tot_b1["correlated_high_P_pw"], 9.5, N_team, 0.10)

    # Wilson verification share check on hardware WPs (WP-5 verif/GLS ~65% + WP-8 A7 + MC ~35% of WP-2)
    verif_est_pw = 0.65 * wps[4]["B0"]["PERT"] + wps[7]["B0"]["PERT"] + 0.35 * wps[1]["B0"]["PERT"]
    verif_share_pct = round(100.0 * verif_est_pw / hw_b0_pw, 1)

    with open("/home/matt/compression/design_process_exhibit/data/timing_and_interaction_metrics.json") as f:
        timing = json.load(f)
    obs_days = timing["elapsed_days"]
    h_lo = timing["matt_active_human_hours_sensitivity"]["agy_plus_claude"]["gap_5m"]["pad_2m"]
    h_ba = timing["matt_active_human_hours_sensitivity"]["agy_plus_claude"]["gap_15m"]["pad_2m"]
    h_hi = timing["matt_active_human_hours_sensitivity"]["agy_plus_claude"]["gap_30m"]["pad_5m"]
    w_lo = timing["parallel_worker_hours_sensitivity"]["step_gap_3m"]["combined_worker_hours"]
    w_ba = timing["parallel_worker_hours_sensitivity"]["step_gap_10m"]["combined_worker_hours"]
    w_hi = timing["parallel_worker_hours_sensitivity"]["step_gap_15m"]["combined_worker_hours"]
    act_lo, act_ba, act_hi = h_lo + w_lo, h_ba + w_ba, h_hi + w_hi

    # --- External-Literature-Anchored Totals (combining published HW fits with non-HW WPs) ---
    non_hw_b0_pw = sum(w["B0"]["PERT"] for w in wps if w["wp"] in ("WP-1", "WP-6", "WP-7"))
    non_hw_b1_pw = sum(w["B1"]["PERT"] for w in wps if w["wp"] in ("WP-1", "WP-6", "WP-7"))
    non_pd_b0_pw = sum(w["B0"]["PERT"] for w in wps if w["wp"] not in ("WP-4", "WP-8"))
    non_pd_b1_pw = sum(w["B1"]["PERT"] for w in wps if w["wp"] not in ("WP-4", "WP-8"))

    ext_hw_b0 = fits["full_hw_fit"]["our_project_hw_prediction"]["B0_path_matched"]
    ext_hw_b1 = fits["full_hw_fit"]["our_project_hw_prediction"]["B1_linear"]
    ext_pd_b0 = fits["pd_fit"]["our_project_pd_prediction"]["B0_path_matched"]
    ext_pd_b1 = fits["pd_fit"]["our_project_pd_prediction"]["B1_linear"]

    # 1. External HW-Only (strict lower-bound scope vs our full-stack measured hours)
    cal_exthw_only_b0, _ = critical_path_calendar(ext_hw_b0["pred_pw"], 11.5, N_team, 0.07)
    cal_exthw_only_b1, _ = critical_path_calendar(ext_hw_b1["pred_pw"], 5.0, N_team, 0.07)

    # 2. External Full-HW Fit (WP-2..5+8) + Non-HW PERT (WP-1,6,7)
    ext_full_b0_pw = round(ext_hw_b0["pred_pw"] + non_hw_b0_pw, 1)
    ext_full_b1_pw = round(ext_hw_b1["pred_pw"] + non_hw_b1_pw, 1)
    cal_ext_full_b0, _ = critical_path_calendar(ext_full_b0_pw, 15.0, N_team, 0.07)
    cal_ext_full_b1, _ = critical_path_calendar(ext_full_b1_pw, 6.5, N_team, 0.07)

    # 3. External Hammer PD Fit (WP-4+8) + Remaining PERT (WP-1,2,3,5,6,7)
    ext_pd_full_b0_pw = round(ext_pd_b0["pred_pw"] + non_pd_b0_pw, 1)
    ext_pd_full_b1_pw = round(ext_pd_b1["pred_pw"] + non_pd_b1_pw, 1)
    cal_ext_pd_b0, _ = critical_path_calendar(ext_pd_full_b0_pw, 15.0, N_team, 0.07)
    cal_ext_pd_b1, _ = critical_path_calendar(ext_pd_full_b1_pw, 6.5, N_team, 0.07)

    external_anchored = {
        "framing_note": (
            "Primary external literature anchor (Hammer DAC'22, EPOCHS-1, Piton, Celerity) paired with "
            "our conservative bottom-up parametric PERT model. Bottom-up PERT sits 33-54% below external "
            "HW fits because our open-source prototype stops short of full commercial tapeout verification "
            "(34.4% verif share vs Wilson 53-57%, dft_required=False, and 32-PC chip top closed for NC-1/U0 only)."
        ),
        "External_HW_Only_Strict_Scope_LowerBound": {
            "scope": "Hardware WPs ONLY (WP-2..5+8) from Fit B OLS, excluding ML (WP-1), full-sys arch (WP-6), and monograph (WP-7); compared against FULL-project measured hours (conservative scope asymmetry).",
            "B0_pw": ext_hw_b0["pred_pw"],
            "B0_1sigma_pw": ext_hw_b0["band_1sigma_pw"],
            "B0_cal_wks": cal_exthw_only_b0,
            "B0_human_hr_mult": round((ext_hw_b0["pred_pw"] * 40.0) / h_ba, 1),
            "B0_wall_clock_mult": round((cal_exthw_only_b0 * 7.0) / obs_days, 1),
            "B0_active_hr_mult": round((ext_hw_b0["pred_pw"] * 40.0) / act_ba, 1),
            "B1_pw": ext_hw_b1["pred_pw"],
            "B1_1sigma_pw": ext_hw_b1["band_1sigma_pw"],
            "B1_cal_wks": cal_exthw_only_b1,
            "B1_human_hr_mult": round((ext_hw_b1["pred_pw"] * 40.0) / h_ba, 1),
            "B1_wall_clock_mult": round((cal_exthw_only_b1 * 7.0) / obs_days, 1),
            "B1_active_hr_mult": round((ext_hw_b1["pred_pw"] * 40.0) / act_ba, 1),
        },
        "External_PD_Anchored_Full_Stack": {
            "scope": "External Hammer+Piton PD Fit A for WP-4+8 + Conservative Bottom-Up PERT for WP-1,2,3,5,6,7.",
            "B0_pw": ext_pd_full_b0_pw,
            "B0_cal_wks": cal_ext_pd_b0,
            "B0_human_hr_mult": round((ext_pd_full_b0_pw * 40.0) / h_ba, 1),
            "B0_wall_clock_mult": round((cal_ext_pd_b0 * 7.0) / obs_days, 1),
            "B0_active_hr_mult": round((ext_pd_full_b0_pw * 40.0) / act_ba, 1),
            "B1_pw": ext_pd_full_b1_pw,
            "B1_cal_wks": cal_ext_pd_b1,
            "B1_human_hr_mult": round((ext_pd_full_b1_pw * 40.0) / h_ba, 1),
            "B1_wall_clock_mult": round((cal_ext_pd_b1 * 7.0) / obs_days, 1),
            "B1_active_hr_mult": round((ext_pd_full_b1_pw * 40.0) / act_ba, 1),
        },
        "External_Full_HW_Anchored_Full_Stack": {
            "scope": f"External Pre-Si HW Fit B for WP-2..5+8 + Conservative Bottom-Up PERT for non-HW WP-1,6,7 ({round(non_hw_b0_pw, 1)} pw B0 / {round(non_hw_b1_pw, 1)} pw B1).",
            "non_hw_PERT_B0_pw": round(non_hw_b0_pw, 1),
            "non_hw_PERT_B1_pw": round(non_hw_b1_pw, 1),
            "B0_pw": ext_full_b0_pw,
            "B0_cal_wks": cal_ext_full_b0,
            "B0_human_hr_mult": round((ext_full_b0_pw * 40.0) / h_ba, 1),
            "B0_wall_clock_mult": round((cal_ext_full_b0 * 7.0) / obs_days, 1),
            "B0_active_hr_mult": round((ext_full_b0_pw * 40.0) / act_ba, 1),
            "B1_pw": ext_full_b1_pw,
            "B1_cal_wks": cal_ext_full_b1,
            "B1_human_hr_mult": round((ext_full_b1_pw * 40.0) / h_ba, 1),
            "B1_wall_clock_mult": round((cal_ext_full_b1 * 7.0) / obs_days, 1),
            "B1_active_hr_mult": round((ext_full_b1_pw * 40.0) / act_ba, 1),
        },
    }

    out = {
        "empirical_literature_fits": fits,
        "external_anchored_estimates": external_anchored,
        "parametric_work_packages": wps,
        "PERT_totals": {"B0_path_matched": tot_b0, "B1_oracle_spec_linear": tot_b1},
        "external_fit_cross_check": {
            "PD_WP4_plus_WP8": {
                "bottom_up_B0_PERT_pw": round(pd_b0_pw, 1),
                "external_Hammer_fit_B0_pw": fits["pd_fit"]["our_project_pd_prediction"]["B0_path_matched"]["pred_pw"],
                "external_Hammer_fit_B0_1sigma_pw": fits["pd_fit"]["our_project_pd_prediction"]["B0_path_matched"]["band_1sigma_pw"],
                "bottom_up_B1_PERT_pw": round(pd_b1_pw, 1),
                "external_Hammer_fit_B1_pw": fits["pd_fit"]["our_project_pd_prediction"]["B1_linear"]["pred_pw"],
                "external_Hammer_fit_B1_1sigma_pw": fits["pd_fit"]["our_project_pd_prediction"]["B1_linear"]["band_1sigma_pw"],
            },
            "Full_Hardware_WP2_to_WP5_plus_WP8": {
                "bottom_up_B0_PERT_pw": round(hw_b0_pw, 1),
                "external_SoC_fit_B0_pw": fits["full_hw_fit"]["our_project_hw_prediction"]["B0_path_matched"]["pred_pw"],
                "external_SoC_fit_B0_1sigma_pw": fits["full_hw_fit"]["our_project_hw_prediction"]["B0_path_matched"]["band_1sigma_pw"],
                "bottom_up_B1_PERT_pw": round(hw_b1_pw, 1),
                "external_SoC_fit_B1_pw": fits["full_hw_fit"]["our_project_hw_prediction"]["B1_linear"]["pred_pw"],
                "external_SoC_fit_B1_1sigma_pw": fits["full_hw_fit"]["our_project_hw_prediction"]["B1_linear"]["band_1sigma_pw"],
            },
            "Wilson_verification_share_check": {
                "our_hw_verif_signoff_share_pct": verif_share_pct,
                "wilson_industry_benchmark_pct": "53-57% (56% in 2020; 47% debug share in 2024)",
                "interpretation": f"Our verification/signoff share ({verif_share_pct}% of HW WPs) is below commercial industry's 53-57%, quantitatively reflecting our explicit caveat that open-source prototype signoff omits commercial foundry checks (DFT/ATPG, dynamic IR/EM/SI) and closes full 32-PC chip top for NC-1/U0 only.",
            },
        },
        "critical_path_calendar_model": {
            "formula": "T_cal = T_serial + max(0, E_tot - 1.5*T_serial) / (N_team * eta),  eta = 1 / (1 + c_comm*(N_team - 1))",
            "N_team": N_team,
            "c_comm": {"low": 0.05, "base": 0.07, "high": 0.10},
            "eta": {"low_friction": eta_lo, "base": eta_ba, "high_friction": eta_hi},
            "T_serial_wk": {"B0": [10.5, 15.0, 21.0], "B1": [4.5, 6.5, 9.5]},
            "B0_calendar_weeks": {"low": cal_b0_low, "PERT_base": cal_b0_pert, "high": cal_b0_high},
            "B1_calendar_weeks": {"low": cal_b1_low, "PERT_base": cal_b1_pert, "high": cal_b1_high},
        },
        "fitted_speedups_vs_observed": {
            "observed": {
                "elapsed_days": obs_days,
                "matt_active_h": {"tight": h_lo, "base": h_ba, "loose": h_hi},
                "combined_active_h": {"low": round(act_lo, 2), "base": round(act_ba, 2), "high": round(act_hi, 2)},
            },
            "B0_PERT": {
                "human_hr_mult": round((tot_b0["PERT_expected_pw"] * 40.0) / h_ba, 1),
                "human_hr_PERT_95pct_indep": [
                    round((tot_b0["PERT_95pct_indep_pw"][0] * 40.0) / h_ba, 1),
                    round((tot_b0["PERT_95pct_indep_pw"][1] * 40.0) / h_ba, 1),
                ],
                "human_hr_correlated_range": [
                    round((tot_b0["correlated_low_O_pw"] * 40.0) / h_ba, 1),
                    round((tot_b0["correlated_high_P_pw"] * 40.0) / h_ba, 1),
                ],
                "human_hr_joint_envelope": [
                    round((tot_b0["correlated_low_O_pw"] * 40.0) / h_hi, 1),
                    round((tot_b0["correlated_high_P_pw"] * 40.0) / h_lo, 1),
                ],
                "wall_clock_mult": round((cal_b0_pert * 7.0) / obs_days, 1),
                "wall_clock_range": [round((cal_b0_low * 7.0) / obs_days, 1), round((cal_b0_high * 7.0) / obs_days, 1)],
                "active_hr_mult": round((tot_b0["PERT_expected_pw"] * 40.0) / act_ba, 1),
                "active_hr_correlated_range": [
                    round((tot_b0["correlated_low_O_pw"] * 40.0) / act_ba, 1),
                    round((tot_b0["correlated_high_P_pw"] * 40.0) / act_ba, 1),
                ],
            },
            "B1_PERT": {
                "human_hr_mult": round((tot_b1["PERT_expected_pw"] * 40.0) / h_ba, 1),
                "human_hr_PERT_95pct_indep": [
                    round((tot_b1["PERT_95pct_indep_pw"][0] * 40.0) / h_ba, 1),
                    round((tot_b1["PERT_95pct_indep_pw"][1] * 40.0) / h_ba, 1),
                ],
                "human_hr_correlated_range": [
                    round((tot_b1["correlated_low_O_pw"] * 40.0) / h_ba, 1),
                    round((tot_b1["correlated_high_P_pw"] * 40.0) / h_ba, 1),
                ],
                "human_hr_joint_envelope": [
                    round((tot_b1["correlated_low_O_pw"] * 40.0) / h_hi, 1),
                    round((tot_b1["correlated_high_P_pw"] * 40.0) / h_lo, 1),
                ],
                "wall_clock_mult": round((cal_b1_pert * 7.0) / obs_days, 1),
                "wall_clock_range": [round((cal_b1_low * 7.0) / obs_days, 1), round((cal_b1_high * 7.0) / obs_days, 1)],
                "active_hr_mult": round((tot_b1["PERT_expected_pw"] * 40.0) / act_ba, 1),
                "active_hr_correlated_range": [
                    round((tot_b1["correlated_low_O_pw"] * 40.0) / act_ba, 1),
                    round((tot_b1["correlated_high_P_pw"] * 40.0) / act_ba, 1),
                ],
            },
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print("=== TWO-AXIS COMPLEXITY OLS FITS TO PUBLISHED TAPEOUT DATA ===")
    print(f"Fit A (Hammer + Piton PD, n={fits['pd_fit']['n_points']}): {fits['pd_fit']['formula']} | R^2_log={fits['pd_fit']['r_squared_log']} | RMSE_log={fits['pd_fit']['rmse_log']}")
    print(f"Fit A' (Hammer Direct-Only, n={fits['pd_fit_hammer_direct_only']['n_points']}): {fits['pd_fit_hammer_direct_only']['formula']} | R^2_log={fits['pd_fit_hammer_direct_only']['r_squared_log']} | Our B0={fits['pd_fit_hammer_direct_only']['our_project_pd_prediction']['B0_path_matched_pw']} pw, B1={fits['pd_fit_hammer_direct_only']['our_project_pd_prediction']['B1_linear_pw']} pw")
    for b in fits["pd_fit"]["benchmarks"]:
        print(f"  {b['name']:32s} | B={b['breadth_f']:.2f} Dv={b['D_vert']:.2f} I={b['I_comp']:.3f} | actual={b['pm']:5.1f} pm | pred={b['pred_pm']:5.2f} pm ({b['resid_pct']:+5.1f}%)")
    print(f"Fit B (Full Pre-Si SoC, n={fits['full_hw_fit']['n_points']}): {fits['full_hw_fit']['formula']} | R^2_log={fits['full_hw_fit']['r_squared_log']} | RMSE_log={fits['full_hw_fit']['rmse_log']}")
    for b in fits["full_hw_fit"]["benchmarks"]:
        print(f"  {b['name']:32s} | B={b['breadth_f']:.2f} Dv={b['D_vert']:.2f} I={b['I_comp']:.3f} | actual={b['pm']:5.1f} pm | pred={b['pred_pm']:5.2f} pm ({b['resid_pct']:+5.1f}%)")

    print("\n=== CONVERGENCE CHECK: BOTTOM-UP PERT vs EXTERNAL PUBLISHED OLS FIT ===")
    xc = out["external_fit_cross_check"]
    print(f"  PD (WP-4+WP-8) B0: Bottom-Up PERT = {xc['PD_WP4_plus_WP8']['bottom_up_B0_PERT_pw']} pw  vs  Hammer OLS Fit = {xc['PD_WP4_plus_WP8']['external_Hammer_fit_B0_pw']} pw (1-sigma: {xc['PD_WP4_plus_WP8']['external_Hammer_fit_B0_1sigma_pw']})")
    print(f"  PD (WP-4+WP-8) B1: Bottom-Up PERT = {xc['PD_WP4_plus_WP8']['bottom_up_B1_PERT_pw']} pw  vs  Hammer OLS Fit = {xc['PD_WP4_plus_WP8']['external_Hammer_fit_B1_pw']} pw (1-sigma: {xc['PD_WP4_plus_WP8']['external_Hammer_fit_B1_1sigma_pw']})")
    print(f"  Full HW (WP-2..5+8) B0: Bottom-Up PERT = {xc['Full_Hardware_WP2_to_WP5_plus_WP8']['bottom_up_B0_PERT_pw']} pw  vs  SoC OLS Fit = {xc['Full_Hardware_WP2_to_WP5_plus_WP8']['external_SoC_fit_B0_pw']} pw (1-sigma: {xc['Full_Hardware_WP2_to_WP5_plus_WP8']['external_SoC_fit_B0_1sigma_pw']})")
    print(f"  Full HW (WP-2..5+8) B1: Bottom-Up PERT = {xc['Full_Hardware_WP2_to_WP5_plus_WP8']['bottom_up_B1_PERT_pw']} pw  vs  SoC OLS Fit = {xc['Full_Hardware_WP2_to_WP5_plus_WP8']['external_SoC_fit_B1_pw']} pw (1-sigma: {xc['Full_Hardware_WP2_to_WP5_plus_WP8']['external_SoC_fit_B1_1sigma_pw']})")
    print(f"  Verification/Signoff share of HW: {verif_share_pct}% (Wilson industry: 53-57%)")

    print("\n=== EXTERNAL-LITERATURE-ANCHORED ESTIMATES (PRIMARY EXTERNAL REFERENCE) ===")
    ea = out["external_anchored_estimates"]
    for k in ("External_HW_Only_Strict_Scope_LowerBound", "External_PD_Anchored_Full_Stack", "External_Full_HW_Anchored_Full_Stack"):
        d = ea[k]
        print(f"  {k}:")
        print(f"    B0: {d['B0_pw']} pw | {d['B0_cal_wks']} wks | Human-Hr {d['B0_human_hr_mult']}x | Wall {d['B0_wall_clock_mult']}x | Active {d['B0_active_hr_mult']}x")
        print(f"    B1: {d['B1_pw']} pw | {d['B1_cal_wks']} wks | Human-Hr {d['B1_human_hr_mult']}x | Wall {d['B1_wall_clock_mult']}x | Active {d['B1_active_hr_mult']}x")

    print("\n=== PARAMETRIC PERT TOTALS & CRITICAL-PATH CALENDAR SPEEDUPS (CONSERVATIVE BOTTOM-UP) ===")
    print(f"  B0 PERT: {tot_b0['PERT_expected_pw']} pw (indep ±2σ: {tot_b0['PERT_95pct_indep_pw']}; corr O..P: [{tot_b0['correlated_low_O_pw']}, {tot_b0['correlated_high_P_pw']}])")
    print(f"  B1 PERT: {tot_b1['PERT_expected_pw']} pw (indep ±2σ: {tot_b1['PERT_95pct_indep_pw']}; corr O..P: [{tot_b1['correlated_low_O_pw']}, {tot_b1['correlated_high_P_pw']}])")
    print(f"  B0 Calendar (N=5.5, eta={eta_ba}): {cal_b0_low} / {cal_b0_pert} / {cal_b0_high} wks -> Wall: {out['fitted_speedups_vs_observed']['B0_PERT']['wall_clock_mult']}x {out['fitted_speedups_vs_observed']['B0_PERT']['wall_clock_range']}")
    print(f"  B1 Calendar (N=5.5, eta={eta_ba}): {cal_b1_low} / {cal_b1_pert} / {cal_b1_high} wks -> Wall: {out['fitted_speedups_vs_observed']['B1_PERT']['wall_clock_mult']}x {out['fitted_speedups_vs_observed']['B1_PERT']['wall_clock_range']}")
    print(f"  B0 Human-Hr: {out['fitted_speedups_vs_observed']['B0_PERT']['human_hr_mult']}x (indep 95%: {out['fitted_speedups_vs_observed']['B0_PERT']['human_hr_PERT_95pct_indep']}; corr: {out['fitted_speedups_vs_observed']['B0_PERT']['human_hr_correlated_range']}; joint: {out['fitted_speedups_vs_observed']['B0_PERT']['human_hr_joint_envelope']}) | Active-Hr: {out['fitted_speedups_vs_observed']['B0_PERT']['active_hr_mult']}x")
    print(f"  B1 Human-Hr: {out['fitted_speedups_vs_observed']['B1_PERT']['human_hr_mult']}x (indep 95%: {out['fitted_speedups_vs_observed']['B1_PERT']['human_hr_PERT_95pct_indep']}; corr: {out['fitted_speedups_vs_observed']['B1_PERT']['human_hr_correlated_range']}; joint: {out['fitted_speedups_vs_observed']['B1_PERT']['human_hr_joint_envelope']}) | Active-Hr: {out['fitted_speedups_vs_observed']['B1_PERT']['active_hr_mult']}x")


if __name__ == "__main__":
    main()
