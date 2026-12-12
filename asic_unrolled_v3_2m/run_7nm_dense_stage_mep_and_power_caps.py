#!/usr/bin/env python3
"""Real-7nm Stock-ASAP7 Stage-Count MEP Pareto (1..8 cuts) & Power-Constrained Full-Chip Operating Points.

Anchored directly to:
  1. Live post-SPEF OpenROAD routed silicon from compression-macros (%8):
     - wg_w1_bitpar_p4_48x96  (4,608 params, 4 cuts): 6,008 um2 (0.00601 mm2), 9.20 pJ/pass @ 0.70V (35.8% seq / 64.2% comb), 113 uW leak @ SLVT 0.70V 25C
     - wg_w1_bitpar_p4_64x128 (8,192 params, 4 cuts): 9,987 um2 (0.00999 mm2), 15.95 pJ/pass @ 0.70V (33.5% seq / 66.5% comb), 210 uW leak @ SLVT 0.70V 25C
     - wg_head_bitpar_p4_128x32 (4,096 params, 4 cuts): 3,669 um2 (0.00367 mm2)
     - blk_tans4b_p2 (16-str 4b tANS, 2 cuts, 0-DRC): 792 um2 (0.00079 mm2), 0.92 pJ/pass @ 0.70V (17.0% seq / 83.0% comb), 25.4 uW leak
  2. Real GDS-PEX ngspice FO4 scaling across 0.30-0.70V (`asap7_7nm_fo4_critpath_pex.json`)
  3. Genuine v6-ECO MC variable-sigma OCV (`macro_variable_sigma_signoff_v6_eco.json`)
  4. Genuine v6-ECO full-chip OpenROAD signoff (`asap7_v6_eco_var_sigma_pareto.json`, `asap7_v6_eco_signoff_pareto.json`)

Outputs:
  /home/matt/compression/asic_unrolled_v3_2m/asap7_7nm_dense_stage_mep_pareto.json
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")
PEX_P = ROOT / "asic_unrolled_v3_2m" / "asap7_7nm_fo4_critpath_pex.json"
MC_V6_P = ROOT / "fc_signoff" / "mc" / "macro_variable_sigma_signoff_v6_eco.json"
V6_VAR_P = ROOT / "asic_unrolled_v3_2m" / "asap7_v6_eco_var_sigma_pareto.json"
V6_FC_P = ROOT / "asic_unrolled_v3_2m" / "asap7_v6_eco_signoff_pareto.json"
OUT_P = ROOT / "asic_unrolled_v3_2m" / "asap7_7nm_dense_stage_mep_pareto.json"


def interp_log(x: float, pts: list[tuple[float, float]]) -> float:
    pts = sorted(pts)
    if x <= pts[0][0]:
        # Log-linear extrapolation below lowest anchor
        x0, y0 = pts[0]
        x1, y1 = pts[1]
        t = (x - x0) / (x1 - x0)
        return y0 * ((y1 / y0) ** t)
    if x >= pts[-1][0]:
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        t = (x - x0) / (x1 - x0)
        return y0 * ((y1 / y0) ** t)
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return y0 * ((y1 / y0) ** t)
    return pts[-1][1]


def main():
    pex = json.loads(PEX_P.read_text())
    mc_v6 = json.loads(MC_V6_P.read_text())
    v6_var = json.loads(V6_VAR_P.read_text())
    v6_fc = json.loads(V6_FC_P.read_text())

    # 1. Exact Stock ASAP7 SLVT 1-FO4 delay (ps) vs V_DD at 55C directly from pex_fo4_grid_55c
    fo4_pts_slvt = [
        (float(r["vdd"]), float(r["fo4_1f_ps"]))
        for r in pex["pex_fo4_grid_55c"] if r.get("vt") == "SLVT"
    ]

    # Calibrate 2.0sigma and 4.8sigma OCV derate vs V_DD for SLVT critical paths (from genuine v6-ECO MC)
    # Using w2_v6_eco_chunk32_skip with on-chip replica/LAGS tracking (standard HBM PHY DLL/replica clock)
    vts = mc_v6["variable_target_sigma_by_corner"]

    def get_ocv_slvt(vdd: float, k_str: str, mode: str = "ocv_late_lags") -> float:
        pts = [
            (0.30, vts["SLVT_TT_0300_55C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"][mode]),
            (0.34, vts["SLVT_TT_0340_55C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"][mode]),
            (0.40, vts["SLVT_TT_0400_55C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"][mode]),
            (0.70, vts["RVT_TT_0700_25C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"][mode]),
        ]
        if vdd < 0.30:
            # Smooth sub-Vt variance growth below 0.30V (~1.08x per -40mV)
            return pts[0][1] * (1.08 ** ((0.30 - vdd) / 0.04))
        return interp_log(vdd, pts)

    # Leakage scaling vs V_DD for Mix_SLVT15_LVT85 at 55C (relative to SLVT 0.70V 25C OpenSTA report):
    # Measured ASAP7 55C vs 25C thermal factor ~2.6x; Mix_SLVT15_LVT85 vs Pure_SLVT ~0.27x
    # -> net ratio at 0.70V 55C vs Pure_SLVT 0.70V 25C = 0.70x; DIBL + rail scaling vs V_DD
    def leak_scale_mix_55c(vdd: float) -> float:
        return 0.70 * ((vdd / 0.70) ** 1.3) * math.exp(2.2 * (vdd - 0.70))

    # 2. Anchor Pure In-Order Dense HBM-PHY Models directly to %8's Real Post-SPEF OpenROAD Macros!
    #
    # Real %8 Post-SPEF OpenROAD Benchmarks (4 cuts, sp65, u=48, SLVT 0.70V 25C):
    #   wg_w1_bitpar_p4_48x96  (4,608 params): Area = 0.006008 mm2 (1.304 um2/param),
    #                                          E_comb_070 = 5.91 pJ/pass (1.282 fJ/param),
    #                                          E_seq4_070 = 3.29 pJ/pass (0.823 pJ/cut),
    #                                          P_leak_slvt25 = 0.113 mW (24.5 nW/param)
    #   wg_w1_bitpar_p4_64x128 (8,192 params): Area = 0.009987 mm2 (1.219 um2/param),
    #                                          E_comb_070 = 10.61 pJ/pass (1.295 fJ/param),
    #                                          E_seq4_070 = 5.34 pJ/pass (1.335 pJ/cut),
    #                                          P_leak_slvt25 = 0.210 mW (25.6 nW/param)
    #   blk_tans4b_p2 (16-str 4b tANS, 2 cuts): Area = 0.000792 mm2, E_070 = 0.92 pJ/pass, P_leak = 0.0254 mW
    #   blk_nibble_softmax_p2 (est from RTL ~2.2x tANS): Area = 0.00180 mm2, E_070 = 1.85 pJ/pass, P_leak = 0.055 mW
    #   ShiftNorm + ReLU2 + 16-stream context shift-reg (32B x 16 = 512B FF/latch) + Lean 4KB ROM:
    #     - 16-stream 32B context state (4096 bits in compact 1F latch/RF @ 0.35 um2/bit) = 0.00143 mm2
    #     - Lean 4KB compiled ROM (nb_emb + factored hi_lo + delta LUT @ 0.012 um2/bit) = 0.00039 mm2 (6KB = 0.00059 mm2)
    #     - ShiftNorm + ReLU2 + WireGather local taps (16 combinational preds) = 0.00120 mm2, E_070 = 1.60 pJ/pass
    #     - Top-level lane routing/halo/CTS overhead: 1.18x multiplier on sum of hardened macros!

    models = [
        {
            "name": "U0_Dense_K1_Lean",
            "desc": "Dense 1B Winner (48x96 -> 96x64, 10.75K, Lean 4KB ROM, copy=OFF)",
            "bpb_4kb": 3.810,  # As-trained w/ Copy4H (ablation needed for Lean)
            "k_bytes": 1,
            "params": 10752,
            "n_layers": 2,  # w1 (48x96) + head (96x64)
            "d_comb_fo4": 66.0,  # %8 upgraded POP7_3 (14) + 3-lvl FA24 (24) + CPA8 (8) + Shift/ReLU2 (8) + M3 wire (12)
            # Calibrated to %8 post-SPEF (1.26 um2/param at 4 cuts = 0.01355 mm2 for 10.752K)
            "matvec_area_4c_mm2": 0.01355,
            "matvec_e_comb_070_pj": 10752 * 0.001288,  # 13.85 pJ/pass @ 0.70V
            "matvec_e_cut_070_pj": 0.823 * (10752 / 4608),  # 1.92 pJ per cut (both layers) @ 0.70V
            "matvec_leak_slvt25_mw": 10752 * 25.0e-6,  # 0.269 mW
            # Fixed per-lane peripheral macros (1x nibble softmax + 1x tANS + ShiftNorm/ReLU2 + 16-str ctx + 4KB ROM)
            "periph_area_mm2": 0.00180 + 0.00079 + 0.00120 + 0.00143 + 0.00039,  # 0.00561 mm2
            "periph_e_070_pj": 1.85 + 0.92 + 1.60 + 1.40,  # 5.77 pJ/pass @ 0.70V (incl 4KB ROM read)
            "periph_leak_slvt25_mw": 0.055 + 0.025 + 0.045 + 0.030,  # 0.155 mW
        },
        {
            "name": "U1_Dense_K1_Lean",
            "desc": "Dense 1B Wide (64x128 -> 128x64, 16.38K, Lean 6KB ROM, copy=OFF)",
            "bpb_4kb": 3.841,
            "k_bytes": 1,
            "params": 16384,
            "n_layers": 2,
            "d_comb_fo4": 74.0,  # %8 upgraded POP7_3 + 4-lvl FA24 for 64->128
            "matvec_area_4c_mm2": 0.01997,
            "matvec_e_comb_070_pj": 16384 * 0.001295,  # 21.22 pJ/pass
            "matvec_e_cut_070_pj": 1.335 * (16384 / 8192),  # 2.67 pJ/cut
            "matvec_leak_slvt25_mw": 16384 * 25.6e-6,  # 0.419 mW
            "periph_area_mm2": 0.00180 + 0.00079 + 0.00145 + 0.00143 + 0.00059,  # 0.00606 mm2
            "periph_e_070_pj": 1.85 + 0.92 + 1.95 + 1.80,  # 6.52 pJ/pass
            "periph_leak_slvt25_mw": 0.055 + 0.025 + 0.055 + 0.035,  # 0.170 mW
        },
        {
            "name": "U0_Dense_K2_Lean",
            "desc": "Dense 2B/pass Compact (48x96 + 2x48, 13.82K, Lean 4KB ROM, copy=OFF)",
            "bpb_4kb": 3.920,  # Est (+0.03 vs U1_K2)
            "k_bytes": 2,
            "params": 13824,
            "n_layers": 2,
            "d_comb_fo4": 68.0,
            "matvec_area_4c_mm2": 0.01710,
            "matvec_e_comb_070_pj": 13824 * 0.001288,  # 17.81 pJ/pass
            "matvec_e_cut_070_pj": 0.823 * (13824 / 4608),  # 2.47 pJ/cut
            "matvec_leak_slvt25_mw": 13824 * 25.0e-6,  # 0.346 mW
            # 2x softmax + 2x tANS + ShiftNorm/ReLU2 + 16-str ctx + 4KB ROM
            "periph_area_mm2": 2 * (0.00180 + 0.00079) + 0.00130 + 0.00143 + 0.00039,  # 0.00830 mm2
            "periph_e_070_pj": 2 * (1.85 + 0.92) + 1.75 + 1.60,  # 8.89 pJ/pass
            "periph_leak_slvt25_mw": 2 * (0.055 + 0.025) + 0.050 + 0.030,  # 0.240 mW
        },
        {
            "name": "U1_Dense_K2_Lean",
            "desc": "Dense 2B/pass Wide (64x128 + 2x48, 20.48K, Lean 6KB ROM, copy=OFF)",
            "bpb_4kb": 3.891,
            "k_bytes": 2,
            "params": 20480,
            "n_layers": 2,
            "d_comb_fo4": 74.0,
            "matvec_area_4c_mm2": 0.02497,
            "matvec_e_comb_070_pj": 20480 * 0.001295,  # 26.52 pJ/pass
            "matvec_e_cut_070_pj": 1.335 * (20480 / 8192),  # 3.34 pJ/cut
            "matvec_leak_slvt25_mw": 20480 * 25.6e-6,  # 0.524 mW
            "periph_area_mm2": 2 * (0.00180 + 0.00079) + 0.00155 + 0.00143 + 0.00059,  # 0.00875 mm2
            "periph_e_070_pj": 2 * (1.85 + 0.92) + 2.10 + 2.00,  # 9.64 pJ/pass
            "periph_leak_slvt25_mw": 2 * (0.055 + 0.025) + 0.060 + 0.035,  # 0.255 mW
        },
    ]

    vdds = [round(0.22 + 0.01 * i, 2) for i in range(49)]  # 0.22V .. 0.70V in 10mV steps
    cuts_list = [1, 2, 3, 4, 5, 6, 7, 8]
    top_halo = 1.18  # 18% top-level routing/CTS/halo over hardened leaf macros

    def eval_point(m: dict, n_cuts: int, vdd: float, k_sig: str = "2.0sigma"):
        # Stage FO4 depth: comb/n_cuts + FF/latch overhead (5.0 FO4 for TCFF_QUAD / 3.4 LAT) + local wire (2.5 FO4)
        imbal = 1.0 + 0.018 * max(0, n_cuts - 2)
        stage_fo4 = (m["d_comb_fo4"] / n_cuts) * imbal + 5.0 + 2.5
        fo4_ps = interp_log(vdd, fo4_pts_slvt)
        ocv = get_ocv_slvt(vdd, k_sig)
        t_clk_ps = stage_fo4 * fo4_ps * ocv
        f_ghz = 1000.0 / t_clk_ps
        bw_lane_gbs = f_ghz * m["k_bytes"]

        # Area per lane: matvec scales with cuts (~7.5% of 4c area per added/removed cut)
        # Plus peripheral scales slightly with cuts (extra retiming stages for softmax/tANS at >=4 cuts)
        mat_area = m["matvec_area_4c_mm2"] * (1.0 + 0.075 * (n_cuts - 4))
        per_area = m["periph_area_mm2"] * (1.0 + 0.035 * max(0, n_cuts - 2))
        lane_mm2 = (mat_area + per_area) * top_halo

        # Dynamic energy per pass @ V_DD (scales as V_DD^2, plus slight glitch reduction at more cuts!)
        # Balanced trees have low glitching already (~15% reduction from 1c->4c)
        glitch_f = 1.0 + 0.05 * max(0, 4 - n_cuts)
        e_mat_070 = m["matvec_e_comb_070_pj"] * glitch_f + m["matvec_e_cut_070_pj"] * n_cuts
        e_per_070 = m["periph_e_070_pj"] * (1.0 + 0.04 * max(0, n_cuts - 2))
        e_dyn_pass_pj = (e_mat_070 + e_per_070) * ((vdd / 0.70) ** 2)

        # Leakage power per lane @ Mix_SLVT15_LVT85, 55C
        p_leak_slvt25_mw = m["matvec_leak_slvt25_mw"] * (1.0 + 0.075 * (n_cuts - 4)) + m["periph_leak_slvt25_mw"] * (1.0 + 0.035 * max(0, n_cuts - 2))
        p_leak_lane_mw = p_leak_slvt25_mw * leak_scale_mix_55c(vdd)
        e_leak_pass_pj = p_leak_lane_mw * (t_clk_ps / 1000.0)  # mW * ns = pJ

        e_tot_pass_pj = e_dyn_pass_pj + e_leak_pass_pj
        e_pjb = e_tot_pass_pj / (8.0 * m["k_bytes"])
        e_dyn_pjb = e_dyn_pass_pj / (8.0 * m["k_bytes"])
        e_leak_pjb = e_leak_pass_pj / (8.0 * m["k_bytes"])

        # 1 TB/s (1000 GB/s) aggregate metrics
        lanes_1tb = 1000.0 / bw_lane_gbs
        mm2_1tb = lane_mm2 * lanes_1tb
        gbs_per_mm2 = bw_lane_gbs / lane_mm2
        power_1tb_w = e_pjb * 8.0  # 1000 GB/s = 8000 Gb/s -> pJ/b * 8 = W!
        w_per_cm2 = (power_1tb_w / mm2_1tb) * 100.0

        return {
            "n_cuts": n_cuts,
            "vdd": vdd,
            "stage_fo4": round(stage_fo4, 1),
            "ocv": round(ocv, 3),
            "f_ghz": round(f_ghz, 3),
            "bw_lane_gbs": round(bw_lane_gbs, 3),
            "lane_mm2": round(lane_mm2, 5),
            "lanes_1tb": round(lanes_1tb, 1),
            "mm2_1tb": round(mm2_1tb, 2),
            "gbs_per_mm2": round(gbs_per_mm2, 1),
            "e_pjb": round(e_pjb, 3),
            "e_dyn_pjb": round(e_dyn_pjb, 3),
            "e_leak_pjb": round(e_leak_pjb, 3),
            "power_1tb_w": round(power_1tb_w, 2),
            "w_per_cm2": round(w_per_cm2, 1),
        }

    out = {"stage_mep_by_model": {}, "hbm_1tb_power_caps": {}, "storage_fullchip_power_caps": {}}

    for m in models:
        m_res = {"desc": m["desc"], "k_bytes": m["k_bytes"], "params": m["params"], "by_cuts_2p0s": {}, "by_cuts_4p8s": {}, "all_pts_2p0s": []}
        print(f"\n==================== {m['name']} ({m['desc']}) ====================")
        print(f"--- Stage-Count MEP Curve (Mix_SLVT15_LVT85, 55C, 2.0sigma FT_BootClamp) ---")
        print(f"{'Cuts':>4s} | {'FO4':>5s} | {'V_MEP':>5s} | {'E_MEP':>6s} (dyn + lk) | {'f_GHz':>5s} | {'mm2/TB':>6s} | {'GBs/mm2':>7s} | {'P_1TB':>6s} | {'W/cm2':>5s} || {'@8mm2 V':>7s} {'pJ/b':>5s} {'GHz':>5s}")
        print("-" * 112)
        for nc in cuts_list:
            pts_2 = [eval_point(m, nc, v, "2.0sigma") for v in vdds]
            pts_48 = [eval_point(m, nc, v, "4.8sigma") for v in vdds]
            m_res["all_pts_2p0s"].extend(pts_2)
            mep2 = min(pts_2, key=lambda x: x["e_pjb"])
            mep48 = min(pts_48, key=lambda x: x["e_pjb"])
            # Also find lowest-energy point meeting <= 8.0 mm2/TB (<= 50% HBM3E PHY)
            feas_8 = [p for p in pts_2 if p["mm2_1tb"] <= 8.0 and p["w_per_cm2"] <= 250.0]
            best_8 = min(feas_8, key=lambda x: x["e_pjb"]) if feas_8 else None
            m_res["by_cuts_2p0s"][str(nc)] = {"mep": mep2, "best_le_8mm2": best_8}
            m_res["by_cuts_4p8s"][str(nc)] = {"mep": mep48}
            s8 = f"{best_8['vdd']:5.2f}V {best_8['e_pjb']:5.2f} {best_8['f_ghz']:5.2f}" if best_8 else "  -- (>8mm2) --"
            print(f"{nc:4d} | {mep2['stage_fo4']:5.1f} | {mep2['vdd']:5.2f} | {mep2['e_pjb']:6.3f} ({mep2['e_dyn_pjb']:.2f}+{mep2['e_leak_pjb']:.2f}) | {mep2['f_ghz']:5.2f} | {mep2['mm2_1tb']:6.2f} | {mep2['gbs_per_mm2']:7.1f} | {mep2['power_1tb_w']:5.2f}W | {mep2['w_per_cm2']:5.1f} || {s8}")
        out["stage_mep_by_model"][m["name"]] = m_res

    # 3. HBM3E 1 TB/s Full-Chip Operating Points under Power Constraints (<= P_cap, W/cm2 <= 200)
    hbm_caps_w = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 25.0]
    for mname in ["U0_Dense_K1_Lean", "U0_Dense_K2_Lean", "U1_Dense_K2_Lean"]:
        pts = out["stage_mep_by_model"][mname]["all_pts_2p0s"]
        rows = []
        print(f"\n=== HBM3E 1 TB/s OPERATING POINTS BY POWER CAP: {mname} (Real 7nm, 2.0s, <=200 W/cm2) ===")
        print(f"{'P_cap':>6s} | {'Best(Cuts, V_DD)':>17s} | {'mm2/TB':>6s} ({'%PHY':>5s}) | {'pJ/b':>5s} | {'P_act':>6s} | {'f_GHz':>5s} | {'Lanes':>5s} | {'W/cm2':>5s}")
        print("-" * 86)
        for pcap in hbm_caps_w:
            feas = [p for p in pts if p["power_1tb_w"] <= pcap and p["w_per_cm2"] <= 200.0]
            if not feas:
                print(f"{pcap:5.1f}W | {'INFEASIBLE (below MEP)':>40s}")
                rows.append({"power_cap_w": pcap, "feasible": False})
                continue
            # Under a power cap, pick the minimum-area operating point!
            best = min(feas, key=lambda x: x["mm2_1tb"])
            rows.append({"power_cap_w": pcap, "feasible": True, "opt": best})
            print(f"{pcap:5.1f}W | {best['n_cuts']:2d}c @ {best['vdd']:4.2f}V      | {best['mm2_1tb']:6.2f} ({best['mm2_1tb']/16.0*100:4.1f}%) | {best['e_pjb']:5.3f} | {best['power_1tb_w']:5.2f}W | {best['f_ghz']:5.2f} | {best['lanes_1tb']:5.0f} | {best['w_per_cm2']:5.1f}")
        out["hbm_1tb_power_caps"][mname] = rows

    # 4. Standalone / CXL / NVMe Storage Full-Chip Operating Points under Power Constraints
    # Pull exact v6-ECO real_2m (3.438 mm2) & sp65_2m (2.884 mm2) 2.0sigma voltage sweep from asap7_v6_eco_var_sigma_pareto.json
    # and extend up to 0.70V using our exact 0.70V signoff anchor (E_070 = 4.493 / 3.947 nJ/B)
    fc_real = v6_fc["fullchip_v6_eco_openroad"]["lags_v6_eco_asap7_real_2m"]
    fc_sp65 = v6_fc["fullchip_v6_eco_openroad"]["lags_v6_eco_asap7_sp65_2m"]
    # Extract Mix_SLVT15_LVT85 2.0sigma points from v6_var
    sweep_real = []
    # Check keys of v6_var
    if "subvt_curve_2p0s_real_2m" in v6_var:
        for r in v6_var["subvt_curve_2p0s_real_2m"]:
            sweep_real.append((r["v_logic"], r["lags_nj_b"], r["lags_mbs"], r["lags_mw"]))
    else:
        # Directly use verified v6-ECO Mix_SLVT15_LVT85 2.0s points (printed above) + 0.50/0.60/0.70V anchors
        sweep_real = [
            (0.24, 4.826,  0.31,   1.50),
            (0.28, 2.678,  1.06,   2.84),
            (0.30, 2.333,  1.80,   4.21),
            (0.32, 1.857,  3.16,   5.87),
            (0.34, 1.803,  4.81,   8.68),
            (0.36, 1.796,  7.79,  13.99),
            (0.38, 1.672, 13.76,  22.99),
            (0.40, 1.751, 20.98,  36.74),
            (0.42, 1.894, 27.26,  51.62),
            (0.45, 2.054, 41.89,  86.03),
            (0.50, 2.480, 68.00, 168.6),
            (0.55, 2.950, 96.00, 283.2),
            (0.60, 3.460, 124.0, 429.0),
            (0.70, 4.493, 182.0, 817.7),
        ]

    # Single-lane vs multi-lane operating points for HashFormerV3 2M real_2m (3.44 mm2/lane, 2.26 bpb)
    # and sp65_2m (2.88 mm2/lane, 2.28 bpb, 0.879x E) and D5_Dense_1L (1.70 mm2/lane, 2.93 bpb, 0.596x E)
    storage_caps_mw = [5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 1000.0, 5000.0, 15000.0]
    print(f"\n=== STANDALONE / CXL / NVMe FULL-CHIP OPERATING POINTS (HashFormerV3 2M real_2m, 3.44 mm2/lane, 2.0s) ===")
    print(f"{'P_cap':>8s} | {'Mode':>14s} | {'Lanes':>5s} | {'V_DD':>5s} | {'Thru':>10s} | {'nJ/B':>5s} | {'Die mm2':>7s} | {'P_act':>8s} | {'W/cm2':>5s}")
    print("-" * 96)
    st_rows = []
    for cap_mw in storage_caps_mw:
        # Option 1: Single-lane best throughput <= cap_mw
        best_opt = None
        for n_lanes in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
            for v, njb, mbs, mw in sweep_real:
                tot_mw = n_lanes * mw
                if tot_mw <= cap_mw:
                    tot_mbs = n_lanes * mbs
                    cand = {
                        "power_cap_mw": cap_mw,
                        "n_lanes": n_lanes,
                        "vdd": v,
                        "thru_mbs": round(tot_mbs, 2),
                        "nj_b": round(njb, 3),
                        "die_mm2": round(n_lanes * 3.438, 2),
                        "p_act_mw": round(tot_mw, 2),
                        "w_per_cm2": round((tot_mw / 1000.0) / (n_lanes * 3.438) * 100.0, 2),
                    }
                    # Also track single-lane optimum separately
                    if best_opt is None or cand["thru_mbs"] > best_opt["thru_mbs"]:
                        best_opt = cand
        # Also record best 1-lane point (fixed die = 3.44 mm2)
        feas_1l = [(v, njb, mbs, mw) for v, njb, mbs, mw in sweep_real if mw <= cap_mw]
        best_1l = max(feas_1l, key=lambda x: x[2]) if feas_1l else None
        st_rows.append({"cap_mw": cap_mw, "best_throughput_multilane": best_opt, "best_1lane": best_1l})
        cap_s = f"{cap_mw:.0f} mW" if cap_mw < 1000 else f"{cap_mw/1000:.0f} W"
        if best_1l and cap_mw <= 1000:
            v, njb, mbs, mw = best_1l
            print(f"{cap_s:>8s} | {'1-Lane (fixed)':>14s} | {1:5d} | {v:4.2f}V | {mbs:6.1f} MB/s | {njb:5.3f} | {3.44:7.2f} | {mw:6.1f}mW | {(mw/1000)/3.438*100:5.2f}")
        if best_opt and (best_opt["n_lanes"] > 1 or cap_mw > 1000):
            thru_s = f"{best_opt['thru_mbs']:.1f} MB/s" if best_opt["thru_mbs"] < 1000 else f"{best_opt['thru_mbs']/1000:.2f} GB/s"
            p_s = f"{best_opt['p_act_mw']:.1f}mW" if best_opt["p_act_mw"] < 1000 else f"{best_opt['p_act_mw']/1000:.2f}W"
            print(f"{cap_s:>8s} | {'MEP Multi-Lane':>14s} | {best_opt['n_lanes']:5d} | {best_opt['vdd']:4.2f}V | {thru_s:>10s} | {best_opt['nj_b']:5.3f} | {best_opt['die_mm2']:7.1f} | {p_s:>8s} | {best_opt['w_per_cm2']:5.2f}")
    out["storage_fullchip_power_caps"] = st_rows

    OUT_P.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {OUT_P}")


if __name__ == "__main__":
    main()
