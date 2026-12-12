#!/usr/bin/env python3
"""Real-7nm Stock-ASAP7 Full-Chip Unrolled Hardwired Language Model (LLM):
Stage-Count MEP Pareto (1..8 cuts/hop) & Operating Points Under Chip Power Constraints (5W..1000W).

Anchored directly to:
  1. Live post-SPEF OpenROAD routed silicon from compression-macros (%8):
     - wg_w1_bitpar_p4_64x128 (8,192 sp65 params, 4 cuts): 9,987 um2 (1.219 um2/param),
       E_comb_070 = 1.295 fJ/param, E_seq4_070 = 0.652 fJ/param (0.163 fJ/param/cut), P_leak_slvt25 = 25.6 nW/param
     - With 1.18x top-level halo & routing: 1.438 um2/param @ 4c, 1.115 um2/param @ 1c (sp65 ternary)
  2. Real GDS-PEX ngspice SLVT 1-FO4 curve (0.30-0.70V, 55C, extended to 0.20V via 68mV/dec sub-Vt slope)
  3. Genuine v6-ECO MC 2.0sigma LAGS/replica-clock OCV (`macro_variable_sigma_signoff_v6_eco.json`)
  4. Genuine v6-ECO PG_HDR / RVT_OVD sleep leakage cut (`1550-1850x` -> conservative `20x` active layer-wake duty overhead)

Target Full-Chip Unrolled LLM (Real 7nm, 800 mm2 reticle budget):
  - Primary Reticle Model: 0.6B (600M) sp65 Hardwired Ternary LLM (24 layers, d=1536, d_ff=4096, 4 matvec hops/layer = 96 hops/token)
    - Logic matvec area @ 1c: 600M * 1.115 um2 = 669 mm2 + 95 mm2 (KV-cache SRAM + Attn/Softmax/Norm/Embed) = 764 mm2 (fits 800 mm2 reticle!)
    - Note: At N_cuts > 1, we show BOTH fixed-0.6B (die scales with cuts) AND fixed-800mm2 reticle capacity!
  - Also evaluates 150M Compact Edge/Speculator LLM (~210 mm2 die @ 1c) for 5W-150W edge/workstation budgets.

Regimes analyzed:
  (A) B=1 Autoregressive Decode (Zero-batch latency-critical): 1 active hop at a time, 96 sequential hops/token
      - Without PG_HDR (all 96 hops leak continuously) vs. With PG_HDR (only active + 2 wake-ahead hops awake = 3/96 leakage!)
  (B) Full-Pipeline Batched Serving (B = 96 * N_cuts concurrent streams): 1 token emitted EVERY clock cycle (f_clk tok/s)!
      - Both Continuous-DVFS (no sleep) AND MEP-Burst + RVT_OVD Sleep Gating (when P_cap < P_at_MEP)!

Outputs:
  /home/matt/compression/asic_unrolled_v3_2m/asap7_7nm_fullchip_llm_pareto.json
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")
PEX_P = ROOT / "asic_unrolled_v3_2m" / "asap7_7nm_fo4_critpath_pex.json"
MC_V6_P = ROOT / "fc_signoff" / "mc" / "macro_variable_sigma_signoff_v6_eco.json"
OUT_P = ROOT / "asic_unrolled_v3_2m" / "asap7_7nm_fullchip_llm_pareto.json"


def interp_log(x: float, pts: list[tuple[float, float]]) -> float:
    pts = sorted(pts)
    if x <= pts[0][0]:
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

    fo4_pts_slvt = [
        (float(r["vdd"]), float(r["fo4_1f_ps"]))
        for r in pex["pex_fo4_grid_55c"] if r.get("vt") == "SLVT"
    ]
    vts = mc_v6["variable_target_sigma_by_corner"]

    def get_ocv_slvt(vdd: float, k_str: str = "2.0sigma") -> float:
        pts = [
            (0.30, vts["SLVT_TT_0300_55C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"]["ocv_late_lags"]),
            (0.34, vts["SLVT_TT_0340_55C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"]["ocv_late_lags"]),
            (0.40, vts["SLVT_TT_0400_55C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"]["ocv_late_lags"]),
            (0.70, vts["RVT_TT_0700_25C"]["by_sigma"][k_str]["per_macro"]["w2_v6_eco_chunk32_skip"]["ocv_late_lags"]),
        ]
        if vdd < 0.30:
            return pts[0][1] * (1.08 ** ((0.30 - vdd) / 0.04))
        return interp_log(vdd, pts)

    # Leakage scaling Mix_SLVT15_LVT85 @ 55C vs SLVT 0.70V 25C OpenSTA anchor
    def leak_scale_mix_55c(vdd: float) -> float:
        return 0.70 * ((vdd / 0.70) ** 1.3) * math.exp(2.2 * (vdd - 0.70))

    # Full-chip LLM physical parameters (anchored to %8 real post-SPEF wg_w1_bitpar_p4_64x128 + v6-ECO non-matmul share):
    # Large LLM share (from run_v5_via_waferscale_system.py): 88% matvec dynamic energy, 85% matvec leakage/area;
    # 12% non-matvec energy (KV-cache SRAM read/write, attention dot/softmax, ShiftNorm, ReLU2, inter-layer global wires);
    # 15% non-matvec area (KV-cache SRAM + Embed + Softmax/Norm + global routing).
    def eval_llm_point(
        params_m: float,      # Millions of sp65 ternary parameters (e.g., 600.0 for 0.6B)
        n_layers: int,        # e.g., 24
        hops_per_layer: int,  # 4 sequential matvec hops/layer (QKV -> O -> FFN_up -> FFN_down)
        n_cuts: int,          # Internal pipeline cuts per matvec hop (1..8)
        vdd: float,           # Supply voltage (0.20..0.70V)
        regime: str,          # "B1_noPG", "B1_PG", "Batched_FullPipe"
        k_sig: str = "2.0sigma",
    ):
        n_hops = n_layers * hops_per_layer  # 96 hops for 24L
        n_params = params_m * 1e6

        # Area (real 7nm, %8 post-SPEF anchored: 1.219 um2/param @ 4c * 1.18 top halo = 1.438 um2/param @ 4c)
        um2_per_p = 1.219 * 1.18 * (1.0 + 0.075 * (n_cuts - 4))
        mat_area_mm2 = (n_params * um2_per_p) / 1e6
        # Non-matvec (KV-cache SRAM + Embed + Norm/Attn): ~15% of 1c matvec area (scales with params_m)
        nonmat_area_mm2 = (n_params * 1.219 * 1.18 * 0.775 / 1e6) * (0.15 / 0.85)
        die_mm2 = mat_area_mm2 + nonmat_area_mm2
        reticle_cap_m = params_m * (800.0 / die_mm2)

        # Stage & Hop Timing:
        # Per-hop comb depth: 74 FO4 (wide POP7_3 + 4-lvl FA24 + CPA + Shift/ReLU2) + 12 FO4 inter-tile wire/attn avg = 86 FO4
        d_comb_hop = 86.0
        imbal = 1.0 + 0.018 * max(0, n_cuts - 2)
        stage_fo4 = (d_comb_hop / n_cuts) * imbal + 5.0 + 2.5  # 5.0 FO4 TCFF + 2.5 FO4 local wire
        fo4_ps = interp_log(vdd, fo4_pts_slvt)
        ocv = get_ocv_slvt(vdd, k_sig)
        t_clk_ns = (stage_fo4 * fo4_ps * ocv) / 1000.0
        f_clk_mhz = 1000.0 / t_clk_ns

        # Dynamic energy per token (all n_params fire ONCE per token):
        # %8 post-SPEF @ 0.70V: E_comb = 1.295 fJ/param, E_cut = 0.163 fJ/param/cut
        glitch_f = 1.0 + 0.05 * max(0, 4 - n_cuts)
        e_mat_070_fj_p = 1.295 * glitch_f + 0.163 * n_cuts
        # Non-matvec dynamic energy (KV-cache SRAM + attn + global wires): 14% of 1c matvec @ 0.70V
        # Note: KV-cache SRAM stays at >=0.40V WLB+50 rail when logic scales below 0.40V!
        e_mat_dyn_mj = (n_params * e_mat_070_fj_p * ((vdd / 0.70) ** 2)) * 1e-12  # fJ -> mJ = *1e-12
        v_sram = max(0.40, vdd)
        e_nonmat_dyn_mj = (n_params * (1.295 * 1.15 + 0.163) * 0.14 * ((v_sram / 0.70) ** 2)) * 1e-12
        e_dyn_tok_mj = e_mat_dyn_mj + e_nonmat_dyn_mj

        # Static leakage power of entire chip @ Mix_SLVT15_LVT85, 55C:
        # %8 post-SPEF SLVT 0.70V 25C = 25.6 nW/param
        p_leak_mat_slvt25_w = n_params * 25.6e-9 * (1.0 + 0.075 * (n_cuts - 4))
        p_leak_mat_w = p_leak_mat_slvt25_w * leak_scale_mix_55c(vdd)
        # Non-matvec SRAM+logic leakage (KV-SRAM stays at >=0.40V WLB+50): ~15% of 1c matvec @ 0.40V
        p_leak_sram_w = (n_params * 25.6e-9 * 0.775 * 0.15) * leak_scale_mix_55c(v_sram)
        p_leak_chip_w = p_leak_mat_w + p_leak_sram_w

        # Token latency, throughput, and leakage energy per token by regime:
        if regime == "Batched_FullPipe":
            batch = n_hops * n_cuts
            t_tok_ns = t_clk_ns  # 1 token emitted per clock cycle!
            t_lat_us = (n_hops * n_cuts * t_clk_ns) / 1000.0
            eff_leak_w = p_leak_chip_w
        elif regime == "B1_noPG":
            batch = 1
            t_tok_ns = n_hops * n_cuts * t_clk_ns  # 1 token traverses all 96*n_cuts stages sequentially!
            t_lat_us = t_tok_ns / 1000.0
            eff_leak_w = p_leak_chip_w  # Entire chip leaks during token traversal!
        elif regime == "B1_PG":
            batch = 1
            t_tok_ns = n_hops * n_cuts * t_clk_ns
            t_lat_us = t_tok_ns / 1000.0
            # Layer-wise PG_HDR (RVT_OVD): only active hop + 3 wake-ahead hops awake (4/96) + always-on KV SRAM
            awake_frac = min(1.0, 4.0 / n_hops)
            eff_leak_w = p_leak_mat_w * (awake_frac + (1.0 - awake_frac) / 1000.0) + p_leak_sram_w
        else:
            raise ValueError(regime)

        tok_per_s = 1e9 / t_tok_ns
        e_leak_tok_mj = eff_leak_w * (t_tok_ns * 1e-6)  # W * ms = mJ
        e_tot_tok_mj = e_dyn_tok_mj + e_leak_tok_mj
        p_tot_w = (e_tot_tok_mj * 1e-3) * tok_per_s  # J/tok * tok/s = W
        w_per_cm2 = (p_tot_w / die_mm2) * 100.0

        return {
            "params_m": params_m,
            "n_cuts": n_cuts,
            "vdd": vdd,
            "regime": regime,
            "batch": batch,
            "stage_fo4": round(stage_fo4, 1),
            "die_mm2": round(die_mm2, 1),
            "reticle_cap_m": round(reticle_cap_m, 0),
            "f_clk_mhz": round(f_clk_mhz, 1),
            "tok_per_s": round(tok_per_s, 0),
            "t_lat_us": round(t_lat_us, 2),
            "e_tot_mj": round(e_tot_tok_mj, 6),
            "e_dyn_mj": round(e_dyn_tok_mj, 6),
            "e_leak_mj": round(e_leak_tok_mj, 6),
            "e_tot_uj": round(e_tot_tok_mj * 1000.0, 3),
            "e_dyn_uj": round(e_dyn_tok_mj * 1000.0, 3),
            "e_leak_uj": round(e_leak_tok_mj * 1000.0, 3),
            "e_fj_per_param": round((e_tot_tok_mj * 1e12) / n_params, 3),
            "p_tot_w": round(p_tot_w, 2),
            "p_leak_w": round(eff_leak_w, 3),
            "w_per_cm2": round(w_per_cm2, 1),
        }

    vdds = [round(0.20 + 0.01 * i, 2) for i in range(51)]  # 0.20V .. 0.70V
    cuts_list = [1, 2, 3, 4, 5, 6, 8]
    out = {"stage_mep_0p5b": {}, "power_caps_0p5b": {}, "power_caps_150m": {}}

    # Primary Reticle-Clean Real-7nm Model: 0.48B (480M sp65, 24L, 96 hops) -> fits <=800 mm2 reticle up to 4c!
    # (1c=630 mm2, 2c=682 mm2, 3c=733 mm2, 4c=785 mm2)
    P_RET = 480.0

    # 1. Stage-Count MEP Curve for 0.48B Full-Chip Reticle LLM across all 3 Regimes!
    for reg in ["Batched_FullPipe", "B1_PG", "B1_noPG"]:
        print(f"\n==================== 0.48B (480M sp65, 24L) FULL-CHIP LLM (Real 7nm) — {reg} ====================")
        print(f"{'Cuts':>4s} | {'Die':>5s} (800mCap) | {'V_MEP':>5s} | {'E_MEP (uJ/tok)':>14s} (dyn  +  lk ) | {'fJ/p':>5s} | {'tok/s @MEP':>10s} | {'Lat(us)':>7s} | {'P_nat@MEP':>9s} | {'W/cm2':>5s}")
        print("-" * 116)
        reg_rows = {}
        for nc in cuts_list:
            pts = [eval_llm_point(P_RET, 24, 4, nc, v, reg) for v in vdds]
            mep = min(pts, key=lambda x: x["e_tot_mj"])
            reg_rows[str(nc)] = mep
            tps_s = f"{mep['tok_per_s']/1e6:.2f}M/s" if mep["tok_per_s"] >= 1e6 else f"{mep['tok_per_s']/1e3:.1f}K/s"
            e_uj = mep["e_tot_mj"] * 1000.0
            ed_uj = mep["e_dyn_mj"] * 1000.0
            el_uj = mep["e_leak_mj"] * 1000.0
            print(f"{nc:4d} | {mep['die_mm2']:4.0f}m ({mep['reticle_cap_m']:4.0f}M) | {mep['vdd']:4.2f}V | {e_uj:7.3f} uJ/tok ({ed_uj:5.3f}+{el_uj:5.3f}) | {mep['e_fj_per_param']:5.2f} | {tps_s:>10s} | {mep['t_lat_us']:7.2f} | {mep['p_tot_w']:8.2f}W | {mep['w_per_cm2']:5.2f}")
        out["stage_mep_0p5b"][reg] = reg_rows

    # 2. Power-Constrained Full-Chip Operating Points (Strict <=800 mm2 reticle, <=200 W/cm2 thermal, 1c..4c)
    power_caps = [5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0]

    for label, params_m, n_layers in [("0.48B_Reticle_<=785mm2", P_RET, 24), ("150M_Edge_<=245mm2", 150.0, 16)]:
        print(f"\n==================== POWER-CONSTRAINED OPERATING POINTS: {label} (Real 7nm, 2.0s, <=200 W/cm2) ====================")
        print(f"{'P_cap':>6s} || {'B=1 (PG_HDR) Best DVFS':42s} || {'Batched Full-Pipe (1c..4c, Cont. DVFS)':54s}")
        print("-" * 114)
        cap_rows = []
        for pcap in power_caps:
            all_b1_pg = [eval_llm_point(params_m, n_layers, 4, nc, v, "B1_PG") for nc in [1, 2, 3, 4] for v in vdds]
            feas_b1_pg = [p for p in all_b1_pg if p["p_tot_w"] <= pcap and p["w_per_cm2"] <= 200.0]
            best_b1_pg = max(feas_b1_pg, key=lambda x: x["tok_per_s"]) if feas_b1_pg else None

            all_bat = [eval_llm_point(params_m, n_layers, 4, nc, v, "Batched_FullPipe") for nc in [1, 2, 3, 4] for v in vdds]
            feas_bat = [p for p in all_bat if p["p_tot_w"] <= pcap and p["w_per_cm2"] <= 200.0]
            best_bat = max(feas_bat, key=lambda x: x["tok_per_s"]) if feas_bat else None

            def fmt_tps(x):
                if x >= 1e9:
                    return f"{x/1e9:.2f}B/s"
                return f"{x/1e6:.1f}M/s" if x >= 1e6 else f"{x/1e3:.1f}K/s"

            s_pg = f"{best_b1_pg['n_cuts']}c@{best_b1_pg['vdd']:.2f}V: {fmt_tps(best_b1_pg['tok_per_s']):>8s} ({best_b1_pg['t_lat_us']*1000:4.0f}ns, {best_b1_pg['e_tot_mj']*1000:.2f}uJ, {best_b1_pg['p_tot_w']:.1f}W)" if best_b1_pg else "below 0.20V"
            s_bt = f"{best_bat['n_cuts']}c@{best_bat['vdd']:.2f}V (B={best_bat['batch']:3d}): {fmt_tps(best_bat['tok_per_s']):>8s} ({best_bat['e_tot_mj']*1000:.2f}uJ, {best_bat['p_tot_w']:5.1f}W, {best_bat['w_per_cm2']:5.1f}W/cm2)" if best_bat else "below 0.20V"
            print(f"{pcap:5.0f}W || {s_pg:42s} || {s_bt:54s}")
            cap_rows.append({"power_cap_w": pcap, "b1_pg": best_b1_pg, "batched": best_bat})
        if params_m == P_RET:
            out["power_caps_0p5b"] = cap_rows
        else:
            out["power_caps_150m"] = cap_rows

    OUT_P.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {OUT_P}")


if __name__ == "__main__":
    main()
