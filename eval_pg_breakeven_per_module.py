#!/usr/bin/env python3
"""Step 4: Exact Per-Module Power-Gating Energy Breakeven Analysis (t_breakeven, D_pipe_be, U_be%)
+ Final Unified Full-Chip LAGS Energy-vs-Perf (using ALL 6 hardened 3D .spef LAGS macros + PG_HDR_16F_CUST PEX)!

All 6 hardened 3D .spef LAGS macros (0 errors on real silesia/dickens, TritonRoute DRC=0):
  1. w1_v5_lags_trim_32x288    (1.179 pJ/cyc @ 0.70V, 3,900.5 um2 die, 0.671 uW lk)
  2. w2_v5_lags_chunk32_skip   (0.609 pJ/cyc real dickens @ 0.70V, 4,338.6 um2 die, 0.440 uW lk)
  3. blk_row_rescale_lags      (7.058 pJ/tok @ 0.70V, 2,129.9 um2 die, 0.559 uW lk)
  4. blk_rmsnorm_lags          (8.264 pJ/tok @ 0.70V, 2,717.1 um2 die, 0.687 uW lk)
  5. blk_conv_mingru_lags      (16.008 pJ/tok @ 0.70V, 4,509.3 um2 die, 1.390 uW lk)
  6. blk_relu2_lags            (0.542 pJ/tok @ 0.70V, 608.2 um2 die, 0.155 uW lk)
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")
RESULTS = ROOT / "results"
V5_DIR = ROOT / "asic_unrolled_v3_2m"


def main():
    opt_h  = json.loads((RESULTS / "v5_lags_opt_final_hardened.json").read_text())
    nm_h   = json.loads((RESULTS / "v5_lags_islands_hardened.json").read_text())
    pg_gds = json.loads((RESULTS / "v5_pg_hdr_gds_results.json").read_text())["PG_HDR_16F_CUST"]
    tr     = json.loads((RESULTS / "v5_lags_island_tradeoff_summary.json").read_text())
    v5_lat = json.loads((V5_DIR / "asap7_v5_phys_latch_results.json").read_text())
    v5_bal = json.loads((V5_DIR / "asap7_v5_balanced_pipe_mep_results.json").read_text())
    deep_mc = json.loads((V5_DIR / "asap7_v5_deep_subvt_mc.json").read_text())
    mc_grid = deep_mc["mc_grid"]
    ref_s = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]

    # Real PG_HDR_16F_CUST PEX specs @ 0.40V (55C):
    #   Area = 0.1458 um2 (16 fins RVT PMOS -> gates 160 1-fin-eq tile PMOS fins at 10%P!)
    #   E_wake per header @ 0.40V = 2.759 fJ (LVT load), 2.694 fJ (SLVT load); scales as V^2!
    #   Sleep leakage cut = 130.1x (LVT), 1060.3x (SLVT) -> for Mix_SLVT15_LVT85: ~165x effective cut!
    HDR_AREA_UM2 = pg_gds["area_um2"]  # 0.1458 um2
    E_WAKE_HDR_040V_FJ = 2.759         # fJ per PG_HDR_16F_CUST @ 0.40V (real 2.5D RC PEX!)

    # Assemble all 6 hardened LAGS modules (real 3D .spef active area & 0.70V RVT leakage uW):
    # Anchor PMOS fin count from w1 (0.671 uW @ 0.70V RVT <-> ~48,000 1-fin-eq PMOS fins, ~300 PG_HDR cells -> +2.2% active area!).
    modules = [
        ("w1_v5_lags_trim_32x288",  opt_h["w1_v5_lags_trim_32x288"]["active_area_um2"],  opt_h["w1_v5_lags_trim_32x288"]["leakage_070v_uW"],  113, "matrix"),
        ("w2_v5_lags_chunk32_skip", opt_h["w2_v5_lags_chunk32_skip"]["active_area_um2"], opt_h["w2_v5_lags_chunk32_skip"]["leakage_070v_uW"], 113, "matrix"),
        ("blk_row_rescale_lags",    nm_h["blk_row_rescale_lags"]["active_area_um2"],     nm_h["blk_row_rescale_lags"]["leakage_070v_uW"],     167, "nonmatmul"),
        ("blk_rmsnorm_lags",        nm_h["blk_rmsnorm_lags"]["active_area_um2"],         nm_h["blk_rmsnorm_lags"]["leakage_070v_uW"],         132, "nonmatmul"),
        ("blk_conv_mingru_lags",    nm_h["blk_conv_mingru_lags"]["active_area_um2"],     nm_h["blk_conv_mingru_lags"]["leakage_070v_uW"],      36, "nonmatmul"),
        ("blk_relu2_lags",          opt_h["blk_relu2_lags"]["active_area_um2"],          opt_h["blk_relu2_lags"]["leakage_070v_uW"],           70, "nonmatmul"),
    ]

    # Realistic 1-stage LAGS active time T_stage_lags (ns) per 4-cycle TDM wave @ 0.40V & 0.36V:
    # From Mix_SLVT15_LVT85: Sync 0.40V tput = 20.2 / 19.0 / 17.9 MB/s (T_byte_sync = 49.5 / 52.6 / 55.9 ns)
    # With LAGS 1.95x speedup @ 0.40V -> T_stage_lags = T_byte_sync / 1.95 = 25.4 / 27.0 / 28.7 ns per stage!
    # At 0.36V: Sync tput ~ 10.1 MB/s (99 ns), LAGS 2.25x -> T_stage_lags ~ 44.0 ns per stage!
    vt_flavors = [
        ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")], 165.0),
        ("LVT",              "LVT",  [(1.00, "LVT")],                  130.0),
        ("SLVT",             "SLVT", [(1.00, "SLVT")],                1060.0),
    ]
    sp_map = {0.45: 1.65, 0.40: 1.95, 0.36: 2.25, 0.34: 2.40}

    print("=== 1. EXACT PER-MODULE POWER-GATING ENERGY BREAKEVEN (PG_HDR_16F_CUST PEX @ VDD = 0.40V, Mix_SLVT15_LVT85) ===")
    pg_breakeven = {}
    for vlabel, spd_vt, lk_mix, lk_cut in vt_flavors:
        pg_breakeven[vlabel] = {}
        for v in (0.40, 0.36):
            pg_breakeven[vlabel][f"{v:.2f}V"] = {}
            for tc in (25, 55, 85):
                lk_ratio = sum(frac * (mc_grid[f"matrix_488t|{lvt}|{tc}|{v:.2f}"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]) for frac, lvt in lk_mix)
                # Compute stage duration T_stage_lags (ns) at (spd_vt, v, tc)
                rn = mc_grid[f"matrix_488t|{spd_vt}|{tc}|{v:.2f}"]["nom"]
                r55 = mc_grid[f"matrix_488t|{spd_vt}|55|{v:.2f}"]
                mcm = r55["mc_mu3s_ps"] / max(1.0, r55["nom"]["td_ps"])
                t_byte_sync_ns = (4.0 * 1517.0 * (rn["td_ps"] / ref_s["td_ps"]) * mcm) * 1e-3
                t_stage_lags_ns = t_byte_sync_ns / sp_map[v]

                mod_rows = {}
                for mname, act_a, lk_070_uW, n_inst, kind in modules:
                    # Exact number of PG_HDR_16F_CUST cells for 10%P header sizing (matched to tile PMOS fin count!)
                    n_pmos_fins = (lk_070_uW / 0.671) * 48000.0
                    n_hdr = max(8, int(math.ceil(0.10 * n_pmos_fins / 16.0)))
                    hdr_area_pct = round(n_hdr * HDR_AREA_UM2 / act_a * 100.0, 2)
                    # Total wake+sleep energy per activation cycle (pJ) including virtual-rail charge + header gate drive!
                    e_wake_pj = n_hdr * E_WAKE_HDR_040V_FJ * ((v / 0.40) ** 2) * 1e-3
                    # Active leakage power (uW) at (vlabel, v, tc) -> scale from 0.70V RVT lk_070_uW!
                    p_lk_on_uW = lk_070_uW * lk_ratio
                    p_lk_saved_uW = p_lk_on_uW * (1.0 - 1.0 / lk_cut)
                    # Breakeven idle sleep duration (ns): E_wake [pJ] / P_lk_saved [uW] * 1e3 = ns!
                    # (Check units: 1 pJ / 1 uW = 1e-12 J / 1e-6 W = 1e-6 s = 1,000 ns!)
                    t_be_ns = (e_wake_pj / max(1e-9, p_lk_saved_uW)) * 1000.0
                    # Breakeven pipeline depth D_pipe_be = 1 + t_be_ns / t_stage_lags_ns (for B=1) -> U_be = 1 / D_pipe_be!
                    d_be = 1.0 + (t_be_ns / t_stage_lags_ns)
                    u_be_pct = 100.0 / d_be
                    mod_rows[mname] = {
                        "n_hdr": n_hdr, "hdr_area_pct": hdr_area_pct,
                        "e_wake_pj": round(e_wake_pj, 4),
                        "p_lk_on_uW": round(p_lk_on_uW, 3),
                        "t_stage_lags_ns": round(t_stage_lags_ns, 2),
                        "t_breakeven_ns": round(t_be_ns, 1),
                        "d_pipe_breakeven": round(d_be, 2),
                        "u_breakeven_pct": round(u_be_pct, 1),
                    }
                pg_breakeven[vlabel][f"{v:.2f}V"][str(tc)] = mod_rows

    # Print crisp per-module table for Mix_SLVT15_LVT85 @ 0.40V across 25C / 55C / 85C!
    for mname, _, _, _, _ in modules:
        r25 = pg_breakeven["Mix_SLVT15_LVT85"]["0.40V"]["25"][mname]
        r55 = pg_breakeven["Mix_SLVT15_LVT85"]["0.40V"]["55"][mname]
        r85 = pg_breakeven["Mix_SLVT15_LVT85"]["0.40V"]["85"][mname]
        print(
            f"  {mname:24s} | hdr={r55['n_hdr']:3d} (+{r55['hdr_area_pct']:4.2f}%A) | E_wk={r55['e_wake_pj']:.3f}pJ | "
            f"t_be(25/55/85C)={r25['t_breakeven_ns']:5.0f}/{r55['t_breakeven_ns']:4.0f}/{r85['t_breakeven_ns']:3.0f}ns | "
            f"D_be={r25['d_pipe_breakeven']:4.1f}/{r55['d_pipe_breakeven']:4.1f}/{r85['d_pipe_breakeven']:3.1f} "
            f"(U_be={r25['u_breakeven_pct']:4.1f}%/{r55['u_breakeven_pct']:4.1f}%/{r85['u_breakeven_pct']:4.1f}%)"
        )

    print("\n=== 2. BREAKEVEN SUMMARY ACROSS VT FLAVORS & VDD (w1_v5_lags_trim_32x288 Representative Module) ===")
    for vlabel in ("Mix_SLVT15_LVT85", "LVT", "SLVT"):
        for v in ("0.40V", "0.36V"):
            r25 = pg_breakeven[vlabel][v]["25"]["w1_v5_lags_trim_32x288"]
            r55 = pg_breakeven[vlabel][v]["55"]["w1_v5_lags_trim_32x288"]
            r85 = pg_breakeven[vlabel][v]["85"]["w1_v5_lags_trim_32x288"]
            print(
                f"  {vlabel:16s} @ {v} | T_stg={r55['t_stage_lags_ns']:5.1f}ns | "
                f"t_be(25/55/85C)={r25['t_breakeven_ns']:6.0f}/{r55['t_breakeven_ns']:5.0f}/{r85['t_breakeven_ns']:4.0f}ns | "
                f"D_be={r25['d_pipe_breakeven']:5.1f}/{r55['d_pipe_breakeven']:4.1f}/{r85['d_pipe_breakeven']:3.1f} "
                f"(U_be={r25['u_breakeven_pct']:4.1f}%/{r55['u_breakeven_pct']:4.1f}%/{r85['u_breakeven_pct']:4.1f}%)"
            )

    # 3. FINAL UNIFIED FULL-CHIP LAGS ENERGY WITH ALL 6 REAL HARDENED 3D .SPEF MACROS!
    fc = v5_lat["fullchip_v5_phys_latch_real_2m"]
    e0_fc = fc["e_per_byte_nj_070v"]        # 4.550 nJ/B
    plk0_fc = fc["leakage_mw_070v"] * 1e-3  # 0.460 mW
    w1_ref_bal = v5_bal["w1_balanced_openroad"]["w1_bal_p1_lvl2"]

    # Measured matrix ratio using REAL w1_v5_lags_trim (1.1793 pJ, 55% of MACs) & REAL w2_v5_lags_chunk32_skip (0.6093 pJ real dickens, 45% of MACs)!
    w1_rat = opt_h["w1_v5_lags_trim_32x288"]["e_cyc_070v_a25_spice_pj"] / w1_ref_bal["spef_e_cyc_pj"]   # 1.1793 / 1.130 = 1.044x!
    w2_rat_real = opt_h["w2_v5_lags_chunk32_skip"]["e_cyc_070v_real_spice_pj"] / w1_ref_bal["spef_e_cyc_pj"]  # 0.6093 / 1.130 = 0.539x!
    mat_e_rat_final = 0.55 * w1_rat + 0.45 * w2_rat_real   # 0.817x (18.3% LOWER than balanced Sync matrix!!)
    mat_lk_rat_final = (0.55 * opt_h["w1_v5_lags_trim_32x288"]["leakage_070v_uW"] + 0.45 * opt_h["w2_v5_lags_chunk32_skip"]["leakage_070v_uW"]) / w1_ref_bal["leakage_uW"]

    mat_frac = 1.431 / e0_fc
    nm_frac  = tr["island_summary_070v"]["sync_e_nj_070v"] / e0_fc
    oth_frac = 1.0 - mat_frac - nm_frac
    nm_e_rat = tr["island_summary_070v"]["e_dyn_ratio_spice_rtz"]  # 1.204x
    nm_lk_rat = tr["island_summary_070v"]["lk_ratio"]              # 0.920x

    fc_e_mult_final  = mat_frac * mat_e_rat_final + nm_frac * nm_e_rat + oth_frac * 1.02
    fc_lk_mult_final = mat_frac * mat_lk_rat_final + nm_frac * nm_lk_rat + oth_frac * 1.00

    print("\n=== 3. FINAL UNIFIED FULL-CHIP LAGS (ALL 6 REAL HARDENED MACROS: w1_trim + w2_chunk32_skip + 4 NM LAGS) ===")
    print(f"  w1_trim E_rat={w1_rat:.3f}x | w2_chunk32_skip(real dickens) E_rat={w2_rat_real:.3f}x -> Blended Matrix E_rat={mat_e_rat_final:.3f}x!")
    print(f"  FINAL Full-Chip LAGS Multipliers: E_dyn={fc_e_mult_final:.3f}x (+{(fc_e_mult_final-1)*100:.1f}%!) | Leak={fc_lk_mult_final:.3f}x")

    final_fc = {"same_vdd_040v": {}, "iso_tput_036v": {}, "b1_with_pg": {}}
    # Total chip PG wake energy @ 0.40V from exact N_hdr sum across all 6 module families!
    e_pg_chip_040v_nj = sum(
        pg_breakeven["Mix_SLVT15_LVT85"]["0.40V"]["55"][mn]["e_wake_pj"] * ni
        for mn, _, _, ni, _ in modules
    ) * 1e-3  # pJ -> nJ!
    print(f"  Exact chip-wide PG_HDR_16F_CUST wake energy @ 0.40V = {e_pg_chip_040v_nj:.3f} nJ/byte (vs earlier 0.34 nJ est!)")

    for tc in (25, 55, 85):
        lk_mix = [(0.15, "SLVT"), (0.85, "LVT")]
        for v, tag in ((0.40, "same_vdd_040v"), (0.36, "iso_tput_036v")):
            rn = mc_grid[f"matrix_488t|SLVT|{tc}|{v:.2f}"]["nom"]
            r55 = mc_grid[f"matrix_488t|SLVT|55|{v:.2f}"]
            mcm = r55["mc_mu3s_ps"] / max(1.0, r55["nom"]["td_ps"])
            tput_s = ((1e6 / (1517.0 * (rn["td_ps"] / ref_s["td_ps"]))) / 4.0) / mcm
            v_sc = ((v / 0.70) ** 2) * (1.03 if v < 0.45 else 1.0)
            lk_r = sum(fr * (mc_grid[f"matrix_488t|{lv}|{tc}|{v:.2f}"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]) for fr, lv in lk_mix)
            e_s = e0_fc * v_sc + (plk0_fc * lk_r / (tput_s * 1e6)) * 1e9
            tput_l = tput_s * sp_map[v]
            e_l = e0_fc * fc_e_mult_final * v_sc + (plk0_fc * fc_lk_mult_final * lk_r / (tput_l * 1e6)) * 1e9
            final_fc[tag][str(tc)] = {"sync_nj": round(e_s, 3), "sync_tput": round(tput_s, 1), "lags_nj": round(e_l, 3), "lags_tput": round(tput_l, 1), "delta_pct": round((e_l/e_s - 1)*100, 1)}
        # Print headline
        s40 = final_fc["same_vdd_040v"][str(tc)]
        l36 = final_fc["iso_tput_036v"][str(tc)]
        d_iso = (l36["lags_nj"] / s40["sync_nj"] - 1) * 100
        print(
            f"  T={tc:2d}C | Same-VDD 0.40V: Sync={s40['sync_nj']:.3f}nJ ({s40['sync_tput']:4.1f}MB/s) -> LAGS={s40['lags_nj']:.3f}nJ ({s40['delta_pct']:+5.1f}%, {s40['lags_tput']:4.1f}MB/s) | "
            f"Iso-Tput 0.36V: LAGS={l36['lags_nj']:.3f}nJ ({d_iso:+5.1f}%, {l36['lags_tput']:4.1f}MB/s)"
        )

    out = {
        "pg_hdr_gds": pg_gds,
        "per_module_breakeven": pg_breakeven,
        "final_chip_multipliers": {
            "w1_trim_e_rat": round(w1_rat, 4), "w2_chunk32_real_e_rat": round(w2_rat_real, 4),
            "blended_matrix_e_rat": round(mat_e_rat_final, 4), "nm_e_rat": round(nm_e_rat, 4),
            "fc_e_mult_final": round(fc_e_mult_final, 4), "fc_lk_mult_final": round(fc_lk_mult_final, 4),
            "chip_pg_wake_040v_nj": round(e_pg_chip_040v_nj, 4),
        },
        "final_fullchip_mix_slvt15_lvt85": final_fc,
    }
    out_p = RESULTS / "v5_lags_pg_breakeven_final.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
