#!/usr/bin/env python3
"""Step 4 (LAGS v6): Full-Chip Unified LAGS v6 Energy-vs-Perf, Die Savings, & Per-Module PG Breakeven!

Combines ALL 7 newly hardened 3D .spef LAGS v6 macros (0 iverilog errs, TritonRoute DRC=0) +
new TCFF_1F_QUAD_CUST GDS (0/48 DRC, 100% 0.30-0.45V PEX MC) + PG_HDR_16F_CUST PEX:
  1. w1_v6_lags_trim_32x288     (LAT_QUAD + TCFF_QUAD + self-dual 2-level FA24 acc)
  2. w2_v6_lags_chunk32_skip    (LAT_QUAD + TCFF_QUAD + self-dual FA24 sub+acc + 32-col chunk zero-gating)
  3. blk_row_rescale_lags_v6    (Shared act_scale*g Booth-4 + FA24 CSA + 24'hAA8000 fold + LAT_QUAD)
  4. blk_rmsnorm_lags_v6        (SQ12_CS + 8-way Dadda + CS sum_sq + ph3-gated CCA26 + shared fs Booth-4 + LAT_QUAD)
  5. blk_conv_mingru_lags_v6    (12b 8-tap Dadda + fused hp+BOOTH4 Dadda + 96x SRAM8T + LAT_QUAD)
  6. blk_relu2_lags_v6          (Fast-skip ReLU^2 + lane_nz/chunk_nz emitter + LAT_QUAD)
  7. blk_copy_gate_tdm4_lags_v6 (32-tap 12x8 B4_PPGEN_16T Booth-4 + FA24 Dadda + CCA20 + Copy4H hit_en gating + LAT_QUAD)
  + IP1_GDN_4a_Lat2P_BS1b_v6    (LAT_QUAD + unified FA24 Dadda pop64(pos-neg) for future GDN chips)

Benchmarks directly against BOTH:
  - Synchronous Mixed-VT 2-Phase Latch Baseline (4.550 nJ/B @ 0.70V; 1.613/1.786/2.192 nJ/B @ 0.40V)
  - Hardened LAGS v5 Final Baseline (from v5_lags_pg_breakeven_final.json & pane %408 asap7_v5_phys_lags_fullchip_results.json)
"""
import json
import math
from pathlib import Path

ROOT    = Path("/home/matt/compression")
RESULTS = ROOT / "results"
V5_DIR  = ROOT / "asic_unrolled_v3_2m"


def main():
    nm_v6   = json.loads((RESULTS / "v6_lags_nonmatmul_hardened.json").read_text())
    mg_v6   = json.loads((RESULTS / "v6_lags_matrix_gdn_hardened.json").read_text())
    nm_v5   = json.loads((RESULTS / "v5_lags_islands_hardened.json").read_text())
    opt_v5  = json.loads((RESULTS / "v5_lags_opt_final_hardened.json").read_text())
    pg_v5   = json.loads((RESULTS / "v5_lags_pg_breakeven_final.json").read_text())
    pg_gds  = json.loads((RESULTS / "v5_pg_hdr_gds_results.json").read_text())["PG_HDR_16F_CUST"]
    quad_mc = json.loads((RESULTS / "v6_quad_gds_and_mc_results.json").read_text())

    v5_lat  = json.loads((V5_DIR / "asap7_v5_phys_latch_results.json").read_text())
    v5_bal  = json.loads((V5_DIR / "asap7_v5_balanced_pipe_mep_results.json").read_text())
    deep_mc = json.loads((V5_DIR / "asap7_v5_deep_subvt_mc.json").read_text())
    p408_fc = json.loads((V5_DIR / "asap7_v5_phys_lags_fullchip_results.json").read_text())["fullchip_openroad"]

    mc_grid = deep_mc["mc_grid"]
    ref_s   = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]
    fc_sync = v5_lat["fullchip_v5_phys_latch_real_2m"]
    e0_sync = fc_sync["e_per_byte_nj_070v"]        # 4.550 nJ/B
    plk0_sync = fc_sync["leakage_mw_070v"] * 1e-3  # 0.460 mW
    w1_ref_bal = v5_bal["w1_balanced_openroad"]["w1_bal_p1_lvl2"]

    # 1. Exact Macro-by-Macro v5 -> v6 Comparison (all 7 chip blocks + IP1_GDN_4a)!
    print("=== 1. MACRO-BY-MACRO LAGS v5 -> LAGS v6 3D .SPEF COMPARISON (0.70V) ===")
    v5_cg_e_chip = 0.3317   # Old Yosys blk_copy_gate_8x32_tdm4 (asap7_v5_phys_lags_fullchip_results.json)
    v5_cg_die_mm2 = 0.0814
    v5_cg_lk_uW = 3.910

    macro_cmp = {}
    rows = [
        ("w1_lags_trim_32x288",     opt_v5["w1_v5_lags_trim_32x288"]["die_area_um2"],  mg_v6["w1_v6_lags_trim_32x288"]["die_area_um2"],
                                    opt_v5["w1_v5_lags_trim_32x288"]["e_cyc_070v_a25_spice_pj"], mg_v6["w1_v6_lags_trim_32x288"]["e_cyc_070v_a25_spice_pj"],
                                    opt_v5["w1_v5_lags_trim_32x288"]["leakage_070v_uW"], mg_v6["w1_v6_lags_trim_32x288"]["leakage_070v_uW"], 113, "pJ/cyc"),
        ("w2_lags_chunk32_skip",    opt_v5["w2_v5_lags_chunk32_skip"]["die_area_um2"], mg_v6["w2_v6_lags_chunk32_skip"]["die_area_um2"],
                                    opt_v5["w2_v5_lags_chunk32_skip"]["e_cyc_070v_real_spice_pj"], mg_v6["w2_v6_lags_chunk32_skip"]["e_cyc_070v_real_spice_pj"],
                                    opt_v5["w2_v5_lags_chunk32_skip"]["leakage_070v_uW"], mg_v6["w2_v6_lags_chunk32_skip"]["leakage_070v_uW"], 113, "pJ/cyc"),
        ("blk_row_rescale_lags",    nm_v5["blk_row_rescale_lags"]["die_area_um2"],     nm_v6["blk_row_rescale_lags_v6"]["die_area_um2"],
                                    nm_v5["blk_row_rescale_lags"]["e_tok_070_spef_rtz_pj"], nm_v6["blk_row_rescale_lags_v6"]["e_tok_070_real_rtz_pj"],
                                    nm_v5["blk_row_rescale_lags"]["leakage_070v_uW"],  nm_v6["blk_row_rescale_lags_v6"]["leakage_070v_uW"], 167, "pJ/tok"),
        ("blk_rmsnorm_lags",        nm_v5["blk_rmsnorm_lags"]["die_area_um2"],         nm_v6["blk_rmsnorm_lags_v6"]["die_area_um2"],
                                    nm_v5["blk_rmsnorm_lags"]["e_tok_070_spef_rtz_pj"], nm_v6["blk_rmsnorm_lags_v6"]["e_tok_070_real_rtz_pj"],
                                    nm_v5["blk_rmsnorm_lags"]["leakage_070v_uW"],      nm_v6["blk_rmsnorm_lags_v6"]["leakage_070v_uW"], 132, "pJ/tok"),
        ("blk_conv_mingru_lags",    nm_v5["blk_conv_mingru_lags"]["die_area_um2"],     nm_v6["blk_conv_mingru_lags_v6"]["die_area_um2"],
                                    nm_v5["blk_conv_mingru_lags"]["e_tok_070_spef_rtz_pj"], nm_v6["blk_conv_mingru_lags_v6"]["e_tok_070_real_rtz_pj"],
                                    nm_v5["blk_conv_mingru_lags"]["leakage_070v_uW"],  nm_v6["blk_conv_mingru_lags_v6"]["leakage_070v_uW"], 36, "pJ/tok"),
        ("blk_relu2_lags",          opt_v5["blk_relu2_lags"]["die_area_um2"],          nm_v6["blk_relu2_lags_v6"]["die_area_um2"],
                                    opt_v5["blk_relu2_lags"]["e_cyc_070v_real_spice_pj"] * 4.0, nm_v6["blk_relu2_lags_v6"]["e_tok_070_real_rtz_pj"],
                                    opt_v5["blk_relu2_lags"]["leakage_070v_uW"],       nm_v6["blk_relu2_lags_v6"]["leakage_070v_uW"], 70, "pJ/tok"),
        ("blk_copy_gate_tdm4_lags", 9044.58,                                           nm_v6["blk_copy_gate_tdm4_lags_v6"]["die_area_um2"],
                                    36.700,                                            nm_v6["blk_copy_gate_tdm4_lags_v6"]["e_tok_070_real_rtz_pj"],
                                    v5_cg_lk_uW,                                       nm_v6["blk_copy_gate_tdm4_lags_v6"]["leakage_070v_uW"], 9, "pJ/tok"),
    ]
    tot_die_delta_mm2 = 0.0
    for nm, d5, d6, e5, e6, l5, l6, ni, unit in rows:
        de_pct = (e6 / e5 - 1.0) * 100.0
        dd_pct = (d6 / d5 - 1.0) * 100.0
        dl_pct = (l6 / l5 - 1.0) * 100.0
        die_delta = (d6 - d5) * ni / 1e6
        tot_die_delta_mm2 += die_delta
        macro_cmp[nm] = {
            "n_inst": ni, "v5_die_um2": round(d5, 1), "v6_die_um2": round(d6, 1), "die_delta_pct": round(dd_pct, 1),
            "chip_die_delta_mm2": round(die_delta, 4),
            "v5_e_070": round(e5, 4), "v6_e_070": round(e6, 4), "e_delta_pct": round(de_pct, 1), "unit": unit,
            "v5_lk_uW": round(l5, 3), "v6_lk_uW": round(l6, 3), "lk_delta_pct": round(dl_pct, 1),
        }
        print(
            f"  {nm:24s} (x{ni:3d}) | Die: {d5:6.1f}->{d6:6.1f}um2 ({dd_pct:+5.1f}%, {die_delta:+.4f}mm2) | "
            f"E@0.70V: {e5:6.3f}->{e6:6.3f} {unit} ({de_pct:+5.1f}%) | Lk: {l5:.3f}->{l6:.3f}uW ({dl_pct:+5.1f}%)"
        )

    # 2. Exact Full-Chip 0.70V Energy & Leakage Accounting (directly anchored to Sync 4.550 nJ/B AND Pane %408's 5.053 nJ/B)!
    # Sync 4.550 nJ/B component breakdown (from asap7_v5_phys_lags_fullchip_results.json sync_ref_real_2m):
    s_bd = p408_fc["sync_ref_real_2m"]["breakdown_energy_nj_per_byte"]
    l5_bd = p408_fc["lags_real_2m"]["breakdown_energy_w2skip_nj_per_byte"]

    w1_v6_rat = mg_v6["w1_v6_lags_trim_32x288"]["e_cyc_070v_a25_spice_pj"] / w1_ref_bal["spef_e_cyc_pj"]
    w2_v6_rat = mg_v6["w2_v6_lags_chunk32_skip"]["e_cyc_070v_real_spice_pj"] / w1_ref_bal["spef_e_cyc_pj"]
    mat_v6_rat = 0.55 * w1_v6_rat + 0.45 * w2_v6_rat
    mat_v6_lk_rat = (0.55 * mg_v6["w1_v6_lags_trim_32x288"]["leakage_070v_uW"] + 0.45 * mg_v6["w2_v6_lags_chunk32_skip"]["leakage_070v_uW"]) / w1_ref_bal["leakage_uW"]

    # Scale each v5 LAGS chip block energy by its exact measured v6/v5 3D .spef ratio!
    # (Also compute direct sum of 3D .spef energies!)
    rr_rat_v6_v5 = nm_v6["blk_row_rescale_lags_v6"]["e_tok_070_real_rtz_pj"] / nm_v5["blk_row_rescale_lags"]["e_tok_070_spef_rtz_pj"]
    rn_rat_v6_v5 = nm_v6["blk_rmsnorm_lags_v6"]["e_tok_070_real_rtz_pj"]     / nm_v5["blk_rmsnorm_lags"]["e_tok_070_spef_rtz_pj"]
    cm_rat_v6_v5 = nm_v6["blk_conv_mingru_lags_v6"]["e_tok_070_real_rtz_pj"] / nm_v5["blk_conv_mingru_lags"]["e_tok_070_spef_rtz_pj"]
    r2_rat_v6_v5 = nm_v6["blk_relu2_lags_v6"]["e_tok_070_real_rtz_pj"]       / (opt_v5["blk_relu2_lags"]["e_cyc_070v_real_spice_pj"] * 4.0)
    cg_rat_v6_v5 = nm_v6["blk_copy_gate_tdm4_lags_v6"]["e_tok_070_real_rtz_pj"] / 36.700
    mat_rat_v6_v5 = mat_v6_rat / pg_v5["final_chip_multipliers"]["blended_matrix_e_rat"]

    # Direct chip breakdown in pane %408's 5.053 nJ/B accounting AND in our 4.550 nJ/B Sync-anchored accounting:
    v6_p408_bd = {
        "unrolled_lags_matvec_2.03M": round(l5_bd["unrolled_lags_matvec_2.03M"] * mat_rat_v6_v5, 4),
        "row_rescale_lags_v6":        round(l5_bd["row_rescale_lags_fused"]     * rr_rat_v6_v5,  4),
        "rmsnorm_lags_v6":            round(l5_bd["rmsnorm_lags"]               * rn_rat_v6_v5,  4),
        "conv_mingru_lags_v6":        round(l5_bd["conv_mingru_lags"]           * cm_rat_v6_v5,  4),
        "relu2_lags_v6":              round(l5_bd["relu2_lags"]                 * r2_rat_v6_v5,  4),
        "copy_gate_tdm4_lags_v6":     round(l5_bd["copy_gate_tdm4"]             * cg_rat_v6_v5,  4),
        "other_ctrl_sram_rom_wires":  round(l5_bd["hash_ctrl"] + l5_bd["emb_tdm4"] + l5_bd["exp_ac_ctrl"] + l5_bd["sram_8t"] + l5_bd["rom"] + l5_bd["top_m4_m7_grt_wires_18x"], 4),
    }
    e_v6_p408_070v = sum(v6_p408_bd.values())
    e_v5_p408_070v = p408_fc["lags_real_2m"]["e_per_byte_nj_070v_w2skip"]

    # Also Sync-anchored chip-wide dynamic & leakage multipliers (direct 3D .spef ratios vs Sync 4.550 nJ/B):
    # Sync 3-island energy = 0.8676 (rr) + 0.9290 (rn) + 0.5879 (cm) = 2.3845 nJ/B
    # v6 3-island ratio vs Sync = v5_nm_ratio * weighted_v6_v5_nm_reduction!
    v5_3isl_sum = nm_v5["blk_row_rescale_lags"]["total_chip_e_tok_070_rtz_pj"] + nm_v5["blk_rmsnorm_lags"]["total_chip_e_tok_070_rtz_pj"] + nm_v5["blk_conv_mingru_lags"]["total_chip_e_tok_070_rtz_pj"]
    v6_3isl_sum = (nm_v6["blk_row_rescale_lags_v6"]["total_chip_e_tok_070_real_nj"] + nm_v6["blk_rmsnorm_lags_v6"]["total_chip_e_tok_070_real_nj"] + nm_v6["blk_conv_mingru_lags_v6"]["total_chip_e_tok_070_real_nj"]) * 1000.0
    nm_v6_e_rat = pg_v5["final_chip_multipliers"]["nm_e_rat"] * (v6_3isl_sum / v5_3isl_sum)

    # Leakage ratio across the 3 NM islands + copy_gate + relu2 + matrix:
    v5_nm_lk = 167 * nm_v5["blk_row_rescale_lags"]["leakage_070v_uW"] + 132 * nm_v5["blk_rmsnorm_lags"]["leakage_070v_uW"] + 36 * nm_v5["blk_conv_mingru_lags"]["leakage_070v_uW"]
    v6_nm_lk = 167 * nm_v6["blk_row_rescale_lags_v6"]["leakage_070v_uW"] + 132 * nm_v6["blk_rmsnorm_lags_v6"]["leakage_070v_uW"] + 36 * nm_v6["blk_conv_mingru_lags_v6"]["leakage_070v_uW"]
    nm_v6_lk_rat = 0.920 * (v6_nm_lk / v5_nm_lk)

    mat_frac = s_bd["unrolled_mirror1f_2.03M"] / e0_sync
    nm_frac  = (s_bd["row_rescale_v5po_spef"] + s_bd["rmsnorm_subln_quant"] + s_bd["conv_mingru"]) / e0_sync
    cg_frac  = s_bd["copy_gate_tdm4"] / e0_sync
    r2_frac  = s_bd["relu2_ffn"] / e0_sync
    oth_frac = 1.0 - mat_frac - nm_frac - cg_frac - r2_frac

    fc_v6_e_mult = (
        mat_frac * mat_v6_rat
        + nm_frac * nm_v6_e_rat
        + cg_frac * cg_rat_v6_v5
        + r2_frac * (nm_v6["blk_relu2_lags_v6"]["total_chip_e_tok_070_real_nj"] / s_bd["relu2_ffn"])
        + oth_frac * 1.02
    )
    cg_lk_rat = nm_v6["blk_copy_gate_tdm4_lags_v6"]["leakage_070v_uW"] / v5_cg_lk_uW
    fc_v6_lk_mult = (
        mat_frac * mat_v6_lk_rat
        + nm_frac * nm_v6_lk_rat
        + cg_frac * cg_lk_rat
        + (r2_frac + oth_frac) * 1.00
    )

    print("\n=== 2. FULL-CHIP 0.70V ENERGY & DIE DELTA (LAGS v5 -> LAGS v6) ===")
    print(f"  Pane %408 0.70V basis: LAGS v5 = {e_v5_p408_070v:.3f} nJ/B -> LAGS v6 = {e_v6_p408_070v:.3f} nJ/B ({e_v6_p408_070v - e_v5_p408_070v:+.3f} nJ/B, {(e_v6_p408_070v/e_v5_p408_070v - 1)*100:+.1f}%!)")
    print(f"  Sync-anchored (4.550 nJ/B): E_dyn_mult = {fc_v6_e_mult:.4f}x ({(fc_v6_e_mult-1)*100:+.1f}% vs Sync!!, vs v5 1.0515x!) | Leak_mult = {fc_v6_lk_mult:.4f}x (vs v5 0.9064x!)")
    print(f"    w1_v6={w1_v6_rat:.3f}x, w2_v6={w2_v6_rat:.3f}x -> Matrix={mat_v6_rat:.3f}x | 3-NM={nm_v6_e_rat:.3f}x | copy_gate={cg_rat_v6_v5:.3f}x")
    print(f"  Macro die delta (v5 -> v6) = {tot_die_delta_mm2:+.4f} mm^2 (estimated top-level die w/ 1.22x halo: {tot_die_delta_mm2*1.22:+.4f} mm^2!)")

    # 3. Unified Full-Chip LAGS v6 Energy-vs-Performance @ 0.40V & 0.36V (Mix_SLVT15_LVT85, 25/55/85C)!
    sp_map = {0.40: 1.95, 0.36: 2.25}
    lk_mix = [(0.15, "SLVT"), (0.85, "LVT")]
    fc_v6_res = {"same_vdd_040v": {}, "iso_tput_036v": {}}
    print("\n=== 3. UNIFIED FULL-CHIP LAGS v6 ENERGY-VS-PERF (Mix_SLVT15_LVT85, U = 100%) ===")
    for tc in (25, 55, 85):
        for v, tag in ((0.40, "same_vdd_040v"), (0.36, "iso_tput_036v")):
            rn = mc_grid[f"matrix_488t|SLVT|{tc}|{v:.2f}"]["nom"]
            r55 = mc_grid[f"matrix_488t|SLVT|55|{v:.2f}"]
            mcm = r55["mc_mu3s_ps"] / max(1.0, r55["nom"]["td_ps"])
            tput_s = ((1e6 / (1517.0 * (rn["td_ps"] / ref_s["td_ps"]))) / 4.0) / mcm
            v_sc = ((v / 0.70) ** 2) * (1.03 if v < 0.45 else 1.0)
            lk_r = sum(fr * (mc_grid[f"matrix_488t|{lv}|{tc}|{v:.2f}"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]) for fr, lv in lk_mix)
            e_s = e0_sync * v_sc + (plk0_sync * lk_r / (tput_s * 1e6)) * 1e9
            tput_l = tput_s * sp_map[v]
            e_l6 = e0_sync * fc_v6_e_mult * v_sc + (plk0_sync * fc_v6_lk_mult * lk_r / (tput_l * 1e6)) * 1e9
            e_l5 = pg_v5["final_fullchip_mix_slvt15_lvt85"][tag][str(tc)]["lags_nj"]
            fc_v6_res[tag][str(tc)] = {
                "sync_nj": round(e_s, 3), "sync_tput": round(tput_s, 1),
                "lags_v5_nj": e_l5, "lags_v6_nj": round(e_l6, 3), "lags_tput": round(tput_l, 1),
                "vs_sync_pct": round((e_l6 / e_s - 1.0) * 100.0, 1),
                "vs_v5_pct": round((e_l6 / e_l5 - 1.0) * 100.0, 1),
            }
        s40 = fc_v6_res["same_vdd_040v"][str(tc)]
        l36 = fc_v6_res["iso_tput_036v"][str(tc)]
        d_iso_sync = (l36["lags_v6_nj"] / s40["sync_nj"] - 1.0) * 100.0
        print(
            f"  T={tc:2d}C | Fixed 0.40V (1.95x tput): Sync={s40['sync_nj']:.3f} -> LAGS v5={s40['lags_v5_nj']:.3f} -> "
            f"LAGS v6={s40['lags_v6_nj']:.3f} nJ/B ({s40['vs_sync_pct']:+5.1f}% vs Sync, {s40['vs_v5_pct']:+5.1f}% vs v5!) | "
            f"Iso-Tput 0.36V: LAGS v6={l36['lags_v6_nj']:.3f} nJ/B ({d_iso_sync:+5.1f}% vs 0.40V Sync, {l36['lags_tput']:4.1f} MB/s)"
        )

    # 4. Updated Per-Module PG_HDR_16F_CUST Breakeven & Chip Wake Energy (7 hardened LAGS v6 modules)!
    HDR_AREA_UM2 = pg_gds["area_um2"]
    E_WAKE_HDR_040V_FJ = 2.759
    mods_v6 = [
        ("w1_v6_lags_trim_32x288",     mg_v6["w1_v6_lags_trim_32x288"]["active_area_um2"],     mg_v6["w1_v6_lags_trim_32x288"]["leakage_070v_uW"],     113),
        ("w2_v6_lags_chunk32_skip",    mg_v6["w2_v6_lags_chunk32_skip"]["active_area_um2"],    mg_v6["w2_v6_lags_chunk32_skip"]["leakage_070v_uW"],    113),
        ("blk_row_rescale_lags_v6",    nm_v6["blk_row_rescale_lags_v6"]["active_area_um2"],    nm_v6["blk_row_rescale_lags_v6"]["leakage_070v_uW"],    167),
        ("blk_rmsnorm_lags_v6",        nm_v6["blk_rmsnorm_lags_v6"]["active_area_um2"],        nm_v6["blk_rmsnorm_lags_v6"]["leakage_070v_uW"],        132),
        ("blk_conv_mingru_lags_v6",    nm_v6["blk_conv_mingru_lags_v6"]["active_area_um2"],    nm_v6["blk_conv_mingru_lags_v6"]["leakage_070v_uW"],     36),
        ("blk_relu2_lags_v6",          nm_v6["blk_relu2_lags_v6"]["active_area_um2"],          nm_v6["blk_relu2_lags_v6"]["leakage_070v_uW"],          70),
        ("blk_copy_gate_tdm4_lags_v6", nm_v6["blk_copy_gate_tdm4_lags_v6"]["active_area_um2"], nm_v6["blk_copy_gate_tdm4_lags_v6"]["leakage_070v_uW"],  9),
    ]
    pg_v6_map = {}
    tot_hdr_v6 = 0
    tot_wake_040v_nj = 0.0
    print("\n=== 4. UPDATED PER-MODULE PG_HDR_16F_CUST BREAKEVEN (Mix_SLVT15_LVT85 @ 0.40V) ===")
    for tc in (25, 55, 85):
        lk_r = sum(fr * (mc_grid[f"matrix_488t|{lv}|{tc}|0.40"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]) for fr, lv in lk_mix)
        rn = mc_grid[f"matrix_488t|SLVT|{tc}|0.40"]["nom"]
        r55 = mc_grid["matrix_488t|SLVT|55|0.40"]
        mcm = r55["mc_mu3s_ps"] / max(1.0, r55["nom"]["td_ps"])
        t_stage = (4.0 * 1517.0 * (rn["td_ps"] / ref_s["td_ps"]) * mcm * 1e-3) / 1.95
        pg_v6_map[str(tc)] = {}
        for mn, act_a, lk0, ni in mods_v6:
            n_pmos = (lk0 / 0.671) * 48000.0
            n_hdr = max(8, int(math.ceil(0.10 * n_pmos / 16.0)))
            e_wk = n_hdr * E_WAKE_HDR_040V_FJ * 1e-3
            p_lk = lk0 * lk_r
            t_be = (e_wk / max(1e-9, p_lk * (1.0 - 1.0 / 165.0))) * 1000.0
            d_be = 1.0 + t_be / t_stage
            pg_v6_map[str(tc)][mn] = {
                "n_hdr": n_hdr, "hdr_area_pct": round(n_hdr * HDR_AREA_UM2 / act_a * 100.0, 2),
                "e_wake_pj": round(e_wk, 4), "t_be_ns": round(t_be, 1),
                "d_be": round(d_be, 2), "u_be_pct": round(100.0 / d_be, 1),
            }
            if tc == 55:
                tot_hdr_v6 += n_hdr * ni
                tot_wake_040v_nj += e_wk * ni * 1e-3
    for mn, _, _, ni in mods_v6:
        r25, r55, r85 = pg_v6_map["25"][mn], pg_v6_map["55"][mn], pg_v6_map["85"][mn]
        print(
            f"  {mn:26s} (x{ni:3d}) | hdr={r55['n_hdr']:3d} (+{r55['hdr_area_pct']:4.2f}%A) | E_wk={r55['e_wake_pj']:.3f}pJ | "
            f"t_be={r25['t_be_ns']:5.0f}/{r55['t_be_ns']:3.0f}/{r85['t_be_ns']:2.0f}ns | D_be={r25['d_be']:4.1f}/{r55['d_be']:3.1f}/{r85['d_be']:3.1f}"
        )
    v5_wake_nj = pg_v5["final_chip_multipliers"]["chip_pg_wake_040v_nj"]
    print(f"  Total chip PG_HDR_16F_CUST (7 families) = {tot_hdr_v6:,d} hdrs | Wake @ 0.40V = {tot_wake_040v_nj:.3f} nJ/B (v5 6-family was {v5_wake_nj:.3f} nJ/B -> {(tot_wake_040v_nj/v5_wake_nj-1)*100:+.1f}% even INCLUDING copy_gate!)")

    out = {
        "quad_gds_and_mc": quad_mc,
        "macro_v5_to_v6_comparison": macro_cmp,
        "ip1_gdn_4a_v6": mg_v6["IP1_GDN_4a_Lat2P_BS1b_v6"],
        "p408_070v_breakdown_nj": v6_p408_bd,
        "p408_070v_total_nj": round(e_v6_p408_070v, 4),
        "p408_070v_delta_vs_v5_nj": round(e_v6_p408_070v - e_v5_p408_070v, 4),
        "macro_die_delta_mm2": round(tot_die_delta_mm2, 4),
        "v6_chip_multipliers_vs_sync": {
            "w1_v6_e_rat": round(w1_v6_rat, 4), "w2_v6_e_rat": round(w2_v6_rat, 4),
            "blended_matrix_e_rat": round(mat_v6_rat, 4), "nm_3isl_e_rat": round(nm_v6_e_rat, 4),
            "copy_gate_e_rat": round(cg_rat_v6_v5, 4),
            "fc_e_mult_v6": round(fc_v6_e_mult, 4), "fc_lk_mult_v6": round(fc_v6_lk_mult, 4),
        },
        "fullchip_mix_slvt15_lvt85": fc_v6_res,
        "pg_breakeven_040v_mix": pg_v6_map,
        "chip_pg_hdr_total_v6": tot_hdr_v6,
        "chip_pg_wake_040v_nj_v6": round(tot_wake_040v_nj, 4),
    }
    out_p = RESULTS / "v6_lags_fullchip_summary.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
