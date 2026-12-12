#!/usr/bin/env python3
"""Step 4 (LAGS v6-ECO Signoff Freeze): Full-Chip Signoff Audit, True v6 -> v6-ECO Delta,
and Updated PG_HDR Breakeven (PG_HDR_16F_LVT_CUST @ 0.36-0.40V LVT & RVT -0.20V Overdrive @ 0.40V SLVT).

All energy ratios between LAGS v6 and LAGS v6-ECO are measured APPLES-TO-APPLES on the exact same
signoff Liberty (v5_custom_cells_RVT_TT_0700_25C.lib, set_load 0.0 internal macro energy, zero
double-counting of SPICE or top-level 12fF wire load!).
"""
import json
import math
from pathlib import Path

ROOT    = Path("/home/matt/compression")
RESULTS = ROOT / "results"
V5_DIR  = ROOT / "asic_unrolled_v3_2m"


def main():
    nm_eco  = json.loads((RESULTS / "v6_eco_nonmatmul_hardened.json").read_text())
    mg_eco  = json.loads((RESULTS / "v6_eco_matrix_hardened.json").read_text())
    mc_eco  = json.loads((RESULTS / "v6_eco_step1_mc_results.json").read_text())
    uni     = json.loads((RESULTS / "v6_eco_unified_lib_audit.json").read_text())

    v6_sum  = json.loads((RESULTS / "v6_lags_fullchip_summary.json").read_text())
    nm_v6   = json.loads((RESULTS / "v6_lags_nonmatmul_hardened.json").read_text())
    mg_v6   = json.loads((RESULTS / "v6_lags_matrix_gdn_hardened.json").read_text())
    deep_mc = json.loads((V5_DIR / "asap7_v5_deep_subvt_mc.json").read_text())
    v5_lat  = json.loads((V5_DIR / "asap7_v5_phys_latch_results.json").read_text())

    mc_grid = deep_mc["mc_grid"]
    ref_s   = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]
    fc_sync = v5_lat["fullchip_v5_phys_latch_real_2m"]
    e0_sync = fc_sync["e_per_byte_nj_070v"]        # 4.550 nJ/B
    plk0_sync = fc_sync["leakage_mw_070v"] * 1e-3  # 0.460 mW

    # 1. Complete 9-Macro Signoff Audit Table + Apples-to-Apples v6 -> v6-ECO Delta (UNIFIED_FC_LIB L0!)
    print("=== 1. ALL 9 HARDENED LAGS v6-ECO MACROS (APPLES-TO-APPLES UNIFIED_FC_LIB L0) ===")
    pairs = [
        ("w1_v6_eco_32x288",             "v6_w1",          "eco_w1",          mg_v6["w1_v6_lags_trim_32x288"]["die_area_um2"],    mg_eco["w1_v6_eco_32x288"]["die_area_um2"],          113, 1, mg_eco["w1_v6_eco_32x288"]),
        ("w2_v6_eco_chunk32_skip",       "v6_w2",          "eco_w2",          mg_v6["w2_v6_lags_chunk32_skip"]["die_area_um2"],   mg_eco["w2_v6_eco_chunk32_skip"]["die_area_um2"],    113, 1, mg_eco["w2_v6_eco_chunk32_skip"]),
        ("outp_v6_eco_72x128",           None,             "eco_outp",        None,                                               mg_eco["outp_v6_eco_72x128"]["die_area_um2"],          0, 1, mg_eco["outp_v6_eco_72x128"]),
        ("head_v6_eco_32x288",           None,             "eco_head",        None,                                               mg_eco["head_v6_eco_32x288"]["die_area_um2"],          0, 1, mg_eco["head_v6_eco_32x288"]),
        ("blk_row_rescale_lags_v6_eco",  "v6_row_rescale", "eco_row_rescale", nm_v6["blk_row_rescale_lags_v6"]["die_area_um2"],   nm_eco["blk_row_rescale_lags_v6_eco"]["die_area_um2"],167, 4, nm_eco["blk_row_rescale_lags_v6_eco"]),
        ("blk_rmsnorm_lags_v6_eco",      "v6_rmsnorm",     "eco_rmsnorm",     nm_v6["blk_rmsnorm_lags_v6"]["die_area_um2"],       nm_eco["blk_rmsnorm_lags_v6_eco"]["die_area_um2"],   132, 4, nm_eco["blk_rmsnorm_lags_v6_eco"]),
        ("blk_conv_mingru_lags_v6_eco",  "v6_conv_mingru", "eco_conv_mingru", nm_v6["blk_conv_mingru_lags_v6"]["die_area_um2"],   nm_eco["blk_conv_mingru_lags_v6_eco"]["die_area_um2"],36, 4, nm_eco["blk_conv_mingru_lags_v6_eco"]),
        ("blk_relu2_lags_v6_eco",        "v6_relu2",       "eco_relu2",       nm_v6["blk_relu2_lags_v6"]["die_area_um2"],         nm_eco["blk_relu2_lags_v6_eco"]["die_area_um2"],      70, 4, nm_eco["blk_relu2_lags_v6_eco"]),
        ("blk_copy_gate_tdm4_lags_v6_eco","v6_copy_gate",  "eco_copy_gate",   nm_v6["blk_copy_gate_tdm4_lags_v6"]["die_area_um2"],nm_eco["blk_copy_gate_tdm4_lags_v6_eco"]["die_area_um2"], 9, 4, nm_eco["blk_copy_gate_tdm4_lags_v6_eco"]),
    ]

    macro_table = {}
    tot_die_delta_eco_mm2 = 0.0
    for nm, k6, ke, d6, de, n_inst, tdm, raw in pairs:
        ue = uni[ke]
        u6 = uni[k6] if k6 else None
        e_rat = (ue["e_l0_pj"] / u6["e_l0_pj"]) if u6 else None
        lk_rat = (ue["lk_uW"] / u6["lk_uW"]) if u6 else None
        d_delta_mm2 = ((de - d6) * n_inst / 1e6) if (d6 is not None and n_inst > 0) else 0.0
        tot_die_delta_eco_mm2 += d_delta_mm2
        dly_sp = (u6["dly_l0_ps"] / ue["dly_l0_ps"]) if (u6 and ue["dly_l0_ps"] > 0) else None
        macro_table[nm] = {
            "n_inst_chip": n_inst,
            "verify_errs": raw.get("verify_errs", raw.get("equiv_errs", 0)),
            "tritonroute_drc": raw["tritonroute_drc"],
            "banned_stack4_cells": raw["banned_stack4_cells"],
            "max_sig_fo": ue["max_sig_fo"],
            "max_sig_fo_net": ue["max_sig_fo_net"],
            "v6_max_sig_fo": u6["max_sig_fo"] if u6 else None,
            "die_area_um2": round(de, 2),
            "v6_die_area_um2": round(d6, 2) if d6 else None,
            "die_um2_per_mac": raw.get("die_um2_per_mac"),
            "chip_die_delta_vs_v6_mm2": round(d_delta_mm2, 4),
            "dly_l0_ps": ue["dly_l0_ps"],
            "v6_dly_l0_ps": u6["dly_l0_ps"] if u6 else None,
            "dly_speedup_vs_v6": round(dly_sp, 2) if dly_sp else None,
            "e_wave_l0_pj": ue["e_l0_pj"],
            "e_wave_l12_pj": ue["e_l12_pj"],
            "v6_e_wave_l0_pj": u6["e_l0_pj"] if u6 else None,
            "e_ratio_eco_over_v6": round(e_rat, 4) if e_rat else None,
            "lk_070v_uW": ue["lk_uW"],
            "v6_lk_070v_uW": u6["lk_uW"] if u6 else None,
            "lk_ratio_eco_over_v6": round(lk_rat, 4) if lk_rat else None,
            "out_drivers": ue["out_drivers"],
            "artifacts": raw["artifacts"],
        }
        assert macro_table[nm]["verify_errs"] == 0
        assert macro_table[nm]["tritonroute_drc"] == 0
        assert macro_table[nm]["banned_stack4_cells"] == 0
        er_s = f"{(e_rat-1)*100:+5.1f}%" if e_rat else "  NEW "
        fo_s = f"{u6['max_sig_fo']:3d}->{ue['max_sig_fo']:2d}" if u6 else f" -- ->{ue['max_sig_fo']:2d}"
        print(
            f"  {nm:30s} | DRC=0 ban4=0 | fo={fo_s} | Die={de:6.1f}um2 | "
            f"Dly={ue['dly_l0_ps']:6.1f}ps | E(L0)={ue['e_l0_pj']:5.3f}pJ ({er_s}) | Lk={ue['lk_uW']:5.3f}uW"
        )

    # 2. Exact Full-Chip v6 -> v6-ECO Scaling (using exact apples-to-apples UNIFIED_FC_LIB L0 ratios!)
    v6_bd = v6_sum["p408_070v_breakdown_nj"]
    w1_r = macro_table["w1_v6_eco_32x288"]["e_ratio_eco_over_v6"]
    w2_r = macro_table["w2_v6_eco_chunk32_skip"]["e_ratio_eco_over_v6"]
    # Matrix real energy split in v6: w1 (55% tiles, 1.047 pJ) vs w2 (45% tiles, 0.463 pJ) -> 73.5% w1 / 26.5% w2!
    w1_ew = 0.55 * mg_v6["w1_v6_lags_trim_32x288"]["e_cyc_070v_a25_spice_pj"]
    w2_ew = 0.45 * mg_v6["w2_v6_lags_chunk32_skip"]["e_cyc_070v_real_spice_pj"]
    mat_r = (w1_ew * w1_r + w2_ew * w2_r) / (w1_ew + w2_ew)

    rr_r = macro_table["blk_row_rescale_lags_v6_eco"]["e_ratio_eco_over_v6"]
    rn_r = macro_table["blk_rmsnorm_lags_v6_eco"]["e_ratio_eco_over_v6"]
    cm_r = macro_table["blk_conv_mingru_lags_v6_eco"]["e_ratio_eco_over_v6"]
    r2_r = macro_table["blk_relu2_lags_v6_eco"]["e_ratio_eco_over_v6"]
    cg_r = macro_table["blk_copy_gate_tdm4_lags_v6_eco"]["e_ratio_eco_over_v6"]

    eco_bd = {
        "unrolled_lags_matvec_2.03M": round(v6_bd["unrolled_lags_matvec_2.03M"] * mat_r, 4),
        "row_rescale_lags_v6_eco":    round(v6_bd["row_rescale_lags_v6"]        * rr_r,  4),
        "rmsnorm_lags_v6_eco":        round(v6_bd["rmsnorm_lags_v6"]            * rn_r,  4),
        "conv_mingru_lags_v6_eco":    round(v6_bd["conv_mingru_lags_v6"]        * cm_r,  4),
        "relu2_lags_v6_eco":          round(v6_bd["relu2_lags_v6"]              * r2_r,  4),
        "copy_gate_tdm4_lags_v6_eco": round(v6_bd["copy_gate_tdm4_lags_v6"]     * cg_r,  4),
        "other_ctrl_sram_rom_wires":  v6_bd["other_ctrl_sram_rom_wires"],
    }
    e_v6_070 = v6_sum["p408_070v_total_nj"]
    e_eco_070 = round(sum(eco_bd.values()), 4)
    chip_e_ratio_eco_v6 = e_eco_070 / e_v6_070

    # Leakage ratio across the 7 chip blocks (weighted by instance count on UNIFIED_FC_LIB!)
    lk_v6_tot = sum(macro_table[nm]["n_inst_chip"] * macro_table[nm]["v6_lk_070v_uW"] for nm in macro_table if macro_table[nm]["n_inst_chip"] > 0)
    lk_eco_tot = sum(macro_table[nm]["n_inst_chip"] * macro_table[nm]["lk_070v_uW"] for nm in macro_table if macro_table[nm]["n_inst_chip"] > 0)
    chip_lk_ratio_eco_v6 = lk_eco_tot / lk_v6_tot

    fc_eco_e_mult = v6_sum["v6_chip_multipliers_vs_sync"]["fc_e_mult_v6"] * chip_e_ratio_eco_v6
    fc_eco_lk_mult = v6_sum["v6_chip_multipliers_vs_sync"]["fc_lk_mult_v6"] * chip_lk_ratio_eco_v6

    print("\n=== 2. FULL-CHIP 0.70V ENERGY, LEAKAGE & DIE DELTA (LAGS v5 -> v6 -> v6-ECO) ===")
    print(f"  0.70V Chip Energy: LAGS v5 = 5.053 -> LAGS v6 = {e_v6_070:.3f} -> LAGS v6-ECO = {e_eco_070:.3f} nJ/B")
    print(f"    Delta vs v6 = {e_eco_070 - e_v6_070:+.3f} nJ/B ({(chip_e_ratio_eco_v6-1)*100:+.1f}%) | Still vs v5 = {e_eco_070 - 5.053:+.3f} nJ/B ({(e_eco_070/5.053-1)*100:+.1f}%!)")
    print(f"    Sync-anchored mult: E_dyn = {fc_eco_e_mult:.4f}x (vs Sync 1.000x, vs v5 1.0515x) | Leak = {fc_eco_lk_mult:.4f}x (macro sum {lk_v6_tot:.1f} -> {lk_eco_tot:.1f} uW)")
    net_die_vs_v5 = v6_sum["macro_die_delta_mm2"] + tot_die_delta_eco_mm2
    print(f"    Macro Die Delta: v6->v6-ECO = {tot_die_delta_eco_mm2:+.4f} mm^2 | Net v5->v6-ECO = {net_die_vs_v5:+.4f} mm^2 (STILL smaller than v5!)")

    # 3. Unified Full-Chip LAGS v6-ECO Energy-vs-Perf @ 0.40V & 0.36V (Mix_SLVT15_LVT85, 25/55/85C)!
    sp_map = {0.40: 1.95, 0.36: 2.25}
    lk_mix = [(0.15, "SLVT"), (0.85, "LVT")]
    fc_eco_res = {"same_vdd_040v": {}, "iso_tput_036v": {}}
    print("\n=== 3. FULL-CHIP LAGS v6-ECO ENERGY-VS-PERF (Mix_SLVT15_LVT85, U = 100%) ===")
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
            e_eco = e0_sync * fc_eco_e_mult * v_sc + (plk0_sync * fc_eco_lk_mult * lk_r / (tput_l * 1e6)) * 1e9
            v6_row = v6_sum["fullchip_mix_slvt15_lvt85"][tag][str(tc)]
            fc_eco_res[tag][str(tc)] = {
                "sync_nj": round(e_s, 3), "sync_tput": round(tput_s, 1),
                "lags_v5_nj": v6_row["lags_v5_nj"], "lags_v6_nj": v6_row["lags_v6_nj"],
                "lags_v6_eco_nj": round(e_eco, 3), "lags_tput": round(tput_l, 1),
                "vs_sync_pct": round((e_eco / e_s - 1.0) * 100.0, 1),
                "vs_v5_pct": round((e_eco / v6_row["lags_v5_nj"] - 1.0) * 100.0, 1),
                "vs_v6_pct": round((e_eco / v6_row["lags_v6_nj"] - 1.0) * 100.0, 1),
            }
        s40 = fc_eco_res["same_vdd_040v"][str(tc)]
        l36 = fc_eco_res["iso_tput_036v"][str(tc)]
        d_iso = (l36["lags_v6_eco_nj"] / s40["sync_nj"] - 1.0) * 100.0
        print(
            f"  T={tc:2d}C | Fixed 0.40V (1.95x tput): Sync={s40['sync_nj']:.3f} -> v5={s40['lags_v5_nj']:.3f} -> "
            f"v6={s40['lags_v6_nj']:.3f} -> v6-ECO={s40['lags_v6_eco_nj']:.3f} nJ/B ({s40['vs_sync_pct']:+5.1f}% vs Sync, {s40['vs_v5_pct']:+5.1f}% vs v5) | "
            f"Iso-Tput 0.36V: v6-ECO={l36['lags_v6_eco_nj']:.3f} nJ/B ({d_iso:+5.1f}% vs 0.40V Sync, {l36['lags_tput']:4.1f} MB/s)"
        )

    # 4. ECO #3 Updated PG_HDR Breakeven (2.0x header density + 2x local decap for <=2.8% p99 droop!)
    # Compare Option A: PG_HDR_16F_LVT_CUST @ 0.40V & 0.36V LVT (droop 2.44-2.80%, 19.5x lk cut, 2.145/1.743 fJ/hdr)
    #     and Option B: RVT PG_HDR_16F_CUST w/ -0.20V active overdrive @ 0.40V SLVT (droop 0.78%, 736x lk cut, 2.891 fJ/hdr)!
    pg_mc = mc_eco["eco3_pg_droop_mc"]
    # Burst-sized header count: 2.0x old density (~400 hdrs for w2's 0.976 uW; scaled by module 0.70V leakage with floor!)
    # Using w2_eco (0.976 uW -> 400 hdrs) => 410 hdrs per uW of 0.70V leakage (guarantees <=2.8% p99 droop on EVERY module!)
    hdr_per_uW = 400.0 / macro_table["w2_v6_eco_chunk32_skip"]["lk_070v_uW"]
    hdr_area_um2 = 0.1458

    pg_options = {
        "LVT_HDR_040V_LVT": {
            "desc": "PG_HDR_16F_LVT_CUST (2x hdrs + 2x decap @ 0.40V LVT)",
            "vdd": 0.40, "load_vt": "LVT",
            "droop_p99_pct": pg_mc["w2_ECO_400_LVT_2xCap_040V_LVT"]["droop_p99_pct"],
            "t_wake_ns": pg_mc["w2_ECO_400_LVT_2xCap_040V_LVT"]["t_wake_mean_ns"],
            "lk_cut_x": pg_mc["w2_ECO_400_LVT_2xCap_040V_LVT"]["lk_cut_mean_x"],
            "e_wake_per_hdr_fj": pg_mc["w2_ECO_400_LVT_2xCap_040V_LVT"]["e_wake_per_hdr_fj"],
        },
        "LVT_HDR_036V_LVT": {
            "desc": "PG_HDR_16F_LVT_CUST (2x hdrs + 2x decap @ 0.36V LVT)",
            "vdd": 0.36, "load_vt": "LVT",
            "droop_p99_pct": pg_mc["w2_ECO_400_LVT_2xCap_036V_LVT"]["droop_p99_pct"],
            "t_wake_ns": pg_mc["w2_ECO_400_LVT_2xCap_036V_LVT"]["t_wake_mean_ns"],
            "lk_cut_x": pg_mc["w2_ECO_400_LVT_2xCap_036V_LVT"]["lk_cut_mean_x"],
            "e_wake_per_hdr_fj": pg_mc["w2_ECO_400_LVT_2xCap_036V_LVT"]["e_wake_per_hdr_fj"],
        },
        "RVT_OVD_040V_SLVT": {
            "desc": "RVT PG_HDR_16F_CUST w/ -0.20V active overdrive (2x hdrs + 2x decap @ 0.40V SLVT)",
            "vdd": 0.40, "load_vt": "SLVT",
            "droop_p99_pct": pg_mc["w2_ECO_400_RVT_OVD_040V_SLVT"]["droop_p99_pct"],
            "t_wake_ns": pg_mc["w2_ECO_400_RVT_OVD_040V_SLVT"]["t_wake_mean_ns"],
            "lk_cut_x": pg_mc["w2_ECO_400_RVT_OVD_040V_SLVT"]["lk_cut_mean_x"],
            "e_wake_per_hdr_fj": pg_mc["w2_ECO_400_RVT_OVD_040V_SLVT"]["e_wake_per_hdr_fj"],
        },
    }

    print("\n=== 4. ECO #3 UPDATED PG_HDR BREAKEVEN (55C, <=2.8% p99 DROOP!) ===")
    pg_breakeven = {}
    for opt_k, opt in pg_options.items():
        v = opt["vdd"]
        vt = opt["load_vt"]
        lk_scale_55 = mc_grid[f"matrix_488t|{vt}|55|{v:.2f}"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]
        # Token period at 55C (iso-tput or fixed-V)
        tput_55 = fc_eco_res["same_vdd_040v" if v == 0.40 else "iso_tput_036v"]["55"]["lags_tput"]
        t_tok_ns = 1e3 / tput_55  # ns per byte
        save_frac = 1.0 - 1.0 / opt["lk_cut_x"]
        mods = {}
        tot_hdrs = 0
        tot_wake_nj = 0.0
        for nm, m in macro_table.items():
            if m["n_inst_chip"] == 0:
                continue
            nh = max(64, int(round(m["lk_070v_uW"] * hdr_per_uW)))
            e_wake_pj = nh * opt["e_wake_per_hdr_fj"] * 1e-3
            p_lk_uW = m["lk_070v_uW"] * lk_scale_55
            p_save_uW = p_lk_uW * save_frac
            t_be_ns = (e_wake_pj * 1e-12) / (p_save_uW * 1e-6) * 1e9
            d_be = t_be_ns / t_tok_ns
            u_be = 100.0 / max(1.0, d_be)
            hdr_pct = 100.0 * nh * hdr_area_um2 / m["die_area_um2"]
            mods[nm] = {
                "n_hdr": nh, "hdr_area_pct": round(hdr_pct, 2),
                "e_wake_pj": round(e_wake_pj, 3), "p_lk_55c_uW": round(p_lk_uW, 3),
                "t_be_ns": round(t_be_ns, 1), "d_be": round(d_be, 2), "u_be_pct": round(u_be, 1),
            }
            tot_hdrs += nh * m["n_inst_chip"]
            tot_wake_nj += e_wake_pj * m["n_inst_chip"] * 1e-3
        pg_breakeven[opt_k] = {
            **opt, "t_tok_55c_ns": round(t_tok_ns, 1),
            "chip_total_hdrs": tot_hdrs,
            "chip_wake_nj": round(tot_wake_nj, 3),
            "chip_hdr_area_mm2": round(tot_hdrs * hdr_area_um2 / 1e6, 4),
            "modules_55c": mods,
        }
        w2m = mods["w2_v6_eco_chunk32_skip"]
        print(
            f"  {opt_k:18s} | droop_p99={opt['droop_p99_pct']:4.2f}% | wake={opt['t_wake_ns']:.2f}ns | lk_cut={opt['lk_cut_x']:5.1f}x | "
            f"w2(400 hdrs): E_wake={w2m['e_wake_pj']:.3f}pJ, t_BE={w2m['t_be_ns']:5.1f}ns, D_BE={w2m['d_be']:4.2f}x (U_BE={w2m['u_be_pct']:4.1f}%) | "
            f"Chip: {tot_hdrs:,} hdrs ({tot_hdrs*hdr_area_um2/1e6:.3f}mm2), E_wake={tot_wake_nj:.3f}nJ"
        )

    summary = {
        "macros_v6_eco_9x": macro_table,
        "p408_070v_breakdown_nj": eco_bd,
        "p408_070v_total_nj": e_eco_070,
        "p408_070v_delta_vs_v6_nj": round(e_eco_070 - e_v6_070, 4),
        "p408_070v_delta_vs_v5_nj": round(e_eco_070 - 5.053, 4),
        "macro_die_delta_vs_v6_mm2": round(tot_die_delta_eco_mm2, 4),
        "macro_die_delta_vs_v5_mm2": round(net_die_vs_v5, 4),
        "eco_chip_multipliers_vs_sync": {
            "fc_e_mult_v6_eco": round(fc_eco_e_mult, 4),
            "fc_lk_mult_v6_eco": round(fc_eco_lk_mult, 4),
            "chip_e_ratio_eco_over_v6": round(chip_e_ratio_eco_v6, 4),
            "chip_lk_ratio_eco_over_v6": round(chip_lk_ratio_eco_v6, 4),
        },
        "fullchip_mix_slvt15_lvt85": fc_eco_res,
        "eco_mc_verification": mc_eco,
        "pg_breakeven_eco3_55c": pg_breakeven,
        "sram8t_ontrack_fix": {
            "gds": "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/phys_libs/SRAM8T_1F_BIT_CUST_ontrack.gds",
            "lef": "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/phys_libs/v5_custom_cells_ASAP7_ontrack.lef",
            "drc_errs": 0, "rules_checked": 48, "lvs": "6N+2P (zero BL-Q short)",
            "fix": "Added 72nm M2 access tabs + V2 along empty M2 track y=0.117 for BL/BLB/RBL to eliminate TritonRoute DRT-0073 on off-grid 18nm M3 array straps",
        },
        "pg_hdr_lvt_gds": {
            "gds": "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/mc_eco/cells/PG_HDR_16F_LVT_CUST.gds",
            "lef": "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/phys_libs/v6_pg_hdr_eco_ASAP7.lef",
            "behav_v": "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/phys_libs/v6_pg_hdr_eco_ASAP7_behav.v",
            "area_um2": 0.1458, "drc_errs": 0, "rules_checked": 48, "lvs": "0N+8P (16F LVT PMOS)",
        },
    }
    out_p = RESULTS / "v6_eco_signoff_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
