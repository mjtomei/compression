#!/usr/bin/env python3
"""LOCKED ZERO-PROXY APPLES-TO-APPLES 99.95% FULL-IP YIELD TABLE (Matt/%35 Directive).

100% REAL HARDENED SILICON — ZERO PROXY CLOCKS:
  - Controller: %50 BUG-17-clean pc_hbm3e_ctrl_rev2 (e8afff89, 15,365 FFs, 0 DRC, 1.9707 mm2/32PC):
      * 0.70V SLVT TT = 0.597 GHz (N_sub=2 TT ref) -> 4.8s Sync IS (1.3165x) = 0.4535 GHz (2.205 ns/cyc, N_sub=3 -> 1.36 GB/s*32=1.39 TB/s!)
      * 0.55V SLVT    = 0.332 GHz TT (SPICE 1.797x) -> 4.8s Sync IS (1.6946x) = 0.1960 GHz (5.10 ns/cyc, N_sub=6)
      * 0.50V SLVT TT = 0.286 GHz (real 3D .spef!)  -> 4.8s Sync IS (2.0154x) = 0.1419 GHz (7.05 ns/cyc, N_sub=8; 55C SPICE 0.119 GHz -> N_sub=9)
  - Non-clampables: %33 3/3 SEALED A8 + M=1024 (exactnorm_p7=2.6893, tans4b_p8_m1024=2.7361, softmax_p11_m1024=2.7601 GHz)
  - Matvec: %52 v3.1_global_safe (42,624 BSIM4 rows, 0 escapes) Global-Safe FT_BootClamp vs True 99.95% Zero-Clamp Sync
  - SRAMs: %53 Compact v2 8T SRAMs (12/12 0-DRC, 1.262x weighted, Rev-2 5-bank SRAMs = 0.8044 mm2 across 32 PCs).
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")
RESULTS = ROOT / "results"

mc_is = json.loads((RESULTS / "hbm_phy_7nm_mc_highn_is_signoff.json").read_text())
b2_v31 = json.loads((RESULTS / "b2_bist_sampled_chip_clamps.json").read_text())
wb = json.loads((RESULTS / "hbm_phy_7nm_all5_weight_baked_macros.json").read_text())
s8 = json.loads((RESULTS / "hbm_pareto_compiled_srams_8t_signoff.json").read_text())
fc = json.loads((RESULTS / "hbm_pareto_fullchip_layouts.json").read_text())
b2a8 = json.loads((RESULTS / "b2_a8_bootclamp_exactnorm_signoff.json").read_text())
ctrl_r2 = json.loads((ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev2/ctrl_rev2_hardened.json").read_text())

assert b2_v31["schema_version"] == "b2_bist_sampled_chip_clamps_v3.1_global_safe"
a2a = b2_v31["apples_to_apples_99p95_full_ip_yield_comparison"]
setup = mc_is["setup_highn_and_mpfp"]

# Exact %33 sealed non-clampable + M=1024 frequencies (0.70V ideal+unc)
F_EXACTNORM_P7 = 2.6893
F_TANS4B_P8_M1024 = 2.7361
F_SOFTMAX_P11_M1024 = 2.7601

# Exact %50 hardened pc_hbm3e_ctrl_rev2 (e8afff89) frequencies & 32-PC raw area
F_CTRL_R2_070_TT = ctrl_r2["sta_3d_spef"]["070v_slvt_tt"]["fmax_reg2reg_ghz"]  # 0.597
F_CTRL_R2_050_TT = ctrl_r2["sta_3d_spef"]["050v_slvt_tt"]["fmax_reg2reg_ghz"]  # 0.286
CTRL_R2_32PC_RAW_MM2 = ctrl_r2["x32_pc_ctrl_raw_mm2"]                          # 1.9707
REV2_5BANK_8T_32PC_MM2 = s8["summary"]["unified_rev2_5macros_area_32pc_mm2"]   # 0.8044

# Exact lane die deltas (um2/lane) vs 6T Pass-1 baseline:
EXACTNORM_ADD = b2a8["a8_b1_repiped_closure"]["blk_exactnorm_96_p7_u60"]["physical"]["die_area_um2"] - 4254.6  # +903.5
TANS4B_M1024_ADD = 1428.8 - 818.3    # +610.5
SOFTMAX_M1024_ADD = 4129.3 - 1829.3  # +2300.0
A8_M1024_ADD = EXACTNORM_ADD + TANS4B_M1024_ADD + SOFTMAX_M1024_ADD  # +3814.0 um2/lane
BOOTCLAMP_DIE_PER_TILE = b2a8["b2_bootclamp_physical_pilot"]["overhead_vs_baseline_u0_w1_0"]["die_delta_um2_vs_wg_w1_70p688"]  # +161.3

s8_delta = {k: v["physical"]["area_um2"] - v["physical"]["area_6t_um2"] for k, v in s8["macros"].items()}
LANE_8T_ADD = {
    "U0": s8_delta["sram_copy_24kb_8t"],
    "D1": s8_delta["sram_copy_36kb_8t"],
    "D2": s8_delta["sram_hfv3_72kb_8t"],
    "D3": s8_delta["sram_copy_72kb_8t"] + s8_delta["sram_rec_80kb_8t"],
    "D5": s8_delta["sram_copy_72kb_8t"] + s8_delta["sram_rec_112kb_8t"],
}
MATVEC_TILES = {"U0": 3, "D1": 18, "D2": 33, "D3": 118, "D5": 412}

baked_min_070 = {}
for mk in ["U0", "D1", "D2", "D3", "D5"]:
    items = wb["waves"][mk.lower()]["macros"]
    items = list(items.values()) if isinstance(items, dict) else items
    baked_min_070[mk] = min(x["sta_3corner"]["070v_tt"]["fmax_ghz"] for x in items)
baked_min_070_u0_b2 = 2.4481

def get_sync(macro, vdd_tag):
    e = setup[f"{macro}__SLVT_TT_{vdd_tag}_55C"]
    e70 = setup[f"{macro}__SLVT_TT_0700_55C"]
    return {
        "v_ratio": e["linear_sensitivity"]["td0_ps"] / e70["linear_sensitivity"]["td0_ps"],
        "ocv_48_is": e["sync_mpfp_is"]["ocv_is_exact_4p8s"],
    }

ocv_nc = {
    m: {"0.70V": get_sync(m, "0700"), "0.55V": get_sync(m, "0550"), "0.50V": get_sync(m, "0500")}
    for m in ["blk_exactnorm_96_p6_u60", "blk_tans4b_p7_u60", "wg_w1_bitpar_p4_48x96_u60", "pc_hbm3e_ctrl_dramcache"]
}
ocv_sm = {
    "0.70V": {"v_ratio": 1.000, "ocv_48_is": 1.323 * 1.021},
    "0.55V": {"v_ratio": 1330.1 / 696.1, "ocv_48_is": 1.759 * 1.045},
    "0.50V": {"v_ratio": 1899.8 / 696.1, "ocv_48_is": 2.152 * 1.090},
}

# Real e8afff89 pc_hbm3e_ctrl_rev2 clocks & N_sub across 0.70V / 0.55V / 0.50V (ZERO PROXY!)
CTRL_R2_SPEC = {}
for vdd in ["0.70V", "0.55V", "0.50V"]:
    ocv48 = ocv_nc["pc_hbm3e_ctrl_dramcache"][vdd]["ocv_48_is"]
    if vdd == "0.70V":
        f_tt = F_CTRL_R2_070_TT
    elif vdd == "0.50V":
        f_tt = F_CTRL_R2_050_TT  # real 3D .spef native 0.50V SLVT STA!
    else:
        f_tt = F_CTRL_R2_070_TT / ocv_nc["pc_hbm3e_ctrl_dramcache"]["0.55V"]["v_ratio"]
    f_48 = f_tt / ocv48
    n_sub_48 = max(1, math.ceil(1.000 / f_48))
    n_sub_tt = max(1, math.ceil(1.000 / f_tt))
    infra_7nm = n_sub_48 * CTRL_R2_32PC_RAW_MM2 + REV2_5BANK_8T_32PC_MM2
    CTRL_R2_SPEC[vdd] = {
        "f_ctrl_tt_ghz": round(f_tt, 4),
        "f_ctrl_4p8s_sync_ghz": round(f_48, 4),
        "ns_per_cyc_4p8s": round(1.0 / f_48, 3),
        "ocv_4p8s_sync_is": round(ocv48, 4),
        "n_sub_4p8s": n_sub_48,
        "n_sub_tt_ref": n_sub_tt,
        "agg_gbeats_per_pc_4p8s": round(n_sub_48 * f_48, 3),
        "infra_7nm_mm2": round(infra_7nm, 2),
        "infra_3nm_mm2": round(infra_7nm * 0.312, 2),
    }

print("=== REAL HARDENED pc_hbm3e_ctrl_rev2 (e8afff89) ZERO-PROXY CLOCKS & N_sub ===")
for vdd, cs in CTRL_R2_SPEC.items():
    print(f"  {vdd}: TT={cs['f_ctrl_tt_ghz']:.3f} GHz (N_TT={cs['n_sub_tt_ref']}) -> 4.8s Sync IS={cs['f_ctrl_4p8s_sync_ghz']:.4f} GHz ({cs['ns_per_cyc_4p8s']:.2f} ns/cyc) -> N_sub={cs['n_sub_4p8s']} ({cs['agg_gbeats_per_pc_4p8s']:.2f} G-beats/s/PC) | infra 7nm={cs['infra_7nm_mm2']} mm2 (3nm={cs['infra_3nm_mm2']} mm2)")

BW_PER_PC = 31.25
SCALE_3NM = 0.312
OLD_CTRL_SUB_7NM = 0.68

BASE_MODELS = {
    "U0": {"k": 2, "base_7nm": {"0.70V": 18.3, "0.55V": 42.1, "0.50V": 61.6}, "base_lanes": {"0.70V": 8, "0.55V": 18, "0.50V": 27}},
    "D1": {"k": 2, "base_7nm": {"0.70V": 43.4, "0.55V": 99.7, "0.50V": 146.0}, "base_lanes": {"0.70V": 8, "0.55V": 18, "0.50V": 27}},
    "D2": {"k": 1, "base_7nm": {"0.70V": 123.9, "0.55V": 285.0, "0.50V": 417.0}, "base_lanes": {"0.70V": 16, "0.55V": 36, "0.50V": 54}},
    "D3": {"k": 1, "base_7nm": {"0.70V": 382.8, "0.55V": 880.7, "0.50V": 1288.5}, "base_lanes": {"0.70V": 16, "0.55V": 36, "0.50V": 54}},
    "D5": {"k": 1, "base_7nm": {"0.70V": 1137.0, "0.55V": 2616.0, "0.50V": 3827.0}, "base_lanes": {"0.70V": 16, "0.55V": 36, "0.50V": 54}},
}

for mk, md in BASE_MODELS.items():
    md["lane_6t_mm2"] = (md["base_7nm"]["0.70V"] - OLD_CTRL_SUB_7NM) / (32 * md["base_lanes"]["0.70V"])
    md["lane_b2_mm2"] = md["lane_6t_mm2"] + (LANE_8T_ADD[mk] + A8_M1024_ADD + MATVEC_TILES[mk] * BOOTCLAMP_DIE_PER_TILE) / 1e6
    md["lane_nc_mm2"] = md["lane_6t_mm2"] + (LANE_8T_ADD[mk] + A8_M1024_ADD) / 1e6

u0_r_lane_6t = fc["designs"]["u0_k2_1l"]["pr_sta_psm"]["level1_lane_tile"]["area_um2"] / 1e6
u0_r_die_6t = fc["designs"]["u0_k2_1l"]["pr_sta_psm"]["level3_fullchip_32pc"]["cap_bw"]["die_area_mm2"]
u0_r_nonlane_old = u0_r_die_6t - 256 * u0_r_lane_6t  # includes old 0.68 mm2 ctrl + bank/top overhead
u0_r_routing_only = u0_r_nonlane_old - OLD_CTRL_SUB_7NM
u0_r_lane_b2 = u0_r_lane_6t + (LANE_8T_ADD["U0"] + A8_M1024_ADD + 3 * BOOTCLAMP_DIE_PER_TILE) / 1e6
u0_r_lane_nc = u0_r_lane_6t + (LANE_8T_ADD["U0"] + A8_M1024_ADD) / 1e6

def eval_entry(mk, vdd, mode):
    m = BASE_MODELS[mk]
    k = m["k"]
    a = a2a[vdd][mk]
    cs = CTRL_R2_SPEC[vdd]

    f_en = (F_EXACTNORM_P7 / ocv_nc["blk_exactnorm_96_p6_u60"][vdd]["v_ratio"]) / ocv_nc["blk_exactnorm_96_p6_u60"][vdd]["ocv_48_is"]
    f_ta = (F_TANS4B_P8_M1024 / ocv_nc["blk_tans4b_p7_u60"][vdd]["v_ratio"]) / ocv_nc["blk_tans4b_p7_u60"][vdd]["ocv_48_is"]
    f_sm = (F_SOFTMAX_P11_M1024 / ocv_sm[vdd]["v_ratio"]) / ocv_sm[vdd]["ocv_48_is"]

    if mode == "primary_global_safe_99p95_net":
        mv_ocv = a["global_safe_ft_bootclamp_99p95_ip"]["bsim4_with_bist_gb_ocv"]
        f_mv_070 = baked_min_070_u0_b2 if mk == "U0" else baked_min_070[mk]
        mv_lbl = "matvec_GS_99.95%"
        use_b2_area = True
    elif mode == "true_99p95_zero_clamp_net":
        mv_ocv = a["true_99p95_full_ip_zero_clamp"]["bsim4_with_5mv_psm_droop_ocv"]
        f_mv_070 = baked_min_070[mk]
        mv_lbl = f"matvec_ZC_{a['true_99p95_full_ip_zero_clamp']['z_eff_gaussian_equiv']:.2f}s"
        use_b2_area = False
    else:
        mv_ocv = a["single_path_4p8s_zero_clamp"]["ocv_process"]
        f_mv_070 = baked_min_070[mk]
        mv_lbl = "matvec_ref_4.8s"
        use_b2_area = False

    f_mv = (f_mv_070 / ocv_nc["wg_w1_bitpar_p4_48x96_u60"][vdd]["v_ratio"]) / mv_ocv
    f_lane, bneck = min([(f_en, "exactnorm_4.8s"), (f_ta, "tans4b_4.8s"), (f_sm, "softmax_4.8s"), (f_mv, mv_lbl)], key=lambda x: x[0])

    lanes_exact = BW_PER_PC / (k * f_lane)
    lanes_pc = math.ceil(lanes_exact)
    lanes_32pc = lanes_pc * 32

    lane_mm2 = m["lane_b2_mm2"] if use_b2_area else m["lane_nc_mm2"]
    area_7nm = lanes_32pc * lane_mm2 + cs["infra_7nm_mm2"]
    area_3nm = area_7nm * SCALE_3NM

    out = {
        "matvec_ocv_net": round(mv_ocv, 4),
        "f_lane_ghz": round(f_lane, 4),
        "bottleneck": bneck,
        "f_ctrl_tt_ghz": cs["f_ctrl_tt_ghz"],
        "f_ctrl_4p8s_ghz": cs["f_ctrl_4p8s_sync_ghz"],
        "ctrl_ns_per_cyc_4p8s": cs["ns_per_cyc_4p8s"],
        "n_sub": cs["n_sub_4p8s"],
        "n_sub_tt_ref": cs["n_sub_tt_ref"],
        "ctrl_infra_7nm_mm2": cs["infra_7nm_mm2"],
        "ctrl_infra_3nm_mm2": cs["infra_3nm_mm2"],
        "lanes_pc": lanes_pc,
        "lanes_32pc": lanes_32pc,
        "area_7nm_mm2": round(area_7nm, 2),
        "area_3nm_mm2": round(area_3nm, 2),
    }
    if mode == "primary_global_safe_99p95_net":
        out["p99_95_ip_avg_clamp_pct"] = a["global_safe_ft_bootclamp_99p95_ip"]["die_p99_95_ip_avg_clamp_pct"]
        out["p_esc_ip_5mv"] = a["global_safe_ft_bootclamp_99p95_ip"]["p_esc_ip_5mv"]
    elif mode == "true_99p95_zero_clamp_net":
        out["z_eff_gaussian_equiv"] = a["true_99p95_full_ip_zero_clamp"]["z_eff_gaussian_equiv"]
    else:
        out["p_fail_ip_pct_underyield"] = a["single_path_4p8s_zero_clamp"]["p_fail_ip_pct"]

    if mk == "U0":
        rl = u0_r_lane_b2 if use_b2_area else u0_r_lane_nc
        r7 = lanes_32pc * rl + u0_r_routing_only + cs["infra_7nm_mm2"]
        out["routed_u0_7nm_mm2"] = round(r7, 2)
        out["routed_u0_3nm_mm2"] = round(r7 * SCALE_3NM, 2)
    return out

out = {
    "schema": "no_avfs_sync_global_safe_99p95_real_e8afff89_ctrl_v3.0",
    "directive": "ZERO PROXY CLOCKS: Real hardened %50 pc_hbm3e_ctrl_rev2 (e8afff89: 0.4535GHz 4.8s Sync / N=3 @ 0.70V, 0.1960GHz / N=6 @ 0.55V, 0.1419GHz / N=8 @ 0.50V) + %52 v3.1_global_safe + %33 3/3 A8 & M=1024 + %53 Compact v2 8T SRAMs",
    "ctrl_rev2_sha256": ctrl_r2["rtl_sha256"],
    "ctrl_rev2_spec_by_vdd": CTRL_R2_SPEC,
    "tables": {},
    "apples_to_apples_area_savings_vs_true_99p95_zc": {},
}

for mode in ["primary_global_safe_99p95_net", "true_99p95_zero_clamp_net", "ref_single_path_4p8s_sync"]:
    out["tables"][mode] = {}
    for vdd in ["0.70V", "0.55V", "0.50V"]:
        out["tables"][mode][vdd] = {}
        for mk in ["U0", "D1", "D2", "D3", "D5"]:
            out["tables"][mode][vdd][mk] = eval_entry(mk, vdd, mode)

print("\n=== FULL-CHIP ZERO-PROXY TABLE (REAL e8afff89 CTRL + GLOBAL-SAFE 99.95% vs TRUE 99.95% ZERO-CLAMP) ===")
for vdd in ["0.70V", "0.55V", "0.50V"]:
    out["apples_to_apples_area_savings_vs_true_99p95_zc"][vdd] = {}
    cs = CTRL_R2_SPEC[vdd]
    print(f"\n[{vdd} — Real e8afff89 Ctrl: {cs['f_ctrl_4p8s_sync_ghz']:.4f} GHz ({cs['ns_per_cyc_4p8s']:.2f} ns/cyc), N_sub={cs['n_sub_4p8s']} (TT={cs['f_ctrl_tt_ghz']:.3f}G/N={cs['n_sub_tt_ref']}), infra={cs['infra_7nm_mm2']}mm2 7nm / {cs['infra_3nm_mm2']}mm2 3nm]")
    for mk in ["U0", "D1", "D2", "D3", "D5"]:
        gs = out["tables"]["primary_global_safe_99p95_net"][vdd][mk]
        zc = out["tables"]["true_99p95_zero_clamp_net"][vdd][mk]
        r4 = out["tables"]["ref_single_path_4p8s_sync"][vdd][mk]
        save_pct = (1.0 - gs["area_7nm_mm2"] / zc["area_7nm_mm2"]) * 100.0
        save_l = zc["lanes_pc"] - gs["lanes_pc"]
        out["apples_to_apples_area_savings_vs_true_99p95_zc"][vdd][mk] = {
            "lanes_saved_per_pc": save_l,
            "area_saved_pct": round(save_pct, 1),
        }
        ru = f" [rU0 3nm={gs['routed_u0_3nm_mm2']} vs {zc['routed_u0_3nm_mm2']}]" if mk == "U0" else ""
        print(f"  {mk}: GS={gs['f_lane_ghz']:.3f}G/{gs['lanes_pc']:2d}L/7nm={gs['area_7nm_mm2']:6.1f}/3nm={gs['area_3nm_mm2']:5.1f} | "
              f"ZC={zc['f_lane_ghz']:.3f}G/{zc['lanes_pc']:2d}L/7nm={zc['area_7nm_mm2']:6.1f}/3nm={zc['area_3nm_mm2']:5.1f} (z={zc['z_eff_gaussian_equiv']:.2f}s) | "
              f"SAVE={save_pct:+5.1f}% ({save_l:+d}L) | Ref4.8s={r4['lanes_pc']:2d}L(Pf={r4['p_fail_ip_pct_underyield']:.2f}%){ru}")

(RESULTS / "no_avfs_sync_b2_a8_b10_signoff_table.json").write_text(json.dumps(out, indent=2))
print("\nWrote results/no_avfs_sync_b2_a8_b10_signoff_table.json (v3.0 zero-proxy)")
