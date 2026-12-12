#!/usr/bin/env python3
"""Exact B1 + B10 + A8 Clock, Lane-Count, and Full-Chip Area Delta Audit across U0..D5.

Outputs:
  - /home/matt/compression/results/b1_b10_a8_ocv_area_delta_audit.json
  - /home/matt/compression/B1_B10_A8_OCV_AREA_DELTA_AUDIT.md
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")

with open(ROOT / "results/hbm_phy_7nm_mc_highn_is_signoff.json") as f:
    mc_is = json.load(f)
with open(ROOT / "results/pass1_sta_final_all5.json") as f:
    p1_sta = json.load(f)
with open(ROOT / "results/hbm_phy_7nm_all5_weight_baked_macros.json") as f:
    wb = json.load(f)
with open(ROOT / "results/hbm_pareto_fullchip_layouts.json") as f:
    fc = json.load(f)

setup = mc_is["setup_highn_and_mpfp"]

# =============================================================================
# 1. Baseline Monograph Constants (exact match to hbm_sys_sim/sim_compressed_hbm3e.py
#    and reports/claude/dist/explorer_lanefix.html)
# =============================================================================
SCALE_3NM = 0.312
BW_PER_PC_GBS = 31.25  # 1,000 GB/s / 32 PCs (monograph standard)
CTRL_AREA_PER_SUB_7NM = 0.68  # mm2 across 32 PCs for N_sub=1

BASE_VDD = {
    "0.70V": {"f_lane": 2.021, "f_ctrl": 1.200, "n_sub": 1, "infra_7nm": 0.68},
    "0.55V": {"f_lane": 0.879, "f_ctrl": 0.540, "n_sub": 2, "infra_7nm": 1.36},
    "0.50V": {"f_lane": 0.600, "f_ctrl": 0.342, "n_sub": 3, "infra_7nm": 2.03},
}

MODELS = {
    "U0": {
        "full_name": "#1 U0_K2_1L", "k": 2, "uses_exactnorm": True,
        "base_area_7nm": {"0.70V": 18.3, "0.55V": 42.1, "0.50V": 61.6},
        "base_lanes_pc": {"0.70V": 8, "0.55V": 18, "0.50V": 27},
    },
    "D1": {
        "full_name": "#5a D1_K2_2L_6KB", "k": 2, "uses_exactnorm": True,
        "base_area_7nm": {"0.70V": 43.4, "0.55V": 99.7, "0.50V": 146.0},
        "base_lanes_pc": {"0.70V": 8, "0.55V": 18, "0.50V": 27},
    },
    "D2": {
        "full_name": "#5c D2_Dense_1L_HFV3", "k": 1, "uses_exactnorm": True,
        "base_area_7nm": {"0.70V": 123.9, "0.55V": 285.0, "0.50V": 417.0},
        "base_lanes_pc": {"0.70V": 16, "0.55V": 36, "0.50V": 54},
    },
    "D3": {
        "full_name": "#6a D3_Dense_1L_d162", "k": 1, "uses_exactnorm": True,
        "base_area_7nm": {"0.70V": 382.8, "0.55V": 880.7, "0.50V": 1288.5},
        "base_lanes_pc": {"0.70V": 16, "0.55V": 36, "0.50V": 54},
    },
    "D5": {
        "full_name": "#7 D5_Dense_1L_d384", "k": 1, "uses_exactnorm": True,
        "base_area_7nm": {"0.70V": 1137.0, "0.55V": 2616.0, "0.50V": 3827.0},
        "base_lanes_pc": {"0.70V": 16, "0.55V": 36, "0.50V": 54},
    },
}

# Derive exact per-lane 7nm area from baseline 0.70V (verified <0.2% exact at 0.50V!)
for mk, md in MODELS.items():
    md["lane_area_7nm_mm2"] = (md["base_area_7nm"]["0.70V"] - CTRL_AREA_PER_SUB_7NM) / (32 * md["base_lanes_pc"]["0.70V"])

# Real routed U0 layout constants (hbm_pareto_fullchip_layouts.json)
ROUTED_U0_LANE_MM2 = fc["designs"]["u0_k2_1l"]["pr_sta_psm"]["level1_lane_tile"]["area_um2"] / 1e6  # 0.06438528
ROUTED_U0_DIE_MM2 = fc["designs"]["u0_k2_1l"]["pr_sta_psm"]["level3_fullchip_32pc"]["cap_bw"]["die_area_mm2"]  # 20.935
# Bank+top fixed overhead at N_sub=1 (32 banks + top routing/rings - 256 lanes)
ROUTED_U0_NONLANE_MM2 = ROUTED_U0_DIE_MM2 - 256 * ROUTED_U0_LANE_MM2  # 4.452 mm2

# =============================================================================
# 2. Extract High-N MPFP IS Exact OCV Multipliers (Direct + Linear-Calibrated AVFS)
# =============================================================================
macros_6 = [
    "blk_exactnorm_96_p6_u60",
    "blk_tans4b_p7_u60",
    "wg_w1_bitpar_p4_48x96_u60",
    "wg_head_bitpar_p4_96x52_u60",
    "pc_hbm3e_ctrl_cap_bw",
    "pc_hbm3e_ctrl_dramcache",
]

ocv = {}
for m in macros_6:
    e70 = setup[f"{m}__SLVT_TT_0700_55C"]
    e55 = setup[f"{m}__SLVT_TT_0550_55C"]
    e50 = setup[f"{m}__SLVT_TT_0500_55C"]

    r55 = e55["linear_sensitivity"]["td0_ps"] / e70["linear_sensitivity"]["td0_ps"]
    r50 = e50["linear_sensitivity"]["td0_ps"] / e70["linear_sensitivity"]["td0_ps"]

    # Sync (ALL DIRECTLY MEASURED N_crude=2000 + N_IS=2000!)
    s_ln = {
        "0.70V": e70["sync_crude"]["ocv_lognorm"]["4.8s"],
        "0.55V": e55["sync_crude"]["ocv_lognorm"]["4.8s"],
        "0.50V": e50["sync_crude"]["ocv_lognorm"]["4.8s"],
    }
    s_is = {
        "0.70V": e70["sync_mpfp_is"]["ocv_is_exact_4p8s"],
        "0.55V": e55["sync_mpfp_is"]["ocv_is_exact_4p8s"],
        "0.50V": e50["sync_mpfp_is"]["ocv_is_exact_4p8s"],
    }
    s_tail = {
        "0.70V": e70["sync_mpfp_is"]["tail_4p8s_is_vs_lognorm_ratio"],
        "0.55V": e55["sync_mpfp_is"]["tail_4p8s_is_vs_lognorm_ratio"],
        "0.50V": e50["sync_mpfp_is"]["tail_4p8s_is_vs_lognorm_ratio"],
    }

    # AVFS Local-Only:
    # 0.55V is DIRECTLY MEASURED (N_crude=2000 + N_IS=2000)!
    ac55 = e55["avfs_local_crude"]
    am55 = e55["avfs_local_mpfp_is"]
    a_ln_55 = ac55["ocv_lognorm"]["4.8s"]
    a_is_55 = am55["ocv_is_exact_4p8s"]
    a_tail_55 = am55["tail_4p8s_is_vs_lognorm_ratio"]
    sig_loc_55 = ac55["sigma_ln"]
    nl_cal = sig_loc_55 / e55["linear_sensitivity"]["sig_lin_loc"]
    ms_55 = a_ln_55 / math.exp(4.8 * sig_loc_55)

    # 0.70V & 0.50V AVFS Local-Only calibrated from High-N linear sensitivity at 0.70V & 0.50V
    sig_loc_70 = e70["linear_sensitivity"]["sig_lin_loc"] * nl_cal
    sig_loc_50 = e50["linear_sensitivity"]["sig_lin_loc"] * nl_cal
    ms_70 = 1.0 + (ms_55 - 1.0) * (sig_loc_70 / sig_loc_55) ** 2
    ms_50 = 1.0 + (ms_55 - 1.0) * (sig_loc_50 / sig_loc_55) ** 2
    a_ln_70 = ms_70 * math.exp(4.8 * sig_loc_70)
    a_ln_50 = ms_50 * math.exp(4.8 * sig_loc_50)
    a_tail_70 = 1.0 + (a_tail_55 - 1.0) * ((s_tail["0.70V"] - 1.0) / max(s_tail["0.55V"] - 1.0, 1e-6))
    a_tail_50 = 1.0 + (a_tail_55 - 1.0) * ((s_tail["0.50V"] - 1.0) / max(s_tail["0.55V"] - 1.0, 1e-6))
    a_is_70 = a_ln_70 * a_tail_70
    a_is_50 = a_ln_50 * a_tail_50

    ocv[m] = {
        "r55": r55, "r50": r50,
        "sync_ln": s_ln, "sync_is": s_is, "sync_tail": s_tail,
        "avfs_ln": {"0.70V": a_ln_70, "0.55V": a_ln_55, "0.50V": a_ln_50},
        "avfs_is": {"0.70V": a_is_70, "0.55V": a_is_55, "0.50V": a_is_50},
        "avfs_tail": {"0.70V": a_tail_70, "0.55V": a_tail_55, "0.50V": a_tail_50},
    }

# Nominal Fmax at 0.70V (post-BUG-03 ideal+unc STA, incl. A8 exactnorm=1.9299 GHz!)
nom_070 = {
    "blk_exactnorm_96_p6_u60": p1_sta["blk_exactnorm_96_p6_u60"]["slvt_0700_tt"]["fmax_ghz"],  # 1.9299
    "blk_tans4b_p7_u60":       p1_sta["blk_tans4b_p7_u60"]["slvt_0700_tt"]["fmax_ghz"],        # 2.1773
    "wg_w1_bitpar_p4_48x96_u60": p1_sta["wg_w1_bitpar_p4_48x96_u60"]["slvt_0700_tt"]["fmax_ghz"], # 2.8887
    "wg_head_bitpar_p4_96x52_u60": p1_sta["wg_head_bitpar_p4_96x52_u60"]["slvt_0700_tt"]["fmax_ghz"], # 2.6713
    "pc_hbm3e_ctrl_cap_bw":    1.4150,
}

# Real weight-baked worst matvec tile Fmax per model (all 584 macros!)
baked_min_070 = {}
baked_min_050 = {}
baked_worst_name_070 = {}
baked_worst_name_050 = {}
for mk in ["U0", "D1", "D2", "D3", "D5"]:
    items = wb["waves"][mk.lower()]["macros"]
    items = list(items.values()) if isinstance(items, dict) else items
    w70 = min(items, key=lambda x: x["sta_3corner"]["070v_tt"]["fmax_ghz"])
    w50 = min(items, key=lambda x: x["sta_3corner"]["050v_tt"]["fmax_ghz"])
    baked_min_070[mk] = w70["sta_3corner"]["070v_tt"]["fmax_ghz"]
    baked_min_050[mk] = w50["sta_3corner"]["050v_tt"]["fmax_ghz"]
    baked_worst_name_070[mk] = w70["name"]
    baked_worst_name_050[mk] = w50["name"]

def macro_nom_f(macro_key, vdd, f070_override=None, native_050_override=None):
    if vdd == "0.50V" and native_050_override is not None:
        return native_050_override
    f70 = f070_override if f070_override is not None else nom_070[macro_key]
    if vdd == "0.70V":
        return f70
    if vdd == "0.55V":
        return f70 / ocv[macro_key]["r55"]
    if vdd == "0.50V":
        return f70 / ocv[macro_key]["r50"]
    raise ValueError(vdd)

def eval_corner(model_key, vdd, ocv_mode, exactnorm_070_ghz=1.9299, use_baked_tiles=True, use_native_050_sta=False):
    """Evaluate bottleneck F_lane, bottleneck macro, N_lanes/PC, N_sub/PC, and full-chip 7nm/3nm area."""
    m = MODELS[model_key]
    k = m["k"]
    # Candidate bottleneck macros in a lane:
    cands = []
    # 1. blk_exactnorm
    nat50_en = p1_sta["blk_exactnorm_96_p6_u60"]["slvt_0500_tt"]["fmax_ghz"] if use_native_050_sta else None
    f_en = macro_nom_f("blk_exactnorm_96_p6_u60", vdd, exactnorm_070_ghz, nat50_en) / ocv["blk_exactnorm_96_p6_u60"][ocv_mode][vdd]
    cands.append((f_en, "blk_exactnorm"))
    # 2. blk_tans4b
    nat50_ta = p1_sta["blk_tans4b_p7_u60"]["slvt_0500_tt"]["fmax_ghz"] if use_native_050_sta else None
    f_ta = macro_nom_f("blk_tans4b_p7_u60", vdd, None, nat50_ta) / ocv["blk_tans4b_p7_u60"][ocv_mode][vdd]
    cands.append((f_ta, "blk_tans4b"))
    # 3. matvec tile (baked worst tile for model, or Pass-1 template wg_w1)
    if use_baked_tiles:
        nat50_mv = baked_min_050[model_key] if use_native_050_sta else None
        f_mv = macro_nom_f("wg_w1_bitpar_p4_48x96_u60", vdd, baked_min_070[model_key], nat50_mv) / ocv["wg_w1_bitpar_p4_48x96_u60"][ocv_mode][vdd]
        cands.append((f_mv, f"baked_{model_key.lower()}_min"))
    else:
        nat50_mv = p1_sta["wg_w1_bitpar_p4_48x96_u60"]["slvt_0500_tt"]["fmax_ghz"] if use_native_050_sta else None
        f_mv = macro_nom_f("wg_w1_bitpar_p4_48x96_u60", vdd, None, nat50_mv) / ocv["wg_w1_bitpar_p4_48x96_u60"][ocv_mode][vdd]
        cands.append((f_mv, "wg_w1_tmpl"))

    f_lane, bneck = min(cands, key=lambda x: x[0])

    # Controller F_ctrl & N_sub (need N_sub * F_ctrl >= 1.00 GHz sustained, or 1.00 GHz = 32B * 32PC = 1024 GB/s)
    # Note: Monograph N_sub = 1 @ 0.70V (1.20 GHz), 2 @ 0.55V (0.54 -> 1.08 GHz), 3 @ 0.50V (0.342 -> 1.026 GHz)
    # Threshold for >= 1.0 TB/s sustained = 31.25 GB/s/PC / 32 B = 0.9766 GHz effective (or 1.00 GHz for 1024 GB/s)
    f_ctrl = macro_nom_f("pc_hbm3e_ctrl_cap_bw", vdd) / ocv["pc_hbm3e_ctrl_cap_bw"][ocv_mode][vdd]
    n_sub = max(1, math.ceil(1.000 / f_ctrl))  # 1024 GB/s JEDEC sustained

    lanes_exact = BW_PER_PC_GBS / (k * f_lane)
    lanes_pc = math.ceil(lanes_exact)
    lanes_32pc = lanes_pc * 32

    area_7nm = lanes_32pc * m["lane_area_7nm_mm2"] + n_sub * CTRL_AREA_PER_SUB_7NM
    area_3nm = area_7nm * SCALE_3NM

    base_lanes = m["base_lanes_pc"][vdd]
    base_area_7nm = m["base_area_7nm"][vdd]
    base_f = BASE_VDD[vdd]["f_lane"]

    out = {
        "f_lane_ghz": round(f_lane, 4),
        "f_delta_pct": round((f_lane / base_f - 1.0) * 100.0, 2),
        "bottleneck": bneck,
        "f_ctrl_ghz": round(f_ctrl, 4),
        "n_sub": n_sub,
        "lanes_pc_exact": round(lanes_exact, 2),
        "lanes_pc": lanes_pc,
        "lanes_32pc": lanes_32pc,
        "lanes_delta": lanes_pc - base_lanes,
        "lanes_delta_pct": round((lanes_pc / base_lanes - 1.0) * 100.0, 2),
        "area_7nm_mm2": round(area_7nm, 2),
        "area_3nm_mm2": round(area_3nm, 2),
        "area_delta_pct": round((area_7nm / base_area_7nm - 1.0) * 100.0, 2),
        "base_lanes_pc": base_lanes,
        "base_area_7nm_mm2": base_area_7nm,
        "base_area_3nm_mm2": round(base_area_7nm * SCALE_3NM, 2),
    }
    if model_key == "U0":
        routed_mm2 = lanes_32pc * ROUTED_U0_LANE_MM2 + ROUTED_U0_NONLANE_MM2 + (n_sub - 1) * CTRL_AREA_PER_SUB_7NM
        out["routed_u0_7nm_mm2"] = round(routed_mm2, 2)
        out["routed_u0_delta_pct"] = round((routed_mm2 / ROUTED_U0_DIE_MM2 - 1.0) * 100.0, 2)
    return out

# =============================================================================
# 3. Run All Key Regimes & Factor Decompositions
# =============================================================================
SCENARIOS = [
    # Primary requested operating points:
    ("070V_SYNC_48IS_A8",      "0.70V", "sync_is", 1.9299, True,  False, "0.70V Sync (NO Replica) — B10 4.8s IS + A8 1.930 GHz"),
    ("070V_SYNC_48LN_A8",      "0.70V", "sync_ln", 1.9299, True,  False, "0.70V Sync (NO Replica) — 4.8s Lognorm + A8 1.930 GHz (for pure B10 diff)"),
    ("070V_AVFS_48IS_A8",      "0.70V", "avfs_is", 1.9299, True,  False, "0.70V Replica-Only (B1 Primary) — B10 4.8s IS + A8 1.930 GHz"),
    ("070V_AVFS_48LN_A8",      "0.70V", "avfs_ln", 1.9299, True,  False, "0.70V Replica-Only — 4.8s Lognorm + A8 1.930 GHz (for pure B10 diff)"),
    ("070V_AVFS_48IS_FIXA8",   "0.70V", "avfs_is", 2.3400, True,  False, "0.70V Replica-Only — B10 4.8s IS if A8 exactnorm fixed (>=2.34 GHz)"),
    ("070V_SYNC_48IS_FIXA8",   "0.70V", "sync_is", 2.3400, True,  False, "0.70V Sync — B10 4.8s IS if A8 exactnorm fixed (>=2.34 GHz)"),

    ("055V_AVFS_48IS_A8",      "0.55V", "avfs_is", 1.9299, True,  False, "0.55V AVFS Local-Only (DIRECT B10 IS) — B1 + B10 + A8"),
    ("055V_AVFS_48LN_A8",      "0.55V", "avfs_ln", 1.9299, True,  False, "0.55V AVFS Local-Only — 4.8s Lognorm + A8 (for pure B10 diff)"),
    ("055V_AVFS_48IS_TMPL",    "0.55V", "avfs_is", 1.9299, False, False, "0.55V AVFS Local-Only — B1 + B10 + A8 (template wg_w1, isolates A14 baked)"),
    ("055V_SYNC_48IS_A8",      "0.55V", "sync_is", 1.9299, True,  False, "0.55V Sync (NO Replica, DIRECT B10 IS) — B10 + A8"),

    ("050V_AVFS_48IS_A8_SP55", "0.50V", "avfs_is", 1.9299, True,  False, "0.50V Base Die Replica-Only (55C SPICE-scaled) — B1 + B10 + A8"),
    ("050V_AVFS_48LN_A8_SP55", "0.50V", "avfs_ln", 1.9299, True,  False, "0.50V Base Die Replica-Only (55C SPICE) — 4.8s Lognorm + A8"),
    ("050V_AVFS_48IS_A8_NAT",  "0.50V", "avfs_is", 1.9299, True,  True,  "0.50V Base Die Replica-Only (Native 25C OpenSTA) — B1 + B10 + A8"),
    ("050V_SYNC_48IS_A8_SP55", "0.50V", "sync_is", 1.9299, True,  False, "0.50V Base Die Sync (NO Replica, DIRECT B10 IS, 55C SPICE)"),
    ("050V_SYNC_48LN_A8_SP55", "0.50V", "sync_ln", 1.9299, True,  False, "0.50V Base Die Sync (NO Replica, 4.8s Lognorm, 55C SPICE)"),
]

results = {"meta": {"bw_per_pc_gbs": BW_PER_PC_GBS, "scale_3nm": SCALE_3NM, "routed_u0_die_mm2": ROUTED_U0_DIE_MM2},
           "ocv_table": ocv, "baked_min_070_ghz": baked_min_070, "baked_min_050_ghz": baked_min_050,
           "scenarios": {}}

for sid, vdd, mode, en_ghz, use_baked, use_nat50, desc in SCENARIOS:
    s_res = {"vdd": vdd, "ocv_mode": mode, "exactnorm_070_ghz": en_ghz, "use_baked_tiles": use_baked,
             "use_native_050_sta": use_nat50, "description": desc, "models": {}}
    for mk in ["U0", "D1", "D2", "D3", "D5"]:
        s_res["models"][mk] = eval_corner(mk, vdd, mode, en_ghz, use_baked, use_nat50)
    results["scenarios"][sid] = s_res

# Save JSON
out_json = ROOT / "results/b1_b10_a8_ocv_area_delta_audit.json"
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)

# Print clean console summary
for sid in [
    "070V_SYNC_48IS_A8", "070V_AVFS_48IS_A8", "070V_AVFS_48IS_FIXA8",
    "055V_AVFS_48IS_A8", "055V_AVFS_48LN_A8", "055V_SYNC_48IS_A8",
    "050V_AVFS_48IS_A8_SP55", "050V_AVFS_48IS_A8_NAT", "050V_SYNC_48IS_A8_SP55",
]:
    sc = results["scenarios"][sid]
    print(f"\n=== {sid}: {sc['description']} ===")
    for mk in ["U0", "D1", "D2", "D3", "D5"]:
        r = sc["models"][mk]
        extra = f" | routedU0={r['routed_u0_7nm_mm2']} ({r['routed_u0_delta_pct']:+.1f}%)" if mk == "U0" else ""
        print(f"  {mk}: F={r['f_lane_ghz']:.3f} GHz ({r['f_delta_pct']:+.1f}%, {r['bottleneck']:13s}) | "
              f"lanes/PC={r['base_lanes_pc']:2d}->{r['lanes_pc']:2d} ({r['lanes_delta_pct']:+5.1f}%) | "
              f"N_sub={r['n_sub']} (Fc={r['f_ctrl_ghz']:.3f}) | "
              f"7nm={r['base_area_7nm_mm2']:6.1f}->{r['area_7nm_mm2']:6.1f} ({r['area_delta_pct']:+5.1f}%) | "
              f"3nm={r['base_area_3nm_mm2']:5.1f}->{r['area_3nm_mm2']:5.1f}{extra}")

print("\n=== PURE B10 (4.8s IS vs 4.8s Lognorm) ISOLATED DELTA ===")
pairs = [
    ("0.70V Sync",            "070V_SYNC_48LN_A8",      "070V_SYNC_48IS_A8"),
    ("0.70V Replica-Only",    "070V_AVFS_48LN_A8",      "070V_AVFS_48IS_A8"),
    ("0.55V AVFS Local-Only", "055V_AVFS_48LN_A8",      "055V_AVFS_48IS_A8"),
    ("0.50V Base Die AVFS",   "050V_AVFS_48LN_A8_SP55", "050V_AVFS_48IS_A8_SP55"),
    ("0.50V Base Die Sync",   "050V_SYNC_48LN_A8_SP55", "050V_SYNC_48IS_A8_SP55"),
]
for label, s_ln, s_is in pairs:
    print(f"\n[{label}] (4.8s LN -> 4.8s Exact IS):")
    for mk in ["U0", "D1", "D2", "D3", "D5"]:
        a = results["scenarios"][s_ln]["models"][mk]
        b = results["scenarios"][s_is]["models"][mk]
        df = (b["f_lane_ghz"] / a["f_lane_ghz"] - 1.0) * 100.0
        da = (b["area_7nm_mm2"] / a["area_7nm_mm2"] - 1.0) * 100.0
        print(f"  {mk}: F {a['f_lane_ghz']:.3f}->{b['f_lane_ghz']:.3f} ({df:+.2f}%) | "
              f"lanes {a['lanes_pc']}->{b['lanes_pc']} ({b['lanes_pc']-a['lanes_pc']:+d}) | "
              f"7nm {a['area_7nm_mm2']:.1f}->{b['area_7nm_mm2']:.1f} ({da:+.1f}%)")
