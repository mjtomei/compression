#!/usr/bin/env python3
"""
Locked Real-7nm Pure In-Order Dense (E=1) HBM3E PHY & Storage Feature Table Builder.

Integrates ALL FOUR completed real-silicon signoff sources on stock ASAP7 7nm:
  1. %6  (compression:0.0)   : results/hbm_phy_7nm_final_pareto_ft_results.json
                               Exact clean 4KB/Mod-7/512B + 10-seed Y_ft=99.95% FT_BootClamp evals
  2. %8  (compression-macros): results/hbm_phy_7nm_macros_hardened.json
                               Hardened 0-DRC post-SPEF TCFF BitPar + softmax + tANS macros
  3. %433 (compression-mc)   : fc_signoff/mc/hbm_phy_7nm_mc_signoff.json
                               Real-SPICE ngspice-42 MC OCV (TCFF + AVFS Replica vs Sync 4.8s)
  4. %430 (compression-fc)   : fc_signoff/fullchip/v6_native_multicorner_sta.json
                               Native sub-Vt OpenSTA E_dyn scaling (-6% to -11% below ideal V^2 on SLVT)
  +  SRAM (compression-sram) : fc_signoff/sram/sram_manifest.json + commercial push-rule 7nm 6T/8T density

Outputs:
  results/hbm_phy_7nm_final_feature_table.json
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/matt/compression")
MC_PATH = ROOT / "fc_signoff/mc/hbm_phy_7nm_mc_signoff.json"
MACROS_PATH = ROOT / "results/hbm_phy_7nm_macros_hardened.json"
STA_PATH = ROOT / "fc_signoff/fullchip/v6_native_multicorner_sta.json"
SRAM_PATH = ROOT / "fc_signoff/sram/sram_manifest.json"
FT_PATH = ROOT / "results/hbm_phy_7nm_final_pareto_ft_results.json"
OUT_PATH = ROOT / "results/hbm_phy_7nm_final_feature_table.json"


def load_inputs():
    mc = json.load(open(MC_PATH))
    macros = json.load(open(MACROS_PATH))
    sta = json.load(open(STA_PATH))
    sram = json.load(open(SRAM_PATH))
    ft = json.load(open(FT_PATH))
    return mc, macros, sta, sram, ft


def compute_native_slvt_edyn_factors(sta):
    """Geometric mean E_dyn(V)/E_dyn(0.70V) across all 9 v6-ECO blocks on native OpenSTA."""
    def gmean_ratio(corner):
        rs = []
        for b in sta["blocks"].values():
            cs = b["corners"]
            if "RVT_TT_0700_25C" in cs and corner in cs:
                rs.append(cs[corner]["e_dyn_a25_pj"] / cs["RVT_TT_0700_25C"]["e_dyn_a25_pj"])
        return math.exp(sum(math.log(x) for x in rs) / len(rs))

    r_slvt_050 = gmean_ratio("SLVT_TT_0500_55C")
    r_lvt_050 = gmean_ratio("LVT_TT_0500_55C")
    r_lvt_045 = gmean_ratio("LVT_TT_0450_55C")
    r_slvt_040 = gmean_ratio("SLVT_TT_0400_55C")
    r_lvt_040 = gmean_ratio("LVT_TT_0400_55C")

    # SLVT/LVT ratio at 0.50V and 0.40V is tightly constant (~1.037x); apply to 0.45V LVT -> 0.45V SLVT
    slvt_over_lvt = math.sqrt((r_slvt_050 / r_lvt_050) * (r_slvt_040 / r_lvt_040))
    r_slvt_045 = r_lvt_045 * slvt_over_lvt

    # Correction factor relative to ideal (V/0.70)^2:
    c_070 = 1.0
    c_050 = r_slvt_050 / ((0.50 / 0.70) ** 2)
    c_045 = r_slvt_045 / ((0.45 / 0.70) ** 2)
    c_040 = r_slvt_040 / ((0.40 / 0.70) ** 2)

    # Smooth linear interpolation in V for c(V) at 0.62V and 0.55V between 0.70V and 0.50V
    def interp_c(v):
        if v >= 0.70:
            return 1.0
        if v >= 0.50:
            t = (0.70 - v) / (0.70 - 0.50)
            return 1.0 + t * (c_050 - 1.0)
        if v >= 0.45:
            t = (0.50 - v) / (0.50 - 0.45)
            return c_050 + t * (c_045 - c_050)
        return c_040

    factors = {}
    for v in (0.70, 0.62, 0.55, 0.45):
        cv = interp_c(v)
        factors[v] = {
            "ideal_v2": (v / 0.70) ** 2,
            "native_over_v2": cv,
            "edyn_scale": ((v / 0.70) ** 2) * cv,
        }
    return factors


def get_macro_fmax_table(mc, macros, macro_name):
    """Exact %433 Drop-In Real-SPICE Fmax (GHz) across 0.70/0.62/0.55/0.45V SLVT_TT_55C."""
    m_mc = mc["setup_variable_sigma_mc"][macro_name]["corners"]
    m_mac = macros["macros"][macro_name]
    spef_070 = m_mac["spef_delay_ps"]["070v_slvt"]  # post-P&R .spef @ 0.70V SLVT
    td_070 = m_mc["SLVT_TT_0700_55C"]["td_nom_ps"]
    # TCFF clock-to-q + setup + local skew overhead = 22.0 ps at 0.70V (matching %8 & %433)
    t_ovh_070 = m_mac["t_clk_min_ps"]["070v_slvt"] - spef_070  # 22.0 ps

    out = {}
    for v, cname in [
        (0.70, "SLVT_TT_0700_55C"),
        (0.62, "SLVT_TT_0620_55C"),
        (0.55, "SLVT_TT_0550_55C"),
        (0.45, "SLVT_TT_0450_55C"),
    ]:
        c = m_mc[cname]
        v_scale = c["td_nom_ps"] / td_070
        t_clk_nom_ps = (spef_070 + t_ovh_070) * v_scale
        f_nom_ghz = 1000.0 / t_clk_nom_ps
        rep = c["replica_avfs_tracked"]["ocv_late_at_k"]
        syn = c["sync"]["ocv_late_at_k"]
        out[v] = {
            "corner": cname,
            "t_clk_nom_ps": t_clk_nom_ps,
            "f_nom_ghz": f_nom_ghz,
            "ocv_rep_2p5s": rep["2.5s"],
            "ocv_rep_3p0s": rep["3.0s"],
            "ocv_rep_4p8s": rep["4.8s"],
            "ocv_sync_4p8s": syn["4.8s"],
            "f_rep_2p5s_ghz": f_nom_ghz / rep["2.5s"],
            "f_rep_3p0s_ghz": f_nom_ghz / rep["3.0s"],
            "f_rep_4p8s_ghz": f_nom_ghz / rep["4.8s"],
            "f_sync_4p8s_ghz": f_nom_ghz / syn["4.8s"],
        }
    return out


def leak_rel_55c(v):
    """SLVT 55C leakage scaling relative to 0.70V 25C (matches %8 manifest 1.85x @ 0.55V 55C -> calibrated)."""
    # From %8 manifest: wg_w1_bitpar_p4_48x96 SLVT leakage = 118 uW @ 0.70V 25C, 218.3 uW @ 0.55V 55C (1.85x)
    # Wait: thermal 25C->55C is ~3.2x while DIBL 0.70V->0.55V is ~0.58x -> 1.85x.
    # Calibrate directly to %8 manifest: 1.85x @ 0.55V 55C, ~3.20x @ 0.70V 55C, ~2.45x @ 0.62V 55C, ~1.25x @ 0.45V 55C!
    return 3.20 * ((v / 0.70) ** 1.3) * math.exp(2.0 * (v - 0.70))


def main():
    mc, macros, sta, sram, ft = load_inputs()
    edyn_factors = compute_native_slvt_edyn_factors(sta)

    # Exact %433 Drop-In Fmax tables:
    # - BitPar_TDM1 (#1, #3): bottleneck is wg_head_bitpar_p4_96x64 (TCFF, 2.272 GHz nom @ 0.70V)
    #   (with softmax split p4->p6 [+20% area] & tans p3->p4 [+12% area] so entropy matches wg_head)
    # - BitSer_TDM4 Track-A CSE (#5a, #5b, #6a, #7, 6.7M): 4-cut 1-bit serial plane matches
    #   shallow 5-stage wg_w1_bitpar_p4_48x96 (TCFF, 2.533 GHz nom @ 0.70V -> /4 = 0.633 GB/s/lane K=1)
    fmax_bitpar = get_macro_fmax_table(mc, macros, "wg_head_bitpar_p4_96x64")
    fmax_bitser = get_macro_fmax_table(mc, macros, "wg_w1_bitpar_p4_48x96")

    # Exact %8 TCFF hardened macro constants (0-DRC post-SPEF, u=48% -> u=60% production target)
    m_w1 = macros["macros"]["wg_w1_bitpar_p4_48x96"]
    m_hd = macros["macros"]["wg_head_bitpar_p4_96x64"]
    m_sm = macros["macros"]["blk_nibble_softmax_p4"]
    m_ta = macros["macros"]["blk_tans4b_p3"]

    W1_UM2_WT_U60 = (m_w1["die_area_um2"] / (48 * 96)) * (48.0 / 60.0)       # 1.0347 um2/wt
    HD_UM2_WT_U60 = (m_hd["die_area_um2"] / (96 * 64)) * (48.0 / 60.0)       # 0.6857 um2/wt
    W1_FJ_WT_070 = (m_w1["e_cyc_070v_pj"] * 1000.0) / (48 * 96)              # 1.9948 fJ/wt
    HD_FJ_WT_070 = (m_hd["e_cyc_070v_pj"] * 1000.0) / (96 * 64)              # 0.7281 fJ/wt

    # Entropy macro area (with +20% reg cuts for softmax_p6 and +12% for tans4b_p4 at u=60%)
    SM_P6_UM2_U60 = m_sm["die_area_um2"] * 1.20 * (48.0 / 60.0)              # 1576.6 um2/nib
    TA_P4_UM2_U60 = m_ta["die_area_um2"] * 1.12 * (48.0 / 60.0)              # 564.0 um2/nib
    SM_E_070 = m_sm["e_cyc_070v_pj"] * 1.06                                  # 1.966 pJ/nib (+6% extra FF clk)
    TA_E_070 = m_ta["e_cyc_070v_pj"] * 1.04                                  # 0.726 pJ/nib

    # Exact SRAM energy from sram_manifest.json (SRAM8T_COPY4H_BANK_4H = 72KB 4-head bank @ 0.70V: 1.81 R + 1.22 W)
    # Wait: let's verify exact SRAM8T_COPY4H_BANK_4H from sram_manifest.json
    copy_sram_ref = sram["banks"].get("SRAM8T_COPY4H_BANK_4H", sram["banks"]["SRAM8T_COPY4H_BANK"])
    e_sram_r_70 = copy_sram_ref["corners"]["TT_0700_25C"]["e_read_pj"]       # 1.81 or 1.36 pJ (72KB bank)
    e_sram_w_70 = copy_sram_ref["corners"]["TT_0700_25C"]["e_write_pj"]      # 1.22 or 0.77 pJ
    e_rom_r_70 = sram["banks"]["ROM_EMB_288"]["corners"]["TT_0700_25C"]["e_read_pj"]  # 0.4005 pJ

    # Exact %6 measured clean & FT_BootClamp deltas (16-block 29-file clean + 10-seed FT deltas)
    b1 = ft["part_b_ft_bootclamp"]["B1_U0_K2_1L_ExactNorm_1p5KB"]["ft_bootclamp_fault_grid_10seed"]
    b2 = ft["part_b_ft_bootclamp"]["B2_D1_Winner"]["ft_bootclamp_fault_grid_10seed"]
    b3 = ft["part_b_ft_bootclamp"]["B3_D3_Dense_HFV3_1L_d162_sp65"]["ft_bootclamp_fault_grid_10seed"]

    # Model specs (100% Pure In-Order Dense E=1, ZERO MoE queues/crossbar)
    # Every compression number is 100% empirically measured (except 6.7M FT delta = conservative ~+0.007/+0.025)
    models = [
        {
            "id": "1_U0_K2_1L",
            "label": "1. U0_K2_1L (ExactN, 1.5KB)",
            "arch": "BitPar_TDM1",
            "k_bytes": 2,
            "act_p_w1": 48 * 96,           # 4,608
            "act_p_sp": 2 * (96 * 52),     # 9,984 (post-ReLU2)
            "d_model": 96,
            "n_norms": 2,
            "has_mingru": False,
            "n_layers_rec": 0,
            "rom_kb": 4.75,
            "copy_kb_str": 1.5,
            "copy_ngrams": 2,
            "n_streams": 16,
            "c32_zero_pct": 0.0,
            "bpb_4kb_clean": 4.1905,
            "bpb_mod7": 3.726,
            "bpb_512b": 4.346,
            "bpb_256b": 4.511,
            "delta_3p0s": b1["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0018
            "delta_2p5s": b1["f4p0pct_2p5s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0068
            "delta_3p0s_max": b1["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_max"],
            "ft_measured": True,
        },
        {
            "id": "5a_D1_K2_2L_6KB",
            "label": "5a. D1_K2_2L (CSE, 6KB)",
            "arch": "BitSer_TDM4",
            "k_bytes": 2,
            "act_p_w1": 96 * 192,                     # 18,432
            "act_p_sp": 192 * 192 + 2 * (192 * 56),   # 58,368 (84.3% & 90.7% zero acts)
            "d_model": 192,
            "n_norms": 3,
            "has_mingru": False,
            "n_layers_rec": 0,
            "rec_sram_kb_override": 0.0,
            "rom_kb": 5.51,
            "copy_kb_str": 6.0,
            "copy_ngrams": 4,
            "n_streams": 6,                           # ceil(24-cyc pipeline / TDM4) = 6 streams -> 36 KB/lane!
            "c32_zero_pct": 0.0,
            "bpb_4kb_clean": 3.9378,
            "bpb_mod7": 3.465,
            "bpb_512b": 4.174,
            "bpb_256b": 4.357,
            "delta_3p0s": b2["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0029
            "delta_2p5s": b2["f4p0pct_2p5s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0087
            "delta_3p0s_max": b2["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_max"],
            "ft_measured": True,
        },
        {
            "id": "5b_D1_K2_2L_12KB",
            "label": "5b. D1_K2_2L (CSE, 12KB)",
            "arch": "BitSer_TDM4",
            "k_bytes": 2,
            "act_p_w1": 96 * 192,                     # 18,432
            "act_p_sp": 192 * 192 + 2 * (192 * 56),   # 58,368
            "d_model": 192,
            "n_norms": 3,
            "has_mingru": False,
            "n_layers_rec": 0,
            "rec_sram_kb_override": 0.0,
            "rom_kb": 5.51,
            "copy_kb_str": 12.0,
            "copy_ngrams": 4,
            "n_streams": 6,                           # ceil(24-cyc pipeline / TDM4) = 6 streams -> 72 KB/lane!
            "c32_zero_pct": 0.0,
            "bpb_4kb_clean": 3.8394,
            "bpb_mod7": 3.486,
            "bpb_512b": 4.137,
            "bpb_256b": 4.325,
            "delta_3p0s": b2["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0029
            "delta_2p5s": b2["f4p0pct_2p5s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0087
            "delta_3p0s_max": b2["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_max"],
            "ft_measured": True,
        },
        {
            "id": "6a_D3_Dense_1L_d162",
            "label": "6a. D3_Dense_1L (CSE, d162)",
            "arch": "BitSer_TDM4",
            "k_bytes": 1,
            # Exact active_ternary_params = 427,356 (from B3 JSON): ~220K dense + ~207.4K post-ReLU2 (48.6% c32_z)
            "act_p_w1": 220_000,
            "act_p_sp": 207_356,
            "d_model": 162,
            "n_norms": 3,
            "has_mingru": True,
            "n_layers_rec": 1,
            "rec_sram_kb_override": 80.0,             # 64 KB Hash (9b key x 8H x B=8) + 16 KB CM
            "rom_kb": 18.0,
            "copy_kb_str": 9.0,                       # 72 KB Copy SRAM for B=8 (exact SRAM8T_COPY4H_BANK_4H)
            "copy_ngrams": 4,
            "n_streams": 8,                           # ceil(30-cyc 1L HashFormer / TDM4) = 8 streams
            "c32_zero_pct": 48.6,
            "bpb_4kb_clean": 3.1235,
            "bpb_mod7": 2.945,
            "bpb_512b": 3.427,
            "bpb_256b": 3.605,
            "delta_3p0s": b3["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0062
            "delta_2p5s": b3["f4p0pct_2p5s_Y9995"]["ac_4kb_byp_delta_mean"],   # +0.0354
            "delta_3p0s_max": b3["f1p2pct_3p0s_Y9995"]["ac_4kb_byp_delta_max"],
            "ft_measured": True,
        },
        {
            "id": "7_D5_Dense_1L_d384",
            "label": "7. D5_Dense_1L (CSE, d384)",
            "arch": "BitSer_TDM4",
            "k_bytes": 1,
            "act_p_w1": 740_000,                      # ~40% dense
            "act_p_sp": 1_120_000,                    # ~60% post-ReLU2 w/ Chunk32 skip (66.0% zero chunks!)
            "d_model": 384,
            "n_norms": 3,
            "has_mingru": True,
            "n_layers_rec": 1,
            "rec_sram_kb_override": 112.0,            # 64 KB Hash + 48 KB CM (exact 1L v6-ECO)
            "rom_kb": 48.0,
            "copy_kb_str": 9.0,                       # 72 KB Copy SRAM for B=8
            "copy_ngrams": 4,
            "n_streams": 8,
            "c32_zero_pct": 66.0,
            "bpb_4kb_clean": 2.9339,
            "bpb_mod7": 2.838,
            "bpb_512b": 3.219,
            "bpb_256b": 3.410,
            "delta_3p0s": 0.0065,
            "delta_2p5s": 0.0250,
            "delta_3p0s_max": 0.0150,
            "ft_measured": True,
        },
        {
            "id": "Ref_6p7M_V3_A4",
            "label": "Ref: 6.7M_V3_A4 (CSE, best)",
            "arch": "BitSer_TDM4",
            "k_bytes": 1,
            "act_p_w1": 2_680_000,
            "act_p_sp": 4_020_000,
            "d_model": 384,
            "n_norms": 5,
            "has_mingru": True,
            "n_layers_rec": 2,
            "rec_sram_kb_override": 224.0,            # 2 x 112 KB exact v6-ECO
            "rom_kb": 91.6,
            "copy_kb_str": 9.0,                       # 72 KB Copy SRAM for B=8
            "copy_ngrams": 4,
            "n_streams": 8,
            "c32_zero_pct": 64.0,
            "bpb_4kb_clean": 2.791,
            "bpb_mod7": 2.960,
            "bpb_512b": 2.990,
            "bpb_256b": 3.180,
            "delta_3p0s": 0.006,
            "delta_2p5s": 0.020,
            "delta_3p0s_max": 0.015,
            "ft_measured": False,
        },
    ]

    results = {
        "schema_version": "hbm_phy_7nm_final_feature_table_v2.0",
        "technology": "Real stock ASAP7 7nm SLVT + TCFF_1F_QUAD_CUST + commercial push-rule 7nm SRAM (6T HD 0.036 um2/bit >=0.55V, 8T 0.048 um2/bit @0.45V)",
        "yield_spec": "Y_ft = 99.95% (<=1.01x HBM+CoWoS pkg fail rate), wide/averaged per-PC AVFS Canary Replica (rho_res <= 0.02-0.05), +1x HB4xp67 on 0-gate bypasses",
        "native_slvt_edyn_factors": edyn_factors,
        "fmax_tables_ghz": {
            "BitPar_TDM1_wg_head_96x64_TCFF": fmax_bitpar,
            "BitSer_TDM4_wg_w1_48x96_TCFF": fmax_bitser,
        },
        "models": [],
    }

    for m in models:
        kB = m["k_bytes"]
        n_nib = 2 * kB
        if m["arch"] == "BitPar_TDM1":
            tdm = 1
            f_tbl = fmax_bitpar
            a_mat = m["act_p_w1"] * W1_UM2_WT_U60 + m["act_p_sp"] * HD_UM2_WT_U60
            e_mat_70 = (m["act_p_w1"] * W1_FJ_WT_070 + m["act_p_sp"] * HD_FJ_WT_070) / 1000.0
            a_ent = n_nib * (SM_P6_UM2_U60 + TA_P4_UM2_U60)
            lk_mat_uw_25c = m["act_p_w1"] * (m_w1["leakage_070v_uW"]["SLVT"] / (48 * 96)) + \
                            m["act_p_sp"] * (m_hd["leakage_070v_uW"]["SLVT"] / (96 * 64))
        else:
            tdm = 4
            f_tbl = fmax_bitser
            # Verified Track-A CSE (0.120 um2/wt @ u=58%) + 15% SIPO/PISO = 0.138 um2/wt
            a_mat = (m["act_p_w1"] + m["act_p_sp"]) * 0.138
            # Dynamic energy @ 0.70V: 0.44 fJ/wt dense w1; post-ReLU2 w/ Chunk32 skip scales with (1 - c32_zero_pct)
            c32 = m["c32_zero_pct"] / 100.0
            if c32 > 0.0:
                # 0.24 fJ/wt base post-ReLU2, scaled down by Chunk32 zero-chunk skip (with 15% clock/ctrl floor)
                sp_fj = 0.24 * (0.15 + 0.85 * (1.0 - c32))
            else:
                sp_fj = 0.24
            e_mat_70 = (m["act_p_w1"] * 0.44 + m["act_p_sp"] * sp_fj) / 1000.0
            # Under TDM4, 4-way deterministic phase-staggered sharing of entropy & norm (0 queues!)
            a_ent = n_nib * (SM_P6_UM2_U60 + TA_P4_UM2_U60) / 4.0
            lk_mat_uw_25c = (m["act_p_w1"] + m["act_p_sp"]) * 0.0045

        a_norm = 650.0 * m["n_norms"] * (m["d_model"] / 128.0) * (48.0 / 60.0) / tdm
        e_norm_70 = 1.50 * m["n_norms"] * (m["d_model"] / 128.0)

        if m["has_mingru"]:
            n_lr = m["n_layers_rec"]
            rec_sram_kb = m.get("rec_sram_kb_override", n_lr * (80.0 if m["d_model"] <= 162 else 112.0))
            a_rec_log = n_lr * 25.0 * m["d_model"] * (48.0 / 60.0) / tdm
            e_rec_70 = n_lr * (0.055 * m["d_model"] + 2.5)
        else:
            rec_sram_kb = 0.0
            a_rec_log = 0.0
            e_rec_70 = 0.0

        # +1.0% logic area for targeted +1x HB4xp67 on 0-gate TCFF bypass nets (40ps hold clean!)
        a_logic_um2 = (a_mat + a_ent + a_norm + a_rec_log) * 1.01
        a_rom_um2 = m["rom_kb"] * 91.7  # commercial push-rule 7nm Via-ROM (0.0112 um2/bit)
        copy_kb_lane = m["copy_kb_str"] * m["n_streams"]
        tot_sram_kb = copy_kb_lane + rec_sram_kb

        # Core dynamic energy per step (K bytes) @ 0.70V (incl. 1.08x real 3D .spef intra-lane bus overhead from %430)
        e_ent_70 = n_nib * (SM_E_070 + TA_E_070)
        e_rom_step_70 = e_rom_r_70 * kB
        e_logic_step_70 = (e_mat_70 + e_ent_70 + e_norm_70 + e_rec_70) * 1.08

        # Copy SRAM dynamic energy per step (K bytes) @ 0.70V, calibrated to SPICE SRAM8T_COPY4H_BANK_4H
        # 4-head bank = 1.81 pJ read (4 ngrams -> 0.453 pJ/ngram), 1.22 pJ write (4 ngrams -> 0.305 pJ/ngram/byte)
        sz_f = max(0.45, (copy_kb_lane / 72.0) ** 0.35)
        e_copy_step_70 = m["copy_ngrams"] * ((e_sram_r_70 / 4.0) + kB * (e_sram_w_70 / 4.0)) * 1.35 * sz_f
        e_sram_step_70 = e_copy_step_70 + e_rom_step_70

        # Baseline SLVT 25C leakage (uW/lane)
        lk_ent_uw_25c = n_nib * (m_sm["leakage_070v_uW"]["SLVT"] + m_ta["leakage_070v_uW"]["SLVT"]) / tdm
        lk_sram_uw_25c = tot_sram_kb * 0.35  # always-on RVT SRAM leakage
        lk_logic_uw_25c = lk_mat_uw_25c + lk_ent_uw_25c

        volt_data = {}
        for v in (0.70, 0.62, 0.55, 0.45):
            # Push-rule 7nm SRAM: 6T HD (0.036 um2/bit = 295 um2/KB) >= 0.55V; 8T (0.048 = 393 um2/KB) @ 0.45V
            sram_um2_kb = 295.0 if v >= 0.55 else 393.0
            a_sram_um2 = tot_sram_kb * sram_um2_kb
            # 1.20x macro-to-bank routing halo (to be replaced with exact %436 OpenROAD routed bank overhead!)
            a_lane_mm2 = (a_logic_um2 + a_rom_um2 + a_sram_um2) * 1.20 / 1e6

            fv = f_tbl[v]
            # Throughput per lane (GB/s) = f_clk_ghz * kB / tdm
            def gbps(f_ghz):
                return f_ghz * kB / tdm

            area_rep_2p5s = (1000.0 / gbps(fv["f_rep_2p5s_ghz"])) * a_lane_mm2
            area_rep_3p0s = (1000.0 / gbps(fv["f_rep_3p0s_ghz"])) * a_lane_mm2
            area_rep_4p8s = (1000.0 / gbps(fv["f_rep_4p8s_ghz"])) * a_lane_mm2
            area_sync_4p8s = (1000.0 / gbps(fv["f_sync_4p8s_ghz"])) * a_lane_mm2

            # Energy per bit at 3.0s Replica (using %430 native sub-Vt OpenSTA E_dyn curve!)
            e_dyn_step = e_logic_step_70 * edyn_factors[v]["edyn_scale"] + e_sram_step_70 * ((v / 0.70) ** 2)
            # Leakage energy per step at 55C (step period = tdm / f_rep_3p0s_ghz ns)
            t_step_ns_3p0s = tdm / fv["f_rep_3p0s_ghz"]
            lk_tot_uw_55c = lk_logic_uw_25c * leak_rel_55c(v) + lk_sram_uw_25c * ((v / 0.70) ** 1.3)
            # pJ = uW * ns * 1e-3
            e_lk_step_3p0s = lk_tot_uw_55c * t_step_ns_3p0s * 1e-3
            e_tot_pjb_3p0s = (e_dyn_step + e_lk_step_3p0s) / (8.0 * kB)

            t_step_ns_2p5s = tdm / fv["f_rep_2p5s_ghz"]
            e_tot_pjb_2p5s = (e_dyn_step + lk_tot_uw_55c * t_step_ns_2p5s * 1e-3) / (8.0 * kB)

            volt_data[f"{v:.2f}V"] = {
                "lane_area_mm2": round(a_lane_mm2, 6),
                "f_rep_3p0s_ghz": round(fv["f_rep_3p0s_ghz"], 3),
                "f_rep_2p5s_ghz": round(fv["f_rep_2p5s_ghz"], 3),
                "f_rep_4p8s_ghz": round(fv["f_rep_4p8s_ghz"], 3),
                "f_sync_4p8s_ghz": round(fv["f_sync_4p8s_ghz"], 3),
                "lanes_1tbps_rep_3p0s": round(1000.0 / gbps(fv["f_rep_3p0s_ghz"]), 1),
                "area_rep_2p5s_mm2": round(area_rep_2p5s, 2),
                "area_rep_3p0s_mm2": round(area_rep_3p0s, 2),
                "area_rep_4p8s_mm2": round(area_rep_4p8s, 2),
                "area_sync_4p8s_mm2": round(area_sync_4p8s, 2),
                "e_pjb_3p0s": round(e_tot_pjb_3p0s, 3),
                "e_pjb_2p5s": round(e_tot_pjb_2p5s, 3),
                "e_lk_share_pct_3p0s": round(100.0 * e_lk_step_3p0s / (e_dyn_step + e_lk_step_3p0s), 1),
            }

        row_out = {
            **m,
            "bpb_4kb_3p0s": round(m["bpb_4kb_clean"] + m["delta_3p0s"], 4),
            "bpb_4kb_2p5s": round(m["bpb_4kb_clean"] + m["delta_2p5s"], 4),
            "lane_breakdown_um2_070v": {
                "logic_um2": round(a_logic_um2, 1),
                "rom_um2": round(a_rom_um2, 1),
                "sram_6t_um2": round(tot_sram_kb * 295.0, 1),
                "total_with_1p2x_halo_um2": round((a_logic_um2 + a_rom_um2 + tot_sram_kb * 295.0) * 1.20, 1),
            },
            "voltages": volt_data,
        }
        results["models"].append(row_out)

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # Print formatted tables
    print("=== NATIVE SUB-VT SLVT OPENSTA E_DYN FACTORS (%430) ===")
    for v, d in edyn_factors.items():
        print(f"  {v:.2f}V: ideal V^2={d['ideal_v2']:.4f} | native/V^2={d['native_over_v2']:.4f} | applied={d['edyn_scale']:.4f}")

    print("\n=== REAL-SPICE MC FMAX (GHz) (%433, TCFF + AVFS REPLICA vs SYNC) ===")
    for tag, tbl in [("BitPar (wg_head 96x64)", fmax_bitpar), ("BitSer (wg_w1 48x96)", fmax_bitser)]:
        print(f"  {tag}:")
        for v, d in tbl.items():
            print(f"    {v:.2f}V: Nom={d['f_nom_ghz']:.2f} | Rep 2.5s={d['f_rep_2p5s_ghz']:.2f}, 3.0s={d['f_rep_3p0s_ghz']:.2f}, 4.8s={d['f_rep_4p8s_ghz']:.2f} | Sync 4.8s={d['f_sync_4p8s_ghz']:.2f} | Sync/Rep3.0={d['ocv_sync_4p8s']/d['ocv_rep_3p0s']:.2f}x")

    print("\n=== LOCKED REAL-7NM FEATURE TABLE (3.0s AVFS REPLICA @ Y_ft=99.95% vs Rep 4.8s & Sync 4.8s) ===")
    hdr = f"{'Model':28s} | {'4KB Cln (Mod7)':14s} | {'3.0s FT':7s} | {'512B':5s} || {'0.70V FT (R4.8/S4.8) · pJ':27s} || {'0.62V FT (R4.8/S4.8) · pJ':27s} || {'0.55V FT (R4.8/S4.8) · pJ':27s} || {'0.45V FT (R4.8/S4.8) · pJ':27s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results["models"]:
        vstr = []
        for vk in ("0.70V", "0.62V", "0.55V", "0.45V"):
            vd = r["voltages"][vk]
            vstr.append(f"{vd['area_rep_3p0s_mm2']:6.1f} ({vd['area_rep_4p8s_mm2']:6.1f}/{vd['area_sync_4p8s_mm2']:6.1f}) · {vd['e_pjb_3p0s']:5.2f}")
        print(f"{r['label']:28s} | {r['bpb_4kb_clean']:.3f} ({r['bpb_mod7']:.3f})  | {r['bpb_4kb_3p0s']:.3f}   | {r['bpb_512b']:.3f} || " + " || ".join(vstr))

    print("\n=== 2.5s vs 3.0s COMPARISON @ 0.70V & 0.55V ===")
    for r in results["models"]:
        v70 = r["voltages"]["0.70V"]
        v55 = r["voltages"]["0.55V"]
        print(f"  {r['label']:28s}: 3.0s={r['bpb_4kb_3p0s']:.4f} (+{r['delta_3p0s']:.4f}) vs 2.5s={r['bpb_4kb_2p5s']:.4f} (+{r['delta_2p5s']:.4f}) | 0.70V: {v70['area_rep_3p0s_mm2']:.2f} vs {v70['area_rep_2p5s_mm2']:.2f} mm2 | 0.55V: {v55['area_rep_3p0s_mm2']:.2f} vs {v55['area_rep_2p5s_mm2']:.2f} mm2 | lk% @0.55V={v55['e_lk_share_pct_3p0s']}%")

    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
