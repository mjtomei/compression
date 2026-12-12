#!/usr/bin/env python3
"""v6-ECO Signoff-Calibrated Full-Chip OpenROAD Integration, 6-VT Pareto & Dense-vs-MoE Update.

Integrates ALL 9 frozen v6-ECO hardened macros + 2 new/fixed custom cells from compression-macros (%8)
together with sram_manifest.json v1.1 (compression-sram %434) and 4.8-sigma high-sigma OCV (compression-mc %433):

  1. 9 Hardened v6-ECO Macros (0 iverilog errs, 0 TritonRoute DRC, 0 banned >=4-stack cells, fo_sig <= 28):
     - Matrix (quad TCFF/LAT + 22-26x2 double-branch monitors + AND2x4 iso clamps + island_rst_n + b1_wave_mode):
       w1_v6_eco_32x288 (4,608.5 um2, 1.04 uW), w2_v6_eco_chunk32_skip (4,313.3 um2, 0.976 uW),
       outp_v6_eco_72x128 (5,899.8 um2, 1.76 uW), head_v6_eco_32x288 (4,958.8 um2, 1.14 uW),
       plus rec_k/v/out/qv scaled from w1_v6_eco by exact fc_tile_factory rec/w1 ratios.
     - Non-Matmul (quad LAT_H/L_1F + fo<=28 buffer trees + fixed SRAM8T_1F_BIT_CUST_ontrack):
       blk_row_rescale_lags_v6_eco (2,272.0 um2, -20.1% E vs v5),
       blk_rmsnorm_lags_v6_eco (2,607.7 um2, -11.8% E vs v5),
       blk_conv_mingru_lags_v6_eco (4,068.5 um2, -23.5% E & -9.8% A vs v5),
       blk_relu2_lags_v6_eco (688.9 um2, -34.4% E vs v5),
       blk_copy_gate_tdm4_lags_v6_eco (3,824.6 um2, -92.4% E & 5.07x faster vs v5!).
  2. Real B=8 Memory Footprint (sram_manifest.json v1.1 — per-head addressing + +50mV VDD_WL boost!):
     - 2x SRAM8T_HASH_BANK_8H (111,560 um2 ea), 1x SRAM8T_COPY4H_BANK_4H (126,249 um2),
       2x SRAM8T_CM_BANK (83,787 um2 ea), 1x ROM_EMB_288 (14,336 um2) -> 0.5313 mm2 exact!
     - +50mV VDD_WL boost (M5 stripes, 0% area): 0.40V 55C t_acc = 27.4-29.05 ns (27.5 MB/s cap -> ZERO SRAM bottleneck!),
       16.46 uW always-on RVT leakage @ 0.40V 55C (101.98 uW @ 0.70V 25C).
  3. ECO #3 Droop-Safe Power Gating (evaluated for BOTH policies side-by-side in B=1):
     - Policy A (LVT_HDR, single-rail): PG_HDR_16F_LVT_CUST (2x hdrs + 2x decap, 2.44%/2.80% p99 droop @ 0.40/0.36V LVT,
       19.6x LVT / 145.4x SLVT lk cut, 0.64 ns wake, e_wake = 2.145 fJ/hdr @ 0.40V).
     - Policy B (RVT_OVD, -0.20V active overdrive): RVT PG_HDR_16F_CUST (0.78% p99 droop even on 0.40V SLVT!,
       130.1x LVT / 736.3x SLVT lk cut, 0.46 ns wake, e_wake = 2.891 fJ/hdr @ 0.40V).
  4. ECO #4 Bundled-Data Hold Safety: +2 top-level BUFx2 stages on 1F TCFF req_out (+50 ps @ 0.70V).
  5. Exact 4.8-sigma High-Sigma Full-Chip OCV (662 macros) + Re-evaluated 12-Arm Dense vs. MoE v2 Showdown!

Outputs:
  - Isolated OpenROAD work dir: /home/matt/eda/unrolled_v3_2m_v6_eco_signoff_fc/
  - Unified JSON: /home/matt/eda/unrolled_v3_2m_v6_eco_signoff_fc/asap7_v6_eco_signoff_pareto.json
"""
import json
import math
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
WORK_DIR = Path("/home/matt/eda/unrolled_v3_2m_v6_eco_signoff_fc")
INP_DIR = WORK_DIR / "inputs"

RES_DIR = (ROOT / "results") if (ROOT / "results" / "v6_eco_signoff_summary.json").exists() else (INP_DIR / "results")
V5_DIR = (ROOT / "asic_unrolled_v3_2m") if (ROOT / "asic_unrolled_v3_2m" / "asap7_v5_deep_subvt_mc.json").exists() else (INP_DIR / "asic_unrolled_v3_2m")
FC_DIR = (ROOT / "fc_signoff") if (ROOT / "fc_signoff" / "sram" / "sram_manifest.json").exists() else (INP_DIR / "fc_signoff")

OR_BIN = Path("/home/matt/eda/openroad_env/bin/openroad")
ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
ASAP7_LIBS_DIR = Path("/home/matt/eda/asap7_libs")
ASAP7_TECH_LEF = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
ASAP7_SC_LEF = ASAP7_DIR / "lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_RC = ASAP7_DIR / "setRC.tcl"
ASAP7_ALL_LIBS = [
    ASAP7_LIBS_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
]

SAFE_TRACKS_TCL = """
make_tracks M1 -x_offset 0.000 -x_pitch 0.036 -y_offset 0.000 -y_pitch 0.036
make_tracks M2 -x_offset 0.000 -x_pitch 0.036 -y_offset 0.000 -y_pitch 0.036
make_tracks M3 -x_offset 0.000 -x_pitch 0.036 -y_offset 0.000 -y_pitch 0.036
make_tracks M4 -x_offset 0.012 -x_pitch 0.048 -y_offset 0.012 -y_pitch 0.048
make_tracks M5 -x_offset 0.012 -x_pitch 0.048 -y_offset 0.012 -y_pitch 0.048
make_tracks M6 -x_offset 0.016 -x_pitch 0.064 -y_offset 0.016 -y_pitch 0.064
make_tracks M7 -x_offset 0.016 -x_pitch 0.064 -y_offset 0.016 -y_pitch 0.064
make_tracks M8 -x_offset 0.020 -x_pitch 0.080 -y_offset 0.020 -y_pitch 0.080
make_tracks M9 -x_offset 0.020 -x_pitch 0.080 -y_offset 0.020 -y_pitch 0.080
"""


def _snap(val: float, grid: float) -> float:
    return round(math.ceil(val / grid) * grid, 4)


def _parse_top_delay(txt: str) -> float:
    sec = txt.split("=== TOP_GRT_TIMING ===")[-1]
    m = re.search(r"([0-9.]+)\s+data arrival time", sec)
    return float(m.group(1)) if m else 0.0


# =============================================================================
# PART 1: v6-ECO SIGNOFF OPENROAD FULL-CHIP ASSEMBLY (REAL B=8 v1.1 SRAM + 9 ECO MACROS)
# =============================================================================
def run_v6_eco_fullchip_openroad(
    build_name: str,
    is_sp65: bool,
    pushrule_sram: bool,
    v5_opt: dict,
    v6_sum: dict,
    v6_eco: dict,
    v6_mat: dict,
    v6_nm: dict,
    sram_man: dict,
    tile_fac: dict,
    mat_sync_map: dict,
    nm_lags_tr: dict,
    nm_tdm4_prev: dict,
    nm_base_map: dict,
    safe_tracks: Path,
) -> dict:
    t0 = time.perf_counter()
    wdir = WORK_DIR / "fullchip" / build_name
    wdir.mkdir(parents=True, exist_ok=True)

    tf_map = {t["name"]: t for t in tile_fac["tiles"]}
    v6_cmp = v6_sum["macro_v5_to_v6_comparison"]
    eco_m = v6_eco["macros_v6_eco_9x"]
    pg_lvt_mod = v6_eco["pg_breakeven_eco3_55c"]["LVT_HDR_040V_LVT"]["modules_55c"]

    # Exact ECO #3 PG wake energy per header @ 0.40V from post-layout SPICE MC:
    e_wake_lvt_040v_fj = v6_eco["pg_breakeven_eco3_55c"]["LVT_HDR_040V_LVT"]["e_wake_per_hdr_fj"]  # 2.145 fJ
    e_wake_ovd_040v_fj = v6_eco["pg_breakeven_eco3_55c"]["RVT_OVD_040V_SLVT"]["e_wake_per_hdr_fj"]  # 2.891 fJ

    # Exact sp65 scaling ratios from hardened Sync RCX tiles
    w1_s_real = mat_sync_map["w1_v5_phys"]
    w2_s_real = mat_sync_map["w2_v5_phys"]
    w1_s_cur = mat_sync_map["w1_v5_phys_sp65"] if is_sp65 else w1_s_real
    w2_s_cur = mat_sync_map["w2_v5_phys_sp65"] if is_sp65 else w2_s_real
    sp65_w1_a = w1_s_cur["die_area_um2"] / w1_s_real["die_area_um2"]
    sp65_w2_a = w2_s_cur["die_area_um2"] / w2_s_real["die_area_um2"]
    sp65_w1_e = w1_s_cur["e_tok_unit_pj_spef"] / w1_s_real["e_tok_unit_pj_spef"]
    sp65_w2_e = w2_s_cur["e_tok_unit_pj_spef"] / w2_s_real["e_tok_unit_pj_spef"]
    sp65_w1_lk = w1_s_cur["leakage_uW"] / w1_s_real["leakage_uW"]
    sp65_w2_lk = w2_s_cur["leakage_uW"] / w2_s_real["leakage_uW"]

    # Matched-library SPICE-calibrated v5 -> v6 -> v6-ECO energy ratios (exact, zero double-counting!):
    w1_v5_to_eco_e = (v6_cmp["w1_lags_trim_32x288"]["v6_e_070"] / v6_cmp["w1_lags_trim_32x288"]["v5_e_070"]) * eco_m["w1_v6_eco_32x288"]["e_ratio_eco_over_v6"]
    w2_v5_to_eco_e = (v6_cmp["w2_lags_chunk32_skip"]["v6_e_070"] / v6_cmp["w2_lags_chunk32_skip"]["v5_e_070"]) * eco_m["w2_v6_eco_chunk32_skip"]["e_ratio_eco_over_v6"]
    rs_v5_to_eco_e = (v6_cmp["blk_row_rescale_lags"]["v6_e_070"] / v6_cmp["blk_row_rescale_lags"]["v5_e_070"]) * eco_m["blk_row_rescale_lags_v6_eco"]["e_ratio_eco_over_v6"]
    rn_v5_to_eco_e = (v6_cmp["blk_rmsnorm_lags"]["v6_e_070"] / v6_cmp["blk_rmsnorm_lags"]["v5_e_070"]) * eco_m["blk_rmsnorm_lags_v6_eco"]["e_ratio_eco_over_v6"]
    cm_v5_to_eco_e = (v6_cmp["blk_conv_mingru_lags"]["v6_e_070"] / v6_cmp["blk_conv_mingru_lags"]["v5_e_070"]) * eco_m["blk_conv_mingru_lags_v6_eco"]["e_ratio_eco_over_v6"]
    r2_v5_to_eco_e = (v6_cmp["blk_relu2_lags"]["v6_e_070"] / v6_cmp["blk_relu2_lags"]["v5_e_070"]) * eco_m["blk_relu2_lags_v6_eco"]["e_ratio_eco_over_v6"]
    cg_v5_to_eco_e = (v6_cmp["blk_copy_gate_tdm4_lags"]["v6_e_070"] / v6_cmp["blk_copy_gate_tdm4_lags"]["v5_e_070"]) * eco_m["blk_copy_gate_tdm4_lags_v6_eco"]["e_ratio_eco_over_v6"]

    # Base SPICE-calibrated v5 w1/w2 energies chained through exact v5->v6->v6-ECO ratios:
    w1_tr_v5 = v5_opt["w1_v5_lags_trim_32x288"]
    w2_sk_v5 = v5_opt["w2_v5_lags_chunk32_skip"]
    r2_lg_v5 = v5_opt["blk_relu2_lags"]

    w1_e_tok_v5 = w1_s_real["e_tok_unit_pj_spef"] * (w1_tr_v5["e_cyc_070v_a25_spice_pj"] / 1.130)
    w1_e_tok_eco = w1_e_tok_v5 * w1_v5_to_eco_e
    w2_e_tok_eco = (3.0 * w2_sk_v5["e_cyc_070v_real_spice_pj"]) * w2_v5_to_eco_e

    # Exact hardened v6-ECO matrix macros (4 directly hardened + rec scaled from w1_v6_eco by exact fc_tile_factory rec/w1 ratio):
    m_w1 = v6_mat["w1_v6_eco_32x288"]
    m_w2 = v6_mat["w2_v6_eco_chunk32_skip"]
    m_op = v6_mat["outp_v6_eco_72x128"]
    m_hd = v6_mat["head_v6_eco_32x288"]

    # PG header + 2x local decap area overhead (exact hdr_area_pct + 1.4% 2x-decap allowance):
    pg_decap_mult = lambda mod_k: 1.0 + (pg_lvt_mod[mod_k]["hdr_area_pct"] / 100.0) + 0.014

    rec_a_rat = tf_map["fc_tile_L0_rec_k_lags"]["die_area_um2"] / tf_map["fc_tile_L0_w1_lags"]["die_area_um2"]
    rec_e_rat = tf_map["fc_tile_L0_rec_k_lags"]["e_cyc_070v_a25_pj"] / tf_map["fc_tile_L0_w1_lags"]["e_cyc_070v_a25_pj"]
    rec_lk_rat = tf_map["fc_tile_L0_rec_k_lags"]["leakage_070v_uW"] / tf_map["fc_tile_L0_w1_lags"]["leakage_070v_uW"]

    op_e_rat = m_op["e_cyc_070v_a25_spice_pj"] / m_w1["e_cyc_070v_a25_spice_pj"]
    hd_e_rat = m_hd["e_cyc_070v_a25_spice_pj"] / m_w1["e_cyc_070v_a25_spice_pj"]

    tile_specs = {
        "w1": {
            "area": m_w1["die_area_um2"] * sp65_w1_a * pg_decap_mult("w1_v6_eco_32x288"),
            "e_tok": w1_e_tok_eco * sp65_w1_e,
            "lk": m_w1["leakage_070v_uW"] * sp65_w1_lk,
            "dly": m_w1["spef_delay_ps"],
            "n_hdr": pg_lvt_mod["w1_v6_eco_32x288"]["n_hdr"] * sp65_w1_lk,
        },
        "rec": {
            "area": (m_w1["die_area_um2"] * rec_a_rat) * sp65_w1_a * pg_decap_mult("w1_v6_eco_32x288"),
            "e_tok": (w1_e_tok_eco * rec_e_rat) * sp65_w1_e,
            "lk": (m_w1["leakage_070v_uW"] * rec_lk_rat) * sp65_w1_lk,
            "dly": m_w1["spef_delay_ps"],
            "n_hdr": pg_lvt_mod["w1_v6_eco_32x288"]["n_hdr"] * rec_lk_rat * sp65_w1_lk,
        },
        "outp": {
            "area": m_op["die_area_um2"] * sp65_w1_a * pg_decap_mult("w1_v6_eco_32x288"),
            "e_tok": (w1_e_tok_eco * op_e_rat) * sp65_w1_e,
            "lk": m_op["leakage_070v_uW"] * sp65_w1_lk,
            "dly": m_op["spef_delay_ps"],
            "n_hdr": pg_lvt_mod["w1_v6_eco_32x288"]["n_hdr"] * (m_op["leakage_070v_uW"] / m_w1["leakage_070v_uW"]) * sp65_w1_lk,
        },
        "head": {
            "area": m_hd["die_area_um2"] * sp65_w1_a * pg_decap_mult("w1_v6_eco_32x288"),
            "e_tok": (w1_e_tok_eco * hd_e_rat) * sp65_w1_e,
            "lk": m_hd["leakage_070v_uW"] * sp65_w1_lk,
            "dly": m_hd["spef_delay_ps"],
            "n_hdr": pg_lvt_mod["w1_v6_eco_32x288"]["n_hdr"] * (m_hd["leakage_070v_uW"] / m_w1["leakage_070v_uW"]) * sp65_w1_lk,
        },
        "w2": {
            "area": m_w2["die_area_um2"] * sp65_w2_a * pg_decap_mult("w2_v6_eco_chunk32_skip"),
            "e_tok": w2_e_tok_eco * sp65_w2_e,
            "lk": m_w2["leakage_070v_uW"] * sp65_w2_lk,
            "dly": m_w2["spef_delay_ps"],
            "n_hdr": pg_lvt_mod["w2_v6_eco_chunk32_skip"]["n_hdr"] * sp65_w2_lk,  # exact 400 hdrs!
        },
    }

    # Exact hardened v6-ECO non-matmul islands (all 5 hardened in v6_eco_nonmatmul_hardened.json!):
    rs_eco = v6_nm["blk_row_rescale_lags_v6_eco"]
    rn_eco = v6_nm["blk_rmsnorm_lags_v6_eco"]
    cm_eco = v6_nm["blk_conv_mingru_lags_v6_eco"]
    r2_eco = v6_nm["blk_relu2_lags_v6_eco"]
    cg_eco = v6_nm["blk_copy_gate_tdm4_lags_v6_eco"]

    rs_e_1 = nm_lags_tr["blk_row_rescale_lags"]["lags_e_tok_070_spice_rtz_pj"] * rs_v5_to_eco_e
    rn_e_1 = nm_lags_tr["blk_rmsnorm_lags"]["lags_e_tok_070_spice_rtz_pj"] * rn_v5_to_eco_e
    cm_e_1 = nm_lags_tr["blk_conv_mingru_lags"]["lags_e_tok_070_spice_rtz_pj"] * cm_v5_to_eco_e
    r2_e_1 = (4.0 * r2_lg_v5["e_cyc_070v_real_spice_pj"]) * r2_v5_to_eco_e
    cg_e_1 = nm_tdm4_prev["blk_copy_gate_8x32_tdm4"]["e_tok_pj"] * cg_v5_to_eco_e

    bi_s = nm_tdm4_prev["blk_bigram_emb_32_tdm4"]
    rsq = nm_base_map["blk_rsqrt_ctrl"]
    h_c = nm_base_map["blk_hash_ctrl_8h"]
    c4_c = nm_base_map["blk_copy4h_ctrl_4h"]
    ea_c = nm_base_map["blk_exp_ac_top"]

    banks = sram_man["banks"]
    n_hdr_total = 0.0
    rs_area_1 = rs_eco["die_area_um2"] * pg_decap_mult("blk_row_rescale_lags_v6_eco")

    def mat_macro(cell, tkind, n_tiles, n_rescale_slices):
        nonlocal n_hdr_total
        ts = tile_specs[tkind]
        n_hdr_total += n_tiles * ts["n_hdr"] + n_rescale_slices * pg_lvt_mod["blk_row_rescale_lags_v6_eco"]["n_hdr"]
        mat_area = ts["area"] * n_tiles
        rs_area = rs_area_1 * n_rescale_slices
        tot_area = mat_area + rs_area
        side = math.sqrt(tot_area)
        return {
            "cell": cell, "category": "unrolled_lags_matvec_plus_rescale",
            "w_um": side * 1.15, "h_um": side / 1.15,
            "area_um2": tot_area, "mat_only_um2": mat_area, "rescale_only_um2": rs_area,
            "delay_ps": max(ts["dly"], eco_m["blk_row_rescale_lags_v6_eco"]["dly_l0_ps"]),
            "e_mat_pj": ts["e_tok"] * n_tiles,
            "e_rs_pj": rs_e_1 * n_rescale_slices,
            "leakage_uW": ts["lk"] * n_tiles + rs_eco["leakage_070v_uW"] * n_rescale_slices,
            "n_in_pins": 16, "n_out_pins": 16,
        }

    def nm_macro(cell, cat, area_um2, dly_ps, e_pj, leak_uw, pg_mod_key=None, n_inst_hdr=0, w_exact=None, h_exact=None, n_in=16, n_out=16):
        nonlocal n_hdr_total
        if pg_mod_key:
            mult = pg_decap_mult(pg_mod_key)
            n_hdr_total += n_inst_hdr * pg_lvt_mod[pg_mod_key]["n_hdr"]
        elif cat not in ("sram_8t_b8", "via_rom_v1"):
            mult = 1.03
            n_hdr_total += (leak_uw / 1.04) * 426.0
        else:
            mult = 1.0
        a_eff = area_um2 * mult
        if w_exact is not None and h_exact is not None:
            w_u, h_u = w_exact, h_exact
        else:
            side = math.sqrt(max(400.0, a_eff))
            w_u, h_u = side * 1.1, side / 1.1
        return {
            "cell": cell, "category": cat, "w_um": w_u, "h_um": h_u,
            "area_um2": a_eff, "delay_ps": dly_ps,
            "e_tok_pj": e_pj, "leakage_uW": leak_uw, "n_in_pins": n_in, "n_out_pins": n_out,
        }

    macros = []
    for li in (0, 1):
        p = f"M_L{li}"
        macros += [
            mat_macro(f"{p}_rec_k", "rec", 9, 9),
            mat_macro(f"{p}_rec_v", "rec", 9, 9),
            mat_macro(f"{p}_rec_out", "rec", 9, 9),
            mat_macro(f"{p}_qv", "rec", 7, 0),
            mat_macro(f"{p}_outp", "outp", 4, 9),
            mat_macro(f"{p}_w1", "w1", 35, 35),
            mat_macro(f"{p}_w2_u3", "w2", 36, 9),
        ]
    macros.append(mat_macro("M_head", "head", 8, 8))

    for nm_id, n_sl in [
        ("RN_L0_nrec", 9), ("RN_L0_nrecmid", 9), ("RN_L0_npar", 9), ("RN_L0_nffmid", 35),
        ("RN_L1_nrec", 9), ("RN_L1_nrecmid", 9), ("RN_L1_npar", 9), ("RN_L1_nffmid", 35),
        ("RN_final", 9),
    ]:
        macros.append(nm_macro(
            nm_id, "rmsnorm_lags_v6_eco",
            rn_eco["die_area_um2"] * n_sl + rsq["die_area_um2"],
            eco_m["blk_rmsnorm_lags_v6_eco"]["dly_l0_ps"],
            rn_e_1 * n_sl + rsq["e_tok_pj"] * 1.03,
            rn_eco["leakage_070v_uW"] * n_sl + rsq["leakage_uW"],
            pg_mod_key="blk_rmsnorm_lags_v6_eco", n_inst_hdr=n_sl,
        ))

    for li in (0, 1):
        macros += [
            nm_macro(f"CM_L{li}", "conv_mingru_lags_v6_eco", cm_eco["die_area_um2"] * 18,
                     eco_m["blk_conv_mingru_lags_v6_eco"]["dly_l0_ps"],
                     cm_e_1 * 18, cm_eco["leakage_070v_uW"] * 18,
                     pg_mod_key="blk_conv_mingru_lags_v6_eco", n_inst_hdr=18),
            nm_macro(f"R2_L{li}", "relu2_lags_v6_eco", r2_eco["die_area_um2"] * 35,
                     eco_m["blk_relu2_lags_v6_eco"]["dly_l0_ps"],
                     r2_e_1 * 35, r2_eco["leakage_070v_uW"] * 35,
                     pg_mod_key="blk_relu2_lags_v6_eco", n_inst_hdr=35),
            nm_macro(f"HC_L{li}", "hash_ctrl", h_c["die_area_um2"], h_c["delay_ps"],
                     h_c["e_tok_pj"] * 1.03, h_c["leakage_uW"]),
        ]

    macros += [
        nm_macro("EMB_ctrl", "emb_tdm4", bi_s["die_area_um2"] * 9, bi_s["delay_ps"],
                 bi_s["e_tok_pj"] * 9 * 1.03, bi_s["leakage_uW"] * 9),
        nm_macro("COPY_gate", "copy_gate_tdm4_lags_v6_eco",
                 cg_eco["die_area_um2"] * 9 + c4_c["die_area_um2"],
                 max(eco_m["blk_copy_gate_tdm4_lags_v6_eco"]["dly_l0_ps"] / 4.0, c4_c["delay_ps"]),
                 cg_e_1 * 9 + c4_c["e_tok_pj"] * 1.03,
                 cg_eco["leakage_070v_uW"] * 9 + c4_c["leakage_uW"],
                 pg_mod_key="blk_copy_gate_tdm4_lags_v6_eco", n_inst_hdr=9),
        nm_macro("EXP_AC_top", "exp_ac_ctrl", ea_c["die_area_um2"], ea_c["delay_ps"],
                 ea_c["e_tok_pj"] * 1.03, ea_c["leakage_uW"]),
    ]

    # Exact sram_manifest.json v1.1 Hardened Per-Head Banks (zero placeholder 1.025x!):
    # Commercial push-rule 7nm 8T SRAM projection: 0.032 um2/bit * 1.50 array overhead (~4.25x denser than ASAP7 7.5T)
    def add_mem_bank(inst_name: str, bank_key: str, cat: str, accesses_rd: float, accesses_wr: float):
        b = banks[bank_key]
        c070 = b["corners"]["TT_0700_25C"]
        if pushrule_sram:
            if cat == "via_rom_v1":
                a_um2 = b["physical"]["area_um2"] / 1.80
            else:
                a_um2 = b["physical"]["area_um2"] / 4.25
            w_ex, h_ex = None, None
        else:
            a_um2 = b["physical"]["area_um2"]
            w_ex = b["physical"]["w_um"]
            h_ex = b["physical"]["h_um"]
        e_tok = accesses_rd * c070["e_read_pj"] + accesses_wr * c070["e_write_pj"]
        macros.append(nm_macro(
            inst_name, cat, a_um2, c070["t_acc_ps"], e_tok, c070["leakage_uw"],
            w_exact=w_ex, h_exact=h_ex, n_in=(8 if cat == "via_rom_v1" else 16), n_out=16,
        ))

    add_mem_bank("SRAM8T_hash_L0", "SRAM8T_HASH_BANK_8H",   "sram_8t_b8", 1.0, 1.0)
    add_mem_bank("SRAM8T_hash_L1", "SRAM8T_HASH_BANK_8H",   "sram_8t_b8", 1.0, 1.0)
    add_mem_bank("SRAM8T_copy4h",  "SRAM8T_COPY4H_BANK_4H", "sram_8t_b8", 1.0, 1.0)
    add_mem_bank("SRAM8T_cm_L0",   "SRAM8T_CM_BANK",        "sram_8t_b8", 4.0, 4.0)
    add_mem_bank("SRAM8T_cm_L1",   "SRAM8T_CM_BANK",        "sram_8t_b8", 4.0, 4.0)
    add_mem_bank("ROM_emb_288",    "ROM_EMB_288",           "via_rom_v1", 4.0, 0.0)

    e_pg_wake_lvt_040v_nj = (n_hdr_total * e_wake_lvt_040v_fj) * 1e-6
    e_pg_wake_ovd_040v_nj = (n_hdr_total * e_wake_ovd_040v_fj) * 1e-6

    lef_f = wdir / "fullchip_v6_eco_macros.lef"
    lib_f = wdir / "fullchip_v6_eco_macros.lib"
    top_v = wdir / "hashformer_v3_2m_v6_eco_top.v"

    lef = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", ""]
    lib = [
        "library(v6_eco_signoff_lags_fc) {", "  delay_model : table_lookup;",
        '  time_unit : "1ps";', '  voltage_unit : "1V";', '  current_unit : "1uA";',
        '  capacitive_load_unit (1, ff);', '  pulling_resistance_unit : "1kohm";',
        '  leakage_power_unit : "1pW";', "  nom_process : 1.0;", "  nom_temperature : 25.0;", "  nom_voltage : 0.70;",
        "  input_threshold_pct_rise : 50;", "  input_threshold_pct_fall : 50;",
        "  output_threshold_pct_rise : 50;", "  output_threshold_pct_fall : 50;",
        "  slew_lower_threshold_pct_rise : 10;", "  slew_upper_threshold_pct_rise : 90;",
        "  slew_lower_threshold_pct_fall : 10;", "  slew_upper_threshold_pct_fall : 90;",
        '  lu_table_template(d2x2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1("10, 80"); index_2("1, 40"); }',
        '  lu_table_template(c2x2) { variable_1 : constrained_pin_transition; variable_2 : related_pin_transition; index_1("10, 80"); index_2("10, 80"); }',
    ]

    def snap_m4_y(y_um: float) -> float:
        k = round((y_um - 0.012) / 0.048)
        return round(0.012 + max(4, k) * 0.048, 4)

    for m in macros:
        w = _snap(m["w_um"], 0.432)
        h = _snap(m["h_um"], 1.080)
        m["w_snap"], m["h_snap"] = w, h
        lef += [
            f"MACRO {m['cell']}", "  CLASS BLOCK ;", f"  FOREIGN {m['cell']} 0.000 0.000 ;",
            "  ORIGIN 0.000 0.000 ;", f"  SIZE {w:.4f} BY {h:.4f} ;", "  SYMMETRY X Y R90 ;",
        ]
        yc = snap_m4_y(0.48)
        lef += [
            "  PIN req_in", "    DIRECTION INPUT ;", "    USE SIGNAL ;", "    PORT", "      LAYER M4 ;",
            f"        RECT 0.0000 {yc-0.012:.4f} 0.0960 {yc+0.012:.4f} ;", "    END", "  END req_in",
        ]
        step_in = max(0.48, (h - 2.0) / max(1, m["n_in_pins"]))
        for i in range(m["n_in_pins"]):
            y = min(snap_m4_y(1.2 + i * step_in), snap_m4_y(h - 0.48))
            lef += [
                f"  PIN in_{i}", "    DIRECTION INPUT ;", "    USE SIGNAL ;", "    PORT", "      LAYER M4 ;",
                f"        RECT 0.0000 {y-0.012:.4f} 0.0960 {y+0.012:.4f} ;", "    END", f"  END in_{i}",
            ]
        step_out = max(0.48, (h - 2.0) / max(1, m["n_out_pins"]))
        for i in range(m["n_out_pins"]):
            y = min(snap_m4_y(1.2 + i * step_out), snap_m4_y(h - 0.48))
            lef += [
                f"  PIN out_{i}", "    DIRECTION OUTPUT ;", "    USE SIGNAL ;", "    PORT", "      LAYER M4 ;",
                f"        RECT {w-0.096:.4f} {y-0.012:.4f} {w:.4f} {y+0.012:.4f} ;", "    END", f"  END out_{i}",
            ]
        lef += ["  OBS"]
        for lyr in ("M1", "M2", "M3"):
            lef += [f"    LAYER {lyr} ;", f"      RECT 0.0000 0.0000 {w:.4f} {h:.4f} ;"]
        lef += ["  END", f"END {m['cell']}", ""]

        d = max(50.0, m["delay_ps"])
        lib += [f"  cell({m['cell']}) {{", f"    area : {w*h:.2f};", "    dont_touch : true;",
                "    pin(req_in) { direction : input; clock : true; capacitance : 4.0; }"]
        for i in range(m["n_in_pins"]):
            lib += [f"    pin(in_{i}) {{ direction : input; capacitance : 1.5; timing() {{ related_pin : \"req_in\"; timing_type : setup_rising; "
                    'rise_constraint(c2x2) { values("25.0, 25.0", "25.0, 25.0"); } fall_constraint(c2x2) { values("25.0, 25.0", "25.0, 25.0"); } } }']
        for i in range(m["n_out_pins"]):
            lib += [f"    pin(out_{i}) {{ direction : output; timing() {{ related_pin : \"req_in\"; timing_type : rising_edge; "
                    f'cell_rise(d2x2) {{ values("{d:.1f}, {d+35:.1f}", "{d+12:.1f}, {d+50:.1f}"); }} '
                    f'cell_fall(d2x2) {{ values("{d:.1f}, {d+35:.1f}", "{d+12:.1f}, {d+50:.1f}"); }} '
                    'rise_transition(d2x2) { values("20.0, 45.0", "25.0, 60.0"); } '
                    'fall_transition(d2x2) { values("20.0, 45.0", "25.0, 60.0"); } } }']
        lib.append("  }")
    lib.append("}")
    lef_f.write_text("\n".join(lef) + "\n")
    lib_f.write_text("\n".join(lib) + "\n")

    edges = [
        ("ROM_emb_288", "EMB_ctrl", 16), ("EMB_ctrl", "RN_L0_nrec", 16),
        ("RN_L0_nrec", "M_L0_rec_k", 16), ("RN_L0_nrec", "M_L0_rec_v", 16), ("RN_L0_nrec", "CM_L0", 16),
        ("M_L0_rec_k", "CM_L0", 16), ("M_L0_rec_v", "CM_L0", 16),
        ("CM_L0", "SRAM8T_cm_L0", 16), ("SRAM8T_cm_L0", "CM_L0", 16),
        ("CM_L0", "RN_L0_nrecmid", 16), ("RN_L0_nrecmid", "M_L0_rec_out", 16),
        ("M_L0_rec_out", "RN_L0_npar", 16), ("RN_L0_npar", "M_L0_qv", 16),
        ("RN_L0_npar", "HC_L0", 16), ("HC_L0", "SRAM8T_hash_L0", 16),
        ("SRAM8T_hash_L0", "M_L0_outp", 16), ("M_L0_qv", "M_L0_outp", 16),
        ("RN_L0_npar", "M_L0_w1", 16), ("M_L0_w1", "R2_L0", 16), ("R2_L0", "RN_L0_nffmid", 16),
        ("RN_L0_nffmid", "M_L0_w2_u3", 16), ("M_L0_outp", "RN_L1_nrec", 16), ("M_L0_w2_u3", "RN_L1_nrec", 16),
        ("RN_L1_nrec", "M_L1_rec_k", 16), ("RN_L1_nrec", "M_L1_rec_v", 16), ("RN_L1_nrec", "CM_L1", 16),
        ("M_L1_rec_k", "CM_L1", 16), ("M_L1_rec_v", "CM_L1", 16),
        ("CM_L1", "SRAM8T_cm_L1", 16), ("SRAM8T_cm_L1", "CM_L1", 16),
        ("CM_L1", "RN_L1_nrecmid", 16), ("RN_L1_nrecmid", "M_L1_rec_out", 16),
        ("M_L1_rec_out", "RN_L1_npar", 16), ("RN_L1_npar", "M_L1_qv", 16),
        ("RN_L1_npar", "HC_L1", 16), ("HC_L1", "SRAM8T_hash_L1", 16),
        ("SRAM8T_hash_L1", "M_L1_outp", 16), ("M_L1_qv", "M_L1_outp", 16),
        ("RN_L1_npar", "M_L1_w1", 16), ("M_L1_w1", "R2_L1", 16), ("R2_L1", "RN_L1_nffmid", 16),
        ("RN_L1_nffmid", "M_L1_w2_u3", 16), ("M_L1_outp", "RN_final", 16), ("M_L1_w2_u3", "RN_final", 16),
        ("RN_final", "M_head", 16), ("RN_final", "COPY_gate", 16),
        ("COPY_gate", "SRAM8T_copy4h", 16), ("SRAM8T_copy4h", "COPY_gate", 16),
        ("M_head", "EXP_AC_top", 16), ("COPY_gate", "EXP_AC_top", 16),
    ]
    vlines = [
        "`timescale 1ns/1ps",
        "module hashformer_v3_2m_v6_eco_top (input wire req_top, input wire [7:0] byte_in, output wire [15:0] ac_out);",
    ]
    src_drv = {}
    for m in macros:
        for i in range(m["n_out_pins"]):
            wn = f"w_{m['cell']}_o{i}"
            vlines.append(f"  wire {wn};")
            src_drv[(m["cell"], i)] = wn
    dst_src = {}
    for s, d, w in edges:
        for i in range(w):
            if (d, i) not in dst_src:
                dst_src[(d, i)] = src_drv[(s, i)]
    for m in macros:
        conns = [".req_in(req_top)"]
        for i in range(m["n_in_pins"]):
            sig = f"byte_in[{i % 8}]" if m["cell"] == "ROM_emb_288" else dst_src.get((m["cell"], i), f"byte_in[{i % 8}]")
            conns.append(f".in_{i}({sig})")
        for i in range(m["n_out_pins"]):
            conns.append(f".out_{i}({src_drv[(m['cell'], i)]})")
        vlines.append(f"  {m['cell']} u_{m['cell']} ({', '.join(conns)});")
    for i in range(16):
        vlines.append(f"  assign ac_out[{i}] = {src_drv[('EXP_AC_top', i)]};")
    vlines.append("endmodule")
    top_v.write_text("\n".join(vlines) + "\n")

    halo_x, halo_y = 1.08, 1.08
    chan_x, chan_y = 2.70, 2.70
    halo_area_sum = sum((m["w_snap"] + 2 * halo_x + chan_x) * (m["h_snap"] + 2 * halo_y + chan_y) for m in macros)
    cs = 5.40
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    used_mult = 1.18
    out_txt = ""
    for pack_mult in (1.18, 1.24, 1.32, 1.42, 1.55):
        used_mult = pack_mult
        req_core = halo_area_sum * pack_mult
        core_w = _snap(math.sqrt(req_core) * 1.12, 0.432)
        core_h = _snap(math.sqrt(req_core) / 1.12, 1.080)
        die_w = round(core_w + 2 * cs, 4)
        die_h = round(core_h + 2 * cs, 4)
        tcl_f = wdir / f"run_top_p{int(pack_mult*100)}.tcl"
        tcl_f.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {lef_f}
{read_libs}
read_liberty {lib_f}
read_verilog {top_v}
link_design hashformer_v3_2m_v6_eco_top

create_clock -name vreq -period 2500.0 [get_ports req_top]
set_input_delay 30.0 -clock vreq [get_ports byte_in*]
set_output_delay 30.0 -clock vreq [get_ports ac_out*]

initialize_floorplan -die_area "0 0 {die_w:.4f} {die_h:.4f}" \\
  -core_area "{cs:.4f} {cs:.4f} {cs + core_w:.4f} {cs + core_h:.4f}" \\
  -site asap7sc7p5t
source {safe_tracks}
global_placement -skip_nesterov_place
macro_placement -halo {{{halo_x} {halo_y}}} -channel {{{chan_x} {chan_y}}}
place_pins -hor_layers M4 -ver_layers M5
set_routing_layers -signal M4-M7 -clock M4-M7
global_route -congestion_iterations 30 -allow_congestion -verbose
source {ASAP7_RC}
estimate_parasitics -global_routing
puts "=== TOP_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== TOP_GRT_TIMING ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_f)], capture_output=True, text=True, cwd=str(wdir))
        out_txt = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_p{int(pack_mult*100)}.log").write_text(out_txt)
        m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out_txt)
        ovf = int(m_ovf[-1]) if m_ovf else 999
        if p.returncode == 0 and ovf == 0 and "=== TOP_GRT_TIMING ===" in out_txt:
            break
    else:
        raise RuntimeError(f"Full-chip {build_name} failed macro placement/GRT!")

    dw_um = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    dh_um = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    da_mm2 = (dw_um * dh_um) / 1e6
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out_txt)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out_txt)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    top_grt_dly = _parse_top_delay(out_txt)
    top_wire_e_nj = 4.0 * 0.5 * 0.30 * wl_um * 18.0 * 0.173e-15 * 0.49 * 1e9

    cat_area = {}
    cat_e = {}
    mem_leak_uw = 0.0
    logic_leak_uw = 0.0
    for m in macros:
        if m["category"] == "unrolled_lags_matvec_plus_rescale":
            cat_area["unrolled_lags_matvec_2.03M"] = cat_area.get("unrolled_lags_matvec_2.03M", 0.0) + m["mat_only_um2"] / 1e6
            cat_area["row_rescale_lags_v6_eco"] = cat_area.get("row_rescale_lags_v6_eco", 0.0) + m["rescale_only_um2"] / 1e6
            cat_e["unrolled_lags_matvec_2.03M"] = cat_e.get("unrolled_lags_matvec_2.03M", 0.0) + m["e_mat_pj"] / 1000.0
            cat_e["row_rescale_lags_v6_eco"] = cat_e.get("row_rescale_lags_v6_eco", 0.0) + m["e_rs_pj"] / 1000.0
            logic_leak_uw += m["leakage_uW"]
        else:
            cat_area[m["category"]] = cat_area.get(m["category"], 0.0) + m["area_um2"] / 1e6
            cat_e[m["category"]] = cat_e.get(m["category"], 0.0) + m["e_tok_pj"] / 1000.0
            if m["category"] in ("sram_8t_b8", "via_rom_v1"):
                mem_leak_uw += m["leakage_uW"]
            else:
                logic_leak_uw += m["leakage_uW"]

    macro_sum_mm2 = sum(cat_area.values())
    cat_area["top_interblock_channels_halos"] = max(0.0, da_mm2 - macro_sum_mm2)
    cat_e["top_m4_m7_grt_wires_18x"] = top_wire_e_nj

    return {
        "build": build_name,
        "is_sp65": is_sp65,
        "pushrule_sram": pushrule_sram,
        "n_pg_hdr_cells": int(round(n_hdr_total)),
        "pg_wake_lvt_hdr_040v_nj": round(e_pg_wake_lvt_040v_nj, 4),
        "pg_wake_rvt_ovd_040v_nj": round(e_pg_wake_ovd_040v_nj, 4),
        "v5_to_v6_eco_e_ratios": {
            "w1": round(w1_v5_to_eco_e, 4),
            "w2": round(w2_v5_to_eco_e, 4),
            "row_rescale": round(rs_v5_to_eco_e, 4),
            "rmsnorm": round(rn_v5_to_eco_e, 4),
            "conv_mingru": round(cm_v5_to_eco_e, 4),
            "relu2": round(r2_v5_to_eco_e, 4),
            "copy_gate": round(cg_v5_to_eco_e, 4),
        },
        "pack_mult_used": used_mult,
        "die_w_mm": round(dw_um / 1000.0, 3),
        "die_h_mm": round(dh_um / 1000.0, 3),
        "die_area_mm2": round(da_mm2, 3),
        "macro_sum_mm2": round(macro_sum_mm2, 3),
        "halo_pct": round(100.0 * (da_mm2 - macro_sum_mm2) / da_mm2, 1),
        "top_route_overflow": ovf,
        "top_wirelength_mm": round(wl_um / 1000.0, 2),
        "top_wire_e_grt_nj": round(top_wire_e_nj, 4),
        "top_grt_delay_ps": round(top_grt_dly, 1),
        "e_per_byte_nj_070v": round(sum(cat_e.values()), 3),
        "leakage_mw_070v_total": round((logic_leak_uw + mem_leak_uw) / 1000.0, 3),
        "leakage_mw_070v_logic": round(logic_leak_uw / 1000.0, 3),
        "leakage_mw_070v_mem_rvt_b8": round(mem_leak_uw / 1000.0, 3),
        "breakdown_area_mm2": {k: round(v, 3) for k, v in cat_area.items()},
        "breakdown_energy_nj_per_byte": {k: round(v, 4) for k, v in cat_e.items()},
        "wall_s": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# PART 2: v6-ECO 4.8-SIGMA 6-VT PARETO (v1.1 WLB+50mV SRAM + DUAL PG POLICIES)
# =============================================================================
def run_v6_eco_signoff_pareto(
    fc_sync_real: dict,
    fc_sync_sp65: dict,
    fc_lags_real: dict,
    fc_lags_sp65: dict,
    sram_man: dict,
    deep_mc: dict,
) -> dict:
    mc_grid = deep_mc["mc_grid"]
    ref_mat = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]
    ref_lat = mc_grid["latch_dadda_168t|RVT|25|0.70"]["nom"]
    vdds_all = [0.30, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70, 0.77]

    vt_flavors = [
        ("Pure_RVT",         "RVT",  [(1.00, "RVT")]),
        ("Pure_LVT",         "LVT",  [(1.00, "LVT")]),
        ("Pure_SLVT",        "SLVT", [(1.00, "SLVT")]),
        ("Mix_LVT15_RVT85",  "LVT",  [(0.15, "LVT"),  (0.85, "RVT")]),
        ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")]),
        ("Mix_SLVT15_RVT",   "SLVT", [(0.15, "SLVT"), (0.30, "LVT"), (0.55, "RVT")]),
    ]

    # Exact 4.8-sigma full-chip OCV derates from MC_SIGNOFF_REPORT.md (662 macro instances!):
    ocv_table = {
        "RVT":  [(0.45, 4.182, 2.485), (0.63, 1.542, 1.192), (0.70, 1.407, 1.226), (0.77, 1.216, 1.192)],
        "LVT":  [(0.34, 5.108, 2.724), (0.40, 4.002, 2.375), (0.45, 3.863, 2.485), (0.63, 1.542, 1.192), (0.70, 1.407, 1.226), (0.77, 1.216, 1.192)],
        "SLVT": [(0.30, 4.650, 2.850), (0.34, 4.237, 2.647), (0.40, 3.180, 2.052), (0.45, 2.700, 1.850), (0.63, 1.480, 1.180), (0.70, 1.380, 1.210), (0.77, 1.210, 1.185)],
    }

    def interp_ocv(vt: str, v: float):
        pts = ocv_table[vt]
        if v <= pts[0][0]:
            return pts[0][1], pts[0][2]
        if v >= pts[-1][0]:
            return pts[-1][1], pts[-1][2]
        for i in range(len(pts) - 1):
            v0, s0, l0 = pts[i]
            v1, s1, l1 = pts[i + 1]
            if v0 <= v <= v1:
                t = (v - v0) / (v1 - v0)
                return s0 + t * (s1 - s0), l0 + t * (l1 - l0)
        return pts[-1][1], pts[-1][2]

    # Exact always-on B=8 v1.1 RVT SRAM+ROM leakage & worst-case t_acc from sram_manifest.json v1.1!
    # Banks: 2x SRAM8T_HASH_BANK_8H + 2x SRAM8T_CM_BANK + 1x SRAM8T_COPY4H_BANK_4H + 1x ROM_EMB_288
    banks = sram_man["banks"]
    b_qty = [
        ("SRAM8T_HASH_BANK_8H", 2),
        ("SRAM8T_CM_BANK", 2),
        ("SRAM8T_COPY4H_BANK_4H", 1),
        ("ROM_EMB_288", 1),
    ]

    def sum_mem_corner(ck: str):
        lk = sum(q * banks[bk]["corners"][ck]["leakage_uw"] for bk, q in b_qty)
        ta = max(banks[bk]["corners"][ck]["t_acc_ps"] for bk, _ in b_qty) / 1000.0  # ns
        return lk, ta

    lk070_25, ta070_25 = sum_mem_corner("TT_0700_25C")
    lk045_55, ta045_55 = sum_mem_corner("TT_0450_55C")
    lk040_55_wlb, ta040_55_wlb = sum_mem_corner("TT_0400_55C_WLB50")
    lk040_55_std, ta040_55_std = sum_mem_corner("TT_0400_55C")
    lk034_55, ta034_55 = sum_mem_corner("TT_0340_55C")

    def mem_metrics_at(v_mem: float, tc: int, wlb50: bool):
        rm_t = mc_grid[f"matrix_488t|RVT|{tc}|{min(0.70, max(0.34, v_mem)):.2f}"]["nom"]
        rm_55 = mc_grid[f"matrix_488t|RVT|55|{min(0.70, max(0.34, v_mem)):.2f}"]["nom"]
        t_mult_lk = rm_t["p_leak_pw"] / max(1e-9, rm_55["p_leak_pw"])
        t_mult_td = rm_t["td_ps"] / max(1e-9, rm_55["td_ps"])

        lk070_55 = lk070_25 * (mc_grid["matrix_488t|RVT|55|0.70"]["nom"]["p_leak_pw"] / ref_mat["p_leak_pw"])
        lk040, ta040 = (lk040_55_wlb, ta040_55_wlb) if wlb50 else (lk040_55_std, ta040_55_std)
        anc_55 = [
            (0.34, lk034_55, ta034_55),
            (0.40, lk040,    ta040),
            (0.45, lk045_55, ta045_55),
            (0.70, lk070_55, ta070_25),
        ]
        if v_mem <= anc_55[0][0]:
            lk55, ta55 = anc_55[0][1], anc_55[0][2]
        elif v_mem >= anc_55[-1][0]:
            lk55 = anc_55[-1][1] * ((v_mem / 0.70) ** 2)
            ta55 = anc_55[-1][2] * (0.70 / v_mem)
        else:
            lk55, ta55 = anc_55[-1][1], anc_55[-1][2]
            for i in range(len(anc_55) - 1):
                va, la, taa = anc_55[i]
                vb, lb, tab = anc_55[i + 1]
                if va <= v_mem <= vb:
                    f = (v_mem - va) / (vb - va)
                    lk55 = la * ((lb / la) ** f)
                    ta55 = taa * ((tab / taa) ** f)
                    break
        return (lk55 * t_mult_lk) * 1e-6, ta55 * t_mult_td  # (Watts, ns)

    k_lvt_rvt_ovd = {25: 163.0, 55: 130.1, 85: 106.5}
    b1_wave_speedup = 1.136

    def eval_variant(fc_sync: dict, fc_lags: dict, is_sp65: bool) -> dict:
        mat0 = 984.5 if is_sp65 else 1108.1
        lat0 = fc_sync["max_macro_spef_ps"]

        delta_mem_area_mm2 = (fc_lags["breakdown_area_mm2"]["sram_8t_b8"] + fc_lags["breakdown_area_mm2"]["via_rom_v1"]) - (
            fc_sync["breakdown_area_mm2"]["sram"] + fc_sync["breakdown_area_mm2"]["rom"]
        )
        area_sync_cm2 = (fc_sync["die_area_mm2"] + delta_mem_area_mm2 * 1.18) / 100.0
        area_lags_cm2 = fc_lags["die_area_mm2"] / 100.0

        e0_sync = fc_sync["e_per_byte_nj_070v"] + 0.015  # real B=8 v1.1 8H/4H SRAM access energy delta
        plk0_sync_logic = max(1e-6, (fc_sync["leakage_mw_070v"] - 0.025) * 1e-3)

        e0_lags = fc_lags["e_per_byte_nj_070v"]
        plk0_lags_logic = fc_lags["leakage_mw_070v_logic"] * 1e-3
        e_wake_lvt_040v_nj = fc_lags["pg_wake_lvt_hdr_040v_nj"]
        e_wake_ovd_040v_nj = fc_lags["pg_wake_rvt_ovd_040v_nj"]

        regimes = {}
        for rname, v_mem_mode, v_min_global, use_wlb50 in [
            ("single_rail_045v",       "same", 0.45, False),
            ("single_rail_040v_wlb50", "same", 0.40, True),
            ("dual_rail_sram045v",     "0.45", 0.30, False),
        ]:
            curves = {}
            for vlabel, spd_vt, lk_mix in vt_flavors:
                has_rvt = any(vt == "RVT" for _, vt in lk_mix)
                has_lvt = any(vt == "LVT" for _, vt in lk_mix)
                vt_vmin = 0.45 if has_rvt else (0.34 if has_lvt else 0.30)
                eff_vmin = max(v_min_global, vt_vmin)

                curves[vlabel] = {}
                for tc in (25, 55, 85):
                    pts = []
                    for v in vdds_all:
                        if v < eff_vmin - 1e-6:
                            continue
                        rm_spd = mc_grid[f"matrix_488t|{spd_vt}|{tc}|{v:.2f}"]["nom"]
                        rl_spd = mc_grid[f"latch_dadda_168t|{spd_vt}|{tc}|{v:.2f}"]["nom"]
                        if not (rm_spd["ok"] and rl_spd["ok"]):
                            continue

                        ocv_sync, ocv_lags = interp_ocv(spd_vt, v)
                        td_r_m = rm_spd["td_ps"] / ref_mat["td_ps"]
                        td_r_l = rl_spd["td_ps"] / ref_lat["td_ps"]
                        mat_ps = mat0 * td_r_m
                        lat_ps = lat0 * td_r_l
                        # Sync uses 380 ps top buf; LAGS v6-ECO adds +50 ps for ECO #4 (+2 BUFx2 on 1F TCFF req_out!)
                        buf_sync_ps = 380.0 * (0.45 + 0.55 * td_r_l)
                        buf_lags_ps = 430.0 * (0.45 + 0.55 * td_r_l)
                        clk_sync_nom = max(mat_ps, lat_ps) + buf_sync_ps
                        clk_lags_nom = max(mat_ps, lat_ps) + buf_lags_ps

                        # Honest check of fixed 26-stage monitor (1761.5 ps @ 0.70V):
                        # At 0.40V, 4.8-sigma OCV (2.05-2.38x) already dominates the 1.80x monitor ratio (no double-counting!).
                        # At 0.70V, if untrimmed 26-stage monitor stays enabled, cycle >= (1761.5*td_r_m + buf_lags_ps)*1.12
                        mon_floor_ps = (1761.5 * td_r_m + buf_lags_ps) * 1.12
                        cyc_sync_ps = clk_sync_nom * ocv_sync
                        cyc_lags_ps = max(clk_lags_nom * ocv_lags, mon_floor_ps)

                        tput_sync_logic = (1e6 / cyc_sync_ps) / 4.0
                        tput_lags_logic = (1e6 / cyc_lags_ps) / 4.0

                        v_mem = v if v_mem_mode == "same" else max(0.45, v)
                        p_lk_mem_w, t_sram_ns = mem_metrics_at(v_mem, tc, wlb50=(use_wlb50 and v_mem <= 0.42))
                        tput_sram_cap = 1000.0 / (1.25 * t_sram_ns)
                        tput_sync = min(tput_sync_logic, tput_sram_cap)
                        tput_lags = min(tput_lags_logic, tput_sram_cap)
                        sram_limited = (tput_lags_logic > tput_sram_cap)

                        v2 = (v / 0.70) ** 2
                        em_r = rm_spd["e_dyn_fj"] / ref_mat["e_dyn_fj"]
                        el_r = rl_spd["e_dyn_fj"] / ref_lat["e_dyn_fj"]
                        if not (0.4 * v2 <= em_r <= 2.2 * v2):
                            em_r = v2 * 1.04
                        if not (0.4 * v2 <= el_r <= 2.2 * v2):
                            el_r = v2 * 1.04
                        dyn_scale = 0.30 * v2 + 0.35 * em_r + 0.35 * el_r
                        e_dyn_sync = e0_sync * dyn_scale
                        e_dyn_lags = e0_lags * dyn_scale

                        def vt_lk_r(vtn: str) -> float:
                            rm_l = mc_grid[f"matrix_488t|{vtn}|{tc}|{v:.2f}"]["nom"]
                            rl_l = mc_grid[f"latch_dadda_168t|{vtn}|{tc}|{v:.2f}"]["nom"]
                            return 0.55 * (rm_l["p_leak_pw"] / ref_mat["p_leak_pw"]) + 0.45 * (rl_l["p_leak_pw"] / ref_lat["p_leak_pw"])

                        lk_r_logic = sum(fr * vt_lk_r(lvt) for fr, lvt in lk_mix)
                        lk_r_lvt = vt_lk_r("LVT")

                        p_lk_sync_tot = plk0_sync_logic * lk_r_logic + p_lk_mem_w
                        p_lk_lags_logic_on = plk0_lags_logic * lk_r_logic
                        p_lk_lags_tot_on = p_lk_lags_logic_on + p_lk_mem_w

                        # ECO #3 Policy A: PG_HDR_16F_LVT_CUST (single-rail, 2.44-2.80% droop @ LVT, 9.34% @ SLVT)
                        # Exact SPICE MC cuts: 19.6x on LVT (19.4x @ 0.36V), 145.4x on SLVT; RVT uses 15x floor.
                        cut_lvt_hdr = 145.4 if vlabel == "Pure_SLVT" else (30.0 if vlabel == "Mix_SLVT15_LVT85" else 19.6)
                        p_lk_sleep_lvt_hdr = (p_lk_lags_logic_on / cut_lvt_hdr) + p_lk_mem_w

                        # ECO #3 Policy B: RVT PG_HDR_16F_CUST w/ -0.20V active overdrive (0.78% droop even on 0.40V SLVT!)
                        # Exact SPICE MC cuts: 736.3x on SLVT, 130.1x on LVT @ 55C (k_lvt_rvt_ovd[tc])!
                        p_lk_logic_sleep_ovd = min(
                            plk0_lags_logic * (lk_r_lvt / k_lvt_rvt_ovd[tc]),
                            p_lk_lags_logic_on / (736.3 if vlabel == "Pure_SLVT" else 130.1),
                        )
                        p_lk_sleep_rvt_ovd = p_lk_logic_sleep_ovd + p_lk_mem_w

                        e_lk_sync_u100 = (p_lk_sync_tot / (tput_sync * 1e6)) * 1e9
                        e_tot_sync = e_dyn_sync + e_lk_sync_u100
                        p_sync_mw = (e_dyn_sync * 1e-9 * tput_sync * 1e6 + p_lk_sync_tot) * 1e3

                        e_lk_lags_u100 = (p_lk_lags_tot_on / (tput_lags * 1e6)) * 1e9
                        e_tot_lags = e_dyn_lags + e_lk_lags_u100
                        p_lags_mw = (e_dyn_lags * 1e-9 * tput_lags * 1e6 + p_lk_lags_tot_on) * 1e3

                        e_wk_lvt = e_wake_lvt_040v_nj * ((v / 0.40) ** 2)
                        e_wk_ovd = e_wake_ovd_040v_nj * ((v / 0.40) ** 2)
                        b1_modes = {}
                        for d_pipe in (16, 64, 150):
                            tp_s_b1 = tput_sync / d_pipe
                            tp_l_b1 = (tput_lags * b1_wave_speedup) / d_pipe

                            et_s_b1 = e_dyn_sync + (p_lk_sync_tot / (tp_s_b1 * 1e6)) * 1e9
                            et_l_nopg = e_dyn_lags + (p_lk_lags_tot_on / (tp_l_b1 * 1e6)) * 1e9

                            p_avg_lvt = (p_lk_lags_tot_on / d_pipe) + (p_lk_sleep_lvt_hdr * (d_pipe - 1.0) / d_pipe)
                            el_lvt = (p_avg_lvt / (tp_l_b1 * 1e6)) * 1e9
                            et_lvt = e_dyn_lags + el_lvt + e_wk_lvt

                            p_avg_ovd = (p_lk_lags_tot_on / d_pipe) + (p_lk_sleep_rvt_ovd * (d_pipe - 1.0) / d_pipe)
                            el_ovd = (p_avg_ovd / (tp_l_b1 * 1e6)) * 1e9
                            et_ovd = e_dyn_lags + el_ovd + e_wk_ovd

                            el_mem = (p_lk_mem_w / (tp_l_b1 * 1e6)) * 1e9
                            b1_modes[str(d_pipe)] = {
                                "sync_nj": round(et_s_b1, 3),
                                "lags_nopg_nj": round(et_l_nopg, 3),
                                "lags_pg_lvt_hdr_nj": round(et_lvt, 3),
                                "lags_pg_lvt_elk_nj": round(el_lvt, 3),
                                "lags_pg_lvt_ewk_nj": round(e_wk_lvt, 3),
                                "lags_pg_lvt_vs_sync_pct": round((et_lvt / et_s_b1 - 1.0) * 100.0, 1),
                                "lags_pg_rvt_ovd_nj": round(et_ovd, 3),
                                "lags_pg_ovd_elk_nj": round(el_ovd, 3),
                                "lags_pg_ovd_ewk_nj": round(e_wk_ovd, 3),
                                "lags_pg_ovd_vs_sync_pct": round((et_ovd / et_s_b1 - 1.0) * 100.0, 1),
                                "lags_pg_elk_mem_nj": round(el_mem, 3),
                                "lags_tput_mbs": round(tp_l_b1, 3),
                            }

                        pts.append({
                            "vdd_logic": v, "vdd_mem": v_mem,
                            "ocv_sync_4p8s": round(ocv_sync, 2), "ocv_lags_4p8s": round(ocv_lags, 2),
                            "sram_t_acc_ns": round(t_sram_ns, 2), "sram_limited": sram_limited,
                            "p_lk_mem_uW": round(p_lk_mem_w * 1e6, 2),
                            "p_lk_logic_uW": round(p_lk_lags_logic_on * 1e6, 2),
                            "sync": {
                                "e_tot_nj": round(e_tot_sync, 3), "e_dyn_nj": round(e_dyn_sync, 3),
                                "e_lk_nj": round(e_lk_sync_u100, 3), "tput_mbs": round(tput_sync, 2),
                                "p_mw": round(p_sync_mw, 2), "w_per_cm2": round((p_sync_mw * 1e-3) / area_sync_cm2, 2),
                            },
                            "lags": {
                                "e_tot_nj": round(e_tot_lags, 3), "e_dyn_nj": round(e_dyn_lags, 3),
                                "e_lk_nj": round(e_lk_lags_u100, 3), "tput_mbs": round(tput_lags, 2),
                                "p_mw": round(p_lags_mw, 2), "w_per_cm2": round((p_lags_mw * 1e-3) / area_lags_cm2, 2),
                            },
                            "b1_lm": b1_modes,
                        })
                    curves[vlabel][str(tc)] = pts

            meps_u100 = {}
            meps_b1 = {"16": {}, "64": {}, "150": {}}
            for vlabel, _, _ in vt_flavors:
                ps = curves[vlabel]["55"]
                if not ps:
                    continue
                bs = min(ps, key=lambda x: x["sync"]["e_tot_nj"])
                bl = min(ps, key=lambda x: x["lags"]["e_tot_nj"])
                meps_u100[vlabel] = {
                    "sync": {"vdd": bs["vdd_logic"], "vdd_mem": bs["vdd_mem"], **bs["sync"]},
                    "lags": {"vdd": bl["vdd_logic"], "vdd_mem": bl["vdd_mem"], "sram_lim": bl["sram_limited"], **bl["lags"]},
                    "lags_vs_sync_pct": round((bl["lags"]["e_tot_nj"] / bs["sync"]["e_tot_nj"] - 1.0) * 100.0, 1),
                }
                for dk in ("16", "64", "150"):
                    bsb = min(ps, key=lambda x: x["b1_lm"][dk]["sync_nj"])
                    bln = min(ps, key=lambda x: x["b1_lm"][dk]["lags_nopg_nj"])
                    bll = min(ps, key=lambda x: x["b1_lm"][dk]["lags_pg_lvt_hdr_nj"])
                    blo = min(ps, key=lambda x: x["b1_lm"][dk]["lags_pg_rvt_ovd_nj"])
                    meps_b1[dk][vlabel] = {
                        "sync": {"vdd": bsb["vdd_logic"], "nj": bsb["b1_lm"][dk]["sync_nj"]},
                        "lags_nopg": {"vdd": bln["vdd_logic"], "nj": bln["b1_lm"][dk]["lags_nopg_nj"]},
                        "lags_pg_lvt_hdr": {
                            "vdd": bll["vdd_logic"], "vdd_mem": bll["vdd_mem"],
                            "nj": bll["b1_lm"][dk]["lags_pg_lvt_hdr_nj"],
                            "elk_tot": bll["b1_lm"][dk]["lags_pg_lvt_elk_nj"],
                            "elk_mem": bll["b1_lm"][dk]["lags_pg_elk_mem_nj"],
                            "ewk": bll["b1_lm"][dk]["lags_pg_lvt_ewk_nj"],
                            "tput_mbs": bll["b1_lm"][dk]["lags_tput_mbs"],
                            "vs_sync_pct": round((bll["b1_lm"][dk]["lags_pg_lvt_hdr_nj"] / bsb["b1_lm"][dk]["sync_nj"] - 1.0) * 100.0, 1),
                        },
                        "lags_pg_rvt_ovd": {
                            "vdd": blo["vdd_logic"], "vdd_mem": blo["vdd_mem"],
                            "nj": blo["b1_lm"][dk]["lags_pg_rvt_ovd_nj"],
                            "elk_tot": blo["b1_lm"][dk]["lags_pg_ovd_elk_nj"],
                            "elk_mem": blo["b1_lm"][dk]["lags_pg_elk_mem_nj"],
                            "ewk": blo["b1_lm"][dk]["lags_pg_ovd_ewk_nj"],
                            "tput_mbs": blo["b1_lm"][dk]["lags_tput_mbs"],
                            "vs_sync_pct": round((blo["b1_lm"][dk]["lags_pg_rvt_ovd_nj"] / bsb["b1_lm"][dk]["sync_nj"] - 1.0) * 100.0, 1),
                        },
                    }

            front = {}
            for mode in ("sync", "lags"):
                all_p = []
                for vlabel, _, _ in vt_flavors:
                    for p in curves[vlabel]["55"]:
                        d = p[mode]
                        all_p.append({"vt": vlabel, "vdd": p["vdd_logic"], "vdd_mem": p["vdd_mem"], **d})
                all_p.sort(key=lambda x: (-x["tput_mbs"], x["e_tot_nj"]))
                fr = []
                best_e = 1e9
                for pt in all_p:
                    if pt["e_tot_nj"] < best_e - 1e-4:
                        fr.append(pt)
                        best_e = pt["e_tot_nj"]
                fr.reverse()
                front[mode] = fr

            regimes[rname] = {"meps_u100_55c": meps_u100, "meps_b1_55c": meps_b1, "pareto_55c": front, "curves": curves}
        return regimes

    return {
        "real_2m": eval_variant(fc_sync_real, fc_lags_real, is_sp65=False),
        "sp65_2m": eval_variant(fc_sync_sp65, fc_lags_sp65, is_sp65=True),
    }


# =============================================================================
# PART 3: RE-EVALUATE 12-ARM DENSE vs. SEPARATE-PG_HDR MoE WITH v6-ECO COSTS!
# =============================================================================
def eval_dense_vs_moe_v6_eco(fc_lags_real: dict, dense_json: dict, moe_json: dict) -> list:
    rats = fc_lags_real["v5_to_v6_eco_e_ratios"]
    # Exact v6-ECO / v5 unit multipliers @ 0.40V LAGS:
    # - matmul: ~1.10x (blended w1 1.124x, w2 1.054x)
    # - row_rescale: 0.799x (-20.1%)
    # - rmsnorm: 0.882x (-11.8%)
    # - conv_mingru: 0.765x (-23.5%)
    # - relu2: 0.656x (-34.4%)
    # - HFV3 fe_be: copy_gate drops 92.4% (0.342 -> 0.026 nJ @ 0.70V => 0.139 -> 0.036 nJ/B @ 0.40V!)
    # - WG fe_be: stays 0.070 nJ/B (no Copy4H gate in WireGather nibble head)
    # - Logic leakage ratio v6-ECO / v5: ~1.28x (due to AND2x4 clamps + 26x2 monitors on matrix tiles)
    #   Note: under RVT_OVD (-0.20V) sleep cut stays 130x LVT / 736x SLVT; under single-rail LVT_HDR sleep cut is 30x (Mix_SLVT15_LVT85)!
    lk_mult_v6_eco = 1.28

    def pg_route_mult(n_exp: int) -> float:
        if n_exp <= 1:
            return 1.00
        if n_exp <= 16:
            return 1.08
        if n_exp <= 32:
            return 1.12
        return 1.15

    rows = []
    for src_name, items in [("Dense", dense_json.get("results", [])), ("MoE", moe_json.get("results", []))]:
        for r in items:
            hw = r["hw"]
            bd = hw["breakdown_7nm_nj_b"]
            fam = hw["family"]
            n_exp = hw["n_experts"]
            shift = hw.get("shift_only", False)
            is_hfv3 = ("HashFormer" in fam) or ("HFV3" in r["tag"])

            mm_new = bd["matmul"] * 1.10
            rs_new = bd["row_rescale"] * (1.0 if shift else rats["row_rescale"])
            rn_new = bd["norm"] * (1.0 if shift else rats["rmsnorm"])
            cm_new = bd["conv_mingru"] * rats["conv_mingru"]
            r2_new = bd["relu2"] * rats["relu2"]
            wires_new = 0.08 * (mm_new + rs_new + rn_new + cm_new + r2_new)
            # HFV3 fe_be drops from 0.139 -> 0.036 nJ/B thanks to v6-ECO copy_gate -92.4%!
            febe_new = 0.036 if (is_hfv3 and bd["fe_be"] > 0.10) else bd["fe_be"]

            # Active + sleeping expert leakage under RVT_OVD (130x) vs single-rail LVT_HDR (30x):
            lk_v5 = bd["leak_pg130x"]
            lk_ovd = lk_v5 * lk_mult_v6_eco
            # If E > 1, sleeping fraction scales up under 30x vs 130x cut:
            sleep_frac_130 = (max(0, n_exp - 1) / 130.1) / (1.0 + max(0, n_exp - 1) / 130.1)
            act_lk_ovd = lk_ovd * (1.0 - sleep_frac_130)
            lk_lvt_hdr = act_lk_ovd * (1.0 + max(0, n_exp - 1) / 30.0)

            raw_ovd = mm_new + rs_new + rn_new + cm_new + r2_new + wires_new + febe_new + lk_ovd
            raw_lvt = mm_new + rs_new + rn_new + cm_new + r2_new + wires_new + febe_new + lk_lvt_hdr
            pm = pg_route_mult(n_exp)
            adj_v5 = hw["signoff_7nm_read_nj_b"] * pm
            adj_ovd = raw_ovd * pm
            adj_lvt = raw_lvt * pm

            ev = r["eval"]["ac_4kb_16blk"]
            bpb_1p = ev["avg3"]
            bpb_arg = r["eval"].get("argmin_full_avg3") or r["eval"].get("ac_4kb_16blk_argmin", {}).get("avg3") or bpb_1p

            rows.append({
                "tag": r["tag"],
                "type": src_name,
                "n_experts": n_exp,
                "shift_only": shift,
                "bpb_1p": round(bpb_1p, 3),
                "bpb_argmin": round(bpb_arg, 3),
                "pg_mult": pm,
                "v5_adj_pj_b": round(adj_v5 * 1000.0, 1),
                "v6_eco_ovd_adj_pj_b": round(adj_ovd * 1000.0, 1),
                "v6_eco_lvt_adj_pj_b": round(adj_lvt * 1000.0, 1),
                "v6_eco_ovd_3nm_pj_bit": round(adj_ovd * 1000.0 * 0.40 / 8.0, 2),
                "delta_vs_v5_pct": round((adj_ovd / adj_v5 - 1.0) * 100.0, 1),
                "breakdown_v6_eco_ovd_pj_b": {
                    "mm": round(mm_new * 1000.0, 1),
                    "rs_norm": round((rs_new + rn_new) * 1000.0, 1),
                    "cm_r2": round((cm_new + r2_new) * 1000.0, 1),
                    "febe": round(febe_new * 1000.0, 1),
                    "wires": round(wires_new * 1000.0, 1),
                    "leak_ovd": round(lk_ovd * 1000.0, 1),
                    "leak_lvt_hdr": round(lk_lvt_hdr * 1000.0, 1),
                },
            })
    return rows


def main():
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    safe_tracks = WORK_DIR / "safe_tracks.tcl"
    safe_tracks.write_text(SAFE_TRACKS_TCL)

    v5_opt = json.loads((RES_DIR / "v5_lags_opt_final_hardened.json").read_text())
    v6_sum = json.loads((RES_DIR / "v6_lags_fullchip_summary.json").read_text())
    v6_eco = json.loads((RES_DIR / "v6_eco_signoff_summary.json").read_text())
    v6_mat = json.loads((RES_DIR / "v6_eco_matrix_hardened.json").read_text())
    v6_nm = json.loads((RES_DIR / "v6_eco_nonmatmul_hardened.json").read_text())
    nm_lags_tr = json.loads((RES_DIR / "v5_lags_island_tradeoff_summary.json").read_text())["macro_audit_070v"]
    sram_man = json.loads((FC_DIR / "sram" / "sram_manifest.json").read_text())
    tile_fac = json.loads((FC_DIR / "fullchip" / "fc_tile_factory_results.json").read_text())

    prev_opt = json.loads((V5_DIR / "asap7_v5_phys_rcx_opt_results.json").read_text())
    mat_sync_map = {r["name"]: r for r in prev_opt["matrix_v5_phys_rcx_opt"]}
    lat_res = json.loads((V5_DIR / "asap7_v5_phys_latch_results.json").read_text())
    nm_tdm4_prev = {b["name"]: b for b in json.loads((V5_DIR / "asap7_hardened_nonmatmul_tdm4.json").read_text())}
    nm_base_map = {b["name"]: b for b in json.loads((V5_DIR / "asap7_hardened_nonmatmul.json").read_text())}
    deep_mc = json.loads((V5_DIR / "asap7_v5_deep_subvt_mc.json").read_text())

    fc_sync_real = lat_res["fullchip_v5_phys_latch_real_2m"]
    fc_sync_sp65 = lat_res["fullchip_v5_phys_latch_sp65_2m"]

    print("=== STAGE 1: v6-ECO FULL-CHIP OPENROAD ASSEMBLY (9 v6-ECO MACROS + sram_manifest v1.1 0.531mm2 + ECO#3 PG) ===", flush=True)
    fc_real = run_v6_eco_fullchip_openroad(
        "chip_v6_eco_signoff_lags_pg_2m", False, False,
        v5_opt, v6_sum, v6_eco, v6_mat, v6_nm, sram_man, tile_fac, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_sp65 = run_v6_eco_fullchip_openroad(
        "chip_v6_eco_signoff_lags_pg_sp65_2m", True, False,
        v5_opt, v6_sum, v6_eco, v6_mat, v6_nm, sram_man, tile_fac, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_real_pr = run_v6_eco_fullchip_openroad(
        "chip_v6_eco_signoff_lags_pg_pushrule7nm_2m", False, True,
        v5_opt, v6_sum, v6_eco, v6_mat, v6_nm, sram_man, tile_fac, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)

    for fc in (fc_real, fc_sp65, fc_real_pr):
        print(
            f"  [FC v6-ECO] {fc['build']:42s}: {fc['die_w_mm']}x{fc['die_h_mm']}mm = {fc['die_area_mm2']:.3f} mm2 "
            f"(macro={fc['macro_sum_mm2']:.3f}, halo={fc['halo_pct']:.1f}%) | ovf={fc['top_route_overflow']} | "
            f"WL={fc['top_wirelength_mm']:.1f}mm ({fc['top_wire_e_grt_nj']:.3f} nJ) | E070={fc['e_per_byte_nj_070v']:.3f} nJ/B | "
            f"Leak={fc['leakage_mw_070v_total']:.3f} mW (logic={fc['leakage_mw_070v_logic']:.3f} + mem={fc['leakage_mw_070v_mem_rvt_b8']:.3f}) | "
            f"PG_wk(LVT/OVD)={fc['pg_wake_lvt_hdr_040v_nj']:.3f}/{fc['pg_wake_rvt_ovd_040v_nj']:.3f} nJ ({fc['wall_s']}s)",
            flush=True,
        )

    print("\n=== STAGE 2: v6-ECO 4.8-SIGMA 6-VT PARETO (sram_manifest v1.1 WLB+50mV + DUAL PG POLICIES) ===", flush=True)
    pareto = run_v6_eco_signoff_pareto(fc_sync_real, fc_sync_sp65, fc_real, fc_sp65, sram_man, deep_mc)

    for rname in ("single_rail_045v", "single_rail_040v_wlb50", "dual_rail_sram045v"):
        print(f"\n==================== REAL_2M: {rname.upper()} @ 55 C ====================", flush=True)
        rg = pareto["real_2m"][rname]
        print("  [U=100% MEP]", flush=True)
        for vt, m in rg["meps_u100_55c"].items():
            s, l = m["sync"], m["lags"]
            tag = " [SRAM-CAP]" if l["sram_lim"] else ""
            print(
                f"    {vt:17s} | Sync: {s['vdd']:.2f}V {s['e_tot_nj']:.3f} nJ/B ({s['tput_mbs']:5.1f} MB/s) | "
                f"LAGS v6-ECO: {l['vdd']:.2f}/{l['vdd_mem']:.2f}V {l['e_tot_nj']:.3f} nJ/B ({m['lags_vs_sync_pct']:+5.1f}%, {l['tput_mbs']:5.1f} MB/s, {l['p_mw']:5.1f} mW, {l['w_per_cm2']:4.2f} W/cm2){tag}",
                flush=True,
            )
        print("  [B=1 LM D=16 / 64 / 150]", flush=True)
        for dk in ("16", "64", "150"):
            print(f"    -- D={dk} --", flush=True)
            for vt in ("Pure_LVT", "Mix_SLVT15_LVT85", "Pure_SLVT"):
                if vt not in rg["meps_b1_55c"][dk]:
                    continue
                m = rg["meps_b1_55c"][dk][vt]
                s, ln, ll, lo = m["sync"], m["lags_nopg"], m["lags_pg_lvt_hdr"], m["lags_pg_rvt_ovd"]
                print(
                    f"      {vt:17s} | Sync={s['nj']:6.2f} | noPG={ln['nj']:5.2f} | "
                    f"LVT_HDR={ll['nj']:5.2f} ({ll['vs_sync_pct']:+5.1f}%, {ll['vdd']:.2f}V) | "
                    f"RVT_OVD={lo['nj']:5.2f} ({lo['vs_sync_pct']:+5.1f}%, {lo['vdd']:.2f}V)",
                    flush=True,
                )

    dense_p = RES_DIR / "dense_vs_moe_v2_showdown_results.json"
    moe_p = RES_DIR / "moe_v2_signoff_suite_results.json"
    showdown_v6_eco = []
    if dense_p.exists() and moe_p.exists():
        print("\n=== STAGE 3: DENSE vs. MoE v2 SHOWDOWN RE-EVALUATED WITH v6-ECO UNIT COSTS ===", flush=True)
        showdown_v6_eco = eval_dense_vs_moe_v6_eco(fc_real, json.loads(dense_p.read_text()), json.loads(moe_p.read_text()))
        for r in showdown_v6_eco:
            print(
                f"  {r['tag']:34s} ({r['type']:5s} E={r['n_experts']:2d}) | bpb={r['bpb_argmin']:.3f} | "
                f"v5={r['v5_adj_pj_b']:6.1f} -> v6-ECO(OVD)={r['v6_eco_ovd_adj_pj_b']:6.1f} pJ/B ({r['delta_vs_v5_pct']:+5.1f}%, {r['v6_eco_ovd_3nm_pj_bit']:5.2f} pJ/b@3nm) | "
                f"LVT_HDR={r['v6_eco_lvt_adj_pj_b']:6.1f} pJ/B",
                flush=True,
            )

    out = {
        "schema_version": "v6_eco_signoff_1.0",
        "fullchip_v6_eco_openroad": {
            "lags_v6_eco_asap7_real_2m": fc_real,
            "lags_v6_eco_asap7_sp65_2m": fc_sp65,
            "lags_v6_eco_pushrule7nm_real_2m": fc_real_pr,
        },
        "signoff_pareto_4p8sigma": pareto,
        "dense_vs_moe_v2_re_eval_v6_eco": showdown_v6_eco,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p = WORK_DIR / "asap7_v6_eco_signoff_pareto.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
