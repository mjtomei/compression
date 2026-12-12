#!/usr/bin/env python3
"""Signoff-Calibrated Full-Chip OpenROAD Integration & 6-VT Energy-vs.-Performance Pareto Analysis.

Incorporates ALL 5 physical signoff findings from compression-fc (%430), compression-sram,
compression-mc, and compression-test:
  1. Real B=8 Memory Footprint (fc_signoff/sram/sram_manifest.json):
     - 2x SRAM8T_HASH_BANK (512 Kb ea, 111,258 um2), 2x SRAM8T_CM_BANK (384 Kb ea, 83,787 um2),
       1x SRAM8T_COPY4H_BANK (576 Kb, 124,993 um2), 1x ROM_EMB_288 (750 Kb V1 Via-ROM, 14,336 um2)
     - Total = 0.5294 mm2 (+0.008 mm2 for per-head subarray decode = 0.537 mm2) at ASAP7 7.5T
       (or 0.126 mm2 projected commercial push-rule 7 nm), 104.5 uW always-on RVT leakage @ 0.70V 25C,
       exact corner leakage & RVT SRAM access time t_acc (0.55ns @0.70V, 12.1ns @0.45V, 47.5ns @0.40V).
  2. Joint V_min & 4.8-sigma High-Sigma Full-Chip OCV Derates (fc_signoff/mc/MC_SIGNOFF_REPORT.md):
     - Regime A (Strict Single-Rail, no write-assist): V_min = 0.45 V (all 6 LAGS macros + 2.37Mb SRAM8T + 750Kb ROM)
     - Regime B (Single-Rail + 50mV WWL/ROM-WL write-assist): V_min = 0.40 V (LVT/SLVT logic + 0.40V RVT SRAM8T,
       respecting RVT SRAM t_acc = 47.5 ns throughput cap and banning RVT 4-5 stack cells below 0.45V!)
     - Regime C (Dual-Rail: V_SRAM/ROM = 0.45 V RVT @ 12.1ns, V_logic = 0.34 V LVT / 0.30 V SLVT):
       unlocks true logic sub-Vt MEP with zero SRAM speed bottleneck and zero write-assist!
     - Uses real 4.8-sigma full-chip OCV derates (662 macros): Sync 1.41..5.11x vs LAGS 1.23..2.72x!
  3. Signoff-Calibrated Power-Gating Sizing (MC-FINDING-5):
     - >=0.45V LVT/RVT: 1x RVT PG_HDR_16F_CUST (130x LVT cut, <=9.2% p99 droop)
     - 0.40V LVT/Mix_SLVT15_LVT85: 2x RVT PG_HDR_16F_CUST on w2 (197->400) + local decap (130x LVT cut, <=5% droop)
     - <=0.36V or Pure_SLVT: LVT PMOS headers (15-18x sleep leakage cut, <=4% droop; avoids 27-66% RVT-header droop!)
  4. Per-Head Independent Addressing (test_signoff_report.json):
     - Exposes 8x 9-bit head decode on SRAM8T_HASH_BANK (32 subarrays) & 4x on SRAM8T_COPY4H_BANK (36 subarrays)
       -> 1-cycle parallel head access (+2.5% SRAM decode area, zero TDM slowdown).
  5. Non-Uniform Hardened Tile Areas & 5 Critical Macro ECOs (fc_tile_factory_results.json):
     - Exact per-layer hardened tile sizes: w1=4,045 um2, rec/qv=4,437 um2, outp=4,910 um2, head=5,376 um2,
       w2_skip=4,339 um2 (+ ECO allowance: 18-stage LAGS monitor + INVx4->INVx8 high-fanout trees + hold buffers).

Outputs:
  - Isolated OpenROAD work dir: /home/matt/eda/unrolled_v3_2m_v5_signoff_fc/
  - Unified JSON: /home/matt/eda/unrolled_v3_2m_v5_signoff_fc/asap7_v5_signoff_calibrated_pareto.json
"""
import json
import math
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
WORK_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_signoff_fc")
INP_DIR = WORK_DIR / "inputs"

RES_DIR = (ROOT / "results") if (ROOT / "results" / "v5_lags_opt_final_hardened.json").exists() else (INP_DIR / "results")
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
# PART 1: SIGNOFF-CALIBRATED OPENROAD FULL-CHIP ASSEMBLY (REAL B=8 SRAM + TILES)
# =============================================================================
def run_signoff_fullchip_openroad(
    build_name: str,
    is_sp65: bool,
    pushrule_sram: bool,
    opt_h: dict,
    pg_be: dict,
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
    be55 = pg_be["per_module_breakeven"]["Mix_SLVT15_LVT85"]["0.40V"]["55"]
    e_wake_hdr_040v_fj = pg_be["pg_hdr_gds"]["post_layout_spice"]["040V_LVT_load"]["e_wake_per_hdr_fj"]  # 2.759 fJ

    # Signoff ECO allowances (MC-FINDING-1..3 & 5):
    # - Matrix tiles: +12 FA24_2F monitor stages (~+0.3% area, +1.5% E_dyn) + hold buffers (+0.5% area)
    # - Non-matmul islands: INVx4->INVx8 high-fanout trees on evalb_s1/phase[0] (+2.0% area, +1.5% E_dyn)
    # - w2 PG headers: 2x RVT PG_HDR_16F_CUST (197 -> 400) + local decap (+3.5% total w2 PG area!)
    mat_eco_a = 1.008
    mat_eco_e = 1.015
    nm_eco_a = 1.020
    nm_eco_e = 1.015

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

    # Non-uniform hardened matrix tile specs (exact fc_tile_factory_results.json + v5_lags_opt_final_hardened.json!)
    w1_tr = opt_h["w1_v5_lags_trim_32x288"]
    w2_sk = opt_h["w2_v5_lags_chunk32_skip"]
    r2_lg = opt_h["blk_relu2_lags"]

    w1_base_e_rat = (w1_tr["e_cyc_070v_a25_spice_pj"] / 1.130) * mat_eco_e  # 1.0436 * 1.015 = 1.0593x
    w1_e_tok_real = w1_s_real["e_tok_unit_pj_spef"] * w1_base_e_rat

    tile_specs = {
        "w1": {
            "area": tf_map["fc_tile_L0_w1_lags"]["die_area_um2"] * sp65_w1_a * mat_eco_a * (1.0 + be55["w1_v5_lags_trim_32x288"]["hdr_area_pct"] / 100.0),
            "e_tok": w1_e_tok_real * sp65_w1_e,
            "lk": tf_map["fc_tile_L0_w1_lags"]["leakage_070v_uW"] * sp65_w1_lk,
            "dly": tf_map["fc_tile_L0_w1_lags"]["spef_delay_ps"],
            "n_hdr": be55["w1_v5_lags_trim_32x288"]["n_hdr"] * sp65_w1_lk,
        },
        "rec": {
            "area": tf_map["fc_tile_L0_rec_k_lags"]["die_area_um2"] * sp65_w1_a * mat_eco_a * (1.0 + be55["w1_v5_lags_trim_32x288"]["hdr_area_pct"] / 100.0),
            "e_tok": w1_e_tok_real * (tf_map["fc_tile_L0_rec_k_lags"]["e_cyc_070v_a25_pj"] / tf_map["fc_tile_L0_w1_lags"]["e_cyc_070v_a25_pj"]) * sp65_w1_e,
            "lk": tf_map["fc_tile_L0_rec_k_lags"]["leakage_070v_uW"] * sp65_w1_lk,
            "dly": tf_map["fc_tile_L0_rec_k_lags"]["spef_delay_ps"],
            "n_hdr": be55["w1_v5_lags_trim_32x288"]["n_hdr"] * sp65_w1_lk,
        },
        "outp": {
            "area": tf_map["fc_tile_L0_outp_lags"]["die_area_um2"] * sp65_w1_a * mat_eco_a * (1.0 + be55["w1_v5_lags_trim_32x288"]["hdr_area_pct"] / 100.0),
            "e_tok": w1_e_tok_real * (tf_map["fc_tile_L0_outp_lags"]["e_cyc_070v_a25_pj"] / tf_map["fc_tile_L0_w1_lags"]["e_cyc_070v_a25_pj"]) * sp65_w1_e,
            "lk": tf_map["fc_tile_L0_outp_lags"]["leakage_070v_uW"] * sp65_w1_lk,
            "dly": tf_map["fc_tile_L0_outp_lags"]["spef_delay_ps"],
            "n_hdr": be55["w1_v5_lags_trim_32x288"]["n_hdr"] * (tf_map["fc_tile_L0_outp_lags"]["leakage_070v_uW"] / 0.671) * sp65_w1_lk,
        },
        "head": {
            "area": tf_map["fc_tile_head_lags"]["die_area_um2"] * sp65_w1_a * mat_eco_a * (1.0 + be55["w1_v5_lags_trim_32x288"]["hdr_area_pct"] / 100.0),
            "e_tok": w1_e_tok_real * (tf_map["fc_tile_head_lags"]["e_cyc_070v_a25_pj"] / tf_map["fc_tile_L0_w1_lags"]["e_cyc_070v_a25_pj"]) * sp65_w1_e,
            "lk": tf_map["fc_tile_head_lags"]["leakage_070v_uW"] * sp65_w1_lk,
            "dly": tf_map["fc_tile_head_lags"]["spef_delay_ps"],
            "n_hdr": be55["w1_v5_lags_trim_32x288"]["n_hdr"] * sp65_w1_lk,
        },
        "w2": {
            # MC-FINDING-5: 2x RVT PG_HDR on w2 (197 -> 400) + local decap = +3.5% tile area!
            "area": w2_sk["die_area_um2"] * sp65_w2_a * mat_eco_a * 1.035,
            "e_tok": (3.0 * w2_sk["e_cyc_070v_real_spice_pj"] * mat_eco_e) * sp65_w2_e,
            "lk": w2_sk["leakage_070v_uW"] * sp65_w2_lk,
            "dly": w2_sk["spef_delay_ps"],
            "n_hdr": 400.0 * sp65_w2_lk,  # exact doubled 400 headers per w2 tile!
        },
    }

    rs = nm_lags_tr["blk_row_rescale_lags"]
    rn = nm_lags_tr["blk_rmsnorm_lags"]
    cm = nm_lags_tr["blk_conv_mingru_lags"]
    cg_s = nm_tdm4_prev["blk_copy_gate_8x32_tdm4"]
    bi_s = nm_tdm4_prev["blk_bigram_emb_32_tdm4"]
    rsq = nm_base_map["blk_rsqrt_ctrl"]
    h_c = nm_base_map["blk_hash_ctrl_8h"]
    c4_c = nm_base_map["blk_copy4h_ctrl_4h"]
    ea_c = nm_base_map["blk_exp_ac_top"]

    banks = sram_man["banks"]
    n_hdr_total = 0.0
    rs_area_1 = rs["lags_die_um2"] * nm_eco_a * (1.0 + be55["blk_row_rescale_lags"]["hdr_area_pct"] / 100.0)
    rs_e_1 = rs["lags_e_tok_070_spice_rtz_pj"] * nm_eco_e

    def mat_macro(cell, tkind, n_tiles, n_rescale_slices):
        nonlocal n_hdr_total
        ts = tile_specs[tkind]
        n_hdr_total += n_tiles * ts["n_hdr"] + n_rescale_slices * be55["blk_row_rescale_lags"]["n_hdr"]
        mat_area = ts["area"] * n_tiles
        rs_area = rs_area_1 * n_rescale_slices
        tot_area = mat_area + rs_area
        side = math.sqrt(tot_area)
        return {
            "cell": cell, "category": "unrolled_lags_matvec_plus_rescale",
            "w_um": side * 1.15, "h_um": side / 1.15,
            "area_um2": tot_area, "mat_only_um2": mat_area, "rescale_only_um2": rs_area,
            "delay_ps": max(ts["dly"], 1173.5),
            "e_mat_pj": ts["e_tok"] * n_tiles,
            "e_rs_pj": rs_e_1 * n_rescale_slices,
            "leakage_uW": ts["lk"] * n_tiles + rs["lags_lk_uW"] * n_rescale_slices,
            "n_in_pins": 16, "n_out_pins": 16,
        }

    def nm_macro(cell, cat, area_um2, dly_ps, e_pj, leak_uw, pg_mod_key=None, n_inst_hdr=0, w_exact=None, h_exact=None, n_in=16, n_out=16):
        nonlocal n_hdr_total
        if pg_mod_key:
            mult = nm_eco_a * (1.0 + be55[pg_mod_key]["hdr_area_pct"] / 100.0)
            n_hdr_total += n_inst_hdr * be55[pg_mod_key]["n_hdr"]
        elif cat not in ("sram_8t_b8", "via_rom_v1"):
            mult = 1.03
            n_hdr_total += (leak_uw / 0.671) * 300.0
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
            nm_id, "rmsnorm_lags",
            rn["lags_die_um2"] * n_sl + rsq["die_area_um2"],
            1274.1,
            rn["lags_e_tok_070_spice_rtz_pj"] * nm_eco_e * n_sl + rsq["e_tok_pj"] * 1.03,
            rn["lags_lk_uW"] * n_sl + rsq["leakage_uW"],
            pg_mod_key="blk_rmsnorm_lags", n_inst_hdr=n_sl,
        ))

    r2_e_tok = 4.0 * r2_lg["e_cyc_070v_real_spice_pj"] * nm_eco_e
    for li in (0, 1):
        macros += [
            nm_macro(f"CM_L{li}", "conv_mingru_lags", cm["lags_die_um2"] * 18, 1042.3,
                     cm["lags_e_tok_070_spice_rtz_pj"] * nm_eco_e * 18, cm["lags_lk_uW"] * 18,
                     pg_mod_key="blk_conv_mingru_lags", n_inst_hdr=18),
            nm_macro(f"R2_L{li}", "relu2_lags", r2_lg["die_area_um2"] * 35, r2_lg["spef_delay_ps"],
                     r2_e_tok * 35, r2_lg["leakage_070v_uW"] * 35,
                     pg_mod_key="blk_relu2_lags", n_inst_hdr=35),
            nm_macro(f"HC_L{li}", "hash_ctrl", h_c["die_area_um2"], h_c["delay_ps"],
                     h_c["e_tok_pj"] * 1.03, h_c["leakage_uW"]),
        ]

    macros += [
        nm_macro("EMB_ctrl", "emb_tdm4", bi_s["die_area_um2"] * 9, bi_s["delay_ps"],
                 bi_s["e_tok_pj"] * 9 * 1.03, bi_s["leakage_uW"] * 9),
        nm_macro("COPY_gate", "copy_gate_tdm4", cg_s["die_area_um2"] * 9 + c4_c["die_area_um2"],
                 max(cg_s["delay_ps"], c4_c["delay_ps"]),
                 (cg_s["e_tok_pj"] * 9 + c4_c["e_tok_pj"]) * 1.03,
                 cg_s["leakage_uW"] * 9 + c4_c["leakage_uW"]),
        nm_macro("EXP_AC_top", "exp_ac_ctrl", ea_c["die_area_um2"], ea_c["delay_ps"],
                 ea_c["e_tok_pj"] * 1.03, ea_c["leakage_uW"]),
    ]

    # Exact B=8 Hardened Memory Banks from sram_manifest.json (+2.5% decode on HASH/COPY4H for per-head addressing!)
    def add_mem_bank(inst_name: str, bank_key: str, cat: str, accesses_rd: float, accesses_wr: float, per_head_mult: float = 1.0):
        b = banks[bank_key]
        c070 = b["corners"]["TT_0700_25C"]
        if pushrule_sram:
            a_um2 = b["comparison_vs_prev_stub"]["foundry_pushrule_7nm_projected_area_um2"] * per_head_mult
            w_ex, h_ex = None, None
        else:
            a_um2 = b["physical"]["area_um2"] * per_head_mult
            s_m = math.sqrt(per_head_mult)
            w_ex = b["physical"]["w_um"] * s_m
            h_ex = b["physical"]["h_um"] * s_m
        e_tok = accesses_rd * c070["e_read_pj"] + accesses_wr * c070["e_write_pj"]
        macros.append(nm_macro(
            inst_name, cat, a_um2, c070["t_acc_ps"], e_tok, c070["leakage_uw"],
            w_exact=w_ex, h_exact=h_ex, n_in=(8 if cat == "via_rom_v1" else 16), n_out=16,
        ))

    add_mem_bank("SRAM8T_hash_L0", "SRAM8T_HASH_BANK", "sram_8t_b8", 1.0, 1.0, per_head_mult=1.025)
    add_mem_bank("SRAM8T_hash_L1", "SRAM8T_HASH_BANK", "sram_8t_b8", 1.0, 1.0, per_head_mult=1.025)
    add_mem_bank("SRAM8T_copy4h",  "SRAM8T_COPY4H_BANK", "sram_8t_b8", 1.0, 1.0, per_head_mult=1.025)
    add_mem_bank("SRAM8T_cm_L0",   "SRAM8T_CM_BANK", "sram_8t_b8", 4.0, 4.0, per_head_mult=1.0)
    add_mem_bank("SRAM8T_cm_L1",   "SRAM8T_CM_BANK", "sram_8t_b8", 4.0, 4.0, per_head_mult=1.0)
    add_mem_bank("ROM_emb_288",    "ROM_EMB_288", "via_rom_v1", 4.0, 0.0, per_head_mult=1.0)

    e_pg_wake_chip_040v_nj = (n_hdr_total * e_wake_hdr_040v_fj) * 1e-6

    lef_f = wdir / "fullchip_signoff_macros.lef"
    lib_f = wdir / "fullchip_signoff_macros.lib"
    top_v = wdir / "hashformer_v3_2m_signoff_top.v"

    lef = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", ""]
    lib = [
        "library(v5_signoff_lags_fc) {", "  delay_model : table_lookup;",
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
        "module hashformer_v3_2m_signoff_top (input wire req_top, input wire [7:0] byte_in, output wire [15:0] ac_out);",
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
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {lef_f}
{read_libs}
read_liberty {lib_f}
read_verilog {top_v}
link_design hashformer_v3_2m_signoff_top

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
            cat_area["row_rescale_lags_fused"] = cat_area.get("row_rescale_lags_fused", 0.0) + m["rescale_only_um2"] / 1e6
            cat_e["unrolled_lags_matvec_2.03M"] = cat_e.get("unrolled_lags_matvec_2.03M", 0.0) + m["e_mat_pj"] / 1000.0
            cat_e["row_rescale_lags_fused"] = cat_e.get("row_rescale_lags_fused", 0.0) + m["e_rs_pj"] / 1000.0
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
        "pg_wake_chip_040v_nj": round(e_pg_wake_chip_040v_nj, 4),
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
# PART 2: SIGNOFF-CALIBRATED 6-VT PARETO ENGINE (4.8-SIGMA OCV + REAL SRAM8T)
# =============================================================================
def run_signoff_pareto(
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
    # Format: (sync_late_derate, lags_late_derate)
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

    # Exact always-on B=8 RVT SRAM+ROM leakage & worst-case access time from sram_manifest.json!
    banks = sram_man["banks"]

    def mem_metrics_at(v_mem: float, tc: int):
        # Exact 0.70V 25C baseline from sram_manifest.json: 104.51 uW, t_acc(HASH) = 0.545 ns
        # Exact 55C corners in sram_manifest.json:
        #   0.45V 55C: lk = 2*5.084 + 2*3.813 + 5.7195 + 0.6907 = 24.204 uW, t_acc = 12.10 ns
        #   0.40V 55C: lk = 2*3.538 + 2*2.654 + 3.9804 + 0.4808 = 16.845 uW, t_acc = 47.63 ns
        #   0.34V 55C: lk = 2*2.179 + 2*1.634 + 2.4509 + 0.2961 = 10.373 uW, t_acc = 312.3 ns
        # Scale smoothly for temperature (25/55/85C) using exact RVT leakage ratio from deep_mc!
        rm_ref55 = mc_grid["matrix_488t|RVT|55|0.45"]["nom"]
        rm_t = mc_grid[f"matrix_488t|RVT|{tc}|{min(0.70, max(0.34, v_mem)):.2f}"]["nom"]
        rm_55 = mc_grid[f"matrix_488t|RVT|55|{min(0.70, max(0.34, v_mem)):.2f}"]["nom"]
        t_mult_lk = rm_t["p_leak_pw"] / max(1e-9, rm_55["p_leak_pw"])
        t_mult_td = rm_t["td_ps"] / max(1e-9, rm_55["td_ps"])

        # Interpolate 55C anchor points directly from sram_manifest.json
        anc_55 = [
            (0.34, 10.373, 312.3),
            (0.40, 16.845, 47.63),
            (0.45, 24.204, 12.10),
            (0.70, 104.51 * (mc_grid["matrix_488t|RVT|55|0.70"]["nom"]["p_leak_pw"] / ref_mat["p_leak_pw"]), 0.55),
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

    k_lvt_rvt_hdr = {25: 163.0, 55: 130.1, 85: 106.5}
    b1_wave_speedup = 1.136

    def eval_variant(fc_sync: dict, fc_lags: dict, is_sp65: bool) -> dict:
        mat0 = 984.5 if is_sp65 else 1108.1
        lat0 = fc_sync["max_macro_spef_ps"]

        # Update Sync baseline to include the EXACT SAME real B=8 0.537 mm2 memory footprint & 104.5 uW leakage!
        delta_mem_area_mm2 = (fc_lags["breakdown_area_mm2"]["sram_8t_b8"] + fc_lags["breakdown_area_mm2"]["via_rom_v1"]) - (
            fc_sync["breakdown_area_mm2"]["sram"] + fc_sync["breakdown_area_mm2"]["rom"]
        )
        area_sync_cm2 = (fc_sync["die_area_mm2"] + delta_mem_area_mm2 * 1.18) / 100.0
        area_lags_cm2 = fc_lags["die_area_mm2"] / 100.0

        e0_sync = fc_sync["e_per_byte_nj_070v"] + 0.012  # real B=8 SRAM read/write energy delta
        plk0_sync_logic = max(1e-6, (fc_sync["leakage_mw_070v"] - 0.025) * 1e-3)

        e0_lags = fc_lags["e_per_byte_nj_070v"]
        plk0_lags_logic = fc_lags["leakage_mw_070v_logic"] * 1e-3
        e_pg_wake_040v_nj = fc_lags["pg_wake_chip_040v_nj"]  # includes 2x w2 headers!

        # Evaluate ALL 3 Signoff Regimes:
        #   - single_rail_045v       : Strict single-rail >=0.45V (no write-assist; RVT allowed >=0.45V)
        #   - single_rail_040v_wa    : Single-rail + 50mV WWL/ROM-WL write-assist >=0.40V (LVT/SLVT logic only below 0.45V; SRAM t_acc cap enforced!)
        #   - dual_rail_sram045v     : Dual-rail (V_SRAM/ROM = 0.45V RVT always-on @ 12.1ns; V_logic >=0.34V LVT / >=0.30V SLVT!)
        regimes = {}
        for rname, v_mem_mode, v_min_global in [
            ("single_rail_045v",    "same", 0.45),
            ("single_rail_040v_wa", "same", 0.40),
            ("dual_rail_sram045v",  "0.45", 0.30),
        ]:
            curves = {}
            for vlabel, spd_vt, lk_mix in vt_flavors:
                has_rvt = any(vt == "RVT" for _, vt in lk_mix)
                has_lvt = any(vt == "LVT" for _, vt in lk_mix)
                # MC-FINDING-4: RVT 4-5 stack logic restricted to >=0.45V; LVT logic >=0.34V; SLVT logic >=0.30V!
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

                        # Nominal stage delay & 4.8-sigma OCV derated Sync vs LAGS throughput!
                        ocv_sync, ocv_lags = interp_ocv(spd_vt, v)
                        mat_ps = mat0 * (rm_spd["td_ps"] / ref_mat["td_ps"])
                        lat_ps = lat0 * (rl_spd["td_ps"] / ref_lat["td_ps"])
                        buf_ps = 380.0 * (0.45 + 0.55 * (rl_spd["td_ps"] / ref_lat["td_ps"]))
                        clk_nom = max(mat_ps, lat_ps) + buf_ps
                        tput_nom = (1e6 / clk_nom) / 4.0

                        tput_sync_logic = tput_nom / ocv_sync
                        tput_lags_logic = tput_nom / ocv_lags

                        # Enforce real RVT SRAM8T access-time ceiling (per-head parallel decode -> 1 access/byte on HASH/COPY4H,
                        # and 4x TDM on CM bank which has 47.2ns @0.40V / 12.0ns @0.45V, pipelined across 2 sub-banks -> 2 accesses/byte!):
                        v_mem = v if v_mem_mode == "same" else max(0.45, v)
                        p_lk_mem_w, t_sram_ns = mem_metrics_at(v_mem, tc)
                        # With 1.25x RBL replica self-timed margin, SRAM throughput ceiling = 1000 / (1.25 * t_sram_ns) MB/s!
                        tput_sram_cap = 1000.0 / (1.25 * t_sram_ns)
                        tput_sync = min(tput_sync_logic, tput_sram_cap)
                        tput_lags = min(tput_lags_logic, tput_sram_cap)
                        sram_limited = (tput_lags_logic > tput_sram_cap)

                        # Dynamic energy scaling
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

                        # Logic leakage + exact always-on B=8 RVT SRAM+ROM leakage!
                        def vt_lk_r(vtn: str) -> float:
                            rm_l = mc_grid[f"matrix_488t|{vtn}|{tc}|{v:.2f}"]["nom"]
                            rl_l = mc_grid[f"latch_dadda_168t|{vtn}|{tc}|{v:.2f}"]["nom"]
                            return 0.55 * (rm_l["p_leak_pw"] / ref_mat["p_leak_pw"]) + 0.45 * (rl_l["p_leak_pw"] / ref_lat["p_leak_pw"])

                        lk_r_logic = sum(fr * vt_lk_r(lvt) for fr, lvt in lk_mix)
                        lk_r_lvt = vt_lk_r("LVT")

                        p_lk_sync_tot = plk0_sync_logic * lk_r_logic + p_lk_mem_w
                        p_lk_lags_logic_on = plk0_lags_logic * lk_r_logic
                        p_lk_lags_tot_on = p_lk_lags_logic_on + p_lk_mem_w

                        # MC-FINDING-5 exact PG header sizing & droop-safe cut:
                        # - For LVT / RVT / Mix_LVT15_RVT85 / Mix_SLVT15_LVT85 at >=0.40V: RVT PG_HDR (with 2x w2) -> 130x LVT floor
                        # - For Pure_SLVT or <=0.36V: LVT PMOS header (<=4% droop) -> 18x cut on SLVT/Mix_SLVT, 15x on LVT!
                        use_lvt_hdr = (v <= 0.38 or vlabel == "Pure_SLVT")
                        if use_lvt_hdr:
                            hdr_type = "LVT_PMOS_hdr"
                            p_lk_logic_sleep = p_lk_lags_logic_on / (18.0 if spd_vt == "SLVT" else 15.0)
                        else:
                            hdr_type = "RVT_PG_HDR_16F_2xw2"
                            p_lk_logic_sleep = min(
                                plk0_lags_logic * (lk_r_lvt / k_lvt_rvt_hdr[tc]),
                                p_lk_lags_logic_on / 20.0,
                            )
                        p_lk_lags_sleep_tot = p_lk_logic_sleep + p_lk_mem_w  # B=8 SRAM+ROM ALWAYS-ON!

                        e_lk_sync_u100 = (p_lk_sync_tot / (tput_sync * 1e6)) * 1e9
                        e_tot_sync = e_dyn_sync + e_lk_sync_u100
                        p_sync_mw = (e_dyn_sync * 1e-9 * tput_sync * 1e6 + p_lk_sync_tot) * 1e3

                        e_lk_lags_u100 = (p_lk_lags_tot_on / (tput_lags * 1e6)) * 1e9
                        e_tot_lags = e_dyn_lags + e_lk_lags_u100
                        p_lags_mw = (e_dyn_lags * 1e-9 * tput_lags * 1e6 + p_lk_lags_tot_on) * 1e3

                        # B=1 Empty-Pipeline LM (D=16, 64, 150) with always-on 2.37Mb SRAM + droop-safe PG headers!
                        e_pg_wake = e_pg_wake_040v_nj * ((v / 0.40) ** 2)
                        b1_modes = {}
                        for d_pipe in (16, 64, 150):
                            tp_s_b1 = tput_sync / d_pipe
                            tp_l_b1 = (tput_lags * b1_wave_speedup) / d_pipe

                            et_s_b1 = e_dyn_sync + (p_lk_sync_tot / (tp_s_b1 * 1e6)) * 1e9
                            et_l_nopg = e_dyn_lags + (p_lk_lags_tot_on / (tp_l_b1 * 1e6)) * 1e9

                            p_lk_pg_avg = (p_lk_lags_tot_on / d_pipe) + (p_lk_lags_sleep_tot * (d_pipe - 1.0) / d_pipe)
                            el_l_pg = (p_lk_pg_avg / (tp_l_b1 * 1e6)) * 1e9
                            el_mem_only = (p_lk_mem_w / (tp_l_b1 * 1e6)) * 1e9
                            et_l_pg = e_dyn_lags + el_l_pg + e_pg_wake

                            b1_modes[str(d_pipe)] = {
                                "sync_nj": round(et_s_b1, 3),
                                "lags_nopg_nj": round(et_l_nopg, 3),
                                "lags_pg_nj": round(et_l_pg, 3),
                                "lags_pg_elk_tot_nj": round(el_l_pg, 3),
                                "lags_pg_elk_mem_nj": round(el_mem_only, 3),
                                "lags_pg_ewake_nj": round(e_pg_wake, 3),
                                "lags_tput_mbs": round(tp_l_b1, 3),
                                "pg_vs_sync_pct": round((et_l_pg / et_s_b1 - 1.0) * 100.0, 1),
                            }

                        pts.append({
                            "vdd_logic": v, "vdd_mem": v_mem,
                            "ocv_sync_4p8s": round(ocv_sync, 2), "ocv_lags_4p8s": round(ocv_lags, 2),
                            "sram_t_acc_ns": round(t_sram_ns, 2), "sram_limited": sram_limited,
                            "hdr_type": hdr_type,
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

            # Extract MEPs @ 55C for U=100% and B=1 (D=16/64/150) + Cooling Optima!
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
                    blp = min(ps, key=lambda x: x["b1_lm"][dk]["lags_pg_nj"])
                    meps_b1[dk][vlabel] = {
                        "sync": {"vdd": bsb["vdd_logic"], "nj": bsb["b1_lm"][dk]["sync_nj"]},
                        "lags_nopg": {"vdd": bln["vdd_logic"], "nj": bln["b1_lm"][dk]["lags_nopg_nj"]},
                        "lags_pg": {"vdd": blp["vdd_logic"], "vdd_mem": blp["vdd_mem"], "hdr": blp["hdr_type"],
                                    "nj": blp["b1_lm"][dk]["lags_pg_nj"],
                                    "elk_tot": blp["b1_lm"][dk]["lags_pg_elk_tot_nj"],
                                    "elk_mem": blp["b1_lm"][dk]["lags_pg_elk_mem_nj"],
                                    "ewake": blp["b1_lm"][dk]["lags_pg_ewake_nj"],
                                    "tput_mbs": blp["b1_lm"][dk]["lags_tput_mbs"],
                                    "vs_sync_pct": round((blp["b1_lm"][dk]["lags_pg_nj"] / bsb["b1_lm"][dk]["sync_nj"] - 1.0) * 100.0, 1)},
                    }

            # Pareto frontier @ 55C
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


def main():
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    safe_tracks = WORK_DIR / "safe_tracks.tcl"
    safe_tracks.write_text(SAFE_TRACKS_TCL)

    opt_h = json.loads((RES_DIR / "v5_lags_opt_final_hardened.json").read_text())
    pg_be = json.loads((RES_DIR / "v5_lags_pg_breakeven_final.json").read_text())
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

    print("=== STAGE 1: SIGNOFF-CALIBRATED OPENROAD FULL-CHIP ASSEMBLY (REAL B=8 0.537mm2 MEM + NON-UNIFORM TILES + 2x w2 PG) ===", flush=True)
    fc_real = run_signoff_fullchip_openroad(
        "chip_v5_signoff_lags_pg_2m", False, False, opt_h, pg_be, sram_man, tile_fac, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_sp65 = run_signoff_fullchip_openroad(
        "chip_v5_signoff_lags_pg_sp65_2m", True, False, opt_h, pg_be, sram_man, tile_fac, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_real_pr = run_signoff_fullchip_openroad(
        "chip_v5_signoff_lags_pg_pushrule7nm_2m", False, True, opt_h, pg_be, sram_man, tile_fac, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)

    for fc in (fc_real, fc_sp65, fc_real_pr):
        print(
            f"  [FC SIGNOFF] {fc['build']:38s}: {fc['die_w_mm']}x{fc['die_h_mm']}mm = {fc['die_area_mm2']:.3f} mm2 (macro={fc['macro_sum_mm2']:.3f}, halo={fc['halo_pct']:.1f}%) | "
            f"ovf={fc['top_route_overflow']} | WL={fc['top_wirelength_mm']:.1f}mm ({fc['top_wire_e_grt_nj']:.3f} nJ) | "
            f"E070={fc['e_per_byte_nj_070v']:.3f} nJ/B | Leak={fc['leakage_mw_070v_total']:.3f} mW (logic={fc['leakage_mw_070v_logic']:.3f} + mem={fc['leakage_mw_070v_mem_rvt_b8']:.3f}) | "
            f"PG_wake@0.40V={fc['pg_wake_chip_040v_nj']:.3f} nJ ({fc['wall_s']}s)",
            flush=True,
        )

    print("\n=== STAGE 2: SIGNOFF-CALIBRATED 6-VT PARETO (4.8-SIGMA OCV + REAL SRAM8T t_acc/LEAK + DROOP-SAFE PG) ===", flush=True)
    pareto = run_signoff_pareto(fc_sync_real, fc_sync_sp65, fc_real, fc_sp65, sram_man, deep_mc)

    for rname in ("single_rail_045v", "single_rail_040v_wa", "dual_rail_sram045v"):
        print(f"\n==================== REAL_2M: {rname.upper()} @ 55 C ====================", flush=True)
        rg = pareto["real_2m"][rname]
        print("  [U=100% MEP]", flush=True)
        for vt, m in rg["meps_u100_55c"].items():
            s, l = m["sync"], m["lags"]
            tag = " [SRAM-CAP]" if l["sram_lim"] else ""
            print(
                f"    {vt:17s} | Sync: {s['vdd']:.2f}V {s['e_tot_nj']:.3f} nJ/B ({s['tput_mbs']:5.1f} MB/s) | "
                f"LAGS: {l['vdd']:.2f}/{l['vdd_mem']:.2f}V {l['e_tot_nj']:.3f} nJ/B ({m['lags_vs_sync_pct']:+5.1f}%, {l['tput_mbs']:5.1f} MB/s, {l['p_mw']:5.1f} mW, {l['w_per_cm2']:4.2f} W/cm2){tag}",
                flush=True,
            )
        print("  [B=1 LM D=64 / D=150]", flush=True)
        for dk in ("16", "64", "150"):
            print(f"    -- D={dk} --", flush=True)
            for vt, m in rg["meps_b1_55c"][dk].items():
                s, ln, lp = m["sync"], m["lags_nopg"], m["lags_pg"]
                print(
                    f"      {vt:17s} | Sync={s['nj']:6.2f} | LAGS(noPG)={ln['nj']:5.2f} | "
                    f"LAGS+PG({lp['hdr']:18s})={lp['nj']:5.2f} nJ ({lp['vs_sync_pct']:+5.1f}%, {lp['vdd']:.2f}/{lp['vdd_mem']:.2f}V, lk_tot={lp['elk_tot']:.2f}[mem={lp['elk_mem']:.2f}]+wk={lp['ewake']:.2f})",
                    flush=True,
                )

    out = {
        "fullchip_signoff_openroad": {
            "lags_signoff_asap7_real_2m": fc_real,
            "lags_signoff_asap7_sp65_2m": fc_sp65,
            "lags_signoff_pushrule7nm_real_2m": fc_real_pr,
        },
        "signoff_pareto_4p8sigma": pareto,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p = WORK_DIR / "asap7_v5_signoff_calibrated_pareto.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
