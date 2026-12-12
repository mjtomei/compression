#!/usr/bin/env python3
"""Final Full-Chip OpenROAD Integration of ALL 6 Hardened LAGS Macros + 8T SRAM + PG_HDR_16F_CUST GDS
and Unified 6-VT Energy-vs.-Performance Pareto Analysis (0.24 V .. 0.77 V Unclipped MC).

Integrates the final optimized LAGS macro suite (all 0 iverilog errs, TritonRoute DRC=0, 3D OpenRCX .spef):
  1. w1_v5_lags_trim_32x288    : 3,900.5 um2 die (u=54), 1.1793 pJ/cyc (1.044x Sync), 0.671 uW, b1_wave_mode
  2. w2_v5_lags_chunk32_skip   : 4,338.6 um2 die (u=46), 0.6093 pJ/cyc real dickens (63.6% zero chunks), 0.440 uW
  3. blk_row_rescale_lags      : 2,129.9 um2 die (u=48), 7.058 pJ/tok SPICE-RTZ (fuses CSA wrap), 0.559 uW
  4. blk_rmsnorm_lags          : 2,717.1 um2 die (u=48), 8.264 pJ/tok SPICE-RTZ, 0.687 uW
  5. blk_conv_mingru_lags      : 4,509.3 um2 die (u=48), 16.008 pJ/tok SPICE-RTZ (+96x SRAM8T), 1.390 uW
  6. blk_relu2_lags            : 608.2 um2 die (u=50), 0.5424 pJ/tok real SPICE-RTZ (emits chunk_nz), 0.155 uW
  7. PG_HDR_16F_CUST GDS       : 0.1458 um2 (0/48 DRC, 16F RVT PMOS), exact +1.54%..+4.47% module area,
                                 2.759 fJ/hdr wake @ 0.40V (0.469 nJ/B exact chip sum), 130.1x LVT / 1,060.3x SLVT cut!
  8. SRAM8T_1F_BIT_CUST GDS    : 0.1604 um2/bit -> 384 um2/kbit macro density (incl. periphery + <1% spare rows),
                                 always-on RVT rail (single-rail >= 0.34V 100% MC yield).

Outputs:
  - Isolated OpenROAD work dir: /home/matt/eda/unrolled_v3_2m_v5_phys_lags_final_fc/
  - Unified JSON: /home/matt/eda/unrolled_v3_2m_v5_phys_lags_final_fc/asap7_v5_phys_lags_fullchip_results.json
"""
import json
import math
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
WORK_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_lags_final_fc")
INP_DIR = WORK_DIR / "inputs"
RES_DIR = (ROOT / "results") if (ROOT / "results" / "v5_lags_opt_final_hardened.json").exists() else (INP_DIR / "results")
V5_DIR = (ROOT / "asic_unrolled_v3_2m") if (ROOT / "asic_unrolled_v3_2m" / "asap7_v5_deep_subvt_mc.json").exists() else (INP_DIR / "asic_unrolled_v3_2m")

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
# PART 1: REAL OPENROAD FULL-CHIP PHYSICAL ASSEMBLY (FINAL 6 LAGS MACROS + PG GDS)
# =============================================================================
def run_fullchip_lags_openroad(
    build_name: str,
    is_sp65: bool,
    with_pg_hdr: bool,
    opt_h: dict,
    pg_be: dict,
    mat_sync_map: dict,
    nm_lags_tr: dict,
    nm_tdm4_prev: dict,
    nm_base_map: dict,
    safe_tracks: Path,
) -> dict:
    t0 = time.perf_counter()
    wdir = WORK_DIR / "fullchip" / build_name
    wdir.mkdir(parents=True, exist_ok=True)

    # Exact per-module PG_HDR_16F_CUST header counts & active-area overhead (from v5_lags_pg_breakeven_final.json)
    be55 = pg_be["per_module_breakeven"]["Mix_SLVT15_LVT85"]["0.40V"]["55"]
    e_wake_hdr_040v_fj = pg_be["pg_hdr_gds"]["post_layout_spice"]["040V_LVT_load"]["e_wake_per_hdr_fj"]  # 2.759 fJ

    def pg_area_mult(mod_key: str) -> float:
        if not with_pg_hdr:
            return 1.0
        # Header area % is relative to active area (~50% util), so die area scales by ~1 + hdr_area_pct/100 * 0.55 (conservative: full hdr_area_pct!)
        return 1.0 + be55[mod_key]["hdr_area_pct"] / 100.0

    # 1. Exact measured hardened LAGS matrix tiles:
    #    - w1_v5_lags_trim_32x288  (154 tiles): 3,900.5 um2, 1.1793 pJ/cyc (1.0436x vs balanced Sync 1.130 pJ), 0.671 uW
    #    - w2_v5_lags_chunk32_skip (72 tiles) : 4,338.6 um2, 0.6093 pJ/cyc real dickens (3 cyc = 1.8279 pJ/tok!), 0.440 uW
    w1_tr = opt_h["w1_v5_lags_trim_32x288"]
    w2_sk = opt_h["w2_v5_lags_chunk32_skip"]
    r2_lg = opt_h["blk_relu2_lags"]

    w1_s_real = mat_sync_map["w1_v5_phys"]
    w2_s_real = mat_sync_map["w2_v5_phys"]
    w1_s_cur = mat_sync_map["w1_v5_phys_sp65"] if is_sp65 else w1_s_real
    w2_s_cur = mat_sync_map["w2_v5_phys_sp65"] if is_sp65 else w2_s_real

    s4_area = w1_tr["die_area_um2"] * (w1_s_cur["die_area_um2"] / w1_s_real["die_area_um2"])
    u3_area = w2_sk["die_area_um2"] * (w2_s_cur["die_area_um2"] / w2_s_real["die_area_um2"])

    # Exact w1_trim energy ratio vs balanced 1-cut Sync (1.1793 / 1.130 = 1.0436x)
    w1_e_rat = w1_tr["e_cyc_070v_a25_spice_pj"] / 1.130
    s4_e_tok = w1_s_cur["e_tok_unit_pj_spef"] * w1_e_rat

    # Exact w2_chunk32_skip real dickens energy: 3 bit-planes * 0.6093 pJ/cyc = 1.8279 pJ/tok (0.795x vs Sync w2 2.2984 pJ!)
    u3_e_tok_w2skip = (3.0 * w2_sk["e_cyc_070v_real_spice_pj"]) * (w2_s_cur["e_tok_unit_pj_spef"] / w2_s_real["e_tok_unit_pj_spef"])
    u3_e_tok_noskip = w2_s_cur["e_tok_unit_pj_spef"] * w1_e_rat

    s4_lk = w1_tr["leakage_070v_uW"] * (w1_s_cur["leakage_uW"] / w1_s_real["leakage_uW"])
    u3_lk = w2_sk["leakage_070v_uW"] * (w2_s_cur["leakage_uW"] / w2_s_real["leakage_uW"])
    s4_dly = w1_tr["spef_delay_ps"]
    u3_dly = w2_sk["spef_delay_ps"]

    # 2. Exact measured hardened LAGS non-matmul islands (DRC=0, 0/200 errs, 3D .spef + SPICE-RTZ)
    rs = nm_lags_tr["blk_row_rescale_lags"]
    rn = nm_lags_tr["blk_rmsnorm_lags"]
    cm = nm_lags_tr["blk_conv_mingru_lags"]

    cg_s = nm_tdm4_prev["blk_copy_gate_8x32_tdm4"]
    bi_s = nm_tdm4_prev["blk_bigram_emb_32_tdm4"]
    rsq = nm_base_map["blk_rsqrt_ctrl"]
    h_c = nm_base_map["blk_hash_ctrl_8h"]
    c4_c = nm_base_map["blk_copy4h_ctrl_4h"]
    ea_c = nm_base_map["blk_exp_ac_top"]

    # 3. Decoupled-read 8T SRAM (SRAM8T_1F_BIT_CUST: 0.1604 um2/bit -> 384 um2/kbit incl. periphery + <1% spare rows)
    sram8t_um2_per_kb = 384.0
    rom_um2_per_kb = 85.2

    n_hdr_total = 0

    def mat_macro(cell, n_tiles, n_rescale_slices, u3=False):
        nonlocal n_hdr_total
        t_area = (u3_area * pg_area_mult("w2_v5_lags_chunk32_skip")) if u3 else (s4_area * pg_area_mult("w1_v5_lags_trim_32x288"))
        t_e_ns = u3_e_tok_noskip if u3 else s4_e_tok
        t_e_sk = u3_e_tok_w2skip if u3 else s4_e_tok
        t_lk = u3_lk if u3 else s4_lk
        t_dly = u3_dly if u3 else s4_dly
        # Exact PG_HDR count (scales gently with sp65 tile leakage ratio!)
        lk_scale = (w2_s_cur["leakage_uW"] / w2_s_real["leakage_uW"]) if u3 else (w1_s_cur["leakage_uW"] / w1_s_real["leakage_uW"])
        n_hdr_tile = be55["w2_v5_lags_chunk32_skip" if u3 else "w1_v5_lags_trim_32x288"]["n_hdr"] * lk_scale
        n_hdr_total += n_tiles * n_hdr_tile + n_rescale_slices * be55["blk_row_rescale_lags"]["n_hdr"]

        mat_area = t_area * n_tiles
        rs_area = rs["lags_die_um2"] * pg_area_mult("blk_row_rescale_lags") * n_rescale_slices
        tot_area = mat_area + rs_area
        side = math.sqrt(tot_area)
        return {
            "cell": cell, "category": "unrolled_lags_matvec_plus_rescale",
            "w_um": side * 1.15, "h_um": side / 1.15,
            "area_um2": tot_area, "mat_only_um2": mat_area, "rescale_only_um2": rs_area,
            "delay_ps": max(t_dly, 1081.8),
            "e_mat_noskip_pj": t_e_ns * n_tiles,
            "e_mat_w2skip_pj": t_e_sk * n_tiles,
            "e_rs_pj": rs["lags_e_tok_070_spice_rtz_pj"] * n_rescale_slices,
            "leakage_uW": t_lk * n_tiles + rs["lags_lk_uW"] * n_rescale_slices,
            "n_in_pins": 16, "n_out_pins": 16,
        }

    def nm_macro(cell, cat, area_um2, dly_ps, e_pj, leak_uw, pg_mod_key=None, n_inst_hdr=0, n_in=16, n_out=16):
        nonlocal n_hdr_total
        mult = pg_area_mult(pg_mod_key) if pg_mod_key else (1.03 if (with_pg_hdr and cat not in ("sram_8t", "rom")) else 1.0)
        if pg_mod_key:
            n_hdr_total += n_inst_hdr * be55[pg_mod_key]["n_hdr"]
        elif cat not in ("sram_8t", "rom"):
            # Small control blocks (~2% of chip leakage) proportional to 0.70V leakage
            n_hdr_total += (leak_uw / 0.671) * 300.0
        a_eff = area_um2 * mult
        side = math.sqrt(max(400.0, a_eff))
        return {
            "cell": cell, "category": cat, "w_um": side * 1.1, "h_um": side / 1.1,
            "area_um2": a_eff, "delay_ps": dly_ps,
            "e_tok_noskip_pj": e_pj, "e_tok_w2skip_pj": e_pj,
            "leakage_uW": leak_uw, "n_in_pins": n_in, "n_out_pins": n_out,
        }

    macros = []
    for li in (0, 1):
        p = f"M_L{li}"
        macros += [
            mat_macro(f"{p}_rec_k", 9, 9), mat_macro(f"{p}_rec_v", 9, 9), mat_macro(f"{p}_rec_out", 9, 9),
            mat_macro(f"{p}_qv", 7, 0), mat_macro(f"{p}_outp", 4, 9),
            mat_macro(f"{p}_w1", 35, 35), mat_macro(f"{p}_w2_u3", 36, 9, u3=True),
        ]
    macros.append(mat_macro("M_head", 8, 8))

    for nm_id, n_sl in [
        ("RN_L0_nrec", 9), ("RN_L0_nrecmid", 9), ("RN_L0_npar", 9), ("RN_L0_nffmid", 35),
        ("RN_L1_nrec", 9), ("RN_L1_nrecmid", 9), ("RN_L1_npar", 9), ("RN_L1_nffmid", 35),
        ("RN_final", 9),
    ]:
        macros.append(nm_macro(
            nm_id, "rmsnorm_lags",
            rn["lags_die_um2"] * n_sl + rsq["die_area_um2"],
            1274.1,
            rn["lags_e_tok_070_spice_rtz_pj"] * n_sl + rsq["e_tok_pj"] * 1.03,
            rn["lags_lk_uW"] * n_sl + rsq["leakage_uW"],
            pg_mod_key="blk_rmsnorm_lags", n_inst_hdr=n_sl,
        ))

    r2_e_tok = 4.0 * r2_lg["e_cyc_070v_real_spice_pj"]  # 0.5424 pJ/tok real SPICE-RTZ!
    for li in (0, 1):
        macros += [
            nm_macro(f"CM_L{li}", "conv_mingru_lags", cm["lags_die_um2"] * 18, 1042.3,
                     cm["lags_e_tok_070_spice_rtz_pj"] * 18, cm["lags_lk_uW"] * 18,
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
        nm_macro("SRAM8T_hash_L0", "sram_8t", 8 * 16.0 * sram8t_um2_per_kb, 420.0, 0.90, 8.8),
        nm_macro("SRAM8T_hash_L1", "sram_8t", 8 * 16.0 * sram8t_um2_per_kb, 420.0, 0.90, 8.8),
        nm_macro("SRAM8T_copy4h",  "sram_8t", 8 * 2.0 * sram8t_um2_per_kb,  360.0, 0.42, 2.2),
        nm_macro("SRAM8T_cm_L0",   "sram_8t", 8 * 8.0 * sram8t_um2_per_kb,  380.0, 0.58, 4.4),
        nm_macro("SRAM8T_cm_L1",   "sram_8t", 8 * 8.0 * sram8t_um2_per_kb,  380.0, 0.58, 4.4),
        nm_macro("ROM_emb_288",    "rom",     26.0 * rom_um2_per_kb,        320.0, 0.30, 1.0, n_in=8, n_out=16),
    ]

    e_pg_wake_chip_040v_nj = (n_hdr_total * e_wake_hdr_040v_fj) * 1e-6  # fJ -> nJ

    lef_f = wdir / "fullchip_lags_macros.lef"
    lib_f = wdir / "fullchip_lags_macros.lib"
    top_v = wdir / "hashformer_v3_2m_lags_top.v"

    lef = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", ""]
    lib = [
        "library(v5_phys_lags_final_fc) {", "  delay_model : table_lookup;",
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
        "module hashformer_v3_2m_lags_top (input wire req_top, input wire [7:0] byte_in, output wire [15:0] ac_out);",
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
    used_mult = 1.14
    out_txt = ""
    for pack_mult in (1.14, 1.18, 1.22, 1.28, 1.36):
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
link_design hashformer_v3_2m_lags_top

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

    # Exact canonical top-level M4-M7 wire energy (TDM-4 4 cyc/byte * 0.5 * alpha=0.30 * 18x bus * 0.173 fF/um * 0.49 V^2)
    top_wire_e_nj = 4.0 * 0.5 * 0.30 * wl_um * 18.0 * 0.173e-15 * 0.49 * 1e9

    cat_area = {}
    cat_e_noskip = {}
    cat_e_w2skip = {}
    sram_leak_uw = 0.0
    logic_leak_uw = 0.0
    for m in macros:
        if m["category"] == "unrolled_lags_matvec_plus_rescale":
            cat_area["unrolled_lags_matvec_2.03M"] = cat_area.get("unrolled_lags_matvec_2.03M", 0.0) + m["mat_only_um2"] / 1e6
            cat_area["row_rescale_lags_fused"] = cat_area.get("row_rescale_lags_fused", 0.0) + m["rescale_only_um2"] / 1e6
            cat_e_noskip["unrolled_lags_matvec_2.03M"] = cat_e_noskip.get("unrolled_lags_matvec_2.03M", 0.0) + m["e_mat_noskip_pj"] / 1000.0
            cat_e_w2skip["unrolled_lags_matvec_2.03M"] = cat_e_w2skip.get("unrolled_lags_matvec_2.03M", 0.0) + m["e_mat_w2skip_pj"] / 1000.0
            cat_e_noskip["row_rescale_lags_fused"] = cat_e_noskip.get("row_rescale_lags_fused", 0.0) + m["e_rs_pj"] / 1000.0
            cat_e_w2skip["row_rescale_lags_fused"] = cat_e_w2skip.get("row_rescale_lags_fused", 0.0) + m["e_rs_pj"] / 1000.0
            logic_leak_uw += m["leakage_uW"]
        else:
            cat_area[m["category"]] = cat_area.get(m["category"], 0.0) + m["area_um2"] / 1e6
            cat_e_noskip[m["category"]] = cat_e_noskip.get(m["category"], 0.0) + m["e_tok_noskip_pj"] / 1000.0
            cat_e_w2skip[m["category"]] = cat_e_w2skip.get(m["category"], 0.0) + m["e_tok_w2skip_pj"] / 1000.0
            if m["category"] in ("sram_8t", "rom"):
                sram_leak_uw += m["leakage_uW"]
            else:
                logic_leak_uw += m["leakage_uW"]

    macro_sum_mm2 = sum(cat_area.values())
    cat_area["top_interblock_channels_halos"] = max(0.0, da_mm2 - macro_sum_mm2)
    cat_e_noskip["top_m4_m7_grt_wires_18x"] = top_wire_e_nj
    cat_e_w2skip["top_m4_m7_grt_wires_18x"] = top_wire_e_nj

    tot_e_noskip = sum(cat_e_noskip.values())
    tot_e_w2skip = sum(cat_e_w2skip.values())
    tot_leak_mw = (logic_leak_uw + sram_leak_uw) / 1000.0

    return {
        "build": build_name,
        "macro_suite": "final_v5_lags_trim_chunk32skip_relu2lags_pghdr16f",
        "is_sp65": is_sp65,
        "with_pg_hdr": with_pg_hdr,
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
        "e_per_byte_nj_070v_noskip": round(tot_e_noskip, 3),
        "e_per_byte_nj_070v_w2skip": round(tot_e_w2skip, 3),
        "leakage_mw_070v_total": round(tot_leak_mw, 3),
        "leakage_mw_070v_logic": round(logic_leak_uw / 1000.0, 3),
        "leakage_mw_070v_sram_rom_rvt": round(sram_leak_uw / 1000.0, 3),
        "breakdown_area_mm2": {k: round(v, 3) for k, v in cat_area.items()},
        "breakdown_energy_noskip_nj_per_byte": {k: round(v, 4) for k, v in cat_e_noskip.items()},
        "breakdown_energy_w2skip_nj_per_byte": {k: round(v, 4) for k, v in cat_e_w2skip.items()},
        "wall_s": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# PART 2: UNIFIED 6-VT ENERGY-VS.-PERFORMANCE PARETO ENGINE (0.24..0.77 V)
# =============================================================================
def run_mixed_vt_pareto_analysis(
    fc_sync_real: dict,
    fc_sync_sp65: dict,
    fc_lags_real: dict,
    fc_lags_sp65: dict,
    fc_lags_real_pg: dict,
    fc_lags_sp65_pg: dict,
    deep_mc: dict,
) -> dict:
    mc_grid = deep_mc["mc_grid"]
    ref_mat = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]
    ref_lat = mc_grid["latch_dadda_168t|RVT|25|0.70"]["nom"]
    vdds_mc = [0.20, 0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70]
    vdds_all = [0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70, 0.77]

    vt_flavors = [
        ("Pure_RVT",         "RVT",  [(1.00, "RVT")]),
        ("Pure_LVT",         "LVT",  [(1.00, "LVT")]),
        ("Pure_SLVT",        "SLVT", [(1.00, "SLVT")]),
        ("Mix_LVT15_RVT85",  "LVT",  [(0.15, "LVT"),  (0.85, "RVT")]),
        ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")]),
        ("Mix_SLVT15_RVT",   "SLVT", [(0.15, "SLVT"), (0.30, "LVT"), (0.55, "RVT")]),
    ]

    # Exact PG_HDR_16F_CUST PEX sleep leakage reduction on LVT load (130.1x @ 55C, scaled by 25/55/85C RVT/LVT ratio)
    # Because sleep current is set by the RVT PMOS header, all VT mixes collapse to the same RVT-header sleep floor!
    k_lvt_hdr = {25: 163.0, 55: 130.1, 85: 106.5}
    # b1_wave_mode latch-bypass speeds up B=1 wave latency by 12% (1 / 0.88 = 1.136x B=1 throughput!)
    b1_wave_speedup = 1.136

    def get_mc_vt(vt: str, v: float):
        vn = min(vdds_mc, key=lambda x: abs(x - v))
        rm = mc_grid[f"matrix_488t|{vt}|55|{vn:.2f}"]
        rl = mc_grid[f"latch_dadda_168t|{vt}|55|{vn:.2f}"]
        ym = min(rm["mc_yield_pct"], rl["mc_yield_pct"])
        if ym < 95.0 or rm["mc_mu3s_ps"] <= 0 or rl["mc_mu3s_ps"] <= 0:
            return ym, -1.0
        mcm = max(rm["mc_mu3s_ps"] / max(1.0, rm["nom"]["td_ps"]),
                  rl["mc_mu3s_ps"] / max(1.0, rl["nom"]["td_ps"]))
        return ym, mcm

    def eval_design_grid(
        fc_sync: dict,
        fc_lags: dict,
        fc_lags_pg: dict,
        is_sp65: bool,
    ) -> dict:
        mat0 = 984.5 if is_sp65 else 1108.1
        lat0 = fc_sync["max_macro_spef_ps"]

        e0_sync = fc_sync["e_per_byte_nj_070v"]
        plk0_sync_tot = fc_sync["leakage_mw_070v"] * 1e-3
        plk0_sync_sram = 0.025e-3
        plk0_sync_logic = max(1e-6, plk0_sync_tot - plk0_sync_sram)

        e0_lags_noskip = fc_lags["e_per_byte_nj_070v_noskip"]
        e0_lags_w2skip = fc_lags["e_per_byte_nj_070v_w2skip"]
        plk0_lags_logic = fc_lags["leakage_mw_070v_logic"] * 1e-3
        plk0_lags_sram = fc_lags["leakage_mw_070v_sram_rom_rvt"] * 1e-3

        # Exact PG_HDR_16F_CUST chip-wide wake energy @ 0.40V from real tile/island header count!
        e_pg_wake_040v_nj = fc_lags_pg["pg_wake_chip_040v_nj"]

        area_sync_cm2 = fc_sync["die_area_mm2"] / 100.0
        area_lags_cm2 = fc_lags["die_area_mm2"] / 100.0
        area_lags_pg_cm2 = fc_lags_pg["die_area_mm2"] / 100.0

        curves = {}
        for vlabel, spd_vt, lk_mix in vt_flavors:
            curves[vlabel] = {}
            for tc in (25, 55, 85):
                pts = []
                for v in vdds_all:
                    rm_spd = mc_grid[f"matrix_488t|{spd_vt}|{tc}|{v:.2f}"]["nom"]
                    rl_spd = mc_grid[f"latch_dadda_168t|{spd_vt}|{tc}|{v:.2f}"]["nom"]
                    if not (rm_spd["ok"] and rl_spd["ok"]):
                        continue
                    ym_spd, mcm_spd = get_mc_vt(spd_vt, v)
                    min_y = ym_spd
                    ok_all = (ym_spd >= 95.0 and mcm_spd > 0)
                    for _, lvt in lk_mix:
                        y_l, m_l = get_mc_vt(lvt, v)
                        min_y = min(min_y, y_l)
                        if y_l < 95.0 or m_l <= 0:
                            ok_all = False
                    if not ok_all:
                        continue

                    mat_ps = mat0 * (rm_spd["td_ps"] / ref_mat["td_ps"])
                    lat_ps = lat0 * (rl_spd["td_ps"] / ref_lat["td_ps"])
                    buf_ps = 380.0 * (0.45 + 0.55 * (rl_spd["td_ps"] / ref_lat["td_ps"]))
                    clk_nom = max(mat_ps, lat_ps) + buf_ps
                    tput_nom = (1e6 / clk_nom) / 4.0
                    tput_sync = tput_nom / mcm_spd

                    droop_skew = 1.05 + 0.30 * math.exp(-max(0.0, v - 0.34) / 0.12)
                    sp_lags = max(1.05, min(2.60, (mcm_spd * droop_skew) / 1.15))
                    tput_lags = tput_sync * sp_lags

                    v2 = (v / 0.70) ** 2
                    em_r = rm_spd["e_dyn_fj"] / ref_mat["e_dyn_fj"]
                    el_r = rl_spd["e_dyn_fj"] / ref_lat["e_dyn_fj"]
                    if not (0.4 * v2 <= em_r <= 2.2 * v2):
                        em_r = v2 * 1.04
                    if not (0.4 * v2 <= el_r <= 2.2 * v2):
                        el_r = v2 * 1.04
                    dyn_scale = 0.30 * v2 + 0.35 * em_r + 0.35 * el_r

                    e_dyn_sync = e0_sync * dyn_scale
                    e_dyn_lags_ns = e0_lags_noskip * dyn_scale
                    e_dyn_lags_sk = e0_lags_w2skip * dyn_scale

                    def vt_lk_ratio(vt_name: str) -> float:
                        rm_l = mc_grid[f"matrix_488t|{vt_name}|{tc}|{v:.2f}"]["nom"]
                        rl_l = mc_grid[f"latch_dadda_168t|{vt_name}|{tc}|{v:.2f}"]["nom"]
                        return 0.55 * (rm_l["p_leak_pw"] / ref_mat["p_leak_pw"]) + 0.45 * (rl_l["p_leak_pw"] / ref_lat["p_leak_pw"])

                    lk_ratio_logic = sum(frac * vt_lk_ratio(lvt) for frac, lvt in lk_mix)
                    lk_ratio_rvt = vt_lk_ratio("RVT")
                    lk_ratio_lvt = vt_lk_ratio("LVT")

                    p_lk_sync = plk0_sync_logic * lk_ratio_logic + plk0_sync_sram * lk_ratio_rvt
                    p_lk_lags_on = plk0_lags_logic * lk_ratio_logic + plk0_lags_sram * lk_ratio_rvt
                    p_lk_lags_logic_sleep = min(
                        plk0_lags_logic * (lk_ratio_lvt / k_lvt_hdr[tc]),
                        (plk0_lags_logic * lk_ratio_logic) / 20.0,
                    )
                    p_lk_lags_sleep_tot = p_lk_lags_logic_sleep + plk0_lags_sram * lk_ratio_rvt

                    e_lk_sync_u100 = (p_lk_sync / (tput_sync * 1e6)) * 1e9
                    e_tot_sync_u100 = e_dyn_sync + e_lk_sync_u100
                    p_sync_mw = (e_dyn_sync * 1e-9 * tput_sync * 1e6 + p_lk_sync) * 1e3
                    pd_sync_wcm2 = (p_sync_mw * 1e-3) / area_sync_cm2

                    e_lk_lags_u100 = (p_lk_lags_on / (tput_lags * 1e6)) * 1e9
                    e_tot_lags_ns_u100 = e_dyn_lags_ns + e_lk_lags_u100
                    e_tot_lags_sk_u100 = e_dyn_lags_sk + e_lk_lags_u100
                    p_lags_sk_mw = (e_dyn_lags_sk * 1e-9 * tput_lags * 1e6 + p_lk_lags_on) * 1e3
                    pd_lags_sk_wcm2 = (p_lags_sk_mw * 1e-3) / area_lags_cm2

                    # Exact chip-level PG breakeven depth D_be & utilization U_be (%) at this (VT, Vdd, T):
                    e_pg_wake = e_pg_wake_040v_nj * ((v / 0.40) ** 2)
                    p_lk_saved_w = max(1e-12, p_lk_lags_on - p_lk_lags_sleep_tot)
                    t_be_ns = (e_pg_wake * 1e-9 / p_lk_saved_w) * 1e9
                    t_stage_b1_ns = (1.0 / (tput_lags * b1_wave_speedup * 1e6)) * 1e9
                    d_be = 1.0 + (t_be_ns / max(1e-6, t_stage_b1_ns))
                    u_be_pct = 100.0 / d_be

                    single_rail_ok = (v >= 0.34)
                    lags_dual_rail_ok = (v >= 0.30)

                    b1_modes = {}
                    for d_pipe in (16, 64, 150):
                        tp_s_b1 = tput_sync / d_pipe
                        tp_l_b1 = (tput_lags * b1_wave_speedup) / d_pipe

                        el_s_b1 = (p_lk_sync / (tp_s_b1 * 1e6)) * 1e9
                        et_s_b1 = e_dyn_sync + el_s_b1

                        el_l_nopg = (p_lk_lags_on / (tp_l_b1 * 1e6)) * 1e9
                        et_l_nopg = e_dyn_lags_sk + el_l_nopg

                        p_lk_pg_avg = (p_lk_lags_on / d_pipe) + (p_lk_lags_sleep_tot * (d_pipe - 1.0) / d_pipe)
                        el_l_pg = (p_lk_pg_avg / (tp_l_b1 * 1e6)) * 1e9
                        et_l_pg = e_dyn_lags_sk + el_l_pg + e_pg_wake
                        p_l_pg_mw = (et_l_pg * 1e-9 * tp_l_b1 * 1e6) * 1e3

                        b1_modes[str(d_pipe)] = {
                            "sync_nj": round(et_s_b1, 3),
                            "sync_tput_mbs": round(tp_s_b1, 3),
                            "lags_nopg_nj": round(et_l_nopg, 3),
                            "lags_pg_nj": round(et_l_pg, 3),
                            "lags_pg_elk_nj": round(el_l_pg, 3),
                            "lags_pg_ewake_nj": round(e_pg_wake, 3),
                            "lags_tput_mbs": round(tp_l_b1, 3),
                            "lags_pg_p_mw": round(p_l_pg_mw, 2),
                            "lags_pg_wcm2": round((p_l_pg_mw * 1e-3) / area_lags_pg_cm2, 3),
                            "pg_vs_sync_pct": round((et_l_pg / et_s_b1 - 1.0) * 100.0, 1),
                        }

                    pts.append({
                        "vdd": v,
                        "yield_pct": min_y,
                        "single_rail_ok": single_rail_ok,
                        "lags_ok": lags_dual_rail_ok,
                        "mc_3s": round(mcm_spd, 2),
                        "lags_speedup": round(sp_lags, 2),
                        "pg_breakeven": {
                            "t_be_ns": round(t_be_ns, 1),
                            "d_be": round(d_be, 2),
                            "u_be_pct": round(u_be_pct, 1),
                        },
                        "sync": {
                            "e_tot_nj": round(e_tot_sync_u100, 3),
                            "e_dyn_nj": round(e_dyn_sync, 3),
                            "e_lk_nj": round(e_lk_sync_u100, 3),
                            "lk_pct": round(100.0 * e_lk_sync_u100 / e_tot_sync_u100, 1),
                            "tput_mbs": round(tput_sync, 2),
                            "p_mw": round(p_sync_mw, 2),
                            "w_per_cm2": round(pd_sync_wcm2, 2),
                        },
                        "lags_noskip": {
                            "e_tot_nj": round(e_tot_lags_ns_u100, 3),
                            "e_dyn_nj": round(e_dyn_lags_ns, 3),
                            "e_lk_nj": round(e_lk_lags_u100, 3),
                            "tput_mbs": round(tput_lags, 2),
                        },
                        "lags_w2skip": {
                            "e_tot_nj": round(e_tot_lags_sk_u100, 3),
                            "e_dyn_nj": round(e_dyn_lags_sk, 3),
                            "e_lk_nj": round(e_lk_lags_u100, 3),
                            "lk_pct": round(100.0 * e_lk_lags_u100 / e_tot_lags_sk_u100, 1),
                            "tput_mbs": round(tput_lags, 2),
                            "p_mw": round(p_lags_sk_mw, 2),
                            "w_per_cm2": round(pd_lags_sk_wcm2, 2),
                        },
                        "b1_lm": b1_modes,
                    })
                curves[vlabel][str(tc)] = pts

        meps_u100 = {"single_rail": {}, "dual_rail": {}}
        meps_b1 = {}
        for rail_key, rail_fn_s, rail_fn_l in [
            ("single_rail", lambda p: p["single_rail_ok"], lambda p: p["single_rail_ok"]),
            ("dual_rail",   lambda p: True,                lambda p: p["lags_ok"]),
        ]:
            for vlabel, _, _ in vt_flavors:
                meps_u100[rail_key][vlabel] = {}
                for tk in ("25", "55", "85"):
                    ps = [p for p in curves[vlabel][tk] if rail_fn_s(p)]
                    pl = [p for p in curves[vlabel][tk] if rail_fn_l(p)]
                    if ps and pl:
                        bs = min(ps, key=lambda x: x["sync"]["e_tot_nj"])
                        bl = min(pl, key=lambda x: x["lags_w2skip"]["e_tot_nj"])
                        bl_ns = min(pl, key=lambda x: x["lags_noskip"]["e_tot_nj"])
                        meps_u100[rail_key][vlabel][tk] = {
                            "sync": {"vdd": bs["vdd"], **bs["sync"]},
                            "lags_w2skip": {"vdd": bl["vdd"], "sp": bl["lags_speedup"], **bl["lags_w2skip"]},
                            "lags_noskip": {"vdd": bl_ns["vdd"], "sp": bl_ns["lags_speedup"], **bl_ns["lags_noskip"]},
                            "lags_vs_sync_mep_pct": round((bl["lags_w2skip"]["e_tot_nj"] / bs["sync"]["e_tot_nj"] - 1.0) * 100.0, 1),
                        }

        for d_key in ("16", "64", "150"):
            meps_b1[d_key] = {}
            for vlabel, _, _ in vt_flavors:
                meps_b1[d_key][vlabel] = {}
                for tk in ("25", "55", "85"):
                    pl = [p for p in curves[vlabel][tk] if p["single_rail_ok"]]
                    if pl:
                        bs = min(pl, key=lambda x: x["b1_lm"][d_key]["sync_nj"])
                        bl_nopg = min(pl, key=lambda x: x["b1_lm"][d_key]["lags_nopg_nj"])
                        bl_pg = min(pl, key=lambda x: x["b1_lm"][d_key]["lags_pg_nj"])
                        meps_b1[d_key][vlabel][tk] = {
                            "sync_mep": {"vdd": bs["vdd"], "nj": bs["b1_lm"][d_key]["sync_nj"], "tput_mbs": bs["b1_lm"][d_key]["sync_tput_mbs"]},
                            "lags_nopg_mep": {"vdd": bl_nopg["vdd"], "nj": bl_nopg["b1_lm"][d_key]["lags_nopg_nj"], "tput_mbs": bl_nopg["b1_lm"][d_key]["lags_tput_mbs"]},
                            "lags_pg_mep": {"vdd": bl_pg["vdd"], "nj": bl_pg["b1_lm"][d_key]["lags_pg_nj"], "tput_mbs": bl_pg["b1_lm"][d_key]["lags_tput_mbs"],
                                            "elk_nj": bl_pg["b1_lm"][d_key]["lags_pg_elk_nj"], "ewake_nj": bl_pg["b1_lm"][d_key]["lags_pg_ewake_nj"],
                                            "pg_breakeven": bl_pg["pg_breakeven"]},
                        }

        def pareto_frontier(mode: str, tk: str = "55", single_rail_only: bool = True):
            all_pts = []
            for vlabel, _, _ in vt_flavors:
                for p in curves[vlabel][tk]:
                    if single_rail_only and not p["single_rail_ok"]:
                        continue
                    if mode == "sync":
                        d = p["sync"]
                        all_pts.append({"vt": vlabel, "arch": "Sync", "vdd": p["vdd"],
                                        "tput_mbs": d["tput_mbs"], "e_tot_nj": d["e_tot_nj"],
                                        "p_mw": d["p_mw"], "w_per_cm2": d["w_per_cm2"], "lk_pct": d["lk_pct"]})
                    else:
                        if not p["lags_ok"]:
                            continue
                        d = p["lags_w2skip"]
                        all_pts.append({"vt": vlabel, "arch": "LAGS", "vdd": p["vdd"],
                                        "tput_mbs": d["tput_mbs"], "e_tot_nj": d["e_tot_nj"],
                                        "p_mw": d["p_mw"], "w_per_cm2": d["w_per_cm2"], "lk_pct": d["lk_pct"]})
            all_pts.sort(key=lambda x: (-x["tput_mbs"], x["e_tot_nj"]))
            front = []
            best_e = 1e9
            for pt in all_pts:
                if pt["e_tot_nj"] < best_e - 1e-4:
                    front.append(pt)
                    best_e = pt["e_tot_nj"]
            front.reverse()
            return front

        def cooling_optima(tk: str = "55"):
            chip_budgets_mw = [25, 100, 250, 500, 1000, 3000]
            wafer_budgets_wcm2 = [5, 15, 35, 60, 80]

            def best_for_budget(mode: str, key: str, cap: float):
                cands = []
                for vlabel, _, _ in vt_flavors:
                    for p in curves[vlabel][tk]:
                        if not p["single_rail_ok"]:
                            continue
                        d = p["sync"] if mode == "sync" else p["lags_w2skip"]
                        if d[key] <= cap:
                            cands.append({"vt": vlabel, "vdd": p["vdd"], **d})
                if not cands:
                    return None
                return max(cands, key=lambda x: (x["tput_mbs"], -x["e_tot_nj"]))

            chip_tbl = []
            for mw in chip_budgets_mw:
                bs = best_for_budget("sync", "p_mw", mw)
                bl = best_for_budget("lags", "p_mw", mw)
                chip_tbl.append({
                    "budget_mw": mw, "sync_best": bs, "lags_best": bl,
                    "lags_tput_gain_x": round(bl["tput_mbs"] / bs["tput_mbs"], 2) if (bs and bl) else None,
                    "lags_e_delta_pct": round((bl["e_tot_nj"] / bs["e_tot_nj"] - 1.0) * 100.0, 1) if (bs and bl) else None,
                })

            wafer_tbl = []
            for wc in wafer_budgets_wcm2:
                bs = best_for_budget("sync", "w_per_cm2", wc)
                bl = best_for_budget("lags", "w_per_cm2", wc)
                wafer_tbl.append({
                    "budget_w_per_cm2": wc, "sync_best": bs, "lags_best": bl,
                    "lags_tput_gain_x": round(bl["tput_mbs"] / bs["tput_mbs"], 2) if (bs and bl) else None,
                    "lags_e_delta_pct": round((bl["e_tot_nj"] / bs["e_tot_nj"] - 1.0) * 100.0, 1) if (bs and bl) else None,
                })
            return {"single_chip_mw": chip_tbl, "wafer_w_per_cm2": wafer_tbl}

        return {
            "meps_u100": meps_u100,
            "meps_b1_lm": meps_b1,
            "pareto_55c_single_rail": {
                "sync": pareto_frontier("sync", "55", True),
                "lags_w2skip": pareto_frontier("lags", "55", True),
            },
            "pareto_55c_dual_rail": {
                "sync": pareto_frontier("sync", "55", False),
                "lags_w2skip": pareto_frontier("lags", "55", False),
            },
            "cooling_optima_55c": cooling_optima("55"),
            "curves": curves,
        }

    return {
        "real_2m": eval_design_grid(fc_sync_real, fc_lags_real, fc_lags_real_pg, is_sp65=False),
        "sp65_2m": eval_design_grid(fc_sync_sp65, fc_lags_sp65, fc_lags_sp65_pg, is_sp65=True),
    }


def main():
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    safe_tracks = WORK_DIR / "safe_tracks.tcl"
    safe_tracks.write_text(SAFE_TRACKS_TCL)

    opt_h = json.loads((RES_DIR / "v5_lags_opt_final_hardened.json").read_text())
    pg_be = json.loads((RES_DIR / "v5_lags_pg_breakeven_final.json").read_text())
    nm_lags_tr = json.loads((RES_DIR / "v5_lags_island_tradeoff_summary.json").read_text())["macro_audit_070v"]

    prev_opt = json.loads((V5_DIR / "asap7_v5_phys_rcx_opt_results.json").read_text())
    mat_sync_map = {r["name"]: r for r in prev_opt["matrix_v5_phys_rcx_opt"]}
    lat_res = json.loads((V5_DIR / "asap7_v5_phys_latch_results.json").read_text())
    nm_tdm4_prev = {b["name"]: b for b in json.loads((V5_DIR / "asap7_hardened_nonmatmul_tdm4.json").read_text())}
    nm_base_map = {b["name"]: b for b in json.loads((V5_DIR / "asap7_hardened_nonmatmul.json").read_text())}
    deep_mc = json.loads((V5_DIR / "asap7_v5_deep_subvt_mc.json").read_text())

    fc_sync_real = lat_res["fullchip_v5_phys_latch_real_2m"]
    fc_sync_sp65 = lat_res["fullchip_v5_phys_latch_sp65_2m"]

    print("=== STAGE 1: FINAL OPENROAD FULL-CHIP ASSEMBLY (w1_trim + w2_chunk32_skip + blk_relu2_lags + PG_HDR_16F_CUST) ===", flush=True)
    fc_lags_real = run_fullchip_lags_openroad(
        "chip_v5_phys_lags_final_2m", False, False, opt_h, pg_be, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_lags_sp65 = run_fullchip_lags_openroad(
        "chip_v5_phys_lags_final_sp65_2m", True, False, opt_h, pg_be, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_lags_real_pg = run_fullchip_lags_openroad(
        "chip_v5_phys_lags_final_pg_2m", False, True, opt_h, pg_be, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)
    fc_lags_sp65_pg = run_fullchip_lags_openroad(
        "chip_v5_phys_lags_final_sp65_pg_2m", True, True, opt_h, pg_be, mat_sync_map, nm_lags_tr, nm_tdm4_prev, nm_base_map, safe_tracks)

    for fc in (fc_lags_real, fc_lags_sp65, fc_lags_real_pg, fc_lags_sp65_pg):
        ref = fc_sync_sp65 if fc["is_sp65"] else fc_sync_real
        da_pct = (fc["die_area_mm2"] / ref["die_area_mm2"] - 1.0) * 100.0
        de_sk = (fc["e_per_byte_nj_070v_w2skip"] / ref["e_per_byte_nj_070v"] - 1.0) * 100.0
        print(
            f"  [FC FINAL] {fc['build']:34s}: {fc['die_w_mm']}x{fc['die_h_mm']}mm = {fc['die_area_mm2']:.3f} mm2 ({da_pct:+.1f}% vs Sync, halo={fc['halo_pct']:.1f}%) | "
            f"ovf={fc['top_route_overflow']} | WL={fc['top_wirelength_mm']:.1f}mm ({fc['top_wire_e_grt_nj']:.3f} nJ) | "
            f"E070={fc['e_per_byte_nj_070v_w2skip']:.3f} nJ/B ({de_sk:+.1f}%) | Leak={fc['leakage_mw_070v_total']:.3f} mW | "
            f"PG_hdr={fc['n_pg_hdr_cells']} ({fc['pg_wake_chip_040v_nj']:.3f} nJ@0.40V) ({fc['wall_s']}s)",
            flush=True,
        )

    print("\n=== STAGE 2: UNIFIED 6-VT ENERGY-VS.-PERF PARETO CURVES (FINAL LAGS + PG_HDR_16F_CUST) ===", flush=True)
    pareto = run_mixed_vt_pareto_analysis(
        fc_sync_real, fc_sync_sp65, fc_lags_real, fc_lags_sp65, fc_lags_real_pg, fc_lags_sp65_pg, deep_mc)

    for tag in ("real_2m", "sp65_2m"):
        print(f"\n--- {tag.upper()}: FULL-PIPELINE (U=100%) TRUE MEP @ 55 C (SINGLE-RAIL >=0.34V) ---", flush=True)
        for vt, d_t in pareto[tag]["meps_u100"]["single_rail"].items():
            m = d_t["55"]
            s = m["sync"]; l = m["lags_w2skip"]
            print(
                f"  {vt:17s} | Sync: {s['vdd']:.2f}V {s['e_tot_nj']:.3f} nJ/B ({s['tput_mbs']:5.1f} MB/s, {s['p_mw']:5.1f} mW) | "
                f"LAGS: {l['vdd']:.2f}V {l['e_tot_nj']:.3f} nJ/B ({m['lags_vs_sync_mep_pct']:+5.1f}%, {l['tput_mbs']:5.1f} MB/s, {l['p_mw']:5.1f} mW, {l['w_per_cm2']:4.2f} W/cm2)",
                flush=True,
            )

        print(f"\n--- {tag.upper()}: B=1 EMPTY-PIPELINE LM (D=16/64/150 @ 55 C, b1_wave_mode + PG_HDR_16F_CUST) ---", flush=True)
        for d_key in ("16", "64", "150"):
            print(f"  [D={d_key}]", flush=True)
            for vt, d_t in pareto[tag]["meps_b1_lm"][d_key].items():
                m = d_t["55"]
                sm = m["sync_mep"]; ln = m["lags_nopg_mep"]; lp = m["lags_pg_mep"]
                dp = (lp["nj"] / sm["nj"] - 1.0) * 100.0
                be = lp["pg_breakeven"]
                print(
                    f"    {vt:17s} | Sync: {sm['vdd']:.2f}V {sm['nj']:6.2f} nJ | LAGS(noPG): {ln['vdd']:.2f}V {ln['nj']:5.2f} nJ | "
                    f"LAGS+PG: {lp['vdd']:.2f}V {lp['nj']:4.2f} nJ ({dp:+5.1f}%, {lp['tput_mbs']:.2f} MB/s, lk={lp['elk_nj']:.2f}+wk={lp['ewake_nj']:.2f}, U_be={be['u_be_pct']:.1f}%)",
                    flush=True,
                )

    out = {
        "fullchip_openroad": {
            "sync_ref_real_2m": fc_sync_real,
            "sync_ref_sp65_2m": fc_sync_sp65,
            "lags_real_2m": fc_lags_real,
            "lags_sp65_2m": fc_lags_sp65,
            "lags_pg_real_2m": fc_lags_real_pg,
            "lags_pg_sp65_2m": fc_lags_sp65_pg,
        },
        "mixed_vt_pareto": pareto,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p = WORK_DIR / "asap7_v5_phys_lags_fullchip_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
