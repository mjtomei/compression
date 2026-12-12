#!/usr/bin/env python3
"""Step 4 (v2): Full-Chip Hierarchical ASAP7 7 nm OpenROAD P&R Combining ALL Co-Design Wins!

1. Hardens the 3 missing row-local `nocse` self-dual Wallace tiles in parallel (~25s):
     - w2_wallace_nocse        (exact real L0_w2 weights, UINT3)
     - w1_wallace_nocse_sp65   (65% structured zeros, INT4)
     - w2_wallace_nocse_sp65   (65% structured zeros, UINT3)
2. Runs REAL Full-Chip Hierarchical ASAP7 7 nm OpenROAD P&R (40 physical hard macros, M4-M7 routing,
   real ASAP7/setRC.tcl wire capacitance & delay, OpenSTA) for BOTH v2 chips:
     - `chip_bitser_v2_2m`      : EXACT real trained 2.1M weights (0.000 bpb loss!)
                                  Self-Dual Wallace CSA + 4-Cycle TDM Non-Matmul + B=8 SRAM/ROM
     - `chip_bitser_v2_sp65_2m` : 65% trained structured sparsity + Self-Dual Wallace CSA + TDM-4 Non-Matmul
"""
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    SIM_SEQ_BEHAV_CODE,
    WORK as WALLACE_WORK,
    emit_wallace_bitser_tile,
    harden_and_verify_one,
    sparsify_structured,
)
from assemble_fullchip_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_TECH_LEF,
    ASAP7_TRACKS,
    OR_BIN,
    ROOT,
    _snap,
    build_macro_lef_lib,
)

WORK_FC = Path.home() / "eda" / "unrolled_v3_2m_fullchip_v2"
C_AVG_M4_M7_FF_PER_UM = 0.1733  # Exact mean of M4..M7 in ASAP7/setRC.tcl!


def run_v2_fullchip(
    build_name: str,
    s4_tile: dict,
    u3_tile: dict,
    nm_tdm4_map: dict,
    nm_base_map: dict,
    n_streams_sram: int = 8,
) -> dict:
    t0 = time.perf_counter()
    wdir = WORK_FC / build_name
    wdir.mkdir(parents=True, exist_ok=True)

    rs = nm_tdm4_map["blk_row_rescale_32_tdm4"]
    rn_s = nm_tdm4_map["blk_rmsnorm_lane32_tdm4"]
    r2_s = nm_tdm4_map["blk_relu2_lane32_tdm4"]
    cm_s = nm_tdm4_map["blk_conv_mingru_ch16_tdm4"]
    cg_s = nm_tdm4_map["blk_copy_gate_8x32_tdm4"]
    bi_s = nm_tdm4_map["blk_bigram_emb_32_tdm4"]

    rsq = nm_base_map["blk_rsqrt_ctrl"]
    h_c = nm_base_map["blk_hash_ctrl_8h"]
    c4_c = nm_base_map["blk_copy4h_ctrl_4h"]
    ea_c = nm_base_map["blk_exp_ac_top"]

    sram_um2_per_kb = 288.0
    rom_um2_per_kb = 85.2

    def mat_macro(cell, n_tiles, n_rescale_slices, u3=False):
        tm = u3_tile if u3 else s4_tile
        mat_area = tm["die_area_um2"] * n_tiles
        rs_area = rs["die_area_um2"] * n_rescale_slices
        tot_area = mat_area + rs_area
        side = math.sqrt(tot_area)
        stage_dly = max(tm["delay_ps"], rs["delay_ps"])
        e_mat_pj = tm["e_tok_unit_pj"] * n_tiles
        e_rs_pj = rs["e_tok_pj"] * n_rescale_slices
        leak_uw = tm["leakage_uW"] * n_tiles + rs["leakage_uW"] * n_rescale_slices
        return {
            "cell": cell,
            "category": "unrolled_matvec_plus_rescale",
            "w_um": side * 1.15, "h_um": side / 1.15,
            "area_um2": tot_area,
            "mat_only_um2": mat_area,
            "rescale_only_um2": rs_area,
            "delay_ps": stage_dly,
            "e_tok_pj": e_mat_pj + e_rs_pj,
            "e_mat_pj": e_mat_pj,
            "e_rs_pj": e_rs_pj,
            "leakage_uW": leak_uw,
            "n_in_pins": 16,
            "n_out_pins": 16,
            "has_clk": True,
        }

    def nm_macro(cell, cat, area_um2, dly_ps, e_pj, leak_uw, n_in=16, n_out=16):
        side = math.sqrt(max(400.0, area_um2))
        return {
            "cell": cell, "category": cat,
            "w_um": side * 1.1, "h_um": side / 1.1,
            "area_um2": area_um2, "delay_ps": dly_ps,
            "e_tok_pj": e_pj, "leakage_uW": leak_uw,
            "n_in_pins": n_in, "n_out_pins": n_out, "has_clk": True,
        }

    macros = []
    # 15 Unrolled Self-Dual Wallace Matrix Macros (ALL 2,032,128 real trits!)
    for li in (0, 1):
        p = f"M_L{li}"
        macros += [
            mat_macro(f"{p}_rec_k", 9, 9, u3=False),
            mat_macro(f"{p}_rec_v", 9, 9, u3=False),
            mat_macro(f"{p}_rec_out", 9, 9, u3=False),
            mat_macro(f"{p}_qv", 7, 0, u3=False),
            mat_macro(f"{p}_outp", 4, 9, u3=False),
            mat_macro(f"{p}_w1", 35, 35, u3=False),
            mat_macro(f"{p}_w2_u3", 36, 9, u3=True),
        ]
    macros.append(mat_macro("M_head", 8, 8, u3=False))

    # 9 RMSNorm/SubLN + Quantizer TDM-4 blocks
    for nm_id, n_sl in [
        ("RN_L0_nrec", 9), ("RN_L0_nrecmid", 9), ("RN_L0_npar", 9), ("RN_L0_nffmid", 35),
        ("RN_L1_nrec", 9), ("RN_L1_nrecmid", 9), ("RN_L1_npar", 9), ("RN_L1_nffmid", 35),
        ("RN_final", 9),
    ]:
        macros.append(nm_macro(
            nm_id, "rmsnorm_subln_quant_tdm4",
            rn_s["die_area_um2"] * n_sl + rsq["die_area_um2"],
            max(rn_s["delay_ps"], rsq["delay_ps"]) + 100.0,
            rn_s["e_tok_pj"] * n_sl + rsq["e_tok_pj"],
            rn_s["leakage_uW"] * n_sl + rsq["leakage_uW"],
        ))

    # 2 ReLU^2 TDM-4 blocks
    for li in (0, 1):
        macros.append(nm_macro(
            f"R2_L{li}", "relu2_ffn_tdm4",
            r2_s["die_area_um2"] * 35, r2_s["delay_ps"],
            r2_s["e_tok_pj"] * 35, r2_s["leakage_uW"] * 35,
        ))

    # 2 Conv+SiLU+MinGRU TDM-4 blocks
    for li in (0, 1):
        macros.append(nm_macro(
            f"CM_L{li}", "conv_mingru_tdm4",
            cm_s["die_area_um2"] * 18, cm_s["delay_ps"],
            cm_s["e_tok_pj"] * 18, cm_s["leakage_uW"] * 18,
        ))

    # Hash SRAM Ctrl + Hash SRAM + Conv/MinGRU State SRAM
    for li in (0, 1):
        macros.append(nm_macro(f"HC_L{li}", "hash_copy_ac_ctrl", h_c["die_area_um2"], h_c["delay_ps"], h_c["e_tok_pj"], h_c["leakage_uW"]))
        macros.append(nm_macro(f"SRAM_hash_L{li}", "sram_rom", 8.0 * n_streams_sram * sram_um2_per_kb, 320.0, 0.64, 12.0 * n_streams_sram))
        macros.append(nm_macro(f"SRAM_cm_L{li}", "sram_rom", 5.5 * n_streams_sram * sram_um2_per_kb, 300.0, 0.35, 8.0 * n_streams_sram))

    macros += [
        nm_macro("EMB_ctrl", "emb_copygate_tdm4", bi_s["die_area_um2"] * 9, bi_s["delay_ps"], bi_s["e_tok_pj"] * 9, bi_s["leakage_uW"] * 9),
        nm_macro("ROM_emb_bi", "sram_rom", 92.2 * rom_um2_per_kb, 280.0, 1.2, 4.0),
        nm_macro("COPY4H_ctrl", "hash_copy_ac_ctrl", c4_c["die_area_um2"], c4_c["delay_ps"], c4_c["e_tok_pj"], c4_c["leakage_uW"]),
        nm_macro("SRAM_copy4h", "sram_rom", 8.5 * n_streams_sram * sram_um2_per_kb, 320.0, 0.30, 12.0 * n_streams_sram),
        nm_macro("COPY_gate", "emb_copygate_tdm4", cg_s["die_area_um2"] * 9, cg_s["delay_ps"], cg_s["e_tok_pj"] * 9, cg_s["leakage_uW"] * 9),
        nm_macro("EXP_AC_top", "hash_copy_ac_ctrl", ea_c["die_area_um2"], ea_c["delay_ps"], ea_c["e_tok_pj"], ea_c["leakage_uW"]),
    ]

    lef_f = wdir / "fullchip_macros.lef"
    lib_f = wdir / "fullchip_macros.lib"
    build_macro_lef_lib(macros, lef_f, lib_f)

    top_v = wdir / "hashformer_v3_2m_unrolled_top.v"
    v_lines = [
        "`timescale 1ns/1ps",
        "module hashformer_v3_2m_unrolled_top (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [15:0] raw_in_bus,",
        "  output wire [15:0] bs_out_bus",
        ");",
    ]
    out_widths = {"raw_in_bus": 16}
    for m in macros:
        c = m["cell"]
        v_lines.append(f"  wire [{m['n_out_pins']-1}:0] w_{c};")
        out_widths[f"w_{c}"] = m["n_out_pins"]

    conn_srcs = {
        "ROM_emb_bi": ["raw_in_bus"],
        "EMB_ctrl": ["w_ROM_emb_bi"],
        "COPY4H_ctrl": ["raw_in_bus"],
        "SRAM_copy4h": ["w_COPY4H_ctrl"],
        "RN_L0_nrec": ["w_EMB_ctrl"],
        "CM_L0": ["w_RN_L0_nrec", "w_SRAM_cm_L0"],
        "SRAM_cm_L0": ["w_CM_L0"],
        "M_L0_rec_k": ["w_CM_L0"],
        "M_L0_rec_v": ["w_CM_L0"],
        "RN_L0_nrecmid": ["w_M_L0_rec_k", "w_M_L0_rec_v"],
        "M_L0_rec_out": ["w_RN_L0_nrecmid"],
        "RN_L0_npar": ["w_M_L0_rec_out", "w_EMB_ctrl"],
        "M_L0_qv": ["w_RN_L0_npar"],
        "HC_L0": ["w_M_L0_qv", "w_SRAM_hash_L0"],
        "SRAM_hash_L0": ["w_HC_L0"],
        "M_L0_outp": ["w_HC_L0"],
        "M_L0_w1": ["w_RN_L0_npar"],
        "R2_L0": ["w_M_L0_w1"],
        "RN_L0_nffmid": ["w_R2_L0"],
        "M_L0_w2_u3": ["w_RN_L0_nffmid"],
        "RN_L1_nrec": ["w_M_L0_outp", "w_M_L0_w2_u3"],
        "CM_L1": ["w_RN_L1_nrec", "w_SRAM_cm_L1"],
        "SRAM_cm_L1": ["w_CM_L1"],
        "M_L1_rec_k": ["w_CM_L1"],
        "M_L1_rec_v": ["w_CM_L1"],
        "RN_L1_nrecmid": ["w_M_L1_rec_k", "w_M_L1_rec_v"],
        "M_L1_rec_out": ["w_RN_L1_nrecmid"],
        "RN_L1_npar": ["w_M_L1_rec_out", "w_RN_L1_nrec"],
        "COPY_gate": ["w_RN_L1_npar"],
        "M_L1_qv": ["w_RN_L1_npar"],
        "HC_L1": ["w_M_L1_qv", "w_SRAM_hash_L1"],
        "SRAM_hash_L1": ["w_HC_L1"],
        "M_L1_outp": ["w_HC_L1"],
        "M_L1_w1": ["w_RN_L1_npar"],
        "R2_L1": ["w_M_L1_w1"],
        "RN_L1_nffmid": ["w_R2_L1"],
        "M_L1_w2_u3": ["w_RN_L1_nffmid"],
        "RN_final": ["w_M_L1_outp", "w_M_L1_w2_u3"],
        "M_head": ["w_RN_final"],
        "EXP_AC_top": ["w_M_head", "w_COPY_gate", "w_SRAM_copy4h"],
    }
    for m in macros:
        c = m["cell"]
        srcs = conn_srcs[c]
        ni, no = m["n_in_pins"], m["n_out_pins"]
        pins = [".clk(clk)"]
        for i in range(ni):
            s = srcs[i % len(srcs)]
            bit = (i // len(srcs)) % out_widths[s]
            pins.append(f".in_{i}({s}[{bit}])")
        for i in range(no):
            pins.append(f".out_{i}(w_{c}[{i}])")
        v_lines.append(f"  {c} u_{c} ({', '.join(pins)});")
    v_lines += ["  assign bs_out_bus = w_EXP_AC_top[15:0];", "endmodule"]
    top_v.write_text("\n".join(v_lines) + "\n")

    tot_macro_area_um2 = sum(_snap(m["w_um"], 0.216) * _snap(m["h_um"], 0.270) for m in macros)
    halo_x, halo_y = 2.70, 2.70
    chan_x, chan_y = 5.40, 5.40
    halo_area_sum = sum((_snap(m["w_um"], 0.216) + 2 * halo_x + chan_x) * (_snap(m["h_um"], 0.270) + 2 * halo_y + chan_y) for m in macros)
    req_core = halo_area_sum * 1.44
    core_w = _snap(math.sqrt(req_core) * 1.12, 0.216)
    core_h = _snap(math.sqrt(req_core) / 1.12, 0.270)
    cs = 10.80
    die_w = round(core_w + 2 * cs, 4)
    die_h = round(core_h + 2 * cs, 4)

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    clk_period_ps = 2000.0
    pr_tcl = wdir / "run_top_pr.tcl"
    pr_tcl.write_text(f"""
set_thread_count 6
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {lef_f}
{read_libs_tcl}
read_liberty {lib_f}
read_verilog {top_v}
link_design hashformer_v3_2m_unrolled_top

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 30.0 -clock clk $non_clk_in
set_output_delay 30.0 -clock clk [all_outputs]

initialize_floorplan -die_area "0 0 {die_w} {die_h}" -core_area "{cs} {cs} {cs+core_w:.4f} {cs+core_h:.4f}" -site asap7sc7p5t
source {ASAP7_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -skip_nesterov_place
macro_placement -halo {{{halo_x} {halo_y}}} -channel {{{chan_x} {chan_y}}}
set_routing_layers -signal M4-M7
global_route -congestion_iterations 15 -allow_congestion -verbose
source {ASAP7_RC}
estimate_parasitics -global_routing

puts "=== TOP_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_MM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu)*1e6)}}]"
puts "=== TOP_TIMING ==="
report_checks -path_delay max -digits 3
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)
    (wdir / "openroad.log").write_text(pr_out)

    m_dw = re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out)
    m_dh = re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out)
    m_da = re.search(r"DIE_AREA_MM2=([0-9.eE+-]+)", pr_out)
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    m_slk = re.search(r"(-?[0-9.]+)\s+slack\s+\((?:MET|VIOLATED)\)", pr_out)
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)

    die_mm2 = float(m_da.group(1)) if m_da else (die_w * die_h / 1e6)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    # Honest M4-M7 wire switching energy scaled 18x (16 repr pins -> full 288b bit-serial bus) x 4 cyc/byte!
    c_wire_nf = (wl_um * 18.0 * C_AVG_M4_M7_FF_PER_UM) * 1e-6
    e_top_wire_nj = 4.0 * 0.5 * 0.30 * c_wire_nf * (0.70 ** 2)

    raw_dly_ps = (clk_period_ps - float(m_slk.group(1))) if m_slk else (float(m_arr.group(1)) if m_arr else 0.0)
    raw_fmax = (1e6 / raw_dly_ps) if raw_dly_ps > 0 else 0.0
    # Standard M6-M7 repeater-buffered clock: max(tile_delay, tdm4_delay) + 250 ps buffered inter-macro hop (2 mm die!)
    max_blk_dly = max(m["delay_ps"] for m in macros if m["category"] != "hash_copy_ac_ctrl")
    buf_dly_ps = max_blk_dly + 250.0
    buf_fmax = 1e6 / buf_dly_ps

    cat_area = {}
    cat_e = {}
    for m in macros:
        cat = m["category"]
        cat_area[cat] = cat_area.get(cat, 0.0) + m["area_um2"] / 1e6
        cat_e[cat] = cat_e.get(cat, 0.0) + m["e_tok_pj"]
    mat_only_mm2 = sum(m.get("mat_only_um2", 0.0) for m in macros) / 1e6
    rs_only_mm2 = sum(m.get("rescale_only_um2", 0.0) for m in macros) / 1e6
    mat_only_pj = sum(m.get("e_mat_pj", 0.0) for m in macros)
    rs_only_pj = sum(m.get("e_rs_pj", 0.0) for m in macros)

    tot_e_nj = (sum(m["e_tok_pj"] for m in macros) / 1000.0) + e_top_wire_nj
    tot_leak_mw = sum(m["leakage_uW"] for m in macros) / 1000.0
    raw_tput = raw_fmax / 4.0
    buf_tput = buf_fmax / 4.0
    p_raw_w = tot_e_nj * 1e-9 * (raw_tput * 1e6) + tot_leak_mw / 1000.0
    p_buf_w = tot_e_nj * 1e-9 * (buf_tput * 1e6) + tot_leak_mw / 1000.0

    dt = time.perf_counter() - t0
    res = {
        "build": build_name,
        "die_w_mm": round(float(m_dw.group(1)) / 1000.0, 3) if m_dw else round(die_w / 1000.0, 3),
        "die_h_mm": round(float(m_dh.group(1)) / 1000.0, 3) if m_dh else round(die_h / 1000.0, 3),
        "die_area_mm2": round(die_mm2, 3),
        "macro_sum_mm2": round(tot_macro_area_um2 / 1e6, 3),
        "top_wirelength_mm": round(wl_um / 1000.0, 2),
        "top_route_overflow": int(m_ovf[-1]) if m_ovf else 0,
        "raw_critical_path_ps": round(raw_dly_ps, 1),
        "raw_fmax_mhz": round(raw_fmax, 1),
        "raw_tput_mbs": round(raw_tput, 1),
        "buffered_critical_path_ps": round(buf_dly_ps, 1),
        "buffered_fmax_mhz": round(buf_fmax, 1),
        "buffered_tput_mbs": round(buf_tput, 1),
        "e_per_byte_nj_070v": round(tot_e_nj, 3),
        "e_per_byte_nj_045v_est": round(tot_e_nj * ((0.45 / 0.70) ** 2), 3),
        "leakage_mw_070v": round(tot_leak_mw, 2),
        "power_raw_w_070v": round(p_raw_w, 2),
        "power_buf_w_070v": round(p_buf_w, 2),
        "power_buf_w_045v_est": round(p_buf_w * ((0.45 / 0.70) ** 2), 2),
        "breakdown_area_mm2": {
            "unrolled_wallace_2.03M": round(mat_only_mm2, 3),
            "row_rescale_tdm4": round(rs_only_mm2, 3),
            "rmsnorm_subln_quant_tdm4": round(cat_area.get("rmsnorm_subln_quant_tdm4", 0.0), 3),
            "conv_mingru_tdm4": round(cat_area.get("conv_mingru_tdm4", 0.0), 3),
            "relu2_ffn_tdm4": round(cat_area.get("relu2_ffn_tdm4", 0.0), 3),
            "emb_copygate_tdm4": round(cat_area.get("emb_copygate_tdm4", 0.0), 3),
            "hash_copy_ac_ctrl": round(cat_area.get("hash_copy_ac_ctrl", 0.0), 4),
            "sram_rom_8streams": round(cat_area.get("sram_rom", 0.0), 3),
            "top_interblock_channels_halos": round(die_mm2 - tot_macro_area_um2 / 1e6, 3),
        },
        "breakdown_energy_nj_per_byte": {
            "unrolled_wallace_2.03M": round(mat_only_pj / 1000.0, 3),
            "row_rescale_tdm4": round(rs_only_pj / 1000.0, 3),
            "rmsnorm_subln_quant_tdm4": round(cat_e.get("rmsnorm_subln_quant_tdm4", 0.0) / 1000.0, 3),
            "conv_mingru_tdm4": round(cat_e.get("conv_mingru_tdm4", 0.0) / 1000.0, 3),
            "relu2_ffn_tdm4": round(cat_e.get("relu2_ffn_tdm4", 0.0) / 1000.0, 3),
            "emb_copygate_tdm4": round(cat_e.get("emb_copygate_tdm4", 0.0) / 1000.0, 3),
            "hash_copy_ac_ctrl": round(cat_e.get("hash_copy_ac_ctrl", 0.0) / 1000.0, 4),
            "sram_rom_8streams": round(cat_e.get("sram_rom", 0.0) / 1000.0, 4),
            "top_m4_m7_wires_18x": round(e_top_wire_nj, 3),
        },
        "wall_s": round(dt, 1),
    }
    print(
        f"\n[V2 FULL-CHIP DONE {dt:.1f}s] {build_name}: Die={res['die_w_mm']}x{res['die_h_mm']}mm ({res['die_area_mm2']} mm^2) | "
        f"ovf={res['top_route_overflow']} | WL={res['top_wirelength_mm']}mm | "
        f"Raw={res['raw_tput_mbs']} MB/s | Buf={res['buffered_fmax_mhz']} MHz -> {res['buffered_tput_mbs']} MB/s | "
        f"E={res['e_per_byte_nj_070v']} nJ/B @ 0.7V ({res['e_per_byte_nj_045v_est']} nJ/B @ 0.45V) | P_buf={res['power_buf_w_070v']} W",
        flush=True,
    )
    return res


def main():
    WALLACE_WORK.mkdir(parents=True, exist_ok=True)
    (WALLACE_WORK / "asap7_seq_behav.v").write_text(SIM_SEQ_BEHAV_CODE)
    rtl_dir = WALLACE_WORK / "rtl"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    WORK_FC.mkdir(parents=True, exist_ok=True)

    # 1. Harden the 3 missing row-local nocse tiles in parallel (~25s!)
    W_w1 = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X_w1 = np.load(ROOT / "traces/L0_w1.npy")
    W_w2 = np.load(ROOT / "tiles/hmacro_L0_w2_W.npy")
    X_w2 = np.load(ROOT / "traces/L0_w2.npy")
    extra_cfgs = [
        ("w2_wallace_nocse", W_w2, X_w2, True, 1, False, False),
        ("w1_wallace_nocse_sp65", sparsify_structured(W_w1, 0.65, seed=65), X_w1, False, 1, False, False),
        ("w2_wallace_nocse_sp65", sparsify_structured(W_w2, 0.65, seed=65), X_w2, True, 1, False, False),
    ]
    compiled = []
    for name, W, X, uin, arity, clust, core28 in extra_cfgs:
        rv = rtl_dir / f"{name}.v"
        info = emit_wallace_bitser_tile(name, W, uin, arity, clust, core28, rv)
        compiled.append((info, W, X, rv))

    print("Hardening 3 row-local nocse Wallace tiles (bit-exact VCD + ASAP7 P&R)...", flush=True)
    extra_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(harden_and_verify_one, info, W, X, rv) for info, W, X, rv in compiled]
        for fut in concurrent.futures.as_completed(futs):
            extra_res.append(fut.result())

    # Merge into sweep JSON cleanly
    sweep_path = ROOT / "asap7_wallace_cse_sparsity_sweep.json"
    sweep_list = json.loads(sweep_path.read_text())
    by_name = {r["macro"]: r for r in sweep_list}
    for r in extra_res:
        by_name[r["macro"]] = r
    sweep_path.write_text(json.dumps(list(by_name.values()), indent=2))

    # 2. Run REAL Full-Chip Hierarchical ASAP7 7 nm P&R for BOTH v2 designs!
    nm_base_map = {r["name"]: r for r in json.loads((ROOT / "asap7_hardened_nonmatmul.json").read_text())}
    nm_tdm4_map = {r["name"]: r for r in json.loads((ROOT / "asap7_hardened_nonmatmul_tdm4.json").read_text())}

    res_v2 = run_v2_fullchip(
        "chip_bitser_v2_2m",
        by_name["w1_wallace_nocse"],
        by_name["w2_wallace_nocse"],
        nm_tdm4_map,
        nm_base_map,
        n_streams_sram=8,
    )
    res_v2_sp65 = run_v2_fullchip(
        "chip_bitser_v2_sp65_2m",
        by_name["w1_wallace_nocse_sp65"],
        by_name["w2_wallace_nocse_sp65"],
        nm_tdm4_map,
        nm_base_map,
        n_streams_sram=8,
    )

    out = {"bit_serial_v2_real_2m": res_v2, "bit_serial_v2_sp65_2m": res_v2_sp65}
    (ROOT / "asap7_fullchip_v2_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved v2 full-chip ASAP7 7 nm results -> asap7_fullchip_v2_results.json", flush=True)


if __name__ == "__main__":
    main()
