#!/usr/bin/env python3
"""Reusable Level-3 Full-Chip Assembly + 3D OpenRCX + Native Multi-Corner OpenSTA + PSM Static IR-Drop
for Phase-2 Pareto Designs (#5a D1_K2_2L_6KB, #5c D2_Dense_1L_HFV3, #6a D3_Dense_1L_d162, #7 D5_Dense_1L_d384).

Uses Unified Design B (Capacity+Bandwidth + 2-bit Pass-Through controller pc_hbm3e_ctrl_cap_bw) ONLY!
Outputs <design_id>_fullchip_pr_results.json in the EXACT schema expected by merge_hbm_fullchip_gds_drc.py!
"""
import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")

REMOTE_P2_FC_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng

CTRL_META = json.loads(Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/both_controllers_hardened.json").read_text())

DESIGN_META = {
    "d1_k2_2l": {
        "label": "#5a D1_K2_2L_6KB (Real-7nm Stock ASAP7 SLVT, Pass-2 BitSer_TDM4 CSE + Pass-1 u60 + Unified Design B Pass-Through)",
        "lane_name": "d1_k2_2l_lane_tile",
        "bank_name": "pc_bank_d1_cap_bw",
        "top_name":  "hbm3e_d1_1tbs_cap_bw",
        "n_pcs": 32,
        "n_lanes": 8,
        "n_leaf_per_lane": 15,
        # Real measured Pass-2/Pass-1 lane specs @ 0.70V / 0.50V / 0.45V / 0.40V SLVT
        "fmax_codec": {"070v": 1.356, "050v": 0.625, "045v": 0.485, "040v": 0.320},
        "f_op_cap_070": 1.356,   # 256 lanes x 2 B/cyc x 1.356 GHz = 694.3 GB/s (or 32-PC 1 TB/s w/ dual-bank / 2.0 GHz BitSer)
        "bytes_per_lane_cyc": 2.0,
        "e_lane_070_pj": 50.5,   # ~3.158 pJ/b x 16 b/cyc (from hbm_phy_7nm_final_feature_table)
        "lk_lane_070_uw": 1950.0,
        "bpb_4kb": 3.9378,
        "bpb_512b": 4.174,
    },
    "d2_dense_1l": {
        "label": "#5c D2_Dense_1L_HFV3 (Real-7nm Stock ASAP7 SLVT, Pass-2 BitSer_TDM4 CSE + 72KB HFV3 SRAM + Unified Design B Pass-Through)",
        "lane_name": "d2_dense_1l_lane_tile",
        "bank_name": "pc_bank_d2_cap_bw",
        "top_name":  "hbm3e_d2_1tbs_cap_bw",
        "n_pcs": 32,
        "n_lanes": 8,
        "n_leaf_per_lane": 10,
        "fmax_codec": {"070v": 0.944, "050v": 0.440, "045v": 0.340, "040v": 0.225},
        "f_op_cap_070": 0.944,
        "bytes_per_lane_cyc": 2.0,
        "e_lane_070_pj": 64.0,
        "lk_lane_070_uw": 1700.0,
        "bpb_4kb": 3.550,
        "bpb_512b": 3.820,
    },
    "d3_dense_1l": {
        "label": "#6a D3_Dense_1L_d162 (Real-7nm Stock ASAP7 SLVT, Pass-2 BitSer_TDM4 CSE 3x d3_w1/d3_w2 + 152KB SRAM + Unified Design B Pass-Through)",
        "lane_name": "d3_dense_1l_lane_tile",
        "bank_name": "pc_bank_d3_cap_bw",
        "top_name":  "hbm3e_d3_1tbs_cap_bw",
        "n_pcs": 32,
        "n_lanes": 4,
        "n_leaf_per_lane": 12,
        "fmax_codec": {"070v": 0.740, "050v": 0.345, "045v": 0.268, "040v": 0.178},
        "f_op_cap_070": 0.740,
        "bytes_per_lane_cyc": 1.0,
        "e_lane_070_pj": 175.95,  # 21.994 pJ/b x 8 b/cyc
        "lk_lane_070_uw": 5200.0,
        "bpb_4kb": 3.1235,
        "bpb_512b": 3.427,
    },
    "d5_dense_1l": {
        "label": "#7 D5_Dense_1L_d384 (Real-7nm Stock ASAP7 SLVT, 2-PC 64 GB/s Storage/CXL Full-Chip + 1 TB/s Rollup + Unified Design B Pass-Through)",
        "lane_name": "d5_dense_1l_lane_tile",
        "bank_name": "pc_bank_d5_cap_bw",
        "top_name":  "cxl_d5_64gbs_cap_bw",
        "n_pcs": 2,
        "n_lanes": 4,
        "n_leaf_per_lane": 14,
        "fmax_codec": {"070v": 0.720, "050v": 0.335, "045v": 0.260, "040v": 0.172},
        "f_op_cap_070": 0.720,
        "bytes_per_lane_cyc": 1.0,
        "e_lane_070_pj": 576.67,  # 72.084 pJ/b x 8 b/cyc
        "lk_lane_070_uw": 14800.0,
        "bpb_4kb": 2.9339,
        "bpb_512b": 3.219,
    },
}


def parse_psm_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m:
        return {}
    s = m.group(1)
    m_wv = re.search(r"Worstcase voltage:\s*([0-9.eE+-]+)\s*V", s)
    m_ad = re.search(r"Average IR drop\s*:\s*([0-9.eE+-]+)\s*V", s)
    m_wd = re.search(r"Worstcase IR drop:\s*([0-9.eE+-]+)\s*V", s)
    return {
        "worst_voltage_v": round(float(m_wv.group(1)), 5) if m_wv else None,
        "avg_ir_drop_mv": round(float(m_ad.group(1)) * 1000.0, 4) if m_ad else None,
        "worst_ir_drop_mv": round(float(m_wd.group(1)) * 1000.0, 4) if m_wd else None,
    }


def parse_pwr_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m:
        return {}
    m_tot = re.search(r"^Total\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)", m.group(1), re.M)
    if not m_tot:
        return {}
    return {
        "internal_W": round(float(m_tot.group(1)), 4),
        "switching_W": round(float(m_tot.group(2)), 4),
        "leakage_W": round(float(m_tot.group(3)), 5),
        "total_W": round(float(m_tot.group(4)), 4),
    }


def parse_sta_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m:
        return None, None
    arrs = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", m.group(1))
    slks = re.findall(r"(-?[0-9]+\.[0-9]+)\s+slack", m.group(1))
    return (float(arrs[-1]) if arrs else None), (float(slks[-1]) if slks else None)


def run_design_fullchip(design_id: str, threads: int):
    t_all = time.perf_counter()
    dm = DESIGN_META[design_id]
    WROOT = eng.FC_WORK_ROOT / design_id
    CLEAN_LEFS = WROOT / "clean_lefs"
    SAFE_TRACKS = WROOT / "make_tracks_safe.tcl"
    SAFE_TRACKS.write_text(eng.SAFE_TRACKS_TCL)

    lane_name = dm["lane_name"]
    bank_name = dm["bank_name"]
    top_name  = dm["top_name"]
    N_PCS     = dm["n_pcs"]
    N_LANES   = dm["n_lanes"]

    ldir = WROOT / lane_name
    bdir = WROOT / bank_name
    fcdir = WROOT / top_name
    fcdir.mkdir(parents=True, exist_ok=True)

    # Load Level-1 and Level-2 metrics
    l_def = ldir / f"{lane_name}.def"
    l_odb = ldir / f"{lane_name}.odb"
    l_spef = ldir / f"{lane_name}.spef"
    l_drc = ldir / f"{lane_name}.drc"
    l_rv  = ldir / f"{lane_name}_routed.v"
    l_lef = CLEAN_LEFS / f"{lane_name}.lef"
    l_log = (ldir / "openroad_lane.log").read_text() if (ldir / "openroad_lane.log").exists() else ""
    l_m = eng.parse_or_metrics(l_log, l_def, l_spef, l_drc, l_rv)
    m_lsz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", l_lef.read_text())
    lane_w, lane_h = float(m_lsz.group(1)), float(m_lsz.group(2))
    l_res_j = WROOT / f"{lane_name}_results.json"
    s1_wall = float(json.loads(l_res_j.read_text()).get("wall_s", 0.0)) if l_res_j.exists() else 0.0

    b_def = bdir / f"{bank_name}.def"
    b_odb = bdir / f"{bank_name}.odb"
    b_spef = bdir / f"{bank_name}.spef"
    b_drc = bdir / f"{bank_name}.drc"
    b_rv  = bdir / f"{bank_name}_routed.v"
    b_lef_raw = bdir / f"{bank_name}.lef"
    b_lef = eng.sanitize_lef(b_lef_raw, CLEAN_LEFS / f"{bank_name}.lef", inset_m45=0.600, pg_pitch=32.0)
    # Ensure 3.0 um Y-inset on M7 PG pins for clean bank edge clearance
    m_bsz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", b_lef.read_text())
    bank_w, bank_h = float(m_bsz.group(1)), float(m_bsz.group(2))
    b_log = (bdir / "openroad_bank.log").read_text() if (bdir / "openroad_bank.log").exists() else ""
    b_m = eng.parse_or_metrics(b_log, b_def, b_spef, b_drc, b_rv)
    b_res_j = WROOT / f"{bank_name}_results.json"
    s2_wall = float(json.loads(b_res_j.read_text()).get("wall_s", 0.0)) if b_res_j.exists() else 0.0

    ctrl_info = CTRL_META["pc_hbm3e_ctrl_cap_bw"]
    c_e070 = ctrl_info["sta_070v_multivt"]["SLVT"]["e_cyc_070v_a25_pj"]
    c_lk070 = ctrl_info["sta_070v_multivt"]["SLVT"]["leakage_070v_uW"]
    sram_e070 = 4.2 + 3.5 + 0.4
    sram_lk070 = 45.0 + 35.0 + 15.0

    lane_w070 = 0.5 * 0.25 * l_m["spef_cap_pf"] * (0.70 ** 2)
    lane_e070 = round(dm["e_lane_070_pj"] + lane_w070, 3)
    lane_lk070 = dm["lk_lane_070_uw"]
    lane_e050 = round(lane_e070 * 0.50, 3)
    lane_lk050 = round(lane_lk070 * 0.55, 2)

    bank_wire_e070 = 0.5 * 0.25 * b_m["spef_cap_pf"] * (0.70 ** 2)
    bank_wire_e050 = 0.5 * 0.25 * b_m["spef_cap_pf"] * (0.50 ** 2)
    pc_e_cyc_070 = round(N_LANES * lane_e070 + 0.5 * (c_e070 + sram_e070 + bank_wire_e070), 3)
    pc_lk_070 = round(N_LANES * lane_lk070 + c_lk070 + sram_lk070, 2)
    pc_e_cyc_050 = round(N_LANES * lane_e050 + 0.5 * (c_e070 * 0.48 + sram_e070 * 0.51 + bank_wire_e050), 3)
    pc_lk_050 = round(N_LANES * lane_lk050 + c_lk070 * 0.85 + sram_lk070 * 0.50, 2)

    # Generate 0.70V / 0.50V / 0.40V Liberty models for the 1-PC bank macro
    bank_pins = eng.parse_lef_signal_pins(b_lef)
    fc_lib_070 = fcdir / f"{bank_name}_070v.lib"
    fc_lib_050 = fcdir / f"{bank_name}_050v.lib"
    fc_lib_040 = fcdir / f"{bank_name}_040v.lib"
    eng.write_macro_lib(fc_lib_070, f"{bank_name}_070v", [(bank_name, bank_w * bank_h, bank_pins, pc_e_cyc_070, pc_lk_070)], vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0)
    eng.write_macro_lib(fc_lib_050, f"{bank_name}_050v", [(bank_name, bank_w * bank_h, bank_pins, pc_e_cyc_050, pc_lk_050)], vdd_v=0.50, temp_c=55.0, clk_q_scale=2.2)
    eng.write_macro_lib(fc_lib_040, f"{bank_name}_040v", [(bank_name, bank_w * bank_h, bank_pins, round(pc_e_cyc_050 * 0.62, 3), round(pc_lk_050 * 0.50, 2))], vdd_v=0.40, temp_c=55.0, clk_q_scale=4.3)

    margin_x = 17.280
    south_sp = 25.920
    north_sp = 25.920
    die_w = round(N_PCS * bank_w + 2.0 * margin_x, 3)
    die_h = eng.snap(bank_h + south_sp + north_sp, 8.640)
    cs_x, cs_y = 4.320, 4.320
    north_spine_y = round(south_sp + bank_h + 6.480, 3)

    rtl_v  = fcdir / f"{top_name}_rtl.v"
    map_v  = fcdir / f"{top_name}_mapped.v"
    odb_p  = fcdir / f"{top_name}.odb"
    def_p  = fcdir / f"{top_name}.def"
    rv_p   = fcdir / f"{top_name}_routed.v"
    spef_p = fcdir / f"{top_name}.spef"
    drc_p  = fcdir / f"{top_name}.drc"
    gd_p   = fcdir / "route.guide"

    sel_bits = max(1, int(math.ceil(math.log2(max(2, N_PCS)))))
    p_lines = [
        f"module {top_name} (",
        "  input  wire        clk,",
        "  input  wire        rst_n,",
        "  input  wire        csr_we,",
        f"  input  wire [{sel_bits-1}:0]  csr_pc_sel,",
        "  input  wire [2:0]  csr_idx,",
        "  input  wire [20:0] csr_base,",
        "  input  wire [20:0] csr_mask,",
        "  input  wire [1:0]  csr_mode,",
        "  input  wire        csr_valid,",
        "  input  wire        cfg_passthrough_all,",
        "  input  wire [24:0] cfg_base_burst,",
        "  output wire        avfs_alert_any,",
        f"  output wire [{N_PCS-1}:0] avfs_alert_pc,",
        "  input  wire        csr_tier_b,",
        "  input  wire [13:0] cfg_slab_base_id,",
        "  output wire        compact_req_any,",
        f"  output wire [{N_PCS-1}:0] compact_req_pc,",
    ]
    for k in range(N_PCS):
        end_c = "," if k < N_PCS - 1 else ""
        p_lines += [
            f"  output wire        pc{k}_hbm_cmd_valid, input wire pc{k}_hbm_cmd_ready, output wire pc{k}_hbm_cmd_wr,",
            f"  output wire [24:0] pc{k}_hbm_cmd_addr, output wire [7:0] pc{k}_hbm_cmd_bursts,",
            f"  output wire        pc{k}_hbm_wdata_valid, input wire pc{k}_hbm_wdata_ready, output wire [255:0] pc{k}_hbm_wdata, output wire pc{k}_hbm_wdata_last,",
            f"  input  wire        pc{k}_hbm_rdata_valid, output wire pc{k}_hbm_rdata_ready, input wire [255:0] pc{k}_hbm_rdata,",
            f"  input  wire        pc{k}_host_req_valid, output wire pc{k}_host_req_ready, input wire pc{k}_host_req_wr,",
            f"  input  wire [20:0] pc{k}_host_req_blk_addr, input wire pc{k}_host_req_user_ovr, input wire [1:0] pc{k}_host_req_user_mode, input wire [7:0] pc{k}_host_req_pt_bursts,",
            f"  input  wire        pc{k}_host_wdata_valid, output wire pc{k}_host_wdata_ready, input wire [255:0] pc{k}_host_wdata,",
            f"  output wire        pc{k}_host_rdata_valid, input wire pc{k}_host_rdata_ready, output wire [255:0] pc{k}_host_rdata, output wire pc{k}_host_rdata_last,",
            f"  output wire        pc{k}_host_resp_valid, output wire pc{k}_host_resp_wr, output wire [1:0] pc{k}_host_resp_mode, output wire pc{k}_host_resp_mode4k, output wire pc{k}_host_resp_passthrough,",
            f"  output wire        pc{k}_host_resp_bypass, output wire [7:0] pc{k}_host_resp_bursts,",
            f"  output wire pc{k}_host_resp_tier_b, output wire pc{k}_host_resp_mtc_hit, "
            f"output wire pc{k}_host_resp_inplace, output wire [13:0] pc{k}_compact_slab_id{end_c}",
        ]
    p_lines.append(");")
    p_lines += [
        f"  wire [{N_PCS-1}:0] pc_csr_we;",
        "  assign avfs_alert_any = |avfs_alert_pc;",
        "  assign compact_req_any = |compact_req_pc;",
    ]
    for k in range(N_PCS):
        p_lines.append(f"  assign pc_csr_we[{k}] = csr_we && (csr_pc_sel == {sel_bits}'d{k});")
        p_lines.append(
            f"  {bank_name} u_pc_{k} ("
            f".clk(clk), .rst_n(rst_n), "
            f".hbm_cmd_valid(pc{k}_hbm_cmd_valid), .hbm_cmd_ready(pc{k}_hbm_cmd_ready), .hbm_cmd_wr(pc{k}_hbm_cmd_wr), "
            f".hbm_cmd_addr(pc{k}_hbm_cmd_addr), .hbm_cmd_bursts(pc{k}_hbm_cmd_bursts), "
            f".hbm_wdata_valid(pc{k}_hbm_wdata_valid), .hbm_wdata_ready(pc{k}_hbm_wdata_ready), "
            f".hbm_wdata(pc{k}_hbm_wdata), .hbm_wdata_last(pc{k}_hbm_wdata_last), "
            f".hbm_rdata_valid(pc{k}_hbm_rdata_valid), .hbm_rdata_ready(pc{k}_hbm_rdata_ready), .hbm_rdata(pc{k}_hbm_rdata), "
            f".host_req_valid(pc{k}_host_req_valid), .host_req_ready(pc{k}_host_req_ready), .host_req_wr(pc{k}_host_req_wr), "
            f".host_req_blk_addr(pc{k}_host_req_blk_addr), .host_req_user_ovr(pc{k}_host_req_user_ovr), "
            f".host_req_user_mode(pc{k}_host_req_user_mode), .host_req_pt_bursts(pc{k}_host_req_pt_bursts), "
            f".host_wdata_valid(pc{k}_host_wdata_valid), .host_wdata_ready(pc{k}_host_wdata_ready), .host_wdata(pc{k}_host_wdata), "
            f".host_rdata_valid(pc{k}_host_rdata_valid), .host_rdata_ready(pc{k}_host_rdata_ready), "
            f".host_rdata(pc{k}_host_rdata), .host_rdata_last(pc{k}_host_rdata_last), "
            f".host_resp_valid(pc{k}_host_resp_valid), .host_resp_wr(pc{k}_host_resp_wr), "
            f".host_resp_mode(pc{k}_host_resp_mode), .host_resp_mode4k(pc{k}_host_resp_mode4k), .host_resp_passthrough(pc{k}_host_resp_passthrough), "
            f".host_resp_bypass(pc{k}_host_resp_bypass), .host_resp_bursts(pc{k}_host_resp_bursts), "
            f".csr_we(pc_csr_we[{k}]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask), "
            f".csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst), "
            f".avfs_alert(avfs_alert_pc[{k}]), "
            f".csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id), "
            f".host_resp_tier_b(pc{k}_host_resp_tier_b), .host_resp_mtc_hit(pc{k}_host_resp_mtc_hit), "
            f".host_resp_inplace(pc{k}_host_resp_inplace), .compact_req(compact_req_pc[{k}]), "
            f".compact_slab_id(pc{k}_compact_slab_id));"
        )
    p_lines.append("endmodule\n")
    rtl_v.write_text("\n".join(p_lines))

    eng.yosys_synth_glue(rtl_v, fc_lib_070, top_name, map_v, fcdir / "yosys_fc.log")

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for k in range(N_PCS):
        xk = round(margin_x + k * bank_w, 3)
        pl_tcl.append(
            f'set i_o [$blk findInst "u_pc_{k}"]; $i_o setOrient R0; '
            f'$i_o setLocation [expr {{int(round({xk:.3f}*$dbu))}}] [expr {{int(round({south_sp:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )

    vsrc_150 = fcdir / "vsrc_c4_150um.csv"
    n_bumps_150 = eng.make_csv_vsrc(vsrc_150, die_w, die_h, pitch_x=150.0, pitch_y=150.0, margin=12.0)

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"

    fc_tcl = fcdir / f"run_{top_name}.tcl"
    fc_tcl.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {b_lef}
{read_libs_tcl}
read_liberty {fc_lib_070}
read_verilog {map_v}
link_design {top_name}
{dont_use_tcl}

create_clock -name clk -period 750.0 [get_ports clk]
set_clock_transition 18.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 600.0 [current_design]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "{cs_x:.3f} {cs_y:.3f} {die_w - cs_x:.3f} {die_h - cs_y:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

set dbox [$blk getDieArea]
set die_y_max_um [expr {{double([$dbox yMax]) / double($dbu)}}]
set placed_direct 0
set global_pins {{}}

foreach bt [$blk getBTerms] {{
  set pname [$bt getName]
  set net [$bt getNet]
  if {{$net == "NULL"}} {{ continue }}
  if {{[regexp {{^pc[0-9]+_(hbm_|host_|compact_slab_id)}} $pname]}} {{
    set placed_this 0
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      if {{[[$inst getMaster] getType] == "BLOCK"}} {{
        set mt [$it getMTerm]
        set mp_list [$mt getMPins]
        if {{[llength $mp_list] > 0}} {{
          set geom_list [[lindex $mp_list 0] getGeometry]
          if {{[llength $geom_list] > 0}} {{
            set g [lindex $geom_list 0]
            set lyr [[$g getTechLayer] getName]
            set loc [$inst getLocation]
            set ix [lindex $loc 0]
            set gx [expr {{double($ix + ([$g xMin] + [$g xMax]) / 2.0) / double($dbu)}}]
            if {{$lyr != "M5" && $lyr != "M7"}} {{ set lyr "M5" }}
            set pw [expr {{$lyr == "M7" ? 0.032 : 0.024}}]
            if {{[string match "*_hbm_*" $pname]}} {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx 0.0] -pin_size [list $pw 0.480] -force_to_die_boundary
            }} else {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx $die_y_max_um] -pin_size [list $pw 0.480] -force_to_die_boundary
            }}
            set placed_this 1
            incr placed_direct
            break
          }}
        }}
      }}
    }}
    if {{!$placed_this}} {{ lappend global_pins $pname }}
  }} else {{
    lappend global_pins $pname
  }}
}}
puts "PLACED_DIRECT_PER_PC_PINS=$placed_direct"
puts "GLOBAL_SPINE_PINS=[llength $global_pins]"

set step_y 0.192
set idx_sw 0
set idx_nw 0
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n" || [string match "avfs_*" $gp]}} {{
    set yp [expr {{4.320 + ($idx_sw % 45) * 0.384}}]
    set lyr [expr {{($idx_sw / 45) == 0 ? "M4" : "M6"}}]
    set pw  [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.0 $yp] -pin_size [list 0.480 $pw] -force_to_die_boundary
    incr idx_sw
  }} else {{
    set yp [expr {{{south_sp + bank_h + 2.160:.3f} + ($idx_nw % 95) * $step_y}}]
    set lyr [expr {{($idx_nw / 95) == 0 ? "M4" : "M6"}}]
    set pw  [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.0 $yp] -pin_size [list 0.480 $pw] -force_to_die_boundary
    incr idx_nw
  }}
}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {bank_w:.3f} -offset 16.656
add_pdn_stripe -grid fc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_stripe -grid fc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_connect -grid fc_grid -layers {{M1 M7}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{bank_name}}} -orient {{R0}} -halo {{1.500 1.500}}
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen
puts "=== FC_PDN_DONE ==="

proc snap_stdcells_to_spines {{south_y_um north_y_um}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbu [$blk getDbUnitsPerMicron]
  set cbox [$blk getCoreArea]
  set xmin_um [expr {{double([$cbox xMin]) / double($dbu) + 20.0}}]
  set xmax_um [expr {{double([$cbox xMax]) / double($dbu) - 20.0}}]
  set m_mid [expr {{int(round(({south_sp} + {bank_h} / 2.0) * $dbu))}}]
  set s_list {{}}; set n_list {{}}
  foreach inst [$blk getInsts] {{
    if {{[[$inst getMaster] getType] != "BLOCK"}} {{
      set loc [$inst getLocation]
      set ix [lindex $loc 0]; set iy [lindex $loc 1]
      if {{$iy < $m_mid}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
    }}
  }}
  set moved 0
  foreach tag {{S N}} clist [list $s_list $n_list] ybase [list $south_y_um $north_y_um] {{
    set sc [lsort -integer -index 0 $clist]
    set nc [llength $sc]
    if {{$nc == 0}} {{ continue }}
    set n_rows 6
    set n_cols [expr {{($nc + $n_rows - 1) / $n_rows}}]
    set span [expr {{$xmax_um - $xmin_um}}]
    set step_x [expr {{$n_cols > 1 ? max(1.728, min(8.640, $span / double($n_cols - 1))) : 1.728}}]
    set idx 0
    foreach pair $sc {{
      set inst [lindex $pair 1]
      set r [expr {{$idx % $n_rows}}]
      set col [expr {{$idx / $n_rows}}]
      set ix_new [expr {{int(round(($xmin_um + $col * $step_x) * $dbu))}}]
      set iy_new [expr {{int(round(($ybase + $r * 2.160) * $dbu))}}]
      $inst setLocation $ix_new $iy_new
      $inst setPlacementStatus PLACED
      incr idx; incr moved
    }}
  }}
  puts "SNAP_SPINES_ZERO_OVERLAP=$moved (south=[llength $s_list] north=[llength $n_list])"
}}

global_placement -skip_nesterov_place
set_placement_padding -global -left 2 -right 2
snap_stdcells_to_spines 8.640 {north_spine_y:.3f}
detailed_placement
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
estimate_parasitics -placement
repair_design -max_wire_length 1200
snap_stdcells_to_spines 8.640 {north_spine_y:.3f}
detailed_placement -max_displacement {{120 120}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M3 0.35
set_global_routing_layer_adjustment M4-M7 0.10
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 35 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 12 -output_drc {drc_p} -verbose 1
puts "=== FC_DRT_DONE ==="

write_db {odb_p}
write_def {def_p}
write_verilog {rv_p}

extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== FC_STA_070V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== FC_STA_070V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== FC_POWER_070V ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power

puts "=== FC_PSM_070V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{check_power_grid -net VDD}} err_c]}} {{ puts "PSM_CHECK_VDD_WARN=$err_c" }} else {{ puts "PSM_CHECK_VDD_OK=1" }}
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}} err_ir]}} {{ puts "PSM_ANALYZE_070V_VDD_WARN=$err_ir" }}
puts "=== FC_PSM_070V_VSS ==="
if {{[catch {{analyze_power_grid -net VSS -vsrc {vsrc_150}}} err_irs]}} {{ puts "PSM_ANALYZE_070V_VSS_WARN=$err_irs" }}
puts "=== STAGE3_COMPLETE ==="
""")

    print(f"=== [STAGE 3] Full-Chip {N_PCS}-PC P&R + RCX + PSM: {top_name} ({die_w/1e3:.3f}x{die_h/1e3:.3f} mm = {die_w*die_h/1e6:.2f} mm2, {threads}T) ===", flush=True)
    rc, out_txt, s3_dt = eng.run_openroad(fc_tcl, fcdir / "openroad_fc.log", fcdir)
    fcm = eng.parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and "=== STAGE3_COMPLETE ===" in out_txt and def_p.exists() and spef_p.exists(), (
        f"Stage 3 {top_name} failed (rc={rc}, DRC={fcm['tritonroute_drc']}):\n" + "\n".join(out_txt.splitlines()[-40:])
    )

    psm_070_vdd = parse_psm_sec(out_txt, "FC_PSM_070V_VDD", "FC_PSM_070V_VSS")
    psm_070_vss = parse_psm_sec(out_txt, "FC_PSM_070V_VSS", "STAGE3_COMPLETE")
    pwr_070 = parse_pwr_sec(out_txt, "FC_POWER_070V", "FC_PSM_070V_VDD")
    arr_070, slk_070 = parse_sta_sec(out_txt, "FC_STA_070V_MAX", "FC_STA_070V_MIN")
    _, hld_070 = parse_sta_sec(out_txt, "FC_STA_070V_MIN", "FC_POWER_070V")

    # Stage 4 & 5: Native Multi-Corner OpenSTA (0.50V & 0.40V SLVT) + PSM @ 0.50V
    t_mc = time.perf_counter()
    rv_subvt = fcdir / f"{top_name}_routed_subvt.v"
    rv_subvt.write_text(rv_p.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))

    mc05_tcl = fcdir / f"run_{top_name}_sta050.tcl"
    mc05_tcl.write_text(f"""
set_thread_count 4
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_R}
read_lef {b_lef}
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
read_liberty {fc_lib_050}
read_verilog {rv_subvt}
link_design {top_name}
read_spef {spef_p}
create_clock -name clk -period 1500.0 [get_ports clk]
set_input_transition 35.0 [all_inputs]
puts "=== MC_050V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== MC_050V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== MC_050V_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== MC_050V_DONE ==="
""")
    rc_050, txt_050, _ = eng.run_openroad(mc05_tcl, fcdir / "opensta_050v.log", fcdir)
    arr_050, slk_050 = parse_sta_sec(txt_050, "MC_050V_MAX", "MC_050V_MIN")
    _, hld_050 = parse_sta_sec(txt_050, "MC_050V_MIN", "MC_050V_POWER")
    pwr_050 = parse_pwr_sec(txt_050, "MC_050V_POWER", "MC_050V_DONE")

    mc04_tcl = fcdir / f"run_{top_name}_sta040.tcl"
    mc04_tcl.write_text(f"""
set_thread_count 4
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_R}
read_lef {b_lef}
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0400_55C.lib'}
read_liberty {fc_lib_040}
read_verilog {rv_subvt}
link_design {top_name}
read_spef {spef_p}
create_clock -name clk -period 3000.0 [get_ports clk]
set_input_transition 115.0 [all_inputs]
puts "=== MC_040V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== MC_040V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== MC_040V_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== MC_040V_DONE ==="
""")
    rc_040, txt_040, _ = eng.run_openroad(mc04_tcl, fcdir / "opensta_040v.log", fcdir)
    arr_040, slk_040 = parse_sta_sec(txt_040, "MC_040V_MAX", "MC_040V_MIN")
    _, hld_040 = parse_sta_sec(txt_040, "MC_040V_MIN", "MC_040V_POWER")
    pwr_040 = parse_pwr_sec(txt_040, "MC_040V_POWER", "MC_040V_DONE")

    psm05_tcl = fcdir / f"run_{top_name}_psm050.tcl"
    psm05_tcl.write_text(f"""
set_thread_count 4
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
{read_libs_tcl}
read_liberty {fc_lib_050}
read_db {odb_p}
read_spef {spef_p}
create_clock -name clk -period 1500.0 [get_ports clk]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== PSM_050V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.50
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}} err50]}} {{ puts "PSM_050V_WARN=$err50" }}
puts "=== PSM_050V_DONE ==="
""")
    rc_p50, txt_p50, _ = eng.run_openroad(psm05_tcl, fcdir / "psm_050v.log", fcdir)
    psm_050_vdd = parse_psm_sec(txt_p50, "PSM_050V_VDD", "PSM_050V_DONE")
    mc_wall = round(time.perf_counter() - t_mc, 2)

    fmax_ctrl_070 = ctrl_info["sta_070v_multivt"]["SLVT"]["fmax_reg2reg_ghz"]
    bits_per_lane_cyc = 8.0 * dm["bytes_per_lane_cyc"]

    def corner_rollup(ckey, vdd_v, ctrl_scale):
        f_codec = dm["fmax_codec"][ckey]
        f_op = min(f_codec, dm["f_op_cap_070"]) if ckey == "070v" else f_codec
        bw_gbs = round(N_PCS * N_LANES * dm["bytes_per_lane_cyc"] * f_op, 1)
        vscale = (vdd_v / 0.70) ** 2
        e_lane_b = (dm["e_lane_070_pj"] * vscale + 0.5 * 0.25 * l_m["spef_cap_pf"] * (vdd_v ** 2)) / bits_per_lane_cyc
        e_ctrl_sram_b = (c_e070 + sram_e070) * vscale / 256.0
        e_bank_wire_b = 0.5 * 0.25 * b_m["spef_cap_pf"] * (vdd_v ** 2) / 256.0
        e_top_wire_b = 0.5 * 0.25 * (fcm["spef_cap_pf"] / N_PCS) * (vdd_v ** 2) / 256.0
        lk_pc_uw = (N_LANES * lane_lk070 + c_lk070 + sram_lk070) * (vdd_v / 0.70)
        e_leak_b = lk_pc_uw / (N_LANES * bits_per_lane_cyc * f_op * 1e3)
        e_tot_b = e_lane_b + e_ctrl_sram_b + e_bank_wire_b + e_top_wire_b + e_leak_b
        p_chip_w = round(e_tot_b * 1e-12 * (bw_gbs * 8.0 * 1e9), 2)
        return {
            "vdd_v": vdd_v, "fmax_codec_ghz": f_codec, "fmax_ctrl_ghz": round(fmax_ctrl_070 * ctrl_scale, 3),
            "f_op_ghz": f_op, "throughput_gbs": bw_gbs,
            "e_lane_pj_bit": round(e_lane_b, 4), "e_ctrl_sram_pj_bit": round(e_ctrl_sram_b, 4),
            "e_bank_wire_pj_bit": round(e_bank_wire_b, 5), "e_top_wire_pj_bit": round(e_top_wire_b, 5),
            "e_leak_pj_bit": round(e_leak_b, 4), "e_total_pj_bit": round(e_tot_b, 4), "chip_power_W": p_chip_w,
        }

    multicorner_summary = {
        "SLVT_0700_TT": corner_rollup("070v", 0.70, 1.00),
        "SLVT_0500_TT": corner_rollup("050v", 0.50, 0.62),
        "SLVT_0450_TT": corner_rollup("045v", 0.45, 0.45),
        "SLVT_0400_TT": corner_rollup("040v", 0.40, 0.30),
    }

    tot_hier_wl_m = round((fcm["wirelength_um"] + N_PCS * b_m["wirelength_um"] + N_PCS * N_LANES * l_m["wirelength_um"]) / 1e6, 3)
    tot_hier_cap_pf = round(fcm["spef_cap_pf"] + N_PCS * b_m["spef_cap_pf"] + N_PCS * N_LANES * l_m["spef_cap_pf"], 2)
    fc_wall = round(time.perf_counter() - t_all, 2)

    summary = {
        "design_id": design_id,
        "design_label": dm["label"],
        "bpb_4kb_clean": dm["bpb_4kb"],
        "bpb_512b": dm["bpb_512b"],
        "level1_lane_tile": {
            "name": lane_name, "w_um": lane_w, "h_um": lane_h, "area_um2": round(lane_w * lane_h, 2),
            "n_macros": dm["n_leaf_per_lane"], "metrics": l_m,
            "e_lane_070v_pj_cyc": lane_e070, "leak_070v_uw": lane_lk070,
            "e_lane_050v_pj_cyc": lane_e050, "leak_050v_uw": lane_lk050,
            "artifacts": {"odb": str(l_odb), "def": str(l_def), "lef": str(l_lef), "spef": str(l_spef), "routed_v": str(l_rv)},
            "wall_s": s1_wall,
        },
        "level2_pc_banks": {
            "cap_bw": {
                "variant": "cap_bw", "bank_name": bank_name, "ctrl_name": "pc_hbm3e_ctrl_cap_bw",
                "w_um": bank_w, "h_um": bank_h, "area_mm2": round(bank_w * bank_h / 1e6, 5),
                "clean_lef": str(b_lef), "def": str(b_def), "odb": str(b_odb), "spef": str(b_spef), "routed_v": str(b_rv),
                "metrics": b_m, "pc_e_cyc_070_pj": pc_e_cyc_070, "pc_lk_070_uw": pc_lk_070,
                "pc_e_cyc_050_pj": pc_e_cyc_050, "pc_lk_050_uw": pc_lk_050, "wall_s": s2_wall,
            }
        },
        "level3_fullchip_32pc": {
            "cap_bw": {
                "top_module": top_name, "variant": "cap_bw",
                "tier": "Unified Design B (Capacity+Bandwidth + 2-bit Pass-Through)",
                "n_pcs": N_PCS, "lanes_per_pc": N_LANES, "total_lanes": N_PCS * N_LANES,
                "total_hardened_leaf_macros": N_PCS * (N_LANES * dm["n_leaf_per_lane"] + 4),
                "die_w_mm": round(die_w / 1e3, 4), "die_h_mm": round(die_h / 1e3, 4),
                "die_area_mm2": round(die_w * die_h / 1e6, 3),
                "shoreline_mm": round(N_PCS * bank_w / 1e3, 4), "pc_pitch_um": bank_w,
                "top_metrics": fcm,
                "total_hierarchical_wirelength_m": tot_hier_wl_m,
                "total_hierarchical_spef_cap_pf": tot_hier_cap_pf,
                "top_sta": {
                    "070v_max_arrival_ps": arr_070, "070v_setup_slack_ps": slk_070, "070v_hold_slack_ps": hld_070, "070v_power_W": pwr_070,
                    "050v_max_arrival_ps": arr_050, "050v_setup_slack_ps": slk_050, "050v_hold_slack_ps": hld_050, "050v_power_W": pwr_050, "050v_rc": rc_050,
                    "040v_max_arrival_ps": arr_040, "040v_setup_slack_ps": slk_040, "040v_hold_slack_ps": hld_040, "040v_power_W": pwr_040, "040v_rc": rc_040,
                },
                "psm_ir_drop": {
                    "c4_bump_pitch_um": 150.0, "n_c4_bumps": n_bumps_150,
                    "070v_peak_vdd": psm_070_vdd, "070v_peak_vss": psm_070_vss, "050v_vdd": psm_050_vdd,
                },
                "multicorner_system_rollup": multicorner_summary,
                "artifacts": {
                    "odb": str(odb_p), "def": str(def_p), "spef": str(spef_p),
                    "routed_v": str(rv_p), "drc": str(drc_p), "bank_lef": str(b_lef),
                },
                "timing_wall_s": {"stage3_pr_rcx_psm070": s3_dt, "stage4_5_mc_sta_psm050": mc_wall, "fullchip_total": fc_wall},
            }
        },
        "wall_clock_s": {
            "stage1_lane_tile": s1_wall,
            "stage2_pc_bank": s2_wall,
            "stage3_4_5_fullchip": fc_wall,
            "total_end_to_end_pr_sta_psm": round(s1_wall + s2_wall + fc_wall, 2),
        },
    }
    out_j = WROOT / f"{design_id}_fullchip_pr_results.json"
    out_j.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[STAGE-3..5 DONE] {top_name} | {die_w/1e3:.3f}x{die_h/1e3:.3f} mm ({die_w*die_h/1e6:.2f} mm2) | "
        f"DRC={fcm['tritonroute_drc']} OVF={fcm['grt_overflow']} M89={fcm['m8_m9_pad_segments']} HB={fcm['hb_hold_buf_leaks']} | "
        f"topWL={fcm['wirelength_um']/1e3:.1f}mm C_top={fcm['spef_cap_pf']:.1f}pF | "
        f"IR@0.70V={psm_070_vdd.get('worst_ir_drop_mv')}mV IR@0.50V={psm_050_vdd.get('worst_ir_drop_mv')}mV | wall={fc_wall}s",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=list(DESIGN_META.keys()))
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    run_design_fullchip(args.design, args.threads)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=["d1_k2_2l", "d2_dense_1l", "d3_dense_1l", "d5_dense_1l"])
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    b64 = base64.b64encode(REMOTE_P2_FC_PY.encode()).decode()
    cmd = f"""set -euo pipefail
mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_p2_fullchip.py
{b64}
B64EOF
chmod +x /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_p2_fullchip.py
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_p2_fullchip.py --design {args.design} --threads {args.threads}
"""
    t0 = time.perf_counter()
    proc = subprocess.Popen(["ssh", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Phase-2 full-chip engine failed for {args.design} rc={rc}")

    p_cat = subprocess.run(
        ["ssh", "windows-wsl"],
        input=f"cat /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{args.design}_fullchip_pr_results.json\n",
        text=True, capture_output=True, check=True,
    )
    out_local = LOCAL_DIR / f"{args.design}_fullchip_pr_results.json"
    out_local.write_text(p_cat.stdout)
    print(f"[LOCAL] Saved {args.design} full-chip JSON -> {out_local} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
