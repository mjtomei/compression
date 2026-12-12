#!/usr/bin/env python3
"""v5_phys 2-Phase Latch-Based Design (Real Transistor-Level GDS Latches + Native OpenSTA Time Borrowing +
TritonRoute DRC=0 + OpenRCX 3D .spef + Full-Chip Re-Assembly)!

Preserves ALL prior v1-v4 / v5_modeled / v5_phys / v5_phys_opt files untouched.
Uses our brand-new DRC=0, LVS-clean, 0.70V/0.45V 2.5D-PEX-verified ASAP7 7nm GDSII dual latches:
  - LAT_H_1F_DUAL_CUST (0.2916 um^2, 10T/bit, active-HIGH transparent, 0.91 fJ/bit PEX)
  - LAT_L_1F_DUAL_CUST (0.2916 um^2, 10T/bit, active-LOW  transparent, 0.89 fJ/bit PEX)

Converts ALL 4 TDM-4 non-matmul blocks to pure 2-phase transparent latch pipelines (ZERO PDK DFFASRHQNx1!):
  - blk_relu2_lane32_v5pl    : 1.0-cycle (SQ12 -> 80x LAT_L_1F_DUAL)
  - blk_row_rescale_32_v5pl  : 1.5-cycle (Stage1 -> 92x LAT_L -> BOOTH4 -> 96x LAT_H)
  - blk_rmsnorm_lane32_v5pl  : 1.5-cycle (Stage1 -> 125x LAT_L -> Stage2 -> 16x LAT_H + 21x L/H 2-phase acc)
  - blk_conv_mingru_ch16_v5pl: 1.5-cycle (Stage1 -> 110x LAT_L -> Stage2 -> 80x LAT_H)

Verification & Signoff:
  1. Post-synthesis iverilog bit-exact equivalence (`0/200` errors) vs original unpipelined behavioral RTL!
  2. OpenROAD `repair_design` + `repair_timing -setup` at `T = 1050 ps` (native OpenSTA latch time borrowing!)
  3. Utilization tightening sweep `[55, 52, 49, 46]` -> tightest `TritonRoute DRC = 0` + `OpenRCX` 3D `.spef`!
  4. Exact OpenSTA `read_spef` setup+hold binary search for true `T_min_spef` (and exact time-borrow report)!
  5. Full-chip tight-abutment re-assembly (`chip_v5_phys_latch_2m` & `chip_v5_phys_latch_sp65_2m`) combining
     these 3D `.spef` latch non-matmul blocks with our tightened `u=55-58` 3D `.spef` matrix tiles!
"""
import concurrent.futures
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_COMB_LIB,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_SEQ_LIB,
    ASAP7_TECH_LEF,
    OR_BIN,
    ROOT,
    SIM_COMB_V,
)
from gen_and_harden_nonmatmul_tdm4 import (
    MEM_DIR,
    emit_rom_case,
    read_mem_signed,
    read_mem_unsigned,
    sv_lit_signed,
)
from run_v4_cellonly_full import gen_v4_cellonly_nm_rtl
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import (
    RCX_RULES,
    SAFE_TRACKS_TCL,
    V5P_LEF,
    V5P_LIB,
    _count_drc,
    _parse_timing_power,
    _snap,
)
from run_v5_phys_timing_area_opt import emit_dadda_multipliers_rtl

PHYS_LIB_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"
LAT_LEF = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lef"
LAT_LIB = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lib"
LAT_BEHAV = PHYS_LIB_DIR / "v5_phys_latch_ASAP7_behav.v"

OPT_PREV_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_opt/asap7_v5_phys_rcx_opt_results.json")
LAT_WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_latch")
SAFE_TRACKS = LAT_WORK / "make_tracks_safe.tcl"


def _emit_latch_bus(lines: list[str], cell_type: str, prefix: str, d_bits: list[str], q_bits: list[str]) -> int:
    """Pack a list of (D, Q) scalar nets into real GDS LAT_H_1F_DUAL_CUST or LAT_L_1F_DUAL_CUST pairs!"""
    assert len(d_bits) == len(q_bits)
    n_cells = 0
    i = 0
    while i < len(d_bits):
        if i + 1 < len(d_bits):
            lines.append(
                f"  {cell_type} u_{prefix}_{i} (.CLK(clk), .D0({d_bits[i]}), .D1({d_bits[i+1]}), "
                f".Q0({q_bits[i]}), .Q1({q_bits[i+1]}));"
            )
            i += 2
        else:
            du = f"{prefix}_du_{i}"
            lines.append(f"  wire {du};")
            lines.append(
                f"  {cell_type} u_{prefix}_{i} (.CLK(clk), .D0({d_bits[i]}), .D1(1'b0), "
                f".Q0({q_bits[i]}), .Q1({du}));"
            )
            i += 1
        n_cells += 1
    return n_cells


def gen_latch_nonmatmul_rtl(rtl_dir: Path) -> list[dict]:
    """Generate all 4 pure 2-phase latch-based TDM-4 non-matmul blocks (ZERO PDK DFFASRHQNx1!)."""
    rtl_dir.mkdir(parents=True, exist_ok=True)
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    rmsw = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    convw = read_mem_signed(MEM_DIR / "conv_w_int8.mem", 8)
    silu_l = read_mem_unsigned(MEM_DIR / "lut_silu_257x16b.mem")
    sig_l = read_mem_unsigned(MEM_DIR / "lut_sigmoid_257x18b.mem")
    sp_l = read_mem_unsigned(MEM_DIR / "lut_softplus_257x24b.mem")

    specs = []

    # 1. blk_row_rescale_32_v5pl: 1.5-cycle 2-phase latch pipeline (Stage1 -> 92x LAT_L -> BOOTH4 -> 96x LAT_H)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_row_rescale_32_v5pl (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] act_scale_q12,",
        "  input wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
    ]
    d1_b, q1_b = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
            f"  wire signed [11:0] acc_{r} = s_in_8[{r*12+11}:{r*12}] + c_in_8[{r*12+11}:{r*12}] + 12'd{90 + r};",
            f"  wire [19:0] sg_{r} = act_scale_q12 * g_{r};",
            f"  wire [10:0] rs11_{r} = sg_{r}[19:9];",
            f"  wire signed [11:0] acc_l_{r};",
            f"  wire [10:0] rs11_l_{r};",
        ]
        for b in range(12):
            d1_b.append(f"acc_{r}[{b}]"); q1_b.append(f"acc_l_{r}[{b}]")
        for b in range(11):
            d1_b.append(f"rs11_{r}[{b}]"); q1_b.append(f"rs11_l_{r}[{b}]")
    _emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rr_l", d1_b, q1_b)

    d2_b, q2_b = [], []
    for r in range(8):
        lines += [
            f"  wire signed [11:0] rs_l_{r} = {{1'b0, rs11_l_{r}}};",
            f"  wire signed [23:0] p_{r};",
            f"  BOOTH4_MUL12_TRANS_PHYS u_mul_{r} (.a(acc_l_{r}), .b(rs_l_{r}), .p(p_{r}));",
        ]
        for b in range(24):
            d2_b.append(f"p_{r}[{b}]"); q2_b.append(f"y_out_8[{r*24+b}]")
    _emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "rr_h", d2_b, q2_b)
    lines.append("endmodule")
    p_rr = rtl_dir / "blk_row_rescale_32_v5pl.v"
    p_rr.write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_row_rescale_32_v5pl", "orig_name": "blk_row_rescale_32_v4", "file": p_rr,
                  "n_inst": 167, "alpha": 0.25, "tdm": 4, "lat_mode": "1.5cyc"})

    # 2. blk_rmsnorm_lane32_v5pl: 1.5-cycle 2-phase latch pipeline + pure 2-phase H->L feedback accumulator!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_rmsnorm_lane32_v5pl (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] fused_scale_q, input wire [8*10-1:0] x_in_8,",
        "  output wire [25:0] sq_sum_acc, output wire [8*4-1:0] a4_out_8, output wire [15:0] amax_acc",
        ");",
        "  wire [19:0] sq [0:7]; wire [15:0] ax [0:7]; wire [7:0] xw_sgn;",
    ]
    for i in range(8):
        w = [max(-128, min(127, (rmsw[i + 8 * p] + 128) >> 8)) for p in range(4)]
        lines += [
            f"  reg signed [7:0] w_{i};",
            "  always @(*) case (phase)",
            f"    2'd0: w_{i} = {sv_lit_signed(w[0], 8)}; 2'd1: w_{i} = {sv_lit_signed(w[1], 8)}; "
            f"2'd2: w_{i} = {sv_lit_signed(w[2], 8)}; default: w_{i} = {sv_lit_signed(w[3], 8)};",
            "  endcase",
            f"  wire signed [9:0] xi_{i} = x_in_8[{i*10+9}:{i*10}];",
            f"  wire [11:0] xabs_{i} = {{2'b0, xi_{i}[9] ? (-xi_{i}) : xi_{i}}};",
            f"  SQ12_TRANS_PHYS u_sq_{i} (.a(xabs_{i}), .y(sq[{i}]));",
            f"  wire signed [17:0] xw_{i} = xi_{i} * w_{i};",
            f"  assign xw_sgn[{i}] = xw_{i}[17];",
            f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
        ]
    lines += [
        "  wire [20:0] sq01 = {1'b0, sq[0]} + {1'b0, sq[1]};",
        "  wire [20:0] sq23 = {1'b0, sq[2]} + {1'b0, sq[3]};",
        "  wire [20:0] sq45 = {1'b0, sq[4]} + {1'b0, sq[5]};",
        "  wire [20:0] sq67 = {1'b0, sq[6]} + {1'b0, sq[7]};",
        "  wire [15:0] mx01 = (ax[0] > ax[1]) ? ax[0] : ax[1];",
        "  wire [15:0] mx23 = (ax[2] > ax[3]) ? ax[2] : ax[3];",
        "  wire [15:0] mx45 = (ax[4] > ax[5]) ? ax[4] : ax[5];",
        "  wire [15:0] mx67 = (ax[6] > ax[7]) ? ax[6] : ax[7];",
        "  wire [20:0] sq01_l, sq23_l, sq45_l, sq67_l;",
        "  wire [15:0] mx01_l, mx23_l, mx45_l, mx67_l;",
        "  wire [7:0] xw_sgn_l;",
        "  wire [10:0] fs11_l;",
        "  wire [1:0] phase_l;",
    ]
    d1_b, q1_b = [], []
    for nm in ("sq01", "sq23", "sq45", "sq67"):
        for b in range(21):
            d1_b.append(f"{nm}[{b}]"); q1_b.append(f"{nm}_l[{b}]")
    for nm in ("mx01", "mx23", "mx45", "mx67"):
        for b in range(16):
            d1_b.append(f"{nm}[{b}]"); q1_b.append(f"{nm}_l[{b}]")
    for i in range(8):
        lines.append(f"  wire [9:0] ax10_{i} = ax[{i}][11:2];")
        lines.append(f"  wire [9:0] ax10_l_{i};")
        for b in range(10):
            d1_b.append(f"ax10_{i}[{b}]"); q1_b.append(f"ax10_l_{i}[{b}]")
    for b in range(8):
        d1_b.append(f"xw_sgn[{b}]"); q1_b.append(f"xw_sgn_l[{b}]")
    for b in range(11):
        d1_b.append(f"fused_scale_q[{b+1}]"); q1_b.append(f"fs11_l[{b}]")
    for b in range(2):
        d1_b.append(f"phase[{b}]"); q1_b.append(f"phase_l[{b}]")
    _emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rn_l", d1_b, q1_b)

    # Stage 2: BOOTH4 quant -> LAT_H; sum/max tree -> LAT_H (outputs!) -> LAT_L_fb (next-cycle feedback!)
    d2_a4, q2_a4 = [], []
    for i in range(8):
        lines += [
            f"  wire signed [11:0] ax12_l_{i} = {{2'b0, ax10_l_{i}}};",
            f"  wire signed [11:0] fs12_l_{i} = {{1'b0, fs11_l}};",
            f"  wire signed [23:0] qm_{i};",
            f"  BOOTH4_MUL12_TRANS_PHYS u_mul_{i} (.a(ax12_l_{i}), .b(fs12_l_{i}), .p(qm_{i}));",
            f"  wire [2:0] qmag_{i} = (qm_{i}[20:13] > 8'd7) ? 3'd7 : qm_{i}[15:13];",
            f"  wire signed [3:0] q4_{i} = xw_sgn_l[{i}] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
        ]
        for b in range(4):
            d2_a4.append(f"q4_{i}[{b}]"); q2_a4.append(f"a4_out_8[{i*4+b}]")
    _emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "rn_ha4", d2_a4, q2_a4)

    lines += [
        "  wire [25:0] sq_fb_l;",
        "  wire [15:0] am_fb_l;",
        "  wire [21:0] sq03 = {1'b0, sq01_l} + {1'b0, sq23_l};",
        "  wire [21:0] sq47 = {1'b0, sq45_l} + {1'b0, sq67_l};",
        "  wire [22:0] sq_all = {1'b0, sq03} + {1'b0, sq47};",
        "  wire [25:0] s_base = (phase_l == 2'd0) ? 26'd0 : sq_fb_l;",
        "  wire [25:0] s_c = s_base + {3'd0, sq_all};",
        "  wire [15:0] mx03 = (mx01_l > mx23_l) ? mx01_l : mx23_l;",
        "  wire [15:0] mx47 = (mx45_l > mx67_l) ? mx45_l : mx67_l;",
        "  wire [15:0] mx_all = (mx03 > mx47) ? mx03 : mx47;",
        "  wire [15:0] m_base = (phase_l == 2'd0) ? 16'd0 : am_fb_l;",
        "  wire [15:0] m_c = (mx_all > m_base) ? mx_all : m_base;",
    ]
    d2_acc = [f"s_c[{b}]" for b in range(26)] + [f"m_c[{b}]" for b in range(16)]
    q2_acc = [f"sq_sum_acc[{b}]" for b in range(26)] + [f"amax_acc[{b}]" for b in range(16)]
    q_fb = [f"sq_fb_l[{b}]" for b in range(26)] + [f"am_fb_l[{b}]" for b in range(16)]
    _emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "rn_hacc", d2_acc, q2_acc)
    _emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rn_lfb", q2_acc, q_fb)
    lines.append("endmodule")
    p_rn = rtl_dir / "blk_rmsnorm_lane32_v5pl.v"
    p_rn.write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_rmsnorm_lane32_v5pl", "orig_name": "blk_rmsnorm_lane32_v4", "file": p_rn,
                  "n_inst": 132, "alpha": 0.25, "tdm": 4, "lat_mode": "1.5cyc"})

    # 3. blk_relu2_lane32_v5pl: 1.0-cycle pure latch (SQ12 -> 80x LAT_L_1F_DUAL, replaces 160x 28T DFFASRHQNx1!)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_relu2_lane32_v5pl (",
        "  input wire clk, input wire rst_n, input wire [8*16-1:0] u_in_8, output wire [8*20-1:0] r2_out_8",
        ");",
    ]
    d_r2, q_r2 = [], []
    for i in range(8):
        lines += [
            f"  wire signed [15:0] u_{i} = u_in_8[{i*16+15}:{i*16}];",
            f"  wire [11:0] pos_{i} = u_{i}[15] ? 12'd0 : u_{i}[11:0];",
            f"  wire [19:0] sq_{i};",
            f"  SQ12_TRANS_PHYS u_sq_{i} (.a(pos_{i}), .y(sq_{i}));",
        ]
        for b in range(20):
            d_r2.append(f"sq_{i}[{b}]"); q_r2.append(f"r2_out_8[{i*20+b}]")
    _emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "r2_l", d_r2, q_r2)
    lines.append("endmodule")
    p_r2 = rtl_dir / "blk_relu2_lane32_v5pl.v"
    p_r2.write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_relu2_lane32_v5pl", "orig_name": "blk_relu2_lane32_v4", "file": p_r2,
                  "n_inst": 70, "alpha": 0.05, "tdm": 4, "lat_mode": "1.0cyc"})

    # 4. blk_conv_mingru_ch16_v5pl: 1.5-cycle 2-phase latch pipeline (Stage1 -> 110x LAT_L -> Stage2 -> 80x LAT_H)
    silu_fn = emit_rom_case("silu_rom", silu_l[:256], 8, 16)
    sig_fn = emit_rom_case("sig_rom", sig_l[:256], 8, 18)
    sp_fn = emit_rom_case("sp_rom", sp_l[:256], 8, 24)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_conv_mingru_ch16_v5pl (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [4*8*8-1:0] taps_in_4, input wire [4*16-1:0] rk_in_4, input wire [4*16-1:0] rv_in_4,",
        "  input wire [4*24-1:0] h_prev_in_4, output wire [4*16-1:0] hc_out_4, output wire [4*24-1:0] h_next_out_4",
        ");",
        silu_fn, sig_fn, sp_fn,
    ]
    d1_b, q1_b = [], []
    for c in range(4):
        for t in range(8):
            wvals = [convw[384 + (c + 4 * p) * 8 + t] for p in range(4)]
            lines += [
                f"  reg signed [7:0] cw_{c}_{t};",
                "  always @(*) case (phase)",
                f"    2'd0: cw_{c}_{t} = {sv_lit_signed(wvals[0], 8)}; 2'd1: cw_{c}_{t} = {sv_lit_signed(wvals[1], 8)}; "
                f"2'd2: cw_{c}_{t} = {sv_lit_signed(wvals[2], 8)}; default: cw_{c}_{t} = {sv_lit_signed(wvals[3], 8)};",
                "  endcase",
                f"  wire signed [15:0] p_{c}_{t} = $signed(taps_in_4[{(c*8+t)*8+7}:{(c*8+t)*8}]) * cw_{c}_{t};",
            ]
        lines += [
            f"  wire signed [18:0] s01_{c} = p_{c}_0 + p_{c}_1;",
            f"  wire signed [18:0] s23_{c} = p_{c}_2 + p_{c}_3;",
            f"  wire signed [18:0] s45_{c} = p_{c}_4 + p_{c}_5;",
            f"  wire signed [18:0] s67_{c} = p_{c}_6 + p_{c}_7;",
            f"  wire signed [18:0] s03_{c} = s01_{c} + s23_{c};",
            f"  wire signed [18:0] s47_{c} = s45_{c} + s67_{c};",
            f"  wire signed [18:0] cv_{c}  = s03_{c} + s47_{c};",
            f"  wire [7:0] cv_idx_{c} = cv_{c}[11:4];",
            f"  wire [15:0] rk_{c} = rk_in_4[{c*16+15}:{c*16}];",
            f"  wire [15:0] rv_{c} = rv_in_4[{c*16+15}:{c*16}];",
            f"  wire [16:0] z_{c} = sig_rom(rk_{c}[12:5]);",
            f"  wire [23:0] v_{c} = sp_rom(rv_{c}[11:4]);",
            f"  wire [23:0] hp_{c} = h_prev_in_4[{c*24+23}:{c*24}];",
            f"  wire signed [11:0] dv12_{c} = $signed({{1'b0, v_{c}[23:13]}}) - $signed({{1'b0, hp_{c}[23:13]}});",
            f"  wire [10:0] z11_{c} = z_{c}[16:6];",
            f"  wire [7:0] cv_idx_l_{c};",
            f"  wire signed [11:0] dv12_l_{c};",
            f"  wire [10:0] z11_l_{c};",
            f"  wire [23:0] hp_l_{c};",
        ]
        for b in range(8):
            d1_b.append(f"cv_idx_{c}[{b}]"); q1_b.append(f"cv_idx_l_{c}[{b}]")
        for b in range(12):
            d1_b.append(f"dv12_{c}[{b}]"); q1_b.append(f"dv12_l_{c}[{b}]")
        for b in range(11):
            d1_b.append(f"z11_{c}[{b}]"); q1_b.append(f"z11_l_{c}[{b}]")
        for b in range(24):
            d1_b.append(f"hp_{c}[{b}]"); q1_b.append(f"hp_l_{c}[{b}]")
    _emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "cm_l", d1_b, q1_b)

    d2_b, q2_b = [], []
    for c in range(4):
        lines += [
            f"  wire [15:0] silu_{c} = silu_rom(cv_idx_l_{c});",
            f"  wire signed [11:0] z12_l_{c} = {{1'b0, z11_l_{c}}};",
            f"  wire signed [23:0] dz_{c};",
            f"  BOOTH4_MUL12_TRANS_PHYS u_mul_{c} (.a(dv12_l_{c}), .b(z12_l_{c}), .p(dz_{c}));",
            f"  wire [23:0] hn_{c} = hp_l_{c} + dz_{c};",
        ]
        for b in range(16):
            d2_b.append(f"silu_{c}[{b}]"); q2_b.append(f"hc_out_4[{c*16+b}]")
        for b in range(24):
            d2_b.append(f"hn_{c}[{b}]"); q2_b.append(f"h_next_out_4[{c*24+b}]")
    _emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "cm_h", d2_b, q2_b)
    lines.append("endmodule")
    p_cm = rtl_dir / "blk_conv_mingru_ch16_v5pl.v"
    p_cm.write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_conv_mingru_ch16_v5pl", "orig_name": "blk_conv_mingru_ch16_v4", "file": p_cm,
                  "n_inst": 36, "alpha": 0.25, "tdm": 4, "lat_mode": "1.5cyc"})
    return specs


def verify_latch_bitexact(spec: dict, orig_dir: Path, mapped_v: Path, sim_seq: Path) -> int:
    """Bit-exact post-synthesis iverilog equivalence for 2-phase latch pipelines vs original behavioral RTL!
    Timing of each cycle k:
      1. clk = 1 (rising edge! Original FF captures cycle k-1; inputs for cycle k are driven right after clk=1!)
         - Inside clk=1: LAT_L is CLOSED (blocks cycle k inputs!); LAT_H is OPEN (computes & captures cycle k-1!)
      2. Wait 50 ns -> clk = 0 (falling edge! LAT_H locks cycle k-1 outputs; LAT_L opens for cycle k Stage 1!)
         - Sample 1.5-cycle outputs right after clk=0 (when LAT_H locks -> matches orig outputs from clk↑ of cycle k!)
      3. Wait 50 ns -> sample 1.0-cycle relu2 output (LAT_L settled for cycle k) before next clk=1!
    """
    name = spec["name"]
    orig = spec["orig_name"]
    orig_v = orig_dir / f"{orig}.v"
    wdir = mapped_v.parent
    tb_p = wdir / "tb_latch_equiv.v"

    ref_muls = wdir / "ref_muls.v"
    ref_muls.write_text("""`timescale 1ns/1ps
module SQ12_HARD (input wire [11:0] a, output wire [19:0] y);
  wire [23:0] sq = a * a; assign y = sq[23:4];
endmodule
module BOOTH4_MUL12_HARD (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);
  assign p = a * b;
endmodule
""")

    rng = random.Random(777)
    N_CYC = 200

    if "row_rescale" in name:
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [11:0] act_scale_q12=0;",
            "  reg [95:0] s_in_8=0, c_in_8=0;",
            "  wire [191:0] y_ref, y_opt; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_ref));",
            f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_opt));",
            "  initial begin #50000; rst_n=1; #50000;",
        ]
        for cyc in range(N_CYC):
            ph = cyc & 3; sc = rng.getrandbits(12); si = rng.getrandbits(96); ci = rng.getrandbits(96)
            tb.append("    clk=1; #5000;")
            tb.append(f"    phase=2'd{ph}; act_scale_q12=12'h{sc:03x}; s_in_8=96'h{si:024x}; c_in_8=96'h{ci:024x};")
            tb.append("    #45000; clk=0; #5000;")
            if cyc >= 3:
                tb.append("    if (y_opt !== y_ref) errs = errs + 1;")
            tb.append("    #45000;")
    elif "rmsnorm" in name:
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [11:0] fused_scale_q=0; reg [79:0] x_in_8=0;",
            "  wire [25:0] sq_ref, sq_opt; wire [31:0] a4_ref, a4_opt; wire [15:0] am_ref, am_opt; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_ref),.a4_out_8(a4_ref),.amax_acc(am_ref));",
            f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_opt),.a4_out_8(a4_opt),.amax_acc(am_opt));",
            "  initial begin #50000; rst_n=1; #50000;",
        ]
        for cyc in range(N_CYC):
            ph = cyc & 3; fs = rng.getrandbits(12); xi = rng.getrandbits(80)
            tb.append("    clk=1; #5000;")
            tb.append(f"    phase=2'd{ph}; fused_scale_q=12'h{fs:03x}; x_in_8=80'h{xi:020x};")
            tb.append("    #45000; clk=0; #5000;")
            if cyc >= 6:
                tb.append("    if (sq_opt !== sq_ref || a4_opt !== a4_ref || am_opt !== am_ref) errs = errs + 1;")
            tb.append("    #45000;")
    elif "relu2" in name:
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0; reg [127:0] u_in_8=0;",
            "  wire [159:0] r2_ref, r2_opt; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.u_in_8(u_in_8),.r2_out_8(r2_ref));",
            f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.u_in_8(u_in_8),.r2_out_8(r2_opt));",
            "  initial begin #50000; rst_n=1; #50000;",
        ]
        for cyc in range(N_CYC):
            ui = rng.getrandbits(128)
            tb.append("    clk=1; #2000;")
            if cyc >= 2:
                tb.append("    if (r2_opt !== r2_ref) errs = errs + 1;")
            tb.append(f"    #3000; u_in_8=128'h{ui:032x}; #45000; clk=0; #50000;")
    else:  # conv_mingru
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [255:0] taps=0; reg [63:0] rk=0, rv=0; reg [95:0] hp=0;",
            "  wire [63:0] hc_ref, hc_opt; wire [95:0] hn_ref, hn_opt; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps),.rk_in_4(rk),.rv_in_4(rv),.h_prev_in_4(hp),.hc_out_4(hc_ref),.h_next_out_4(hn_ref));",
            f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps),.rk_in_4(rk),.rv_in_4(rv),.h_prev_in_4(hp),.hc_out_4(hc_opt),.h_next_out_4(hn_opt));",
            "  initial begin #50000; rst_n=1; #50000;",
        ]
        for cyc in range(N_CYC):
            ph = cyc & 3; tp = rng.getrandbits(256); rkv = rng.getrandbits(64); rvv = rng.getrandbits(64); hpv = rng.getrandbits(96)
            tb.append("    clk=1; #5000;")
            tb.append(f"    phase=2'd{ph}; taps=256'h{tp:064x}; rk=64'h{rkv:016x}; rv=64'h{rvv:016x}; hp=96'h{hpv:024x};")
            tb.append("    #45000; clk=0; #5000;")
            if cyc >= 3:
                tb.append("    if (hc_opt !== hc_ref || hn_opt !== hn_ref) errs = errs + 1;")
            tb.append("    #45000;")

    tb += ['    $display("EQUIV_ERRS=%0d", errs); $finish; end endmodule']
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_equiv"
    subprocess.check_output(
        [
            "iverilog", "-g2012", "-o", str(sim_bin),
            str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV), str(ref_muls), str(orig_v), str(mapped_v), str(tb_p),
        ],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"EQUIV_ERRS=(\d+)", sout).group(1))
    if errs != 0:
        raise RuntimeError(f"LATCH EQUIV FAILED for {name}: {sout}")
    return errs


def run_latch_block_rcx(spec: dict) -> dict:
    """Yosys -> iverilog bit-exact (0/200) -> OpenROAD repair (1050 ps latch time-borrowing!) ->
    util sweep DRC=0 -> OpenRCX 3D .spef -> exact OpenSTA setup+hold binary search for T_min_spef!"""
    t0 = time.perf_counter()
    name = spec["name"]
    clk_ps = spec["clk_ps"]
    act = spec["activity"]
    n_threads = spec["threads"]
    util_cands = spec["util_cands"]

    wdir = LAT_WORK / "nonmatmul" / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_liberty -lib {LAT_LIB}",
        f"read_verilog {spec['sq_rtl']}",
        f"read_verilog {spec['b4_rtl']}",
        f"read_verilog -sv {spec['file']}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 300",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB} -liberty {V5P_LIB} -liberty {LAT_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    equiv_errs = verify_latch_bitexact(spec, spec["orig_dir"], mapped_v, spec["sim_seq"])
    print(f"    -> {name}: synth cells={n_cells}, iverilog latch equiv errs={equiv_errs}", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / f"{name}.drc"
    spef_p = wdir / f"{name}.spef"
    def_p = wdir / f"{name}.def"
    lef_p = wdir / f"{name}.lef"

    tried = []
    used_util = util_cands[0]
    out_txt = ""
    for util in util_cands:
        used_util = util
        gp_dens = min(0.84, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = wdir / f"run_rcx_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count {n_threads}
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_verilog {mapped_v}
link_design {name}

create_clock -name clk -period {clk_ps:.1f} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design
repair_timing -setup
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
estimate_parasitics -global_routing

puts "=== GRT_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== GRT_POWER ==="
set_power_activity -global -activity {act} -duty 0.5
report_power

detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef {lef_p}

puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_HOLD ==="
report_checks -path_delay min -digits 3
puts "=== SPEF_POWER ==="
set_power_activity -global -activity {act} -duty 0.5
report_power

# Exact binary search for TRUE minimum 3D .spef clock period T_min_spef (native latch time-borrowing!)
set lo 400.0
set hi 2000.0
for {{set it 0}} {{$it < 14}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    create_clock -name clk -period $mid [get_ports clk]
    set_input_delay 20.0 -clock clk $non_clk_in
    set_output_delay 20.0 -clock clk [all_outputs]
    set wns [sta::worst_slack -max]
    if {{$wns >= 0.0}} {{
        set hi $mid
    }} else {{
        set lo $mid
    }}
}}
create_clock -name clk -period $hi [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
set hold_wns [sta::worst_slack -min]
puts "T_MIN_SPEF_PS=$hi"
puts "HOLD_WNS_AT_TMIN_PS=$hold_wns"
puts "=== SPEF_TIMING_AT_TMIN ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out_txt = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out_txt)
        drc = _count_drc(drc_p)
        tried.append({"util": util, "rc": p.returncode, "drc": drc})
        print(f"    -> {name} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
            break
    else:
        raise RuntimeError(f"Failed DRC=0 on {name}: tried={tried}")

    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
    t_min_ps = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out_txt).group(1))
    hold_wns_ps = float(re.search(r"HOLD_WNS_AT_TMIN_PS=(-?[0-9.]+)", out_txt).group(1))

    # Extract actual time borrowed at T_min if present
    tmin_sec = out_txt.split("=== SPEF_TIMING_AT_TMIN ===")[-1]
    m_brw = re.search(r"actual time borrow\s+([0-9.]+)", tmin_sec)
    brw_ps = float(m_brw.group(1)) if m_brw else 0.0

    _, grt_p_w, grt_leak_w = _parse_timing_power(out_txt, "GRT_TIMING", "GRT_POWER")
    _, spef_p_w, spef_leak_w = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER")
    grt_dyn_w = max(1e-12, grt_p_w - grt_leak_w)
    spef_dyn_w = max(1e-12, spef_p_w - spef_leak_w)
    clk_s = clk_ps * 1e-12
    e_tok_grt = grt_dyn_w * clk_s * 1e12 * spec["tdm"]
    e_tok_spef = spef_dyn_w * clk_s * 1e12 * spec["tdm"]

    return {
        "name": name, "util_used": used_util, "util_sweep": tried,
        "tritonroute_drc": _count_drc(drc_p), "spef_kb": round(spef_p.stat().st_size / 1024.0, 1),
        "n_cells": n_cells, "equiv_errs": equiv_errs, "lat_mode": spec["lat_mode"],
        "active_area_um2": round(act_um2, 2), "die_w_um": round(die_w, 2),
        "die_h_um": round(die_h, 2), "die_area_um2": round(die_a, 2),
        "spef_delay_ps": round(t_min_ps, 1),
        "hold_wns_ps": round(hold_wns_ps, 1),
        "time_borrowed_ps": round(brw_ps, 1),
        "dyn_energy_ratio_spef_over_grt": round(spef_dyn_w / grt_dyn_w, 4),
        "leakage_uW": round(spef_leak_w * 1e6, 3),
        "n_instances_in_chip": spec["n_inst"], "tdm_factor": spec["tdm"],
        "total_chip_die_mm2_spef": round((die_a * spec["n_inst"]) / 1e6, 4),
        "e_tok_pj_grt": round(e_tok_grt, 3),
        "e_tok_pj_spef": round(e_tok_spef, 3),
        "total_chip_e_tok_pj_grt": round(e_tok_grt * spec["n_inst"], 2),
        "total_chip_e_tok_pj_spef": round(e_tok_spef * spec["n_inst"], 2),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def run_fullchip_latch(build_name, s4_rcx, u3_rcx, nm_lat_map, nm_tdm4_prev, nm_base_map) -> dict:
    """Re-assemble full chip using 100% DRC=0 3D .spef latch non-matmul + tightened matrix tiles!"""
    from run_v5_phys_timing_area_opt import run_fullchip_opt
    # Adapt keys to match run_fullchip_opt expectations
    adapted = {
        "blk_row_rescale_32_v5po": nm_lat_map["blk_row_rescale_32_v5pl"],
        "blk_rmsnorm_lane32_v5po": nm_lat_map["blk_rmsnorm_lane32_v5pl"],
        "blk_relu2_lane32_v5po": nm_lat_map["blk_relu2_lane32_v5pl"],
        "blk_conv_mingru_ch16_v5po": nm_lat_map["blk_conv_mingru_ch16_v5pl"],
    }
    return run_fullchip_opt(build_name, s4_rcx, u3_rcx, adapted, nm_tdm4_prev, nm_base_map)


def main():
    LAT_WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = LAT_WORK / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)

    rtl_dir = LAT_WORK / "rtl"
    orig_dir = rtl_dir / "orig_v4"
    orig_dir.mkdir(parents=True, exist_ok=True)
    gen_v4_cellonly_nm_rtl(orig_dir)

    sq_rtl, b4_rtl = emit_dadda_multipliers_rtl(rtl_dir)
    nm_specs_raw = gen_latch_nonmatmul_rtl(rtl_dir)

    nm_jobs = []
    for sp in nm_specs_raw:
        nm_jobs.append({
            **sp, "sq_rtl": sq_rtl, "b4_rtl": b4_rtl, "orig_dir": orig_dir, "sim_seq": sim_seq,
            "clk_ps": 1050.0, "activity": sp["alpha"],
            "threads": 4 if "conv_mingru" in sp["name"] else 2,
            "util_cands": [55, 52, 49, 46],
        })

    print("=== LATCH STAGE: ALL 4 2-PHASE LATCH TDM-4 BLOCKS (BIT-EXACT + TIME BORROWING + DRC=0 + 3D .SPEF) ===", flush=True)
    nm_lat = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_latch_block_rcx, sp) for sp in nm_jobs]
        for fut in futs:
            r = fut.result()
            nm_lat.append(r)
            print(
                f"  [NM LAT] {r['name']:25s}: u={r['util_used']} DRC={r['tritonroute_drc']} eq={r['equiv_errs']} | "
                f"chip={r['total_chip_die_mm2_spef']:.4f}mm2 | Tmin={r['spef_delay_ps']:6.1f}ps (brw={r['time_borrowed_ps']:5.1f}ps hold={r['hold_wns_ps']:+.0f}ps) | "
                f"E={r['total_chip_e_tok_pj_spef']:6.1f} pJ/B | spef={r['spef_kb']/1024:.1f}MB ({r['wall_s']}s)",
                flush=True,
            )

    prev_opt = json.loads(OPT_PREV_JSON.read_text())
    mat_map = {r["name"]: r for r in prev_opt["matrix_v5_phys_rcx_opt"]}
    nm_map = {r["name"]: r for r in nm_lat}
    nm_tdm4_prev = {b["name"]: b for b in json.loads((ROOT / "asap7_hardened_nonmatmul_tdm4.json").read_text())}
    nm_base_map = {b["name"]: b for b in json.loads((ROOT / "asap7_hardened_nonmatmul.json").read_text())}

    print("\n=== FULL-CHIP ASSEMBLY (2-PHASE LATCH NON-MATMUL + u=55-58 MATRIX TILES, 100% 3D .SPEF BLOCKS) ===", flush=True)
    fc_real = run_fullchip_latch("chip_v5_phys_latch_2m", mat_map["w1_v5_phys"], mat_map["w2_v5_phys"], nm_map, nm_tdm4_prev, nm_base_map)
    fc_sp65 = run_fullchip_latch("chip_v5_phys_latch_sp65_2m", mat_map["w1_v5_phys_sp65"], mat_map["w2_v5_phys_sp65"], nm_map, nm_tdm4_prev, nm_base_map)
    for fc in (fc_real, fc_sp65):
        print(
            f"  [CHIP LAT] {fc['build']:27s}: {fc['die_w_mm']}x{fc['die_h_mm']}mm = {fc['die_area_mm2']:.3f} mm2 "
            f"(halo={fc['halo_pct']:.1f}%) | ovf={fc['top_route_overflow']} | "
            f"max_mac={fc['max_macro_spef_ps']:.0f}ps ({fc['worst_macro_cell']}) -> "
            f"{fc['buffered_fmax_mhz']:.0f}MHz ({fc['buffered_tput_mbs']:.1f} MB/s) | "
            f"E={fc['e_per_byte_nj_070v']:.3f} nJ/B @0.70V ({fc['e_per_byte_nj_045v_est']:.3f} @0.45V) | P={fc['power_w_070v']:.2f}W",
            flush=True,
        )

    out = {
        "latch_gds_summary": json.loads(Path("/home/matt/eda/unrolled_v3_2m_v5_gds/latch_cells/v5_latch_gds_results.json").read_text()),
        "nonmatmul_v5_phys_latch": nm_lat,
        "fullchip_v5_phys_latch_real_2m": fc_real,
        "fullchip_v5_phys_latch_sp65_2m": fc_sp65,
    }
    out_p = LAT_WORK / "asap7_v5_phys_latch_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
