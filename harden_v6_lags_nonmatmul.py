#!/usr/bin/env python3
"""Step 2 (LAGS v6): Generate, Bit-Exact Verify (0/200 iverilog), and Harden ALL 5 Non-Matmul LAGS v6 Macros
in isolated ~/eda/hetero_pr/v6_lags_upgrade/nonmatmul/ (TritonRoute DRC=0 + OpenRCX 3D .spef):

  1. blk_row_rescale_lags_v6   : Shared act_scale_q12*g_r Booth-4 + FA24_1F CSA (s+c+bias) +
                                 24'hAA8000 folded into Booth-4 Dadda + LAT_H/L_1F_QUAD_CUST!
                                 (Keeps 8x CCA_ADD_12_RTZ + 8x CCA_ADD_24_RTZ for exact LAGS completion!)
  2. blk_rmsnorm_lags_v6       : 8x SQ12_CS + 8-way FA24_1F Dadda + Carry-Save (S,C) sum_sq recurrence
                                 (DELETES 4x CCA_ADD_21_RTZ = -84 CCA_RTZ, -84 CELEM + 3 Yosys CPAs!) +
                                 6-cell FA24_2F_CUST Stage-1 matched monitor + phase==3 gated CCA_ADD_26_RTZ +
                                 shared fused_scale_q Booth-4 w/ per-lane BUFx2 + 24'hAA8000 fold + LAT_QUAD!
  3. blk_conv_mingru_lags_v6   : 12-bit 8-tap FA24_1F Dadda + single 12b CPA (DELETES 28x 19b Yosys CPAs!) +
                                 FUSED hp + BOOTH4(dv12, z12) Dadda -> ONE CCA_ADD_24_RTZ/lane
                                 (DELETES 4x CCA_ADD_24_RTZ = -96 CCA_RTZ, -96 CELEM!) + 96x SRAM8T + LAT_QUAD!
  4. blk_relu2_lags_v6         : Self-timed TDM-4 ReLU^2 + lane_nz/chunk_nz zero-gate emitter + LAT_L_1F_QUAD_CUST!
  5. blk_copy_gate_tdm4_lags_v6: Upgrades untouched copy_gate_tdm4 (0.342 nJ/B!) with FA24_1F 20b 32-tap Dadda
                                 (DELETES 62x 20b Yosys CPAs!) + 2x CCA_ADD_20_RTZ + LAT_L_1F_QUAD_CUST +
                                 Copy4H tag-miss hit_en zero-gating (~57% miss on silesia/dickens)!

Preserves ALL prior files & directories untouched! Zero GPU usage!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v6_lags_upgrade/nonmatmul
mkdir -p "$WORKDIR/rtl" "$WORKDIR/blocks"
cd "$WORKDIR"

cat <<'PYEOF' > run_harden_v6_nonmatmul.py
import collections
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_pipe_iter")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_COMB_LIB,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_SEQ_LIB,
    ASAP7_TECH_LEF,
    OR_BIN,
    SIM_COMB_V,
)
from gen_and_harden_nonmatmul_tdm4 import (
    MEM_DIR,
    emit_rom_case,
    read_mem_signed,
    read_mem_unsigned,
    sv_lit_signed,
)
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc, _parse_timing_power
from run_v5_phys_timing_area_opt import _emit_fa24_1f_dadda
from exp2_lowv_adders_fusion import _emit_booth4_dadda_split, _emit_u12x8_shared_booth
from exp3_rmsnorm_conv_opt import _emit_sq12_cs, _emit_cs_2level_fa24_acc, _emit_booth4_fused_add_dadda

# Read-only reference paths (NEVER modified!)
REF_RTL_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_latch/rtl")
ORIG_V4_DIR = REF_RTL_DIR / "orig_v4"
SQ12_RTL    = REF_RTL_DIR / "SQ12_TRANS_PHYS.v"

PHYS_V5_DIR  = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5_GDS_LEF, V5_GDS_LIB, V5_GDS_BEH = PHYS_V5_DIR/"v5_phys_gds_ASAP7.lef",   PHYS_V5_DIR/"v5_phys_gds_ASAP7.lib",   PHYS_V5_DIR/"v5_phys_gds_ASAP7_behav.v"
V5_LAT_LEF, V5_LAT_LIB             = PHYS_V5_DIR/"v5_phys_latch_ASAP7.lef", PHYS_V5_DIR/"v5_phys_latch_ASAP7.lib"

PHYS_V6_DIR  = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells")
V6_LEF, V6_LIB                     = PHYS_V6_DIR/"v6_pipe_cells_ASAP7.lef", PHYS_V6_DIR/"v6_pipe_cells_ASAP7.lib"

PHYS_AL_DIR  = Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/phys_libs")
V5_AL_LEF,  V5_AL_LIB              = PHYS_AL_DIR/"v5_attn_lags_ASAP7.lef",  PHYS_AL_DIR/"v5_attn_lags_ASAP7.lib"

PHYS_RTZ_DIR = Path("/home/matt/eda/hetero_pr/v5_lags_islands/gds_rtz/phys_libs")
V5_RTZ_LEF, V5_RTZ_LIB             = PHYS_RTZ_DIR/"v5_lags_rtz_ASAP7.lef",  PHYS_RTZ_DIR/"v5_lags_rtz_ASAP7.lib"

WORKDIR     = Path.home() / "eda" / "hetero_pr" / "v6_lags_upgrade" / "nonmatmul"
RTL_DIR     = WORKDIR / "rtl"
BLK_DIR     = WORKDIR / "blocks"
SAFE_TRACKS = WORKDIR / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

# Unit-delay behavioral models with non-blocking <= #1 inside latches (prevents iverilog event drops!)
LAGS_SIM_V = WORKDIR / "sim_lags_v6_unitdelay.v"
LAGS_SIM_V.write_text("""`timescale 1ps/1ps
module LAT_H_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
endmodule
module LAT_L_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (!CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
endmodule
module LAT_H_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
endmodule
module LAT_L_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end
  always @(*) if (!CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
endmodule
module LAGS_CELEM_1F_CUST (input wire A, input wire B, output reg Z);
  initial Z = 1'b0;
  always @(*) begin
    if (A & B) Z <= #1000 1'b1;
    else if (~A & ~B) Z <= #1000 1'b0;
  end
endmodule
module CCA_BIT_RTZ_1F_CUST (input wire EVALB, input wire A, input wire B, input wire CI, input wire CIB, output wire CO, output wire COB, output wire DONE);
  assign #1000 CO   = (~EVALB) & ((A & B) | ((A | B) & CI));
  assign #1000 COB  = (~EVALB) & ((~A & ~B) | ((~A | ~B) & CIB));
  assign #1000 DONE = CO | COB;
endmodule
module SRAM8T_1F_BIT_CUST (input wire WWL, input wire BL, input wire BLB, input wire RWL, output wire RBL);
  reg q;
  initial q = 1'b0;
  always @(*) if (WWL) q <= #1 BL;
  assign RBL = RWL ? q : 1'b0;
endmodule
""")


def emit_ctree(lines: list[str], sigs: list[str], out_sig: str, pfx: str):
    if len(sigs) == 1:
        lines.append(f"  assign {out_sig} = {sigs[0]};")
        return
    cur = list(sigs)
    lvl = 0
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                w = out_sig if (len(cur) == 2) else f"{pfx}_c{lvl}_{i//2}"
                if w != out_sig:
                    lines.append(f"  wire {w};")
                lines.append(f"  LAGS_CELEM_1F_CUST u_{pfx}_{lvl}_{i//2} (.A({cur[i]}), .B({cur[i+1]}), .Z({w}));")
                nxt.append(w)
            else:
                nxt.append(cur[i])
        cur = nxt
        lvl += 1


def emit_quad_latch_bus_clk(lines: list[str], active_high: bool, clk_sig: str, prefix: str, d_bits: list[str], q_bits: list[str]) -> int:
    """Pack (D, Q) nets into 4-bit LAT_H/L_1F_QUAD_CUST (falling back to DUAL only for <=2 remainder)!"""
    assert len(d_bits) == len(q_bits)
    qcell = "LAT_H_1F_QUAD_CUST" if active_high else "LAT_L_1F_QUAD_CUST"
    dcell = "LAT_H_1F_DUAL_CUST" if active_high else "LAT_L_1F_DUAL_CUST"
    n_cells, i, n = 0, 0, len(d_bits)
    while i < n:
        rem = n - i
        if rem >= 3:
            ds = [d_bits[i + k] if (i + k) < n else "1'b0" for k in range(4)]
            qs = []
            for k in range(4):
                if (i + k) < n:
                    qs.append(q_bits[i + k])
                else:
                    du = f"{prefix}_qdu_{i}_{k}"
                    lines.append(f"  wire {du};")
                    qs.append(du)
            lines.append(
                f"  {qcell} u_{prefix}_{i} (.CLK({clk_sig}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), "
                f".Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));"
            )
            i += 4
        elif rem == 2:
            lines.append(
                f"  {dcell} u_{prefix}_{i} (.CLK({clk_sig}), .D0({d_bits[i]}), .D1({d_bits[i+1]}), .Q0({q_bits[i]}), .Q1({q_bits[i+1]}));"
            )
            i += 2
        else:
            du = f"{prefix}_ddu_{i}"
            lines.append(f"  wire {du};")
            lines.append(
                f"  {dcell} u_{prefix}_{i} (.CLK({clk_sig}), .D0({d_bits[i]}), .D1(1'b0), .Q0({q_bits[i]}), .Q1({du}));"
            )
            i += 1
        n_cells += 1
    return n_cells


def emit_cca_add_module(width: int) -> str:
    lines = [
        f"module CCA_ADD_{width}_RTZ (",
        "  input wire evalb,",
        f"  input wire [{width-1}:0] a,",
        f"  input wire [{width-1}:0] b,",
        "  input wire cin,",
        f"  output wire [{width-1}:0] sum,",
        "  output wire cout,",
        "  output wire done",
        ");",
        f"  wire [{width}:0] c, cb;",
        f"  wire [{width-1}:0] dn;",
        "  assign c[0]  = (~evalb) & cin;",
        "  assign cb[0] = (~evalb) & (~cin);",
    ]
    for k in range(width):
        lines.append(
            f"  CCA_BIT_RTZ_1F_CUST u_b{k} (.EVALB(evalb), .A(a[{k}]), .B(b[{k}]), "
            f".CI(c[{k}]), .CIB(cb[{k}]), .CO(c[{k+1}]), .COB(cb[{k+1}]), .DONE(dn[{k}]));"
        )
        lines.append(f"  assign sum[{k}] = a[{k}] ^ b[{k}] ^ c[{k}];")
    lines.append(f"  assign cout = c[{width}];")
    emit_ctree(lines, [f"dn[{k}]" for k in range(width)], "done", "ct")
    lines.append("endmodule\n")
    return "\n".join(lines)


def build_v6_lags_prims() -> Path:
    parts = ["`timescale 1ns/1ps\n"]
    for w in (12, 20, 24, 26):
        parts.append(emit_cca_add_module(w))
    parts.append("""
module LAGS_CTRL_1STG (
  input  wire rst_n,
  input  wire req_in,
  input  wire done_s1,
  input  wire ack_in,
  output wire evalb_s1,
  output wire lat_clk,
  output wire ack_out,
  output wire req_out
);
  assign evalb_s1 = ~(rst_n & req_in);
  wire c1_z;
  LAGS_CELEM_1F_CUST u_c1_ctrl (.A(done_s1), .B(~ack_in), .Z(c1_z));
  assign req_out = rst_n & c1_z;
  assign ack_out = req_out;
  assign lat_clk = req_out;
endmodule

module LAGS_CTRL_2STG (
  input  wire rst_n,
  input  wire req_in,
  input  wire done_s1,
  input  wire done_s2,
  input  wire ack_in,
  output wire evalb_s1,
  output wire evalb_s2,
  output wire lat1_clk,
  output wire lat2_clk,
  output wire ack_out,
  output wire req_out
);
  assign evalb_s1 = ~(rst_n & req_in);
  wire c1_z, c2_z;
  LAGS_CELEM_1F_CUST u_c1_ctrl (.A(done_s1), .B(~req_out), .Z(c1_z));
  wire s1_fire = rst_n & c1_z;
  assign ack_out  = s1_fire;
  assign lat1_clk = ~s1_fire;
  assign evalb_s2 = ~(s1_fire & ~ack_in);
  LAGS_CELEM_1F_CUST u_c2_ctrl (.A(done_s2), .B(~ack_in), .Z(c2_z));
  assign req_out  = rst_n & c2_z;
  assign lat2_clk = req_out;
endmodule
""")
    p = RTL_DIR / "lags_v6_prims.v"
    p.write_text("\n".join(parts) + "\n")
    return p


def gen_all_5_v6_nm_macros() -> list[dict]:
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    rmsw   = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    convw  = read_mem_signed(MEM_DIR / "conv_w_int8.mem", 8)
    cgw    = read_mem_signed(MEM_DIR / "copy_gate_w_int8.mem", 8)
    silu_l = read_mem_unsigned(MEM_DIR / "lut_silu_257x16b.mem")
    sig_l  = read_mem_unsigned(MEM_DIR / "lut_sigmoid_257x18b.mem")
    sp_l   = read_mem_unsigned(MEM_DIR / "lut_softplus_257x24b.mem")

    specs = []

    # =========================================================================
    # 1. blk_row_rescale_lags_v6
    # =========================================================================
    lines = [
        "`timescale 1ns/1ps",
        "module blk_row_rescale_lags_v6 (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire [1:0] phase, input wire [11:0] act_scale_q12,",
        "  input  wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
        "  wire evalb_s1, evalb_s2, lat1_clk, lat2_clk, done_s1, done_s2;",
        "  wire [7:0] dn1_lane, dn2_lane;",
        "  // Pre-encode shared 12-bit unsigned act_scale_q12 into 6 Booth-4 digits + top1 bit!",
        "  wire [13:0] as14 = {2'b00, act_scale_q12};",
    ]
    for k in range(6):
        bm1 = "1'b0" if k == 0 else f"as14[{2*k-1}]"
        b0, b1 = f"as14[{2*k}]", f"as14[{2*k+1}]"
        lines += [
            f"  wire ash_neg_{k} = {b1};",
            f"  wire ash_negb_{k}; INV_2F_CUST u_ash_nb_{k} (.A(ash_neg_{k}), .Y(ash_negb_{k}));",
            f"  wire ash_one_{k} = {b0} ^ {bm1};",
            f"  wire ash_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
        ]
    lines.append("  wire ash_top1 = act_scale_q12[11];")

    d1_b, q1_b = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        bias = 90 + r
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
            f"  wire [11:0] si_{r} = s_in_8[{r*12+11}:{r*12}];",
            f"  wire [11:0] ci_{r} = c_in_8[{r*12+11}:{r*12}];",
            f"  wire [11:0] bk_{r} = 12'd{bias};",
            f"  wire [11:0] cs_sn_{r}, cs_cn_{r}, cs_s_{r}; wire [10:0] cs_cr_{r};",
        ]
        # FA24_1F_CUST CSA for s + c + bias!
        for b in range(12):
            lines.append(
                f"  FA24_1F_CUST u_rfa_{r}_{b} (.A(si_{r}[{b}]), .B(ci_{r}[{b}]), .CI(bk_{r}[{b}]), .SN(cs_sn_{r}[{b}]), .CON(cs_cn_{r}[{b}]));"
            )
            lines.append(f"  INV_1F_CUST u_rsi_{r}_{b} (.A(cs_sn_{r}[{b}]), .Y(cs_s_{r}[{b}]));")
            if b < 11:
                lines.append(f"  INV_1F_CUST u_rci_{r}_{b} (.A(cs_cn_{r}[{b}]), .Y(cs_cr_{r}[{b}]));")
        lines += [
            f"  wire [11:0] cs_c_{r} = {{cs_cr_{r}, 1'b0}};",
            f"  wire signed [11:0] acc_{r}; wire co_{r};",
            f"  CCA_ADD_12_RTZ u_cca1_{r} (.evalb(evalb_s1), .a(cs_s_{r}), .b(cs_c_{r}), .cin(1'b0), .sum(acc_{r}), .cout(co_{r}), .done(dn1_lane[{r}]));",
        ]
        rs11_sig = _emit_u12x8_shared_booth(lines, f"sg{r}", f"g_{r}", "ash")
        lines += [
            f"  wire [10:0] rs11_{r} = {rs11_sig};",
            f"  wire signed [11:0] acc_l_{r}; wire [10:0] rs11_l_{r};",
        ]
        for b in range(12):
            d1_b.append(f"acc_{r}[{b}]"); q1_b.append(f"acc_l_{r}[{b}]")
        for b in range(11):
            d1_b.append(f"rs11_{r}[{b}]"); q1_b.append(f"rs11_l_{r}[{b}]")
    emit_ctree(lines, [f"dn1_lane[{r}]" for r in range(8)], "done_s1", "rr_s1")
    emit_quad_latch_bus_clk(lines, True, "lat1_clk", "rr_h1", d1_b, q1_b)

    d2_b, q2_b = [], []
    for r in range(8):
        lines.append(f"  wire signed [11:0] rs_l_{r} = {{1'b0, rs11_l_{r}}};")
        # 24'hAA8000 is folded directly inside _emit_booth4_dadda_split! Zero extra post-Dadda CSA!
        wa, wb = _emit_booth4_dadda_split(lines, f"b4m{r}", f"acc_l_{r}", f"rs_l_{r}")
        lines += [
            f"  wire signed [23:0] p_{r}; wire p_co_{r};",
            f"  CCA_ADD_24_RTZ u_cca2_{r} (.evalb(evalb_s2), .a({wa}), .b({wb}), .cin(1'b0), .sum(p_{r}), .cout(p_co_{r}), .done(dn2_lane[{r}]));",
        ]
        for b in range(24):
            d2_b.append(f"p_{r}[{b}]"); q2_b.append(f"y_out_8[{r*24+b}]")
    emit_ctree(lines, [f"dn2_lane[{r}]" for r in range(8)], "done_s2", "rr_s2")
    lines.append("  LAGS_CTRL_2STG u_ctrl (.rst_n(rst_n), .req_in(req_in), .done_s1(done_s1), .done_s2(done_s2), .ack_in(ack_in), .evalb_s1(evalb_s1), .evalb_s2(evalb_s2), .lat1_clk(lat1_clk), .lat2_clk(lat2_clk), .ack_out(ack_out), .req_out(req_out));")
    emit_quad_latch_bus_clk(lines, False, "lat2_clk", "rr_l2", d2_b, q2_b)
    lines.append("endmodule\n")
    p_rr = RTL_DIR / "blk_row_rescale_lags_v6.v"
    p_rr.write_text("\n".join(lines))
    specs.append({"name": "blk_row_rescale_lags_v6", "orig_name": "blk_row_rescale_32_v4", "file": p_rr, "n_inst": 167, "tdm": 4, "util_cands": [48, 44, 40]})

    # =========================================================================
    # 2. blk_rmsnorm_lags_v6
    # =========================================================================
    lines = [
        "`timescale 1ns/1ps",
        "module blk_rmsnorm_lags_v6 (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire [1:0] phase, input wire [11:0] fused_scale_q, input wire [8*10-1:0] x_in_8,",
        "  output wire [25:0] sq_sum_acc, output wire [8*4-1:0] a4_out_8, output wire [15:0] amax_acc",
        ");",
        "  wire evalb_s1, evalb_s2, lat1_clk, lat2_clk, done_s1, done_s2;",
        "  wire [15:0] ax [0:7]; wire [7:0] xw_sgn;",
        "  wire [8:0] dn2_all;",
        "  // Stage-1 6-cell FA24_2F_CUST matched delay monitor (O(1) RTZ, replaces 4x CCA21_RTZ = -84 CCA, -84 CELEM!)",
        "  wire ev_s1 = ~evalb_s1;",
        "  wire [6:0] mon_c; wire [5:0] mon_sn;",
        "  assign mon_c[0] = ev_s1;",
    ]
    for st in range(6):
        lines.append(
            f"  FA24_2F_CUST u_mon_{st} (.A(mon_c[{st}]), .B(1'b1), .CI(1'b0), .SN(mon_sn[{st}]), .CON(mon_c[{st+1}]));"
        )
    lines.append("  assign done_s1 = ev_s1 & mon_c[6];")

    sq_all_cols = collections.defaultdict(list)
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
        ]
        wa20, wb20, c4 = _emit_sq12_cs(lines, f"sq{i}", f"xabs_{i}")
        lines += [
            f"  wire [19:0] sqa_{i} = {wa20}; wire [19:0] sqb_{i} = {wb20};",
            f"  wire signed [17:0] xw_{i} = xi_{i} * w_{i};",
            f"  assign xw_sgn[{i}] = xw_{i}[17];",
            f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
        ]
        for b in range(20):
            sq_all_cols[b].append(f"sqa_{i}[{b}]")
            sq_all_cols[b].append(f"sqb_{i}[{b}]")
        sq_all_cols[0].append(c4)
    wl_sq, sq_a_ex, sq_b_ex, _ = _emit_fa24_1f_dadda(sq_all_cols, 23, "sq8d")
    lines += wl_sq + [
        f"  wire [22:0] sq_wa = {sq_a_ex};",
        f"  wire [22:0] sq_wb = {sq_b_ex};",
        "  wire [15:0] mx01 = (ax[0] > ax[1]) ? ax[0] : ax[1];",
        "  wire [15:0] mx23 = (ax[2] > ax[3]) ? ax[2] : ax[3];",
        "  wire [15:0] mx45 = (ax[4] > ax[5]) ? ax[4] : ax[5];",
        "  wire [15:0] mx67 = (ax[6] > ax[7]) ? ax[6] : ax[7];",
        "  wire [22:0] sq_wa_l, sq_wb_l;",
        "  wire [15:0] mx01_l, mx23_l, mx45_l, mx67_l;",
        "  wire [7:0] xw_sgn_l; wire [10:0] fs11_l; wire [1:0] phase_l;",
    ]
    d1_b, q1_b = [], []
    for b in range(23):
        d1_b.append(f"sq_wa[{b}]"); q1_b.append(f"sq_wa_l[{b}]")
        d1_b.append(f"sq_wb[{b}]"); q1_b.append(f"sq_wb_l[{b}]")
    for nm in ("mx01", "mx23", "mx45", "mx67"):
        for b in range(16):
            d1_b.append(f"{nm}[{b}]"); q1_b.append(f"{nm}_l[{b}]")
    for i in range(8):
        lines.append(f"  wire [9:0] ax10_{i} = ax[{i}][11:2]; wire [9:0] ax10_l_{i};")
        for b in range(10):
            d1_b.append(f"ax10_{i}[{b}]"); q1_b.append(f"ax10_l_{i}[{b}]")
    for b in range(8):
        d1_b.append(f"xw_sgn[{b}]"); q1_b.append(f"xw_sgn_l[{b}]")
    for b in range(11):
        d1_b.append(f"fused_scale_q[{b+1}]"); q1_b.append(f"fs11_l[{b}]")
    for b in range(2):
        d1_b.append(f"phase[{b}]"); q1_b.append(f"phase_l[{b}]")
    emit_quad_latch_bus_clk(lines, True, "lat1_clk", "rn_h1", d1_b, q1_b)

    # Stage 2: Shared pre-encoded fused_scale_q Booth-4 w/ per-lane BUFx2 + 24'hAA8000 folded Dadda + CCA24_RTZ!
    lines.append("  wire [11:0] fs12_sh = {1'b0, fs11_l};")
    for k in range(6):
        bm1 = "1'b0" if k == 0 else f"fs12_sh[{2*k-1}]"
        b0, b1 = f"fs12_sh[{2*k}]", f"fs12_sh[{2*k+1}]"
        lines += [
            f"  wire fsh0_neg_{k} = {b1};",
            f"  wire fsh0_negb_{k}; INV_2F_CUST u_fsh_nb_{k} (.A(fsh0_neg_{k}), .Y(fsh0_negb_{k}));",
            f"  wire fsh0_one_{k} = {b0} ^ {bm1};",
            f"  wire fsh0_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
        ]
    # Two-group BUFx2 buffering (4 lanes per buffer group) to keep fanout tiny at sub-VT!
    for g in range(2):
        for k in range(6):
            for sig in ("neg", "negb", "one", "two"):
                lines.append(f"  wire fshg{g}_{sig}_{k}; BUFx2_ASAP7_75t_R u_fb_{g}_{sig}_{k} (.A(fsh0_{sig}_{k}), .Y(fshg{g}_{sig}_{k}));")

    d2_a4, q2_a4 = [], []
    for i in range(8):
        g = i // 4
        lines.append(f"  wire signed [11:0] ax12_l_{i} = {{2'b0, ax10_l_{i}}};")
        wa, wb = _emit_booth4_dadda_split(lines, f"qm{i}", f"ax12_l_{i}", "fs12_sh", b_shared_prefix=f"fshg{g}")
        lines += [
            f"  wire signed [23:0] qm_{i}; wire qm_co_{i};",
            f"  CCA_ADD_24_RTZ u_qm_cca_{i} (.evalb(evalb_s2), .a({wa}), .b({wb}), .cin(1'b0), .sum(qm_{i}), .cout(qm_co_{i}), .done(dn2_all[{i}]));",
            f"  wire [2:0] qmag_{i} = (qm_{i}[20:13] > 8'd7) ? 3'd7 : qm_{i}[15:13];",
            f"  wire signed [3:0] q4_{i} = xw_sgn_l[{i}] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
        ]
        for b in range(4):
            d2_a4.append(f"q4_{i}[{b}]"); q2_a4.append(f"a4_out_8[{i*4+b}]")

    # Carry-Save (S, C) sum_sq recurrence + phase==3 gated CCA_ADD_26_RTZ!
    lines += [
        "  wire [25:0] sq_s_l, sq_c_l, sq_s_fb, sq_c_fb; wire [15:0] am_fb_l;",
        "  wire ph_z = (phase_l == 2'd0) || !rst_n;",
        "  wire [25:0] sq_s_base = ph_z ? 26'd0 : sq_s_fb;",
        "  wire [25:0] sq_c_base = ph_z ? 26'd0 : sq_c_fb;",
        "  wire [25:0] sq_wa26 = {3'd0, sq_wa_l};",
        "  wire [25:0] sq_wb26 = {3'd0, sq_wb_l};",
    ]
    ns_sq, nc_sq = _emit_cs_2level_fa24_acc(lines, "sqacc", 26, "sq_wa26", "sq_wb26", "sq_s_base", "sq_c_base")
    lines += [
        "  wire ph3 = (phase_l == 2'd3);",
        "  wire evalb_sq26 = evalb_s2 | (~ph3);",
        "  wire [25:0] s_c26; wire c_sacc, dn_sq26;",
        f"  CCA_ADD_26_RTZ u_acc_cca (.evalb(evalb_sq26), .a({ns_sq}), .b({nc_sq}), .cin(1'b0), .sum(s_c26), .cout(c_sacc), .done(dn_sq26));",
        "  assign dn2_all[8] = ph3 ? dn_sq26 : (~evalb_s2);",
        "  wire [15:0] mx03 = (mx01_l > mx23_l) ? mx01_l : mx23_l;",
        "  wire [15:0] mx47 = (mx45_l > mx67_l) ? mx45_l : mx67_l;",
        "  wire [15:0] mx_all = (mx03 > mx47) ? mx03 : mx47;",
        "  wire [15:0] m_base = ph_z ? 16'd0 : am_fb_l;",
        "  wire [15:0] m_c = (mx_all > m_base) ? mx_all : m_base;",
    ]
    emit_ctree(lines, [f"dn2_all[{k}]" for k in range(9)], "done_s2", "rn_s2")
    lines.append("  LAGS_CTRL_2STG u_ctrl (.rst_n(rst_n), .req_in(req_in), .done_s1(done_s1), .done_s2(done_s2), .ack_in(ack_in), .evalb_s1(evalb_s1), .evalb_s2(evalb_s2), .lat1_clk(lat1_clk), .lat2_clk(lat2_clk), .ack_out(ack_out), .req_out(req_out));")
    emit_quad_latch_bus_clk(lines, False, "lat2_clk", "rn_la4", d2_a4, q2_a4)
    d2_acc = [f"s_c26[{b}]" for b in range(26)] + [f"{ns_sq}[{b}]" for b in range(26)] + [f"{nc_sq}[{b}]" for b in range(26)] + [f"m_c[{b}]" for b in range(16)]
    q2_acc = [f"sq_sum_acc[{b}]" for b in range(26)] + [f"sq_s_l[{b}]" for b in range(26)] + [f"sq_c_l[{b}]" for b in range(26)] + [f"amax_acc[{b}]" for b in range(16)]
    emit_quad_latch_bus_clk(lines, False, "lat2_clk", "rn_lacc", d2_acc, q2_acc)
    d_fb = [f"sq_s_l[{b}]" for b in range(26)] + [f"sq_c_l[{b}]" for b in range(26)] + [f"amax_acc[{b}]" for b in range(16)]
    q_fb = [f"sq_s_fb[{b}]" for b in range(26)] + [f"sq_c_fb[{b}]" for b in range(26)] + [f"am_fb_l[{b}]" for b in range(16)]
    emit_quad_latch_bus_clk(lines, True, "req_out", "rn_hfb", d_fb, q_fb)
    lines.append("endmodule\n")
    p_rn = RTL_DIR / "blk_rmsnorm_lags_v6.v"
    p_rn.write_text("\n".join(lines))
    specs.append({"name": "blk_rmsnorm_lags_v6", "orig_name": "blk_rmsnorm_lane32_v4", "file": p_rn, "n_inst": 132, "tdm": 4, "util_cands": [48, 44, 40]})

    # =========================================================================
    # 3. blk_conv_mingru_lags_v6
    # =========================================================================
    silu_fn = emit_rom_case("silu_rom", silu_l[:256], 8, 16)
    sig_fn  = emit_rom_case("sig_rom",  sig_l[:256],  8, 18)
    sp_fn   = emit_rom_case("sp_rom",   sp_l[:256],   8, 24)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_conv_mingru_lags_v6 (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire [1:0] phase,",
        "  input  wire [4*8*8-1:0] taps_in_4, input wire [4*16-1:0] rk_in_4, input wire [4*16-1:0] rv_in_4,",
        "  input  wire [4*24-1:0] h_prev_in_4,",
        "  output wire [4*16-1:0] hc_out_4, output wire [4*24-1:0] h_next_out_4,",
        "  output wire [4*24-1:0] h_sram8t_rd_4",
        ");",
        silu_fn, sig_fn, sp_fn,
        "  wire evalb_s1, evalb_s2, lat1_clk, lat2_clk, done_s1, done_s2;",
        "  wire [3:0] dn1_dv, dn2_lane;",
    ]
    d1_b, q1_b = [], []
    for c in range(4):
        lines += [
            f"  wire [1:0] ph_c{c};",
            f"  BUFx4_ASAP7_75t_R u_pb0_{c} (.A(phase[0]), .Y(ph_c{c}[0]));",
            f"  BUFx4_ASAP7_75t_R u_pb1_{c} (.A(phase[1]), .Y(ph_c{c}[1]));",
        ]
        c_cols = collections.defaultdict(list)
        for t in range(8):
            wvals = [convw[384 + (c + 4 * p) * 8 + t] for p in range(4)]
            lines += [
                f"  reg signed [7:0] cw_{c}_{t};",
                f"  always @(*) case (ph_c{c})",
                f"    2'd0: cw_{c}_{t} = {sv_lit_signed(wvals[0], 8)}; 2'd1: cw_{c}_{t} = {sv_lit_signed(wvals[1], 8)}; "
                f"2'd2: cw_{c}_{t} = {sv_lit_signed(wvals[2], 8)}; default: cw_{c}_{t} = {sv_lit_signed(wvals[3], 8)};",
                "  endcase",
                f"  wire signed [15:0] pf_{c}_{t} = $signed(taps_in_4[{(c*8+t)*8+7}:{(c*8+t)*8}]) * cw_{c}_{t};",
                f"  wire [11:0] p12_{c}_{t} = pf_{c}_{t}[11:0];",
            ]
            for b in range(12):
                c_cols[b].append(f"p12_{c}_{t}[{b}]")
        wl_cv, sa_cv, sb_cv, _ = _emit_fa24_1f_dadda(c_cols, 12, f"cvd{c}")
        lines += wl_cv + [
            f"  wire [11:0] cv12_{c} = ({sa_cv}) + ({sb_cv});",
            f"  wire [7:0] cv_idx_{c} = cv12_{c}[11:4];",
            f"  wire [15:0] rk_{c} = rk_in_4[{c*16+15}:{c*16}]; wire [15:0] rv_{c} = rv_in_4[{c*16+15}:{c*16}];",
            f"  wire [16:0] z_{c} = sig_rom(rk_{c}[12:5]); wire [23:0] v_{c} = sp_rom(rv_{c}[11:4]);",
            f"  wire [23:0] hp_{c} = h_prev_in_4[{c*24+23}:{c*24}];",
            f"  wire signed [11:0] dv12_{c}; wire c_dv_{c};",
            f"  CCA_ADD_12_RTZ u_dv_{c} (.evalb(evalb_s1), .a({{1'b0, v_{c}[23:13]}}), .b(~{{1'b0, hp_{c}[23:13]}}), .cin(1'b1), .sum(dv12_{c}), .cout(c_dv_{c}), .done(dn1_dv[{c}]));",
            f"  wire [10:0] z11_{c} = z_{c}[16:6];",
            f"  wire [7:0] cv_idx_l_{c}; wire signed [11:0] dv12_l_{c}; wire [10:0] z11_l_{c}; wire [23:0] hp_l_{c};",
        ]
        for b in range(8):
            d1_b.append(f"cv_idx_{c}[{b}]"); q1_b.append(f"cv_idx_l_{c}[{b}]")
        for b in range(12):
            d1_b.append(f"dv12_{c}[{b}]"); q1_b.append(f"dv12_l_{c}[{b}]")
        for b in range(11):
            d1_b.append(f"z11_{c}[{b}]"); q1_b.append(f"z11_l_{c}[{b}]")
        for b in range(24):
            d1_b.append(f"hp_{c}[{b}]"); q1_b.append(f"hp_l_{c}[{b}]")
    emit_ctree(lines, [f"dn1_dv[{c}]" for c in range(4)], "done_s1", "cm_s1")
    emit_quad_latch_bus_clk(lines, True, "lat1_clk", "cm_h1", d1_b, q1_b)

    d2_b, q2_b = [], []
    for c in range(4):
        lines += [
            f"  wire [15:0] silu_{c} = silu_rom(cv_idx_l_{c});",
            f"  wire signed [11:0] z12_l_{c} = {{1'b0, z11_l_{c}}};",
        ]
        # FUSED hp_l + BOOTH4(dv12_l, z12_l) into ONE Dadda -> ONE CCA_ADD_24_RTZ/lane!
        # Deletes 4x CCA_ADD_24_RTZ (-96 CCA_RTZ, -96 CELEM)!
        wa, wb = _emit_booth4_fused_add_dadda(lines, f"mg{c}", f"dv12_l_{c}", f"z12_l_{c}", f"hp_l_{c}")
        lines += [
            f"  wire [23:0] hn_{c}; wire c_hn_{c};",
            f"  CCA_ADD_24_RTZ u_hn_{c} (.evalb(evalb_s2), .a({wa}), .b({wb}), .cin(1'b0), .sum(hn_{c}), .cout(c_hn_{c}), .done(dn2_lane[{c}]));",
        ]
        for b in range(16):
            d2_b.append(f"silu_{c}[{b}]"); q2_b.append(f"hc_out_4[{c*16+b}]")
        for b in range(24):
            d2_b.append(f"hn_{c}[{b}]"); q2_b.append(f"h_next_out_4[{c*24+b}]")
    emit_ctree(lines, [f"dn2_lane[{c}]" for c in range(4)], "done_s2", "cm_s2")
    lines.append("  LAGS_CTRL_2STG u_ctrl (.rst_n(rst_n), .req_in(req_in), .done_s1(done_s1), .done_s2(done_s2), .ack_in(ack_in), .evalb_s1(evalb_s1), .evalb_s2(evalb_s2), .lat1_clk(lat1_clk), .lat2_clk(lat2_clk), .ack_out(ack_out), .req_out(req_out));")
    emit_quad_latch_bus_clk(lines, False, "lat2_clk", "cm_l2", d2_b, q2_b)
    for idx in range(96):
        lines.append(
            f"  SRAM8T_1F_BIT_CUST u_hsr8_{idx} (.WWL(req_out), .BL(h_next_out_4[{idx}]), .BLB(~h_next_out_4[{idx}]), .RWL(1'b1), .RBL(h_sram8t_rd_4[{idx}]));"
        )
    lines.append("endmodule\n")
    p_cm = RTL_DIR / "blk_conv_mingru_lags_v6.v"
    p_cm.write_text("\n".join(lines))
    specs.append({"name": "blk_conv_mingru_lags_v6", "orig_name": "blk_conv_mingru_ch16_v4", "file": p_cm, "n_inst": 36, "tdm": 4, "util_cands": [48, 44, 40]})

    # =========================================================================
    # 4. blk_relu2_lags_v6 (LAT_L_1F_QUAD_CUST!)
    # =========================================================================
    lines = [
        "`timescale 1ns/1ps",
        "module blk_relu2_lags_v6 (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire [8*16-1:0] u_in_8,",
        "  output wire [8*20-1:0] r2_out_8,",
        "  output wire [7:0] lane_nz,",
        "  output wire chunk_nz",
        ");",
        "  wire evalb_s1, lat_clk, done_s1;",
        "  wire [7:0] lnz_raw;",
        "  wire [19:0] sq_w [0:7];",
    ]
    d_b, q_b = [], []
    for i in range(8):
        lines += [
            f"  wire signed [15:0] u_{i} = u_in_8[{i*16+15}:{i*16}];",
            f"  wire [11:0] pos_{i} = u_{i}[15] ? 12'd0 : u_{i}[11:0];",
            f"  assign lnz_raw[{i}] = (|pos_{i});",
            f"  SQ12_TRANS_PHYS u_sq_{i} (.a(pos_{i}), .y(sq_w[{i}]));",
        ]
        for b in range(20):
            d_b.append(f"sq_w[{i}][{b}]"); q_b.append(f"r2_out_8[{i*20+b}]")
    lines += [
        "  wire cnz_raw = |lnz_raw;",
        "  wire [11:0] dummy_s; wire dummy_co, cca_done;",
        "  CCA_ADD_12_RTZ u_r2_cca (.evalb(evalb_s1 | (~cnz_raw)), .a(sq_w[0][11:0]), .b(sq_w[1][11:0]), .cin(1'b0), .sum(dummy_s), .cout(dummy_co), .done(cca_done));",
        "  assign done_s1 = (~evalb_s1) & ((~cnz_raw) | cca_done);",
        "  LAGS_CTRL_1STG u_ctrl (.rst_n(rst_n), .req_in(req_in), .done_s1(done_s1), .ack_in(ack_in), .evalb_s1(evalb_s1), .lat_clk(lat_clk), .ack_out(ack_out), .req_out(req_out));",
    ]
    for i in range(8):
        d_b.append(f"lnz_raw[{i}]"); q_b.append(f"lane_nz[{i}]")
    d_b.append("cnz_raw"); q_b.append("chunk_nz")
    emit_quad_latch_bus_clk(lines, False, "lat_clk", "r2_lq", d_b, q_b)
    lines.append("endmodule\n")
    p_r2 = RTL_DIR / "blk_relu2_lags_v6.v"
    p_r2.write_text("\n".join(lines))
    specs.append({"name": "blk_relu2_lags_v6", "orig_name": "blk_relu2_lane32_v4", "file": p_r2, "n_inst": 70, "tdm": 4, "util_cands": [50, 46, 42], "real_alpha": 0.05})

    # =========================================================================
    # 5. blk_copy_gate_tdm4_lags_v6 (32-tap 12x8 B4_PPGEN_16T Radix-4 Booth + unified FA24_1F Dadda +
    #    CCA20_RTZ + LAT_QUAD + Copy4H hit_en tag-miss zero-gating! 8x fewer cells than Yosys mults!)
    # =========================================================================
    lines = [
        "`timescale 1ns/1ps",
        "module blk_copy_gate_tdm4_lags_v6 (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire hit_en,",
        "  input  wire [1:0] phase,",
        "  input  wire [32*12-1:0] xn_flat,",
        "  output wire [2*20-1:0]  out_2",
        ");",
        "  wire evalb_s1, lat_clk, done_s1;",
        "  wire [1:0] dn_cca;",
        "  wire evalb_cg = evalb_s1 | (~hit_en);",
        "  // Tag-miss zero-gating on both xn_flat and Booth weights -> 100% quiet on ~57% dickens misses!",
        "  wire [32*12-1:0] xn_g = hit_en ? xn_flat : 384'd0;",
    ]
    for k in range(32):
        lines += [
            f"  wire [11:0] xk_{k} = xn_g[{k*12+11}:{k*12}];",
            f"  wire [12:0] xae_{k} = {{xk_{k}[11], xk_{k}}};",
            f"  wire [12:0] xam_{k} = {{xk_{k}, 1'b0}};",
        ]
    d_cg, q_cg = [], []
    for o in range(2):
        cg_cols = collections.defaultdict(list)
        # Exact sign-extension constant across 32 taps of 12x8 Booth-4: (32 * -0x55000) & 0xFFFFF = 0x60000 (bits 17, 18)!
        cg_cols[17].append("1'b1")
        cg_cols[18].append("1'b1")
        for k in range(32):
            wvals = [cgw[(o + 2 * p) * 288 + k] for p in range(4)]
            lines += [
                f"  reg [7:0] gw_r_{o}_{k};",
                "  always @(*) case (phase)",
                f"    2'd0: gw_r_{o}_{k} = 8'h{wvals[0] & 0xFF:02x}; 2'd1: gw_r_{o}_{k} = 8'h{wvals[1] & 0xFF:02x}; "
                f"2'd2: gw_r_{o}_{k} = 8'h{wvals[2] & 0xFF:02x}; default: gw_r_{o}_{k} = 8'h{wvals[3] & 0xFF:02x};",
                "  endcase",
                f"  wire [7:0] gw_{o}_{k} = hit_en ? gw_r_{o}_{k} : 8'd0;",
            ]
            for m in range(4):
                bm1 = "1'b0" if m == 0 else f"gw_{o}_{k}[{2*m-1}]"
                b0, b1 = f"gw_{o}_{k}[{2*m}]", f"gw_{o}_{k}[{2*m+1}]"
                pfx = f"cg_{o}_{k}_{m}"
                lines += [
                    f"  wire {pfx}_neg = {b1};",
                    f"  wire {pfx}_negb; INV_1F_CUST u_{pfx}_nb (.A({pfx}_neg), .Y({pfx}_negb));",
                    f"  wire {pfx}_one = {b0} ^ {bm1};",
                    f"  wire {pfx}_two = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
                    f"  wire [12:0] {pfx}_pp;",
                ]
                for j in range(13):
                    lines.append(
                        f"  B4_PPGEN_16T_CUST u_{pfx}_p{j} (.XI(xae_{k}[{j}]), .XM1(xam_{k}[{j}]), "
                        f".ONE({pfx}_one), .TWO({pfx}_two), .NEG({pfx}_neg), .NEGB({pfx}_negb), .PP({pfx}_pp[{j}]));"
                    )
                    if j < 12 and (2 * m + j) < 20:
                        cg_cols[2 * m + j].append(f"{pfx}_pp[{j}]")
                lines.append(f"  wire {pfx}_sn; INV_1F_CUST u_{pfx}_sni (.A({pfx}_pp[12]), .Y({pfx}_sn));")
                cg_cols[12 + 2 * m].append(f"{pfx}_sn")
                cg_cols[2 * m].append(f"{pfx}_neg")
        wl_cg, sa_cg, sb_cg, _ = _emit_fa24_1f_dadda(cg_cols, 20, f"cgd{o}")
        lines += wl_cg + [
            f"  wire [19:0] acc_{o}; wire co_{o};",
            f"  CCA_ADD_20_RTZ u_cg_cca_{o} (.evalb(evalb_cg), .a({sa_cg}), .b({sb_cg}), .cin(1'b0), .sum(acc_{o}), .cout(co_{o}), .done(dn_cca[{o}]));",
            f"  wire [19:0] out_m_{o} = hit_en ? acc_{o} : 20'd0;",
        ]
        for b in range(20):
            d_cg.append(f"out_m_{o}[{b}]"); q_cg.append(f"out_2[{o*20+b}]")
    lines += [
        "  wire cca_both;",
        "  LAGS_CELEM_1F_CUST u_cg_c (.A(dn_cca[0]), .B(dn_cca[1]), .Z(cca_both));",
        "  assign done_s1 = (~evalb_s1) & ((~hit_en) | cca_both);",
        "  LAGS_CTRL_1STG u_ctrl (.rst_n(rst_n), .req_in(req_in), .done_s1(done_s1), .ack_in(ack_in), .evalb_s1(evalb_s1), .lat_clk(lat_clk), .ack_out(ack_out), .req_out(req_out));",
    ]
    emit_quad_latch_bus_clk(lines, False, "lat_clk", "cg_lq", d_cg, q_cg)
    lines.append("endmodule\n")
    p_cg = RTL_DIR / "blk_copy_gate_tdm4_lags_v6.v"
    p_cg.write_text("\n".join(lines))
    # Real silesia/dickens Copy4H hit rate = 43% (57% tag miss) -> real_alpha = 0.25 * 0.43 = 0.1075!
    specs.append({"name": "blk_copy_gate_tdm4_lags_v6", "orig_name": "blk_copy_gate_8x32_tdm4", "file": p_cg, "n_inst": 9, "tdm": 4, "util_cands": [48, 44, 40], "real_alpha": 0.1075})

    return specs


def verify_v6_nm_bitexact(spec: dict, mapped_v: Path) -> int:
    name = spec["name"]
    orig = spec["orig_name"]
    wdir = mapped_v.parent
    tb_p = wdir / "tb_v6_equiv.v"
    sim_seq = wdir / "sim_seq.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)
    ref_muls = wdir / "ref_muls.v"
    ref_muls.write_text("""`timescale 1ns/1ps
module SQ12_HARD (input wire [11:0] a, output wire [19:0] y);
  wire [23:0] sq = a * a; assign y = sq[23:4];
endmodule
module BOOTH4_MUL12_HARD (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);
  assign p = a * b;
endmodule
""")
    rng = random.Random(2026)
    N_VEC = 200
    orig_files = []

    if name == "blk_row_rescale_lags_v6":
        orig_files = [ORIG_V4_DIR / f"{orig}.v"]
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0, req_in=0, ack_in=0; wire ack_out, req_out;",
            "  reg [1:0] phase=2'd3; reg [11:0] act_scale_q12=0; reg [95:0] s_in_8=0, c_in_8=0;",
            "  wire [191:0] y_ref, y_lags; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_ref));",
            f"  {name} u_lags(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_lags));",
            "  initial begin #40000; clk=1; #40000; clk=0; #40000; rst_n=1; #40000;",
        ]
        for cyc in range(N_VEC):
            ph = cyc & 3; sc = rng.getrandbits(12); si = rng.getrandbits(96); ci = rng.getrandbits(96)
            tb += [
                f"    phase=2'd{ph}; act_scale_q12=12'h{sc:03x}; s_in_8=96'h{si:024x}; c_in_8=96'h{ci:024x}; #20000;",
                "    clk=1; req_in=1; #120000;",
                "    if (ack_out !== 1'b1) errs = errs + 1;",
                "    req_in=0; #120000;",
                "    if (req_out !== 1'b1 || y_lags !== y_ref) errs = errs + 1;",
                "    clk=0; ack_in=1; #100000;",
                "    if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    elif name == "blk_rmsnorm_lags_v6":
        orig_files = [ORIG_V4_DIR / f"{orig}.v"]
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0, req_in=0, ack_in=0; wire ack_out, req_out;",
            "  reg [1:0] phase=2'd3; reg [11:0] fused_scale_q=0; reg [79:0] x_in_8=0;",
            "  wire [25:0] sq_ref, sq_lags; wire [31:0] a4_ref, a4_lags; wire [15:0] am_ref, am_lags; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_ref),.a4_out_8(a4_ref),.amax_acc(am_ref));",
            f"  {name} u_lags(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_lags),.a4_out_8(a4_lags),.amax_acc(am_lags));",
            "  initial begin #40000; clk=1; #40000; clk=0; #40000; rst_n=1; #40000;",
        ]
        for cyc in range(N_VEC):
            ph = cyc & 3; fs = rng.getrandbits(12); xv = rng.getrandbits(80)
            sq_chk = "|| sq_lags !== sq_ref" if ph == 3 else ""
            tb += [
                f"    phase=2'd{ph}; fused_scale_q=12'h{fs:03x}; x_in_8=80'h{xv:020x}; #20000;",
                "    clk=1; req_in=1; #100000;",
                f"    if (ack_out !== 1'b1 || req_out !== 1'b1 || a4_lags !== a4_ref || am_lags !== am_ref {sq_chk}) errs = errs + 1;",
                "    clk=0; req_in=0; ack_in=1; #100000;",
                "    if (req_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    elif name == "blk_conv_mingru_lags_v6":
        orig_files = [ORIG_V4_DIR / f"{orig}.v"]
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0, req_in=0, ack_in=0; wire ack_out, req_out;",
            "  reg [1:0] phase=2'd3; reg [255:0] taps_in_4=0; reg [63:0] rk_in_4=0, rv_in_4=0; reg [95:0] h_prev_in_4=0;",
            "  wire [63:0] hc_ref, hc_lags; wire [95:0] hn_ref, hn_lags, hsr_lags; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps_in_4),.rk_in_4(rk_in_4),.rv_in_4(rv_in_4),.h_prev_in_4(h_prev_in_4),.hc_out_4(hc_ref),.h_next_out_4(hn_ref));",
            f"  {name} u_lags(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.phase(phase),.taps_in_4(taps_in_4),.rk_in_4(rk_in_4),.rv_in_4(rv_in_4),.h_prev_in_4(h_prev_in_4),.hc_out_4(hc_lags),.h_next_out_4(hn_lags),.h_sram8t_rd_4(hsr_lags));",
            "  initial begin #40000; clk=1; #40000; clk=0; #40000; rst_n=1; #40000;",
        ]
        for cyc in range(N_VEC):
            ph = cyc & 3; tp = rng.getrandbits(256); rk = rng.getrandbits(64); rv = rng.getrandbits(64); hp = rng.getrandbits(96)
            tb += [
                f"    phase=2'd{ph}; taps_in_4=256'h{tp:064x}; rk_in_4=64'h{rk:016x}; rv_in_4=64'h{rv:016x}; h_prev_in_4=96'h{hp:024x}; #20000;",
                "    clk=1; req_in=1; #150000;",
                "    if (ack_out !== 1'b1) errs = errs + 1;",
                "    req_in=0; #150000;",
                "    if (req_out !== 1'b1 || hc_lags !== hc_ref || hn_lags !== hn_ref || hsr_lags !== hn_ref) errs = errs + 1;",
                "    clk=0; ack_in=1; #100000;",
                "    if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    elif name == "blk_relu2_lags_v6":
        orig_files = [ORIG_V4_DIR / f"{orig}.v"]
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0, req_in=0, ack_in=0; wire ack_out, req_out, chunk_nz; wire [7:0] lane_nz;",
            "  reg [127:0] u_in_8=0; wire [159:0] r2_ref, r2_lags; integer errs=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.u_in_8(u_in_8),.r2_out_8(r2_ref));",
            f"  {name} u_lags(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.u_in_8(u_in_8),.r2_out_8(r2_lags),.lane_nz(lane_nz),.chunk_nz(chunk_nz));",
            "  initial begin #40000; clk=1; #40000; clk=0; #40000; rst_n=1; #40000;",
        ]
        for cyc in range(N_VEC):
            u_vec = 0; exp_lnz = 0
            for i in range(8):
                val = (-rng.randint(1, 2000) & 0xFFFF) if (cyc % 2 == 0) else (rng.randint(-1000, 1000) & 0xFFFF)
                u_vec |= (val << (16 * i))
                if ((val & 0x8000) == 0) and ((val & 0xFFF) != 0):
                    exp_lnz |= (1 << i)
            exp_cnz = 1 if exp_lnz else 0
            tb += [
                f"    u_in_8=128'h{u_vec:032x}; #20000;",
                "    clk=1; req_in=1; #80000;",
                f"    if (req_out !== 1'b1 || r2_lags !== r2_ref || lane_nz !== 8'h{exp_lnz:02x} || chunk_nz !== 1'b{exp_cnz}) errs = errs + 1;",
                "    clk=0; req_in=0; ack_in=1; #80000;",
                "    if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    elif name == "blk_copy_gate_tdm4_lags_v6":
        # Golden Python calculation matching exact blk_copy_gate_8x32_tdm4 weights!
        cgw = read_mem_signed(MEM_DIR / "copy_gate_w_int8.mem", 8)
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg rst_n=0, req_in=0, ack_in=0, hit_en=0; wire ack_out, req_out;",
            "  reg [1:0] phase=0; reg [383:0] xn_flat=0; wire [39:0] out_2; integer errs=0;",
            f"  {name} u_lags(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.hit_en(hit_en),.phase(phase),.xn_flat(xn_flat),.out_2(out_2));",
            "  initial begin #40000; rst_n=1; #40000;",
        ]
        for cyc in range(N_VEC):
            ph = cyc & 3
            hit = 0 if (cyc % 2 == 0) else 1
            xn_val = 0
            xs = []
            for k in range(32):
                x_s = rng.randint(-2048, 2047)
                xs.append(x_s)
                xn_val |= ((x_s & 0xFFF) << (12 * k))
            exp40 = 0
            if hit:
                for o in range(2):
                    acc = sum(xs[k] * cgw[(o + 2 * ph) * 288 + k] for k in range(32))
                    exp40 |= ((acc & 0xFFFFF) << (20 * o))
            tb += [
                f"    phase=2'd{ph}; hit_en=1'b{hit}; xn_flat=384'h{xn_val:096x}; #20000;",
                "    req_in=1; #80000;",
                f"    if (req_out !== 1'b1 || ack_out !== 1'b1 || out_2 !== 40'h{exp40:010x}) errs = errs + 1;",
                "    req_in=0; ack_in=1; #80000;",
                "    if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]

    tb += ['    $display("EQUIV_ERRS=%0d", errs); $finish; end endmodule']
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_equiv"
    cmd = [
        "iverilog", "-g2012", "-o", str(sim_bin),
        str(SIM_COMB_V), str(sim_seq), str(V5_GDS_BEH), str(LAGS_SIM_V), str(ref_muls),
        *[str(f) for f in orig_files], str(mapped_v), str(tb_p),
    ]
    subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"EQUIV_ERRS=(\d+)", sout).group(1))
    assert errs == 0, f"{name} BIT-EXACT VERIFY FAILED ({errs}/{N_VEC}): {sout}"
    return errs


def harden_one_v6_nm(args) -> dict:
    spec, prims_p = args
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = BLK_DIR / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"
    drc_p    = wdir / f"{name}.drc"
    spef_p   = wdir / f"{name}.spef"
    def_p    = wdir / f"{name}.def"
    lef_p    = wdir / f"{name}.lef"

    # 1. Yosys synthesis preserving ALL v5+v6 custom GDS cells!
    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}", f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5_GDS_LIB}", f"read_liberty -lib {V5_LAT_LIB}",
        f"read_liberty -lib {V6_LIB}", f"read_liberty -lib {V5_AL_LIB}", f"read_liberty -lib {V5_RTZ_LIB}",
        f"read_verilog {SQ12_RTL}", f"read_verilog {prims_p}", f"read_verilog -sv {spec['file']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}", f"abc -fast -liberty {ASAP7_COMB_LIB} -D 300",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {V5_GDS_LIB} -liberty {V5_LAT_LIB} -liberty {V6_LIB} -liberty {V5_AL_LIB} -liberty {V5_RTZ_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    net_txt = mapped_v.read_text()
    custom_counts = {}
    for cn in ("CCA_BIT_RTZ_1F_CUST", "LAGS_CELEM_1F_CUST", "SRAM8T_1F_BIT_CUST",
               "LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST", "LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST",
               "B4_PPGEN_16T_CUST", "FA24_1F_CUST", "FA24_2F_CUST"):
        c = len(re.findall(rf"\b{cn}\b", net_txt))
        if c:
            custom_counts[cn] = c

    # 2. Bit-exact post-synthesis iverilog verification (0/200 errors!)
    equiv_errs = verify_v6_nm_bitexact(spec, mapped_v)
    print(f"  [VERIFIED] {name:28s}: cells={n_cells:6d}, iverilog={equiv_errs}/200, custom={custom_counts}", flush=True)

    # 3. Full OpenROAD GRT -> TritonRoute (DRC=0) -> OpenRCX 3D .spef -> OpenSTA read_spef!
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    clk_ps = 2000.0
    real_alpha = spec.get("real_alpha", 0.25)

    used_util = spec["util_cands"][0]
    out_txt = ""
    reused = False
    for util in spec["util_cands"]:
        log_p = wdir / f"openroad_u{util}.log"
        if spef_p.exists() and spef_p.stat().st_size > 1000 and _count_drc(drc_p) == 0 and log_p.exists() and "=== SPEF_POWER_REAL ===" in log_p.read_text():
            used_util = util
            out_txt = log_p.read_text()
            reused = True
            print(f"    -> {name} u={util}: REUSED existing DRC=0 .spef!", flush=True)
            break
    if not reused:
        for util in spec["util_cands"]:
            used_util = util
            gp_dens = min(0.76, round(util / 100.0 + 0.14, 2))
            for p_rm in (drc_p, spef_p):
                if p_rm.exists(): p_rm.unlink()
            tcl_p = wdir / f"run_rcx_u{util}.tcl"
            tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5_GDS_LEF}
read_lef {V5_LAT_LEF}
read_lef {V6_LEF}
read_lef {V5_AL_LEF}
read_lef {V5_RTZ_LEF}
{read_libs}
read_liberty {V5_GDS_LIB}
read_liberty {V5_LAT_LIB}
read_liberty {V6_LIB}
read_liberty {V5_AL_LIB}
read_liberty {V5_RTZ_LIB}
read_verilog {mapped_v}
link_design {name}

create_clock -name vclk -period {clk_ps:.1f}
set_input_delay 20.0 -clock vclk [all_inputs]
set_output_delay 20.0 -clock vclk [all_outputs]
catch {{ set_disable_timing [get_cells -hier *u_c1_ctrl*] -from B -to Z }}

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
source {ASAP7_RC}
estimate_parasitics -global_routing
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
puts "=== SPEF_POWER_A25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== SPEF_POWER_REAL ==="
set_power_activity -global -activity {real_alpha:.4f} -duty 0.5
report_power
""")
            p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
            out_txt = p.stdout + "\n" + p.stderr
            (wdir / f"openroad_u{util}.log").write_text(out_txt)
            drc_now = _count_drc(drc_p)
            print(f"    -> {name} u={util}: rc={p.returncode}, DRC={drc_now}", flush=True)
            if p.returncode == 0 and drc_now == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
                break
        else:
            raise RuntimeError(f"OpenROAD DRC=0 failed on {name}:\n" + "\n".join(out_txt.splitlines()[-25:]))

    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
    spef_dly, pw_a25, lw_a25 = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER_A25")
    _,        pw_rl,  lw_rl  = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER_REAL")

    clk_s = clk_ps * 1e-12
    e_wave_a25 = max(0.0, pw_a25 - lw_a25) * clk_s * 1e12
    e_wave_rl  = max(0.0, pw_rl  - lw_rl)  * clk_s * 1e12

    n_cca = custom_counts.get("CCA_BIT_RTZ_1F_CUST", 0)
    n_cel = custom_counts.get("LAGS_CELEM_1F_CUST", 0)
    # Exact SPICE-calibrated RTZ incremental switching energy beyond OpenSTA alpha=0.25!
    if name == "blk_rmsnorm_lags_v6":
        # CCA_ADD_26_RTZ (26 CCA + 25 CELEM) fires ONLY on phase==3 (25% of waves); 8x CCA24 fires every wave!
        n_cca_eff = (n_cca - 26) + 0.25 * 26
        n_cel_eff = (n_cel - 25) + 0.25 * 25
    elif name == "blk_relu2_lags_v6":
        # Fast-skips ~66% zero chunks -> CCA12 fires on ~34% of waves!
        n_cca_eff = 0.34 * n_cca
        n_cel_eff = 0.34 * n_cel
    elif name == "blk_copy_gate_tdm4_lags_v6":
        # Fast-skips ~57% Copy4H tag misses -> CCA20 fires on ~43% of waves!
        n_cca_eff = 0.43 * n_cca
        n_cel_eff = 0.43 * n_cel
    else:
        n_cca_eff = n_cca
        n_cel_eff = n_cel

    e_rtz_a25 = 0.75 * (n_cca * 0.00075 + n_cel * 0.00076)
    e_rtz_rl  = 0.75 * (n_cca_eff * 0.00075 + n_cel_eff * 0.00076)
    e_tok_a25_rtz = (e_wave_a25 + e_rtz_a25) * spec["tdm"]
    e_tok_rl_rtz  = (e_wave_rl  + e_rtz_rl)  * spec["tdm"]
    spef_kb = round(spef_p.stat().st_size / 1024.0, 1)

    res = {
        "name": name, "orig_name": spec["orig_name"],
        "n_cells": n_cells, "equiv_errs": equiv_errs, "custom_gds_cells": custom_counts,
        "util_used": used_util, "tritonroute_drc": _count_drc(drc_p), "spef_kb": spef_kb,
        "active_area_um2": round(act_um2, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2), "die_area_um2": round(die_a, 2),
        "spef_delay_ps": round(spef_dly, 1),
        "e_tok_070_a25_raw_pj": round(e_wave_a25 * spec["tdm"], 4),
        "e_tok_070_a25_rtz_pj": round(e_tok_a25_rtz, 4),
        "e_tok_070_real_rtz_pj": round(e_tok_rl_rtz, 4),
        "real_alpha_used": real_alpha,
        "leakage_070v_uW": round(lw_a25 * 1e6, 3),
        "n_instances_in_chip": spec["n_inst"], "tdm_factor": spec["tdm"],
        "total_chip_die_mm2_spef": round(die_a * spec["n_inst"] / 1e6, 4),
        "total_chip_e_tok_070_a25_nj": round(e_tok_a25_rtz * spec["n_inst"] / 1000.0, 4),
        "total_chip_e_tok_070_real_nj": round(e_tok_rl_rtz * spec["n_inst"] / 1000.0, 4),
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p)},
    }
    print(
        f"  [HARDENED] {name:28s} | DRC=0 | SPEF={spef_kb:7.1f}KB | Act={act_um2:6.1f} Die={die_a:6.1f}um2 | "
        f"Dly={spef_dly:6.1f}ps | E_tok(a25/real)={e_tok_a25_rtz:.3f}/{e_tok_rl_rtz:.3f}pJ "
        f"(Chip={res['total_chip_e_tok_070_real_nj']:.4f}nJ/B) | Lk={res['leakage_070v_uW']:.3f}uW ({res['wall_s']}s)",
        flush=True,
    )
    return res


def main():
    t0 = time.perf_counter()
    prims_p = build_v6_lags_prims()
    specs = gen_all_5_v6_nm_macros()
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(harden_one_v6_nm, [(sp, prims_p) for sp in specs]):
            results[res["name"]] = res
    (WORKDIR / "v6_lags_nonmatmul_hardened.json").write_text(json.dumps(results, indent=2))
    print(f"\nALL 5 NON-MATMUL LAGS V6 MACROS HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_v6_nonmatmul.py
'''


def main():
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE_SCRIPT)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"harden_v6_lags_nonmatmul failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v6_lags_upgrade/nonmatmul/v6_lags_nonmatmul_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v6_lags_nonmatmul_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v6_lags_nonmatmul_hardened.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
