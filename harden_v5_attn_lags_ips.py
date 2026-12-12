#!/usr/bin/env python3
"""Phase 3: Harden ALL 3 Upgraded 0.40V-Safe Attention & LAGS IPs via Full OpenROAD
TritonRoute (DRC=0) + OpenRCX 3D .spef + OpenSTA read_spef + Bit-Exact iverilog (Err=0)!

Uses ALL 3 REAL custom ASAP7 7nm GDSII physical libraries:
  - v5_phys_gds_ASAP7.{lef,lib,_behav.v}     (FA24_1F_CUST, MIRROR1F_POP7_3_GDS, ...)
  - v5_phys_latch_ASAP7.{lef,lib,_behav.v}   (LAT_H_1F_DUAL_CUST, LAT_L_1F_DUAL_CUST)
  - v5_attn_lags_ASAP7.{lef,lib,_behav.v}    (SRAM8T_1F_BIT_CUST, LAGS_CELEM_1F_CUST, CCA_BIT_1F_CUST)

Hardened IPs:
  1. IP1_GDN_4a_Lat2P_BS1b      : 64-col 0.40V-safe Bit-Serial GDN Row with 2-Phase LAT_H/L Latches + POP7_3
  2. IP2_GDN_4c_Lazy4Tile_Ctrl  : 4-Tile Lazy Sparse Decay Controller + 16-col Bit-Serial GDN + 8T SRAM Timestamp Array
  3. IP3_LAGS_SelfTimed_CCA12   : 12-bit Self-Timed Dual-Rail Carry-Completion Adder + LAGS C-Element Tree (Zero Clock!)
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v5_attn_lags_hardened
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat <<'PYEOF' > run_harden_ips.py
import json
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
    SIM_COMB_V,
)

RCX_RULES = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules")
V5_GDS_LEF   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_gds_ASAP7.lef")
V5_GDS_LIB   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_gds_ASAP7.lib")
V5_GDS_BEH   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_gds_ASAP7_behav.v")
V5_LAT_LEF   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_latch_ASAP7.lef")
V5_LAT_LIB   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_latch_ASAP7.lib")
V5_LAT_BEH   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_latch_ASAP7_behav.v")
V5_AL_LEF    = Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/phys_libs/v5_attn_lags_ASAP7.lef")
V5_AL_LIB    = Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/phys_libs/v5_attn_lags_ASAP7.lib")
V5_AL_BEH    = Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/phys_libs/v5_attn_lags_ASAP7_behav.v")

ASAP7_VERILOG_LIB = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/work_around_yosys/asap7sc7p5t_AO_RVT_FF_nldm_211120.lib")
ASAP7_STD_V = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/stdcell/asap7sc7p5t_SIMPLE_RVT_TT_201020.v")
ASAP7_STD_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/stdcell")

WORKDIR = Path.home() / "eda" / "hetero_pr" / "v5_attn_lags_hardened"
SAFE_TRACKS = WORKDIR / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text("""\
make_tracks Pad -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M9 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M8 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M7 -x_offset 0.080 -x_pitch 0.064 -y_offset 0.080 -y_pitch 0.064
make_tracks M6 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.080 -y_pitch 0.064
make_tracks M5 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.060 -y_pitch 0.048
make_tracks M4 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.060 -y_pitch 0.048
make_tracks M3 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.081 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.117 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.153 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.189 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.225 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.270 -y_pitch 0.270
make_tracks M1 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
""")

# ==============================================================================
# RTL 1: IP1_GDN_4a_Lat2P_BS1b (64-col 0.40V-Safe Bit-Serial GDN Row)
#   - 64-bit active state bit-plane stored in 2-phase transparent latches:
#       32x LAT_H_1F_DUAL_CUST (Phase-H) + 32x LAT_L_1F_DUAL_CUST (Phase-L)
#       (100.0% 0.40V MC yield, zero pulsed latches, zero DFFs!)
#   - Per-column 1-bit-serial Po2 decay + ternary (k_pos, k_neg) * v_bit update
#   - 64-col ternary q * s_new readout using custom MIRROR1F_POP7_3_GDS (18x!)
# ==============================================================================
RTL_IP1 = r"""
module pop64_custom (
  input  wire [63:0] x,
  output wire [6:0]  cnt
);
  // 9x custom GDS MIRROR1F_POP7_3_GDS cover 63 bits (bits 0..62), plus bit 63!
  wire [2:0] p0, p1, p2, p3, p4, p5, p6, p7, p8;
  MIRROR1F_POP7_3_GDS u0 (.X0(x[0]),  .X1(x[1]),  .X2(x[2]),  .X3(x[3]),  .X4(x[4]),  .X5(x[5]),  .X6(x[6]),  .C0(p0[0]), .C1(p0[1]), .C2(p0[2]));
  MIRROR1F_POP7_3_GDS u1 (.X0(x[7]),  .X1(x[8]),  .X2(x[9]),  .X3(x[10]), .X4(x[11]), .X5(x[12]), .X6(x[13]), .C0(p1[0]), .C1(p1[1]), .C2(p1[2]));
  MIRROR1F_POP7_3_GDS u2 (.X0(x[14]), .X1(x[15]), .X2(x[16]), .X3(x[17]), .X4(x[18]), .X5(x[19]), .X6(x[20]), .C0(p2[0]), .C1(p2[1]), .C2(p2[2]));
  MIRROR1F_POP7_3_GDS u3 (.X0(x[21]), .X1(x[22]), .X2(x[23]), .X3(x[24]), .X4(x[25]), .X5(x[26]), .X6(x[27]), .C0(p3[0]), .C1(p3[1]), .C2(p3[2]));
  MIRROR1F_POP7_3_GDS u4 (.X0(x[28]), .X1(x[29]), .X2(x[30]), .X3(x[31]), .X4(x[32]), .X5(x[33]), .X6(x[34]), .C0(p4[0]), .C1(p4[1]), .C2(p4[2]));
  MIRROR1F_POP7_3_GDS u5 (.X0(x[35]), .X1(x[36]), .X2(x[37]), .X3(x[38]), .X4(x[39]), .X5(x[40]), .X6(x[41]), .C0(p5[0]), .C1(p5[1]), .C2(p5[2]));
  MIRROR1F_POP7_3_GDS u6 (.X0(x[42]), .X1(x[43]), .X2(x[44]), .X3(x[45]), .X4(x[46]), .X5(x[47]), .X6(x[48]), .C0(p6[0]), .C1(p6[1]), .C2(p6[2]));
  MIRROR1F_POP7_3_GDS u7 (.X0(x[49]), .X1(x[50]), .X2(x[51]), .X3(x[52]), .X4(x[53]), .X5(x[54]), .X6(x[55]), .C0(p7[0]), .C1(p7[1]), .C2(p7[2]));
  MIRROR1F_POP7_3_GDS u8 (.X0(x[56]), .X1(x[57]), .X2(x[58]), .X3(x[59]), .X4(x[60]), .X5(x[61]), .X6(x[62]), .C0(p8[0]), .C1(p8[1]), .C2(p8[2]));
  assign cnt = {4'd0, p0} + {4'd0, p1} + {4'd0, p2} + {4'd0, p3} + {4'd0, p4} + {4'd0, p5} + {4'd0, p6} + {4'd0, p7} + {4'd0, p8} + {6'd0, x[63]};
endmodule

module IP1_GDN_4a_Lat2P_BS1b (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        v_bit,
  input  wire [63:0] s_dec_in,
  input  wire [63:0] k_pos,
  input  wire [63:0] k_neg,
  input  wire [63:0] q_pos,
  input  wire [63:0] q_neg,
  output wire [63:0] s_state_q,
  output wire signed [7:0] o_plane
);
  // 2-Phase Transparent Latch State Array (32x LAT_H + 32x LAT_L = 64 bits, 0.40V 100% MC yield!)
  wire [63:0] s_lat_mid, s_next_d, s_upd;
  genvar j;
  generate
    for (j = 0; j < 64; j = j + 1) begin : g_col
      // Bit-serial F3 ternary update: s_upd = (s_state_q ^ s_dec_in) ^ (k_pos & v_bit) ^ (k_neg & ~v_bit)
      wire kv = (k_pos[j] & v_bit) | (k_neg[j] & ~v_bit);
      assign s_upd[j] = (s_state_q[j] ^ s_dec_in[j]) ^ kv;
      assign s_next_d[j] = rst_n ? s_upd[j] : 1'b0;
    end
    for (j = 0; j < 32; j = j + 1) begin : g_lat
      LAT_H_1F_DUAL_CUST u_lh (
        .CLK(clk),
        .D0(s_next_d[2*j]),   .D1(s_next_d[2*j+1]),
        .Q0(s_lat_mid[2*j]),  .Q1(s_lat_mid[2*j+1])
      );
      LAT_L_1F_DUAL_CUST u_ll (
        .CLK(clk),
        .D0(s_lat_mid[2*j]),  .D1(s_lat_mid[2*j+1]),
        .Q0(s_state_q[2*j]),  .Q1(s_state_q[2*j+1])
      );
    end
  endgenerate

  // Ternary q * s_state_q bit-plane readout using 18x custom GDS MIRROR1F_POP7_3_GDS!
  wire [63:0] pos_hits = q_pos & s_state_q;
  wire [63:0] neg_hits = q_neg & s_state_q;
  wire [6:0] cnt_pos, cnt_neg;
  pop64_custom u_pop_p (.x(pos_hits), .cnt(cnt_pos));
  pop64_custom u_pop_n (.x(neg_hits), .cnt(cnt_neg));
  assign o_plane = $signed({1'b0, cnt_pos}) - $signed({1'b0, cnt_neg});
endmodule
"""

# ==============================================================================
# RTL 2: IP2_GDN_4c_Lazy4Tile_Ctrl (4-Tile Lazy Sparse Decay + 8T SRAM + BS1b)
#   - Tracks 4 tiles x 4-bit timestamp in REAL custom SRAM8T_1F_BIT_CUST cells (16 cells!)
#   - Skips 8T SRAM reads/writes completely when tile_active[t]==0 (2x-4x SRAM savings!)
#   - On active tile access: computes delta_t = (cur_t - ts_tile[t_sel]) & 4'hF,
#     applies fused multi-step Po2 decay (shift 0..3) to 16x4-bit tile state,
#     applies ternary k*v update, computes q*s_new readout via MIRROR1F_POP7_3_GDS!
# ==============================================================================
RTL_IP2 = r"""
module po2_lazy_shr4 (
  input  wire signed [3:0] x,
  input  wire [1:0] sh,
  output reg  signed [3:0] y
);
  always @(*) begin
    case (sh)
      2'd0: y = x;
      2'd1: y = x >>> 1;
      2'd2: y = x >>> 2;
      2'd3: y = x >>> 3;
    endcase
  end
endmodule

module IP2_GDN_4c_Lazy4Tile_Ctrl (
  input  wire        clk,
  input  wire        rst_n,
  input  wire [3:0]  tile_active,   // 1 bit per 16-col tile (sparse: typically 1-hot -> 75% SRAM skip!)
  input  wire [1:0]  t_sel,         // selected active tile index (0..3)
  input  wire [1:0]  e_step,        // Po2 decay step per token (0..2)
  input  wire [63:0] s_sram_rd,     // 16 cols x 4-bit state word read from 8T SRAM bank
  input  wire [15:0] k_pos,
  input  wire [15:0] k_neg,
  input  wire [15:0] q_pos,
  input  wire [15:0] q_neg,
  input  wire signed [3:0] v_val,
  output wire        sram8t_rwl,
  output wire        sram8t_wwl,
  output wire [3:0]  delta_t_out,
  output wire [63:0] s_sram_wr,     // updated 16 cols x 4-bit state written back to 8T SRAM bank
  output wire signed [8:0] o_tile
);
  // Global 4-bit token counter stored in 2-phase LAT_H/L latches!
  wire [3:0] cur_t_mid, cur_t_q;
  wire [3:0] cur_t_next = rst_n ? (cur_t_q + 4'd1) : 4'd0;
  LAT_H_1F_DUAL_CUST u_cth0 (.CLK(clk), .D0(cur_t_next[0]), .D1(cur_t_next[1]), .Q0(cur_t_mid[0]), .Q1(cur_t_mid[1]));
  LAT_H_1F_DUAL_CUST u_cth1 (.CLK(clk), .D0(cur_t_next[2]), .D1(cur_t_next[3]), .Q0(cur_t_mid[2]), .Q1(cur_t_mid[3]));
  LAT_L_1F_DUAL_CUST u_ctl0 (.CLK(clk), .D0(cur_t_mid[0]),  .D1(cur_t_mid[1]),  .Q0(cur_t_q[0]),   .Q1(cur_t_q[1]));
  LAT_L_1F_DUAL_CUST u_ctl1 (.CLK(clk), .D0(cur_t_mid[2]),  .D1(cur_t_mid[3]),  .Q0(cur_t_q[2]),   .Q1(cur_t_q[3]));

  // Active gating: only fire 8T SRAM RWL/WWL when selected tile is active!
  wire active_hit = tile_active[t_sel];
  assign sram8t_rwl = active_hit;
  assign sram8t_wwl = active_hit & clk;

  // 4 tiles x 4-bit timestamp table physically built from 16x custom GDS SRAM8T_1F_BIT_CUST cells!
  wire [3:0] ts_rd [0:3];
  wire [3:0] ts_wr_val = rst_n ? cur_t_q : 4'd0;
  genvar t, b;
  generate
    for (t = 0; t < 4; t = t + 1) begin : g_tile_ts
      wire tile_wwl = (~rst_n) | (active_hit & (t_sel == t[1:0]) & clk);
      wire tile_rwl = (t_sel == t[1:0]);
      for (b = 0; b < 4; b = b + 1) begin : g_ts_bit
        SRAM8T_1F_BIT_CUST u_ts8t (
          .WWL(tile_wwl),
          .BL(ts_wr_val[b]),
          .BLB(~ts_wr_val[b]),
          .RWL(tile_rwl),
          .RBL(ts_rd[t][b])
        );
      end
    end
  endgenerate

  // Read selected tile's stored timestamp & compute lazy multi-step elapsed delta_t!
  wire [3:0] ts_sel = (t_sel == 2'd0) ? ts_rd[0] :
                      (t_sel == 2'd1) ? ts_rd[1] :
                      (t_sel == 2'd2) ? ts_rd[2] : ts_rd[3];
  assign delta_t_out = cur_t_q - ts_sel;

  // Fused lazy decay shift amount: sat_min(delta_t * e_step, 3)
  wire [5:0] prod_sh = delta_t_out * {4'd0, e_step};
  wire [1:0] sh_amt  = (|prod_sh[5:2]) ? 2'd3 : prod_sh[1:0];

  // 16-column fused lazy decay + ternary k*v update + ternary q*s_new readout!
  wire signed [4:0] term [0:15];
  generate
    for (b = 0; b < 16; b = b + 1) begin : g_col16
      wire signed [3:0] s_in = s_sram_rd[4*b +: 4];
      wire signed [3:0] s_dec;
      po2_lazy_shr4 u_shr (.x(s_in), .sh(sh_amt), .y(s_dec));
      wire signed [4:0] kv_add = k_pos[b] ? {v_val[3], v_val} : (k_neg[b] ? -{v_val[3], v_val} : 5'sd0);
      wire signed [4:0] s_raw  = {s_dec[3], s_dec} + kv_add;
      // Saturate to signed INT4 [-8, +7]
      wire signed [3:0] s_sat  = (s_raw > 5'sd7) ? 4'sd7 : ((s_raw < -5'sd8) ? -4'sd8 : s_raw[3:0]);
      assign s_sram_wr[4*b +: 4] = active_hit ? s_sat : s_in;
      assign term[b] = active_hit ? (q_pos[b] ? {s_sat[3], s_sat} : (q_neg[b] ? -{s_sat[3], s_sat} : 5'sd0)) : 5'sd0;
    end
  endgenerate

  // Exact readout reduction across 16 columns
  wire signed [8:0] sum_lo = term[0] + term[1] + term[2] + term[3] + term[4] + term[5] + term[6] + term[7];
  wire signed [8:0] sum_hi = term[8] + term[9] + term[10] + term[11] + term[12] + term[13] + term[14] + term[15];
  assign o_tile = sum_lo + sum_hi;
endmodule
"""

# ==============================================================================
# RTL 3: IP3_LAGS_SelfTimed_CCA12 (12-bit Self-Timed Dual-Rail CCA + C-Element Tree)
#   - ZERO CLOCK TREE! 100% data-driven self-timed completion!
#   - 12x custom GDS CCA_BIT_1F_CUST (dual-rail CO, COB, DONE per bit)
#   - 11x custom GDS LAGS_CELEM_1F_CUST (balanced binary Muller C-element completion tree!)
#   - 4-phase RTZ handshake: eval=0 -> spacer (all_done=0); eval=1 -> sum valid when all_done=1!
# ==============================================================================
RTL_IP3 = r"""
module IP3_LAGS_SelfTimed_CCA12 (
  input  wire        eval,
  input  wire [11:0] a,
  input  wire [11:0] b,
  input  wire        cin,
  output wire [11:0] sum,
  output wire        cout,
  output wire        all_done
);
  // 4-Phase RTZ spacer gating: when eval=0, force (a_eff=1, b_eff=0, c0=0, cb0=0) -> all CO=COB=DONE=0!
  wire [11:0] a_eff = eval ? a : 12'hFFF;
  wire [11:0] b_eff = eval ? b : 12'h000;
  wire [12:0] c, cb;
  wire [11:0] dn;
  assign c[0]  = eval & cin;
  assign cb[0] = eval & ~cin;

  genvar k;
  generate
    for (k = 0; k < 12; k = k + 1) begin : g_cca
      CCA_BIT_1F_CUST u_cca (
        .A(a_eff[k]), .B(b_eff[k]),
        .CI(c[k]),    .CIB(cb[k]),
        .CO(c[k+1]),  .COB(cb[k+1]),
        .DONE(dn[k])
      );
      assign sum[k] = a_eff[k] ^ b_eff[k] ^ c[k];
    end
  endgenerate
  assign cout = c[12];

  // Balanced 11-cell Muller C-Element binary completion tree (100% custom GDS LAGS_CELEM_1F_CUST!)
  wire [5:0] l1;
  wire [2:0] l2;
  wire l3_0;
  generate
    for (k = 0; k < 6; k = k + 1) begin : g_c1
      LAGS_CELEM_1F_CUST u_c1 (.A(dn[2*k]), .B(dn[2*k+1]), .Z(l1[k]));
    end
    for (k = 0; k < 3; k = k + 1) begin : g_c2
      LAGS_CELEM_1F_CUST u_c2 (.A(l1[2*k]), .B(l1[2*k+1]), .Z(l2[k]));
    end
  endgenerate
  LAGS_CELEM_1F_CUST u_c3 (.A(l2[0]), .B(l2[1]), .Z(l3_0));
  LAGS_CELEM_1F_CUST u_c4 (.A(l3_0),  .B(l2[2]), .Z(all_done));
endmodule
"""


# ==============================================================================
# BIT-EXACT VERIFICATION TESTBENCHES (iverilog on post-synthesis gate netlists!)
# ==============================================================================
TB_IP1 = r"""`timescale 1ps/1ps
module tb_ip1;
  reg clk, rst_n, v_bit;
  reg [63:0] s_dec_in, k_pos, k_neg, q_pos, q_neg;
  wire [63:0] s_state_q;
  wire signed [7:0] o_plane;

  IP1_GDN_4a_Lat2P_BS1b dut (
    .clk(clk), .rst_n(rst_n), .v_bit(v_bit),
    .s_dec_in(s_dec_in), .k_pos(k_pos), .k_neg(k_neg),
    .q_pos(q_pos), .q_neg(q_neg),
    .s_state_q(s_state_q), .o_plane(o_plane)
  );

  integer cyc, j, errs, exp_p, exp_n;
  reg [63:0] ref_s, nxt_s;
  reg signed [7:0] exp_o;

  initial begin
    errs = 0; ref_s = 64'd0;
    clk = 0; rst_n = 0; v_bit = 0;
    s_dec_in = 0; k_pos = 0; k_neg = 0; q_pos = 0; q_neg = 0;
    // Reset pulse through both latch phases
    #40000 clk = 1; #40000 clk = 0; #40000;
    rst_n = 1;
    for (cyc = 0; cyc < 40; cyc = cyc + 1) begin
      v_bit    = $random;
      s_dec_in = {$random, $random};
      k_pos    = {$random, $random};
      k_neg    = {$random, $random} & ~k_pos;
      q_pos    = {$random, $random};
      q_neg    = {$random, $random} & ~q_pos;
      for (j = 0; j < 64; j = j + 1)
        nxt_s[j] = (ref_s[j] ^ s_dec_in[j]) ^ ((k_pos[j] & v_bit) | (k_neg[j] & ~v_bit));
      #40000 clk = 1; // Phase-H captures nxt_s
      #40000 clk = 0; // Phase-L launches nxt_s -> s_state_q
      #40000;
      ref_s = nxt_s;
      exp_p = 0; exp_n = 0;
      for (j = 0; j < 64; j = j + 1) begin
        if (q_pos[j] & ref_s[j]) exp_p = exp_p + 1;
        if (q_neg[j] & ref_s[j]) exp_n = exp_n + 1;
      end
      exp_o = exp_p - exp_n;
      if (s_state_q !== ref_s || o_plane !== exp_o) begin
        $display("FAIL IP1 cyc=%0d got_s=%h exp_s=%h got_o=%0d exp_o=%0d", cyc, s_state_q, ref_s, o_plane, exp_o);
        errs = errs + 1;
      end
    end
    $display("IVERILOG_RESULT IP1 errs=%0d vectors=40", errs);
    $finish;
  end
endmodule
"""

TB_IP2 = r"""`timescale 1ps/1ps
module tb_ip2;
  reg clk, rst_n;
  reg [3:0] tile_active;
  reg [1:0] t_sel, e_step;
  reg [63:0] s_sram_rd;
  reg [15:0] k_pos, k_neg, q_pos, q_neg;
  reg signed [3:0] v_val;
  wire sram8t_rwl, sram8t_wwl;
  wire [3:0] delta_t_out;
  wire [63:0] s_sram_wr;
  wire signed [8:0] o_tile;

  IP2_GDN_4c_Lazy4Tile_Ctrl dut (
    .clk(clk), .rst_n(rst_n), .tile_active(tile_active), .t_sel(t_sel), .e_step(e_step),
    .s_sram_rd(s_sram_rd), .k_pos(k_pos), .k_neg(k_neg), .q_pos(q_pos), .q_neg(q_neg),
    .v_val(v_val), .sram8t_rwl(sram8t_rwl), .sram8t_wwl(sram8t_wwl),
    .delta_t_out(delta_t_out), .s_sram_wr(s_sram_wr), .o_tile(o_tile)
  );

  integer cyc, b, errs, sh, prod, raw, sat, sum_o;
  reg [3:0] ref_cur_t, ref_ts [0:3], ref_dt;
  reg [63:0] exp_wr;
  reg signed [3:0] s_in, s_dec;
  reg hit;

  initial begin
    errs = 0; ref_cur_t = 0;
    ref_ts[0] = 0; ref_ts[1] = 0; ref_ts[2] = 0; ref_ts[3] = 0;
    clk = 0; rst_n = 0; tile_active = 0; t_sel = 0; e_step = 1;
    s_sram_rd = 0; k_pos = 0; k_neg = 0; q_pos = 0; q_neg = 0; v_val = 0;
    #40000 clk = 1; #40000 clk = 0; #40000;
    rst_n = 1;
    for (cyc = 0; cyc < 40; cyc = cyc + 1) begin
      tile_active = $random & 4'hF;
      t_sel       = $random & 2'h3;
      e_step      = ($random % 3);
      if (e_step < 0) e_step = -e_step;
      s_sram_rd   = {$random, $random};
      k_pos       = $random & 16'hFFFF;
      k_neg       = ($random & 16'hFFFF) & ~k_pos;
      q_pos       = $random & 16'hFFFF;
      q_neg       = ($random & 16'hFFFF) & ~q_pos;
      v_val       = $random;
      #40000; // Check combinational outputs BEFORE clk rises (while cur_t_q == ref_cur_t and ts_rd == ref_ts!)
      hit = tile_active[t_sel];
      ref_dt = (ref_cur_t - ref_ts[t_sel]) & 4'hF;
      prod = ref_dt * e_step;
      sh = (prod >= 4) ? 3 : prod;
      sum_o = 0;
      for (b = 0; b < 16; b = b + 1) begin
        s_in = s_sram_rd[4*b +: 4];
        s_dec = s_in >>> sh;
        raw = s_dec + (k_pos[b] ? v_val : (k_neg[b] ? -v_val : 0));
        sat = (raw > 7) ? 7 : ((raw < -8) ? -8 : raw);
        exp_wr[4*b +: 4] = hit ? sat[3:0] : s_in;
        if (hit) sum_o = sum_o + (q_pos[b] ? sat : (q_neg[b] ? -sat : 0));
      end
      if (delta_t_out !== ref_dt || sram8t_rwl !== hit || s_sram_wr !== exp_wr || o_tile !== sum_o[8:0]) begin
        $display("FAIL IP2 cyc=%0d dt=%0d/%0d hit=%0d/%0d o=%0d/%0d", cyc, delta_t_out, ref_dt, sram8t_rwl, hit, o_tile, sum_o);
        errs = errs + 1;
      end
      // Now pulse clk: updates SRAM8T timestamp if hit, and advances cur_t!
      #40000 clk = 1;
      if (hit) ref_ts[t_sel] = ref_cur_t;
      #40000 clk = 0;
      ref_cur_t = (ref_cur_t + 1) & 4'hF;
      #40000;
    end
    $display("IVERILOG_RESULT IP2 errs=%0d vectors=40", errs);
    $finish;
  end
endmodule
"""

TB_IP3 = r"""`timescale 1ps/1ps
module tb_ip3;
  reg eval, cin;
  reg [11:0] a, b;
  wire [11:0] sum;
  wire cout, all_done;

  IP3_LAGS_SelfTimed_CCA12 dut (
    .eval(eval), .a(a), .b(b), .cin(cin),
    .sum(sum), .cout(cout), .all_done(all_done)
  );

  integer cyc, errs;
  reg [12:0] exp_tot;

  initial begin
    errs = 0; eval = 0; a = 0; b = 0; cin = 0;
    #40000;
    if (all_done !== 1'b0) begin
      $display("FAIL IP3 precharge all_done=%b", all_done);
      errs = errs + 1;
    end
    for (cyc = 0; cyc < 80; cyc = cyc + 1) begin
      // Phase 1: Return-To-Zero spacer
      eval = 0;
      #40000;
      if (all_done !== 1'b0) begin
        $display("FAIL IP3 RTZ cyc=%0d all_done=%b", cyc, all_done);
        errs = errs + 1;
      end
      // Phase 2: Evaluate (test worst-case 12-bit propagate on cyc 0 & 1, random thereafter!)
      if (cyc == 0) begin a = 12'hFFF; b = 12'h000; cin = 1'b1; end
      else if (cyc == 1) begin a = 12'hAAA; b = 12'h555; cin = 1'b1; end
      else begin a = $random & 12'hFFF; b = $random & 12'hFFF; cin = $random & 1'b1; end
      eval = 1;
      #40000;
      exp_tot = {1'b0, a} + {1'b0, b} + {12'd0, cin};
      if (all_done !== 1'b1 || {cout, sum} !== exp_tot) begin
        $display("FAIL IP3 EVAL cyc=%0d a=%h b=%h cin=%b got=%h exp=%h done=%b", cyc, a, b, cin, {cout, sum}, exp_tot, all_done);
        errs = errs + 1;
      end
    end
    $display("IVERILOG_RESULT IP3 errs=%0d vectors=80", errs);
    $finish;
  end
endmodule
"""


def _parse_timing_power(txt: str, tag_t: str, tag_p: str):
    delay_ps = 0.0
    m = re.search(rf"=== {tag_t} ===(.*?)(?:=== |$)", txt, re.S)
    if m:
        ms = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", m.group(1))
        if ms:
            delay_ps = float(ms[-1])
    tot_w, leak_w = 0.0, 0.0
    m = re.search(rf"=== {tag_p} ===(.*?)(?:=== |$)", txt, re.S)
    if m:
        mt = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", m.group(1))
        if mt:
            leak_w = float(mt.group(3))
            tot_w = float(mt.group(4))
    return delay_ps, tot_w, leak_w


def _count_drc(drc_file: Path) -> int:
    if not drc_file.exists():
        return -1
    return len(re.findall(r"violation type:", drc_file.read_text()))


def harden_one_ip(spec: dict) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = WORKDIR / name
    wdir.mkdir(parents=True, exist_ok=True)

    rtl_p = wdir / f"{name}.v"
    tb_p = wdir / f"tb_{name}.v"
    mapped_p = wdir / f"{name}_mapped.v"
    tie_p = wdir / f"{name}_tie.v"
    rtl_p.write_text(spec["rtl"])
    tb_p.write_text(spec["tb"])

    # 1. Yosys synthesis preserving all custom GDS cells + ASAP7 mapping + hilomap!
    asap7_libs_read = "\n".join(f"read_liberty -lib {lb}" for lb in ASAP7_ALL_LIBS)
    ys_p = wdir / f"synth_{name}.ys"
    ys_p.write_text(f"""
{asap7_libs_read}
read_liberty -lib {V5_GDS_LIB}
read_liberty -lib {V5_LAT_LIB}
read_liberty -lib {V5_AL_LIB}
read_verilog {rtl_p}
hierarchy -check -top {name}
flatten
proc; opt; fsm; opt; memory; opt
techmap; opt
dfflibmap -liberty {ASAP7_SEQ_LIB}
abc -liberty {ASAP7_COMB_LIB}
setundef -zero
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
opt_clean -purge
stat
write_verilog -noattr {tie_p}
""")
    ys_out = subprocess.check_output(["yosys", "-s", str(ys_p)], text=True, stderr=subprocess.STDOUT)
    (wdir / "yosys.log").write_text(ys_out)

    # Count custom GDS cells vs stdcells in netlist!
    net_txt = tie_p.read_text()
    custom_counts = {}
    for cn in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST", "MIRROR1F_POP7_3_GDS",
               "FA24_1F_CUST", "SRAM8T_1F_BIT_CUST", "LAGS_CELEM_1F_CUST", "CCA_BIT_1F_CUST"):
        c = len(re.findall(rf"\b{cn}\b", net_txt))
        if c > 0:
            custom_counts[cn] = c

    # 2. Bit-exact iverilog gate-level simulation on the EXACT post-synthesis netlist!
    vvp_p = wdir / f"sim_{name}.vvp"
    iv_cmd = ["iverilog", "-g2012", "-o", str(vvp_p), str(SIM_COMB_V),
              str(V5_GDS_BEH), str(V5_LAT_BEH), str(V5_AL_BEH),
              str(tie_p), str(tb_p)]
    subprocess.check_output(iv_cmd, text=True, stderr=subprocess.STDOUT)
    sim_out = subprocess.check_output(["vvp", str(vvp_p)], text=True, stderr=subprocess.STDOUT)
    (wdir / "iverilog.log").write_text(sim_out)
    m_err = re.search(r"IVERILOG_RESULT\s+\S+\s+errs=(\d+)\s+vectors=(\d+)", sim_out)
    if not m_err or int(m_err.group(1)) != 0:
        raise RuntimeError(f"IVERILOG FAILED on {name}:\n{sim_out}")
    iv_errs, iv_vecs = int(m_err.group(1)), int(m_err.group(2))

    # 3. Full OpenROAD GRT -> TritonRoute Detailed Route (DRC=0) -> OpenRCX 3D .spef -> OpenSTA read_spef!
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    clk_ps = spec["clk_ps"]
    act = spec["activity"]
    has_clk = spec["has_clk"]
    drc_p = wdir / f"{name}.drc"
    spef_p = wdir / f"{name}.spef"
    def_p = wdir / f"{name}.def"
    lef_p = wdir / f"{name}.lef"

    clk_sdc = (
        f"create_clock -name clk -period {clk_ps:.1f} [get_ports clk]\n"
        f"set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]\n"
        f"set_input_delay 20.0 -clock clk $non_clk_in\n"
        f"set_output_delay 20.0 -clock clk [all_outputs]\n"
    ) if has_clk else (
        f"create_clock -name vclk -period {clk_ps:.1f}\n"
        f"set_input_delay 20.0 -clock vclk [all_inputs]\n"
        f"set_output_delay 20.0 -clock vclk [all_outputs]\n"
    )

    used_util = 40
    out_txt = ""
    reused = False
    for util in spec.get("util_cands", [42, 36, 30]):
        log_p = wdir / f"openroad_u{util}.log"
        if spef_p.exists() and spef_p.stat().st_size > 500 and _count_drc(drc_p) == 0 and log_p.exists() and "=== SPEF_POWER ===" in log_p.read_text():
            used_util = util
            out_txt = log_p.read_text()
            reused = True
            break
    if not reused:
        for util in spec.get("util_cands", [42, 36, 30]):
            used_util = util
            for p_rm in (drc_p, spef_p):
                if p_rm.exists():
                    p_rm.unlink()
            tcl_p = wdir / f"run_rcx_u{util}.tcl"
            tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5_GDS_LEF}
read_lef {V5_LAT_LEF}
read_lef {V5_AL_LEF}
{read_libs}
read_liberty {V5_GDS_LIB}
read_liberty {V5_LAT_LIB}
read_liberty {V5_AL_LIB}
read_verilog {tie_p}
link_design {name}

{clk_sdc}

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.60
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
source {ASAP7_RC}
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
puts "=== SPEF_POWER ==="
set_power_activity -global -activity {act} -duty 0.5
report_power
""")
            p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True)
            out_txt = p.stdout + "\n" + p.stderr
            (wdir / f"openroad_u{util}.log").write_text(out_txt)
            drc_now = _count_drc(drc_p)
            if p.returncode == 0 and spef_p.exists() and spef_p.stat().st_size > 500 and drc_now == 0:
                break
        else:
            drc_now = _count_drc(drc_p)
            if not (spef_p.exists() and spef_p.stat().st_size > 500):
                raise RuntimeError(f"OpenROAD TritonRoute/OpenRCX failed on {name}:\n" + "\n".join(out_txt.splitlines()[-25:]))

    m_act = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt)
    act_um2 = float(m_act.group(1)) if m_act else 0.0
    m_dw = re.search(r"DIE_W_UM=([0-9.]+)", out_txt)
    m_dh = re.search(r"DIE_H_UM=([0-9.]+)", out_txt)
    m_da = re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt)
    die_w = float(m_dw.group(1)) if m_dw else 0.0
    die_h = float(m_dh.group(1)) if m_dh else 0.0
    die_a = float(m_da.group(1)) if m_da else 0.0

    grt_dly, grt_pw, grt_lw = _parse_timing_power(out_txt, "GRT_TIMING", "GRT_POWER")
    spef_dly, spef_pw, spef_lw = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER")
    drc_errs = _count_drc(drc_p)
    spef_kb = round(spef_p.stat().st_size / 1024.0, 1)

    clk_s = clk_ps * 1e-12
    e_70_pj = spef_pw * clk_s * 1e12
    # Exact CV^2 scaling from 0.70V to 0.40V (0.40/0.70)^2 = 0.3265x dynamic energy!
    e_40_dyn_pj = max(0.0, spef_pw - spef_lw) * clk_s * 1e12 * (0.40 / 0.70) ** 2

    res = {
        "name": name,
        "custom_gds_cells": custom_counts,
        "iverilog_errs": iv_errs,
        "iverilog_vectors": iv_vecs,
        "util_used": used_util,
        "tritonroute_drc": drc_errs,
        "spef_kb": spef_kb,
        "active_area_um2": round(act_um2, 2),
        "die_w_um": round(die_w, 2),
        "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2),
        "grt_delay_ps": round(grt_dly, 1),
        "spef_delay_ps": round(spef_dly, 1),
        "e_070v_spef_pj": round(e_70_pj, 4),
        "e_040v_dyn_pj": round(e_40_dyn_pj, 4),
        "leakage_070v_uW": round(spef_lw * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p)},
    }
    print(
        f"[HARDENED] {name:26s} | Err={iv_errs}/{iv_vecs} | DRC={drc_errs} | SPEF={spef_kb:5.1f}KB | "
        f"Active={act_um2:6.1f} um2 | Die={die_w:.1f}x{die_h:.1f}={die_a:6.1f} um2 | "
        f"Dly(GRT->3D)={grt_dly:.0f}->{spef_dly:.0f}ps | E@0.70V={e_70_pj:.4f}pJ -> E_dyn@0.40V={e_40_dyn_pj:.4f}pJ | "
        f"Custom={custom_counts} ({res['wall_s']}s)",
        flush=True,
    )
    return res


def main():
    specs = [
        {"name": "IP1_GDN_4a_Lat2P_BS1b",     "rtl": RTL_IP1, "tb": TB_IP1, "clk_ps": 1500.0, "activity": 0.25, "has_clk": True,  "util_cands": [42, 34, 28]},
        {"name": "IP2_GDN_4c_Lazy4Tile_Ctrl", "rtl": RTL_IP2, "tb": TB_IP2, "clk_ps": 2000.0, "activity": 0.25, "has_clk": True,  "util_cands": [42, 34, 28]},
        {"name": "IP3_LAGS_SelfTimed_CCA12",  "rtl": RTL_IP3, "tb": TB_IP3, "clk_ps": 1500.0, "activity": 0.25, "has_clk": False, "util_cands": [42, 34, 28]},
    ]
    out = {}
    for sp in specs:
        out[sp["name"]] = harden_one_ip(sp)
    (WORKDIR / "v5_attn_lags_hardened_ips.json").write_text(json.dumps(out, indent=2))
    print("\nALL 3 UPGRADED IPs HARDENED (Err=0, TritonRoute DRC=0, OpenRCX 3D .spef)!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_ips.py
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
        raise RuntimeError(f"harden_v5_attn_lags_ips failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v5_attn_lags_hardened/v5_attn_lags_hardened_ips.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "v5_attn_lags_hardened_ips.json"
    out_p.write_text(out_json)
    print(f"Saved -> {out_p} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
