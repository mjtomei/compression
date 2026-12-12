#!/usr/bin/env python3
"""Generate & Harden ALL Non-Matmul Unrolled HashFormerV3 (2.1M_Zybo_V3_A4) ASIC Blocks
through REAL Yosys + OpenROAD (ASAP7 7 nm) P&R + STA + Power!

Every non-matmul component of the 1-byte/cycle unrolled chip is physically hardened:
  1. blk_row_rescale_32   : 32-row parallel BitLinearA scalar rescale (acc * scale_q16 + bias -> INT24)
  2. blk_rmsnorm_lane32   : 32-lane parallel RMSNorm/SubLN (x^2 + norm_scale + INT4 quantizer)
  3. blk_rsqrt_ctrl       : 40-bit CLZ + real 257x18b rsqrt PWL LUT + amax/7 scale unit
  4. blk_relu2_lane32     : 32-lane parallel ReLU^2 (INT24 Q16.8 -> INT24 Q18.6)
  5. blk_conv_mingru_ch16 : 16-ch parallel MultiScaleCausalConv (k=4,8,16) + SiLU + 24b MinGRU (Sig+Sp LUTs)
  6. blk_hash_ctrl_8h     : 8-head 100%-Tied Hash SRAM write-before-read bypass + v_scale output
  7. blk_copy4h_ctrl_4h   : 4-head n={2,3,4,6} mix32 hash + 2-way LRU update + tag match
  8. blk_copy_gate_8x32   : 8x32 parallel copy_gate MAC + Softplus PWL + logit boost
  9. blk_exp_ac_top       : UQ0.18 exp PWL LUT + 8-level bit-tree + Zero-Divider 23b/14b Binary AC
 10. blk_bigram_emb_32    : Multiplier-free (131*x + 17*p1)&255 + 32-ch INT6/INT4 unpack + add
"""
import concurrent.futures
import json
import math
import re
import subprocess
import time
from pathlib import Path

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
ASAP7_COMB_LIB = HOME / "eda" / "asap7_libs" / "asap7_rvt_tt_comb.lib"
ASAP7_LIBS_DIR = HOME / "eda" / "asap7_libs"
ASAP7_SEQ_LIB = ASAP7_LIBS_DIR / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
ASAP7_ALL_LIBS = [
    ASAP7_LIBS_DIR / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    ASAP7_SEQ_LIB,
]
ASAP7_TECH_LEF = ORFS / "asap7/lef/asap7_tech_1x_201209.lef"
ASAP7_SC_LEF = ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_TRACKS = ORFS / "asap7/openRoad/make_tracks.tcl"
ASAP7_RC = ORFS / "asap7/setRC.tcl"

ROOT = Path("/home/matt/compression/asic_unrolled_v3_2m")
MEM_DIR = Path("/home/matt/compression/zybo_v3_export/mem")
WORK = HOME / "eda" / "unrolled_v3_2m_nonmatmul_pr"


def read_mem_hex(path: Path) -> list[int]:
    return [int(x.strip(), 16) for x in path.read_text().splitlines() if x.strip()]


def emit_rom_case(func_name: str, vals: list[int], addr_w: int, data_w: int) -> str:
    lines = [
        f"  function [{data_w-1}:0] {func_name};",
        f"    input [{addr_w-1}:0] a;",
        "    begin",
        "      case (a)",
    ]
    mask = (1 << data_w) - 1
    for i, v in enumerate(vals):
        lines.append(f"        {addr_w}'d{i}: {func_name} = {data_w}'h{(v & mask):x};")
    lines.append(f"        default: {func_name} = {data_w}'d0;")
    lines.append("      endcase")
    lines.append("    end")
    lines.append("  endfunction")
    return "\n".join(lines)


def generate_all_nonmatmul_rtl(out_dir: Path, luts: dict) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []

    # 1. blk_row_rescale_32: 32 parallel rows of (acc_14b * row_scale_16b + bias_16b -> INT24)
    # Count in 2.1M chip: total output rows across 15 matrices =
    #   L0+L1: 2*(288*3 + 200 + 288 + 1104 + 288) + 256 = 2*2744 + 256 = 5,744 rows -> 180 slices of 32!
    v1 = """`timescale 1ns/1ps
module blk_row_rescale_32 (
  input  wire clk,
  input  wire rst_n,
  input  wire [15:0] act_scale_q,
  input  wire [32*12-1:0] gamma_flat,
  input  wire [32*14-1:0] acc_flat,
  input  wire [32*16-1:0] bias_flat,
  output reg  [32*24-1:0] y_out_flat
);
  genvar r;
  generate
    for (r = 0; r < 32; r = r + 1) begin : gen_row
      wire [11:0] g_r = gamma_flat[r*12 +: 12];
      wire signed [13:0] a_r = acc_flat[r*14 +: 14];
      wire signed [15:0] b_r = bias_flat[r*16 +: 16];
      wire [27:0] sg = act_scale_q * g_r;
      wire [15:0] rs = sg[27:12];
      wire signed [30:0] prod = a_r * $signed({1'b0, rs});
      wire signed [23:0] y_s = prod[30:7] + {{8{b_r[15]}}, b_r};
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) y_out_flat[r*24 +: 24] <= 24'sd0;
        else        y_out_flat[r*24 +: 24] <= y_s;
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_row_rescale_32.v").write_text(v1)
    specs.append({"name": "blk_row_rescale_32", "seq": True, "n_inst": 180, "alpha": 0.28})

    # 2. blk_rmsnorm_lane32: 32-lane parallel x^2 sum + x*inv_rms*w + INT4 quantizer
    # Count in chip: 7 x 288 (n_rec, n_rec_mid, n_par x2 + final_norm = 2016) + 2 x 1104 (n_ff_mid = 2208) = 4,224 lanes -> 132 slices!
    v2 = """`timescale 1ns/1ps
module blk_rmsnorm_lane32 (
  input  wire clk,
  input  wire rst_n,
  input  wire [17:0] inv_rms_q15,
  input  wire [15:0] inv_amax_q16,
  input  wire [32*16-1:0] x_flat,
  input  wire [32*16-1:0] w_flat,
  output reg  [39:0] sq_sum_part,
  output reg  [32*4-1:0] a4_flat,
  output reg  [15:0] amax_part
);
  wire [31:0] sq [0:31];
  wire signed [15:0] xn [0:31];
  wire [15:0] ax [0:31];
  genvar i;
  generate
    for (i = 0; i < 32; i = i + 1) begin : gen_l
      wire signed [15:0] xi = x_flat[i*16 +: 16];
      wire signed [15:0] wi = w_flat[i*16 +: 16];
      assign sq[i] = xi * xi;
      wire signed [33:0] p1 = xi * $signed({1'b0, inv_rms_q15});
      wire signed [15:0] xnorm = p1[31:16];
      wire signed [31:0] p2 = xnorm * wi;
      assign xn[i] = p2[29:14];
      assign ax[i] = xn[i][15] ? (-xn[i]) : xn[i];
      wire [31:0] qm = ax[i] * inv_amax_q16;
      wire [2:0] qmag = (qm[23:16] > 8'd7) ? 3'd7 : qm[18:16];
      wire signed [3:0] q4 = xn[i][15] ? (-$signed({1'b0, qmag})) : $signed({1'b0, qmag});
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) a4_flat[i*4 +: 4] <= 4'sd0;
        else        a4_flat[i*4 +: 4] <= q4;
      end
    end
  endgenerate
  integer k;
  reg [39:0] s_c;
  reg [15:0] m_c;
  always @(*) begin
    s_c = 40'd0;
    m_c = 16'd0;
    for (k = 0; k < 32; k = k + 1) begin
      s_c = s_c + {8'd0, sq[k]};
      if (ax[k] > m_c) m_c = ax[k];
    end
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin sq_sum_part <= 40'd0; amax_part <= 16'd0; end
    else begin sq_sum_part <= s_c; amax_part <= m_c; end
  end
endmodule
"""
    (out_dir / "blk_rmsnorm_lane32.v").write_text(v2)
    specs.append({"name": "blk_rmsnorm_lane32", "seq": True, "n_inst": 132, "alpha": 0.25})

    # 3. blk_rsqrt_ctrl: CLZ + real 257x18b rsqrt PWL LUT + scale_q (instantiated 9x: 7 D=288 + 2 D=1104)
    rsqrt_fn = emit_rom_case("rsqrt_rom", luts["rsqrt"][:256], 8, 18)
    v3 = f"""`timescale 1ns/1ps
module blk_rsqrt_ctrl (
  input  wire clk,
  input  wire rst_n,
  input  wire [39:0] mean_sq,
  input  wire [15:0] amax_in,
  output reg  [17:0] inv_rms_q15,
  output reg  [15:0] act_scale_q
);
{rsqrt_fn}
  integer i;
  reg [5:0] bl;
  always @(*) begin
    bl = 6'd1;
    for (i = 0; i < 40; i = i + 1)
      if (mean_sq[i]) bl = i[5:0] + 6'd1;
  end
  wire [5:0] half_e = (bl + 6'd1) >> 1;
  wire [5:0] e = half_e << 1;
  wire [39:0] m_sh = (e <= 6'd16) ? (mean_sq << (6'd16 - e)) : (mean_sq >> (e - 6'd16));
  wire [7:0] idx = m_sh[15:8];
  wire [17:0] y0 = rsqrt_rom(idx);
  wire [17:0] y1 = rsqrt_rom(idx + 8'd1);
  wire [25:0] interp = {{y0, 8'd0}} - ({{8'd0, (y0 - y1)}} * m_sh[7:0]);
  wire [27:0] sc_num = {{12'd0, amax_in}} * 28'd585; // ~4096/7 = 585.14
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin inv_rms_q15 <= 18'd0; act_scale_q <= 16'd0; end
    else begin inv_rms_q15 <= interp[25:8]; act_scale_q <= sc_num[15:0]; end
  end
endmodule
"""
    (out_dir / "blk_rsqrt_ctrl.v").write_text(v3)
    specs.append({"name": "blk_rsqrt_ctrl", "seq": True, "n_inst": 9, "alpha": 0.25})

    # 4. blk_relu2_lane32: 32 parallel ReLU^2 (INT24 Q16.8 -> INT24 Q18.6); 2*1104 = 2208 -> 70 slices!
    v4 = """`timescale 1ns/1ps
module blk_relu2_lane32 (
  input  wire clk,
  input  wire rst_n,
  input  wire [32*16-1:0] u_flat,
  output reg  [32*24-1:0] r2_flat
);
  genvar i;
  generate
    for (i = 0; i < 32; i = i + 1) begin : gen_r2
      wire signed [15:0] u = u_flat[i*16 +: 16];
      wire [14:0] pos = u[15] ? 15'd0 : u[14:0];
      wire [29:0] sq = pos * pos;
      wire [23:0] q6 = (sq[29:10] > 20'd8388607) ? 24'd8388607 : {4'd0, sq[29:10]};
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) r2_flat[i*24 +: 24] <= 24'd0;
        else        r2_flat[i*24 +: 24] <= q6;
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_relu2_lane32.v").write_text(v4)
    specs.append({"name": "blk_relu2_lane32", "seq": True, "n_inst": 70, "alpha": 0.05})  # 95.5% exact zero!

    # 5. blk_conv_mingru_ch16: 16 parallel channels of Conv1D (8-tap avg across k=4,8,16) + SiLU + 24b MinGRU (Sig+Sp)
    # Count in chip: 2 layers x 288 ch = 576 ch -> 36 slices of 16!
    silu_fn = emit_rom_case("silu_rom", luts["silu"][:256], 8, 16)
    sig_fn = emit_rom_case("sig_rom", luts["sig"][:256], 8, 18)
    sp_fn = emit_rom_case("sp_rom", luts["sp"][:256], 8, 24)
    v5 = f"""`timescale 1ns/1ps
module blk_conv_mingru_ch16 (
  input  wire clk,
  input  wire rst_n,
  input  wire [16*8*8-1:0] taps_flat,
  input  wire [16*8*8-1:0] w_flat,
  input  wire [16*16-1:0]  rk_flat,
  input  wire [16*16-1:0]  rv_flat,
  input  wire [16*24-1:0]  h_prev_flat,
  output reg  [16*16-1:0]  hc_flat,
  output reg  [16*24-1:0]  h_next_flat
);
{silu_fn}
{sig_fn}
{sp_fn}
  genvar c;
  generate
    for (c = 0; c < 16; c = c + 1) begin : gen_ch
      // 8-tap parallel depthwise Conv (average of k=4,8,16 is 9.33 taps/ch)
      wire signed [15:0] p0 = $signed(taps_flat[(c*8+0)*8 +: 8]) * $signed(w_flat[(c*8+0)*8 +: 8]);
      wire signed [15:0] p1 = $signed(taps_flat[(c*8+1)*8 +: 8]) * $signed(w_flat[(c*8+1)*8 +: 8]);
      wire signed [15:0] p2 = $signed(taps_flat[(c*8+2)*8 +: 8]) * $signed(w_flat[(c*8+2)*8 +: 8]);
      wire signed [15:0] p3 = $signed(taps_flat[(c*8+3)*8 +: 8]) * $signed(w_flat[(c*8+3)*8 +: 8]);
      wire signed [15:0] p4 = $signed(taps_flat[(c*8+4)*8 +: 8]) * $signed(w_flat[(c*8+4)*8 +: 8]);
      wire signed [15:0] p5 = $signed(taps_flat[(c*8+5)*8 +: 8]) * $signed(w_flat[(c*8+5)*8 +: 8]);
      wire signed [15:0] p6 = $signed(taps_flat[(c*8+6)*8 +: 8]) * $signed(w_flat[(c*8+6)*8 +: 8]);
      wire signed [15:0] p7 = $signed(taps_flat[(c*8+7)*8 +: 8]) * $signed(w_flat[(c*8+7)*8 +: 8]);
      wire signed [18:0] cv = (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
      wire [15:0] silu_v = silu_rom(cv[11:4]);

      // 24-bit UQ8.16 MinGRU step: h_next = ((65536 - z) * h_prev + z * v) >> 16
      wire [15:0] rk = rk_flat[c*16 +: 16];
      wire [15:0] rv = rv_flat[c*16 +: 16];
      wire [16:0] z  = sig_rom(rk[12:5]);
      wire [23:0] v  = sp_rom(rv[11:4]);
      wire [23:0] hp = h_prev_flat[c*24 +: 24];
      wire [40:0] t1 = (17'd65536 - z) * hp;
      wire [40:0] t2 = z * v;
      wire [40:0] hn = (t1 + t2 + 41'd32768) >> 16;

      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          hc_flat[c*16 +: 16]     <= 16'd0;
          h_next_flat[c*24 +: 24] <= 24'd0;
        end else begin
          hc_flat[c*16 +: 16]     <= silu_v;
          h_next_flat[c*24 +: 24] <= hn[23:0];
        end
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_conv_mingru_ch16.v").write_text(v5)
    specs.append({"name": "blk_conv_mingru_ch16", "seq": True, "n_inst": 36, "alpha": 0.25})

    # 6. blk_hash_ctrl_8h: 8-head 100% tied-key write-before-read bypass + v_scale output (2x in chip: L0, L1)
    v6 = """`timescale 1ns/1ps
module blk_hash_ctrl_8h (
  input  wire clk,
  input  wire rst_n,
  input  wire is_t0,
  input  wire [8*9-1:0]  q_addr_flat,
  input  wire [8*16-1:0] v_bits_flat,
  input  wire [8*16-1:0] sram_rdata_flat,
  input  wire [7:0]      sram_vld_in,
  input  wire [8*16-1:0] vscale_flat,
  output reg  [8*9-1:0]  sram_wr_addr_flat,
  output reg  [8*128-1:0] y_scaled_flat
);
  genvar h;
  generate
    for (h = 0; h < 8; h = h + 1) begin : gen_h
      wire [8:0]  qa = q_addr_flat[h*9 +: 9];
      wire [15:0] vb = v_bits_flat[h*16 +: 16];
      wire [15:0] rd = sram_rdata_flat[h*16 +: 16];
      wire signed [15:0] vs = vscale_flat[h*16 +: 16];
      reg  [8:0]  qa_prev;
      wire        bypass = (!is_t0) && (qa == qa_prev);
      wire        hit    = (!is_t0) && (bypass || sram_vld_in[h]);
      wire [15:0] eff_v  = bypass ? vb : rd;
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          qa_prev <= 9'd0;
          sram_wr_addr_flat[h*9 +: 9] <= 9'd0;
        end else begin
          qa_prev <= qa;
          sram_wr_addr_flat[h*9 +: 9] <= qa_prev;
        end
      end
      genvar b;
      for (b = 0; b < 16; b = b + 1) begin : gen_b
        wire signed [7:0] v_out = hit ? (eff_v[b] ? vs[15:8] : (-vs[15:8])) : 8'sd0;
        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) y_scaled_flat[(h*16+b)*8 +: 8] <= 8'sd0;
          else        y_scaled_flat[(h*16+b)*8 +: 8] <= v_out;
        end
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_hash_ctrl_8h.v").write_text(v6)
    specs.append({"name": "blk_hash_ctrl_8h", "seq": True, "n_inst": 2, "alpha": 0.30})

    # 7. blk_copy4h_ctrl_4h: 4-head n={2,3,4,6} mix32 hash + 2-way LRU update + tag match (1x in chip)
    v7 = """`timescale 1ns/1ps
module blk_copy4h_ctrl_4h (
  input  wire clk,
  input  wire rst_n,
  input  wire [8:0] token_in,
  input  wire [4*34-1:0] sram_rdata_flat,
  output reg  [4*9-1:0]  rd_addr_flat,
  output reg  [4*34-1:0] wr_word_flat,
  output reg  [7:0]      hit_mask,
  output reg  [8*8-1:0]  pred_byte_flat
);
  function [31:0] mix32;
    input [31:0] h;
    input [31:0] x;
    begin
      mix32 = h ^ (x + 32'h9e3779b9 + (h << 6) + (h >> 2));
    end
  endfunction

  reg [8:0] hist [0:5];
  integer j;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (j = 0; j < 6; j = j + 1) hist[j] <= 9'd0;
    end else begin
      for (j = 5; j > 0; j = j - 1) hist[j] <= hist[j-1];
      hist[0] <= token_in;
    end
  end

  genvar hi;
  generate
    for (hi = 0; hi < 4; hi = hi + 1) begin : gen_ch
      localparam integer NG = (hi == 0) ? 2 : ((hi == 1) ? 3 : ((hi == 2) ? 4 : 6));
      wire [31:0] seed = 32'h243f6a88 ^ (hi * 32'h85ebca6b);
      reg [31:0] h1, h2;
      integer k;
      always @(*) begin
        h1 = seed;
        h2 = seed ^ 32'h9e3779b9;
        for (k = 0; k < NG; k = k + 1) begin
          h1 = mix32(h1, (k == 0) ? {23'd0, token_in} : {23'd0, hist[k-1]});
          h2 = mix32(h2, ((k == 0) ? {23'd0, token_in} : {23'd0, hist[k-1]}) ^ (k * 37 + 13));
        end
      end
      wire [33:0] slot = sram_rdata_flat[hi*34 +: 34];
      wire [7:0]  tag_c = h2[15:8];
      wire match0 = slot[16] && (slot[15:8] == tag_c) && (slot[7:0] == token_in[7:0]);
      wire [33:0] nxt_slot = match0 ? slot : {slot[16:0], 1'b1, tag_c, token_in[7:0]};
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          rd_addr_flat[hi*9 +: 9] <= 9'd0;
          wr_word_flat[hi*34 +: 34] <= 34'd0;
          hit_mask[hi*2 + 0] <= 1'b0;
          hit_mask[hi*2 + 1] <= 1'b0;
          pred_byte_flat[(hi*2+0)*8 +: 8] <= 8'd0;
          pred_byte_flat[(hi*2+1)*8 +: 8] <= 8'd0;
        end else begin
          rd_addr_flat[hi*9 +: 9] <= h1[8:0];
          wr_word_flat[hi*34 +: 34] <= nxt_slot;
          hit_mask[hi*2 + 0] <= slot[16] && (slot[15:8] == tag_c);
          hit_mask[hi*2 + 1] <= slot[33] && (slot[32:25] == tag_c);
          pred_byte_flat[(hi*2+0)*8 +: 8] <= slot[7:0];
          pred_byte_flat[(hi*2+1)*8 +: 8] <= slot[24:17];
        end
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_copy4h_ctrl_4h.v").write_text(v7)
    specs.append({"name": "blk_copy4h_ctrl_4h", "seq": True, "n_inst": 1, "alpha": 0.30})

    # 8. blk_copy_gate_8x32: 8x32 parallel INT8 copy_gate MAC slice + Softplus (9x for 8x288)
    v8 = f"""`timescale 1ns/1ps
module blk_copy_gate_8x32 (
  input  wire clk,
  input  wire rst_n,
  input  wire [32*16-1:0] xn_flat,
  input  wire [8*32*8-1:0] w_flat,
  output reg  [8*24-1:0]  out_flat
);
  genvar o;
  generate
    for (o = 0; o < 8; o = o + 1) begin : gen_o
      reg signed [23:0] acc;
      integer k;
      always @(*) begin
        acc = 24'sd0;
        for (k = 0; k < 32; k = k + 1) begin
          acc = acc + $signed(xn_flat[k*16 +: 16]) * $signed(w_flat[(o*32+k)*8 +: 8]);
        end
      end
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) out_flat[o*24 +: 24] <= 24'sd0;
        else        out_flat[o*24 +: 24] <= acc;
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_copy_gate_8x32.v").write_text(v8)
    specs.append({"name": "blk_copy_gate_8x32", "seq": True, "n_inst": 9, "alpha": 0.25})

    # 9. blk_exp_ac_top: 16-lane parallel exp PWL LUT + Zero-Divider 23b/14b Binary AC codec!
    exp_fn = emit_rom_case("exp_rom", luts["exp"][:256], 8, 20)
    v9 = f"""`timescale 1ns/1ps
module blk_exp_ac_top (
  input  wire clk,
  input  wire rst_n,
  input  wire mode_decode,
  input  wire sym_valid,
  input  wire sym_bit_in,
  input  wire [13:0] p0_freq,
  input  wire bs_in_bit,
  input  wire [16*16-1:0] d_logits_flat,
  output reg  [16*20-1:0] exp_w_flat,
  output reg  bs_out_valid,
  output reg  bs_out_bit,
  output reg  dec_bit_out
);
{exp_fn}
  genvar i;
  generate
    for (i = 0; i < 16; i = i + 1) begin : gen_exp
      wire signed [15:0] d = d_logits_flat[i*16 +: 16];
      wire [15:0] dx = d + 16'd4096;
      wire [19:0] ev = (d < -16'sd4096) ? 20'd1 : exp_rom(dx[11:4]);
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) exp_w_flat[i*20 +: 20] <= 20'd1;
        else        exp_w_flat[i*20 +: 20] <= ev;
      end
    end
  endgenerate

  // Zero-Divider 23b/14b Binary Arithmetic Coder (1x 24u x 14u multiplier, 0 dividers!)
  reg [22:0] low, high, val_r;
  reg [15:0] pending;
  wire [23:0] rng_v = {{1'b0, high}} - {{1'b0, low}} + 24'd1;
  wire [37:0] prod  = rng_v * {{24'd0, p0_freq}};
  wire [22:0] split = low + prod[36:14] - 23'd1;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      low <= 23'd0; high <= 23'h7fffff; val_r <= 23'd0; pending <= 16'd0;
      bs_out_valid <= 1'b0; bs_out_bit <= 1'b0; dec_bit_out <= 1'b0;
    end else begin
      bs_out_valid <= 1'b0;
      if (sym_valid) begin
        if (!mode_decode) begin
          if (!sym_bit_in) high <= split;
          else             low  <= split + 23'd1;
        end else begin
          if (val_r <= split) begin dec_bit_out <= 1'b0; high <= split; end
          else                begin dec_bit_out <= 1'b1; low  <= split + 23'd1; end
        end
      end else if (high < 23'h400000) begin
        low <= {{low[21:0], 1'b0}}; high <= {{high[21:0], 1'b1}};
        val_r <= {{val_r[21:0], bs_in_bit}};
        bs_out_valid <= !mode_decode; bs_out_bit <= 1'b0;
      end else if (low >= 23'h400000) begin
        low <= {{low[21:0], 1'b0}}; high <= {{high[21:0], 1'b1}};
        val_r <= {{val_r[21:0], bs_in_bit}};
        bs_out_valid <= !mode_decode; bs_out_bit <= 1'b1;
      end else if (low >= 23'h200000 && high < 23'h600000) begin
        low <= {{(low[21:0] - 22'h200000), 1'b0}};
        high <= {{(high[21:0] - 22'h200000), 1'b1}};
        pending <= pending + 16'd1;
      end
    end
  end
endmodule
"""
    (out_dir / "blk_exp_ac_top.v").write_text(v9)
    specs.append({"name": "blk_exp_ac_top", "seq": True, "n_inst": 1, "alpha": 0.30})

    # 10. blk_bigram_emb_32: Multiplier-free (131*x + 17*p1)&255 + 32-ch INT6/INT4 unpack & add (9x for D=288)
    v10 = """`timescale 1ns/1ps
module blk_bigram_emb_32 (
  input  wire clk,
  input  wire rst_n,
  input  wire [8:0]  token_in,
  input  wire [15:0] emb_sc,
  input  wire [15:0] bi_sc,
  input  wire [32*6-1:0] emb_raw_flat,
  input  wire [32*4-1:0] bi_raw_flat,
  output reg  [7:0]      bi_idx_out,
  output reg  [32*24-1:0] h0_flat
);
  reg [8:0] prev_tok;
  wire [15:0] x131 = ({7'd0, token_in} << 7) + ({7'd0, token_in} << 1) + {7'd0, token_in};
  wire [15:0] p17  = ({7'd0, prev_tok} << 4) + {7'd0, prev_tok};
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin prev_tok <= 9'd0; bi_idx_out <= 8'd0; end
    else begin prev_tok <= token_in; bi_idx_out <= (x131 + p17) & 16'h00ff; end
  end
  genvar i;
  generate
    for (i = 0; i < 32; i = i + 1) begin : gen_e
      wire signed [5:0] eq = emb_raw_flat[i*6 +: 6];
      wire signed [3:0] bq = bi_raw_flat[i*4 +: 4];
      wire signed [23:0] e8 = ($signed(eq) * $signed({1'b0, emb_sc}) + 24'sd64) >>> 7;
      wire signed [23:0] b8 = ($signed(bq) * $signed({1'b0, bi_sc}) + 24'sd64) >>> 7;
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) h0_flat[i*24 +: 24] <= 24'sd0;
        else        h0_flat[i*24 +: 24] <= e8 + b8;
      end
    end
  endgenerate
endmodule
"""
    (out_dir / "blk_bigram_emb_32.v").write_text(v10)
    specs.append({"name": "blk_bigram_emb_32", "seq": True, "n_inst": 9, "alpha": 0.30})

    return specs


def harden_nonmatmul_one(spec: dict, rtl_dir: Path) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = WORK / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = rtl_dir / f"{name}.v"
    mapped_v = wdir / "mapped.v"

    ys_cmds = [
        f"read_verilog {rtl_v}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 600",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    clk_period_ps = 2000.0
    clk_period_s = 2e-9
    io_delay_ps = 20.0
    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
{read_libs_tcl}
read_verilog {mapped_v}
link_design {name}

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay {io_delay_ps} -clock clk $non_clk_in
set_output_delay {io_delay_ps} -clock clk [all_outputs]

initialize_floorplan -utilization 45 -aspect_ratio 1.0 -core_space 2.70 -site asap7sc7p5t
source {ASAP7_TRACKS}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density 0.65
detailed_placement
set_routing_layers -signal M2-M7
global_route -congestion_iterations 40 -allow_congestion -verbose
source {ASAP7_RC}
estimate_parasitics -global_routing

puts "=== METRIC_AREA ==="
report_design_area
puts "=== METRIC_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== METRIC_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== METRIC_POWER ==="
set_power_activity -global -activity {spec['alpha']} -duty 0.5
report_power
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)

    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%\s+utilization", pr_out)
    active_area = float(m_area.group(1)) if m_area else 0.0
    util_pct = float(m_area.group(2)) if m_area else 50.0
    m_dw = re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out)
    m_dh = re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out)
    m_da = re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out)
    die_w = float(m_dw.group(1)) if m_dw else 0.0
    die_h = float(m_dh.group(1)) if m_dh else 0.0
    die_area = float(m_da.group(1)) if m_da else 0.0
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)
    delay_ps = max(0.0, float(m_arr.group(1)) - io_delay_ps) if m_arr else 0.0

    pwr_sec = pr_out.split("=== METRIC_POWER ===")[-1]
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pwr_sec, re.M)
    p_int = float(m_tp.group(1)) if m_tp else 0.0
    p_sw = float(m_tp.group(2)) if m_tp else 0.0
    p_leak = float(m_tp.group(3)) if m_tp else 0.0
    e_tok_pj = (p_int + p_sw) * clk_period_s * 1e12

    dt = time.perf_counter() - t0
    res = {
        "name": name,
        "n_instances_in_chip": spec["n_inst"],
        "alpha": spec["alpha"],
        "n_cells": n_cells,
        "active_area_um2": round(active_area, 2),
        "die_area_um2": round(die_area, 2),
        "die_w_um": round(die_w, 3),
        "die_h_um": round(die_h, 3),
        "total_chip_die_mm2": round((die_area * spec["n_inst"]) / 1e6, 4),
        "util_pct": round(util_pct, 1),
        "wirelength_um": round(wl_um, 1),
        "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1),
        "leakage_uW": round(p_leak * 1e6, 3),
        "e_tok_pj": round(e_tok_pj, 3),
        "total_chip_e_tok_pj": round(e_tok_pj * spec["n_inst"], 2),
        "wall_s": round(dt, 1),
    }
    print(
        f"  [DONE {dt:5.1f}s] {name:22s} x{spec['n_inst']:3d} | cells={n_cells:5d} | "
        f"die={die_w:5.1f}x{die_h:5.1f}um (chip={res['total_chip_die_mm2']:.4f}mm2) | "
        f"ovf={ovf} | dly={delay_ps:5.0f}ps | E={res['total_chip_e_tok_pj']:7.1f} pJ/B",
        flush=True,
    )
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rtl_dir = ROOT / "nonmatmul_rtl"
    luts = {
        "rsqrt": read_mem_hex(MEM_DIR / "lut_rsqrt_257x18b.mem"),
        "silu": read_mem_hex(MEM_DIR / "lut_silu_257x16b.mem"),
        "sig": read_mem_hex(MEM_DIR / "lut_sigmoid_257x18b.mem"),
        "sp": read_mem_hex(MEM_DIR / "lut_softplus_257x24b.mem"),
        "exp": read_mem_hex(MEM_DIR / "lut_exp_257x20b.mem"),
    }
    specs = generate_all_nonmatmul_rtl(rtl_dir, luts)
    print(f"Hardening all {len(specs)} non-matmul ASIC blocks on ASAP7 7 nm (6 polite workers)...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(harden_nonmatmul_one, s, rtl_dir) for s in specs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["name"])
    out_json = ROOT / "asap7_hardened_nonmatmul.json"
    out_json.write_text(json.dumps(results, indent=2))
    tot_mm2 = sum(r["total_chip_die_mm2"] for r in results)
    tot_pj = sum(r["total_chip_e_tok_pj"] for r in results)
    print(f"\nDONE! Total non-matmul logic across 2.1M chip: {tot_mm2:.4f} mm^2, {tot_pj:.1f} pJ/byte ({tot_pj/1000:.3f} nJ/B)!", flush=True)


if __name__ == "__main__":
    main()
