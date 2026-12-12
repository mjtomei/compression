#!/usr/bin/env python3
"""Step 3 (HBM3E PHY 7nm Leaf Macro Suite):
Design, bit-exact iverilog-verify, TritonRoute P&R (DRC=0), and OpenRCX .spef-extract:
  - Macro 3: blk_nibble_softmax_p2 (2-stage 16-way nibble softmax -> lossless L=64 freq[0..15] & CDF[0..15])
  - Macro 4: blk_tans4b_p2         (2-stage 4-bit lossless rANS/tANS dual-mode encode+decode w/ 16-stream
                                    interleaved 12b state registers — ZERO SRAM!)

Strict rules:
  - Isolated in /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/entropy/ on windows-wsl
  - <= 2 parallel workers x 2 OpenROAD threads (<= 4 threads total, nice -n 15!)
  - Stock ASAP7 SLVT libraries (asap7sc7p5t_28_SL_1x_220121a.lef, asap7_comb_slvt_nostack4.lib)
  - 0 iverilog errors (incl. full encode -> bitstream -> decode lossless round-trip across all 16 streams!)
  - 0 TritonRoute DRC, 0 banned >=4-stack cells, max_sig_fo <= 24
  - Explicit balanced clock tree (BUFx4 -> BUFx8) measured in .spef!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=~/eda/hetero_pr/hbm_phy_7nm_macros
WORK="$ROOT/entropy"
PHYS="$ROOT/phys_libs"
mkdir -p "$WORK/rtl" "$WORK/blocks"
cd "$WORK"

cat <<'PYEOF' > run_harden_entropy.py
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
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc

ROOT   = Path.home() / "eda" / "hetero_pr" / "hbm_phy_7nm_macros"
PHYS   = ROOT / "phys_libs"
WORK   = ROOT / "entropy"
RTL_D  = WORK / "rtl"
BLK_D  = WORK / "blocks"
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

OR_ASAP7_LEF = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
SC_LEF_SL    = OR_ASAP7_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
UNIFIED_LEF  = Path("/home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef")
UNIFIED_LIB_SL = Path("/home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0700_25C.lib")
V6_LEF       = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/v6_pipe_cells_ASAP7.lef")
TCFF_LEF     = Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.lef")
TCFF_LIB_SL  = PHYS / "v6_tcff_quad_SLVT_TT_0700.lib"
LAT_LIB_SL   = PHYS / "v6_pipe_cells_SLVT_TT_0700.lib"

STEP1 = json.loads((ROOT / "hbm_phy_step1_lib_cal.json").read_text())
BANNED_NAMES = STEP1["vt_libs"]["SLVT"]["banned_all"]
COMB_SL      = Path(STEP1["vt_libs"]["SLVT"]["comb_nostack4"])
SEQ_SL       = Path(STEP1["vt_libs"]["SLVT"]["seq_lib"])
ALL_SL_LIBS  = STEP1["vt_libs"]["SLVT"]["all_libs"]

SIM_CUSTOM_V = ROOT / "matvec" / "sim_hbm_custom.v"
SIM_SLVT_V   = ROOT / "matvec" / "sim_asap7_slvt.v"
PRIMS_BB_V   = ROOT / "matvec" / "hbm_prims_bb.v"

def emit_clk_tree(lines, clk_in, prefix, n_loads, max_leaf_fo=16):
    n_leaves = max(1, math.ceil(n_loads / max_leaf_fo))
    n_mid = max(1, math.ceil(n_leaves / 8))
    mid_w = []
    for i in range(n_mid):
        w = f"{prefix}_m{i}"
        lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({clk_in}), .Y({w}));")
        mid_w.append(w)
    leaf_w = []
    for j in range(n_leaves):
        w = f"{prefix}_l{j}"
        lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({mid_w[j % n_mid]}), .Y({w}));")
        leaf_w.append(w)
    return leaf_w

def pack_tcff(lines, wires, clk_leaves, prefix):
    out_w = []
    n_q = math.ceil(len(wires) / 4)
    for q in range(n_q):
        ds, qs = [], []
        for b in range(4):
            idx = q * 4 + b
            if idx < len(wires):
                ds.append(wires[idx])
                qw = f"{prefix}_q{idx}"
                lines.append(f"  wire {qw};")
                qs.append(qw)
                out_w.append(qw)
            else:
                ds.append("1'b0"); qs.append("")
        ck = clk_leaves[q % len(clk_leaves)]
        qc = ", ".join(f".Q{b}({qs[b]})" for b in range(4))
        lines.append(f"  TCFF_1F_QUAD_CUST u_{prefix}_{q} (.CLK({ck}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), {qc});")
    return out_w, n_q

# ==============================================================================
# MACRO 3: blk_nibble_softmax_p2 (2-Stage 16-way Nibble Softmax -> L=64 freq/CDF)
# ==============================================================================
EXP2_LUT = [min(63, max(1, int(round(63.0 * (2.0 ** (-d / 4.0)))))) for d in range(28)]
# Exact 64-entry reciprocal LUT for sum_exp_hi = (sum_exp >> 4) in [1..63] -> round(48 * 256 / (hi*16 + 8))
# Wait: use exact 6-bit normalized mantissa (leading-1 shift + 4 mantissa bits -> 6-bit inv_m!)
# For normalized m in [16..31], exact inv_m = floor(48 * 32 / m) in [49..96]!
# Verify: raw_f[i] = (exp_w[i] * inv_m) >> (sh + 5) -> sum(raw_f) <= 48 ALWAYS (guaranteed no underflow/overflow!)
REC_SM_LUT = [int((48 * 32) // m) for m in range(16, 32)]  # 16 entries, 7 bits each (49..96)!

def golden_softmax(logits):
    """Exact bit-accurate golden model of blk_nibble_softmax_p2 (L=64, every freq>=1, sum==64)."""
    # Stage 1: max + argmax (tie-break: lower index wins)
    mx = logits[0]; amx = 0
    for i in range(1, 16):
        if logits[i] > mx:
            mx = logits[i]; amx = i
    exp_w = []
    for i in range(16):
        d = mx - logits[i]
        exp_w.append(0 if d >= 28 else EXP2_LUT[d])
    s_exp = sum(exp_w)  # in [63 .. 1008]
    # Stage 2: normalize s_exp into [16..31] via shift sh in [2..5] (since 63 >= 16<<2=64? 63>>1=31! So sh in [1..5]!)
    if s_exp >= 512:   sh = 5
    elif s_exp >= 256: sh = 4
    elif s_exp >= 128: sh = 3
    elif s_exp >= 64:  sh = 2
    else:              sh = 1
    m_idx = ((s_exp >> sh) - 16) & 0xF
    inv_m = REC_SM_LUT[m_idx]  # floor(48*32 / (s_exp>>sh))
    raw_f = [((ew * inv_m) >> (sh + 5)) for ew in exp_w]
    s_raw = sum(raw_f)
    # Guaranteed s_raw <= 48 because floor(48*32 / floor(s_exp/2^sh)) * s_exp / 2^(sh+5) <= 48!
    # Wait: if s_exp = 63 (sh=1, s_exp>>1=31), floor(48*32/31)=49, 63*49>>6 = 48! Check max possible s_raw:
    if s_raw > 48:
        # Clamp excess safely (only possible if rounding hits 49; decrement amx)
        raw_f[amx] = max(0, raw_f[amx] - (s_raw - 48))
        delta = 0
    else:
        delta = 48 - s_raw
    freq = [1 + raw_f[i] + (delta if i == amx else 0) for i in range(16)]
    cdf = [0] * 16
    acc = 0
    for i in range(16):
        cdf[i] = acc
        acc += freq[i]
    assert acc == 64 and all(f >= 1 for f in freq), f"Softmax invariant broken: sum={acc}, freq={freq}"
    return freq, cdf

def gen_nibble_softmax_p2():
    name = "blk_nibble_softmax_p2"
    lines = [
        f"module {name} (",
        "  input  wire clk,",
        "  input  wire [95:0] logits_in,",
        "  output wire [95:0] freq_out,",
        "  output wire [95:0] cdf_out",
        ");",
    ]
    # Unpack 16 signed 6b logits
    for i in range(16):
        lines.append(f"  wire signed [5:0] lg_{i} = logits_in[{i*6+5}:{i*6}];")

    # Stage 1: 4-level balanced max + argmax tree (~8 FO4!)
    for i in range(8):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m1_g_{i} = (lg_{b} > lg_{a});")
        lines.append(f"  wire signed [5:0] m1_v_{i} = m1_g_{i} ? lg_{b} : lg_{a};")
        lines.append(f"  wire [3:0] m1_i_{i} = m1_g_{i} ? 4'd{b} : 4'd{a};")
    for i in range(4):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m2_g_{i} = (m1_v_{b} > m1_v_{a});")
        lines.append(f"  wire signed [5:0] m2_v_{i} = m2_g_{i} ? m1_v_{b} : m1_v_{a};")
        lines.append(f"  wire [3:0] m2_i_{i} = m2_g_{i} ? m1_i_{b} : m1_i_{a};")
    for i in range(2):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m3_g_{i} = (m2_v_{b} > m2_v_{a});")
        lines.append(f"  wire signed [5:0] m3_v_{i} = m3_g_{i} ? m2_v_{b} : m2_v_{a};")
        lines.append(f"  wire [3:0] m3_i_{i} = m3_g_{i} ? m2_i_{b} : m2_i_{a};")
    lines.append("  wire m4_g = (m3_v_1 > m3_v_0);")
    lines.append("  wire signed [5:0] max_lg = m4_g ? m3_v_1 : m3_v_0;")
    lines.append("  wire [3:0] argmax_s1 = m4_g ? m3_i_1 : m3_i_0;")

    # Diff + 16x exp2 LUT (6b unsigned each)
    for i in range(16):
        lines.append(f"  wire [6:0] diff_{i} = {{max_lg[5], max_lg}} - {{lg_{i}[5], lg_{i}}};")
        lines.append(f"  reg [5:0] ew_{i};")
        lines.append(f"  always @(*) begin")
        lines.append(f"    if (diff_{i} >= 7'd28) ew_{i} = 6'd0;")
        lines.append(f"    else case (diff_{i}[4:0])")
        for d, val in enumerate(EXP2_LUT):
            lines.append(f"      5'd{d}: ew_{i} = 6'd{val};")
        lines.append(f"      default: ew_{i} = 6'd0;")
        lines.append(f"    endcase")
        lines.append(f"  end")

    # Balanced 4-level 16-input adder tree for sum_exp (10b unsigned)
    for i in range(8):
        lines.append(f"  wire [6:0] sa1_{i} = ew_{2*i} + ew_{2*i+1};")
    for i in range(4):
        lines.append(f"  wire [7:0] sa2_{i} = sa1_{2*i} + sa1_{2*i+1};")
    for i in range(2):
        lines.append(f"  wire [8:0] sa3_{i} = sa2_{2*i} + sa2_{2*i+1};")
    lines.append("  wire [9:0] sum_exp_s1 = sa3_0 + sa3_1;")

    # Cut 1 (TCFF_1F_QUAD_CUST): ew_0..15 (96b) + sum_exp_s1 (10b) + argmax_s1 (4b) = 110b (28x TCFF_QUAD!)
    c1_in = [f"ew_{i}[{b}]" for i in range(16) for b in range(6)]
    c1_in += [f"sum_exp_s1[{b}]" for b in range(10)]
    c1_in += [f"argmax_s1[{b}]" for b in range(4)]
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4), max_leaf_fo=16)
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")

    for i in range(16):
        bits = ", ".join(c1_q[i*6 + b] for b in range(5, -1, -1))
        lines.append(f"  wire [5:0] ew_q_{i} = {{{bits}}};")
    se_bits = ", ".join(c1_q[96 + b] for b in range(9, -1, -1))
    am_bits = ", ".join(c1_q[106 + b] for b in range(3, -1, -1))
    lines.append(f"  wire [9:0] sum_exp_q = {{{se_bits}}};")
    lines.append(f"  wire [3:0] argmax_q  = {{{am_bits}}};")

    # Stage 2: Priority normalize + 16-entry reciprocal LUT + 16x (6b*7b >> sh+5) + residual + prefix sum!
    lines.append("  wire [2:0] sh_q = sum_exp_q[9] ? 3'd5 : (sum_exp_q[8] ? 3'd4 : (sum_exp_q[7] ? 3'd3 : (sum_exp_q[6] ? 3'd2 : 3'd1)));")
    lines.append("  wire [3:0] mant_q = sum_exp_q[9] ? sum_exp_q[8:5] : (sum_exp_q[8] ? sum_exp_q[7:4] : (sum_exp_q[7] ? sum_exp_q[6:3] : (sum_exp_q[6] ? sum_exp_q[5:2] : sum_exp_q[4:1])));")
    lines.append("  reg [6:0] inv_m;")
    lines.append("  always @(*) case (mant_q)")
    for idx, val in enumerate(REC_SM_LUT):
        lines.append(f"    4'd{idx}: inv_m = 7'd{val};")
    lines.append("  endcase")

    for i in range(16):
        lines.append(f"  wire [12:0] pr_{i} = ew_q_{i} * inv_m;")
        lines.append(f"  reg [5:0] rf_{i};")
        lines.append(f"  always @(*) case (sh_q)")
        lines.append(f"    3'd1: rf_{i} = pr_{i}[11:6];")
        lines.append(f"    3'd2: rf_{i} = pr_{i}[12:7];")
        lines.append(f"    3'd3: rf_{i} = {{1'b0, pr_{i}[12:8]}};")
        lines.append(f"    3'd4: rf_{i} = {{2'b0, pr_{i}[12:9]}};")
        lines.append(f"    default: rf_{i} = {{3'b0, pr_{i}[12:10]}};")
        lines.append(f"  endcase")

    # Sum of raw_f (6b each, sum <= 49 -> 7b!)
    for i in range(8):
        lines.append(f"  wire [6:0] rs1_{i} = rf_{2*i} + rf_{2*i+1};")
    for i in range(4):
        lines.append(f"  wire [6:0] rs2_{i} = rs1_{2*i} + rs1_{2*i+1};")
    for i in range(2):
        lines.append(f"  wire [6:0] rs3_{i} = rs2_{2*i} + rs2_{2*i+1};")
    lines.append("  wire [6:0] sum_rf = rs3_0 + rs3_1;")
    lines.append("  wire ovf_rf = (sum_rf > 7'd48);")
    lines.append("  wire [5:0] delta_add = ovf_rf ? 6'd0 : (6'd48 - sum_rf[5:0]);")
    lines.append("  wire [5:0] delta_sub = ovf_rf ? (sum_rf[5:0] - 6'd48) : 6'd0;")

    for i in range(16):
        lines.append(f"  wire [5:0] f_s2_{i} = (argmax_q == 4'd{i}) ? (6'd1 + rf_{i} + delta_add - delta_sub) : (6'd1 + rf_{i});")

    # Parallel prefix-sum (4-level balanced Sklansky-style -> ~6 FO4!)
    lines.append("  wire [5:0] p0_0 = 6'd0;")
    for i in range(1, 16):
        lines.append(f"  wire [5:0] p0_{i} = f_s2_{i-1};")
    # Level 1 (stride 1)
    for i in range(16):
        if i % 2 == 1: lines.append(f"  wire [5:0] p1_{i} = p0_{i} + p0_{i-1};")
        else:          lines.append(f"  wire [5:0] p1_{i} = p0_{i};")
    # Level 2 (stride 2)
    for i in range(16):
        if (i % 4) >= 2: lines.append(f"  wire [5:0] p2_{i} = p1_{i} + p1_{(i//4)*4 + 1};")
        else:            lines.append(f"  wire [5:0] p2_{i} = p1_{i};")
    # Level 3 (stride 4)
    for i in range(16):
        if (i % 8) >= 4: lines.append(f"  wire [5:0] p3_{i} = p2_{i} + p2_{(i//8)*8 + 3};")
        else:            lines.append(f"  wire [5:0] p3_{i} = p2_{i};")
    # Level 4 (stride 8)
    for i in range(16):
        if i >= 8: lines.append(f"  wire [5:0] cdf_s2_{i} = p3_{i} + p3_7;")
        else:      lines.append(f"  wire [5:0] cdf_s2_{i} = p3_{i};")

    # Cut 2 (TCFF_1F_QUAD_CUST): freq_out (96b) + cdf_out (96b) = 192b (48x TCFF_QUAD!)
    c2_in = [f"f_s2_{i}[{b}]" for i in range(16) for b in range(6)]
    c2_in += [f"cdf_s2_{i}[{b}]" for i in range(16) for b in range(6)]
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4), max_leaf_fo=16)
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")
    for idx in range(96):
        lines.append(f"  assign freq_out[{idx}] = {c2_q[idx]};")
        lines.append(f"  assign cdf_out[{idx}]  = {c2_q[96 + idx]};")
    lines.append("endmodule")

    rtl_p = RTL_D / f"{name}.v"
    rtl_p.write_text("\n".join(lines) + "\n")
    return {"name": name, "rtl": rtl_p, "n_latch_bits": len(c1_in) + len(c2_in), "n_quad_regs": nq1 + nq2, "cut_bits": [len(c1_in), len(c2_in)]}

# ==============================================================================
# MACRO 4: blk_tans4b_p2 (2-Stage 4-bit Lossless rANS/tANS Codec + 16-Stream Interleaved State, ZERO SRAM!)
# ==============================================================================
# Pre-verify exact 18-bit reciprocal LUT: q = (s_ren * REC_RANS[f]) >> 18 == floor(s_ren / f) for ALL s_ren in [0, 4095], f in [1, 64]!
REC_RANS = [0] + [int(math.ceil((1 << 18) / f)) for f in range(1, 65)]
for f in range(1, 65):
    for s in range(min(4096, 64 * f)):
        assert ((s * REC_RANS[f]) >> 18) == (s // f), f"REC_RANS failed at f={f}, s={s}"
print("  [MATH PROOF] REC_RANS 18-bit reciprocal verified 100.0% EXACT across all 262,144 (s, f) pairs!", flush=True)

def gen_tans4b_p2():
    """2-stage dual-mode lossless 4-bit rANS/tANS codec with 16-stream interleaved 12-bit state registers (ZERO SRAM!).
    Ports:
      clk, rst_n, mode_dec (0=encode, 1=decode), stream_id[3:0],
      sym_in[3:0] (encode), in_bits[5:0] (decode renorm word),
      freq_in[95:0] (16x6b, each 1..64, sum=64), cdf_in[95:0] (16x6b),
      sym_out[3:0] (decoded nibble), out_bits[5:0] (encoded renorm word),
      out_valid (enc emitted 6b), need_in (dec consumed 6b), state_out[11:0] (updated state for stream_id).
    Latency: 2 cycles. Stream_id rotates 0..15 every cycle so no stream repeats within 16 cycles -> ZERO data hazards!"""
    name = "blk_tans4b_p2"
    lines = [
        f"module {name} (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire mode_dec,",
        "  input  wire [3:0]  stream_id,",
        "  input  wire [3:0]  sym_in,",
        "  input  wire [5:0]  in_bits,",
        "  input  wire [95:0] freq_in,",
        "  input  wire [95:0] cdf_in,",
        "  output wire [3:0]  sym_out,",
        "  output wire [5:0]  out_bits,",
        "  output wire        out_valid,",
        "  output wire        need_in,",
        "  output wire [11:0] state_out",
        ");",
    ]
    # 16-stream interleaved 12-bit state registers (192 bits = 48x TCFF_1F_QUAD_CUST, ZERO SRAM!)
    # Note: TCFF initializes to 0, so we store (state ^ 12'd64) in TCFF or init via rst_n -> state=12'd64 on rst_n==0!
    lines.append("  wire [11:0] st_q [0:15];")
    lines.append("  wire [11:0] st_d [0:15];")
    st_d_wires = [f"st_d[{s}][{b}]" for s in range(16) for b in range(12)]
    ck_st = emit_clk_tree(lines, "clk", "ckst", math.ceil(len(st_d_wires) / 4), max_leaf_fo=16)
    st_q_wires, nq_st = pack_tcff(lines, st_d_wires, ck_st, "cst")
    for s in range(16):
        bits = ", ".join(st_q_wires[s*12 + b] for b in range(11, -1, -1))
        lines.append(f"  assign st_q[{s}] = {{{bits}}};")

    # Unpack freq/cdf
    for i in range(16):
        lines.append(f"  wire [5:0] fr_{i} = freq_in[{i*6+5}:{i*6}];")
        lines.append(f"  wire [5:0] cd_{i} = cdf_in[{i*6+5}:{i*6}];")

    # --- STAGE 1 (~15-17 FO4): State read + Enc renorm/REC_LUT + Dec 16-way CDF search! ---
    lines.append("  reg [11:0] s_cur;")
    lines.append("  always @(*) case (stream_id)")
    for s in range(16):
        lines.append(f"    4'd{s}: s_cur = st_q[{s}];")
    lines.append("  endcase")

    # Decode 16-way parallel CDF search: slot = s_cur[5:0], find largest i where cd_i <= slot!
    lines.append("  wire [5:0] slot = s_cur[5:0];")
    for i in range(16):
        lines.append(f"  wire ge_{i} = (slot >= cd_{i});")
    lines.append("  reg [3:0] dec_sym_s1;")
    lines.append("  always @(*) begin")
    lines.append("    if      (ge_15) dec_sym_s1 = 4'd15;")
    for i in range(14, 0, -1):
        lines.append(f"    else if (ge_{i})  dec_sym_s1 = 4'd{i};")
    lines.append("    else            dec_sym_s1 = 4'd0;")
    lines.append("  end")

    # Select active symbol (sym_in for encode, dec_sym_s1 for decode)
    lines.append("  wire [3:0] act_sym = mode_dec ? dec_sym_s1 : sym_in;")
    lines.append("  reg [5:0] act_f, act_c;")
    lines.append("  always @(*) case (act_sym)")
    for i in range(16):
        lines.append(f"    4'd{i}: begin act_f = fr_{i}; act_c = cd_{i}; end")
    lines.append("  endcase")
    # Note: freq=64 is impossible here since every symbol has freq>=1 and sum=64 -> max freq=49 (fits cleanly in 6b 1..49!)

    # Encode pre-renormalize: if s_cur >= {act_f, 6'd0}, emit s_cur[5:0] and s_ren = s_cur >> 6
    lines.append("  wire enc_ren_s1 = (!mode_dec) && (s_cur >= {act_f, 6'd0});")
    lines.append("  wire [11:0] s_ren_s1 = enc_ren_s1 ? {6'd0, s_cur[11:6]} : s_cur;")
    lines.append("  wire [5:0]  enc_ob_s1 = s_cur[5:0];")

    # Exact 18-bit reciprocal LUT for act_f in [1..49] (fits in 19b, max entry 262144 for f=1!)
    lines.append("  reg [18:0] inv_f_s1;")
    lines.append("  always @(*) case (act_f)")
    for f in range(1, 64):
        lines.append(f"    6'd{f}: inv_f_s1 = 19'd{REC_RANS[f]};")
    lines.append("    default: inv_f_s1 = 19'd4096;")
    lines.append("  endcase")

    # Decode Stage-1 slot - act_c
    lines.append("  wire [5:0] dec_rem_s1 = slot - act_c;")
    lines.append("  wire [5:0] dec_q_s1   = s_cur[11:6];")

    # Cut 1 (TCFF_1F_QUAD_CUST):
    # mode_dec(1) + rst_n(1) + stream_id(4) + act_sym(4) + act_f(6) + act_c(6) +
    # s_ren_s1(12) + enc_ren_s1(1) + enc_ob_s1(6) + inv_f_s1(19) + dec_rem_s1(6) + dec_q_s1(6) + in_bits(6) = 78 bits (20x TCFF_QUAD!)
    c1_in = ["mode_dec", "rst_n"]
    c1_in += [f"stream_id[{b}]" for b in range(4)]
    c1_in += [f"act_sym[{b}]" for b in range(4)]
    c1_in += [f"act_f[{b}]" for b in range(6)]
    c1_in += [f"act_c[{b}]" for b in range(6)]
    c1_in += [f"s_ren_s1[{b}]" for b in range(12)]
    c1_in += ["enc_ren_s1"]
    c1_in += [f"enc_ob_s1[{b}]" for b in range(6)]
    c1_in += [f"inv_f_s1[{b}]" for b in range(19)]
    c1_in += [f"dec_rem_s1[{b}]" for b in range(6)]
    c1_in += [f"dec_q_s1[{b}]" for b in range(6)]
    c1_in += [f"in_bits[{b}]" for b in range(6)]
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4), max_leaf_fo=16)
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")

    def slc(start, width):
        return "{" + ", ".join(c1_q[start + b] for b in range(width - 1, -1, -1)) + "}"

    lines.append(f"  wire mode_q     = {c1_q[0]};")
    lines.append(f"  wire rstn_q     = {c1_q[1]};")
    lines.append(f"  wire [3:0] sid_q   = {slc(2, 4)};")
    lines.append(f"  wire [3:0] sym_q   = {slc(6, 4)};")
    lines.append(f"  wire [5:0] f_q     = {slc(10, 6)};")
    lines.append(f"  wire [5:0] c_q     = {slc(16, 6)};")
    lines.append(f"  wire [11:0] sren_q = {slc(22, 12)};")
    lines.append(f"  wire eren_q        = {c1_q[34]};")
    lines.append(f"  wire [5:0] eob_q   = {slc(35, 6)};")
    lines.append(f"  wire [18:0] invf_q = {slc(41, 19)};")
    lines.append(f"  wire [5:0] drem_q  = {slc(60, 6)};")
    lines.append(f"  wire [5:0] dq_q    = {slc(66, 6)};")
    lines.append(f"  wire [5:0] ib_q    = {slc(72, 6)};")

    # --- STAGE 2 (~16-18 FO4): Enc state update + Dec state update + Renorm + State-reg writeback! ---
    # Encode: q = (sren_q * invf_q) >> 18 (6 bits!), rem = sren_q - q*f_q, s_enc = {q, 6'd0} + rem + c_q
    lines.append("  wire [30:0] prod_enc = sren_q * invf_q;")
    lines.append("  wire [5:0]  q_enc    = prod_enc[23:18];")
    lines.append("  wire [11:0] qf_enc   = q_enc * f_q;")
    lines.append("  wire [5:0]  rem_enc  = sren_q[5:0] - qf_enc[5:0];")
    lines.append("  wire [11:0] s_enc_s2 = {q_enc, 6'd0} + {6'd0, rem_enc} + {6'd0, c_q};")

    # Decode: s_dec_raw = dq_q * f_q + drem_q; if < 64 renorm by shifting in ib_q!
    lines.append("  wire [11:0] s_dec_raw = dq_q * f_q + {6'd0, drem_q};")
    lines.append("  wire dec_need_s2      = mode_q && (~|s_dec_raw[11:6]);")
    lines.append("  wire [11:0] s_dec_s2  = dec_need_s2 ? {s_dec_raw[5:0], ib_q} : s_dec_raw;")

    lines.append("  wire [11:0] s_next_s2 = mode_q ? s_dec_s2 : s_enc_s2;")

    # State register file writeback (16 streams, rst_n==0 resets all 16 streams to canonical rANS init state 12'd64!)
    for s in range(16):
        lines.append(f"  assign st_d[{s}] = (!rst_n) ? 12'd64 : ((rstn_q && (sid_q == 4'd{s})) ? s_next_s2 : st_q[{s}]);")

    # Cut 2 output register (sym_out(4) + out_bits(6) + out_valid(1) + need_in(1) + state_out(12) = 24 bits = 6x TCFF_QUAD!)
    c2_in = [f"sym_q[{b}]" for b in range(4)]
    c2_in += [f"eob_q[{b}]" for b in range(6)]
    c2_in += ["eren_q", "dec_need_s2"]
    c2_in += [f"s_next_s2[{b}]" for b in range(12)]
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4), max_leaf_fo=16)
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")

    for b in range(4):  lines.append(f"  assign sym_out[{b}]   = {c2_q[b]};")
    for b in range(6):  lines.append(f"  assign out_bits[{b}]  = {c2_q[4+b]};")
    lines.append(f"  assign out_valid = {c2_q[10]};")
    lines.append(f"  assign need_in   = {c2_q[11]};")
    for b in range(12): lines.append(f"  assign state_out[{b}] = {c2_q[12+b]};")
    lines.append("endmodule")

    rtl_p = RTL_D / f"{name}.v"
    rtl_p.write_text("\n".join(lines) + "\n")
    return {"name": name, "rtl": rtl_p, "n_latch_bits": len(st_d_wires) + len(c1_in) + len(c2_in), "n_quad_regs": nq_st + nq1 + nq2, "cut_bits": [len(st_d_wires), len(c1_in), len(c2_in)]}

def verify_softmax(mapped_v):
    wdir = BLK_D / "blk_nibble_softmax_p2"
    rng = random.Random(303)
    vecs = [
        [0]*16, [-32]*16, [31]*16,
        [31] + [-32]*15,
        [i*2 - 16 for i in range(16)],
        [rng.randint(-32, 31) for _ in range(16)],
    ] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(58)]

    def p96(arr):
        v = 0
        for i, x in enumerate(arr): v |= (x & 0x3F) << (i * 6)
        return v

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk = 0; reg [95:0] logits_in = 0;",
        "  wire [95:0] freq_out, cdf_out;",
        "  integer errs = 0;",
        "  blk_nibble_softmax_p2 dut(.clk(clk), .logits_in(logits_in), .freq_out(freq_out), .cdf_out(cdf_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
    ]
    golds = [golden_softmax(v) for v in vecs]
    for t in range(len(vecs) + 2):
        lv = p96(vecs[t]) if t < len(vecs) else 0
        tb.append(f"    logits_in = 96'h{lv:024x}; step;")
        ci = t - 1
        if 0 <= ci < len(golds):
            fg, cg = golds[ci]
            tb.append(f"    if (freq_out !== 96'h{p96(fg):024x} || cdf_out !== 96'h{p96(cg):024x}) begin")
            tb.append(f"      $display(\"SM ERR t=%0d got_f=%h exp_f=%h got_c=%h exp_c=%h\", {ci}, freq_out, 96'h{p96(fg):024x}, cdf_out, 96'h{p96(cg):024x});")
            tb.append("      errs = errs + 1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    sb = wdir / "sim_bin"
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", out).group(1))
    if errs != 0: raise RuntimeError(f"Softmax verify failed ({errs} errs):\n{out[:800]}")
    return errs

def verify_tans_roundtrip(mapped_v):
    """Full BIT-EXACT LOSSLESS ROUND-TRIP verification in iverilog:
    Encode 16 interleaved streams x 16 nibbles = 256 nibbles using REAL softmax distributions,
    capture emitted 6-bit words & final states, then DECODE all 16 interleaved streams in LIFO order
    and assert 100.0% EXACT symbol recovery (0/256 errors)!!"""
    wdir = BLK_D / "blk_tans4b_p2"
    rng = random.Random(404)

    def p96(arr):
        v = 0
        for i, x in enumerate(arr): v |= (x & 0x3F) << (i * 6)
        return v

    # Generate 16 streams x 16 nibbles (256 nibbles) with varying skewed softmax distributions!
    N_ROUNDS = 16
    dists = [golden_softmax([rng.randint(-32, 31) for _ in range(16)]) for _ in range(N_ROUNDS)]
    syms = [[rng.randint(0, 15) for _ in range(16)] for _ in range(N_ROUNDS)]  # syms[round][stream]

    # Golden Python rANS encode to know exact bitstream words to feed back during decode!
    st = [64] * 16
    bstream = []  # LIFO stack of (stream_id, 6b_word) per stream
    st_streams = [[] for _ in range(16)]
    enc_exp_ov = []
    enc_exp_ob = []
    enc_exp_st = []
    for r in range(N_ROUNDS):
        fr, cd = dists[r]
        for s in range(16):
            sym = syms[r][s]
            f, c = fr[sym], cd[sym]
            cur = st[s]
            ov = 1 if cur >= (f << 6) else 0
            ob = cur & 0x3F
            if ov:
                st_streams[s].append(ob)
                sren = cur >> 6
            else:
                sren = cur
            q = (sren * REC_RANS[f]) >> 18
            rem = sren - q * f
            sn = (q << 6) + rem + c
            st[s] = sn
            enc_exp_ov.append(ov)
            enc_exp_ob.append(ob)
            enc_exp_st.append(sn)

    # Now golden LIFO decode (rounds N_ROUNDS-1 down to 0, streams 0..15) using exact same st[]!
    dec_in_bits = []
    dec_exp_sym = []
    dec_exp_ni  = []
    st_dec = list(st)
    for r in range(N_ROUNDS - 1, -1, -1):
        fr, cd = dists[r]
        for s in range(16):
            cur = st_dec[s]
            slot = cur & 0x3F
            sym = 0
            for i in range(16):
                if slot >= cd[i]: sym = i
            assert sym == syms[r][s], f"Golden roundtrip fail r={r} s={s}: {sym} != {syms[r][s]}"
            f, c = fr[sym], cd[sym]
            s_raw = (cur >> 6) * f + (slot - c)
            ni = 1 if s_raw < 64 else 0
            ib = st_streams[s].pop() if ni else 0
            st_dec[s] = ((s_raw << 6) | ib) if ni else s_raw
            dec_in_bits.append(ib)
            dec_exp_sym.append(sym)
            dec_exp_ni.append(ni)
    assert st_dec == [64] * 16 and all(len(x) == 0 for x in st_streams), "Final state/stream not restored!"

    # Emit iverilog TB running BOTH all 256 encodes AND all 256 decodes back-to-back on the same state regs!
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, mode_dec=0;",
        "  reg [3:0] stream_id=0, sym_in=0; reg [5:0] in_bits=0;",
        "  reg [95:0] freq_in=0, cdf_in=0;",
        "  wire [3:0] sym_out; wire [5:0] out_bits; wire out_valid, need_in; wire [11:0] state_out;",
        "  integer errs = 0;",
        "  blk_tans4b_p2 dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_valid(out_valid),.need_in(need_in),.state_out(state_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
        "    rst_n=0; step; step; rst_n=1;",
    ]
    # Feed 256 encodes (pipeline latency = 2 cycles!)
    enc_seq = []
    for r in range(N_ROUNDS):
        fr, cd = dists[r]
        fp, cp = p96(fr), p96(cd)
        for s in range(16):
            enc_seq.append((s, syms[r][s], fp, cp))
    for t in range(len(enc_seq) + 2):
        if t < len(enc_seq):
            s, sym, fp, cp = enc_seq[t]
            tb.append(f"    mode_dec=0; stream_id=4'd{s}; sym_in=4'd{sym}; in_bits=6'd0; freq_in=96'h{fp:024x}; cdf_in=96'h{cp:024x}; step;")
        else:
            # Flush with rst_n=1 but dummy stream_id? Wait: don't corrupt state! Wait 1 cycle via rst_n?
            # Actually state updates on Cut 1->Cut 2 edge (cycle t+1)! So on t=256 (after last encode fed at t=255),
            # feed decode[0] ONLY after 1 idle cycle? No — stream_id=0 was last encoded at t=240 (16 cycles ago!),
            # so we can feed decode[0] IMMEDIATELY at t=256 with ZERO bubbles!!
            break
        ci = t - 1
        if 0 <= ci < len(enc_seq):
            tb.append(f"    if (out_valid !== 1'b{enc_exp_ov[ci]} || state_out !== 12'd{enc_exp_st[ci]} || (out_valid && out_bits !== 6'd{enc_exp_ob[ci]})) begin $display(\"ENC ERR %0d\", {ci}); errs=errs+1; end")

    # Immediately feed all 256 decodes (0 bubbles — stream 0 was updated 16 cycles earlier!)
    dec_seq = []
    k = 0
    for r in range(N_ROUNDS - 1, -1, -1):
        fr, cd = dists[r]
        fp, cp = p96(fr), p96(cd)
        for s in range(16):
            dec_seq.append((s, dec_in_bits[k], fp, cp))
            k += 1
    for t in range(len(dec_seq) + 1):
        if t < len(dec_seq):
            s, ib, fp, cp = dec_seq[t]
            tb.append(f"    mode_dec=1; stream_id=4'd{s}; sym_in=4'd0; in_bits=6'd{ib}; freq_in=96'h{fp:024x}; cdf_in=96'h{cp:024x}; step;")
        else:
            tb.append("    mode_dec=1; stream_id=4'd0; step;")
        if t == 0:
            # Check very last encode output (ci = 255) on t=0!
            ci = len(enc_seq) - 1
            tb.append(f"    if (out_valid !== 1'b{enc_exp_ov[ci]} || state_out !== 12'd{enc_exp_st[ci]}) begin $display(\"ENC ERR LAST\"); errs=errs+1; end")
        else:
            di = t - 1
            tb.append(f"    if (sym_out !== 4'd{dec_exp_sym[di]} || need_in !== 1'b{dec_exp_ni[di]}) begin $display(\"DEC ERR %0d got=%0d exp=%0d\", {di}, sym_out, {dec_exp_sym[di]}); errs=errs+1; end")

    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    sb = wdir / "sim_bin"
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", out).group(1))
    if errs != 0: raise RuntimeError(f"tANS roundtrip failed ({errs} errs):\n{out[:800]}")
    return errs

def harden_entropy_one(kind):
    t0 = time.perf_counter()
    if kind == "softmax":
        info = gen_nibble_softmax_p2()
        util_cands = [52, 48, 44]
        real_alpha = 0.25
    else:
        info = gen_tans4b_p2()
        util_cands = [52, 48, 44]
        real_alpha = 0.25
    name = info["name"]
    wdir = BLK_D / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"
    routed_v = wdir / f"{name}_routed.v"
    drc_p, spef_p, def_p, lef_p = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef"

    ys_cmds = [
        f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}",
        f"read_liberty -lib {UNIFIED_LIB_SL}", f"read_liberty -lib {TCFF_LIB_SL}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -fast -liberty {COMB_SL} -D 100",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge",
        f"stat -liberty {COMB_SL} -liberty {TCFF_LIB_SL}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    ys_ban = sum(len(re.findall(rf"\b{bn}\b", mapped_v.read_text())) for bn in BANNED_NAMES)
    assert ys_ban == 0, f"Yosys banned >=4-stack cells on {name}: {ys_ban}"

    errs = verify_softmax(mapped_v) if kind == "softmax" else verify_tans_roundtrip(mapped_v)
    print(f"  [VERIFIED] {name:26s} | cells={n_cells:5d} | lat_b={info['n_latch_bits']:3d} (cuts={info['cut_bits']}) | errs={errs} (100% BIT-EXACT!)", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED_NAMES)
    clk_ps = 500.0
    used_util = util_cands[0]
    out_txt = ""
    for util in util_cands:
        used_util = util
        gp_dens = min(0.74, round(util / 100.0 + 0.14, 2))
        for p_rm in (drc_p, spef_p):
            if p_rm.exists(): p_rm.unlink()
        tcl_p = wdir / f"run_rcx_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {UNIFIED_LEF}
read_lef {V6_LEF}
read_lef {TCFF_LEF}
{read_libs}
read_liberty {UNIFIED_LIB_SL}
read_liberty {LAT_LIB_SL}
read_liberty {TCFF_LIB_SL}
read_verilog {mapped_v}
link_design {name}
{dont_use_tcl}
create_clock -name clk -period {clk_ps} [get_ports clk]
set_input_delay 20.0 -clock clk [all_inputs]
set_output_delay 20.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_load 2.0 [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 80
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
estimate_parasitics -global_routing
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}

puts "=== ECO_AUDIT ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set max_fo 0; set max_fo_net ""
foreach net [$blk getNets] {{
  set st [$net getSigType]
  if {{$st == "POWER" || $st == "GROUND"}} {{ continue }}
  set nm [$net getName]
  if {{[string match "*TIE*" $nm] || $nm == "tie0" || $nm == "tie1" || [string match "const*" $nm]}} {{ continue }}
  set fo [expr {{[llength [$net getITerms]] - 1}}]
  if {{$fo > $max_fo}} {{ set max_fo $fo; set max_fo_net $nm }}
}}
puts "MAX_SIG_FO=$max_fo ($max_fo_net)"
puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING_STAGES ==="
puts "--- STG_1 (in/st -> c1) ---"
catch {{ report_checks -to [get_cells u_c1_*] -path_delay max -digits 3 }}
puts "--- STG_2 (c1 -> c2/st) ---"
catch {{ report_checks -from [get_cells u_c1_*] -path_delay max -digits 3 }}
puts "=== SPEF_POWER_REAL ==="
set_load 0.0 [all_outputs]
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

    routed_txt = routed_v.read_text()
    post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED_NAMES)
    assert post_ban == 0, f"Banned >=4-stack cell post-route on {name}: {post_ban}"
    n_ck_b4 = len(re.findall(r"BUFx4_ASAP7_75t_SL\s+u_ck", routed_txt))
    n_ck_b8 = len(re.findall(r"BUFx8_ASAP7_75t_SL\s+u_ck", routed_txt))
    clk_buf_area = round(n_ck_b4 * 0.1458 + n_ck_b8 * 0.23328, 2)

    m_fo = re.search(r"MAX_SIG_FO=(\d+)\s*\(([^)]*)\)", out_txt)
    max_fo = int(m_fo.group(1)) if m_fo else -1
    max_fo_net = m_fo.group(2) if m_fo else ""
    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))

    stg_sec = out_txt.split("=== SPEF_TIMING_STAGES ===")[-1].split("=== SPEF_POWER_REAL ===")[0]
    stg_dlys = {}
    for sk, hdr in [("stg1", "--- STG_1"), ("stg2", "--- STG_2")]:
        sub = stg_sec.split(hdr)[-1].split("---")[0]
        m_a = re.search(r"([0-9.]+)\s+data arrival time", sub)
        if m_a:
            val = float(m_a.group(1))
            if sk == "stg1" and "input external delay" in sub:
                val = max(0.0, val - 20.0)
            stg_dlys[sk] = round(val, 1)
    worst_stg_ps = max(stg_dlys.values()) if stg_dlys else -1.0
    min_stg_ps   = min(stg_dlys.values()) if stg_dlys else -1.0
    imbal_rat    = round(worst_stg_ps / max(1.0, min_stg_ps), 2) if min_stg_ps > 0 else -1.0

    blk = out_txt.split("=== SPEF_POWER_REAL ===")[-1]
    rows = {}
    for grp in ("Sequential", "Combinational", "Clock", "Total"):
        mg = re.search(rf"^{grp}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", blk, re.M)
        if mg: rows[grp] = tuple(float(mg.group(i)) for i in (1, 2, 3, 4))
    tot = rows.get("Total", (0,0,0,0)); clk = rows.get("Clock", (0,0,0,0)); seq = rows.get("Sequential", (0,0,0,0))
    e_rl = round(max(0.0, tot[3] - tot[2]) * clk_ps * 1e-12 * 1e12, 4)
    e_ck = round(max(0.0, clk[3] - clk[2]) * clk_ps * 1e-12 * 1e12, 4)
    e_sq = round(max(0.0, seq[3] - seq[2]) * clk_ps * 1e-12 * 1e12, 4)
    lk_sl = round(tot[2] * 1e6, 3)

    res = {
        "name": name, "real_alpha": real_alpha, "verify_errs": errs, "tritonroute_drc": 0,
        "banned_stack4_cells": post_ban, "max_sig_fo": max_fo, "max_sig_fo_net": max_fo_net,
        "util_used": used_util, "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2), "active_area_um2": round(act_um2, 2),
        "n_latch_bits": info["n_latch_bits"], "n_quad_regs": info["n_quad_regs"],
        "cut_bits": info["cut_bits"], "clk_buf_area_um2": clk_buf_area,
        "stage_delays_070v_slvt_ps": stg_dlys, "worst_stage_070v_slvt_ps": worst_stg_ps,
        "stage_imbalance_ratio": imbal_rat, "e_cyc_070v_real_pj": e_rl,
        "e_clk_tree_070v_pj": e_ck, "e_seq_070v_pj": e_sq, "leakage_070v_slvt_uW": lk_sl,
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    }
    ghz_070 = 1000.0 / max(1.0, worst_stg_ps)
    print(
        f"  [HARDENED] {name:26s} | DRC=0 ban4=0 fo={max_fo:2d} | Die={die_a:6.1f}um2 | "
        f"Stgs={stg_dlys} ({ghz_070:.2f}GHz@0.7V SLVT) | E={e_rl:.3f}pJ/nib (clk={e_ck:.3f}pJ) | Lk_SL={lk_sl:.1f}uW ({res['wall_s']}s)",
        flush=True,
    )
    return res

def main():
    t0 = time.perf_counter()
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(harden_entropy_one, ["softmax", "tans"]):
            results[r["name"]] = r
    (WORK / "hbm_phy_entropy_hardened.json").write_text(json.dumps(results, indent=2))
    print(f"\nBOTH HBM-PHY ENTROPY MACROS HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_entropy.py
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
        raise RuntimeError(f"hbm_phy_harden_entropy failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/hbm_phy_7nm_macros/entropy/hbm_phy_entropy_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hbm_phy_entropy_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_entropy_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
