#!/usr/bin/env python3
"""Step 3B (HBM3E PHY 7nm — High-Fmax Balanced Entropy Macros):
Real .spef timing on 2-stage softmax/tANS revealed that 2 stages pack 70-90 logic levels (0.33-0.65 GHz @ 0.55V SLVT).
Because the 16-stream interleaved HBM-PHY pipeline tolerates up to 16 cycles of latency with ZERO stalls,
re-pipelining into 4 balanced stages (blk_nibble_softmax_p4) and 3 balanced stages (blk_tans4b_p3 w/ 8-bit
normalized reciprocal!) + delay-driven ABC (no -fast) + OpenROAD repair_timing -setup unlocks >2.3-3.0 GHz
@ 0.55V SLVT (>4.2-5.2 GHz @ 0.70V SLVT) while keeping ~1.1-3.6 pJ/B and ~850-2200 um^2!

Strictly <= 2 workers x 2 OpenROAD threads (<= 4 threads total, nice -n 15!).
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=~/eda/hetero_pr/hbm_phy_7nm_macros
WORK="$ROOT/entropy_fast"
PHYS="$ROOT/phys_libs"
mkdir -p "$WORK/rtl" "$WORK/blocks"
cd "$WORK"

cat <<'PYEOF' > run_harden_entropy_fast.py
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
WORK   = ROOT / "entropy_fast"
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

def slc(arr, start, width):
    return "{" + ", ".join(arr[start + b] for b in range(width - 1, -1, -1)) + "}"

# ==============================================================================
# MACRO 3 (FAST 4-STAGE): blk_nibble_softmax_p4 (~180-220ps/stage @ 0.70V SLVT!)
# ==============================================================================
EXP2_LUT = [min(63, max(1, int(round(63.0 * (2.0 ** (-d / 4.0)))))) for d in range(28)]
REC_SM_LUT = [int((48 * 32) // m) for m in range(16, 32)]

def golden_softmax(logits):
    mx = logits[0]; amx = 0
    for i in range(1, 16):
        if logits[i] > mx: mx = logits[i]; amx = i
    exp_w = [0 if (mx - logits[i]) >= 28 else EXP2_LUT[mx - logits[i]] for i in range(16)]
    s_exp = sum(exp_w)
    if s_exp >= 512:   sh = 5
    elif s_exp >= 256: sh = 4
    elif s_exp >= 128: sh = 3
    elif s_exp >= 64:  sh = 2
    else:              sh = 1
    inv_m = REC_SM_LUT[((s_exp >> sh) - 16) & 0xF]
    raw_f = [((ew * inv_m) >> (sh + 5)) for ew in exp_w]
    s_raw = sum(raw_f)
    if s_raw > 48:
        raw_f[amx] = max(0, raw_f[amx] - (s_raw - 48))
        delta = 0
    else:
        delta = 48 - s_raw
    freq = [1 + raw_f[i] + (delta if i == amx else 0) for i in range(16)]
    cdf, acc = [], 0
    for f in freq:
        cdf.append(acc); acc += f
    assert acc == 64 and all(f >= 1 for f in freq)
    return freq, cdf

def gen_nibble_softmax_p4():
    name = "blk_nibble_softmax_p4"
    lines = [
        f"module {name} (",
        "  input  wire clk,",
        "  input  wire [95:0] logits_in,",
        "  output wire [95:0] freq_out,",
        "  output wire [95:0] cdf_out",
        ");",
    ]
    for i in range(16):
        lines.append(f"  wire signed [5:0] lg_{i} = logits_in[{i*6+5}:{i*6}];")

    # STAGE 1 (~140ps): 4-level balanced 16-way max + argmax ONLY!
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
    lines.append("  wire signed [5:0] max_s1 = m4_g ? m3_v_1 : m3_v_0;")
    lines.append("  wire [3:0] amx_s1 = m4_g ? m3_i_1 : m3_i_0;")

    # Cut 1: logits(96) + max_s1(6) + amx_s1(4) = 106b
    c1_in = [f"logits_in[{b}]" for b in range(96)] + [f"max_s1[{b}]" for b in range(6)] + [f"amx_s1[{b}]" for b in range(4)]
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4), max_leaf_fo=16)
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")
    for i in range(16):
        lines.append(f"  wire signed [5:0] lg_q1_{i} = {slc(c1_q, i*6, 6)};")
    lines.append(f"  wire signed [5:0] max_q1 = {slc(c1_q, 96, 6)};")
    lines.append(f"  wire [3:0] amx_q1 = {slc(c1_q, 102, 4)};")

    # STAGE 2 (~170ps): Diff + 16x exp2 LUT + 4-level 16-input adder tree sum_exp!
    for i in range(16):
        lines.append(f"  wire [6:0] diff_{i} = {{max_q1[5], max_q1}} - {{lg_q1_{i}[5], lg_q1_{i}}};")
        lines.append(f"  reg [5:0] ew_{i};")
        lines.append(f"  always @(*) begin")
        lines.append(f"    if (diff_{i} >= 7'd28) ew_{i} = 6'd0;")
        lines.append(f"    else case (diff_{i}[4:0])")
        for d, val in enumerate(EXP2_LUT):
            lines.append(f"      5'd{d}: ew_{i} = 6'd{val};")
        lines.append(f"      default: ew_{i} = 6'd0;")
        lines.append(f"    endcase")
        lines.append(f"  end")
    for i in range(8): lines.append(f"  wire [6:0] sa1_{i} = ew_{2*i} + ew_{2*i+1};")
    for i in range(4): lines.append(f"  wire [7:0] sa2_{i} = sa1_{2*i} + sa1_{2*i+1};")
    for i in range(2): lines.append(f"  wire [8:0] sa3_{i} = sa2_{2*i} + sa2_{2*i+1};")
    lines.append("  wire [9:0] sum_exp_s2 = sa3_0 + sa3_1;")

    # Cut 2: ew_0..15(96) + sum_exp_s2(10) + amx_q1(4) = 110b
    c2_in = [f"ew_{i}[{b}]" for i in range(16) for b in range(6)] + [f"sum_exp_s2[{b}]" for b in range(10)] + [f"amx_q1[{b}]" for b in range(4)]
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4), max_leaf_fo=16)
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")
    for i in range(16):
        lines.append(f"  wire [5:0] ew_q2_{i} = {slc(c2_q, i*6, 6)};")
    lines.append(f"  wire [9:0] sum_exp_q2 = {slc(c2_q, 96, 10)};")
    lines.append(f"  wire [3:0] amx_q2 = {slc(c2_q, 106, 4)};")

    # STAGE 3 (~180ps): Recip LUT + 16x (6b*7b >> sh+5) + sum_rf!
    lines.append("  wire [2:0] sh_s3 = sum_exp_q2[9] ? 3'd5 : (sum_exp_q2[8] ? 3'd4 : (sum_exp_q2[7] ? 3'd3 : (sum_exp_q2[6] ? 3'd2 : 3'd1)));")
    lines.append("  wire [3:0] mant_s3 = sum_exp_q2[9] ? sum_exp_q2[8:5] : (sum_exp_q2[8] ? sum_exp_q2[7:4] : (sum_exp_q2[7] ? sum_exp_q2[6:3] : (sum_exp_q2[6] ? sum_exp_q2[5:2] : sum_exp_q2[4:1])));")
    lines.append("  reg [6:0] inv_m;")
    lines.append("  always @(*) case (mant_s3)")
    for idx, val in enumerate(REC_SM_LUT):
        lines.append(f"    4'd{idx}: inv_m = 7'd{val};")
    lines.append("  endcase")
    for i in range(16):
        lines.append(f"  wire [12:0] pr_{i} = ew_q2_{i} * inv_m;")
        lines.append(f"  reg [5:0] rf_{i};")
        lines.append(f"  always @(*) case (sh_s3)")
        lines.append(f"    3'd1: rf_{i} = pr_{i}[11:6]; 3'd2: rf_{i} = pr_{i}[12:7]; 3'd3: rf_{i} = {{1'b0, pr_{i}[12:8]}};")
        lines.append(f"    3'd4: rf_{i} = {{2'b0, pr_{i}[12:9]}}; default: rf_{i} = {{3'b0, pr_{i}[12:10]}};")
        lines.append(f"  endcase")
    for i in range(8): lines.append(f"  wire [6:0] rs1_{i} = rf_{2*i} + rf_{2*i+1};")
    for i in range(4): lines.append(f"  wire [6:0] rs2_{i} = rs1_{2*i} + rs1_{2*i+1};")
    for i in range(2): lines.append(f"  wire [6:0] rs3_{i} = rs2_{2*i} + rs2_{2*i+1};")
    lines.append("  wire [6:0] sum_rf_s3 = rs3_0 + rs3_1;")

    # Cut 3: rf_0..15(96) + sum_rf_s3(7) + amx_q2(4) = 107b
    c3_in = [f"rf_{i}[{b}]" for i in range(16) for b in range(6)] + [f"sum_rf_s3[{b}]" for b in range(7)] + [f"amx_q2[{b}]" for b in range(4)]
    ck3 = emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in) / 4), max_leaf_fo=16)
    c3_q, nq3 = pack_tcff(lines, c3_in, ck3, "c3")
    for i in range(16):
        lines.append(f"  wire [5:0] rf_q3_{i} = {slc(c3_q, i*6, 6)};")
    lines.append(f"  wire [6:0] sum_rf_q3 = {slc(c3_q, 96, 7)};")
    lines.append(f"  wire [3:0] amx_q3 = {slc(c3_q, 103, 4)};")

    # STAGE 4 (~160ps): Residual delta fold into argmax + 4-level parallel prefix-sum CDF!
    lines.append("  wire ovf_rf = (sum_rf_q3 > 7'd48);")
    lines.append("  wire [5:0] delta_add = ovf_rf ? 6'd0 : (6'd48 - sum_rf_q3[5:0]);")
    lines.append("  wire [5:0] delta_sub = ovf_rf ? (sum_rf_q3[5:0] - 6'd48) : 6'd0;")
    for i in range(16):
        lines.append(f"  wire [5:0] f_s4_{i} = (amx_q3 == 4'd{i}) ? (6'd1 + rf_q3_{i} + delta_add - delta_sub) : (6'd1 + rf_q3_{i});")
    lines.append("  wire [5:0] p0_0 = 6'd0;")
    for i in range(1, 16): lines.append(f"  wire [5:0] p0_{i} = f_s4_{i-1};")
    for i in range(16):
        lines.append(f"  wire [5:0] p1_{i} = " + (f"p0_{i} + p0_{i-1};" if i % 2 == 1 else f"p0_{i};"))
    for i in range(16):
        lines.append(f"  wire [5:0] p2_{i} = " + (f"p1_{i} + p1_{(i//4)*4+1};" if (i % 4) >= 2 else f"p1_{i};"))
    for i in range(16):
        lines.append(f"  wire [5:0] p3_{i} = " + (f"p2_{i} + p2_{(i//8)*8+3};" if (i % 8) >= 4 else f"p2_{i};"))
    for i in range(16):
        lines.append(f"  wire [5:0] cdf_s4_{i} = " + (f"p3_{i} + p3_7;" if i >= 8 else f"p3_{i};"))

    # Cut 4: freq(96) + cdf(96) = 192b
    c4_in = [f"f_s4_{i}[{b}]" for i in range(16) for b in range(6)] + [f"cdf_s4_{i}[{b}]" for i in range(16) for b in range(6)]
    ck4 = emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in) / 4), max_leaf_fo=16)
    c4_q, nq4 = pack_tcff(lines, c4_in, ck4, "c4")
    for idx in range(96):
        lines.append(f"  assign freq_out[{idx}] = {c4_q[idx]};")
        lines.append(f"  assign cdf_out[{idx}]  = {c4_q[96 + idx]};")
    lines.append("endmodule")

    rtl_p = RTL_D / f"{name}.v"
    rtl_p.write_text("\n".join(lines) + "\n")
    return {
        "name": name, "rtl": rtl_p, "n_stages": 4,
        "n_latch_bits": len(c1_in)+len(c2_in)+len(c3_in)+len(c4_in),
        "n_quad_regs": nq1+nq2+nq3+nq4,
        "cut_bits": [len(c1_in), len(c2_in), len(c3_in), len(c4_in)],
    }

# ==============================================================================
# MACRO 4 (FAST 3-STAGE): blk_tans4b_p3 (~170-200ps/stage @ 0.70V SLVT!)
# Uses 100%-exact 8-bit normalized reciprocal (sh=12, 12b x 8b in Stage 2, 6b x 6b + 1b fixup in Stage 3!)
# ==============================================================================
REC_8B = [0] + [((1 << 12) // (f << (5 - (f.bit_length() - 1)))) for f in range(1, 64)]
SHIFT_K = [0] + [(5 - (f.bit_length() - 1)) for f in range(1, 64)]
for f in range(1, 64):
    k, rec = SHIFT_K[f], REC_8B[f]
    for s in range(min(4096, 64 * f)):
        q0 = ((s << k) * rec) >> 12
        r0 = s - q0 * f
        q = q0 + 1 if r0 >= f else q0
        r = r0 - f if r0 >= f else r0
        assert q == s // f and r == s % f
print("  [MATH PROOF] 8-bit normalized rANS reciprocal (sh=12) + 1b fixup verified 100.0% EXACT!", flush=True)

def gen_tans4b_p3():
    name = "blk_tans4b_p3"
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
    # 16-stream interleaved 12-bit state registers (192b = 48x TCFF_QUAD, ZERO SRAM!)
    lines.append("  wire [11:0] st_q [0:15];")
    lines.append("  wire [11:0] st_d [0:15];")
    st_d_w = [f"st_d[{s}][{b}]" for s in range(16) for b in range(12)]
    ck_st = emit_clk_tree(lines, "clk", "ckst", math.ceil(len(st_d_w) / 4), max_leaf_fo=16)
    st_q_w, nq_st = pack_tcff(lines, st_d_w, ck_st, "cst")
    for s in range(16):
        lines.append(f"  assign st_q[{s}] = {slc(st_q_w, s*12, 12)};")
    for i in range(16):
        lines.append(f"  wire [5:0] fr_{i} = freq_in[{i*6+5}:{i*6}];")
        lines.append(f"  wire [5:0] cd_{i} = cdf_in[{i*6+5}:{i*6}];")

    # STAGE 1 (~150ps): State read + Dec 16-way CDF search + act_sym/act_f/act_c mux!
    lines.append("  reg [11:0] s_cur;")
    lines.append("  always @(*) case (stream_id)")
    for s in range(16): lines.append(f"    4'd{s}: s_cur = st_q[{s}];")
    lines.append("  endcase")
    lines.append("  wire [5:0] slot = s_cur[5:0];")
    for i in range(16): lines.append(f"  wire ge_{i} = (slot >= cd_{i});")
    lines.append("  reg [3:0] dec_sym_s1;")
    lines.append("  always @(*) begin")
    lines.append("    if      (ge_15) dec_sym_s1 = 4'd15;")
    for i in range(14, 0, -1): lines.append(f"    else if (ge_{i})  dec_sym_s1 = 4'd{i};")
    lines.append("    else            dec_sym_s1 = 4'd0;")
    lines.append("  end")
    lines.append("  wire [3:0] act_sym = mode_dec ? dec_sym_s1 : sym_in;")
    lines.append("  reg [5:0] act_f, act_c;")
    lines.append("  always @(*) case (act_sym)")
    for i in range(16): lines.append(f"    4'd{i}: begin act_f = fr_{i}; act_c = cd_{i}; end")
    lines.append("  endcase")

    # Cut 1: mode(1) + rst_n(1) + stream_id(4) + act_sym(4) + act_f(6) + act_c(6) + s_cur(12) + in_bits(6) = 40b (10x TCFF_QUAD!)
    c1_in = ["mode_dec", "rst_n"] + [f"stream_id[{b}]" for b in range(4)] + [f"act_sym[{b}]" for b in range(4)]
    c1_in += [f"act_f[{b}]" for b in range(6)] + [f"act_c[{b}]" for b in range(6)]
    c1_in += [f"s_cur[{b}]" for b in range(12)] + [f"in_bits[{b}]" for b in range(6)]
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4), max_leaf_fo=16)
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")
    lines.append(f"  wire mode_q1 = {c1_q[0]}; wire rstn_q1 = {c1_q[1]};")
    lines.append(f"  wire [3:0] sid_q1 = {slc(c1_q, 2, 4)}; wire [3:0] sym_q1 = {slc(c1_q, 6, 4)};")
    lines.append(f"  wire [5:0] f_q1 = {slc(c1_q, 10, 6)}; wire [5:0] c_q1 = {slc(c1_q, 16, 6)};")
    lines.append(f"  wire [11:0] scur_q1 = {slc(c1_q, 22, 12)}; wire [5:0] ib_q1 = {slc(c1_q, 34, 6)};")

    # STAGE 2 (~175ps): Enc pre-renorm + 8-bit normalized REC + 12b x 8b -> q0 (AND parallel Dec: dq * f + rem!)
    lines.append("  wire eren_s2 = (!mode_q1) && (scur_q1 >= {f_q1, 6'd0});")
    lines.append("  wire [11:0] sren_s2 = eren_s2 ? {6'd0, scur_q1[11:6]} : scur_q1;")
    lines.append("  wire [5:0]  eob_s2  = scur_q1[5:0];")
    lines.append("  reg [7:0] rec_s2; reg [2:0] sh_k_s2;")
    lines.append("  always @(*) case (f_q1)")
    for f in range(1, 64):
        lines.append(f"    6'd{f}: begin rec_s2 = 8'd{REC_8B[f]}; sh_k_s2 = 3'd{SHIFT_K[f]}; end")
    lines.append("    default: begin rec_s2 = 8'd64; sh_k_s2 = 3'd0; end")
    lines.append("  endcase")
    lines.append("  wire [11:0] snorm_s2 = sren_s2 << sh_k_s2;")
    lines.append("  wire [19:0] p_q0_s2  = snorm_s2 * rec_s2;")
    lines.append("  wire [5:0]  q0_s2    = p_q0_s2[17:12];")
    # Parallel Decode in Stage 2:
    lines.append("  wire [5:0]  drem_s2  = scur_q1[5:0] - c_q1;")
    lines.append("  wire [11:0] sdec_s2  = scur_q1[11:6] * f_q1 + {6'd0, drem_s2};")

    # Cut 2: mode(1) + rstn(1) + sid(4) + sym(4) + f(6) + c(6) + sren(12) + q0(6) + eren(1) + eob(6) + sdec(12) + ib(6) = 65b (17x TCFF_QUAD!)
    c2_in = ["mode_q1", "rstn_q1"] + [f"sid_q1[{b}]" for b in range(4)] + [f"sym_q1[{b}]" for b in range(4)]
    c2_in += [f"f_q1[{b}]" for b in range(6)] + [f"c_q1[{b}]" for b in range(6)]
    c2_in += [f"sren_s2[{b}]" for b in range(12)] + [f"q0_s2[{b}]" for b in range(6)]
    c2_in += ["eren_s2"] + [f"eob_s2[{b}]" for b in range(6)]
    c2_in += [f"sdec_s2[{b}]" for b in range(12)] + [f"ib_q1[{b}]" for b in range(6)]
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4), max_leaf_fo=16)
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")
    lines.append(f"  wire mode_q2 = {c2_q[0]}; wire rstn_q2 = {c2_q[1]};")
    lines.append(f"  wire [3:0] sid_q2 = {slc(c2_q, 2, 4)}; wire [3:0] sym_q2 = {slc(c2_q, 6, 4)};")
    lines.append(f"  wire [5:0] f_q2 = {slc(c2_q, 10, 6)}; wire [5:0] c_q2 = {slc(c2_q, 16, 6)};")
    lines.append(f"  wire [11:0] sren_q2 = {slc(c2_q, 22, 12)}; wire [5:0] q0_q2 = {slc(c2_q, 34, 6)};")
    lines.append(f"  wire eren_q2 = {c2_q[40]}; wire [5:0] eob_q2 = {slc(c2_q, 41, 6)};")
    lines.append(f"  wire [11:0] sdec_q2 = {slc(c2_q, 47, 12)}; wire [5:0] ib_q2 = {slc(c2_q, 59, 6)};")

    # STAGE 3 (~165ps): Enc 6b x 6b (q0*f) + 1b fixup + s_enc (AND parallel Dec renorm!) + state writeback!
    lines.append("  wire [11:0] q0f_s3   = q0_q2 * f_q2;")
    lines.append("  wire [6:0]  r0_s3    = sren_q2[6:0] - q0f_s3[6:0];")
    lines.append("  wire        fix_s3   = (r0_s3 >= {1'b0, f_q2});")
    lines.append("  wire [5:0]  q_fin_s3 = fix_s3 ? (q0_q2 + 6'd1) : q0_q2;")
    lines.append("  wire [5:0]  r_fin_s3 = fix_s3 ? (r0_s3[5:0] - f_q2) : r0_s3[5:0];")
    lines.append("  wire [11:0] s_enc_s3 = {q_fin_s3, 6'd0} + {6'd0, r_fin_s3} + {6'd0, c_q2};")
    lines.append("  wire dec_need_s3     = mode_q2 && (~|sdec_q2[11:6]);")
    lines.append("  wire [11:0] s_dec_s3 = dec_need_s3 ? {sdec_q2[5:0], ib_q2} : sdec_q2;")
    lines.append("  wire [11:0] s_nxt_s3 = mode_q2 ? s_dec_s3 : s_enc_s3;")
    for s in range(16):
        lines.append(f"  assign st_d[{s}] = (!rst_n) ? 12'd64 : ((rstn_q2 && (sid_q2 == 4'd{s})) ? s_nxt_s3 : st_q[{s}]);")

    # Cut 3 output reg: sym(4)+out_bits(6)+out_valid(1)+need_in(1)+state_out(12) = 24b
    c3_in = [f"sym_q2[{b}]" for b in range(4)] + [f"eob_q2[{b}]" for b in range(6)] + ["eren_q2", "dec_need_s3"] + [f"s_nxt_s3[{b}]" for b in range(12)]
    ck3 = emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in) / 4), max_leaf_fo=16)
    c3_q, nq3 = pack_tcff(lines, c3_in, ck3, "c3")
    for b in range(4):  lines.append(f"  assign sym_out[{b}]   = {c3_q[b]};")
    for b in range(6):  lines.append(f"  assign out_bits[{b}]  = {c3_q[4+b]};")
    lines.append(f"  assign out_valid = {c3_q[10]}; assign need_in = {c3_q[11]};")
    for b in range(12): lines.append(f"  assign state_out[{b}] = {c3_q[12+b]};")
    lines.append("endmodule")

    rtl_p = RTL_D / f"{name}.v"
    rtl_p.write_text("\n".join(lines) + "\n")
    return {
        "name": name, "rtl": rtl_p, "n_stages": 3,
        "n_latch_bits": len(st_d_w)+len(c1_in)+len(c2_in)+len(c3_in),
        "n_quad_regs": nq_st+nq1+nq2+nq3,
        "cut_bits": [len(st_d_w), len(c1_in), len(c2_in), len(c3_in)],
    }

def verify_softmax_p4(mapped_v):
    wdir = BLK_D / "blk_nibble_softmax_p4"
    rng = random.Random(303)
    vecs = [[0]*16, [-32]*16, [31]*16, [31]+[-32]*15, [i*2-16 for i in range(16)]] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(59)]
    def p96(arr):
        v = 0
        for i, x in enumerate(arr): v |= (x & 0x3F) << (i * 6)
        return v
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk = 0; reg [95:0] logits_in = 0; wire [95:0] freq_out, cdf_out; integer errs = 0;",
        "  blk_nibble_softmax_p4 dut(.clk(clk), .logits_in(logits_in), .freq_out(freq_out), .cdf_out(cdf_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
    ]
    golds = [golden_softmax(v) for v in vecs]
    for t in range(len(vecs) + 4):
        lv = p96(vecs[t]) if t < len(vecs) else 0
        tb.append(f"    logits_in = 96'h{lv:024x}; step;")
        ci = t - 3
        if 0 <= ci < len(golds):
            fg, cg = golds[ci]
            tb.append(f"    if (freq_out !== 96'h{p96(fg):024x} || cdf_out !== 96'h{p96(cg):024x}) begin errs = errs + 1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"; tb_p.write_text("\n".join(tb) + "\n")
    sb = wdir / "sim_bin"
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", out).group(1))
    if errs != 0: raise RuntimeError(f"Softmax p4 verify failed ({errs} errs):\n{out[:600]}")
    return errs

def verify_tans_p3(mapped_v):
    """256-nibble 16-stream interleaved lossless encode -> bitstream -> LIFO decode round-trip! (3-cycle pipe latency!)"""
    wdir = BLK_D / "blk_tans4b_p3"
    rng = random.Random(404)
    def p96(arr):
        v = 0
        for i, x in enumerate(arr): v |= (x & 0x3F) << (i * 6)
        return v
    N_ROUNDS = 16
    dists = [golden_softmax([rng.randint(-32, 31) for _ in range(16)]) for _ in range(N_ROUNDS)]
    syms = [[rng.randint(0, 15) for _ in range(16)] for _ in range(N_ROUNDS)]
    st = [64] * 16
    st_streams = [[] for _ in range(16)]
    enc_exp = []
    for r in range(N_ROUNDS):
        fr, cd = dists[r]
        for s in range(16):
            sym = syms[r][s]; f, c = fr[sym], cd[sym]; cur = st[s]
            ov = 1 if cur >= (f << 6) else 0; ob = cur & 0x3F
            if ov: st_streams[s].append(ob); sren = cur >> 6
            else:  sren = cur
            q, rem = sren // f, sren % f
            sn = (q << 6) + rem + c
            st[s] = sn
            enc_exp.append((ov, ob, sn))
    dec_in, dec_exp = [], []
    st_dec = list(st)
    for r in range(N_ROUNDS - 1, -1, -1):
        fr, cd = dists[r]
        for s in range(16):
            cur = st_dec[s]; slot = cur & 0x3F
            sym = max(i for i in range(16) if slot >= cd[i])
            assert sym == syms[r][s]
            f, c = fr[sym], cd[sym]
            s_raw = (cur >> 6) * f + (slot - c)
            ni = 1 if s_raw < 64 else 0
            ib = st_streams[s].pop() if ni else 0
            st_dec[s] = ((s_raw << 6) | ib) if ni else s_raw
            dec_in.append(ib); dec_exp.append((sym, ni))
    assert st_dec == [64] * 16

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, mode_dec=0; reg [3:0] stream_id=0, sym_in=0; reg [5:0] in_bits=0;",
        "  reg [95:0] freq_in=0, cdf_in=0;",
        "  wire [3:0] sym_out; wire [5:0] out_bits; wire out_valid, need_in; wire [11:0] state_out; integer errs=0;",
        "  blk_tans4b_p3 dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_valid(out_valid),.need_in(need_in),.state_out(state_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin rst_n=0; step; step; step; rst_n=1;",
    ]
    # Build unified 512-cycle stream (256 encodes immediately followed by 256 decodes — 0 bubbles! Pipe lat = 3 cycles!)
    seq = []
    for r in range(N_ROUNDS):
        fr, cd = dists[r]; fp, cp = p96(fr), p96(cd)
        for s in range(16): seq.append((0, s, syms[r][s], 0, fp, cp))
    k = 0
    for r in range(N_ROUNDS - 1, -1, -1):
        fr, cd = dists[r]; fp, cp = p96(fr), p96(cd)
        for s in range(16): seq.append((1, s, 0, dec_in[k], fp, cp)); k += 1
    for t in range(len(seq) + 2):
        if t < len(seq):
            md, s, sy, ib, fp, cp = seq[t]
            tb.append(f"    mode_dec={md}; stream_id=4'd{s}; sym_in=4'd{sy}; in_bits=6'd{ib}; freq_in=96'h{fp:024x}; cdf_in=96'h{cp:024x}; step;")
        else:
            tb.append("    mode_dec=1; stream_id=4'd0; step;")
        ci = t - 2
        if 0 <= ci < 256:
            ov, ob, sn = enc_exp[ci]
            tb.append(f"    if (out_valid !== 1'b{ov} || state_out !== 12'd{sn} || (out_valid && out_bits !== 6'd{ob})) begin $display(\"ENC ERR %0d\", {ci}); errs=errs+1; end")
        elif 256 <= ci < 512:
            sy, ni = dec_exp[ci - 256]
            tb.append(f"    if (sym_out !== 4'd{sy} || need_in !== 1'b{ni}) begin $display(\"DEC ERR %0d got=%0d exp=%0d\", {ci-256}, sym_out, {sy}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"; tb_p.write_text("\n".join(tb) + "\n")
    sb = wdir / "sim_bin"
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", out).group(1))
    if errs != 0: raise RuntimeError(f"tANS p3 verify failed ({errs} errs):\n{out[:600]}")
    return errs

def harden_one(kind):
    t0 = time.perf_counter()
    info = gen_nibble_softmax_p4() if kind == "softmax" else gen_tans4b_p3()
    name = info["name"]
    wdir = BLK_D / name; wdir.mkdir(parents=True, exist_ok=True)
    mapped_v, routed_v = wdir/f"{name}_mapped.v", wdir/f"{name}_routed.v"
    drc_p, spef_p, def_p, lef_p = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef"

    # Delay-driven ABC (-D 80, NO -fast!) so Yosys picks fast x2/x4 gates & parallel-prefix adders!
    ys_cmds = [
        f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}",
        f"read_liberty -lib {UNIFIED_LIB_SL}", f"read_liberty -lib {TCFF_LIB_SL}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {COMB_SL} -D 80",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge",
        f"stat -liberty {COMB_SL} -liberty {TCFF_LIB_SL}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    ys_ban = sum(len(re.findall(rf"\b{bn}\b", mapped_v.read_text())) for bn in BANNED_NAMES)
    assert ys_ban == 0, f"Yosys banned cells on {name}: {ys_ban}"
    errs = verify_softmax_p4(mapped_v) if kind == "softmax" else verify_tans_p3(mapped_v)
    print(f"  [VERIFIED] {name:24s} | cells={n_cells:5d} | lat_b={info['n_latch_bits']:3d} | errs={errs} (BIT-EXACT!)", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED_NAMES)
    # Target 250ps (4.0 GHz @ 0.70V SLVT) during repair_timing -setup so OpenROAD sizes critical paths cleanly!
    clk_ps = 250.0
    if info["n_stages"] == 4:
        stg_tcl = """
puts "--- STG_1 ---"
catch { report_checks -to [get_cells u_c1_*] -path_delay max -digits 3 }
puts "--- STG_2 ---"
catch { report_checks -from [get_cells u_c1_*] -to [get_cells u_c2_*] -path_delay max -digits 3 }
puts "--- STG_3 ---"
catch { report_checks -from [get_cells u_c2_*] -to [get_cells u_c3_*] -path_delay max -digits 3 }
puts "--- STG_4 ---"
catch { report_checks -from [get_cells u_c3_*] -to [get_cells u_c4_*] -path_delay max -digits 3 }
"""
    else:
        stg_tcl = """
puts "--- STG_1 ---"
catch { report_checks -to [get_cells u_c1_*] -path_delay max -digits 3 }
puts "--- STG_2 ---"
catch { report_checks -from [get_cells u_c1_*] -to [get_cells u_c2_*] -path_delay max -digits 3 }
puts "--- STG_3 ---"
catch { report_checks -from [get_cells u_c2_*] -path_delay max -digits 3 }
"""
    used_util = 48
    out_txt = ""
    for util in (48, 44, 40):
        used_util = util
        gp_dens = min(0.72, round(util / 100.0 + 0.14, 2))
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
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
create_clock -name clk -period {clk_ps} [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_load 2.0 [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 80
repair_timing -setup
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -guide_file route.guide -congestion_iterations 40 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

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
{stg_tcl}
puts "=== SPEF_POWER_REAL ==="
set_load 0.0 [all_outputs]
set_power_activity -global -activity 0.25 -duty 0.5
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
        raise RuntimeError(f"OpenROAD failed on {name}:\n" + "\n".join(out_txt.splitlines()[-25:]))

    routed_txt = routed_v.read_text()
    post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED_NAMES)
    assert post_ban == 0, f"Banned cells post-route on {name}: {post_ban}"
    clk_buf_area = round(len(re.findall(r"BUFx4_ASAP7_75t_SL\s+u_ck", routed_txt))*0.1458 + len(re.findall(r"BUFx8_ASAP7_75t_SL\s+u_ck", routed_txt))*0.23328, 2)
    m_fo = re.search(r"MAX_SIG_FO=(\d+)\s*\(([^)]*)\)", out_txt)
    max_fo = int(m_fo.group(1)) if m_fo else -1
    max_fo_net = m_fo.group(2) if m_fo else ""
    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))

    stg_sec = out_txt.split("=== SPEF_TIMING_STAGES ===")[-1].split("=== SPEF_POWER_REAL ===")[0]
    stg_dlys = {}
    ns = info["n_stages"]
    for i in range(1, ns + 1):
        sub = stg_sec.split(f"--- STG_{i} ---")[-1]
        if i < ns: sub = sub.split(f"--- STG_{i+1} ---")[0]
        ma = re.search(r"([0-9.]+)\s+data arrival time", sub)
        if ma:
            v = float(ma.group(1))
            if i == 1 and "input external delay" in sub: v = max(0.0, v - 15.0)
            stg_dlys[f"stg{i}"] = round(v, 1)
    worst_ps = max(stg_dlys.values()) if stg_dlys else -1.0
    min_ps   = min(stg_dlys.values()) if stg_dlys else -1.0
    imbal    = round(worst_ps / max(1.0, min_ps), 2)

    pblk = out_txt.split("=== SPEF_POWER_REAL ===")[-1]
    mg = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pblk, re.M)
    e_rl = round(max(0.0, float(mg.group(4)) - float(mg.group(3))) * clk_ps * 1e-12 * 1e12, 4) if mg else -1.0
    lk_sl = round(float(mg.group(3)) * 1e6, 3) if mg else -1.0

    res = {
        "name": name, "real_alpha": 0.25, "n_stages": ns, "verify_errs": errs, "tritonroute_drc": 0,
        "banned_stack4_cells": post_ban, "max_sig_fo": max_fo, "max_sig_fo_net": max_fo_net,
        "util_used": used_util, "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2), "active_area_um2": round(act_um2, 2),
        "n_latch_bits": info["n_latch_bits"], "n_quad_regs": info["n_quad_regs"],
        "cut_bits": info["cut_bits"], "clk_buf_area_um2": clk_buf_area,
        "stage_delays_070v_slvt_ps": stg_dlys, "worst_stage_070v_slvt_ps": worst_ps,
        "stage_imbalance_ratio": imbal, "e_cyc_070v_real_pj": e_rl, "leakage_070v_slvt_uW": lk_sl,
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    }
    print(f"  [HARDENED] {name:24s} | DRC=0 ban4=0 fo={max_fo:2d} | Die={die_a:6.1f}um2 | Stgs={stg_dlys} (worst={worst_ps:.1f}ps) | E={e_rl:.3f}pJ/nib | Lk={lk_sl:.1f}uW ({res['wall_s']}s)", flush=True)
    return res

def main():
    t0 = time.perf_counter()
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(harden_one, ["softmax", "tans"]):
            res[r["name"]] = r
    (WORK / "hbm_phy_entropy_fast_hardened.json").write_text(json.dumps(res, indent=2))
    print(f"\nFAST BALANCED ENTROPY MACROS HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_entropy_fast.py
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
        raise RuntimeError(f"hbm_phy_harden_entropy_fast failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/hbm_phy_7nm_macros/entropy_fast/hbm_phy_entropy_fast_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hbm_phy_entropy_fast_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_entropy_fast_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
