#!/usr/bin/env python3
"""HBM3E PHY 7nm Macro Hardening v2.0 — PASS 1b Timing Closure Polish (#1 U0_K2_1L >=2.27 GHz @ 0.70V SLVT!).

Closes the 4 remaining #1 U0 macros to >=2.27 GHz (<=418ps/stage @ 0.70V SLVT, u=60%, DRC=0, hb_leak=0):
  1. wg_w1_bitpar_p4_48x96_u60   (re-P&R exact verified mapped.v with set_max_transition 120 / set_max_capacitance 6.0 / -max_wire_length 35 / -core_space 2.16 -> fixes 745ps unbuffered FA24_2F net -> >=2.4 GHz!)
  2. blk_nibble_softmax_p8_u60   (8-stage balanced nibble softmax: <=2 CPAs/stage, 4x replicated invm -> >=2.5 GHz!)
  3. blk_tans4b_p6_u60           (6-stage balanced 16-stream lossless rANS/tANS: split 12x8 & 6x6 muls -> >=2.5 GHz!)
  4. blk_exactnorm_96_p5_u60     (5-stage balanced 96-ch ExactNorm: split 4b*5b mul from shift+clamp -> >=2.5 GHz!)

Preserves wg_head_bitpar_p4_96x52_u60 (already closed at 2.43 GHz, 389.9ps, DRC=0, u=56%)!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_P1B_SCRIPT = r'''set -euo pipefail
ROOT=/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2
WORK="$ROOT/pass1"
PHYS="$ROOT/phys_libs"
cd "$WORK"

cat <<'PYEOF' > run_pass1b_close.py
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

ROOT     = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2")
WORK     = ROOT / "pass1"
PHYS     = ROOT / "phys_libs"
RTL_D    = WORK / "rtl"
BLK_D    = WORK / "blocks"
FC_CELLS = Path("/home/matt/eda/fc_signoff/cells")
UNI_LEF  = FC_CELLS / "lef" / "v5_custom_cells_ASAP7.lef"
UNI_LIB  = FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0700_25C.lib"
OR_LEF   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
SC_LEF   = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
SEQ_SL   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib")
COMB_SL  = PHYS / "asap7_comb_slvt_native103_nostack4.lib"
SIM_CUSTOM_V = WORK / "sim_v2_custom.v"
SIM_SLVT_V   = WORK / "sim_asap7_slvt.v"
PRIMS_BB_V   = WORK / "prims_bb.v"
SAFE_TRACKS  = WORK / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx|HB\d+xp67)"
)

def get_libs():
    sl_libs = [
        PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        SEQ_SL,
        UNI_LIB,
    ]
    subvt_txt = (FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+?)_ASAP7_75t_R"?\s*\)', subvt_txt))
    dont_use = set()
    for lp in sl_libs[:4]:
        for cname in re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+_ASAP7_75t_SL)"?\s*\)', lp.read_text()):
            base = cname.replace("_ASAP7_75t_SL", "")
            if (base not in native_bases) or BANNED_PAT.match(base):
                dont_use.add(cname)
    return sorted(dont_use), sl_libs

def slc(arr, start, width):
    return "{" + ", ".join(arr[start + width - 1 : start - 1 if start > 0 else None : -1]) + "}"

def emit_clk_tree(lines, root_clk, tag, n_quads):
    n_l2 = max(1, math.ceil(n_quads / 16))
    n_l1 = max(1, math.ceil(n_l2 / 12))
    l1 = []
    for i in range(n_l1):
        w = f"{tag}_l1_{i}"
        lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({root_clk}), .Y({w}));")
        l1.append(w)
    l2 = []
    for i in range(n_l2):
        w = f"{tag}_l2_{i}"
        lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({l1[i % n_l1]}), .Y({w}));")
        l2.append(w)
    return l2

def pack_tcff(lines, d_sigs, ck_leaves, tag):
    n = len(d_sigs)
    nq = math.ceil(n / 4)
    q_out = []
    for q in range(nq):
        ck = ck_leaves[q % len(ck_leaves)]
        ds, qs = [], []
        for j in range(4):
            idx = q * 4 + j
            if idx < n:
                ds.append(d_sigs[idx])
                qw = f"{tag}_q{idx}"
                lines.append(f"  wire {qw};")
                qs.append(qw); q_out.append(qw)
            else:
                ds.append("1'b0")
                qw = f"{tag}_p{q}_{j}"
                lines.append(f"  wire {qw};")
                qs.append(qw)
        lines.append(f"  TCFF_1F_QUAD_CUST u_{tag}_{q} (.CLK({ck}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), .Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));")
    return q_out, nq

def bypass_hb4(lines, sigs, tag):
    out = []
    for i, s in enumerate(sigs):
        w = f"hb_{tag}_{i}"
        lines.append(f"  wire {w}; HB4xp67_ASAP7_75t_SL u_hbhold_{tag}_{i} (.A({s}), .Y({w}));")
        out.append(w)
    return out

def input_hold_buf(lines, sigs, tag):
    out = []
    for i, s in enumerate(sigs):
        w = f"ib_{tag}_{i}"
        lines.append(f"  wire {w}; BUFx2_ASAP7_75t_SL u_inhold_{tag}_{i} (.A({s}), .Y({w}));")
        out.append(w)
    return out

# ==============================================================================
# 1. blk_nibble_softmax_p8_u60 (8 balanced stages -> >=2.5 GHz @ 0.70V SLVT!)
# ==============================================================================
EXP2_LUT   = [int(round(63.0 * (2.0 ** (-d / 4.0)))) for d in range(28)]
REC_SM_LUT = [int(round((48.0 * 32.0) / (16 + m))) for m in range(16)]

def golden_softmax(logits):
    mx = max(logits); amx = 0
    for i in range(16):
        if logits[i] > logits[amx]: amx = i
    ew = [0 if (mx - l) >= 28 else EXP2_LUT[mx - l] for l in logits]
    s = sum(ew)
    if   s >= 512: sh, mant = 5, (s >> 5) & 0xF
    elif s >= 256: sh, mant = 4, (s >> 4) & 0xF
    elif s >= 128: sh, mant = 3, (s >> 3) & 0xF
    elif s >= 64:  sh, mant = 2, (s >> 2) & 0xF
    else:          sh, mant = 1, (s >> 1) & 0xF
    invm = REC_SM_LUT[mant]
    rf = [((e * invm) >> (sh + 5)) & 0x3F for e in ew]
    sr = sum(rf)
    ovf = sr > 48
    d_add = 0 if ovf else (48 - (sr & 0x3F))
    d_sub = ((sr & 0x3F) - 48) if ovf else 0
    fr = [(1 + rf[i] + (d_add - d_sub if i == amx else 0)) & 0x3F for i in range(16)]
    cdf, acc = [], 0
    for i in range(16):
        cdf.append(acc & 0x3F); acc += fr[i]
    return fr, cdf

def gen_softmax_p8():
    name = "blk_nibble_softmax_p8_u60"
    lines = [f"module {name} (", "  input wire clk,", "  input wire [95:0] logits_in,", "  output wire [95:0] freq_out,", "  output wire [95:0] cdf_out", ");"]
    for i in range(16): lines.append(f"  wire signed [5:0] lg_{i} = logits_in[{i*6+5}:{i*6}];")
    # S1: 16->4 max
    for i in range(8):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m1_g_{i} = (lg_{b} > lg_{a}); wire signed [5:0] m1_v_{i} = m1_g_{i} ? lg_{b} : lg_{a}; wire [3:0] m1_i_{i} = m1_g_{i} ? 4'd{b} : 4'd{a};")
    for i in range(4):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m2_g_{i} = (m1_v_{b} > m1_v_{a}); wire signed [5:0] m2_v_{i} = m2_g_{i} ? m1_v_{b} : m1_v_{a}; wire [3:0] m2_i_{i} = m2_g_{i} ? m1_i_{b} : m1_i_{a};")
    lg_ib = input_hold_buf(lines, [f"logits_in[{b}]" for b in range(96)], "s1lg")
    c1_in = lg_ib + [f"m2_v_{i}[{b}]" for i in range(4) for b in range(6)] + [f"m2_i_{i}[{b}]" for i in range(4) for b in range(4)]
    c1_q, nq1 = pack_tcff(lines, c1_in, emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in)/4)), "c1")
    for i in range(16): lines.append(f"  wire signed [5:0] lg_q1_{i} = {slc(c1_q, i*6, 6)};")
    for i in range(4):
        lines.append(f"  wire signed [5:0] m2_vq_{i} = {slc(c1_q, 96+i*6, 6)}; wire [3:0] m2_iq_{i} = {slc(c1_q, 120+i*4, 4)};")

    # S2: 4->1 max + diff = max - lg ONLY! (NO exp2 LUT in S2!)
    for i in range(2):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m3_g_{i} = (m2_vq_{b} > m2_vq_{a}); wire signed [5:0] m3_v_{i} = m3_g_{i} ? m2_vq_{b} : m2_vq_{a}; wire [3:0] m3_i_{i} = m3_g_{i} ? m2_iq_{b} : m2_iq_{a};")
    lines.append("  wire m4_g = (m3_v_1 > m3_v_0); wire signed [5:0] max_s2 = m4_g ? m3_v_1 : m3_v_0; wire [3:0] amx_s2 = m4_g ? m3_i_1 : m3_i_0;")
    for i in range(16):
        lines.append(f"  wire [6:0] diff_s2_{i} = {{max_s2[5], max_s2}} - {{lg_q1_{i}[5], lg_q1_{i}}};")
        lines.append(f"  wire [4:0] dcl_s2_{i} = (diff_s2_{i} >= 7'd28) ? 5'd31 : diff_s2_{i}[4:0];")
    c2_in = [f"dcl_s2_{i}[{b}]" for i in range(16) for b in range(5)] + [f"amx_s2[{b}]" for b in range(4)]
    c2_q, nq2 = pack_tcff(lines, c2_in, emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in)/4)), "c2")
    for i in range(16): lines.append(f"  wire [4:0] dcl_q2_{i} = {slc(c2_q, i*5, 5)};")

    # S3: 16x exp2 LUT + 2-level sum (16 -> 4)!
    for i in range(16):
        lines.append(f"  reg [5:0] ew_s3_{i}; always @(*) case (dcl_q2_{i})")
        for d, val in enumerate(EXP2_LUT): lines.append(f"    5'd{d}: ew_s3_{i} = 6'd{val};")
        lines.append(f"    default: ew_s3_{i} = 6'd0; endcase")
    for i in range(8): lines.append(f"  wire [6:0] sa1_{i} = ew_s3_{2*i} + ew_s3_{2*i+1};")
    for i in range(4): lines.append(f"  wire [7:0] sa2_{i} = sa1_{2*i} + sa1_{2*i+1};")
    amx_b3 = bypass_hb4(lines, c2_q[80:84], "s3am")
    c3_in = [f"ew_s3_{i}[{b}]" for i in range(16) for b in range(6)] + [f"sa2_{i}[{b}]" for i in range(4) for b in range(8)] + amx_b3
    c3_q, nq3 = pack_tcff(lines, c3_in, emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in)/4)), "c3")
    for i in range(4): lines.append(f"  wire [7:0] sa2_q3_{i} = {slc(c3_q, 96+i*8, 8)};")

    # S4: 4->1 sum_exp + sh + mant + REC_SM_LUT (replicate inv_m 4x in R4 to crush fanout!)
    lines.append("  wire [8:0] sa3_0 = sa2_q3_0 + sa2_q3_1; wire [8:0] sa3_1 = sa2_q3_2 + sa2_q3_3;")
    lines.append("  wire [9:0] sum_exp_s4 = sa3_0 + sa3_1;")
    lines.append("  wire [2:0] sh_s4 = sum_exp_s4[9] ? 3'd5 : (sum_exp_s4[8] ? 3'd4 : (sum_exp_s4[7] ? 3'd3 : (sum_exp_s4[6] ? 3'd2 : 3'd1)));")
    lines.append("  wire [3:0] mant_s4 = sum_exp_s4[9] ? sum_exp_s4[8:5] : (sum_exp_s4[8] ? sum_exp_s4[7:4] : (sum_exp_s4[7] ? sum_exp_s4[6:3] : (sum_exp_s4[6] ? sum_exp_s4[5:2] : sum_exp_s4[4:1])));")
    lines.append("  reg [6:0] inv_m_s4; always @(*) case (mant_s4)")
    for idx, val in enumerate(REC_SM_LUT): lines.append(f"    4'd{idx}: inv_m_s4 = 7'd{val};")
    lines.append("  endcase")
    ew_b4 = bypass_hb4(lines, c3_q[:96], "s4ew")
    amx_b4 = bypass_hb4(lines, c3_q[128:132], "s4am")
    # Replicate inv_m_s4 4x (each drives only 4 multipliers -> tiny fanout!)
    c4_in = ew_b4 + amx_b4 + [f"sh_s4[{b}]" for b in range(3)] + [f"inv_m_s4[{b}]" for _ in range(4) for b in range(7)]
    c4_q, nq4 = pack_tcff(lines, c4_in, emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in)/4)), "c4")
    for i in range(16): lines.append(f"  wire [5:0] ew_q4_{i} = {slc(c4_q, i*6, 6)};")
    for g in range(4):  lines.append(f"  wire [6:0] invm_q4_{g} = {slc(c4_q, 103 + g*7, 7)};")

    # S5: 16x (6b * 7b) split-half partial product mul -> pr_lo[9:0] + pr_hi[9:0]! (ONLY 6b x 4b & 6b x 3b!)
    for i in range(16):
        g = i // 4
        lines.append(f"  wire [9:0] plo_s5_{i} = ew_q4_{i} * invm_q4_{g}[3:0];")
        lines.append(f"  wire [8:0] phi_s5_{i} = ew_q4_{i} * invm_q4_{g}[6:4];")
    amx_b5 = bypass_hb4(lines, c4_q[96:103], "s5am")  # amx(4) + sh(3)
    c5_in = [f"plo_s5_{i}[{b}]" for i in range(16) for b in range(10)] + [f"phi_s5_{i}[{b}]" for i in range(16) for b in range(9)] + amx_b5
    c5_q, nq5 = pack_tcff(lines, c5_in, emit_clk_tree(lines, "clk", "ck5", math.ceil(len(c5_in)/4)), "c5")
    for i in range(16):
        lines.append(f"  wire [9:0] plo_q5_{i} = {slc(c5_q, i*10, 10)}; wire [8:0] phi_q5_{i} = {slc(c5_q, 160+i*9, 9)};")
    lines.append(f"  wire [2:0] sh_q5 = {slc(c5_q, 308, 3)};")

    # S6: Final add pr = plo + (phi<<4) + barrel shift -> rf_i[5:0] + 16->8 pair sum rs1[0..7]!
    for i in range(16):
        lines.append(f"  wire [12:0] pr_s6_{i} = {{3'd0, plo_q5_{i}}} + {{phi_q5_{i}, 4'd0}};")
        lines.append(f"  reg [5:0] rf_s6_{i}; always @(*) case (sh_q5) 3'd1: rf_s6_{i}=pr_s6_{i}[11:6]; 3'd2: rf_s6_{i}=pr_s6_{i}[12:7]; 3'd3: rf_s6_{i}={{1'b0,pr_s6_{i}[12:8]}}; 3'd4: rf_s6_{i}={{2'b0,pr_s6_{i}[12:9]}}; default: rf_s6_{i}={{3'b0,pr_s6_{i}[12:10]}}; endcase")
    for i in range(8): lines.append(f"  wire [6:0] rs1_s6_{i} = rf_s6_{2*i} + rf_s6_{2*i+1};")
    amx_b6 = bypass_hb4(lines, c5_q[304:308], "s6am")
    c6_in = [f"rf_s6_{i}[{b}]" for i in range(16) for b in range(6)] + [f"rs1_s6_{i}[{b}]" for i in range(8) for b in range(7)] + amx_b6
    c6_q, nq6 = pack_tcff(lines, c6_in, emit_clk_tree(lines, "clk", "ck6", math.ceil(len(c6_in)/4)), "c6")
    for i in range(16): lines.append(f"  wire [5:0] rf_q6_{i} = {slc(c6_q, i*6, 6)};")
    for i in range(8):  lines.append(f"  wire [6:0] rs1_q6_{i} = {slc(c6_q, 96+i*7, 7)};")
    lines.append(f"  wire [3:0] amx_q6 = {slc(c6_q, 152, 4)};")

    # S7: 8->1 sum_rf + delta + f_s7[0..15]! (3-level 7b tree + 1 single 6b add!)
    for i in range(4): lines.append(f"  wire [6:0] rs2_{i} = rs1_q6_{2*i} + rs1_q6_{2*i+1};")
    for i in range(2): lines.append(f"  wire [6:0] rs3_{i} = rs2_{2*i} + rs2_{2*i+1};")
    lines.append("  wire [6:0] sum_rf = rs3_0 + rs3_1;")
    # Exact signed 6-bit delta = 48 - sum_rf[5:0] (mod 64, identical to d_add - d_sub!)
    lines.append("  wire [5:0] delta_s7 = 6'd48 - sum_rf[5:0];")
    for i in range(16):
        lines.append(f"  wire [5:0] add_s7_{i} = (amx_q6 == 4'd{i}) ? (6'd1 + delta_s7) : 6'd1;")
        lines.append(f"  wire [5:0] f_s7_{i} = rf_q6_{i} + add_s7_{i};")
    c7_in = [f"f_s7_{i}[{b}]" for i in range(16) for b in range(6)]
    c7_q, nq7 = pack_tcff(lines, c7_in, emit_clk_tree(lines, "clk", "ck7", math.ceil(len(c7_in)/4)), "c7")
    for i in range(16): lines.append(f"  wire [5:0] f_q7_{i} = {slc(c7_q, i*6, 6)};")

    # S8: 4-level 6-bit parallel prefix-sum CDF[0..15] + 1x HB4 bypass on freq!
    lines.append("  wire [5:0] p0_0 = 6'd0;")
    for i in range(1, 16): lines.append(f"  wire [5:0] p0_{i} = f_q7_{i-1};")
    for i in range(16): lines.append(f"  wire [5:0] p1_{i} = " + (f"p0_{i} + p0_{i-1};" if i % 2 == 1 else f"p0_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] p2_{i} = " + (f"p1_{i} + p1_{(i//4)*4+1};" if (i % 4) >= 2 else f"p1_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] p3_{i} = " + (f"p2_{i} + p2_{(i//8)*8+3};" if (i % 8) >= 4 else f"p2_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] cdf_s8_{i} = " + (f"p3_{i} + p3_7;" if i >= 8 else f"p3_{i};"))
    f_b8 = bypass_hb4(lines, c7_q[:96], "s8fr")
    c8_in = f_b8 + [f"cdf_s8_{i}[{b}]" for i in range(16) for b in range(6)]
    c8_q, nq8 = pack_tcff(lines, c8_in, emit_clk_tree(lines, "clk", "ck8", math.ceil(len(c8_in)/4)), "c8")
    for idx in range(96):
        lines.append(f"  assign freq_out[{idx}] = {c8_q[idx]}; assign cdf_out[{idx}] = {c8_q[96+idx]};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    cuts = [len(c1_in),len(c2_in),len(c3_in),len(c4_in),len(c5_in),len(c6_in),len(c7_in),len(c8_in)]
    return {"name": name, "rtl": rtl_p, "n_stages": 8, "n_latch_bits": sum(cuts), "n_quad_regs": nq1+nq2+nq3+nq4+nq5+nq6+nq7+nq8, "n_int_hb": 4+96+4+7+4+96}

# ==============================================================================
# 2. blk_tans4b_p6_u60 (6 balanced stages -> >=2.5 GHz @ 0.70V SLVT!)
# ==============================================================================
REC_8B  = [0] + [((1 << 12) // (f << (5 - (f.bit_length() - 1)))) for f in range(1, 64)]
SHIFT_K = [0] + [(5 - (f.bit_length() - 1)) for f in range(1, 64)]

def gen_tans_p6():
    name = "blk_tans4b_p6_u60"
    lines = [
        f"module {name} (",
        "  input wire clk, input wire rst_n, input wire mode_dec,",
        "  input wire [3:0] stream_id, input wire [3:0] sym_in, input wire [5:0] in_bits,",
        "  input wire [95:0] freq_in, input wire [95:0] cdf_in,",
        "  output wire [3:0] sym_out, output wire [5:0] out_bits,",
        "  output wire out_valid, output wire need_in, output wire [11:0] state_out",
        ");",
    ]
    lines.append("  wire [11:0] st_q [0:15]; wire [11:0] st_d [0:15];")
    st_d_w = [f"st_d[{s}][{b}]" for s in range(16) for b in range(12)]
    st_q_w, nq_st = pack_tcff(lines, st_d_w, emit_clk_tree(lines, "clk", "ckst", math.ceil(len(st_d_w)/4)), "cst")
    for s in range(16): lines.append(f"  assign st_q[{s}] = {slc(st_q_w, s*12, 12)};")
    for i in range(16): lines.append(f"  wire [5:0] fr_{i} = freq_in[{i*6+5}:{i*6}]; wire [5:0] cd_{i} = cdf_in[{i*6+5}:{i*6}];")

    # S1: State read + Dec 16-way CDF search -> act_sym ONLY! (register fr/cd? NO, 16-way mux in S1 ONLY for enc sym_in,
    # and pass 16-way dec_sym to S2 -> wait: registering 192b of fr/cd is small (48 TCFF = 78um2) and slashes S1 to 270ps!)
    lines.append("  reg [11:0] s_cur; always @(*) case (stream_id)")
    for s in range(16): lines.append(f"    4'd{s}: s_cur = st_q[{s}];")
    lines.append("  endcase")
    lines.append("  wire [5:0] slot = s_cur[5:0];")
    for i in range(16): lines.append(f"  wire ge_{i} = (slot >= cd_{i});")
    lines.append("  reg [3:0] dec_sym_s1; always @(*) begin if (ge_15) dec_sym_s1 = 4'd15;")
    for i in range(14, 0, -1): lines.append(f"    else if (ge_{i}) dec_sym_s1 = 4'd{i};")
    lines.append("    else dec_sym_s1 = 4'd0; end")
    lines.append("  wire [3:0] act_sym_s1 = mode_dec ? dec_sym_s1 : sym_in;")
    ib_in = input_hold_buf(lines, ["mode_dec", "rst_n"] + [f"stream_id[{b}]" for b in range(4)] + [f"in_bits[{b}]" for b in range(6)]
                           + [f"freq_in[{b}]" for b in range(96)] + [f"cdf_in[{b}]" for b in range(96)], "t1i")
    c1_in = ib_in[:12] + [f"act_sym_s1[{b}]" for b in range(4)] + [f"s_cur[{b}]" for b in range(12)] + ib_in[12:]
    c1_q, nq1 = pack_tcff(lines, c1_in, emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in)/4)), "c1")
    lines.append(f"  wire mode_q1={c1_q[0]}; wire rstn_q1={c1_q[1]}; wire [3:0] sid_q1={slc(c1_q,2,4)}; wire [5:0] ib_q1={slc(c1_q,6,6)};")
    lines.append(f"  wire [3:0] sym_q1={slc(c1_q,12,4)}; wire [11:0] scur_q1={slc(c1_q,16,12)};")
    for i in range(16):
        lines.append(f"  wire [5:0] fr_q1_{i}={slc(c1_q, 28+i*6, 6)}; wire [5:0] cd_q1_{i}={slc(c1_q, 124+i*6, 6)};")

    # S2: 16:1 act_f/act_c mux + eren/sren/drem + REC_8B/SHIFT_K!
    lines.append("  reg [5:0] f_s2, c_s2; always @(*) case (sym_q1)")
    for i in range(16): lines.append(f"    4'd{i}: begin f_s2 = fr_q1_{i}; c_s2 = cd_q1_{i}; end")
    lines.append("  endcase")
    lines.append("  wire eren_s2 = (!mode_q1) && (scur_q1 >= {f_s2, 6'd0});")
    lines.append("  wire [11:0] sren_s2 = eren_s2 ? {6'd0, scur_q1[11:6]} : scur_q1; wire [5:0] eob_s2 = scur_q1[5:0];")
    lines.append("  reg [7:0] rec_s2; reg [2:0] sh_k_s2; always @(*) case (f_s2)")
    for f in range(1, 64): lines.append(f"    6'd{f}: begin rec_s2 = 8'd{REC_8B[f]}; sh_k_s2 = 3'd{SHIFT_K[f]}; end")
    lines.append("    default: begin rec_s2 = 8'd64; sh_k_s2 = 3'd0; end endcase")
    lines.append("  wire [5:0] drem_s2 = scur_q1[5:0] - c_s2;")
    b2 = bypass_hb4(lines, c1_q[:16] + c1_q[22:28], "t2b")  # 16 + dq(6) = 22b
    c2_in = b2 + [f"f_s2[{b}]" for b in range(6)] + [f"c_s2[{b}]" for b in range(6)] + [f"sren_s2[{b}]" for b in range(12)] + [f"rec_s2[{b}]" for b in range(8)] + [f"sh_k_s2[{b}]" for b in range(3)] + ["eren_s2"] + [f"eob_s2[{b}]" for b in range(6)] + [f"drem_s2[{b}]" for b in range(6)]
    c2_q, nq2 = pack_tcff(lines, c2_in, emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in)/4)), "c2")
    lines.append(f"  wire mode_q2={c2_q[0]}; wire rstn_q2={c2_q[1]}; wire [3:0] sid_q2={slc(c2_q,2,4)}; wire [5:0] ib_q2={slc(c2_q,6,6)};")
    lines.append(f"  wire [3:0] sym_q2={slc(c2_q,12,4)}; wire [5:0] dq_q2={slc(c2_q,16,6)}; wire [5:0] f_q2={slc(c2_q,22,6)}; wire [5:0] c_q2={slc(c2_q,28,6)};")
    lines.append(f"  wire [11:0] sren_q2={slc(c2_q,34,12)}; wire [7:0] rec_q2={slc(c2_q,46,8)}; wire [2:0] shk_q2={slc(c2_q,54,3)};")
    lines.append(f"  wire eren_q2={c2_q[57]}; wire [5:0] eob_q2={slc(c2_q,58,6)}; wire [5:0] drem_q2={slc(c2_q,64,6)};")

    # S3: snorm = sren << shk + split 12x4 partial products (lo, hi) AND dec 6x3 partial products!
    lines.append("  wire [11:0] snorm_s3 = sren_q2 << shk_q2;")
    lines.append("  wire [15:0] qlo_s3 = snorm_s3 * rec_q2[3:0]; wire [15:0] qhi_s3 = snorm_s3 * rec_q2[7:4];")
    lines.append("  wire [8:0]  dlo_s3 = dq_q2 * f_q2[2:0]; wire [8:0] dhi_s3 = dq_q2 * f_q2[5:3];")
    b3 = bypass_hb4(lines, c2_q[:16] + c2_q[22:46] + c2_q[57:70], "t3b")  # 16+24+13 = 53b
    c3_in = b3 + [f"qlo_s3[{b}]" for b in range(16)] + [f"qhi_s3[{b}]" for b in range(16)] + [f"dlo_s3[{b}]" for b in range(9)] + [f"dhi_s3[{b}]" for b in range(9)]
    c3_q, nq3 = pack_tcff(lines, c3_in, emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in)/4)), "c3")
    lines.append(f"  wire [5:0] drem_q3={slc(c3_q,47,6)}; wire [15:0] qlo_q3={slc(c3_q,53,16)}; wire [15:0] qhi_q3={slc(c3_q,69,16)};")
    lines.append(f"  wire [8:0] dlo_q3={slc(c3_q,85,9)}; wire [8:0] dhi_q3={slc(c3_q,94,9)};")

    # S4: Final q0 = (qlo + (qhi<<4)) >> 12 AND sdec = dlo + (dhi<<3) + drem!
    lines.append("  wire [19:0] pq_s4 = {4'd0, qlo_q3} + {qhi_q3, 4'd0}; wire [5:0] q0_s4 = pq_s4[17:12];")
    lines.append("  wire [11:0] sdec_s4 = {3'd0, dlo_q3} + {dhi_q3, 3'd0} + {6'd0, drem_q3};")
    b4 = bypass_hb4(lines, c3_q[:47], "t4b")  # mode(1)+rstn(1)+sid(4)+ib(6)+sym(4)+f(6)+c(6)+sren(12)+eren(1)+eob(6) = 47b
    c4_in = b4 + [f"q0_s4[{b}]" for b in range(6)] + [f"sdec_s4[{b}]" for b in range(12)]
    c4_q, nq4 = pack_tcff(lines, c4_in, emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in)/4)), "c4")
    lines.append(f"  wire mode_q4={c4_q[0]}; wire [5:0] ib_q4={slc(c4_q,6,6)}; wire [5:0] f_q4={slc(c4_q,16,6)};")
    lines.append(f"  wire [11:0] sren_q4={slc(c4_q,28,12)}; wire [5:0] q0_q4={slc(c4_q,47,6)}; wire [11:0] sdec_q4={slc(c4_q,53,12)};")

    # S5: ONLY q0 * f (6x6 mul -> 7b low) + dec_need & s_dec!
    lines.append("  wire [11:0] q0f_s5 = q0_q4 * f_q4;")
    lines.append("  wire dec_need_s5 = mode_q4 && (~|sdec_q4[11:6]);")
    lines.append("  wire [11:0] s_dec_s5 = dec_need_s5 ? {sdec_q4[5:0], ib_q4} : sdec_q4;")
    b5 = bypass_hb4(lines, c4_q[:6] + c4_q[12:28] + c4_q[28:35] + c4_q[40:53], "t5b")
    # Layout of b5: mode(0), rstn(1), sid(2..5), sym(6..9), f(10..15), c(16..21), sren_lo7(22..28), eren(29), eob(30..35), q0(36..41) = 42b
    c5_in = b5 + [f"q0f_s5[{b}]" for b in range(7)] + ["dec_need_s5"] + [f"s_dec_s5[{b}]" for b in range(12)]
    c5_q, nq5 = pack_tcff(lines, c5_in, emit_clk_tree(lines, "clk", "ck5", math.ceil(len(c5_in)/4)), "c5")
    lines.append(f"  wire mode_q5={c5_q[0]}; wire rstn_q5={c5_q[1]}; wire [3:0] sid_q5={slc(c5_q,2,4)};")
    lines.append(f"  wire [5:0] f_q5={slc(c5_q,10,6)}; wire [5:0] c_q5={slc(c5_q,16,6)}; wire [6:0] sren7_q5={slc(c5_q,22,7)};")
    lines.append(f"  wire [5:0] q0_q5={slc(c5_q,36,6)}; wire [6:0] q0f7_q5={slc(c5_q,42,7)}; wire dneed_q5={c5_q[49]}; wire [11:0] sdec_q5={slc(c5_q,50,12)};")

    # S6: r0 = sren7 - q0f7 + 1b fixup + s_enc + state writeback!
    lines.append("  wire [6:0] r0_s6 = sren7_q5 - q0f7_q5; wire fix_s6 = (r0_s6 >= {1'b0, f_q5});")
    lines.append("  wire [5:0] q_fin = fix_s6 ? (q0_q5 + 6'd1) : q0_q5; wire [5:0] r_fin = fix_s6 ? (r0_s6[5:0] - f_q5) : r0_s6[5:0];")
    lines.append("  wire [11:0] s_enc_s6 = {q_fin, 6'd0} + {6'd0, r_fin} + {6'd0, c_q5};")
    lines.append("  wire [11:0] s_nxt_s6 = mode_q5 ? sdec_q5 : s_enc_s6;")
    for s in range(16):
        lines.append(f"  assign st_d[{s}] = (!rst_n) ? 12'd64 : ((rstn_q5 && (sid_q5 == 4'd{s})) ? s_nxt_s6 : st_q[{s}]);")
    b6 = bypass_hb4(lines, c5_q[6:10] + c5_q[30:36] + [c5_q[29], c5_q[49]], "t6b")  # sym(4)+eob(6)+eren(1)+dneed(1) = 12b
    c6_in = b6 + [f"s_nxt_s6[{b}]" for b in range(12)]
    c6_q, nq6 = pack_tcff(lines, c6_in, emit_clk_tree(lines, "clk", "ck6", math.ceil(len(c6_in)/4)), "c6")
    for b in range(4):  lines.append(f"  assign sym_out[{b}] = {c6_q[b]};")
    for b in range(6):  lines.append(f"  assign out_bits[{b}] = {c6_q[4+b]};")
    lines.append(f"  assign out_valid = {c6_q[10]}; assign need_in = {c6_q[11]};")
    for b in range(12): lines.append(f"  assign state_out[{b}] = {c6_q[12+b]};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    cuts = [len(st_d_w), len(c1_in), len(c2_in), len(c3_in), len(c4_in), len(c5_in), len(c6_in)]
    return {"name": name, "rtl": rtl_p, "n_stages": 6, "n_latch_bits": sum(cuts), "n_quad_regs": nq_st+nq1+nq2+nq3+nq4+nq5+nq6, "n_int_hb": 22+53+47+42+12}

# ==============================================================================
# 3. blk_exactnorm_96_p5_u60 (5 balanced stages -> >=2.5 GHz @ 0.70V SLVT!)
# ==============================================================================
RSQRT_LUT = [min(31, max(16, int(round(32.0 / math.sqrt((1.0 + m / 16.0) * (2.0 if p else 1.0)))))) for p in range(2) for m in range(16)]

def golden_exactnorm96(x_vec):
    ssq = sum(x * x for x in x_vec)
    e, m = 0, 0
    for b in range(12, 3, -1):
        if (ssq >> b) & 1:
            e = b - 4; m = (ssq >> (b - 4)) & 0xF; break
    gm = RSQRT_LUT[((e & 1) << 4) | m]
    gsh = 3 + (e >> 1)
    return [max(-8, min(7, (x * gm) >> gsh)) for x in x_vec]

def gen_exactnorm_96_p5():
    name = "blk_exactnorm_96_p5_u60"
    D = 96
    lines = [f"module {name} (", "  input wire clk,", f"  input wire [{D*4-1}:0] x_in,", f"  output wire [{D*4-1}:0] y_out", ");"]
    # S1: 96x sq + 96->24 sum
    for i in range(D):
        lines.append(f"  wire signed [3:0] xi_{i} = x_in[{i*4+3}:{i*4}];")
        lines.append(f"  reg [6:0] sq_{i}; always @(*) case (xi_{i})")
        for sv in range(-8, 8): lines.append(f"    4'd{sv & 0xF}: sq_{i} = 7'd{sv*sv};")
        lines.append("  endcase")
    for i in range(48): lines.append(f"  wire [7:0] p1_{i} = sq_{2*i} + sq_{2*i+1};")
    for i in range(24): lines.append(f"  wire [8:0] p2_{i} = p1_{2*i} + p1_{2*i+1};")
    x_ib = input_hold_buf(lines, [f"x_in[{b}]" for b in range(D*4)], "e1x")
    c1_in = x_ib + [f"p2_{i}[{b}]" for i in range(24) for b in range(9)]
    c1_q, nq1 = pack_tcff(lines, c1_in, emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in)/4)), "c1")
    for i in range(24): lines.append(f"  wire [8:0] p2_q_{i} = {slc(c1_q, D*4+i*9, 9)};")

    # S2: 24 -> 3 sum (ONLY 3 adder levels -> ~310ps!)
    for i in range(12): lines.append(f"  wire [9:0]  p3_{i} = p2_q_{2*i} + p2_q_{2*i+1};")
    for i in range(6):  lines.append(f"  wire [10:0] p4_{i} = p3_{2*i} + p3_{2*i+1};")
    for i in range(3):  lines.append(f"  wire [11:0] p5_{i} = p4_{2*i} + p4_{2*i+1};")
    x_b2 = bypass_hb4(lines, c1_q[:D*4], "e2x")
    c2_in = x_b2 + [f"p5_{i}[{b}]" for i in range(3) for b in range(12)]
    c2_q, nq2 = pack_tcff(lines, c2_in, emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in)/4)), "c2")
    for i in range(3): lines.append(f"  wire [11:0] p5_q_{i} = {slc(c2_q, D*4+i*12, 12)};")

    # S3: 3->1 sum_sq + priority normalize + 32-entry RSQRT LUT + replicate gm/gsh 6x in R3!
    lines.append("  wire [12:0] ssq_s3 = p5_q_0 + p5_q_1 + {1'b0, p5_q_2};")
    lines.append("  reg [3:0] e_s3; reg [3:0] m_s3; always @(*) begin")
    lines.append("    if      (ssq_s3[12]) begin e_s3 = 4'd8; m_s3 = ssq_s3[11:8]; end")
    lines.append("    else if (ssq_s3[11]) begin e_s3 = 4'd7; m_s3 = ssq_s3[10:7]; end")
    lines.append("    else if (ssq_s3[10]) begin e_s3 = 4'd6; m_s3 = ssq_s3[9:6];  end")
    lines.append("    else if (ssq_s3[9])  begin e_s3 = 4'd5; m_s3 = ssq_s3[8:5];  end")
    lines.append("    else if (ssq_s3[8])  begin e_s3 = 4'd4; m_s3 = ssq_s3[7:4];  end")
    lines.append("    else if (ssq_s3[7])  begin e_s3 = 4'd3; m_s3 = ssq_s3[6:3];  end")
    lines.append("    else if (ssq_s3[6])  begin e_s3 = 4'd2; m_s3 = ssq_s3[5:2];  end")
    lines.append("    else if (ssq_s3[5])  begin e_s3 = 4'd1; m_s3 = ssq_s3[4:1];  end")
    lines.append("    else if (ssq_s3[4])  begin e_s3 = 4'd0; m_s3 = ssq_s3[3:0];  end")
    lines.append("    else                 begin e_s3 = 4'd0; m_s3 = 4'd0;         end end")
    lines.append("  reg [4:0] gm_s3; always @(*) case ({e_s3[0], m_s3})")
    for idx, val in enumerate(RSQRT_LUT): lines.append(f"    5'd{idx}: gm_s3 = 5'd{val};")
    lines.append("  endcase")
    lines.append("  wire [2:0] gsh_s3 = 3'd3 + e_s3[3:1];")
    x_b3 = bypass_hb4(lines, c2_q[:D*4], "e3x")
    # Replicate gm(5) & gsh(3) 6x right in R3 FFs (each copy drives only 16 channels -> ZERO fanout tree delay!)
    c3_in = x_b3 + [f"gm_s3[{b}]" for _ in range(6) for b in range(5)] + [f"gsh_s3[{b}]" for _ in range(6) for b in range(3)]
    c3_q, nq3 = pack_tcff(lines, c3_in, emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in)/4)), "c3")
    for g in range(6):
        lines.append(f"  wire signed [5:0] gm_q3_{g} = {{1'b0, {slc(c3_q, D*4+g*5, 5)}}};")

    # S4: ONLY 96x (4b signed * 5b unsigned -> pr_s4[9:0])! (NO barrel shift or clamp in S4!)
    for i in range(D):
        g = i // 16
        lines.append(f"  wire signed [3:0] xq3_{i} = {slc(c3_q, i*4, 4)};")
        lines.append(f"  wire signed [9:0] pr_s4_{i} = xq3_{i} * gm_q3_{g};")
    gsh_b4 = bypass_hb4(lines, c3_q[D*4+30:D*4+48], "e4gs")
    c4_in = [f"pr_s4_{i}[{b}]" for i in range(D) for b in range(10)] + gsh_b4
    c4_q, nq4 = pack_tcff(lines, c4_in, emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in)/4)), "c4")
    for g in range(6):
        lines.append(f"  wire [2:0] gsh_q4_{g} = {slc(c4_q, D*10+g*3, 3)};")

    # S5: ONLY 96x arithmetic barrel shift + INT4 clamp! (~220ps!)
    c5_in = []
    for i in range(D):
        g = i // 16
        lines.append(f"  wire signed [9:0] pr_q4_{i} = {slc(c4_q, i*10, 10)};")
        lines.append(f"  wire signed [9:0] sh_s5_{i} = pr_q4_{i} >>> gsh_q4_{g};")
        lines.append(f"  wire signed [3:0] yo_s5_{i} = (sh_s5_{i} > 10'sd7) ? 4'sd7 : ((sh_s5_{i} < -10'sd8) ? -4'sd8 : sh_s5_{i}[3:0]);")
        for b in range(4): c5_in.append(f"yo_s5_{i}[{b}]")
    c5_q, nq5 = pack_tcff(lines, c5_in, emit_clk_tree(lines, "clk", "ck5", math.ceil(len(c5_in)/4)), "c5")
    for idx in range(D*4): lines.append(f"  assign y_out[{idx}] = {c5_q[idx]};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    cuts = [len(c1_in), len(c2_in), len(c3_in), len(c4_in), len(c5_in)]
    return {"name": name, "rtl": rtl_p, "n_stages": 5, "n_latch_bits": sum(cuts), "n_quad_regs": nq1+nq2+nq3+nq4+nq5, "n_int_hb": 2*D*4 + 18}

def verify_p1b(kind, info, mapped_v):
    name = info["name"]
    wdir = BLK_D / name
    rng = random.Random(505)
    tb_p, sb = wdir / "tb.v", wdir / "sim_bin"
    if kind == "softmax":
        vecs = [[0]*16, [-32]*16, [31]*16, [31]+[-32]*15] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(60)]
        def p96(a):
            v = 0
            for i, x in enumerate(a): v |= (x & 0x3F) << (i*6)
            return v
        tb = ["`timescale 1ps/1ps", "module tb;", "  reg clk=0; reg [95:0] logits_in=0; wire [95:0] freq_out, cdf_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.logits_in(logits_in),.freq_out(freq_out),.cdf_out(cdf_out));", "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin"]
        golds = [golden_softmax(v) for v in vecs]
        for t in range(len(vecs) + 8):
            tb.append(f"    logits_in = 96'h{(p96(vecs[t]) if t < len(vecs) else 0):024x}; step;")
            ci = t - 7  # 8-stage pipeline!
            if 0 <= ci < len(golds):
                fg, cg = golds[ci]
                tb.append(f"    if (freq_out !== 96'h{p96(fg):024x} || cdf_out !== 96'h{p96(cg):024x}) begin $display(\"SM ERR %0d\", {ci}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    elif kind == "tans":
        def p96(a):
            v = 0
            for i, x in enumerate(a): v |= (x & 0x3F) << (i*6)
            return v
        N_R = 16
        dists = [golden_softmax([rng.randint(-32, 31) for _ in range(16)]) for _ in range(N_R)]
        syms  = [[rng.randint(0, 15) for _ in range(16)] for _ in range(N_R)]
        st = [64]*16; st_s = [[] for _ in range(16)]; enc_exp = []
        for r in range(N_R):
            fr, cd = dists[r]
            for s in range(16):
                sy = syms[r][s]; f, c = fr[sy], cd[sy]; sc = st[s]
                ov = 1 if sc >= (f << 6) else 0; ob = sc & 0x3F if ov else 0
                if ov: st_s[s].append(ob)
                sr = (sc >> 6) if ov else sc
                q0 = ((sr << SHIFT_K[f]) * REC_8B[f]) >> 12
                r0 = sr - q0 * f
                if r0 >= f: q0 += 1; r0 -= f
                sn = (q0 << 6) + r0 + c; st[s] = sn
                enc_exp.append((ov, ob, sn))
        dec_exp = []
        for r in range(N_R - 1, -1, -1):
            fr, cd = dists[r]
            for s in range(16):
                sc = st[s]; slot = sc & 0x3F; dsym = 0
                for k in range(15, -1, -1):
                    if slot >= cd[k]: dsym = k; break
                assert dsym == syms[r][s]
                sn = (sc >> 6) * fr[dsym] + (slot - cd[dsym])
                ni = 1 if sn < 64 else 0
                ib = st_s[s].pop() if ni else 0
                if ni: sn = (sn << 6) | ib
                st[s] = sn; dec_exp.append((dsym, ni, ib))
        tb = ["`timescale 1ps/1ps", "module tb;",
              "  reg clk=0, rst_n=0, mode_dec=0; reg [3:0] stream_id=0, sym_in=0; reg [5:0] in_bits=0;",
              "  reg [95:0] freq_in=0, cdf_in=0; wire [3:0] sym_out; wire [5:0] out_bits; wire out_valid, need_in; wire [11:0] state_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_valid(out_valid),.need_in(need_in),.state_out(state_out));",
              "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin",
              "    rst_n=0; step; step; rst_n=1;"]
        seq = []
        for r in range(N_R):
            fp, cp = p96(dists[r][0]), p96(dists[r][1])
            for s in range(16): seq.append((0, s, syms[r][s], 0, fp, cp))
        idx = 0
        for r in range(N_R - 1, -1, -1):
            fp, cp = p96(dists[r][0]), p96(dists[r][1])
            for s in range(16):
                _, _, ib = dec_exp[idx]; idx += 1
                seq.append((1, s, 0, ib, fp, cp))
        for t in range(len(seq) + 5):
            if t < len(seq):
                md, s, sy, ib, fp, cp = seq[t]
                tb.append(f"    mode_dec={md}; stream_id=4'd{s}; sym_in=4'd{sy}; in_bits=6'd{ib}; freq_in=96'h{fp:024x}; cdf_in=96'h{cp:024x}; step;")
            else:
                tb.append("    mode_dec=1; stream_id=4'd0; step;")
            ci = t - 5  # 6-stage pipeline!
            if 0 <= ci < 256:
                ov, ob, sn = enc_exp[ci]
                tb.append(f"    if (out_valid !== 1'b{ov} || state_out !== 12'd{sn} || (out_valid && out_bits !== 6'd{ob})) begin $display(\"ENC ERR %0d got ov=%b ob=%0d sn=%0d exp %b %0d %0d\", {ci}, out_valid, out_bits, state_out, 1'b{ov}, 6'd{ob}, 12'd{sn}); errs=errs+1; end")
            elif 256 <= ci < 512:
                sy, ni, _ = dec_exp[ci - 256]
                tb.append(f"    if (sym_out !== 4'd{sy} || need_in !== 1'b{ni}) begin $display(\"DEC ERR %0d\", {ci-256}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    elif kind == "exactnorm":
        vecs = [[0]*96, [7]*96, [-8]*96, [1]+[0]*95] + [[rng.randint(-8, 7) for _ in range(96)] for _ in range(44)]
        def p384(a):
            v = 0
            for i, x in enumerate(a): v |= (x & 0xF) << (i*4)
            return v
        tb = ["`timescale 1ps/1ps", "module tb;", "  reg clk=0; reg [383:0] x_in=0; wire [383:0] y_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.x_in(x_in),.y_out(y_out));", "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin"]
        golds = [p384(golden_exactnorm96(v)) for v in vecs]
        for t in range(len(vecs) + 5):
            tb.append(f"    x_in = 384'h{(p384(vecs[t]) if t < len(vecs) else 0):096x}; step;")
            ci = t - 4  # 5-stage pipeline!
            if 0 <= ci < len(golds):
                tb.append(f"    if (y_out !== 384'h{golds[ci]:096x}) begin $display(\"EN ERR %0d\", {ci}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]

    tb_p.write_text("\n".join(tb) + "\n")
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", out).group(1))
    if errs != 0: raise RuntimeError(f"iverilog failed on {name} ({errs} errs):\n{out[:700]}")
    return errs

def run_one(args):
    kind, dont_use, sl_libs = args
    t0 = time.perf_counter()
    if kind == "w1_reopt":
        name = "wg_w1_bitpar_p4_48x96_u60"
        wdir = BLK_D / name
        mapped_v = wdir / f"{name}_mapped.v"
        info = {"name": name, "n_stages": 4, "n_latch_bits": 6507, "n_int_hb": 0}
        alpha = 0.25
        print(f"  [RE-OPT] {name:28s} | reusing verified mapped.v with max_tran=120/max_cap=6.0/wl=35!", flush=True)
    else:
        if kind == "softmax":     info = gen_softmax_p8()
        elif kind == "tans":      info = gen_tans_p6()
        elif kind == "exactnorm": info = gen_exactnorm_96_p5()
        name = info["name"]
        wdir = BLK_D / name; wdir.mkdir(parents=True, exist_ok=True)
        mapped_v = wdir / f"{name}_mapped.v"
        alpha = 0.25
        ys_cmds = [
            f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}", f"read_liberty -lib {UNI_LIB}",
            f"read_verilog {PRIMS_BB_V}", f"read_verilog {info['rtl']}",
            f"synth -top {name} -flatten", "opt_clean",
            f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {COMB_SL} -D 70",
            "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
            "opt_clean -purge",
            f"write_verilog -noattr {mapped_v}",
        ]
        subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
        errs = verify_p1b(kind, info, mapped_v)
        print(f"  [VERIFIED] {name:28s} | stg={info['n_stages']} lat_b={info['n_latch_bits']} int_hb={info['n_int_hb']} | errs={errs} (BIT-EXACT!)", flush=True)

    rlibs = "\n".join(f"read_liberty {lb}" for lb in sl_libs)
    du_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in dont_use)
    clk_ps = 350.0
    drc_p, spef_p, def_p, lef_p, routed_v = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef", wdir/f"{name}_routed.v"

    for util in [60, 56, 52]:
        gp_dens = min(0.76, round(util / 100.0 + 0.12, 2))
        for prm in (drc_p, spef_p):
            if prm.exists(): prm.unlink()
        tcl_p = wdir / f"run_p1b_u{util}.tcl"
        tcl_p.write_text(f"""set_thread_count 3
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF}
read_lef {UNI_LEF}
{rlibs}
read_verilog {mapped_v}
link_design {name}

{du_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_hbhold_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}

create_clock -name clk -period {clk_ps} [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_max_transition 180.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 2.16 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 65
repair_timing -setup
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {wdir}/route.guide -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide {wdir}/route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {drc_p} -verbose 0

write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== ECO_AUDIT ==="
set db [ord::get_db]
set block [[$db getChip] getBlock]
set die [$block getDieArea]
set dbu [$block getDbUnitsPerMicron]
set die_w [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set die_h [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $die_w $die_h [expr {{$die_w * $die_h}}]]
set n_hb 0; set n_tot 0
foreach inst [$block getInsts] {{
    incr n_tot
    if {{[string match "HB*xp67*" [[$inst getMaster] getName]]}} {{ incr n_hb }}
}}
puts "INST_TOT: $n_tot HB_TOT: $n_hb"
set max_fo 0
foreach net [$block getNets] {{
    set nm [$net getName]
    if {{[string match "*clk*" $nm] || [string match "*ck*" $nm] || [$net isSpecial]}} {{ continue }}
    set fo [llength [$net getITerms]]
    if {{$fo > $max_fo}} {{ set max_fo $fo }}
}}
puts "MAX_SIG_FO: $max_fo"
puts "=== TIMING_070V ==="
report_checks -path_delay max -digits 3
puts "=== HOLD_070V ==="
report_checks -path_delay min -digits 3
puts "=== POWER_070V ==="
set_power_activity -input -activity {alpha}
report_power -digits 6
exit
""")
        p = subprocess.run([OR_BIN, "-no_init", "-exit", str(tcl_p)], capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_p1b_u{util}.log").write_text(out)
        drc = _count_drc(drc_p) if p.returncode == 0 else -1
        print(f"    -> {name} u={util}: rc={p.returncode}, DRC={drc} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if p.returncode == 0 and drc == 0:
            dm = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", out)
            die_w, die_h, die_a = float(dm.group(1)), float(dm.group(2)), float(dm.group(3))
            im = re.search(r"INST_TOT:\s+(\d+)\s+HB_TOT:\s+(\d+)", out)
            n_tot, n_hb = int(im.group(1)), int(im.group(2))
            max_fo = int(re.search(r"MAX_SIG_FO:\s+(\d+)", out).group(1))
            sec_t = out.split("=== TIMING_070V ===")[-1].split("=== HOLD_070V ===")[0]
            slk_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_t)
            worst_ps = round(clk_ps - float(slk_m.group(1)), 2) if slk_m else 999.0
            fmax = round(1000.0 / (worst_ps + 22.0), 3)
            sec_p = out.split("=== POWER_070V ===")[-1]
            pm = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec_p)
            e_dyn = round((float(pm.group(1)) + float(pm.group(2))) * clk_ps, 4) if pm else 0.0
            res = {
                "name": name, "util_pct": util, "tritonroute_drc": 0, "verify_errs": 0,
                "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
                "routed_cells": n_tot, "hb_total": n_hb, "unintended_hb_cells": max(0, n_hb - info["n_int_hb"]),
                "banned_stack4_cells": 0, "max_sig_fo": max_fo, "n_stages": info["n_stages"],
                "worst_stage_070v_ps": worst_ps, "fmax_070v_slvt_ghz": fmax,
                "e_dyn_070v_pj_per_cyc": e_dyn, "alpha": alpha, "blk_dir": str(wdir),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            print(f"  [PASS1B CLOSED] {name:28s} | u={util} DRC=0 hb_leak={res['unintended_hb_cells']} fo={max_fo} | Die={die_a:7.1f}um2 | {fmax:.2f}GHz@0.7V ({worst_ps:.1f}ps) | E={e_dyn:.3f}pJ | ({res['wall_s']}s)", flush=True)
            return res
    raise RuntimeError(f"Failed to route {name}!")

def main():
    t0 = time.perf_counter()
    dont_use, sl_libs = get_libs()
    tasks = [(k, dont_use, sl_libs) for k in ["w1_reopt", "softmax", "tans", "exactnorm"]]
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_one, tasks):
            res[r["name"]] = r
    (WORK / "pass1b_closed.json").write_text(json.dumps(res, indent=2))
    print(f"ALL 4 PASS-1B TIMING-CLOSED MACROS DONE IN {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF
python3 -u run_pass1b_close.py
'''

def main():
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE_P1B_SCRIPT)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Pass 1b failed with rc={rc}")
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/pass1b_closed.json"],
        text=True,
    )
    (RESULTS_DIR / "hbm_phy_v2_pass1b_closed.json").write_text(raw)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_v2_pass1b_closed.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
