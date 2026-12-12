#!/usr/bin/env python3
"""A8 + B1 Closure: 1-Stage Re-Pipelined blk_exactnorm_96_p7_u60 & blk_tans4b_p8_u60.

Runs 100% on idle legion-wsl (2 parallel workers x 4T = 8/20 cores, zero contention w/ windows-wsl!)
in NEW parallel directory /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/repiped_a8/
(preserving all original pass1/ and pass1_bug03_eco/ directories 100% untouched!).

Key fixes:
  1. blk_exactnorm_96_p7_u60 (7 stages):
     - Splits Stage 5 (493.5 ps 4b*5b signed multiply + 7-stage BUFx2 repeater daisy chain) into:
         S5a: 48x-replicated BUFx4-buffered gm_q4 -> 4b*3b (pp0[6:0]) + 4b*2b (pp1[5:0])
         S5b: 10-bit signed addition pr = pp0 + (pp1 << 3)
     - Real balanced TritonCTS (< 15 ps skew), detailed_placement before repair_design,
       pre-CTS improve_placement, -clock M4-M7, OpenRCX-calibrated S2 clock RC for hold.
  2. blk_tans4b_p8_u60 (8 stages, < 16 interleaved streams -> 100% RAW-hazard-free):
     - Replicates snorm_s3 2x in c3 + BUFx4 on rec_q3 (cuts S4 from 402.6 ps -> ~305 ps)
     - Splits Stage 7 (437.3 ps sub+cmp+fixup+add+16-stream writeback) into:
         S7: r0, fix, q_fin, r_fin
         S8: s_enc = {q_fin,6'd0}+r_fin+c, s_nxt mux, 4-group BUFx4 -> 16-stream st_d writeback
     - Real balanced TritonCTS (< 15 ps skew), positive TT/FF/0.50V hold, 0 DRC.

Reports BOTH ideal+unc (hbm_phy_v2_sta.py convention used by %39's OCV audit) AND
3-corner propagated-clock OpenSTA (0.70V TT, 0.77V 0C FF, 0.50V TT) + 3-corner SDFs + KLayout GDSII.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''#!/usr/bin/env python3
import concurrent.futures
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

OR_BIN   = "/home/matt/eda/openroad_env/bin/openroad"
STA_BIN  = "/home/matt/eda/openroad_env/bin/sta"
YOSYS    = "/usr/bin/yosys"
IVERILOG = "/usr/bin/iverilog"
VVP      = "/usr/bin/vvp"
KL_PY    = "/home/matt/eda/layout_venv/bin/python3"

ROOT     = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2")
OUT_ROOT = ROOT / "repiped_a8"
PHYS     = ROOT / "phys_libs"
ECO_BASE = ROOT / "pass1_bug03_eco"
REF_DIR  = ECO_BASE / "ref"
FF_DIR   = ECO_BASE / "ff_libs"
FC_CELLS = Path("/home/matt/eda/fc_signoff/cells")
OR_ASAP7 = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")

TECH_LEF = OR_ASAP7 / "lef/asap7_tech_1x_201209.lef"
SC_LEF   = OR_ASAP7 / "lef/asap7sc7p5t_28_SL_1x_220121a.lef"
UNI_LEF  = FC_CELLS / "lef/v5_custom_cells_ASAP7.lef"
SETRC    = OR_ASAP7 / "setRC.tcl"
RCX_RULE = OR_ASAP7 / "rcx_patterns.rules"
TRACKS   = REF_DIR / "make_tracks_safe.tcl"
SIM_V    = PHYS / "sim_asap7_slvt_plus_custom.v"
COMB_SL  = PHYS / "asap7_comb_slvt_native103_nostack4.lib"
SEQ_SL   = OR_ASAP7 / "lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"
UNI_LIB  = FC_CELLS / "lib/v5_custom_cells_SLVT_TT_0700_25C.lib"
SC_GDS   = REF_DIR / "asap7sc7p5t_28_SL_220121a.gds"
CUST_GDS = REF_DIR / "v5_custom_cells_ASAP7.gds"

SL_TT_LIBS = [
    PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
    PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
    PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
    PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
    SEQ_SL, UNI_LIB,
]
SL_FF_LIBS = [
    FF_DIR / "asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib",
    FF_DIR / "asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib",
    FF_DIR / "asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib",
    FF_DIR / "asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib",
    FF_DIR / "asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib",
    FC_CELLS / "lib/v5_custom_cells_SLVT_FF_0770_0C.lib",
]
SL_50_LIBS = [
    FC_CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib",
    FC_CELLS / "lib/v5_custom_cells_SLVT_TT_0500_55C.lib",
]

BANNED_STACK4_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx)"
)
BANNED_ALL_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx|HB\d+xp67)"
)

PRIMS_BB_V = OUT_ROOT / "prims_bb.v"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
PRIMS_BB_V.write_text("""(* blackbox *) module TCFF_1F_QUAD_CUST (input CLK, input D0, input D1, input D2, input D3, output Q0, output Q1, output Q2, output Q3); endmodule
(* blackbox *) module BUFx2_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module BUFx4_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module BUFx6f_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module BUFx8_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module HB4xp67_ASAP7_75t_SL (input A, output Y); endmodule
""")

RSQRT_LUT = [
    min(31, max(16, int(round(32.0 / math.sqrt((1.0 + m / 16.0) * (2.0 if p else 1.0))))))
    for p in range(2) for m in range(16)
]
EXP2_LUT   = [int(round(63.0 * (2.0 ** (-d / 4.0)))) for d in range(28)]
REC_SM_LUT = [int(round((48.0 * 32.0) / (16 + m))) for m in range(16)]
REC_8B     = [0] + [((1 << 12) // (f << (5 - (f.bit_length() - 1)))) for f in range(1, 64)]
SHIFT_K    = [0] + [(5 - (f.bit_length() - 1)) for f in range(1, 64)]


def get_dont_use_lists():
    subvt_txt = (FC_CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+?)_ASAP7_75t_R"?\s*\)', subvt_txt))
    du_setup, du_hold = set(), set()
    for lp in SL_TT_LIBS[:4]:
        for cname in re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+_ASAP7_75t_SL)"?\s*\)', lp.read_text()):
            base = cname.replace("_ASAP7_75t_SL", "")
            if (base not in native_bases) or BANNED_ALL_PAT.match(base):
                du_setup.add(cname)
            if (base not in native_bases) or BANNED_STACK4_PAT.match(base) or base in ("HB1xp67", "HB2xp67", "HB3xp67"):
                du_hold.add(cname)
    return sorted(du_setup), sorted(du_hold)


def slc(arr, start, width):
    return "{" + ", ".join(arr[start + width - 1 : start - 1 if start > 0 else None : -1]) + "}"


def pack_tcff_direct_clk(lines, d_sigs, tag):
    """Pack into TCFF_1F_QUAD_CUST wired directly to clk (real TritonCTS builds the tree!)."""
    n = len(d_sigs); nq = math.ceil(n / 4); q_out = []
    for q in range(nq):
        ds, qs = [], []
        for j in range(4):
            idx = q * 4 + j
            if idx < n:
                ds.append(d_sigs[idx]); qw = f"{tag}_q{idx}"; lines.append(f"  wire {qw};"); qs.append(qw); q_out.append(qw)
            else:
                ds.append("1'b0"); qw = f"{tag}_p{q}_{j}"; lines.append(f"  wire {qw};"); qs.append(qw)
        lines.append(f"  TCFF_1F_QUAD_CUST u_{tag}_{q} (.CLK(clk), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), .Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));")
    return q_out, nq


def input_hold_buf(lines, sigs, tag):
    out = []
    for i, s in enumerate(sigs):
        w = f"ib_{tag}_{i}"; lines.append(f"  wire {w}; BUFx2_ASAP7_75t_SL u_inhold_{tag}_{i} (.A({s}), .Y({w}));"); out.append(w)
    return out


def golden_exactnorm96(x_vec):
    ssq = sum(x * x for x in x_vec)
    e, m = 0, 0
    for b in range(12, 3, -1):
        if (ssq >> b) & 1:
            e = b - 4; m = (ssq >> (b - 4)) & 0xF; break
    gm = RSQRT_LUT[((e & 1) << 4) | m]
    gsh = 3 + (e >> 1)
    return [max(-8, min(7, (x * gm) >> gsh)) for x in x_vec]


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
    for i in range(16): cdf.append(acc & 0x3F); acc += fr[i]
    return fr, cdf


def gen_exactnorm_p7(wdir: Path):
    name = "blk_exactnorm_96_p7_u60"
    D = 96
    lines = [
        f"module {name} (",
        "  input wire clk,",
        f"  input wire [{D*4-1}:0] x_in,",
        f"  output wire [{D*4-1}:0] y_out",
        ");",
    ]
    # S1: 96x sq + 96->24 sum (~247 ps)
    for i in range(D):
        lines.append(f"  wire signed [3:0] xi_{i} = x_in[{i*4+3}:{i*4}];")
        lines.append(f"  reg [6:0] sq_{i}; always @(*) case (xi_{i})")
        for sv in range(-8, 8): lines.append(f"    4'd{sv & 0xF}: sq_{i} = 7'd{sv*sv};")
        lines.append("  endcase")
    for i in range(48): lines.append(f"  wire [7:0] p1_{i} = sq_{2*i} + sq_{2*i+1};")
    for i in range(24): lines.append(f"  wire [8:0] p2_{i} = p1_{2*i} + p1_{2*i+1};")
    x_ib = input_hold_buf(lines, [f"x_in[{b}]" for b in range(D*4)], "e1x")
    c1_in = x_ib + [f"p2_{i}[{b}]" for i in range(24) for b in range(9)]
    c1_q, _ = pack_tcff_direct_clk(lines, c1_in, "c1")
    for i in range(24): lines.append(f"  wire [8:0] p2_q_{i} = {slc(c1_q, D*4+i*9, 9)};")

    # S2: 24 -> 6 sum (~334 ps)
    for i in range(12): lines.append(f"  wire [9:0]  p3_{i} = p2_q_{2*i} + p2_q_{2*i+1};")
    for i in range(6):  lines.append(f"  wire [10:0] p4_{i} = p3_{2*i} + p3_{2*i+1};")
    c2_in = list(c1_q[:D*4]) + [f"p4_{i}[{b}]" for i in range(6) for b in range(11)]
    c2_q, _ = pack_tcff_direct_clk(lines, c2_in, "c2")
    for i in range(6): lines.append(f"  wire [10:0] p4_q_{i} = {slc(c2_q, D*4+i*11, 11)};")

    # S3: 6 -> 1 sum_sq using 3:2 CSA before final 13-bit add (cuts 3-op ripple chain by ~90ps -> ~315ps!)
    for i in range(3): lines.append(f"  wire [11:0] p5_{i} = p4_q_{2*i} + p4_q_{2*i+1};")
    lines.append("  wire [12:0] s3_a = {1'b0, p5_0}; wire [12:0] s3_b = {1'b0, p5_1}; wire [12:0] s3_c = {1'b0, p5_2};")
    lines.append("  wire [12:0] s3_csa_s = s3_a ^ s3_b ^ s3_c;")
    lines.append("  wire [12:0] s3_csa_c = {((s3_a[11:0] & s3_b[11:0]) | (s3_a[11:0] & s3_c[11:0]) | (s3_b[11:0] & s3_c[11:0])), 1'b0};")
    lines.append("  wire [12:0] ssq_s3 = s3_csa_s + s3_csa_c;")
    c3_in = list(c2_q[:D*4]) + [f"ssq_s3[{b}]" for b in range(13)]
    c3_q, _ = pack_tcff_direct_clk(lines, c3_in, "c3")
    lines.append(f"  wire [12:0] ssq_q3 = {slc(c3_q, D*4, 13)};")

    # S4: Priority normalize + 32-entry RSQRT LUT + balanced 8-leaf BUFx4 fanout tree -> 48x gm + 24x gsh (~330 ps)
    lines.append("  reg [3:0] e_s4; reg [3:0] m_s4; always @(*) begin")
    lines.append("    if      (ssq_q3[12]) begin e_s4 = 4'd8; m_s4 = ssq_q3[11:8]; end")
    lines.append("    else if (ssq_q3[11]) begin e_s4 = 4'd7; m_s4 = ssq_q3[10:7]; end")
    lines.append("    else if (ssq_q3[10]) begin e_s4 = 4'd6; m_s4 = ssq_q3[9:6];  end")
    lines.append("    else if (ssq_q3[9])  begin e_s4 = 4'd5; m_s4 = ssq_q3[8:5];  end")
    lines.append("    else if (ssq_q3[8])  begin e_s4 = 4'd4; m_s4 = ssq_q3[7:4];  end")
    lines.append("    else if (ssq_q3[7])  begin e_s4 = 4'd3; m_s4 = ssq_q3[6:3];  end")
    lines.append("    else if (ssq_q3[6])  begin e_s4 = 4'd2; m_s4 = ssq_q3[5:2];  end")
    lines.append("    else if (ssq_q3[5])  begin e_s4 = 4'd1; m_s4 = ssq_q3[4:1];  end")
    lines.append("    else if (ssq_q3[4])  begin e_s4 = 4'd0; m_s4 = ssq_q3[3:0];  end")
    lines.append("    else                 begin e_s4 = 4'd0; m_s4 = 4'd0;         end end")
    lines.append("  reg [4:0] gm_s4; always @(*) case ({e_s4[0], m_s4})")
    for idx, val in enumerate(RSQRT_LUT): lines.append(f"    5'd{idx}: gm_s4 = 5'd{val};")
    lines.append("  endcase")
    lines.append("  wire [2:0] gsh_s4 = 3'd3 + e_s4[3:1];")
    for b in range(5):
        for g in range(8):
            lines.append(f"  wire gm4t_{b}_{g}; BUFx4_ASAP7_75t_SL u_gm4t_{b}_{g} (.A(gm_s4[{b}]), .Y(gm4t_{b}_{g}));")
    for b in range(3):
        for g in range(4):
            lines.append(f"  wire gs4t_{b}_{g}; BUFx4_ASAP7_75t_SL u_gs4t_{b}_{g} (.A(gsh_s4[{b}]), .Y(gs4t_{b}_{g}));")
    c4_in = (
        list(c3_q[:D*4])
        + [f"gm4t_{b}_{g//6}" for g in range(48) for b in range(5)]
        + [f"gs4t_{b}_{g//6}" for g in range(24) for b in range(3)]
    )
    c4_q, _ = pack_tcff_direct_clk(lines, c4_in, "c4")

    # S5a (NEW SPLIT STAGE!): Explicit BUFx4 on each gm_q4_g (fanout=2 channels -> ZERO daisy chains!)
    # Compute pp0 = x * gm[2:0] (7-bit signed) and pp1 = x * gm[4:3] (6-bit signed) -> ~210 ps!
    for g in range(48):
        for b in range(5):
            src = c4_q[D*4 + g*5 + b]
            lines.append(f"  wire gmb4_{g}_{b}; BUFx4_ASAP7_75t_SL u_gmb4_{g}_{b} (.A({src}), .Y(gmb4_{g}_{b}));")
        lines.append(f"  wire signed [3:0] gmlo_{g} = {{1'b0, gmb4_{g}_2, gmb4_{g}_1, gmb4_{g}_0}};")
        lines.append(f"  wire signed [2:0] gmhi_{g} = {{1'b0, gmb4_{g}_4, gmb4_{g}_3}};")
    for i in range(D):
        g = i // 2
        lines.append(f"  wire signed [3:0] xq4_{i} = {slc(c4_q, i*4, 4)};")
        lines.append(f"  wire signed [7:0] pp0_full_{i} = xq4_{i} * gmlo_{g};")
        lines.append(f"  wire signed [6:0] pp1_full_{i} = xq4_{i} * gmhi_{g};")
    gsh_q4_start = D*4 + 48*5
    c5a_in = (
        [f"pp0_full_{i}[{b}]" for i in range(D) for b in range(7)]
        + [f"pp1_full_{i}[{b}]" for i in range(D) for b in range(6)]
        + list(c4_q[gsh_q4_start : gsh_q4_start + 24*3])
    )
    c5a_q, _ = pack_tcff_direct_clk(lines, c5a_in, "c5a")

    # S5b (NEW SPLIT STAGE!): 96x 10-bit signed addition pr = pp0 + (pp1 << 3) + replicate gsh 24->48 (~220 ps!)
    pp1_base = D * 7
    gsh_5a_base = D * 13
    for i in range(D):
        lines.append(f"  wire signed [6:0] pp0_q_{i} = {slc(c5a_q, i*7, 7)};")
        lines.append(f"  wire signed [5:0] pp1_q_{i} = {slc(c5a_q, pp1_base + i*6, 6)};")
        lines.append(f"  wire signed [9:0] pr_s5b_{i} = {{{{3{{pp0_q_{i}[6]}}}}, pp0_q_{i}}} + {{{{1{{pp1_q_{i}[5]}}}}, pp1_q_{i}, 3'b000}};")
    gsh_rep = []
    for g in range(24):
        for dup in range(2):
            for b in range(3):
                gsh_rep.append(c5a_q[gsh_5a_base + g*3 + b])
    c5b_in = [f"pr_s5b_{i}[{b}]" for i in range(D) for b in range(10)] + gsh_rep
    c5b_q, _ = pack_tcff_direct_clk(lines, c5b_in, "c5b")

    # S6: 96x arithmetic barrel shift + INT4 clamp (explicit BUFx4 on each gsh_q5b_g -> ~260 ps!)
    for g in range(48):
        for b in range(3):
            src = c5b_q[D*10 + g*3 + b]
            lines.append(f"  wire gsb5_{g}_{b}; BUFx4_ASAP7_75t_SL u_gsb5_{g}_{b} (.A({src}), .Y(gsb5_{g}_{b}));")
        lines.append(f"  wire [2:0] gsh_q5b_{g} = {{gsb5_{g}_2, gsb5_{g}_1, gsb5_{g}_0}};")
    c6_in = []
    for i in range(D):
        g = i // 2
        lines.append(f"  wire signed [9:0] pr_q5b_{i} = {slc(c5b_q, i*10, 10)};")
        lines.append(f"  wire signed [9:0] sh_s6_{i} = pr_q5b_{i} >>> gsh_q5b_{g};")
        lines.append(f"  wire signed [3:0] yo_s6_{i} = (sh_s6_{i} > 10'sd7) ? 4'sd7 : ((sh_s6_{i} < -10'sd8) ? -4'sd8 : sh_s6_{i}[3:0]);")
        for b in range(4): c6_in.append(f"yo_s6_{i}[{b}]")
    c6_q, _ = pack_tcff_direct_clk(lines, c6_in, "c6")
    for idx in range(D*4): lines.append(f"  assign y_out[{idx}] = {c6_q[idx]};")
    lines.append("endmodule")
    rtl_p = wdir / f"{name}_rtl.v"
    rtl_p.write_text("\n".join(lines) + "\n")

    # Golden testbench (latency = 7 cycles -> check at t - 6)
    rng = random.Random(707)
    vecs = [[0]*96, [7]*96, [-8]*96, [1]+[0]*95, [-8, 7]*48] + [[rng.randint(-8, 7) for _ in range(96)] for _ in range(59)]
    def p384(a):
        v = 0
        for i, x in enumerate(a): v |= (x & 0xF) << (i*4)
        return v
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0; reg [383:0] x_in=0; wire [383:0] y_out; integer errs=0;",
        f"  {name} dut(.clk(clk),.x_in(x_in),.y_out(y_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
    ]
    golds = [p384(golden_exactnorm96(v)) for v in vecs]
    for t in range(len(vecs) + 7):
        tb.append(f"    x_in = 384'h{(p384(vecs[t]) if t < len(vecs) else 0):096x}; step;")
        ci = t - 6
        if 0 <= ci < len(golds):
            tb.append(f"    if (y_out !== 384'h{golds[ci]:096x}) begin $display(\"EN7 ERR %0d got=%h exp=%h\", {ci}, y_out, 384'h{golds[ci]:096x}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    return {"name": name, "rtl": rtl_p, "tb": tb_p, "n_stages": 7, "alpha": 0.25, "die_um": 71.820, "setup_per": 340.0, "cts_per": 380.0}


def gen_tans_p8(wdir: Path):
    name = "blk_tans4b_p8_u60"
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
    st_q_w, _ = pack_tcff_direct_clk(lines, st_d_w, "cst")
    for s in range(16): lines.append(f"  assign st_q[{s}] = {slc(st_q_w, s*12, 12)};")
    for i in range(16): lines.append(f"  wire [5:0] fr_{i} = freq_in[{i*6+5}:{i*6}]; wire [5:0] cd_{i} = cdf_in[{i*6+5}:{i*6}];")

    # S1: State read + Dec 16-way CDF search (~320 ps)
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
    c1_in = ib_in[:12] + [f"act_sym_s1[{b}]" for _ in range(4) for b in range(4)] + [f"s_cur[{b}]" for b in range(12)] + ib_in[12:]
    c1_q, _ = pack_tcff_direct_clk(lines, c1_in, "c1")
    lines.append(f"  wire mode_q1={c1_q[0]}; wire [3:0] sym_q1_a={slc(c1_q,12,4)}; wire [3:0] sym_q1_b={slc(c1_q,16,4)}; wire [11:0] scur_q1={slc(c1_q,28,12)};")
    for i in range(16): lines.append(f"  wire [5:0] fr_q1_{i}={slc(c1_q,40+i*6,6)}; wire [5:0] cd_q1_{i}={slc(c1_q,136+i*6,6)};")

    # S2: 16:1 act_f/act_c mux + eren/sren/drem (~320 ps)
    lines.append("  reg [5:0] f_s2; always @(*) case (sym_q1_a)")
    for i in range(16): lines.append(f"    4'd{i}: f_s2 = fr_q1_{i};")
    lines.append("  endcase")
    lines.append("  reg [5:0] c_s2; always @(*) case (sym_q1_b)")
    for i in range(16): lines.append(f"    4'd{i}: c_s2 = cd_q1_{i};")
    lines.append("  endcase")
    lines.append("  wire eren_s2 = (!mode_q1) && (scur_q1 >= {f_s2, 6'd0});")
    lines.append("  wire [11:0] sren_s2 = eren_s2 ? {6'd0, scur_q1[11:6]} : scur_q1; wire [5:0] eob_s2 = scur_q1[5:0];")
    lines.append("  wire [5:0] drem_s2 = scur_q1[5:0] - c_s2;")
    b2 = list(c1_q[:16]) + list(c1_q[34:40])  # mode(1)+rstn(1)+sid(4)+ib(6)+sym(4) + dq(6) = 22b
    c2_in = b2 + [f"f_s2[{b}]" for b in range(6)] + [f"c_s2[{b}]" for b in range(6)] + [f"sren_s2[{b}]" for b in range(12)] + ["eren_s2"] + [f"eob_s2[{b}]" for b in range(6)] + [f"drem_s2[{b}]" for b in range(6)]
    c2_q, _ = pack_tcff_direct_clk(lines, c2_in, "c2")
    lines.append(f"  wire [5:0] f_q2={slc(c2_q,22,6)}; wire [11:0] sren_q2={slc(c2_q,34,12)};")

    # S3: REC_8B + SHIFT_K + snorm (replicate snorm 2x in c3 for zero fanout contention in S4!)
    lines.append("  reg [7:0] rec_s3; reg [2:0] shk_s3; always @(*) case (f_q2)")
    for f in range(1, 64): lines.append(f"    6'd{f}: begin rec_s3 = 8'd{REC_8B[f]}; shk_s3 = 3'd{SHIFT_K[f]}; end")
    lines.append("    default: begin rec_s3 = 8'd64; shk_s3 = 3'd0; end endcase")
    lines.append("  wire [11:0] snorm_s3 = sren_q2 << shk_s3;")
    b3 = list(c2_q[:59])
    c3_in = b3 + [f"snorm_s3[{b}]" for b in range(12)] + [f"snorm_s3[{b}]" for b in range(12)] + [f"rec_s3[{b}]" for b in range(8)]
    c3_q, _ = pack_tcff_direct_clk(lines, c3_in, "c3")
    lines.append(f"  wire [5:0] dq_q3={slc(c3_q,16,6)}; wire [5:0] f_q3={slc(c3_q,22,6)};")
    lines.append(f"  wire [11:0] snorm_q3_lo={slc(c3_q,59,12)}; wire [11:0] snorm_q3_hi={slc(c3_q,71,12)};")
    for b in range(8):
        lines.append(f"  wire recb3_{b}; BUFx4_ASAP7_75t_SL u_recb3_{b} (.A({c3_q[83+b]}), .Y(recb3_{b}));")
    lines.append("  wire [7:0] rec_q3 = {recb3_7, recb3_6, recb3_5, recb3_4, recb3_3, recb3_2, recb3_1, recb3_0};")

    # S4: Split 12x4 partial products (separate snorm_q3_lo/hi + BUFx4 rec_q3 -> ~310 ps!)
    lines.append("  wire [15:0] qlo_s4 = snorm_q3_lo * rec_q3[3:0]; wire [15:0] qhi_s4 = snorm_q3_hi * rec_q3[7:4];")
    lines.append("  wire [8:0]  dlo_s4 = dq_q3 * f_q3[2:0]; wire [8:0] dhi_s4 = dq_q3 * f_q3[5:3];")
    b4 = list(c3_q[:16]) + list(c3_q[22:59])  # 16+37 = 53b
    c4_in = b4 + [f"qlo_s4[{b}]" for b in range(16)] + [f"qhi_s4[{b}]" for b in range(16)] + [f"dlo_s4[{b}]" for b in range(9)] + [f"dhi_s4[{b}]" for b in range(9)]
    c4_q, _ = pack_tcff_direct_clk(lines, c4_in, "c4")
    lines.append(f"  wire [5:0] drem_q4={slc(c4_q,47,6)}; wire [15:0] qlo_q4={slc(c4_q,53,16)}; wire [15:0] qhi_q4={slc(c4_q,69,16)};")
    lines.append(f"  wire [8:0] dlo_q4={slc(c4_q,85,9)}; wire [8:0] dhi_q4={slc(c4_q,94,9)};")

    # S5: Final q0 AND sdec (~250 ps)
    lines.append("  wire [19:0] pq_s5 = {4'd0, qlo_q4} + {qhi_q4, 4'd0}; wire [5:0] q0_s5 = pq_s5[17:12];")
    lines.append("  wire [11:0] sdec_s5 = {3'd0, dlo_q4} + {dhi_q4, 3'd0} + {6'd0, drem_q4};")
    b5 = list(c4_q[:47])
    c5_in = b5 + [f"q0_s5[{b}]" for b in range(6)] + [f"sdec_s5[{b}]" for b in range(12)]
    c5_q, _ = pack_tcff_direct_clk(lines, c5_in, "c5")
    lines.append(f"  wire mode_q5={c5_q[0]}; wire [5:0] ib_q5={slc(c5_q,6,6)}; wire [5:0] f_q5={slc(c5_q,16,6)};")
    lines.append(f"  wire [5:0] q0_q5={slc(c5_q,47,6)}; wire [11:0] sdec_q5={slc(c5_q,53,12)};")

    # S6: q0*f + dec_need + s_dec (~280 ps)
    lines.append("  wire [11:0] q0f_s6 = q0_q5 * f_q5; wire dec_need_s6 = mode_q5 && (~|sdec_q5[11:6]);")
    lines.append("  wire [11:0] s_dec_s6 = dec_need_s6 ? {sdec_q5[5:0], ib_q5} : sdec_q5;")
    b6 = list(c5_q[:6]) + list(c5_q[12:28]) + list(c5_q[28:35]) + list(c5_q[40:53])  # 42b
    c6_in = b6 + [f"q0f_s6[{b}]" for b in range(7)] + ["dec_need_s6"] + [f"s_dec_s6[{b}]" for b in range(12)]
    c6_q, _ = pack_tcff_direct_clk(lines, c6_in, "c6")
    # c6 layout:
    #   [0]=mode, [1]=rstn, [2..5]=sid(4), [6..9]=sym(4), [10..15]=f(6), [16..21]=c(6),
    #   [22..28]=sren7(7), [29]=eren(1), [30..35]=eob(6), [36..41]=q0(6),
    #   [42..48]=q0f7(7), [49]=dec_need(1), [50..61]=sdec(12)
    lines.append(f"  wire [5:0] f_q6={slc(c6_q,10,6)}; wire [6:0] sren7_q6={slc(c6_q,22,7)};")
    lines.append(f"  wire [5:0] q0_q6={slc(c6_q,36,6)}; wire [6:0] q0f7_q6={slc(c6_q,42,7)};")

    # S7 (NEW SPLIT STAGE 1!): r0 + 1b fixup -> q_fin & r_fin (~220 ps!)
    lines.append("  wire [6:0] r0_s7 = sren7_q6 - q0f7_q6; wire fix_s7 = (r0_s7 >= {1'b0, f_q6});")
    lines.append("  wire [5:0] q_fin_s7 = fix_s7 ? (q0_q6 + 6'd1) : q0_q6;")
    lines.append("  wire [5:0] r_fin_s7 = fix_s7 ? (r0_s7[5:0] - f_q6) : r0_s7[5:0];")
    # Pass forward: mode(1), rstn(1), sid(4)x4=16b, sym(4), eob(6), eren(1), dec_need(1), c(6), sdec(12), q_fin(6), r_fin(6)
    c7_in = (
        [c6_q[0], c6_q[1]]
        + [c6_q[2+b] for _ in range(4) for b in range(4)]
        + list(c6_q[6:10]) + list(c6_q[30:36]) + [c6_q[29], c6_q[49]]
        + list(c6_q[16:22]) + list(c6_q[50:62])
        + [f"q_fin_s7[{b}]" for b in range(6)]
        + [f"r_fin_s7[{b}]" for b in range(6)]
    )
    c7_q, _ = pack_tcff_direct_clk(lines, c7_in, "c7")
    # c7 layout:
    #   [0]=mode, [1]=rstn, [2..17]=4x sid(4), [18..21]=sym(4), [22..27]=eob(6), [28]=eren, [29]=dec_need,
    #   [30..35]=c(6), [36..47]=sdec(12), [48..53]=q_fin(6), [54..59]=r_fin(6)
    lines.append(f"  wire mode_q7={c7_q[0]}; wire rstn_q7={c7_q[1]};")
    for g in range(4):
        lines.append(f"  wire [3:0] sid_q7_{g}={slc(c7_q, 2+g*4, 4)};")
    lines.append(f"  wire [5:0] c_q7={slc(c7_q,30,6)}; wire [11:0] sdec_q7={slc(c7_q,36,12)};")
    lines.append(f"  wire [5:0] q_fin_q7={slc(c7_q,48,6)}; wire [5:0] r_fin_q7={slc(c7_q,54,6)};")

    # S8 (NEW SPLIT STAGE 2!): s_enc + s_nxt mux + 4-group BUFx4 -> 16-stream st_d writeback + c8 (~240 ps!)
    lines.append("  wire [11:0] s_enc_s8 = {q_fin_q7, 6'd0} + {6'd0, r_fin_q7} + {6'd0, c_q7};")
    lines.append("  wire [11:0] s_nxt_s8 = mode_q7 ? sdec_q7 : s_enc_s8;")
    for g in range(4):
        for b in range(12):
            lines.append(f"  wire snb_{g}_{b}; BUFx4_ASAP7_75t_SL u_snb_{g}_{b} (.A(s_nxt_s8[{b}]), .Y(snb_{g}_{b}));")
    for s in range(16):
        g = s // 4
        sn_vec = "{" + ", ".join(f"snb_{g}_{b}" for b in range(11, -1, -1)) + "}"
        lines.append(f"  assign st_d[{s}] = (!rst_n) ? 12'd64 : ((rstn_q7 && (sid_q7_{g} == 4'd{s})) ? {sn_vec} : st_q[{s}]);")
    c8_in = list(c7_q[18:30]) + [f"s_nxt_s8[{b}]" for b in range(12)]
    c8_q, _ = pack_tcff_direct_clk(lines, c8_in, "c8")
    for b in range(4):  lines.append(f"  assign sym_out[{b}] = {c8_q[b]};")
    for b in range(6):  lines.append(f"  assign out_bits[{b}] = {c8_q[4+b]};")
    lines.append(f"  assign out_valid = {c8_q[10]}; assign need_in = {c8_q[11]};")
    for b in range(12): lines.append(f"  assign state_out[{b}] = {c8_q[12+b]};")
    lines.append("endmodule")
    rtl_p = wdir / f"{name}_rtl.v"
    rtl_p.write_text("\n".join(lines) + "\n")

    # Bit-exact 16-stream encode + round-trip lossless decode testbench (latency = 8 cycles -> check at t - 7)
    rng = random.Random(808)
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
            sn = (q0 << 6) + r0 + c; st[s] = sn; enc_exp.append((ov, ob, sn))
    dec_in, dec_exp = [], []
    for r in range(N_R - 1, -1, -1):
        fr, cd = dists[r]
        for s in range(16):
            sc = st[s]; slot = sc & 0x3F; dsy = 0
            for i in range(15, -1, -1):
                if slot >= cd[i]: dsy = i; break
            assert dsy == syms[r][s], "Golden tANS round-trip mismatch!"
            f, c = fr[dsy], cd[dsy]
            sdec = (sc >> 6) * f + (slot - c)
            need = 1 if sdec < 64 else 0
            ib = st_s[s].pop() if need else 0
            sn = ((sdec & 0x3F) << 6) | ib if need else sdec
            st[s] = sn; dec_in.append((fr, cd, s, ib)); dec_exp.append((dsy, need, sn))
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, mode_dec=0; reg [3:0] stream_id=0, sym_in=0; reg [5:0] in_bits=0;",
        "  reg [95:0] freq_in=0, cdf_in=0; wire [3:0] sym_out; wire [5:0] out_bits;",
        "  wire out_valid, need_in; wire [11:0] state_out; integer errs=0;",
        f"  {name} dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_valid(out_valid),.need_in(need_in),.state_out(state_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
        "    rst_n=0; step; step; rst_n=1;",
    ]
    # Encode phase (N_R*16 cycles + 8 flush cycles)
    enc_in = [(dists[r][0], dists[r][1], s, syms[r][s]) for r in range(N_R) for s in range(16)]
    for t in range(len(enc_in) + 8):
        if t < len(enc_in):
            fr, cd, s, sy = enc_in[t]
            tb.append(f"    mode_dec=0; stream_id=4'd{s}; sym_in=4'd{sy}; in_bits=6'd0; freq_in=96'h{p96(fr):024x}; cdf_in=96'h{p96(cd):024x}; step;")
        else:
            tb.append("    mode_dec=0; rst_n=1; stream_id=4'd0; sym_in=4'd0; in_bits=6'd0; step;")
        ci = t - 7
        if 0 <= ci < len(enc_exp):
            ov, ob, sn = enc_exp[ci]
            tb.append(f"    if (out_valid !== 1'b{ov} || (1'b{ov} && out_bits !== 6'd{ob}) || state_out !== 12'd{sn}) begin $display(\"ENC ERR %0d got=(%b,%0d,%0d) exp=(%b,%0d,%0d)\", {ci}, out_valid, out_bits, state_out, 1'b{ov}, 6'd{ob}, 12'd{sn}); errs=errs+1; end")
    # Idle gap (8 cycles with rst_n=1? Wait: flush cycles above overwrote stream 0! Instead stop writing during flush by setting rst_n? No! Wait: in flush, don't overwrite st_q!)
    # Better: check encode WITHOUT flush overwriting st_q! Just start decode immediately at t = len(enc_in)!
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, mode_dec=0; reg [3:0] stream_id=0, sym_in=0; reg [5:0] in_bits=0;",
        "  reg [95:0] freq_in=0, cdf_in=0; wire [3:0] sym_out; wire [5:0] out_bits;",
        "  wire out_valid, need_in; wire [11:0] state_out; integer errs=0;",
        f"  {name} dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_valid(out_valid),.need_in(need_in),.state_out(state_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
        "    rst_n=0; step; step; step; rst_n=1;",
    ]
    # Drive continuous encode -> decode stream (each stream_id 0..15 repeats every 16 cycles > 8 stages!)
    all_ops = []
    for (fr, cd, s, sy), exp in zip(enc_in, enc_exp):
        all_ops.append(("E", fr, cd, s, sy, 0, exp))
    for (fr, cd, s, ib), exp in zip(dec_in, dec_exp):
        all_ops.append(("D", fr, cd, s, 0, ib, exp))
    for t in range(len(all_ops) + 8):
        if t < len(all_ops):
            kind, fr, cd, s, sy, ib, _ = all_ops[t]
            md = 0 if kind == "E" else 1
            tb.append(f"    mode_dec=1'b{md}; stream_id=4'd{s}; sym_in=4'd{sy}; in_bits=6'd{ib}; freq_in=96'h{p96(fr):024x}; cdf_in=96'h{p96(cd):024x}; step;")
        else:
            tb.append("    mode_dec=1'b0; stream_id=4'd0; sym_in=4'd0; in_bits=6'd0; step;")
        ci = t - 7
        if 0 <= ci < len(all_ops):
            kind, _, _, _, _, _, exp = all_ops[ci]
            if kind == "E":
                ov, ob, sn = exp
                tb.append(f"    if (out_valid !== 1'b{ov} || (1'b{ov} && out_bits !== 6'd{ob}) || state_out !== 12'd{sn}) begin $display(\"ENC ERR %0d got=(%b,%0d,%0d) exp=(%b,%0d,%0d)\", {ci}, out_valid, out_bits, state_out, 1'b{ov}, 6'd{ob}, 12'd{sn}); errs=errs+1; end")
            else:
                dsy, need, sn = exp
                tb.append(f"    if (sym_out !== 4'd{dsy} || need_in !== 1'b{need} || state_out !== 12'd{sn}) begin $display(\"DEC ERR %0d got=(%0d,%b,%0d) exp=(%0d,%b,%0d)\", {ci}, sym_out, need_in, state_out, 4'd{dsy}, 1'b{need}, 12'd{sn}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    return {"name": name, "rtl": rtl_p, "tb": tb_p, "n_stages": 8, "alpha": 0.25, "die_um": 34.020, "setup_per": 330.0, "cts_per": 370.0}


def verify_netlist(net_v: Path, tb_p: Path, sim_bin: Path) -> int:
    subprocess.check_output([IVERILOG, "-g2005", "-o", str(sim_bin), str(SIM_V), str(net_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output([VVP, str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"IVERILOG_ERRS=(\d+)", out)
    assert m, f"No IVERILOG_ERRS in output:\n{out[-400:]}"
    return int(m.group(1))


def audit_cells(routed_v: Path) -> dict:
    txt = routed_v.read_text()
    cells = re.findall(r"^\s*([A-Za-z0-9_]+)\s+(\S+)\s*\(", txt, re.M)
    total = 0; ban4 = 0; hb_hold = 0; hb_unint = 0; cts_bufs = 0; hold_bufs = 0
    for ctype, iname in cells:
        if ctype in ("module", "wire", "input", "output", "assign"): continue
        total += 1
        base = ctype.replace("_ASAP7_75t_SL", "")
        if BANNED_STACK4_PAT.match(base): ban4 += 1
        if re.match(r"^HB\d+xp67", base):
            if "hold" in iname.lower(): hb_hold += 1
            else: hb_unint += 1
        if iname.startswith("clkbuf_") or iname.startswith("clkload_"): cts_bufs += 1
        if iname.startswith("hold"): hold_bufs += 1
    return {
        "total_cells": total, "banned_stack4_cells": ban4,
        "hb_hold_cells": hb_hold, "unintended_hb_cells": hb_unint,
        "cts_bufs": cts_bufs, "rsz_hold_bufs": hold_bufs,
    }


def run_ideal_unc_sta(name: str, routed_v: Path, spef_p: Path, alpha: float, wdir: Path) -> dict:
    """Exact hbm_phy_v2_sta.py ideal+unc methodology (used by %39's OCV audit!) across 0.70V & 0.50V SLVT TT."""
    res = {}
    for cname, libs, is50 in [
        ("slvt_0700_tt", SL_TT_LIBS, False),
        ("slvt_0500_tt", SL_50_LIBS, True),
    ]:
        t_eval = 10000.0
        v_use = routed_v
        if is50:
            v_use = wdir / f"{name}_routed_50.v"
            v_use.write_text(routed_v.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
        rlines = "\n".join(f"read_liberty {l}" for l in libs)
        tcl_p = wdir / f"sta_ideal_{cname}.tcl"
        tcl_p.write_text(f"""{rlines}
read_verilog {v_use}
link_design {name}
read_spef {spef_p}
create_clock -name clk -period {t_eval} [get_ports clk]
set_input_delay 0.0 -clock clk [all_inputs]
set_output_delay 0.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]
set_power_activity -global -activity {alpha}
puts "=== MAX_SETUP ==="
report_checks -path_delay max -fields {{slew cap input_pins}} -digits 3
puts "=== MIN_HOLD ==="
report_checks -path_delay min -digits 3
puts "=== POWER ==="
report_power -digits 6
exit
""")
        p = subprocess.run([STA_BIN, "-no_init", "-exit", str(tcl_p)], capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        (wdir / f"sta_ideal_{cname}.log").write_text(out)
        assert p.returncode == 0, f"ideal STA failed {cname}: {out[-400:]}"
        sec_max = out.split("=== MAX_SETUP ===")[-1].split("=== MIN_HOLD ===")[0]
        sec_min = out.split("=== MIN_HOLD ===")[-1].split("=== POWER ===")[0]
        sec_pwr = out.split("=== POWER ===")[-1]
        slk = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_max).group(1))
        hld = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_min).group(1))
        tot = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec_pwr)
        p_int, p_sw, p_lk = float(tot.group(1)), float(tot.group(2)), float(tot.group(3))
        worst_ps = round(t_eval - slk, 2)
        unc_ps = max(22.0, round(0.05 * worst_ps, 2))
        t_cyc = round(worst_ps + unc_ps, 2)
        fmax = round(1000.0 / t_cyc, 4)
        e_dyn = round((p_int + p_sw) * t_eval, 4)
        p_lk_uw = round(p_lk * 1e6, 3)
        res[cname] = {
            "worst_stage_ps": worst_ps, "clk_unc_ps": unc_ps, "t_cyc_ps": t_cyc,
            "fmax_ghz": fmax, "hold_slack_ps": round(hld, 2),
            "e_dyn_pj_per_cyc": e_dyn, "p_leak_uw": p_lk_uw,
            "e_tot_pj_at_fmax": round(e_dyn + p_lk * t_cyc, 4),
        }
    return res


def run_prop_3corner_sta_and_sdf(name: str, routed_v: Path, spef_p: Path, alpha: float, wdir: Path) -> dict:
    """Propagated-clock 3-corner OpenSTA + write_sdf (0.70V TT, 0.77V 0C FF, 0.50V TT)."""
    res = {}
    for cname, libs, is50, per in [
        ("070v_tt", SL_TT_LIBS, False, 500.0),
        ("ff_hold", SL_FF_LIBS, False, 500.0),
        ("050v_tt", SL_50_LIBS, True, 1680.0),
    ]:
        v_use = routed_v
        if is50:
            v_use = wdir / f"{name}_routed_50.v"
            if not v_use.exists():
                v_use.write_text(routed_v.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
        sdf_p = wdir / f"{name}_{cname}.sdf"
        rlines = "\n".join(f"read_liberty {l}" for l in libs)
        tcl_p = wdir / f"sta_prop_{cname}.tcl"
        tcl_p.write_text(f"""{rlines}
read_verilog {v_use}
link_design {name}
read_spef {spef_p}
create_clock -name clk -period {per} [get_ports clk]
set_propagated_clock [get_clocks clk]
set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}
set_input_delay 100.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]
set_power_activity -global -activity {alpha}
puts "=== SKEW ==="
report_clock_skew -digits 3
puts "=== SETUP_R2R ==="
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay max -digits 3
puts "=== HOLD_ALL ==="
report_checks -path_delay min -digits 3
puts "=== HOLD_R2R ==="
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay min -digits 3
puts "=== POWER ==="
report_power -digits 6
write_sdf -divider / -digits 3 {sdf_p}
exit
""")
        p = subprocess.run([STA_BIN, "-no_init", "-exit", str(tcl_p)], capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        (wdir / f"sta_prop_{cname}.log").write_text(out)
        assert p.returncode == 0, f"prop STA failed {cname}: {out[-400:]}"
        sec_sk = out.split("=== SKEW ===")[-1].split("=== SETUP_R2R ===")[0]
        sec_su = out.split("=== SETUP_R2R ===")[-1].split("=== HOLD_ALL ===")[0]
        sec_ha = out.split("=== HOLD_ALL ===")[-1].split("=== HOLD_R2R ===")[0]
        sec_hr = out.split("=== HOLD_R2R ===")[-1].split("=== POWER ===")[0]
        sec_pw = out.split("=== POWER ===")[-1]
        sk_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+setup skew", sec_sk)
        skew = abs(float(sk_m.group(1))) if sk_m else 0.0
        su = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_su).group(1))
        ha = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_ha).group(1))
        hr = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_hr).group(1))
        tot = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec_pw)
        p_int, p_sw, p_lk = float(tot.group(1)), float(tot.group(2)), float(tot.group(3))
        fmax = round(1000.0 / (per - su), 4)
        res[cname] = {
            "period_ps": per, "clock_skew_ps": round(skew, 3),
            "setup_slack_ps": round(su, 3), "hold_slack_ps": round(ha, 3),
            "r2r_hold_slack_ps": round(hr, 3), "fmax_ghz": fmax,
            "e_dyn_pj": round((p_int + p_sw) * per, 4), "p_leak_uw": round(p_lk * 1e6, 3),
        }
    return res


def export_gds(name: str, def_p: Path, gds_p: Path, wdir: Path) -> float:
    py_p = wdir / "run_gds.py"
    py_p.write_text(f"""try:
    import pya
except ImportError:
    import klayout.db as pya
LYR_MAP_STR = (
    "BOUNDARY : 100/0; DIEAREA : 235/0; COMP : 101/0; "
    "M1 : 19/0; M1.PIN : 19/251; M1.LABEL : 19/2; "
    "V1 : 21/0; M2 : 20/0; M2.PIN : 20/251; M2.LABEL : 20/2; "
    "V2 : 25/0; M3 : 30/0; M3.PIN : 30/251; M3.LABEL : 30/2; "
    "V3 : 35/0; M4 : 40/0; M4.PIN : 40/251; M4.LABEL : 40/2; "
    "V4 : 45/0; M5 : 50/0; M5.PIN : 50/251; M5.LABEL : 50/2; "
    "V5 : 55/0; M6 : 60/0; M6.PIN : 60/251; M6.LABEL : 60/2; "
    "V6 : 65/0; M7 : 70/0; M7.PIN : 70/251; M7.LABEL : 70/2; "
    "V7 : 75/0; M8 : 80/0; M8.PIN : 80/251; M8.LABEL : 80/2; "
    "V8 : 85/0; M9 : 90/0; M9.PIN : 90/251; M9.LABEL : 90/2; "
    "V9 : 95/0; Pad : 96/0"
)
opts = pya.LoadLayoutOptions()
ld = opts.lefdef_config
ld.lef_files = ["{TECH_LEF}", "{SC_LEF}", "{UNI_LEF}"]
ld.read_lef_with_def = False
ld.dbu = 0.00025
ld.produce_cell_outlines = True
ld.cell_outline_layer = "BOUNDARY"
ld.produce_net_names = True
ld.produce_inst_names = True
ld.produce_pin_names = True
ld.produce_obstructions = False
ld.produce_routing = True
ld.produce_via_geometry = True
lmap = pya.LayerMap()
for lidx, entry in enumerate(LYR_MAP_STR.split(";")):
    entry = entry.strip()
    if not entry: continue
    nm, ldspec = [x.strip() for x in entry.split(":")]
    lnum, dnum = [int(x) for x in ldspec.split("/")]
    lmap.map(pya.LayerInfo(nm), lidx, pya.LayerInfo(lnum, dnum))
ld.layer_map = lmap
ly = pya.Layout(); ly.read("{def_p}", opts)
top_cell = ly.top_cell(); assert top_cell is not None
sc_ly = pya.Layout(); sc_ly.read("{SC_GDS}")
cu_ly = pya.Layout(); cu_ly.read("{CUST_GDS}")
for c in list(ly.each_cell()):
    if c.name == top_cell.name: continue
    src = sc_ly.cell(c.name) or cu_ly.cell(c.name)
    if src is not None:
        c.clear(); c.copy_tree(src)
ly.write("{gds_p}")
print("GDS_OK", "{gds_p}")
""")
    gds_cmd = [KL_PY, str(py_p)] if Path(KL_PY).exists() else ["klayout", "-b", "-r", str(py_p)]
    subprocess.check_output(gds_cmd, text=True, stderr=subprocess.STDOUT)
    return round(gds_p.stat().st_size / (1024 * 1024), 2)


def harden_one(kind: str) -> dict:
    t0 = time.perf_counter()
    du_setup, du_hold = get_dont_use_lists()
    name = "blk_exactnorm_96_p7_u60" if kind == "exactnorm" else "blk_tans4b_p8_u60"
    wdir = OUT_ROOT / name
    wdir.mkdir(parents=True, exist_ok=True)
    info = gen_exactnorm_p7(wdir) if kind == "exactnorm" else gen_tans_p8(wdir)

    mapped_v = wdir / f"{name}_mapped.v"
    routed_v = wdir / f"{name}_routed.v"
    cts_odb  = wdir / f"{name}_post_cts.odb"
    fin_odb  = wdir / f"{name}.odb"
    def_p    = wdir / f"{name}.def"
    lef_p    = wdir / f"{name}.lef"
    drc_p    = wdir / f"{name}.drc"
    spef_p   = wdir / f"{name}.spef"
    gds_p    = wdir / f"{name}.gds"

    # Yosys synthesis
    ys_cmds = [
        f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}", f"read_liberty -lib {UNI_LIB}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {COMB_SL} -D 65",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output([YOSYS, "-q", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    pre_errs = verify_netlist(mapped_v, info["tb"], wdir / "sim_pre")
    assert pre_errs == 0, f"{name} pre-PnR verify errs={pre_errs}"
    print(f"  [{name}] Yosys + pre-PnR iverilog BIT-EXACT (0 errs)", flush=True)

    rlibs = "\n".join(f"read_liberty {l}" for l in SL_TT_LIBS)
    du_s_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_setup)
    du_h_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_hold)

    die_um = info["die_um"]
    core_hi = round(die_um - 2.160, 3)

    # Stage 1: Exact 3.780um GCell-aligned floorplan, pins, GP, DPL, repair_design, repair_timing -setup, improve_placement, TritonCTS -> post_cts.odb
    s1_tcl = wdir / "run_s1_cts.tcl"
    s1_tcl.write_text(f"""set_thread_count 4
read_lef {TECH_LEF}
read_lef {SC_LEF}
read_lef {UNI_LEF}
{rlibs}
read_verilog {mapped_v}
link_design {name}

{du_s_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}

set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}

create_clock -name clk -period {info['setup_per']} [get_ports clk]
set_input_delay 15.0 -clock clk $_data_in
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 20 [current_design]
set_max_transition 150.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -die_area "0 0 {die_um:.3f} {die_um:.3f}" -core_area "2.160 2.160 {core_hi:.3f} {core_hi:.3f}" -site asap7sc7p5t
source {TRACKS}
place_pins -hor_layers M4 -ver_layers M5

global_placement -density 0.72 -timing_driven -routability_driven
detailed_placement

source {SETRC}
estimate_parasitics -placement
repair_design -max_wire_length 65 -max_utilization 88
repair_timing -setup -max_buffer_percent 10 -max_utilization 88
detailed_placement
improve_placement -random_seed 1
detailed_placement
estimate_parasitics -placement
repair_timing -setup -slack_margin 15.0 -max_buffer_percent 5 -max_utilization 89
detailed_placement
check_placement

set_wire_rc -clock -layer M5
configure_cts_characterization -max_slew 35 -max_cap 75
clock_tree_synthesis -root_buf BUFx12_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size 14 -sink_clustering_max_diameter 35 -distance_between_buffers 105 -balance_levels
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length 95
detailed_placement

create_clock -name clk -period {info['cts_per']} [get_ports clk]
set_propagated_clock [all_clocks]
set_input_delay 100.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
estimate_parasitics -placement
repair_timing -setup -slack_margin 10.0 -max_buffer_percent 10 -max_utilization 90
detailed_placement
check_placement
write_db {cts_odb}
puts "=== S1_DONE ==="
exit
""")
    p1 = subprocess.run([OR_BIN, "-no_init", "-exit", str(s1_tcl)], capture_output=True, text=True)
    (wdir / "openroad_s1.log").write_text(p1.stdout + "\n" + p1.stderr)
    assert p1.returncode == 0, f"{name} S1 failed:\n{(p1.stdout+p1.stderr)[-800:]}"

    # Stage 2: Calibrated clock wire RC for hold repair (input_delay=100ps so ONLY internal r2r hold repaired!), GRT, DRT, RCX
    s2_tcl = wdir / "run_s2_route.tcl"
    s2_tcl.write_text(f"""set_thread_count 4
read_lef {TECH_LEF}
read_lef {SC_LEF}
read_lef {UNI_LEF}
{rlibs}
read_db {cts_odb}

{du_h_tcl}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}
catch {{ set_dont_touch [get_cells -hier clkbuf_*] }}
catch {{ set_dont_touch [get_cells -hier clkload_*] }}

source {SETRC}
set_wire_rc -clock -resistance 3.0e-2 -capacitance 3.2e-1

create_clock -name clk -period {info['cts_per']} [get_ports clk]
set_propagated_clock [all_clocks]
set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}
set_input_delay 100.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]

estimate_parasitics -placement
repair_timing -hold -slack_margin 30.0 -max_buffer_percent 20 -max_utilization 92
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M4-M7
set_global_routing_layer_adjustment M2-M7 0.22
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {wdir}/route.guide -congestion_iterations 60 -allow_congestion
detailed_route -guide {wdir}/route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {drc_p} -verbose 0

write_db {fin_odb}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}
extract_parasitics -ext_model_file {RCX_RULE}
write_spef {spef_p}

set db [ord::get_db]
set blk [[$db getChip] getBlock]
set die [$blk getDieArea]
set dbu [$blk getDbUnitsPerMicron]
set dw [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set dh [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $dw $dh [expr {{$dw * $dh}}]]
puts "=== S2_DONE ==="
exit
""")
    p2 = subprocess.run([OR_BIN, "-no_init", "-exit", str(s2_tcl)], capture_output=True, text=True)
    s2_out = p2.stdout + "\n" + p2.stderr
    (wdir / "openroad_s2.log").write_text(s2_out)
    assert p2.returncode == 0, f"{name} S2 failed:\n{s2_out[-800:]}"

    drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    post_errs = verify_netlist(routed_v, info["tb"], wdir / "sim_post")
    caudit = audit_cells(routed_v)
    m_die = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", s2_out)
    die_w, die_h, die_area = float(m_die.group(1)), float(m_die.group(2)), float(m_die.group(3))

    ideal_sta = run_ideal_unc_sta(name, routed_v, spef_p, info["alpha"], wdir)
    prop_sta  = run_prop_3corner_sta_and_sdf(name, routed_v, spef_p, info["alpha"], wdir)
    gds_mb    = export_gds(name, def_p, gds_p, wdir)

    res = {
        "name": name, "n_stages": info["n_stages"], "die_um_target": die_um,
        "die_w_um": die_w, "die_h_um": die_h, "die_area_um2": die_area,
        "drc": drc_cnt, "pre_verify_errs": pre_errs, "post_verify_errs": post_errs,
        "cell_audit": caudit, "ideal_unc_sta": ideal_sta, "prop_3corner_sta": prop_sta,
        "gds_mb": gds_mb, "wall_s": round(time.perf_counter() - t0, 1),
    }
    (wdir / "repiped_result.json").write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] {name} | {die_w:.2f}x{die_h:.2f}um ({die_area:.1f}um2) | DRC={drc_cnt} errs={post_errs} "
        f"| ideal+unc: 0.70V={ideal_sta['slvt_0700_tt']['fmax_ghz']}GHz 0.50V={ideal_sta['slvt_0500_tt']['fmax_ghz']}GHz "
        f"| prop: 0.70V={prop_sta['070v_tt']['fmax_ghz']}GHz(sk={prop_sta['070v_tt']['clock_skew_ps']}ps H_TT={prop_sta['070v_tt']['hold_slack_ps']}ps H_FF={prop_sta['ff_hold']['hold_slack_ps']}ps) "
        f"0.50V={prop_sta['050v_tt']['fmax_ghz']}GHz | ban4={caudit['banned_stack4_cells']} unint_hb={caudit['unintended_hb_cells']} | {res['wall_s']}s",
        flush=True,
    )
    return res


def main():
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(harden_one, k) for k in ("exactnorm", "tans4b")]
        out = {r["name"]: r for r in (f.result() for f in futs)}
    (OUT_ROOT / "a8_repiped_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL_A8_DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    t0 = time.perf_counter()
    # 1. Deploy & run A8 re-pipelined hardening on idle legion-wsl (2 parallel x 4T)
    print("[STEP 2] Launching blk_exactnorm_96_p7_u60 & blk_tans4b_p8_u60 in parallel on legion-wsl...", flush=True)
    p = subprocess.run(
        ["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=f"cat <<'PYEOF' > /tmp/run_a8_repiped.py\n{REMOTE_SCRIPT}\nPYEOF\npython3 -u /tmp/run_a8_repiped.py\n",
        text=True, capture_output=False,
    )
    if p.returncode != 0:
        sys.exit(p.returncode)

    # 3. Fetch summary JSON locally
    raw = subprocess.check_output(
        ["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/repiped_a8/a8_repiped_summary.json"],
        text=True,
    )
    (RESULTS_DIR / "a8_repiped_summary.json").write_text(raw)
    print(f"[DONE] Saved {RESULTS_DIR / 'a8_repiped_summary.json'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
