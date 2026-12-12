#!/usr/bin/env python3
"""Monograph P0 E1 Silicon Seal: 0-DRC M=1024 Upgraded Nibble Coder Pair!

Hardens BOTH M=1024 (10-bit prob table + 16-bit rANS state, 6-bit renorm radix B=64) coder macros
in parallel on 100%-idle legion-wsl (2 x 4T) in NEW parallel dir repiped_a8_m1024/
(preserving all M=64 p11/p8 originals 100% untouched!):
  1. blk_nibble_softmax_p11_m1024 (11 stages, 16x 6b Q4.2 -> 16x 10b freq>=1 & cdf, sum==1024)
  2. blk_tans4b_p8_m1024         (8 stages, 16-stream lossless 4-bit rANS/tANS, 16-bit state [1024..65535],
                                  128-entry 8-bit normalized reciprocal LUT + 1-bit fixup -> 100% lossless round-trip!)

Signoff targets:
  - >= 2.65 GHz @ 0.70V ideal+unc & >= 1.20 GHz @ 0.50V ideal+unc
  - 0 DRC, 0 iverilog errors (full 16-stream lossless encode->decode round-trip!), 0 ban4, 0 unint HB
  - Balanced TritonCTS (< 15 ps skew), positive TT / FF / 0.50V hold, 3-corner SDFs, merged KLayout GDSII!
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
import time
from pathlib import Path

import run_a8_repiped as a8

OUT_ROOT = a8.ROOT / "repiped_a8_m1024"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

EXP2_M1024   = [min(1023, int(round(1023.0 * (2.0 ** (-d / 4.0))))) for d in range(44)]
REC_SM_M1024 = [(1008 * 32) // (33 + m) for m in range(32)]
REC_128      = [(1 << 17) // (512 + 4 * i + 3) for i in range(128)]


def golden_softmax_m1024(logits):
    mx = max(logits); amx = 0
    for i in range(16):
        if logits[i] > logits[amx]: amx = i
    ew = [0 if (mx - l) >= 44 else EXP2_M1024[mx - l] for l in logits]
    s = sum(ew)
    if   s >= 8192: sh = 8
    elif s >= 4096: sh = 7
    elif s >= 2048: sh = 6
    elif s >= 1024: sh = 5
    else:           sh = 4
    mant = ((s >> sh) - 32) & 0x1F
    invm = REC_SM_M1024[mant]
    rf = [((e * invm) >> (sh + 5)) for e in ew]
    delta = 1008 - sum(rf)
    fr = [1 + rf[i] + (delta if i == amx else 0) for i in range(16)]
    cdf, acc = [], 0
    for f in fr: cdf.append(acc); acc += f
    return fr, cdf


def emit_csa_reduce(lines, terms, width: int, prefix: str):
    """Reduce N width-bit Verilog expressions to 2 width-bit vectors via Wallace 3:2 CSA tree (mod 2^width)."""
    cur = list(terms)
    lvl = 0
    while len(cur) > 2:
        nxt = []
        idx = 0
        i = 0
        while i + 2 < len(cur):
            a, b, c = cur[i], cur[i + 1], cur[i + 2]
            s = f"{prefix}_s{lvl}_{idx}"
            co = f"{prefix}_c{lvl}_{idx}"
            lines.append(f"  wire [{width-1}:0] {s} = ({a}) ^ ({b}) ^ ({c});")
            lines.append(f"  wire [{width-1}:0] {co} = ((({a}) & ({b})) | (({b}) & ({c})) | (({a}) & ({c}))) << 1;")
            nxt.extend([s, co])
            idx += 1
            i += 3
        while i < len(cur):
            nxt.append(cur[i])
            i += 1
        cur = nxt
        lvl += 1
    if len(cur) == 1:
        cur.append(f"{width}'d0")
    return cur[0], cur[1]


def emit_fast_add(lines, a_expr: str, b_expr: str, width: int, out_name: str, prefix: str, cin_expr: str = None):
    """2-half Carry-Select Adder (cuts carry chain in half vs Yosys ripple +!), optional 1-bit cin."""
    if width <= 6:
        c_str = f" + {{{width-1}'d0, {cin_expr}}}" if cin_expr else ""
        lines.append(f"  wire [{width-1}:0] {out_name} = ({a_expr}) + ({b_expr}){c_str};")
        return
    mid = width // 2
    hi = width - mid
    lines.append(f"  wire [{width-1}:0] {prefix}_a = {a_expr}; wire [{width-1}:0] {prefix}_b = {b_expr};")
    c_str = f" + {{{mid}'d0, {cin_expr}}}" if cin_expr else ""
    lines.append(f"  wire [{mid}:0] {prefix}_lo = {{1'b0, {prefix}_a[{mid-1}:0]}} + {{1'b0, {prefix}_b[{mid-1}:0]}}{c_str};")
    lines.append(f"  wire [{hi-1}:0] {prefix}_hi0 = {prefix}_a[{width-1}:{mid}] + {prefix}_b[{width-1}:{mid}];")
    lines.append(f"  wire [{hi-1}:0] {prefix}_hi1 = {prefix}_a[{width-1}:{mid}] + {prefix}_b[{width-1}:{mid}] + {hi}'d1;")
    lines.append(f"  wire [{width-1}:0] {out_name} = {{{prefix}_lo[{mid}] ? {prefix}_hi1 : {prefix}_hi0, {prefix}_lo[{mid-1}:0]}};")


def emit_csa_sum(lines, terms, width: int, out_name: str, prefix: str):
    if len(terms) == 1:
        lines.append(f"  wire [{width-1}:0] {out_name} = {terms[0]};")
        return
    v0, v1 = emit_csa_reduce(lines, terms, width, prefix)
    emit_fast_add(lines, v0, v1, width, out_name, f"{prefix}_fa")


def emit_mul_csa(lines, a_expr: str, a_w: int, b_expr: str, b_w: int, out_w: int, out_name: str, prefix: str):
    """Explicit shifted-PP Wallace 3:2 CSA + single carry-propagate adder (2x faster than Yosys ripple $mul!)."""
    terms = []
    for k in range(b_w):
        if k == 0:
            shifted = f"{{{(out_w - a_w)}'d0, {a_expr}}}" if out_w > a_w else f"{a_expr}[{out_w-1}:0]"
        elif a_w + k <= out_w:
            hi_pad = out_w - a_w - k
            shifted = f"{{{hi_pad}'d0, {a_expr}, {k}'d0}}" if hi_pad > 0 else f"{{{a_expr}, {k}'d0}}"
        else:
            keep = out_w - k
            shifted = f"{{{a_expr}[{keep-1}:0], {k}'d0}}"
        pp = f"{prefix}_pp{k}"
        lines.append(f"  wire [{out_w-1}:0] {pp} = {b_expr}[{k}] ? {shifted} : {out_w}'d0;")
        terms.append(pp)
    emit_csa_sum(lines, terms, out_w, out_name, prefix)


def gen_softmax_p11_m1024(wdir: Path):
    name = "blk_nibble_softmax_p11_m1024"
    lines = [
        f"module {name} (",
        "  input wire clk,",
        "  input wire [95:0] logits_in,",
        "  output wire [159:0] freq_out,",
        "  output wire [159:0] cdf_out",
        ");",
    ]
    for i in range(16): lines.append(f"  wire signed [5:0] lg_{i} = logits_in[{i*6+5}:{i*6}];")

    # S1: 16->4 max (~255 ps)
    for i in range(8):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m1_g_{i} = (lg_{b} > lg_{a}); wire signed [5:0] m1_v_{i} = m1_g_{i} ? lg_{b} : lg_{a}; wire [3:0] m1_i_{i} = m1_g_{i} ? 4'd{b} : 4'd{a};")
    for i in range(4):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m2_g_{i} = (m1_v_{b} > m1_v_{a}); wire signed [5:0] m2_v_{i} = m2_g_{i} ? m1_v_{b} : m1_v_{a}; wire [3:0] m2_i_{i} = m2_g_{i} ? m1_i_{b} : m1_i_{a};")
    lg_ib = a8.input_hold_buf(lines, [f"logits_in[{b}]" for b in range(96)], "s1lg")
    c1_in = lg_ib + [f"m2_v_{i}[{b}]" for i in range(4) for b in range(6)] + [f"m2_i_{i}[{b}]" for i in range(4) for b in range(4)]
    c1_q, _ = a8.pack_tcff_direct_clk(lines, c1_in, "c1")
    for i in range(4): lines.append(f"  wire signed [5:0] m2_vq_{i}={a8.slc(c1_q,96+i*6,6)}; wire [3:0] m2_iq_{i}={a8.slc(c1_q,120+i*4,4)};")

    # S2: 4->1 max + BUFx4 on max_s2 -> 4x replicated (~265 ps)
    for i in range(2):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m3_g_{i} = (m2_vq_{b} > m2_vq_{a}); wire signed [5:0] m3_v_{i} = m3_g_{i} ? m2_vq_{b} : m2_vq_{a}; wire [3:0] m3_i_{i} = m3_g_{i} ? m2_iq_{b} : m2_iq_{a};")
    lines.append("  wire m4_g = (m3_v_1 > m3_v_0); wire signed [5:0] max_s2 = m4_g ? m3_v_1 : m3_v_0; wire [3:0] amx_s2 = m4_g ? m3_i_1 : m3_i_0;")
    for b in range(6):
        lines.append(f"  wire maxb2_{b}; BUFx4_ASAP7_75t_SL u_maxb2_{b} (.A(max_s2[{b}]), .Y(maxb2_{b}));")
    c2_in = list(c1_q[:96]) + [f"maxb2_{b}" for _ in range(4) for b in range(6)] + [f"amx_s2[{b}]" for b in range(4)]
    c2_q, _ = a8.pack_tcff_direct_clk(lines, c2_in, "c2")
    for i in range(16): lines.append(f"  wire signed [5:0] lg_q2_{i} = {a8.slc(c2_q, i*6, 6)};")
    for g in range(4):
        for b in range(6):
            lines.append(f"  wire maxq2b_{g}_{b}; BUFx4_ASAP7_75t_SL u_maxq2b_{g}_{b} (.A({c2_q[96+g*6+b]}), .Y(maxq2b_{g}_{b}));")
        lines.append(f"  wire signed [5:0] max_q2_{g} = {{{', '.join(f'maxq2b_{g}_{b}' for b in range(5, -1, -1))}}};")

    # S3: 16x diff + 44-entry 10-bit EXP2_M1024 LUT (~290 ps)
    for i in range(16):
        g = i // 4
        lines.append(f"  wire [6:0] diff_s3_{i} = {{max_q2_{g}[5], max_q2_{g}}} - {{lg_q2_{i}[5], lg_q2_{i}}};")
        lines.append(f"  reg [9:0] ew_s3_{i}; always @(*) begin if (diff_s3_{i} >= 7'd44) ew_s3_{i} = 10'd0; else case (diff_s3_{i}[5:0])")
        for d, val in enumerate(EXP2_M1024): lines.append(f"    6'd{d}: ew_s3_{i} = 10'd{val};")
        lines.append(f"    default: ew_s3_{i} = 10'd0; endcase end")
    c3_in = [f"ew_s3_{i}[{b}]" for i in range(16) for b in range(10)] + list(c2_q[120:124])
    c3_q, _ = a8.pack_tcff_direct_clk(lines, c3_in, "c3")
    for i in range(16): lines.append(f"  wire [9:0] ew_q3_{i} = {a8.slc(c3_q, i*10, 10)};")

    # S4: 16->4 sum via 4-input 3:2 CSA + single 12b add (~245 ps!)
    for i in range(4):
        terms = [f"{{2'd0, ew_q3_{4*i+k}}}" for k in range(4)]
        emit_csa_sum(lines, terms, 12, f"sa2_{i}", f"s4g{i}")
    c4_in = list(c3_q[:164]) + [f"sa2_{i}[{b}]" for i in range(4) for b in range(12)]
    c4_q, _ = a8.pack_tcff_direct_clk(lines, c4_in, "c4")
    for i in range(4): lines.append(f"  wire [11:0] sa2_q4_{i} = {a8.slc(c4_q, 164+i*12, 12)};")

    # S5a: 4->1 sum via 4-input 3:2 CSA + single 14b add (~235 ps!)
    emit_csa_sum(lines, [f"{{2'd0, sa2_q4_{k}}}" for k in range(4)], 14, "sum_exp_s5a", "s5asum")
    c5a_in = list(c4_q[:164]) + [f"sum_exp_s5a[{b}]" for b in range(14)]
    c5a_q, _ = a8.pack_tcff_direct_clk(lines, c5a_in, "c5a")
    lines.append(f"  wire [13:0] sum_exp_q5a = {a8.slc(c5a_q, 164, 14)};")

    # S5b: 5-way prio + 32-entry 10-bit REC_SM_M1024 -> 16x inv_m (1 per lane! ZERO high-cap BUFx16f!) + 4x sh
    lines.append("  wire [2:0] sh_s5b = sum_exp_q5a[13] ? 3'd4 : (sum_exp_q5a[12] ? 3'd3 : (sum_exp_q5a[11] ? 3'd2 : (sum_exp_q5a[10] ? 3'd1 : 3'd0)));")
    lines.append("  wire [4:0] mant_s5b = sum_exp_q5a[13] ? sum_exp_q5a[12:8] : (sum_exp_q5a[12] ? sum_exp_q5a[11:7] : (sum_exp_q5a[11] ? sum_exp_q5a[10:6] : (sum_exp_q5a[10] ? sum_exp_q5a[9:5] : sum_exp_q5a[8:4])));")
    lines.append("  reg [9:0] inv_m_s5b; always @(*) case (mant_s5b)")
    for idx, val in enumerate(REC_SM_M1024): lines.append(f"    5'd{idx}: inv_m_s5b = 10'd{val};")
    lines.append("  endcase")
    c5b_in = list(c5a_q[:164]) + [f"sh_s5b[{b}]" for _ in range(4) for b in range(3)] + [f"inv_m_s5b[{b}]" for _ in range(16) for b in range(10)]
    c5b_q, _ = a8.pack_tcff_direct_clk(lines, c5b_in, "c5b")

    # S6: 16x 10b*10b PURE Wallace 3:2 CSA (10 PPs -> 2x 20b vectors, ZERO carry-propagate adders in S6!!) + 5-bit cout5 (~255 ps!)
    for i in range(16):
        for b in range(10):
            lines.append(f"  wire ewb5_{i}_{b}; BUFx4_ASAP7_75t_SL u_ewb5_{i}_{b} (.A({c5b_q[i*10+b]}), .Y(ewb5_{i}_{b}));")
        lines.append(f"  wire [9:0] ew_q5b_{i} = {{{', '.join(f'ewb5_{i}_{b}' for b in range(9, -1, -1))}}};")
        for b in range(10):
            lines.append(f"  wire invb_{i}_{b}; BUFx4_ASAP7_75t_SL u_invb_{i}_{b} (.A({c5b_q[176+i*10+b]}), .Y(invb_{i}_{b}));")
        lines.append(f"  wire [9:0] invm_q5b_{i} = {{{', '.join(f'invb_{i}_{b}' for b in range(9, -1, -1))}}};")
        pps = []
        for k in range(10):
            hi_pad = 10 - k
            if k == 0:
                sh_e = f"{{10'd0, ew_q5b_{i}}}"
            elif hi_pad == 0:
                sh_e = f"{{ew_q5b_{i}, 10'd0}}"
            else:
                sh_e = f"{{{hi_pad}'d0, ew_q5b_{i}, {k}'d0}}"
            pp = f"m6pp_{i}_{k}"
            lines.append(f"  wire [19:0] {pp} = invm_q5b_{i}[{k}] ? {sh_e} : 20'd0;")
            pps.append(pp)
        sv, cv = emit_csa_reduce(lines, pps, 20, f"m6csa_{i}")
        lines.append(f"  wire [14:0] sp_s6_{i} = {sv}[19:5]; wire [14:0] cp_s6_{i} = {cv}[19:5];")
        lines.append(f"  wire [5:0] lo5_s6_{i} = {{1'b0, {sv}[4:0]}} + {{1'b0, {cv}[4:0]}};")
        lines.append(f"  wire c5_s6_{i} = lo5_s6_{i}[5];")
    # c6: 16*15 (sp) + 16*15 (cp) + 16*1 (c5) + 4 (amx) + 12 (4x sh) = 512 FFs!
    c6_in = (
        [f"sp_s6_{i}[{b}]" for i in range(16) for b in range(15)]
        + [f"cp_s6_{i}[{b}]" for i in range(16) for b in range(15)]
        + [f"c5_s6_{i}" for i in range(16)]
        + list(c5b_q[160:176])
    )
    c6_q, _ = a8.pack_tcff_direct_clk(lines, c6_in, "c6")
    for i in range(16):
        lines.append(f"  wire [14:0] sp_q6_{i}={a8.slc(c6_q,i*15,15)}; wire [14:0] cp_q6_{i}={a8.slc(c6_q,240+i*15,15)}; wire c5_q6_{i}={c6_q[480+i]};")
    for g in range(4):
        for b in range(3):
            lines.append(f"  wire shb6_{g}_{b}; BUFx4_ASAP7_75t_SL u_shb6_{g}_{b} (.A({c6_q[500+g*3+b]}), .Y(shb6_{g}_{b}));")
        lines.append(f"  wire [2:0] sh_q6_{g} = {{shb6_{g}_2, shb6_{g}_1, shb6_{g}_0}};")

    # S7: SINGLE 15b Carry-Select add (sp + cp + c5) + 5-way shift >> (sh+4) -> rf_s7[0..15]! (~245 ps!)
    for i in range(16):
        g = i // 4
        emit_fast_add(lines, f"sp_q6_{i}", f"cp_q6_{i}", 15, f"pr_s7_{i}", f"s7a_{i}", cin_expr=f"c5_q6_{i}")
        lines.append(
            f"  reg [9:0] rf_s7_{i}; always @(*) case (sh_q6_{g}) "
            f"3'd0: rf_s7_{i}=pr_s7_{i}[13:4]; 3'd1: rf_s7_{i}=pr_s7_{i}[14:5]; "
            f"3'd2: rf_s7_{i}={{1'b0,pr_s7_{i}[14:6]}}; 3'd3: rf_s7_{i}={{2'b0,pr_s7_{i}[14:7]}}; "
            f"default: rf_s7_{i}={{3'b0,pr_s7_{i}[14:8]}}; endcase"
        )
    # c7: 16*10 (rf) + 4 (amx) = 164 FFs!
    c7_in = [f"rf_s7_{i}[{b}]" for i in range(16) for b in range(10)] + list(c6_q[496:500])
    c7_q, _ = a8.pack_tcff_direct_clk(lines, c7_in, "c7")
    for i in range(16): lines.append(f"  wire [9:0] rf_q7_{i} = {a8.slc(c7_q, i*10, 10)};")

    # S8: Parallel 4-quad within-quad prefix sums (wp_s8) + 4 quad totals (qsum_s8)! Only 2-4 term CSAs + CS-add! (~265 ps!)
    for g in range(4):
        b = 4 * g
        lines.append(f"  wire [9:0] wp_s8_{b+0} = 10'd0;")
        lines.append(f"  wire [9:0] wp_s8_{b+1} = rf_q7_{b+0};")
        emit_fast_add(lines, f"rf_q7_{b+0}", f"rf_q7_{b+1}", 10, f"wp_s8_{b+2}", f"s8w2_{g}")
        emit_csa_sum(lines, [f"rf_q7_{b+0}", f"rf_q7_{b+1}", f"rf_q7_{b+2}"], 10, f"wp_s8_{b+3}", f"s8w3_{g}")
        emit_csa_sum(lines, [f"rf_q7_{b+0}", f"rf_q7_{b+1}", f"rf_q7_{b+2}", f"rf_q7_{b+3}"], 10, f"qsum_s8_{g}", f"s8qs_{g}")
    # c8: 16*10 (rf) + 12*10 (wp for non-zero lanes, keep all 16*10=160 for clarity? Only need 12 non-zero wp! Wait: wp[4g+0]=0, wp[4g+1]=rf[4g+0], so ONLY wp[4g+2] & wp[4g+3] = 8*10=80 FFs!) + 4*10 (qsum) + 4 (amx) = 284 FFs!
    c8_in = (
        list(c7_q[:160])
        + [f"wp_s8_{4*g+k}[{b}]" for g in range(4) for k in (2, 3) for b in range(10)]
        + [f"qsum_s8_{g}[{b}]" for g in range(4) for b in range(10)]
        + list(c7_q[160:164])
    )
    c8_q, _ = a8.pack_tcff_direct_clk(lines, c8_in, "c8")
    for i in range(16): lines.append(f"  wire [9:0] rf_q8_{i} = {a8.slc(c8_q, i*10, 10)};")
    for g in range(4):
        lines.append(f"  wire [9:0] wp_q8_{4*g+0} = 10'd0;")
        lines.append(f"  wire [9:0] wp_q8_{4*g+1} = rf_q8_{4*g+0};")
        lines.append(f"  wire [9:0] wp_q8_{4*g+2} = {a8.slc(c8_q, 160 + (g*2+0)*10, 10)};")
        lines.append(f"  wire [9:0] wp_q8_{4*g+3} = {a8.slc(c8_q, 160 + (g*2+1)*10, 10)};")
        for b in range(10):
            lines.append(f"  wire qsb8_{g}_{b}; BUFx4_ASAP7_75t_SL u_qsb8_{g}_{b} (.A({c8_q[240+g*10+b]}), .Y(qsb8_{g}_{b}));")
        lines.append(f"  wire [9:0] qsum_q8_{g} = {{{', '.join(f'qsb8_{g}_{b}' for b in range(9, -1, -1))}}};")

    # S9: IN PARALLEL: (A) base_cdf_s9[i] = i + wp_q8[i] + sum(qsum[0..i//4-1]) (at most 5 terms!), AND (B) delta & delta_p1 from 4-term qsum CSA! (~275 ps!)
    for i in range(16):
        g = i // 4
        terms = [f"10'd{i}"]
        if i % 4 != 0:
            terms.append(f"wp_q8_{i}")
        for qk in range(g):
            terms.append(f"qsum_q8_{qk}")
        emit_csa_sum(lines, terms, 10, f"bcdf_s9_{i}", f"s9bc_{i}")
    s9_a, s9_b = emit_csa_reduce(lines, [f"qsum_q8_{g}" for g in range(4)], 10, "s9qsum")
    lines.append(f"  wire [9:0] s9_na = ~{s9_a}; wire [9:0] s9_nb = ~{s9_b};")
    emit_csa_sum(lines, ["10'd1010", "s9_na", "s9_nb"], 10, "delta_s9", "s9dl")
    emit_csa_sum(lines, ["10'd1011", "s9_na", "s9_nb"], 10, "delta_p1_s9", "s9dp1")
    # c9: 16*10 (rf) + 16*10 (bcdf) + 4*4 (amx) + 4*10 (delta) + 4*10 (delta_p1) = 416 FFs!
    c9_in = (
        list(c8_q[:160])
        + [f"bcdf_s9_{i}[{b}]" for i in range(16) for b in range(10)]
        + [c8_q[280+b] for _ in range(4) for b in range(4)]
        + [f"delta_s9[{b}]" for _ in range(4) for b in range(10)]
        + [f"delta_p1_s9[{b}]" for _ in range(4) for b in range(10)]
    )
    c9_q, _ = a8.pack_tcff_direct_clk(lines, c9_in, "c9")
    for i in range(16):
        lines.append(f"  wire [9:0] rf_q9_{i} = {a8.slc(c9_q, i*10, 10)};")
        lines.append(f"  wire [9:0] bcdf_q9_{i} = {a8.slc(c9_q, 160+i*10, 10)};")
    for g in range(4):
        lines.append(f"  wire [3:0] amx_q9_{g} = {a8.slc(c9_q, 320+g*4, 4)};")
        for b in range(10):
            lines.append(f"  wire dlb9_{g}_{b}; BUFx4_ASAP7_75t_SL u_dlb9_{g}_{b} (.A({c9_q[336+g*10+b]}), .Y(dlb9_{g}_{b}));")
            lines.append(f"  wire dpb9_{g}_{b}; BUFx4_ASAP7_75t_SL u_dpb9_{g}_{b} (.A({c9_q[376+g*10+b]}), .Y(dpb9_{g}_{b}));")
        lines.append(f"  wire [9:0] delta_q9_{g} = {{{', '.join(f'dlb9_{g}_{b}' for b in range(9, -1, -1))}}};")
        lines.append(f"  wire [9:0] delta_p1_q9_{g} = {{{', '.join(f'dpb9_{g}_{b}' for b in range(9, -1, -1))}}};")

    # S10: SINGLE 10b Carry-Select add for BOTH freq_out and cdf_out! (~215 ps!)
    for i in range(16):
        g = i // 4
        lines.append(f"  wire [9:0] fadd_s10_{i} = (amx_q9_{g} == 4'd{i}) ? delta_p1_q9_{g} : 10'd1;")
        emit_fast_add(lines, f"rf_q9_{i}", f"fadd_s10_{i}", 10, f"f_s10_{i}", f"s10f_{i}")
        if i == 0:
            lines.append("  wire [9:0] cdf_s10_0 = 10'd0;")
        else:
            lines.append(f"  wire [9:0] cadd_s10_{i} = (4'd{i} > amx_q9_{g}) ? delta_q9_{g} : 10'd0;")
            emit_fast_add(lines, f"bcdf_q9_{i}", f"cadd_s10_{i}", 10, f"cdf_s10_{i}", f"s10c_{i}")
    c10_in = [f"f_s10_{i}[{b}]" for i in range(16) for b in range(10)] + [f"cdf_s10_{i}[{b}]" for i in range(16) for b in range(10)]
    c10_q, _ = a8.pack_tcff_direct_clk(lines, c10_in, "c10")
    for idx in range(160):
        lines.append(f"  assign freq_out[{idx}] = {c10_q[idx]}; assign cdf_out[{idx}] = {c10_q[160+idx]};")
    lines.append("endmodule")
    rtl_p = wdir / f"{name}_rtl.v"
    rtl_p.write_text("\n".join(lines) + "\n")

    # Bit-exact 64-vector testbench (11-stage pipeline -> check at t - 10)
    rng = random.Random(102411)
    def p160(a):
        v = 0
        for i, x in enumerate(a): v |= (x & 0x3FF) << (i*10)
        return v
    def p96(a):
        v = 0
        for i, x in enumerate(a): v |= (x & 0x3F) << (i*6)
        return v
    vecs = [[0]*16, [-32]*16, [31]*16, [31]+[-32]*15, [-32]*15+[31]] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(59)]
    golds = [golden_softmax_m1024(v) for v in vecs]
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0; reg [95:0] logits_in=0; wire [159:0] freq_out, cdf_out; integer errs=0;",
        f"  {name} dut(.clk(clk),.logits_in(logits_in),.freq_out(freq_out),.cdf_out(cdf_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
    ]
    for t in range(len(vecs) + 11):
        tb.append(f"    logits_in = 96'h{(p96(vecs[t]) if t < len(vecs) else 0):024x}; step;")
        ci = t - 10
        if 0 <= ci < len(golds):
            fg, cg = golds[ci]
            tb.append(f"    if (freq_out !== 160'h{p160(fg):040x} || cdf_out !== 160'h{p160(cg):040x}) begin $display(\"SM1024 ERR %0d\", {ci}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    return {"name": name, "rtl": rtl_p, "tb": tb_p, "n_stages": 11, "alpha": 0.25, "die_um": 64.260, "setup_per": 290.0, "cts_per": 320.0, "cts_sz": 24, "cts_diam": 40}


def gen_tans_p8_m1024(wdir: Path):
    name = "blk_tans4b_p8_m1024"
    lines = [
        f"module {name} (",
        "  input wire clk, input wire rst_n, input wire mode_dec,",
        "  input wire [3:0] stream_id, input wire [3:0] sym_in, input wire [11:0] in_bits,",
        "  input wire [159:0] freq_in, input wire [159:0] cdf_in,",
        "  output wire [3:0] sym_out, output wire [11:0] out_bits,",
        "  output wire [1:0] out_nchunks, output wire [1:0] need_nchunks, output wire [15:0] state_out",
        ");",
    ]
    lines.append("  wire [15:0] st_q [0:15]; wire [15:0] st_d [0:15];")
    st_d_w = [f"st_d[{s}][{b}]" for s in range(16) for b in range(16)]
    st_q_w, _ = a8.pack_tcff_direct_clk(lines, st_d_w, "cst")
    for s in range(16): lines.append(f"  assign st_q[{s}] = {a8.slc(st_q_w, s*16, 16)};")
    for i in range(16): lines.append(f"  wire [9:0] fr_{i} = freq_in[{i*10+9}:{i*10}]; wire [9:0] cd_{i} = cdf_in[{i*10+9}:{i*10}];")

    # S1: 16:1 state read + 4x BUFx4 on slot[9:0] + parallel 5b hi/lo 10-bit CDF search + 4x4 tree prio -> act_sym!
    lines.append("  reg [15:0] s_cur; always @(*) case (stream_id)")
    for s in range(16): lines.append(f"    4'd{s}: s_cur = st_q[{s}];")
    lines.append("  endcase")
    for g in range(4):
        for b in range(10):
            lines.append(f"  wire slb_{g}_{b}; BUFx4_ASAP7_75t_SL u_slb_{g}_{b} (.A(s_cur[{b}]), .Y(slb_{g}_{b}));")
        lines.append(f"  wire [9:0] slot_{g} = {{{', '.join(f'slb_{g}_{b}' for b in range(9, -1, -1))}}};")
    for i in range(16):
        g = i // 4
        lines.append(
            f"  wire ge_{i} = (slot_{g}[9:5] > cd_{i}[9:5]) || ((slot_{g}[9:5] == cd_{i}[9:5]) && (slot_{g}[4:0] >= cd_{i}[4:0]));"
        )
    # 4x4 balanced parallel priority tree (half the depth of 15-deep if/else if!)
    for g in range(4):
        b = 4 * g
        lines.append(f"  wire gany_{g} = ge_{b+3} | ge_{b+2} | ge_{b+1} | ge_{b};")
        lines.append(f"  wire [1:0] gidx_{g} = ge_{b+3} ? 2'd3 : (ge_{b+2} ? 2'd2 : (ge_{b+1} ? 2'd1 : 2'd0));")
    lines.append("  wire [3:0] dec_sym_s1 = gany_3 ? {2'd3, gidx_3} : (gany_2 ? {2'd2, gidx_2} : (gany_1 ? {2'd1, gidx_1} : {2'd0, gidx_0}));")
    lines.append("  wire [3:0] act_sym_s1 = mode_dec ? dec_sym_s1 : sym_in;")
    ib_in = a8.input_hold_buf(
        lines,
        ["mode_dec", "rst_n"] + [f"stream_id[{b}]" for b in range(4)] + [f"in_bits[{b}]" for b in range(12)]
        + [f"freq_in[{b}]" for b in range(160)] + [f"cdf_in[{b}]" for b in range(160)],
        "t1i",
    )
    # c1 layout:
    #   [0]=mode, [1]=rstn, [2..5]=sid(4), [6..17]=in_bits(12), [18..33]=4x act_sym(4), [34..49]=s_cur(16),
    #   [50..209]=freq(160), [210..369]=cdf(160)
    c1_in = ib_in[:18] + [f"act_sym_s1[{b}]" for _ in range(4) for b in range(4)] + [f"s_cur[{b}]" for b in range(16)] + ib_in[18:]
    c1_q, _ = a8.pack_tcff_direct_clk(lines, c1_in, "c1")
    lines.append(f"  wire mode_q1={c1_q[0]};")
    for k, off in enumerate([18, 22, 26, 30]):
        for b in range(4):
            lines.append(f"  wire sym1_{k}_{b}; BUFx2_ASAP7_75t_SL u_sym1_{k}_{b} (.A({c1_q[off+b]}), .Y(sym1_{k}_{b}));")
        lines.append(f"  wire [3:0] sym_q1_{k} = {{sym1_{k}_3, sym1_{k}_2, sym1_{k}_1, sym1_{k}_0}};")
    for b in range(16):
        lines.append(f"  wire scb1_{b}; BUFx4_ASAP7_75t_SL u_scb1_{b} (.A({c1_q[34+b]}), .Y(scb1_{b}));")
    lines.append(f"  wire [15:0] scur_q1 = {{{', '.join(f'scb1_{b}' for b in range(15, -1, -1))}}};")
    for i in range(16): lines.append(f"  wire [9:0] fr_q1_{i}={a8.slc(c1_q,50+i*10,10)}; wire [9:0] cd_q1_{i}={a8.slc(c1_q,210+i*10,10)};")

    # S2: Split 5b+5b 16:1 muxes (4x dedicated sym_q1!) + parallel 5b hi/lo compare -> ZERO fanout bottleneck!
    lines.append("  reg [4:0] f_lo_s2; always @(*) case (sym_q1_0)")
    for i in range(16): lines.append(f"    4'd{i}: f_lo_s2 = fr_q1_{i}[4:0];")
    lines.append("  endcase")
    lines.append("  reg [4:0] f_hi_s2; always @(*) case (sym_q1_1)")
    for i in range(16): lines.append(f"    4'd{i}: f_hi_s2 = fr_q1_{i}[9:5];")
    lines.append("  endcase")
    lines.append("  wire [9:0] f_s2 = {f_hi_s2, f_lo_s2};")
    lines.append("  reg [4:0] c_lo_s2; always @(*) case (sym_q1_2)")
    for i in range(16): lines.append(f"    4'd{i}: c_lo_s2 = cd_q1_{i}[4:0];")
    lines.append("  endcase")
    lines.append("  reg [4:0] c_hi_s2; always @(*) case (sym_q1_3)")
    for i in range(16): lines.append(f"    4'd{i}: c_hi_s2 = cd_q1_{i}[9:5];")
    lines.append("  endcase")
    lines.append("  wire [9:0] c_s2 = {c_hi_s2, c_lo_s2};")
    lines.append("  wire eren2_s2 = (!mode_q1) && (~|f_hi_s2) && (!f_lo_s2[4]) && (scur_q1[15:12] >= f_lo_s2[3:0]);")
    lines.append("  wire e1_hi_gt = (scur_q1[15:11] > f_hi_s2); wire e1_hi_eq = (scur_q1[15:11] == f_hi_s2); wire e1_lo_ge = (scur_q1[10:6] >= f_lo_s2);")
    lines.append("  wire eren1_raw_s2 = (!mode_q1) && (e1_hi_gt || (e1_hi_eq && e1_lo_ge));")
    lines.append("  wire [1:0] ecnt_s2 = eren2_s2 ? 2'd2 : (eren1_raw_s2 ? 2'd1 : 2'd0);")
    lines.append("  wire [15:0] sren_s2 = eren2_s2 ? {12'd0, scur_q1[15:12]} : (eren1_raw_s2 ? {6'd0, scur_q1[15:6]} : scur_q1);")
    lines.append("  wire [11:0] eob_s2 = scur_q1[11:0];")
    lines.append("  wire [9:0] drem_s2 = scur_q1[9:0] - c_s2;")
    # c2 layout:
    #   [0..21]=mode(1)+rstn(1)+sid(4)+ib(12)+sym(4)=22b, [22..27]=dq(6)=scur[15:10],
    #   [28..37]=f(10), [38..47]=c(10), [48..63]=sren(16), [64..65]=ecnt(2), [66..77]=eob(12), [78..87]=drem(10)
    b2 = list(c1_q[:18]) + [f"sym1_0_{b}" for b in range(4)] + list(c1_q[44:50])  # 22 + 6 = 28b
    c2_in = b2 + [f"f_s2[{b}]" for b in range(10)] + [f"c_s2[{b}]" for b in range(10)] + [f"sren_s2[{b}]" for b in range(16)] + ["ecnt_s2[0]", "ecnt_s2[1]"] + [f"eob_s2[{b}]" for b in range(12)] + [f"drem_s2[{b}]" for b in range(10)]
    c2_q, _ = a8.pack_tcff_direct_clk(lines, c2_in, "c2")
    for b in range(10):
        lines.append(f"  wire fb2_{b}; BUFx4_ASAP7_75t_SL u_fb2_{b} (.A({c2_q[28+b]}), .Y(fb2_{b}));")
    lines.append(f"  wire [9:0] f_q2 = {{{', '.join(f'fb2_{b}' for b in range(9, -1, -1))}}};")
    lines.append(f"  wire [15:0] sren_q2={a8.slc(c2_q,48,16)};")

    # S3: Direct priority idx[6:0] (ZERO f_q2 barrel shifter!) + 128-entry REC_128 + snorm[12:0] (~270 ps)
    lines.append("  reg [3:0] shk_s3; reg [6:0] ridx_s3; always @(*) begin")
    lines.append("    if      (f_q2[9]) begin shk_s3 = 4'd0; ridx_s3 = f_q2[8:2]; end")
    lines.append("    else if (f_q2[8]) begin shk_s3 = 4'd1; ridx_s3 = f_q2[7:1]; end")
    lines.append("    else if (f_q2[7]) begin shk_s3 = 4'd2; ridx_s3 = f_q2[6:0]; end")
    lines.append("    else if (f_q2[6]) begin shk_s3 = 4'd3; ridx_s3 = {f_q2[5:0], 1'b0}; end")
    lines.append("    else if (f_q2[5]) begin shk_s3 = 4'd4; ridx_s3 = {f_q2[4:0], 2'd0}; end")
    lines.append("    else if (f_q2[4]) begin shk_s3 = 4'd5; ridx_s3 = {f_q2[3:0], 3'd0}; end")
    lines.append("    else if (f_q2[3]) begin shk_s3 = 4'd6; ridx_s3 = {f_q2[2:0], 4'd0}; end")
    lines.append("    else if (f_q2[2]) begin shk_s3 = 4'd7; ridx_s3 = {f_q2[1:0], 5'd0}; end")
    lines.append("    else if (f_q2[1]) begin shk_s3 = 4'd8; ridx_s3 = {f_q2[0], 6'd0}; end")
    lines.append("    else              begin shk_s3 = 4'd9; ridx_s3 = 7'd0; end end")
    lines.append("  reg [7:0] rec_s3; always @(*) case (ridx_s3)")
    for idx, val in enumerate(REC_128): lines.append(f"    7'd{idx}: rec_s3 = 8'd{val};")
    lines.append("  endcase")
    lines.append("  wire [15:0] sren_sh_s3 = sren_q2 << shk_s3;")
    lines.append("  wire [12:0] snorm_s3 = sren_sh_s3[15:3];")
    # c3 layout: [0..87]=c2_q[:88], [88..100]=snorm_lo(13), [101..113]=snorm_hi(13), [114..121]=rec(8)
    c3_in = list(c2_q[:88]) + [f"snorm_s3[{b}]" for b in range(13)] + [f"snorm_s3[{b}]" for b in range(13)] + [f"rec_s3[{b}]" for b in range(8)]
    c3_q, _ = a8.pack_tcff_direct_clk(lines, c3_in, "c3")
    for b in range(6):
        lines.append(f"  wire dqb3_{b}; BUFx4_ASAP7_75t_SL u_dqb3_{b} (.A({c3_q[22+b]}), .Y(dqb3_{b}));")
    lines.append(f"  wire [5:0] dq_q3 = {{{', '.join(f'dqb3_{b}' for b in range(5, -1, -1))}}};")
    for b in range(10):
        lines.append(f"  wire fb3_{b}; BUFx4_ASAP7_75t_SL u_fb3_{b} (.A({c3_q[28+b]}), .Y(fb3_{b}));")
    lines.append(f"  wire [9:0] f_q3 = {{{', '.join(f'fb3_{b}' for b in range(9, -1, -1))}}};")
    for b in range(13):
        lines.append(f"  wire snlo3_{b}; BUFx4_ASAP7_75t_SL u_snlo3_{b} (.A({c3_q[88+b]}), .Y(snlo3_{b}));")
        lines.append(f"  wire snhi3_{b}; BUFx4_ASAP7_75t_SL u_snhi3_{b} (.A({c3_q[101+b]}), .Y(snhi3_{b}));")
    lines.append(f"  wire [12:0] snorm_q3_lo = {{{', '.join(f'snlo3_{b}' for b in range(12, -1, -1))}}};")
    lines.append(f"  wire [12:0] snorm_q3_hi = {{{', '.join(f'snhi3_{b}' for b in range(12, -1, -1))}}};")
    for b in range(8):
        lines.append(f"  wire recb3_{b}; BUFx4_ASAP7_75t_SL u_recb3_{b} (.A({c3_q[114+b]}), .Y(recb3_{b}));")
    lines.append("  wire [7:0] rec_q3 = {recb3_7, recb3_6, recb3_5, recb3_4, recb3_3, recb3_2, recb3_1, recb3_0};")

    # S4: Split 13x4 enc CSA partial products + split 6x5 dec CSA partial products (~250 ps!)
    lines.append("  wire [3:0] reclo_q3 = rec_q3[3:0]; wire [3:0] rechi_q3 = rec_q3[7:4];")
    lines.append("  wire [4:0] flo_q3 = f_q3[4:0]; wire [4:0] fhi_q3 = f_q3[9:5];")
    emit_mul_csa(lines, "snorm_q3_lo", 13, "reclo_q3", 4, 17, "qlo_s4", "t4qlo")
    emit_mul_csa(lines, "snorm_q3_hi", 13, "rechi_q3", 4, 17, "qhi_s4", "t4qhi")
    emit_mul_csa(lines, "dq_q3", 6, "flo_q3", 5, 11, "dlo_s4", "t4dlo")
    emit_mul_csa(lines, "dq_q3", 6, "fhi_q3", 5, 11, "dhi_s4", "t4dhi")
    # Pass forward: [0..21] (22b) + [28..87] (60b) = 82b!
    # c4 layout:
    #   [0..21]=mode,rstn,sid(4),ib(12),sym(4); [22..31]=f(10); [32..41]=c(10); [42..57]=sren(16);
    #   [58..59]=ecnt(2); [60..71]=eob(12); [72..81]=drem(10);
    #   [82..98]=qlo(17); [99..115]=qhi(17); [116..126]=dlo(11); [127..137]=dhi(11)
    b4 = list(c3_q[:22]) + list(c3_q[28:88])
    c4_in = b4 + [f"qlo_s4[{b}]" for b in range(17)] + [f"qhi_s4[{b}]" for b in range(17)] + [f"dlo_s4[{b}]" for b in range(11)] + [f"dhi_s4[{b}]" for b in range(11)]
    c4_q, _ = a8.pack_tcff_direct_clk(lines, c4_in, "c4")
    lines.append(f"  wire [9:0] drem_q4={a8.slc(c4_q,72,10)}; wire [16:0] qlo_q4={a8.slc(c4_q,82,17)}; wire [16:0] qhi_q4={a8.slc(c4_q,99,17)};")
    lines.append(f"  wire [10:0] dlo_q4={a8.slc(c4_q,116,11)}; wire [10:0] dhi_q4={a8.slc(c4_q,127,11)};")

    # S5: Carry-Select pq_s5[20:0] -> q0[5:0] AND CSA+Carry-Select sdec[15:0] (~255 ps!)
    emit_fast_add(lines, "{4'd0, qlo_q4}", "{qhi_q4, 4'd0}", 21, "pq_s5", "t5pq")
    lines.append("  wire [5:0] q0_s5 = pq_s5[19:14];")
    emit_csa_sum(lines, ["{5'd0, dlo_q4}", "{dhi_q4, 5'd0}", "{6'd0, drem_q4}"], 16, "sdec_s5", "t5sd")
    # c5 layout: [0..71]=c4_q[:72], [72..77]=q0(6), [78..93]=sdec(16)
    c5_in = list(c4_q[:72]) + [f"q0_s5[{b}]" for b in range(6)] + [f"sdec_s5[{b}]" for b in range(16)]
    c5_q, _ = a8.pack_tcff_direct_clk(lines, c5_in, "c5")
    lines.append(f"  wire mode_q5={c5_q[0]}; wire [11:0] ib_q5={a8.slc(c5_q,6,12)}; wire [15:0] sdec_q5={a8.slc(c5_q,78,16)};")
    for b in range(10):
        lines.append(f"  wire fb5_{b}; BUFx6f_ASAP7_75t_SL u_fb5_{b} (.A({c5_q[22+b]}), .Y(fb5_{b}));")
    lines.append(f"  wire [9:0] f_q5 = {{{', '.join(f'fb5_{b}' for b in range(9, -1, -1))}}};")
    for b in range(6):
        lines.append(f"  wire q0b5_{b}; BUFx6f_ASAP7_75t_SL u_q0b5_{b} (.A({c5_q[72+b]}), .Y(q0b5_{b}));")
    lines.append(f"  wire [5:0] q0_q5 = {{{', '.join(f'q0b5_{b}' for b in range(5, -1, -1))}}};")

    # S6: Explicit 6-term 11-bit Wallace CSA for q0*f (lower 11b!) + 2-chunk/1-chunk decode renorm (~240 ps!)
    emit_mul_csa(lines, "f_q5", 10, "q0_q5", 6, 11, "q0f11_s6", "t6q0f")
    lines.append("  wire dneed2_s6 = mode_q5 && (~|sdec_q5[15:4]);")
    lines.append("  wire dneed1_s6 = mode_q5 && (!dneed2_s6) && (~|sdec_q5[15:10]);")
    lines.append("  wire [1:0] dcnt_s6 = dneed2_s6 ? 2'd2 : (dneed1_s6 ? 2'd1 : 2'd0);")
    lines.append("  wire [15:0] s_dec_s6 = dneed2_s6 ? {sdec_q5[3:0], ib_q5} : (dneed1_s6 ? {sdec_q5[9:0], ib_q5[5:0]} : sdec_q5);")
    # Pass forward: mode(1)+rstn(1)+sid(4)=6, sym(4)=18..21, f(10)=22..31, c(10)=32..41, sren11(11)=42..52, ecnt(2)=58..59, eob(12)=60..71, q0(6)=72..77
    b6 = list(c5_q[:6]) + list(c5_q[18:53]) + list(c5_q[58:78])
    c6_in = b6 + [f"q0f11_s6[{b}]" for b in range(11)] + ["dcnt_s6[0]", "dcnt_s6[1]"] + [f"s_dec_s6[{b}]" for b in range(16)]
    c6_q, _ = a8.pack_tcff_direct_clk(lines, c6_in, "c6")
    lines.append(f"  wire rstn_q6={c6_q[1]}; wire [3:0] sid_q6={a8.slc(c6_q,2,4)};")
    lines.append(f"  wire [9:0] f_q6={a8.slc(c6_q,10,10)}; wire [10:0] sren11_q6={a8.slc(c6_q,30,11)};")
    lines.append(f"  wire [5:0] q0_q6={a8.slc(c6_q,55,6)}; wire [10:0] q0f11_q6={a8.slc(c6_q,61,11)};")

    # S7: Parallel speculative 11-bit mod-2048 fixup (r0 & r1_11 in parallel, fix == !r1_11[10]!) + 1-hot sid_oh_s7[15:0]! (~250 ps!)
    lines.append("  wire [10:0] r0_s7 = sren11_q6 - q0f11_q6;")
    lines.append("  wire [10:0] n_q0f11_q6 = ~q0f11_q6; wire [10:0] n_f11_q6 = ~{1'b0, f_q6};")
    emit_csa_sum(lines, ["sren11_q6", "n_q0f11_q6", "n_f11_q6", "11'd2"], 11, "r1_s7", "t7r1")
    lines.append("  wire fix_s7 = !r1_s7[10];")
    lines.append("  wire [5:0] q0p1_s7 = q0_q6 + 6'd1;")
    lines.append("  wire [5:0] q_fin_s7 = fix_s7 ? q0p1_s7 : q0_q6;")
    lines.append("  wire [9:0] r_fin_s7 = fix_s7 ? r1_s7[9:0] : r0_s7[9:0];")
    for s in range(16):
        lines.append(f"  wire sid_oh_s7_{s} = rstn_q6 && (sid_q6 == 4'd{s});")
    # c7 layout:
    #   [0]=mode, [1..16]=sid_oh(16), [17..20]=sym(4), [21..32]=eob(12), [33..34]=ecnt(2), [35..36]=dcnt(2),
    #   [37..46]=c(10), [47..62]=sdec(16), [63..68]=q_fin(6), [69..78]=r_fin(10)
    c7_in = (
        [c6_q[0]]
        + [f"sid_oh_s7_{s}" for s in range(16)]
        + list(c6_q[6:10]) + list(c6_q[43:55]) + list(c6_q[41:43]) + list(c6_q[72:74])
        + list(c6_q[20:30]) + list(c6_q[74:90])
        + [f"q_fin_s7[{b}]" for b in range(6)]
        + [f"r_fin_s7[{b}]" for b in range(10)]
    )
    c7_q, _ = a8.pack_tcff_direct_clk(lines, c7_in, "c7")
    lines.append(f"  wire mode_q7; BUFx4_ASAP7_75t_SL u_mq7 (.A({c7_q[0]}), .Y(mode_q7));")
    lines.append(f"  wire [9:0] c_q7={a8.slc(c7_q,37,10)}; wire [15:0] sdec_q7={a8.slc(c7_q,47,16)};")
    lines.append(f"  wire [5:0] q_fin_q7={a8.slc(c7_q,63,6)}; wire [9:0] r_fin_q7={a8.slc(c7_q,69,10)};")

    # S8: Carry-Select 10-bit s_enc = {q_fin, r_fin+c} + s_nxt + 4-group BUFx4 -> 1-hot 16-stream st_d writeback!
    emit_fast_add(lines, "r_fin_q7", "c_q7", 10, "slot_enc_s8", "t8se")
    lines.append("  wire [15:0] s_enc_s8 = {q_fin_q7, slot_enc_s8};")
    lines.append("  wire [15:0] s_nxt_s8 = mode_q7 ? sdec_q7 : s_enc_s8;")
    for g in range(4):
        for b in range(16):
            lines.append(f"  wire snb_{g}_{b}; BUFx4_ASAP7_75t_SL u_snb_{g}_{b} (.A(s_nxt_s8[{b}]), .Y(snb_{g}_{b}));")
    for s in range(16):
        g = s // 4
        sn_vec = "{" + ", ".join(f"snb_{g}_{b}" for b in range(15, -1, -1)) + "}"
        lines.append(f"  assign st_d[{s}] = (!rst_n) ? 16'd1024 : ({c7_q[1+s]} ? {sn_vec} : st_q[{s}]);")
    # c8: sym(4) + eob(12) + ecnt(2) + dcnt(2) + s_nxt(16) = 36b
    c8_in = list(c7_q[17:37]) + [f"s_nxt_s8[{b}]" for b in range(16)]
    c8_q, _ = a8.pack_tcff_direct_clk(lines, c8_in, "c8")
    for b in range(4):  lines.append(f"  assign sym_out[{b}] = {c8_q[b]};")
    for b in range(12): lines.append(f"  assign out_bits[{b}] = {c8_q[4+b]};")
    for b in range(2):  lines.append(f"  assign out_nchunks[{b}] = {c8_q[16+b]}; assign need_nchunks[{b}] = {c8_q[18+b]};")
    for b in range(16): lines.append(f"  assign state_out[{b}] = {c8_q[20+b]};")
    lines.append("endmodule")
    rtl_p = wdir / f"{name}_rtl.v"
    rtl_p.write_text("\n".join(lines) + "\n")

    # Bit-exact 16-stream lossless encode -> decode round-trip testbench (512 ops = 256 enc + 256 dec!)
    rng = random.Random(102408)
    def p160(a):
        v = 0
        for i, x in enumerate(a): v |= (x & 0x3FF) << (i*10)
        return v
    N_R = 16
    dists = [golden_softmax_m1024([rng.randint(-32, 31) for _ in range(16)]) for _ in range(N_R)]
    syms  = [[rng.randint(0, 15) for _ in range(16)] for _ in range(N_R)]
    st = [1024]*16; bufs = [[] for _ in range(16)]; enc_in = []; enc_exp = []
    for r in range(N_R):
        fr, cd = dists[r]
        for s in range(16):
            sy = syms[r][s]; f, c = fr[sy], cd[sy]; sc = st[s]
            if sc >= (f << 12):
                oc = 2; ob = sc & 0xFFF; bufs[s].append(sc & 0x3F); bufs[s].append((sc >> 6) & 0x3F); sr = sc >> 12
            elif sc >= (f << 6):
                oc = 1; ob = sc & 0x3F; bufs[s].append(sc & 0x3F); sr = sc >> 6
            else:
                oc = 0; ob = 0; sr = sc
            k = 9 - (f.bit_length() - 1); fn = f << k; idx = (fn - 512) >> 2
            q0 = (((sr << k) >> 3) * REC_128[idx]) >> 14
            r0 = sr - q0 * f
            if r0 >= f: q0 += 1; r0 -= f
            sn = (q0 << 10) + r0 + c; st[s] = sn
            enc_in.append((fr, cd, s, sy)); enc_exp.append((oc, ob, sn))
    dec_in, dec_exp = [], []
    for r in range(N_R - 1, -1, -1):
        fr, cd = dists[r]
        for s in range(16):
            sc = st[s]; slot = sc & 0x3FF; dsy = 0
            for i in range(15, -1, -1):
                if slot >= cd[i]: dsy = i; break
            assert dsy == syms[r][s]
            f, c = fr[dsy], cd[dsy]
            sdec = (sc >> 10) * f + (slot - c)
            if sdec < 16:
                dc = 2; hi6 = bufs[s].pop(); lo6 = bufs[s].pop(); ib = (hi6 << 6) | lo6; sn = (sdec << 12) | ib
            elif sdec < 1024:
                dc = 1; lo6 = bufs[s].pop(); ib = lo6; sn = (sdec << 6) | lo6
            else:
                dc = 0; ib = 0; sn = sdec
            st[s] = sn; dec_in.append((fr, cd, s, ib)); dec_exp.append((dsy, dc, sn))
    assert st == [1024]*16 and all(len(b) == 0 for b in bufs)

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, mode_dec=0; reg [3:0] stream_id=0, sym_in=0; reg [11:0] in_bits=0;",
        "  reg [159:0] freq_in=0, cdf_in=0; wire [3:0] sym_out; wire [11:0] out_bits;",
        "  wire [1:0] out_nchunks, need_nchunks; wire [15:0] state_out; integer errs=0;",
        f"  {name} dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_nchunks(out_nchunks),.need_nchunks(need_nchunks),.state_out(state_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
        "    rst_n=0; step; step; step; rst_n=1;",
    ]
    all_ops = [("E", fr, cd, s, sy, 0, exp) for (fr, cd, s, sy), exp in zip(enc_in, enc_exp)] + [
        ("D", fr, cd, s, 0, ib, exp) for (fr, cd, s, ib), exp in zip(dec_in, dec_exp)
    ]
    for t in range(len(all_ops) + 8):
        if t < len(all_ops):
            kind, fr, cd, s, sy, ib, _ = all_ops[t]
            md = 0 if kind == "E" else 1
            tb.append(f"    mode_dec=1'b{md}; stream_id=4'd{s}; sym_in=4'd{sy}; in_bits=12'd{ib}; freq_in=160'h{p160(fr):040x}; cdf_in=160'h{p160(cd):040x}; step;")
        else:
            tb.append("    mode_dec=1'b0; stream_id=4'd0; sym_in=4'd0; in_bits=12'd0; step;")
        ci = t - 7
        if 0 <= ci < len(all_ops):
            kind, _, _, _, _, _, exp = all_ops[ci]
            if kind == "E":
                oc, ob, sn = exp
                ob_chk = f"(out_bits !== 12'd{ob})" if oc == 2 else (f"(out_bits[5:0] !== 6'd{ob})" if oc == 1 else "1'b0")
                tb.append(f"    if (out_nchunks !== 2'd{oc} || {ob_chk} || state_out !== 16'd{sn}) begin $display(\"ENC1024 ERR %0d got=(%0d,%0d,%0d) exp=(%0d,%0d,%0d)\", {ci}, out_nchunks, out_bits, state_out, {oc}, {ob}, {sn}); errs=errs+1; end")
            else:
                dsy, dc, sn = exp
                tb.append(f"    if (sym_out !== 4'd{dsy} || need_nchunks !== 2'd{dc} || state_out !== 16'd{sn}) begin $display(\"DEC1024 ERR %0d got=(%0d,%0d,%0d) exp=(%0d,%0d,%0d)\", {ci}, sym_out, need_nchunks, state_out, {dsy}, {dc}, {sn}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    return {"name": name, "rtl": rtl_p, "tb": tb_p, "n_stages": 8, "alpha": 0.25, "die_um": 37.800, "setup_per": 270.0, "cts_per": 300.0, "cts_sz": 14, "cts_diam": 35}


def make_no_xp33_comb_lib(dst: Path) -> Path:
    """Filter out the 10 un-resizable *xp33* cells from COMB_SL so Yosys abc maps only to fast resizable cells."""
    lines = Path(a8.COMB_SL).read_text().splitlines(keepends=True)
    out = []
    skip = False
    depth = 0
    for ln in lines:
        if not skip:
            m = re.match(r"^\s*cell\s*\(([^)]+)\)", ln)
            if m and "xp33" in m.group(1):
                skip = True
                depth = ln.count("{") - ln.count("}")
                if depth <= 0 and "{" in ln:
                    skip = False
                continue
            out.append(ln)
        else:
            depth += ln.count("{") - ln.count("}")
            if depth <= 0:
                skip = False
    dst.write_text("".join(out))
    return dst


def harden_one(kind: str) -> dict:
    t0 = time.perf_counter()
    du_setup, du_hold = a8.get_dont_use_lists()
    name = "blk_nibble_softmax_p11_m1024" if kind == "softmax" else "blk_tans4b_p8_m1024"
    wdir = OUT_ROOT / name
    wdir.mkdir(parents=True, exist_ok=True)
    info = gen_softmax_p11_m1024(wdir) if kind == "softmax" else gen_tans_p8_m1024(wdir)
    comb_no33 = make_no_xp33_comb_lib(wdir / "comb_sl_no_xp33.lib")

    mapped_v = wdir / f"{name}_mapped.v"
    routed_v = wdir / f"{name}_routed.v"
    cts_odb  = wdir / f"{name}_post_cts.odb"
    fin_odb  = wdir / f"{name}.odb"
    def_p    = wdir / f"{name}.def"
    lef_p    = wdir / f"{name}.lef"
    drc_p    = wdir / f"{name}.drc"
    spef_p   = wdir / f"{name}.spef"
    gds_p    = wdir / f"{name}.gds"

    ys_cmds = [
        f"read_liberty -lib {comb_no33}", f"read_liberty -lib {a8.SEQ_SL}", f"read_liberty -lib {a8.UNI_LIB}",
        f"read_verilog {a8.PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {a8.SEQ_SL}", f"abc -liberty {comb_no33} -D 60",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output([a8.YOSYS, "-q", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    pre_errs = a8.verify_netlist(mapped_v, info["tb"], wdir / "sim_pre")
    assert pre_errs == 0, f"{name} pre-PnR verify errs={pre_errs}"
    print(f"  [{name}] Yosys + pre-PnR iverilog BIT-EXACT (0 errs!)", flush=True)

    rlibs = "\n".join(f"read_liberty {l}" for l in a8.SL_TT_LIBS)
    du_s_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_setup)
    du_h_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_hold)
    die_um = info["die_um"]
    core_hi = round(die_um - 2.160, 3)

    s1_tcl = wdir / "run_s1_cts.tcl"
    s1_tcl.write_text(f"""set_thread_count 4
read_lef {a8.TECH_LEF}
read_lef {a8.SC_LEF}
read_lef {a8.UNI_LEF}
{rlibs}
read_verilog {mapped_v}
link_design {name}

{du_s_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_use [get_lib_cells */*xp33_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}

set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}

create_clock -name clk -period {info['setup_per']} [get_ports clk]
set_input_delay 15.0 -clock clk $_data_in
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 20 [current_design]
set_max_transition 280.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -die_area "0 0 {die_um:.3f} {die_um:.3f}" -core_area "2.160 2.160 {core_hi:.3f} {core_hi:.3f}" -site asap7sc7p5t
source {a8.TRACKS}
place_pins -hor_layers M4 -ver_layers M5

global_placement -density 0.72 -timing_driven -routability_driven
detailed_placement

source {a8.SETRC}
estimate_parasitics -placement
repair_timing -setup -max_buffer_percent 25 -max_utilization 88
set_max_transition 150.0 [current_design]
repair_design -max_wire_length 140 -max_utilization 88
repair_timing -setup -slack_margin 15.0 -max_buffer_percent 20 -max_utilization 89
detailed_placement
improve_placement -random_seed 1
detailed_placement
estimate_parasitics -placement
repair_timing -setup -slack_margin 15.0 -max_buffer_percent 15 -max_utilization 89
detailed_placement
check_placement

set_wire_rc -clock -layer M5
configure_cts_characterization -max_slew 35 -max_cap 75
clock_tree_synthesis -root_buf BUFx12_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size {info['cts_sz']} -sink_clustering_max_diameter {info['cts_diam']} -distance_between_buffers 105 -balance_levels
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
exit
""")
    p1 = subprocess.run([a8.OR_BIN, "-no_init", "-exit", str(s1_tcl)], capture_output=True, text=True)
    (wdir / "openroad_s1.log").write_text(p1.stdout + "\n" + p1.stderr)
    assert p1.returncode == 0, f"{name} S1 failed:\n{(p1.stdout+p1.stderr)[-800:]}"

    s2_tcl = wdir / "run_s2_route.tcl"
    s2_tcl.write_text(f"""set_thread_count 4
read_lef {a8.TECH_LEF}
read_lef {a8.SC_LEF}
read_lef {a8.UNI_LEF}
{rlibs}
read_db {cts_odb}

{du_h_tcl}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}
catch {{ set_dont_touch [get_cells -hier clkbuf_*] }}
catch {{ set_dont_touch [get_cells -hier clkload_*] }}

source {a8.SETRC}
set_wire_rc -clock -resistance 3.0e-2 -capacitance 3.2e-1

create_clock -name clk -period {info['cts_per']} [get_ports clk]
set_propagated_clock [all_clocks]
set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}
set_input_delay 140.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]

estimate_parasitics -placement
repair_timing -hold -slack_margin 35.0 -max_buffer_percent 20 -max_utilization 92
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
extract_parasitics -ext_model_file {a8.RCX_RULE}
write_spef {spef_p}

set db [ord::get_db]
set blk [[$db getChip] getBlock]
set die [$blk getDieArea]
set dbu [$blk getDbUnitsPerMicron]
set dw [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set dh [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
set sc 0.0
foreach inst [$blk getInsts] {{ set m [$inst getMaster]; set sc [expr {{$sc + double([$m getWidth])*double([$m getHeight])}}] }}
puts [format "DIE_UM: %.3f %.3f %.3f SC_UM2: %.3f" $dw $dh [expr {{$dw * $dh}}] [expr {{$sc / ($dbu * $dbu)}}]]
exit
""")
    p2 = subprocess.run([a8.OR_BIN, "-no_init", "-exit", str(s2_tcl)], capture_output=True, text=True)
    s2_out = p2.stdout + "\n" + p2.stderr
    (wdir / "openroad_s2.log").write_text(s2_out)
    assert p2.returncode == 0, f"{name} S2 failed:\n{s2_out[-800:]}"

    drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    post_errs = a8.verify_netlist(routed_v, info["tb"], wdir / "sim_post")
    caudit = a8.audit_cells(routed_v)
    m_die = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+SC_UM2:\s+([0-9.]+)", s2_out)
    die_w, die_h, die_area, sc_um2 = float(m_die.group(1)), float(m_die.group(2)), float(m_die.group(3)), float(m_die.group(4))

    ideal_sta = a8.run_ideal_unc_sta(name, routed_v, spef_p, info["alpha"], wdir)
    prop_sta  = a8.run_prop_3corner_sta_and_sdf(name, routed_v, spef_p, info["alpha"], wdir)
    for cname in ("070v_tt", "ff_hold", "050v_tt"):
        txt = (wdir / f"sta_prop_{cname}.log").read_text()
        sec = txt.split("=== SKEW ===")[-1].split("=== SETUP_R2R ===")[0]
        ms = re.search(r"([0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)", sec)
        if ms: prop_sta[cname]["clock_skew_ps"] = round(abs(float(ms.group(3))), 3)

    gds_mb = a8.export_gds(name, def_p, gds_p, wdir)
    res = {
        "name": name, "n_stages": info["n_stages"], "prob_M": 1024, "die_um_target": die_um,
        "die_w_um": die_w, "die_h_um": die_h, "die_area_um2": die_area, "stdcell_area_um2": sc_um2,
        "drc": drc_cnt, "pre_verify_errs": pre_errs, "post_verify_errs": post_errs,
        "cell_audit": caudit, "ideal_unc_sta": ideal_sta, "prop_3corner_sta": prop_sta,
        "gds_mb": gds_mb, "wall_s": round(time.perf_counter() - t0, 1),
    }
    (wdir / "m1024_result.json").write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] {name} | {die_w:.2f}x{die_h:.2f}um ({die_area:.1f}um2, sc={sc_um2:.1f}um2) | DRC={drc_cnt} errs={post_errs} "
        f"| ideal+unc: 0.70V={ideal_sta['slvt_0700_tt']['fmax_ghz']}GHz 0.50V={ideal_sta['slvt_0500_tt']['fmax_ghz']}GHz "
        f"| prop: 0.70V={prop_sta['070v_tt']['fmax_ghz']}GHz(sk={prop_sta['070v_tt']['clock_skew_ps']}ps H_TT={prop_sta['070v_tt']['hold_slack_ps']}ps H_FF={prop_sta['ff_hold']['hold_slack_ps']}ps) "
        f"0.50V={prop_sta['050v_tt']['fmax_ghz']}GHz | ban4={caudit['banned_stack4_cells']} unint_hb={caudit['unintended_hb_cells']} | gds={gds_mb}MB | {res['wall_s']}s",
        flush=True,
    )
    return res


def main():
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(harden_one, k) for k in ("softmax", "tans4b")]
        out = {r["name"]: r for r in (f.result() for f in futs)}
    (OUT_ROOT / "e1_m1024_summary.json").write_text(json.dumps(out, indent=2))
    print(f"ALL_M1024_DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    t0 = time.perf_counter()
    payload = f"cat <<'EOF' > /tmp/run_e1_m1024.py\n{REMOTE_SCRIPT}\nEOF\nPYTHONPATH=/tmp python3 -u /tmp/run_e1_m1024.py\n"
    p = subprocess.run(["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- bash -s"], input=payload, text=True)
    if p.returncode != 0:
        sys.exit(p.returncode)

    raw = subprocess.check_output(
        ["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/repiped_a8_m1024/e1_m1024_summary.json"],
        text=True,
    )
    (RESULTS_DIR / "e1_m1024_summary.json").write_text(raw)

    # Mirror BOTH hardened M=1024 macros cleanly to windows-wsl (leaving M=64 originals untouched!)
    tar_p = subprocess.run(
        ["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- tar -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2 -cf - "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.odb "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.def "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.lef "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.spef "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.drc "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.gds "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024_routed.v "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024_070v_tt.sdf "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024_ff_hold.sdf "
         "repiped_a8_m1024/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024_050v_tt.sdf "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.odb "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.def "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.lef "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.spef "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.drc "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.gds "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024_routed.v "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024_070v_tt.sdf "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024_ff_hold.sdf "
         "repiped_a8_m1024/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024_050v_tt.sdf"],
        capture_output=True, check=True,
    )
    subprocess.run(
        ["ssh", "windows-home", "wsl -d Ubuntu-24.04 -- tar -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked -xf -"],
        input=tar_p.stdout, check=True,
    )
    print(f"[DONE] Mirrored BOTH M=1024 macros ({len(tar_p.stdout)/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
