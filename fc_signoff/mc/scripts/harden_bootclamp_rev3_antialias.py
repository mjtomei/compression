#!/usr/bin/env python3
import collections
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
OUT_ROOT = ROOT / "bootclamp_b2_rev3_antialias"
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
    PHYS / "asap7_supp_seq_0500.lib",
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

OUT_ROOT.mkdir(parents=True, exist_ok=True)
PRIMS_BB_V = OUT_ROOT / "prims_bb.v"
PRIMS_BB_V.write_text("""(* blackbox *) module TCFF_1F_QUAD_CUST (input CLK, input D0, input D1, input D2, input D3, output Q0, output Q1, output Q2, output Q3); endmodule
(* blackbox *) module MIRROR1F_POP7_3_GDS (input X0, input X1, input X2, input X3, input X4, input X5, input X6, output C0, output C1, output C2); endmodule
(* blackbox *) module FA24_2F_CUST (input A, input B, input CI, output SN, output CON); endmodule
(* blackbox *) module DFFHQNx1_ASAP7_75t_SL (input CLK, input D, output QN); endmodule
(* blackbox *) module AND2x2_ASAP7_75t_SL (input A, input B, output Y); endmodule
(* blackbox *) module OR2x2_ASAP7_75t_SL (input A, input B, output Y); endmodule
(* blackbox *) module BUFx2_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module BUFx4_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module BUFx6f_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module BUFx8_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module INVx1_ASAP7_75t_SL (input A, output Y); endmodule
(* blackbox *) module INVx8_ASAP7_75t_SL (input A, output Y); endmodule
""")

SIM_EXTRA_V = OUT_ROOT / "sim_dffhqn.v"
SIM_EXTRA_V.write_text("""`timescale 1ps/1ps
module DFFHQNx1_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  initial QN = 1'b1;
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFHQNx2_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  initial QN = 1'b1;
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFHQNx3_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  initial QN = 1'b1;
  always @(posedge CLK) QN <= ~D;
endmodule
""")


def get_dont_use_lists():
    subvt_txt = (FC_CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+?)_ASAP7_75t_R"?\s*\)', subvt_txt))
    du_setup, du_hold = set(), set()
    for lp in SL_TT_LIBS[:4]:
        for cname in re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+_ASAP7_75t_SL)"?\s*\)', lp.read_text()):
            base = cname.replace("_ASAP7_75t_SL", "")
            if (base not in native_bases) or BANNED_ALL_PAT.match(base):
                du_setup.add(cname)
            if (base not in native_bases) or BANNED_ALL_PAT.match(base):
                du_hold.add(cname)
    return sorted(du_setup), sorted(du_hold)


def reduce_one_fa_level(lines, cols, width, tag):
    new_cols = [list() for _ in range(width)]
    fa_idx, iv_idx = 0, 0
    for c in range(width):
        pos = [w for (w, neg) in cols[c] if not neg]
        neg = [w for (w, neg) in cols[c] if neg]
        for grp, is_n in ((pos, False), (neg, True)):
            while len(grp) >= 3:
                a, b, ci = grp.pop(), grp.pop(), grp.pop()
                sn, con = f"{tag}_s{fa_idx}", f"{tag}_c{fa_idx}"; fa_idx += 1
                lines.append(f"  wire {sn}, {con}; FA24_2F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
                new_cols[c].append((sn, not is_n))
                if c + 1 < width: new_cols[c + 1].append((con, not is_n))
        if len(pos) + len(neg) >= 3:
            if len(pos) >= len(neg):
                while neg:
                    nw = neg.pop(); pw = f"{tag}_mp{iv_idx}"; iv_idx += 1
                    lines.append(f"  wire {pw}; INVx1_ASAP7_75t_SL u_{tag}_miv{iv_idx} (.A({nw}), .Y({pw}));")
                    pos.append(pw)
                while len(pos) >= 3:
                    a, b, ci = pos.pop(), pos.pop(), pos.pop()
                    sn, con = f"{tag}_s{fa_idx}", f"{tag}_c{fa_idx}"; fa_idx += 1
                    lines.append(f"  wire {sn}, {con}; FA24_2F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
                    new_cols[c].append((sn, True))
                    if c + 1 < width: new_cols[c + 1].append((con, True))
            else:
                while pos:
                    pw = pos.pop(); nw = f"{tag}_mn{iv_idx}"; iv_idx += 1
                    lines.append(f"  wire {nw}; INVx1_ASAP7_75t_SL u_{tag}_miv{iv_idx} (.A({pw}), .Y({nw}));")
                    neg.append(nw)
                while len(neg) >= 3:
                    a, b, ci = neg.pop(), neg.pop(), neg.pop()
                    sn, con = f"{tag}_s{fa_idx}", f"{tag}_c{fa_idx}"; fa_idx += 1
                    lines.append(f"  wire {sn}, {con}; FA24_2F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
                    new_cols[c].append((sn, False))
                    if c + 1 < width: new_cols[c + 1].append((con, False))
        for rem in pos: new_cols[c].append((rem, False))
        for rem in neg: new_cols[c].append((rem, True))
    return new_cols


def normalize_polarity(lines, cols, width, tag):
    out = [list() for _ in range(width)]
    iv = 0
    for c in range(width):
        for (w, is_n) in cols[c]:
            if is_n:
                pw = f"{tag}_p{iv}"; iv += 1
                lines.append(f"  wire {pw}; INVx1_ASAP7_75t_SL u_{tag}_iv{iv} (.A({w}), .Y({pw}));")
                out[c].append((pw, False))
            else:
                out[c].append((w, False))
    return out


def pack_tcff_direct_clk(lines, wires, prefix):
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
                qs.append(qw); out_w.append(qw)
            else:
                ds.append("1'b0"); qs.append("")
        qc = ", ".join(f".Q{b}({qs[b]})" for b in range(4))
        lines.append(f"  TCFF_1F_QUAD_CUST u_{prefix}_{q} (.CLK(clk), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), {qc});")
    return out_w, n_q


def gen_u0_bootclamp_rtl(W: list, rtl_path: Path):
    name = "u0_gpu_w1_r0_c0_bootclamp"
    M, K = len(W), len(W[0])  # 96, 48
    ib, ob = 4, 4
    in_signed = True
    shift_amt = 3
    max_in_abs = 1 << (ib - 1)
    max_row_nz = max((sum(1 for w in row if w != 0) for row in W), default=0)
    acc_w = 10 if (max_row_nz * max_in_abs <= 511) else 11
    neg_const = -((1 << (ib - 1)) - 1)
    pos_const = -(1 << (ib - 1))

    lines = [
        f"module {name} (",
        "  input  wire         clk,",
        "  input  wire         rst_n,",
        f"  input  wire [{K*ib-1}:0] x_in,",
        "  input  wire         bist_cap_ref,",
        "  input  wire         bist_cmp,",
        f"  output wire [{M*ob-1}:0] y_out,",
        "  output wire         bist_fail_any",
        ");",
    ]
    active_rows = [m for m in range(M) if any(w != 0 for w in W[m])]

    # Exact same Stage-1 POP7_3 CSE matvec core as u0_gpu_w1_0!
    rem_terms = {m: set((k, int(W[m][k])) for k in range(K) if W[m][k] != 0) for m in active_rows}
    shared_grps = []
    if sum(len(s) for s in rem_terms.values()) > 1200 and len(active_rows) >= 8:
        while True:
            pc = collections.Counter()
            for m in active_rows:
                rl = sorted(rem_terms[m])
                for i in range(len(rl)):
                    for j in range(i + 1, len(rl)):
                        pc[(rl[i], rl[j])] += 1
            if not pc: break
            best_sc, best_grp, best_rows = 0, None, None
            for (a, b), _ in pc.most_common(12):
                c_rows = [m for m in active_rows if a in rem_terms[m] and b in rem_terms[m]]
                grp = [a, b]
                while len(grp) < 7 and len(c_rows) >= 2:
                    cc = collections.Counter()
                    for m in c_rows:
                        for t in rem_terms[m]:
                            if t not in grp: cc[t] += 1
                    if not cc: break
                    bt, bf = cc.most_common(1)[0]
                    if bf < 2: break
                    new_rows = [m for m in c_rows if bt in rem_terms[m]]
                    if len(grp) + 1 >= 5 and len(new_rows) >= 2:
                        use_rows = new_rows[:4]
                        sc = len(grp) * (len(use_rows) - 1)
                        if sc > best_sc:
                            best_sc, best_grp, best_rows = sc, grp + [bt], use_rows
                    grp.append(bt); c_rows = new_rows
            if best_sc < 8 or best_grp is None: break
            shared_grps.append((best_grp, best_rows))
            for m in best_rows:
                for t in best_grp: rem_terms[m].remove(t)

    xp_cnt, xn_cnt = collections.Counter(), collections.Counter()
    for grp, _ in shared_grps:
        for b in range(ib):
            for (k, w) in grp:
                use_n = (w == 1) if (in_signed and b == ib - 1) else (w == -1)
                if use_n: xn_cnt[(k, b)] += 1
                else:     xp_cnt[(k, b)] += 1
    for m in active_rows:
        for b in range(ib):
            for (k, w) in rem_terms[m]:
                use_n = (w == 1) if (in_signed and b == ib - 1) else (w == -1)
                if use_n: xn_cnt[(k, b)] += 1
                else:     xp_cnt[(k, b)] += 1

    xp_w, xn_w = {}, {}
    for k in range(K):
        for b in range(ib):
            idx = k * ib + b
            if xp_cnt[(k, b)] > 0:
                xp_w[(k, b)] = []
                for g in range(max(1, math.ceil(xp_cnt[(k, b)] / 16))):
                    w = f"xp_{k}_{b}_b{g}"
                    lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_xpb_{k}_{b}_{g} (.A(x_in[{idx}]), .Y({w}));")
                    xp_w[(k, b)].append(w)
            if xn_cnt[(k, b)] > 0:
                xn_w[(k, b)] = []
                for g in range(max(1, math.ceil(xn_cnt[(k, b)] / 16))):
                    w = f"xn_{k}_{b}_b{g}"
                    lines.append(f"  wire {w}; INVx8_ASAP7_75t_SL u_xnb_{k}_{b}_{g} (.A(x_in[{idx}]), .Y({w}));")
                    xn_w[(k, b)].append(w)

    st1_w, row_st1_map = [], {m: [] for m in active_rows}
    pop_i, fa1_i = 0, 0
    xp_rr, xn_rr = collections.Counter(), collections.Counter()
    def _pick_x(k, w, b):
        use_n = (w == 1) if (in_signed and b == ib - 1) else (w == -1)
        if use_n:
            arr = xn_w[(k, b)]; sig = arr[xn_rr[(k, b)] % len(arr)]; xn_rr[(k, b)] += 1
        else:
            arr = xp_w[(k, b)]; sig = arr[xp_rr[(k, b)] % len(arr)]; xp_rr[(k, b)] += 1
        return sig

    for grp, rlist in shared_grps:
        for b in range(ib):
            sigs = [_pick_x(k, w, b) for (k, w) in grp]
            while len(sigs) < 7: sigs.append("1'b0")
            b0, b1, b2 = f"p7_{pop_i}_0", f"p7_{pop_i}_1", f"p7_{pop_i}_2"; pop_i += 1
            lines.append(f"  wire {b0}, {b1}, {b2}; MIRROR1F_POP7_3_GDS u_p7_{pop_i} (.X0({sigs[0]}), .X1({sigs[1]}), .X2({sigs[2]}), .X3({sigs[3]}), .X4({sigs[4]}), .X5({sigs[5]}), .X6({sigs[6]}), .C0({b0}), .C1({b1}), .C2({b2}));")
            for off, bw in ((0, b0), (1, b1), (2, b2)):
                if b + off < acc_w:
                    sidx = len(st1_w); st1_w.append(bw)
                    for m in rlist: row_st1_map[m].append((b + off, sidx, False))

    for m in active_rows:
        rterms = sorted(rem_terms[m])
        cols1 = [list() for _ in range(acc_w)]
        for b in range(ib):
            bits = [_pick_x(k, w, b) for (k, w) in rterms]
            p = 0
            while p < len(bits):
                rem = len(bits) - p
                if rem >= 4:
                    grp = bits[p:p+7]; p += len(grp)
                    while len(grp) < 7: grp.append("1'b0")
                    b0, b1, b2 = f"p7_{pop_i}_0", f"p7_{pop_i}_1", f"p7_{pop_i}_2"; pop_i += 1
                    lines.append(f"  wire {b0}, {b1}, {b2}; MIRROR1F_POP7_3_GDS u_p7_{pop_i} (.X0({grp[0]}), .X1({grp[1]}), .X2({grp[2]}), .X3({grp[3]}), .X4({grp[4]}), .X5({grp[5]}), .X6({grp[6]}), .C0({b0}), .C1({b1}), .C2({b2}));")
                    for off, bw in ((0, b0), (1, b1), (2, b2)):
                        if b + off < acc_w: cols1[b + off].append((bw, False))
                elif rem >= 2:
                    grp = bits[p:p+3]; p += len(grp)
                    while len(grp) < 3: grp.append("1'b0")
                    sn, con = f"s1f_{fa1_i}_sn", f"s1f_{fa1_i}_cn"; fa1_i += 1
                    lines.append(f"  wire {sn}, {con}; FA24_2F_CUST u_s1fa_{fa1_i} (.A({grp[0]}), .B({grp[1]}), .CI({grp[2]}), .SN({sn}), .CON({con}));")
                    if b < acc_w: cols1[b].append((sn, True))
                    if b + 1 < acc_w: cols1[b + 1].append((con, True))
                else:
                    if b < acc_w: cols1[b].append((bits[p], False))
                    p += 1
        for col in range(acc_w):
            for (w, is_n) in cols1[col]:
                if w in ("1'b0", "1'b1"): row_st1_map[m].append((col, w, is_n))
                else: row_st1_map[m].append((col, len(st1_w), is_n)); st1_w.append(w)

    st1_q, _ = pack_tcff_direct_clk(lines, st1_w, "c1")
    st1_use_cnt = collections.Counter()
    for m in active_rows:
        for (col, ref, is_n) in row_st1_map[m]:
            if not isinstance(ref, str): st1_use_cnt[ref] += 1
    st1_drv = list(st1_q)
    for idx, cnt in st1_use_cnt.items():
        if cnt > 1:
            bw = f"c1_shb_{idx}"
            lines.append(f"  wire {bw}; BUFx6f_ASAP7_75t_SL u_c1shb_{idx} (.A({st1_q[idx]}), .Y({bw}));")
            st1_drv[idx] = bw

    # STAGE 2
    st2_w, row_st2_map = [], {}
    for m in active_rows:
        cols = [list() for _ in range(acc_w)]
        for (col, ref, is_n) in row_st1_map[m]:
            cols[col].append((ref if isinstance(ref, str) else st1_drv[ref], is_n))
        n_pos = sum(1 for v in W[m] if v == 1)
        n_neg = sum(1 for v in W[m] if v == -1)
        c_u = (neg_const * n_neg + pos_const * n_pos) & ((1 << acc_w) - 1)
        for col in range(acc_w):
            if (c_u >> col) & 1: cols[col].append(("1'b1", False))
        for lvl2 in range(2):
            if max(len(c) for c in cols) <= 4: break
            cols = reduce_one_fa_level(lines, cols, acc_w, f"s2_r{m}_f{lvl2}")
        rmap2 = []
        for col in range(acc_w):
            for (w, is_n) in cols[col]:
                if w in ("1'b0", "1'b1"): rmap2.append((col, w, is_n))
                else: rmap2.append((col, len(st2_w), is_n)); st2_w.append(w)
        row_st2_map[m] = rmap2
    st2_q, _ = pack_tcff_direct_clk(lines, st2_w, "c2")

    # STAGE 3
    st3_w, row_sc_idx = [], {}
    for m in active_rows:
        cols = [list() for _ in range(acc_w)]
        for (col, ref, is_n) in row_st2_map[m]:
            cols[col].append((ref if isinstance(ref, str) else st2_q[ref], is_n))
        lvl = 0
        while (max(len(c) for c in cols) > 3) or (max(len(c) for c in cols) > 2 and lvl < 2):
            cols = reduce_one_fa_level(lines, cols, acc_w, f"s3_r{m}_l{lvl}"); lvl += 1
        cols = normalize_polarity(lines, cols, acc_w, f"s3_r{m}_nm")
        s_idx, c_idx, t_idx = [], [], []
        for col in range(acc_w):
            for arr, pi in ((s_idx, 0), (c_idx, 1), (t_idx, 2)):
                v = cols[col][pi][0] if len(cols[col]) > pi else "1'b0"
                if v in ("1'b0", "1'b1"): arr.append(v)
                else: arr.append(len(st3_w)); st3_w.append(v)
        row_sc_idx[m] = (s_idx, c_idx, t_idx)
    st3_q, _ = pack_tcff_direct_clk(lines, st3_w, "c3")

    # =========================================================================
    # PHYSICAL DUAL-SPEED AT-SPEED SELF-COMPARE FT_BootClamp (ROM-FREE, AVFS-FREE!):
    #   (1) 96x Physical 1-Bit Clamp Latches (DFFHQNx1_ASAP7_75t_SL u_bclamp_ff_0..95)
    #   (2) 384x Physical Output-Zeroing Gates (AND2x2_ASAP7_75t_SL u_bclamp_gate_m_b) gating c4 D inputs!
    #   (3) 96x Parallel 4-Bit Relaxed-Ref Latches (TCFF_1F_QUAD_CUST u_bist_ref_0..95) + 4-bit comparators!
    #       - Phase A (2*T_clk relaxed): bist_cap_ref=1 captures settled golden output ref_y[0..95]
    #       - Phase B (1*T_clk at-speed): toggle ~v -> v -> bist_cmp=1 compares live y_out vs ref_y ->
    #                                     any mismatch sticky-sets u_bclamp_ff_m (QN=0)!
    # =========================================================================
    lines.append("  // --- Dual-Speed At-Speed Self-Compare FT_BootClamp (ZERO ROM, ZERO AVFS!) ---")

    # Forward declare clamp_n_m (QN of DFFHQNx1: 1=unclamped, 0=clamped!)
    for m in range(M):
        lines.append(f"  wire clamp_n_{m};")

    # STAGE 4: CPA + ShiftOnly + ReLU2 + Physical Output-Zeroing AND2x2 Gating BEFORE c4!
    st4_w = []
    out_bit_map = {}
    for m in active_rows:
        s_i, c_i, t_i = row_sc_idx[m]
        sc = "{" + ", ".join(reversed([r if isinstance(r, str) else st3_q[r] for r in s_i])) + "}"
        cc = "{" + ", ".join(reversed([r if isinstance(r, str) else st3_q[r] for r in c_i])) + "}"
        if any(r != "1'b0" for r in t_i):
            tc = "{" + ", ".join(reversed([r if isinstance(r, str) else st3_q[r] for r in t_i])) + "}"
            lines.append(f"  wire signed [{acc_w-1}:0] sum_{m} = {sc} + {cc} + {tc};")
        else:
            lines.append(f"  wire signed [{acc_w-1}:0] sum_{m} = {sc} + {cc};")
        lines.append(f"  wire signed [{acc_w-1}:0] sh_{m} = sum_{m} >>> {shift_amt};")
        lines.append(f"  wire [2:0] relu_{m} = sh_{m}[{acc_w-1}] ? 3'd0 : ((|sh_{m}[{acc_w-2}:3]) ? 3'd7 : sh_{m}[2:0]);")
        lines.append(f"  reg [3:0] r2_{m}; always @(*) case (relu_{m}) 3'd0: r2_{m}=4'd0; 3'd1: r2_{m}=4'd0; 3'd2: r2_{m}=4'd1; 3'd3: r2_{m}=4'd2; 3'd4: r2_{m}=4'd4; 3'd5: r2_{m}=4'd6; 3'd6: r2_{m}=4'd9; default: r2_{m}=4'd12; endcase")
        for b in range(ob):
            gw = f"r2_cl_{m}_{b}"
            lines.append(f"  wire {gw}; (* keep = \"true\" *) AND2x2_ASAP7_75t_SL u_bclamp_gate_{m}_{b} (.A(r2_{m}[{b}]), .B(clamp_n_{m}), .Y({gw}));")
            out_bit_map[(m, b)] = len(st4_w)
            st4_w.append(gw)

    st4_q, _ = pack_tcff_direct_clk(lines, st4_w, "c4")
    for m in range(M):
        for b in range(ob):
            oidx = m * ob + b
            if (m, b) in out_bit_map:
                lines.append(f"  assign y_out[{oidx}] = {st4_q[out_bit_map[(m, b)]]};")
            else:
                lines.append(f"  assign y_out[{oidx}] = 1'b0;")

    # Balanced 6-group control buffer trees for rst_n, bist_cap_ref, bist_cmp (max fanout <= 16!)
    lines.append("  // --- Balanced 6-group BIST control buffers + 96x Dual-Speed Self-Compare + DFFHQNx1 Clamp Latches ---")
    for g in range(6):
        lines.append(f"  wire rstn_g_{g}; BUFx4_ASAP7_75t_SL u_bcrst_buf_{g} (.A(rst_n), .Y(rstn_g_{g}));")
        lines.append(f"  wire bcap_g_{g}; BUFx4_ASAP7_75t_SL u_bccap_buf_{g} (.A(bist_cap_ref), .Y(bcap_g_{g}));")
        lines.append(f"  wire bcmp_g_{g}; BUFx4_ASAP7_75t_SL u_bccmp_buf_{g} (.A(bist_cmp), .Y(bcmp_g_{g}));")

    # 2-bit BIST opcode decode per group (ZERO extra pins, 100% drop-in compatible!):
    #   2'b00: Mission mode   | 2'b10: Phase A (2*T_clk relaxed ref capture + sticky non-zero activity)
    #   2'b01: Phase B (1*T_clk at-speed self-compare) | 2'b11: Phase C (>2*T_clk dead-row anti-aliasing check!)
    for g in range(6):
        lines.append(f"  wire bcap_only_{g} = bcap_g_{g} & (~bcmp_g_{g});")
        lines.append(f"  wire bcmp_only_{g} = bcmp_g_{g} & (~bcap_g_{g});")
        lines.append(f"  wire baa_chk_{g}   = bcap_g_{g} & bcmp_g_{g};")

    for m in range(M):
        g = m // 16
        # 4-bit relaxed golden reference latch (TCFF_1F_QUAD_CUST u_bist_ref_m):
        # Captures y_out[4m+3:4m] when Phase A (bcap_only=1); resets cleanly to 0 when rst_n=0 (0 X!)
        for b in range(4):
            lines.append(f"  wire ref_q_{m}_{b};")
            lines.append(f"  wire ref_m_{m}_{b} = bcap_only_{g} ? y_out[{m*4+b}] : ref_q_{m}_{b};")
            lines.append(f"  wire ref_d_{m}_{b}; (* keep = \"true\" *) AND2x2_ASAP7_75t_SL u_bist_refrst_{m}_{b} (.A(rstn_g_{g}), .B(ref_m_{m}_{b}), .Y(ref_d_{m}_{b}));")
        lines.append(
            f"  (* keep = \"true\" *) TCFF_1F_QUAD_CUST u_bist_ref_{m} "
            f"(.CLK(clk), .D0(ref_d_{m}_0), .D1(ref_d_{m}_1), .D2(ref_d_{m}_2), .D3(ref_d_{m}_3), "
            f".Q0(ref_q_{m}_0), .Q1(ref_q_{m}_1), .Q2(ref_q_{m}_2), .Q3(ref_q_{m}_3));"
        )
        # Sticky non-zero activity latch for catastrophic >2*T_clk dead-row anti-aliasing (0==0 escape fix!):
        # ref_nz_n_m (QN) starts 1 after rst_n=0 ("never seen non-zero"); transitions to 0 once |y_out|!=0 in Phase A!
        lines.append(f"  wire ref_nz_n_{m};")
        lines.append(f"  wire row_nz_{m} = (|y_out[{m*4+3}:{m*4}]);")
        lines.append(f"  wire ref_nz_nxt_{m} = (~ref_nz_n_{m}) | (bcap_only_{g} & row_nz_{m});")
        lines.append(f"  wire ref_nz_d_{m}; (* keep = \"true\" *) AND2x2_ASAP7_75t_SL u_bist_nz_rst_{m} (.A(rstn_g_{g}), .B(ref_nz_nxt_{m}), .Y(ref_nz_d_{m}));")
        lines.append(f"  (* keep = \"true\" *) DFFHQNx1_ASAP7_75t_SL u_bist_nz_ff_{m} (.CLK(clk), .D(ref_nz_d_{m}), .QN(ref_nz_n_{m}));")
        # 4-bit at-speed self-comparator + EXPLICIT hardened OR2x2 anti-aliasing gate!
        lines.append(f"  wire [3:0] ref_vec_{m} = {{ref_q_{m}_3, ref_q_{m}_2, ref_q_{m}_1, ref_q_{m}_0}};")
        lines.append(f"  wire row_mm_{m} = (y_out[{m*4+3}:{m*4}] != ref_vec_{m});")
        lines.append(f"  wire row_mm_g_{m} = bcmp_only_{g} & row_mm_{m};")
        lines.append(f"  wire dead_row_g_{m} = baa_chk_{g} & ref_nz_n_{m};")
        lines.append(f"  wire clamp_set_{m}; (* keep = \"true\" *) OR2x2_ASAP7_75t_SL u_bist_antialias_or_{m} (.A(row_mm_g_{m}), .B(dead_row_g_{m}), .Y(clamp_set_{m}));")
        lines.append(f"  wire clamp_nxt_{m} = (~clamp_n_{m}) | clamp_set_{m};")
        lines.append(f"  wire clamp_d_{m}; (* keep = \"true\" *) AND2x2_ASAP7_75t_SL u_bclamp_rst_{m} (.A(rstn_g_{g}), .B(clamp_nxt_{m}), .Y(clamp_d_{m}));")
        lines.append(f"  (* keep = \"true\" *) DFFHQNx1_ASAP7_75t_SL u_bclamp_ff_{m} (.CLK(clk), .D(clamp_d_{m}), .QN(clamp_n_{m}));")

    # Sticky fail-any summary output (registered so clean output timing!)
    all_cn = " & ".join(f"clamp_n_{m}" for m in range(M))
    lines.append(f"  wire any_clamped_c = ~({all_cn});")
    lines.append("  reg fail_any_q;")
    lines.append("  always @(posedge clk) fail_any_q <= rst_n & any_clamped_c;")
    lines.append("  assign bist_fail_any = fail_any_q;")
    lines.append("endmodule")
    rtl_path.write_text("\n".join(lines) + "\n")
    return {"name": name, "M": M, "K": K, "nz": sum(1 for row in W for w in row if w != 0)}


def write_functional_tb(W: list, tb_path: Path):
    """Verify BOTH normal mission mode (0 clamps, 100% bit-exact vs PyTorch) AND Boot-BIST fault clamping!"""
    M, K = len(W), len(W[0])
    r2_lut = [0, 0, 1, 2, 4, 6, 9, 12]
    rng = random.Random(202612)
    vecs = [[0]*K, [7]*K, [-8]*K] + [[rng.randint(-8, 7) for _ in range(K)] for _ in range(29)]

    def px(v):
        o = 0
        for k, x in enumerate(v): o |= (x & 0xF) << (k * 4)
        return o

    def py_rows(v):
        res = []
        for m, row in enumerate(W):
            s = sum(w * x for w, x in zip(row, v)) >> 3
            res.append(r2_lut[max(0, min(7, s))])
        return res

    def pack_rows(rows, clamped=()):
        o = 0
        for m, y in enumerate(rows):
            val = 0 if m in clamped else y
            o |= (val & 0xF) << (m * 4)
        return o

    # Pick a test vector where row 17 & row 53 have NON-ZERO expected output!
    nz_vec = next(v for v in vecs[3:] if py_rows(v)[17] != 0 and py_rows(v)[53] != 0)
    nz_rows = py_rows(nz_vec)

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, bist_cap_ref=0, bist_cmp=0;",
        "  reg [191:0] x_in=0;",
        "  wire [383:0] y_out; wire bist_fail_any; integer errs=0;",
        "  u0_gpu_w1_r0_c0_bootclamp dut(.clk(clk),.rst_n(rst_n),.x_in(x_in),.bist_cap_ref(bist_cap_ref),.bist_cmp(bist_cmp),.y_out(y_out),.bist_fail_any(bist_fail_any));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
        "    // 1. Clean reset",
        "    rst_n=0; bist_cap_ref=0; bist_cmp=0; step; step; step; rst_n=1;",
        "    // 2. Clean mission traffic (32 vectors -> 100% bit-exact!)",
    ]
    golds = [pack_rows(py_rows(v)) for v in vecs]
    for t in range(len(vecs) + 4):
        tb.append(f"    x_in = 192'h{(px(vecs[t]) if t < len(vecs) else 0):048x}; step;")
        ci = t - 3
        if 0 <= ci < len(golds):
            tb.append(f"    if (y_out !== 384'h{golds[ci]:096x}) begin $display(\"CLEAN ERR %0d\", {ci}); errs=errs+1; end")
    tb.append("    if (bist_fail_any !== 1'b0) begin $display(\"UNEXPECTED FAIL_ANY\"); errs=errs+1; end")

    # 3. Dual-Speed Self-Compare PASS check: capture relaxed ref on nz_vec, toggle ~nz_vec -> nz_vec, compare -> 0 clamps!
    inv_vec = [((~x) & 0xF) - 16 if (((~x) & 0xF) >= 8) else ((~x) & 0xF) for x in nz_vec]
    tb.append(f"    x_in = 192'h{px(nz_vec):048x}; step; step; step; step; step;")
    tb.append("    bist_cap_ref=1; step; bist_cap_ref=0;")
    tb.append(f"    x_in = 192'h{px(inv_vec):048x}; step; step;")
    tb.append(f"    x_in = 192'h{px(nz_vec):048x}; step; step; step; step;")
    tb.append("    bist_cmp=1; step; bist_cmp=0; step; step;")
    tb.append("    if (bist_fail_any !== 1'b0) begin $display(\"SELF_CMP FALSE CLAMP!\"); errs=errs+1; end")

    # 4. Dual-Speed Self-Compare MISMATCH check: compare while output is on inv_vec -> clamps ONLY differing rows!
    tb.append(f"    x_in = 192'h{px(inv_vec):048x}; step; step; step; step;")
    tb.append("    bist_cmp=1; step; bist_cmp=0; step; step;")
    tb.append("    if (bist_fail_any !== 1'b1) begin $display(\"SELF_CMP DID NOT CLAMP!\"); errs=errs+1; end")
    # Rows where py_rows(inv_vec)[m] != nz_rows[m] must now be permanently clamped to 0!
    inv_rows = py_rows(inv_vec)
    diff_rows = tuple(m for m in range(M) if inv_rows[m] != nz_rows[m])
    tb.append(f"    x_in = 192'h{px(nz_vec):048x}; step; step; step; step; step;")
    clamped_gold = pack_rows(nz_rows, clamped=diff_rows)
    tb.append(f"    if (y_out !== 384'h{clamped_gold:096x}) begin $display(\"SELF_CMP CLAMP ERR got=%h exp=%h\", y_out, 384'h{clamped_gold:096x}); errs=errs+1; end")
    # 5. Phase-C Anti-Aliasing (>2*T_clk dead-row 0==0) verification!
    # First build a compact set of vectors covering EVERY active row (0..95) with non-zero output at least once
    cov_vecs = []
    seen = set()
    rng_cov = random.Random(202613)
    for _ in range(400):
        if len(seen) >= M: break
        v = [rng_cov.randint(-8, 7) for _ in range(K)]
        yr = py_rows(v)
        new_r = [m for m in range(M) if yr[m] != 0 and m not in seen]
        if new_r:
            cov_vecs.append(v)
            seen.update(new_r)
    assert len(seen) == M, f"Only covered {len(seen)}/{M} rows!"
    # 5a. Healthy chip: reset, sweep cov_vecs with Phase A (bist_cap_ref=1, bist_cmp=0), then pulse Phase C (1,1) -> 0 false clamps!
    tb.append("    // 5a. Anti-aliasing Phase C on healthy chip -> 0 false clamps!")
    tb.append("    rst_n=0; bist_cap_ref=0; bist_cmp=0; step; step; rst_n=1;")
    for v in cov_vecs:
        tb.append(f"    x_in = 192'h{px(v):048x}; step; step; step; step; bist_cap_ref=1; step; bist_cap_ref=0;")
    tb.append("    bist_cap_ref=1; bist_cmp=1; step; bist_cap_ref=0; bist_cmp=0; step; step;")
    tb.append("    if (bist_fail_any !== 1'b0) begin $display(\"ANTIALIAS FALSE CLAMP ON HEALTHY CHIP!\"); errs=errs+1; end")
    # 5b. Catastrophic >2*T_clk dead row (row 5 stuck at 0 in BOTH Phase A & Phase B -> 0==0 aliased!):
    # Reset, force dut.y_out[23:20] = 4'd0 during BIST, run Phase A + Phase B (missed by Phase B!) + Phase C (caught by OR2!)
    tb.append("    // 5b. Catastrophic >2*T_clk dead row (row 5 forced 0 -> missed by Phase B 0==0, CAUGHT by Phase C OR2!)")
    tb.append("    rst_n=0; bist_cap_ref=0; bist_cmp=0; step; step; rst_n=1;")
    tb.append("    force dut.u_c4_5.D0 = 1'b0; force dut.u_c4_5.D1 = 1'b0; force dut.u_c4_5.D2 = 1'b0; force dut.u_c4_5.D3 = 1'b0;")
    for v in cov_vecs:
        tb.append(f"    x_in = 192'h{px(v):048x}; step; step; step; step; bist_cap_ref=1; step; bist_cap_ref=0;")
    # Phase B compare on last vector: 0 == 0 aliasing so bist_fail_any MUST still be 0!
    tb.append("    bist_cmp=1; step; bist_cmp=0; step; step;")
    tb.append("    if (bist_fail_any !== 1'b0) begin $display(\"UNEXPECTED FAIL BEFORE PHASE C!\"); errs=errs+1; end")
    # Phase C anti-aliasing check: OR2x2 fires ONLY on row 5!
    tb.append("    bist_cap_ref=1; bist_cmp=1; step; bist_cap_ref=0; bist_cmp=0; step; step;")
    tb.append("    release dut.u_c4_5.D0; release dut.u_c4_5.D1; release dut.u_c4_5.D2; release dut.u_c4_5.D3;")
    tb.append("    if (bist_fail_any !== 1'b1) begin $display(\"ANTIALIAS OR2 FAILED TO CATCH DEAD ROW 5!\"); errs=errs+1; end")
    # Verify ONLY row 5 is permanently clamped on nz_vec (0 false clamps on other 95 rows!)
    v_r5 = next(v for v in cov_vecs if py_rows(v)[5] != 0)
    r5_gold = pack_rows(py_rows(v_r5), clamped=(5,))
    tb.append(f"    x_in = 192'h{px(v_r5):048x}; step; step; step; step; step;")
    tb.append(f"    if (y_out !== 384'h{r5_gold:096x}) begin $display(\"ANTIALIAS CLAMP MASK ERR got=%h exp=%h\", y_out, 384'h{r5_gold:096x}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_path.write_text("\n".join(tb) + "\n")


def verify_netlist(net_v: Path, tb_p: Path, sim_bin: Path) -> int:
    subprocess.check_output([IVERILOG, "-g2005", "-o", str(sim_bin), str(SIM_V), str(SIM_EXTRA_V), str(net_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output([VVP, str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"IVERILOG_ERRS=(\d+)", out)
    assert m, f"No IVERILOG_ERRS:\n{out[-400:]}"
    return int(m.group(1))


def audit_cells(routed_v: Path) -> dict:
    txt = routed_v.read_text()
    cells = re.findall(r"^\s*([A-Za-z0-9_]+)\s+(\S+)\s*\(", txt, re.M)
    total = ban4 = hb_hold = hb_unint = cts_bufs = hold_bufs = 0
    dff_total = dff_clamp = gate_clamp = rst_clamp = ref_tcff = aa_or2 = nz_ff = 0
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
        if base.startswith("DFFHQN"): dff_total += 1
        if iname.startswith("u_bclamp_ff_"): dff_clamp += 1
        if iname.startswith("u_bclamp_gate_"): gate_clamp += 1
        if iname.startswith("u_bclamp_rst_"): rst_clamp += 1
        if iname.startswith("u_bist_ref_"): ref_tcff += 1
        if iname.startswith("u_bist_antialias_or_"): aa_or2 += 1
        if iname.startswith("u_bist_nz_ff_"): nz_ff += 1
    return {
        "total_cells": total, "banned_stack4_cells": ban4,
        "hb_hold_cells": hb_hold, "unintended_hb_cells": hb_unint,
        "total_hb_cells": hb_hold + hb_unint,
        "cts_bufs": cts_bufs, "rsz_hold_bufs": hold_bufs,
        "dffhqn_total": dff_total, "bclamp_dffhqn_latches": dff_clamp,
        "bclamp_and2_zero_gates": gate_clamp, "bclamp_rst_gates": rst_clamp,
        "bist_ref_tcff_quads": ref_tcff,
        "bist_antialias_or2_gates": aa_or2,
        "bist_nz_activity_latches": nz_ff,
    }


def run_sta_and_row_delays(name: str, routed_v: Path, spef_p: Path, wdir: Path) -> tuple[dict, dict]:
    res = {}
    row_delays_070 = {}
    for cname, libs, is50, per in [
        ("070v_tt", SL_TT_LIBS, False, 500.0),
        ("ff_hold", SL_FF_LIBS, False, 500.0),
        ("050v_tt", SL_50_LIBS, True, 1680.0),
    ]:
        v_use = routed_v
        if is50:
            v_use = wdir / f"{name}_routed_50.v"
            v_use.write_text(routed_v.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
        sdf_p = wdir / f"{name}_{cname}.sdf"
        rlines = "\n".join(f"read_liberty {l}" for l in libs)
        extra_row = ""
        if cname == "070v_tt":
            extra_row = """
puts "=== ROW_DELAYS_070 ==="
for {set r 0} {$r < 96} {incr r} {
  set c [get_cells -quiet u_c4_$r]
  if {[llength $c] > 0} {
    puts "ROW_IDX: $r"
    report_checks -to $c -path_delay max -format summary -digits 3
  }
}
"""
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
set_power_activity -global -activity 0.25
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
{extra_row}
write_sdf -divider / -digits 3 {sdf_p}
exit
""")
        p = subprocess.run([STA_BIN, "-no_init", "-exit", str(tcl_p)], capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        (wdir / f"sta_prop_{cname}.log").write_text(out)
        assert p.returncode == 0, f"STA failed {cname}: {out[-400:]}"
        sec_sk = out.split("=== SKEW ===")[-1].split("=== SETUP_R2R ===")[0]
        sec_su = out.split("=== SETUP_R2R ===")[-1].split("=== HOLD_ALL ===")[0]
        sec_ha = out.split("=== HOLD_ALL ===")[-1].split("=== HOLD_R2R ===")[0]
        sec_hr = out.split("=== HOLD_R2R ===")[-1].split("=== POWER ===")[0]
        sec_pw = out.split("=== POWER ===")[-1].split("=== ROW_DELAYS_070 ===")[0]
        sk_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+setup skew", sec_sk)
        skew = abs(float(sk_m.group(1))) if sk_m else 0.0
        su = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_su).group(1))
        ha = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_ha).group(1))
        hr = float(re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_hr).group(1))
        tot = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec_pw)
        p_int, p_sw, p_lk = float(tot.group(1)), float(tot.group(2)), float(tot.group(3))
        res[cname] = {
            "period_ps": per, "clock_skew_ps": round(skew, 3),
            "setup_slack_ps": round(su, 3), "hold_slack_ps": round(ha, 3),
            "r2r_hold_slack_ps": round(hr, 3), "fmax_ghz": round(1000.0 / (per - su), 4),
            "e_dyn_pj": round((p_int + p_sw) * per, 4), "p_leak_uw": round(p_lk * 1e6, 3),
        }
        if cname == "070v_tt" and "=== ROW_DELAYS_070 ===" in out:
            sec_r = out.split("=== ROW_DELAYS_070 ===")[-1]
            cur_r = None
            for line in sec_r.splitlines():
                mr = re.match(r"ROW_IDX:\s+(\d+)", line.strip())
                if mr: cur_r = int(mr.group(1)); continue
                if cur_r is not None and f"u_c4_{cur_r}/" in line:
                    ms = re.search(r"(-?[0-9]+\.[0-9]+)\s*$", line.strip())
                    if ms:
                        slk = float(ms.group(1))
                        row_delays_070[str(cur_r)] = round(per - slk, 3)
                        cur_r = None
    return res, row_delays_070


def export_gds(def_p: Path, gds_p: Path, wdir: Path) -> float:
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


def main():
    t0 = time.perf_counter()
    W = json.loads((ROOT / "bootclamp_b2" / "u0_w1_weights.json").read_text())
    name = "u0_gpu_w1_r0_c0_bootclamp"
    wdir = OUT_ROOT / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_p = wdir / f"{name}_rtl.v"
    tb_p  = wdir / "tb.v"
    gen_u0_bootclamp_rtl(W, rtl_p)
    write_functional_tb(W, tb_p)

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
        f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}", f"read_liberty -lib {UNI_LIB}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {rtl_p}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {COMB_SL} -D 70",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output([YOSYS, "-q", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    pre_errs = verify_netlist(mapped_v, tb_p, wdir / "sim_pre")
    assert pre_errs == 0, f"pre-PnR verify errs={pre_errs}"
    print(f"  [{name}] Yosys + pre-PnR iverilog BIT-EXACT (0 errs; clean + fixed-clock BootClamp + mission-freeze!)", flush=True)

    du_setup, du_hold = get_dont_use_lists()
    rlibs = "\n".join(f"read_liberty {l}" for l in SL_TT_LIBS)
    du_s_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_setup)
    du_h_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_hold)

    # Exact 3.780um GCell-aligned floorplan (19 * 3.780 = 71.820 um -> ZERO DRT-0255!) + golden 587/587 hold recipe!
    s1_tcl = wdir / "run_s1_cts.tcl"
    s1_tcl.write_text(f"""set_thread_count 6
read_lef {TECH_LEF}
read_lef {SC_LEF}
read_lef {UNI_LEF}
{rlibs}
read_verilog {mapped_v}
link_design {name}

{du_s_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_bclamp_ff_*] }}
catch {{ set_dont_touch [get_cells -hier u_bclamp_gate_*] }}
catch {{ set_dont_touch [get_cells -hier u_bclamp_rst_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_ref_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_refrst_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_antialias_or_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_nz_ff_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_nz_rst_*] }}

set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}

create_clock -name clk -period 410.0 [get_ports clk]
set_input_delay 15.0 -clock clk $_data_in
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_max_transition 160.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -die_area "0 0 71.820 71.820" -core_area "2.160 2.160 69.660 69.660" -site asap7sc7p5t
source {TRACKS}
place_pins -hor_layers M4 -ver_layers M5

global_placement -density 0.72 -timing_driven -routability_driven
detailed_placement

source {SETRC}
estimate_parasitics -placement
repair_design -max_wire_length 65 -max_utilization 95
repair_timing -setup -max_buffer_percent 10 -max_utilization 95
detailed_placement
improve_placement -random_seed 1
detailed_placement
estimate_parasitics -placement
repair_timing -setup -slack_margin 15.0 -max_buffer_percent 5 -max_utilization 91
detailed_placement
check_placement

set_wire_rc -clock -layer M5
configure_cts_characterization -max_slew 35 -max_cap 75
clock_tree_synthesis -root_buf BUFx12_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size 14 -sink_clustering_max_diameter 35 -distance_between_buffers 105 -balance_levels
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length 95
detailed_placement

create_clock -name clk -period 440.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_delay 100.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
estimate_parasitics -placement
repair_timing -setup -slack_margin 10.0 -max_buffer_percent 10 -max_utilization 95
detailed_placement
check_placement
write_db {cts_odb}
exit
""")
    p1 = subprocess.run([OR_BIN, "-no_init", "-exit", str(s1_tcl)], capture_output=True, text=True)
    (wdir / "openroad_s1.log").write_text(p1.stdout + "\n" + p1.stderr)
    assert p1.returncode == 0, f"S1 failed:\n{(p1.stdout+p1.stderr)[-800:]}"

    s2_tcl = wdir / "run_s2_route.tcl"
    s2_tcl.write_text(f"""set_thread_count 6
read_lef {TECH_LEF}
read_lef {SC_LEF}
read_lef {UNI_LEF}
{rlibs}
read_db {cts_odb}

{du_h_tcl}
catch {{ set_dont_touch [get_cells -hier u_bclamp_ff_*] }}
catch {{ set_dont_touch [get_cells -hier u_bclamp_gate_*] }}
catch {{ set_dont_touch [get_cells -hier u_bclamp_rst_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_ref_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_refrst_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_antialias_or_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_nz_ff_*] }}
catch {{ set_dont_touch [get_cells -hier u_bist_nz_rst_*] }}
catch {{ set_dont_touch [get_cells -hier clkbuf_*] }}
catch {{ set_dont_touch [get_cells -hier clkload_*] }}

source {SETRC}
set_wire_rc -clock -resistance 3.0e-2 -capacitance 3.2e-1

create_clock -name clk -period 440.0 [get_ports clk]
set_propagated_clock [all_clocks]
set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}
set_input_delay 100.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]

estimate_parasitics -placement
catch {{ set_dont_use [get_lib_cells */HB*xp*] }}
repair_timing -hold -slack_margin 30.0 -max_buffer_percent 25 -max_utilization 94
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
set cell_area_dbu 0.0
set bclamp_area_dbu 0.0
foreach inst [$blk getInsts] {{
  set m [$inst getMaster]
  set a [expr {{double([$m getWidth]) * double([$m getHeight])}}]
  set cell_area_dbu [expr {{$cell_area_dbu + $a}}]
  set nm [$inst getName]
  if {{[string match "*bclamp*" $nm] || [string match "*bist*" $nm] || [string match "*bcrst*" $nm] || [string match "*bccap*" $nm] || [string match "*bccmp*" $nm] || [string match "*fail_any*" $nm] || [string match "*clamp_*" $nm] || [string match "*row_mm*" $nm] || [string match "*ref_*" $nm]}} {{
    set bclamp_area_dbu [expr {{$bclamp_area_dbu + $a}}]
  }}
}}
set cell_um2 [expr {{$cell_area_dbu / ($dbu * $dbu)}}]
set bc_um2   [expr {{$bclamp_area_dbu / ($dbu * $dbu)}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $dw $dh [expr {{$dw * $dh}}]]
puts [format "AREA_UM2: total_stdcell=%.3f bclamp_stdcell=%.3f" $cell_um2 $bc_um2]
exit
""")
    p2 = subprocess.run([OR_BIN, "-no_init", "-exit", str(s2_tcl)], capture_output=True, text=True)
    s2_out = p2.stdout + "\n" + p2.stderr
    (wdir / "openroad_s2.log").write_text(s2_out)
    assert p2.returncode == 0, f"S2 failed:\n{s2_out[-800:]}"

    drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    post_errs = verify_netlist(routed_v, tb_p, wdir / "sim_post")
    caudit = audit_cells(routed_v)
    m_die = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", s2_out)
    die_w, die_h, die_area = float(m_die.group(1)), float(m_die.group(2)), float(m_die.group(3))
    m_ar = re.search(r"AREA_UM2:\s+total_stdcell=([0-9.]+)\s+bclamp_stdcell=([0-9.]+)", s2_out)
    tot_sc_um2, bc_sc_um2 = float(m_ar.group(1)), float(m_ar.group(2))

    # Also measure exact stdcell area of baseline u0_gpu_w1_0 on legion-wsl for apples-to-apples delta!
    base_odb = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0.odb")
    base_sc_um2 = None
    if base_odb.exists():
        btcl = wdir / "base_area.tcl"
        btcl.write_text(f"""read_lef {TECH_LEF}\nread_lef {SC_LEF}\nread_lef {UNI_LEF}\nread_db {base_odb}
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set a 0.0
foreach inst [$blk getInsts] {{
  set m [$inst getMaster]
  set a [expr {{$a + double([$m getWidth]) * double([$m getHeight])}}]
}}
puts [format "BASE_SC_UM2: %.3f" [expr {{$a / ($dbu * $dbu)}}]]
exit
""")
        pb = subprocess.run([OR_BIN, "-no_init", "-exit", str(btcl)], capture_output=True, text=True)
        mb = re.search(r"BASE_SC_UM2:\s+([0-9.]+)", pb.stdout + pb.stderr)
        if mb: base_sc_um2 = float(mb.group(1))

    sta_3c, row_delays = run_sta_and_row_delays(name, routed_v, spef_p, wdir)
    gds_mb = export_gds(def_p, gds_p, wdir)

    # Sort rows by slowest 0.70V post-SPEF delay (for E7 delay-correlated physical row clamping!)
    ranked_rows = sorted(((int(r), d) for r, d in row_delays.items()), key=lambda x: -x[1])

    res = {
        "name": name, "die_w_um": die_w, "die_h_um": die_h, "die_area_um2": die_area,
        "total_stdcell_area_um2": tot_sc_um2, "baseline_u0_w1_stdcell_area_um2": base_sc_um2,
        "bclamp_named_stdcell_area_um2": bc_sc_um2,
        "stdcell_area_delta_um2": round(tot_sc_um2 - base_sc_um2, 3) if base_sc_um2 else None,
        "stdcell_area_overhead_pct": round(100.0 * (tot_sc_um2 - base_sc_um2) / base_sc_um2, 2) if base_sc_um2 else None,
        "drc": drc_cnt, "pre_verify_errs": pre_errs, "post_verify_errs": post_errs,
        "cell_audit": caudit, "sta_3corner": sta_3c,
        "row_delays_070v_ps": row_delays, "slowest_10_rows_070v": ranked_rows[:10],
        "gds_mb": gds_mb, "wall_s": round(time.perf_counter() - t0, 1),
    }
    (wdir / "bootclamp_result.json").write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] {name} | {die_w:.2f}x{die_h:.2f}um ({die_area:.1f}um2) | stdcell={tot_sc_um2:.1f} vs base={base_sc_um2} (+{res['stdcell_area_overhead_pct']}%) "
        f"| DRC={drc_cnt} errs={post_errs} | DFFHQNx1_clamp={caudit['bclamp_dffhqn_latches']} AND2_zero={caudit['bclamp_and2_zero_gates']} "
        f"| 0.70V={sta_3c['070v_tt']['fmax_ghz']}GHz(sk={sta_3c['070v_tt']['clock_skew_ps']}ps H_TT={sta_3c['070v_tt']['hold_slack_ps']}ps H_FF={sta_3c['ff_hold']['hold_slack_ps']}ps) "
        f"| 0.50V={sta_3c['050v_tt']['fmax_ghz']}GHz | slowest_rows={ranked_rows[:4]} | {res['wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
