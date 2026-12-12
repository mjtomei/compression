#!/usr/bin/env python3
"""Experiment 4B: Surgical Polish of the Two Power-Bound MEP Champions!
  1. w1_v6_tight_stag_tcff      : Arrival-time-gated Level-3 cut on w1_v5_phys's hardened POP15_4/POP7_3/COMP42 tree!
                                  Fast wires finish lvl=3 BEFORE the TCFF cut; ONLY slow >690ps middle wires
                                  cross early into Stage 2 self-dual FA24_1F acc! (~800ps at ~w1_v5_phys energy!)
  2. blk_conv_mingru_v6_quad_cs : blk_conv_mingru_v6_cs_lat2p upgraded to custom GDS LAT_H/L_1F_QUAD_CUST!
"""
import collections
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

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
    ROOT,
    SIM_COMB_V,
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
)
from exp4a_custom_v6_winners import (
    LAT_BEHAV,
    LAT_LEF,
    LAT_LIB,
    V5P_BEHAV,
    V6_BEHAV,
    V6_LEF,
    V6_LIB,
    run_openroad_w1_v6,
    verify_w1_v6,
)

ITER_ROOT = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter")
WORK = ITER_ROOT / "exp4b_polish"
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"


def build_w1_v6_tight_stag_tcff(mod_name: str, W: np.ndarray, out_v: Path) -> dict:
    """Exact macro_stag_p1_tcff + arrival-time-gated Level-3 reduction (fast wires finish lvl=3 before cut0!)."""
    M, K = W.shape
    lines = [
        "`timescale 1ns/1ps",
        f"module {mod_name} (",
        "  input  wire clk,",
        "  input  wire bit_start,",
        "  input  wire bit_is_sign,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*12-1}:0] s_flat,",
        f"  output wire [{M*12-1}:0] c_flat",
        ");",
        f"  wire [{K-1}:0] x_inv;",
        "  wire tie0; TIELOx1_ASAP7_75t_R u_tie0 (.L(tie0));",
        "  wire tie1; TIEHIx1_ASAP7_75t_R u_tie1 (.H(tie1));",
    ]
    for c in range(K):
        if np.any(W[:, c] == -1):
            lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

    stats = collections.Counter()
    inv_cache: dict[str, str] = {}
    def inv1(sig: str) -> str:
        if sig in inv_cache: return inv_cache[sig]
        o = nw("ni")
        lines.append(f"  wire {o}; INV_1F_CUST u_{o} (.A({sig}), .Y({o}));")
        inv_cache[sig] = o; stats["INV_1F_CUST"] += 1
        return o
    def mk_pol(sig: str, cp: int, wp: int) -> str:
        return sig if cp == wp else inv1(sig)

    def emit_tcff_cut(cols_in: dict, tag: str) -> tuple[dict, int]:
        flat = [(wt, pol, sig) for wt in sorted(cols_in.keys()) for _, pol, sig in cols_in[wt]]
        pcols = collections.defaultdict(list)
        idx = 0
        while idx < len(flat):
            wt0, p0, s0 = flat[idx]; q0 = nw(f"{tag}q")
            if idx + 1 < len(flat):
                wt1, p1, s1 = flat[idx+1]; q1 = nw(f"{tag}q")
                lines.append(f"  wire {q0}, {q1};")
                lines.append(f"  TCFF_1F_DUAL_CUST u_{nw(tag)} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                pcols[wt0].append((65.0, p0, q0)); pcols[wt1].append((65.0, p1, q1))
                idx += 2
            else:
                qd = nw(f"{tag}d")
                lines.append(f"  wire {q0}, {qd};")
                lines.append(f"  TCFF_1F_DUAL_CUST u_{nw(tag)} (.CLK(clk), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                pcols[wt0].append((65.0, p0, q0))
                idx += 1
            stats["TCFF_1F_DUAL_CUST"] += 1
        return pcols, len(flat)

    cut_totals = collections.Counter()
    for r in range(M):
        bs_f, sg_f = nw(f"bs_r{r}"), nw(f"sg_r{r}")
        lines.append(f"  wire {bs_f}, {sg_f};")
        lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('cr')} (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0({bs_f}), .Q1({sg_f}));")
        stats["TCFF_1F_DUAL_CUST"] += 1
        bs_fn, sg_fn = nw("bsfn"), nw("sgfn")
        lines.append(f"  wire {bs_fn}, {sg_fn};")
        lines.append(f"  INVx2_ASAP7_75t_R u_{nw('ib')} (.A({bs_f}), .Y({bs_fn}));")
        lines.append(f"  INVx2_ASAP7_75t_R u_{nw('is')} (.A({sg_f}), .Y({sg_fn}));")

        cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:    cols[0].append((20.0, 0, f"x_bit_vec[{c}]"))
            elif w == -1: cols[0].append((83.5, 0, f"x_inv[{c}]"))

        # Level 1: arrival-sorted POP15_4 + POP7_3
        bits = sorted(cols[0], key=lambda x: x[0])
        nxt = collections.defaultdict(list); i, n = 0, len(bits)
        while n - i >= 15:
            grp = bits[i:i+15]; d = max(x[0] for x in grp) + 435.0
            b0, b1, b2, b3 = nw("q0"), nw("q1"), nw("q2"), nw("q3")
            lines.append(f"  wire {b0}, {b1}, {b2}, {b3};")
            pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(15))
            lines.append(f"  MIRROR1F_POP15_4_GDS u_{nw('p15')} ({pin}, .B0({b0}), .B1({b1}), .B2({b2}), .B3({b3}));")
            for k, bs in enumerate((b0, b1, b2, b3)): nxt[k].append((d, 0, bs))
            stats["MIRROR1F_POP15_4_GDS"] += 1; i += 15
        while n - i >= 7:
            grp = bits[i:i+7]; d = max(x[0] for x in grp) + 247.0
            c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
            lines.append(f"  wire {c0}, {c1}, {c2};")
            pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(7))
            lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({pin}, .C0({c0}), .C1({c1}), .C2({c2}));")
            for k, cs in enumerate((c0, c1, c2)): nxt[k].append((d, 0, cs))
            stats["MIRROR1F_POP7_3_GDS"] += 1; i += 7
        nxt[0].extend(bits[i:])
        cols = nxt

        # Level 2: POP7_3 + COMP42 + FA24_1F
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = sorted(cols[wt], key=lambda x: x[0]); i, n = 0, len(bits)
            while n - i >= 7:
                grp = bits[i:i+7]; d = max(x[0] for x in grp) + 247.0
                c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                lines.append(f"  wire {c0}, {c1}, {c2};")
                pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(7))
                lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({pin}, .C0({c0}), .C1({c1}), .C2({c2}));")
                for k, cs in enumerate((c0, c1, c2)): nxt[wt+k].append((d, 0, cs))
                stats["MIRROR1F_POP7_3_GDS"] += 1; i += 7
            while n - i >= 4:
                tk = 5 if (n - i) >= 5 else 4
                grp = bits[i:i+tk]; d = max(x[0] for x in grp) + 238.0
                s, ca, co = nw("cs"), nw("cc"), nw("co")
                lines.append(f"  wire {s}, {ca}, {co};")
                ci_s = grp[4][2] if tk == 5 else "tie0"
                lines.append(
                    f"  MIRROR1F_COMP42_GDS u_{nw('c42')} (.X0({grp[0][2]}), .X1({grp[1][2]}), .X2({grp[2][2]}), "
                    f".X3({grp[3][2]}), .CI({ci_s}), .S({s}), .C({ca}), .CO({co}));"
                )
                nxt[wt].append((d, 0, s)); nxt[wt+1].append((d, 0, ca))
                nxt[wt+1].append((max(x[0] for x in grp[:3]) + 109.0, 0, co))
                stats["MIRROR1F_COMP42_GDS"] += 1; i += tk
            while n - i >= 3:
                grp = bits[i:i+3]; d = max(x[0] for x in grp) + 95.0
                sn, cn = nw("fs"), nw("fc")
                lines.append(f"  wire {sn}, {cn};")
                lines.append(f"  FA24_1F_CUST u_{nw('fa')} (.A({grp[0][2]}), .B({grp[1][2]}), .CI({grp[2][2]}), .SN({sn}), .CON({cn}));")
                nxt[wt].append((d, 1, sn)); nxt[wt+1].append((d, 1, cn))
                stats["FA24_1F_CUST"] += 1; i += 3
            nxt[wt].extend(bits[i:])
        cols = nxt

        # Level 3 (ARRIVAL-TIME GATED!): Reduce fast/mid wires (max_arr <= 760ps -> <=855ps out) BEFORE cut0!
        # Only the slowest POP15->POP7 (>760ps) middle wires cross early into Stage 2!
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            if wt >= 12: continue
            rem = sorted(cols[wt], key=lambda x: (x[0], x[1]))
            idx = 0
            while len(rem) - idx >= 3 and max(x[0] for x in rem[idx:idx+3]) <= 760.0:
                a, b, c = rem[idx], rem[idx+1], rem[idx+2]; idx += 3
                ps = a[1] + b[1] + c[1]; out_pol = 0 if ps >= 2 else 1; want_in = 1 - out_pol
                d = max(a[0], b[0], c[0]) + 95.0
                sn, cn = nw("fs3"), nw("fc3")
                lines.append(f"  wire {sn}, {cn};")
                lines.append(
                    f"  FA24_1F_CUST u_{nw('fa3')} (.A({mk_pol(a[2],a[1],want_in)}), .B({mk_pol(b[2],b[1],want_in)}), "
                    f".CI({mk_pol(c[2],c[1],want_in)}), .SN({sn}), .CON({cn}));"
                )
                nxt[wt].append((d, out_pol, sn))
                if wt + 1 < 12: nxt[wt+1].append((d, out_pol, cn))
                stats["FA24_1F_CUST"] += 1
            nxt[wt].extend(rem[idx:])
        # Second fast pass on any column still >3 bits with <=760ps arrival (e.g., wt=1,2,3 fast carries!)
        cols = nxt
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            if wt >= 12: continue
            rem = sorted(cols[wt], key=lambda x: (x[0], x[1]))
            idx = 0
            while len(rem) - idx >= 3 and max(x[0] for x in rem[idx:idx+3]) <= 720.0:
                a, b, c = rem[idx], rem[idx+1], rem[idx+2]; idx += 3
                ps = a[1] + b[1] + c[1]; out_pol = 0 if ps >= 2 else 1; want_in = 1 - out_pol
                d = max(a[0], b[0], c[0]) + 95.0
                sn, cn = nw("fs3b"), nw("fc3b")
                lines.append(f"  wire {sn}, {cn};")
                lines.append(
                    f"  FA24_1F_CUST u_{nw('fa3b')} (.A({mk_pol(a[2],a[1],want_in)}), .B({mk_pol(b[2],b[1],want_in)}), "
                    f".CI({mk_pol(c[2],c[1],want_in)}), .SN({sn}), .CON({cn}));"
                )
                nxt[wt].append((d, out_pol, sn))
                if wt + 1 < 12: nxt[wt+1].append((d, out_pol, cn))
                stats["FA24_1F_CUST"] += 1
            nxt[wt].extend(rem[idx:])
        cols = {wt: v for wt, v in nxt.items() if wt < 12 and v}
        cols, nw0 = emit_tcff_cut(cols, f"c0r{r}")
        cut_totals["cut0"] += nw0

        # Stage 2: Final True Dadda down to <=2 per column (exact verified exp4a logic!)
        max_h = max((len(v) for v in cols.values()), default=0)
        d_seq = [2]
        while (3 * d_seq[-1]) // 2 < max_h: d_seq.append((3 * d_seq[-1]) // 2)
        d_seq.reverse()
        if max_h <= 2: d_seq = []
        for d_tgt in d_seq:
            nxt = collections.defaultdict(list)
            for wt in range(12):
                rem = sorted(cols.get(wt, []), key=lambda x: (x[0], x[1]))
                idx = 0
                while (len(rem) - idx) + len(nxt[wt]) > d_tgt:
                    ex = (len(rem) - idx) + len(nxt[wt]) - d_tgt
                    av = len(rem) - idx
                    if ex >= 2 and av >= 3:
                        a, b, c = rem[idx], rem[idx+1], rem[idx+2]; idx += 3
                        ps = a[1]+b[1]+c[1]; out_pol = 0 if ps >= 2 else 1; want_in = 1 - out_pol
                        sn, cn = nw("fs"), nw("fc")
                        lines.append(f"  wire {sn}, {cn};")
                        lines.append(
                            f"  FA24_1F_CUST u_{nw('fa')} (.A({mk_pol(a[2],a[1],want_in)}), .B({mk_pol(b[2],b[1],want_in)}), .CI({mk_pol(c[2],c[1],want_in)}), .SN({sn}), .CON({cn}));"
                        )
                        nxt[wt].append((0.0, out_pol, sn))
                        if wt+1 < 12: nxt[wt+1].append((0.0, out_pol, cn))
                        stats["FA24_1F_CUST"] += 1
                    elif av >= 2:
                        a, b = rem[idx], rem[idx+1]; idx += 2
                        ap, bp = mk_pol(a[2], a[1], 0), mk_pol(b[2], b[1], 0)
                        hs, hc = nw("hs"), nw("hc")
                        lines.append(f"  wire {hs}, {hc};")
                        lines.append(f"  XOR2xp5_ASAP7_75t_R u_{nw('hx')} (.A({ap}), .B({bp}), .Y({hs}));")
                        lines.append(f"  AND2x2_ASAP7_75t_R  u_{nw('ha')} (.A({ap}), .B({bp}), .Y({hc}));")
                        nxt[wt].append((0.0, 0, hs))
                        if wt+1 < 12: nxt[wt+1].append((0.0, 0, hc))
                        stats["HA"] += 1
                    else:
                        break
                nxt[wt].extend(rem[idx:])
            cols = nxt

        # Self-dual 2-level FA24_1F shift-accumulator (exact verified exp4a logic!)
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, sq_fb_{r}, cq_fb_{r}, s1n_{r}, co1n_{r}, sh_cn_{r};")
        for b in range(12):
            v = cols.get(b, [])
            if len(v) >= 1:
                raw_a, pa = v[0][2], v[0][1]; fa_in = nw("xa")
                lines.append(f"  wire {fa_in}; XOR2x2_ASAP7_75t_R u_{nw('xoa')} (.A({raw_a}), .B({sg_fn if pa else sg_f}), .Y({fa_in}));")
            else:
                fa_in = sg_f
            if len(v) >= 2:
                raw_b, pb = v[1][2], v[1][1]; fb_in = nw("xb")
                lines.append(f"  wire {fb_in}; XOR2x2_ASAP7_75t_R u_{nw('xob')} (.A({raw_b}), .B({sg_fn if pb else sg_f}), .Y({fb_in}));")
            else:
                fb_in = sg_f
            if b == 0:
                sh_s = "tie0"; lines.append(f"  assign sh_cn_{r}[0] = tie1;")
            else:
                sh_s = nw("shs")
                lines.append(f"  wire {sh_s}; AND2x2_ASAP7_75t_R u_{nw('as')} (.A({bs_fn}), .B(sq_fb_{r}[{b-1}]), .Y({sh_s}));")
                lines.append(f"  NAND2xp33_ASAP7_75t_R u_{nw('nc')} (.A({bs_fn}), .B(cq_fb_{r}[{b-1}]), .Y(sh_cn_{r}[{b}]));")
            lines.append(f"  FA24_1F_CUST u_{nw('afa1')} (.A({fa_in}), .B({fb_in}), .CI({sh_s}), .SN(s1n_{r}[{b}]), .CON(co1n_{r}[{b}]));")
            stats["FA24_1F_CUST"] += 1

        lines.append(f"  wire [11:0] ns_{r}, nc_{r};")
        for b in range(12):
            co_prev = "tie1" if b == 0 else f"co1n_{r}[{b-1}]"
            lines.append(f"  FA24_1F_CUST u_{nw('afa2')} (.A(s1n_{r}[{b}]), .B({co_prev}), .CI(sh_cn_{r}[{b}]), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));")
            stats["FA24_1F_CUST"] += 1
        for b in range(12):
            c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));")
            stats["TCFF_1F_DUAL_CUST"] += 1
        lines.append(f"  assign sq_fb_{r} = sq_{r}; assign cq_fb_{r} = cq_{r};")
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return {"cells": dict(stats), "cuts": dict(cut_totals)}


def run_conv_mingru_quad(orig_dir: Path, sim_seq: Path) -> dict:
    """Upgrade verified blk_conv_mingru_v6_cs_lat2p from LAT_DUAL -> custom GDS LAT_QUAD!"""
    t0 = time.perf_counter()
    name = "blk_conv_mingru_v6_quad_cs"
    orig = "blk_conv_mingru_ch16_v4"
    src_v = ITER_ROOT / "exp3_rmsnorm_conv/rtl_cm/blk_conv_mingru_v6_cs_lat2p.v"
    txt = src_v.read_text().replace("module blk_conv_mingru_v6_cs_lat2p", f"module {name}")

    pat = re.compile(
        r"^\s*(LAT_[HL]_1F_DUAL_CUST)\s+(\w+)\s*\(\.CLK\(([^)]+)\),\s*\.D0\(([^)]+)\),\s*\.D1\(([^)]+)\),\s*\.Q0\(([^)]+)\),\s*\.Q1\(([^)]+)\)\);\s*$"
    )
    out_lines = []
    pending = {"LAT_H_1F_DUAL_CUST": [], "LAT_L_1F_DUAL_CUST": []}
    qid = 0
    for ln in txt.splitlines():
        m = pat.match(ln)
        if m:
            ctype, inst, clk, d0, d1, q0, q1 = m.groups()
            pending[ctype].append((inst, clk, d0, d1, q0, q1))
            if len(pending[ctype]) == 2:
                a, b = pending[ctype]; pending[ctype] = []
                qtype = ctype.replace("_DUAL_", "_QUAD_")
                qid += 1
                out_lines.append(
                    f"  {qtype} u_qlat_{qid} (.CLK({a[1]}), .D0({a[2]}), .D1({a[3]}), .D2({b[2]}), .D3({b[3]}), "
                    f".Q0({a[4]}), .Q1({a[5]}), .Q2({b[4]}), .Q3({b[5]}));"
                )
        else:
            if ln.strip() == "endmodule":
                for ctype, rem in pending.items():
                    for inst, clk, d0, d1, q0, q1 in rem:
                        out_lines.append(
                            f"  {ctype} {inst} (.CLK({clk}), .D0({d0}), .D1({d1}), .Q0({q0}), .Q1({q1}));"
                        )
            out_lines.append(ln)

    wdir = WORK / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = wdir / f"{name}.v"
    rtl_v.write_text("\n".join(out_lines) + "\n")
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_liberty -lib {LAT_LIB}",
        f"read_liberty -lib {V6_LIB}",
        f"read_verilog -sv {rtl_v}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {V5P_LIB} -liberty {LAT_LIB} -liberty {V6_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])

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
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [255:0] taps=0; reg [63:0] rk=0, rv=0; reg [95:0] hp=0;",
        "  wire [63:0] hc_ref, hc_opt; reg [63:0] hc_ref_d1=0;",
        "  wire [95:0] hn_ref, hn_opt; reg [95:0] hn_ref_d1=0; integer errs=0; integer checks=0;",
        f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps),.rk_in_4(rk),.rv_in_4(rv),.h_prev_in_4(hp),.hc_out_4(hc_ref),.h_next_out_4(hn_ref));",
        f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps),.rk_in_4(rk),.rv_in_4(rv),.h_prev_in_4(hp),.hc_out_4(hc_opt),.h_next_out_4(hn_opt));",
        "  initial begin #50000; rst_n=1; #50000;",
    ]
    for cyc in range(200):
        ph = cyc & 3; tp = rng.getrandbits(256); rkv = rng.getrandbits(64); rvv = rng.getrandbits(64); hpv = rng.getrandbits(96)
        tb.append("    hc_ref_d1=hc_ref; hn_ref_d1=hn_ref; clk=1; #2000;")
        if cyc >= 5:
            tb.append("    checks=checks+1; if (hc_opt !== hc_ref_d1 || hn_opt !== hn_ref_d1) errs=errs+1;")
        tb.append("    #3000;")
        tb.append(f"    phase=2'd{ph}; taps=256'h{tp:064x}; rk=64'h{rkv:016x}; rv=64'h{rvv:016x}; hp=96'h{hpv:024x};")
        tb.append("    #45000; clk=0; #50000;")
    tb += ['    $display("EQUIV_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_p = wdir / "tb_equiv.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_equiv"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV),
         str(V6_BEHAV), str(ref_muls), str(orig_dir / f"{orig}.v"), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m_eq = re.search(r"EQUIV_ERRS=(\d+)\s+CHECKS=(\d+)", sout)
    errs, checks = int(m_eq.group(1)), int(m_eq.group(2))
    if errs != 0:
        raise RuntimeError(f"EQUIV FAILED for {name}: {sout}")
    print(f"    [VERIFIED 0/{checks} errs] {name} (packed {qid} LAT_QUAD cells!)", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / "drc.rpt"
    spef_p = wdir / f"{name}.spef"
    clk_ps = 850.0
    used_util = 55
    out_txt = ""
    for util in [55, 52, 49]:
        log_p = wdir / f"openroad_u{util}.log"
        gp_dens = min(0.76, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl = f"""
set_thread_count 6
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_liberty {V6_LIB}
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
read_lef {V6_LEF}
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
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
set lo 350.0; set hi 1600.0; set best 1600.0
for {{set it 0}} {{$it < 13}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    create_clock -name clk -period $mid [get_ports clk]
    set_input_delay 20.0 -clock clk $non_clk_in
    set_output_delay 20.0 -clock clk [all_outputs]
    set ws [sta::worst_slack -max]
    if {{$ws >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
create_clock -name clk -period $best [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_WNS_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
"""
        tcl_p = wdir / f"run_u{util}.tcl"; tcl_p.write_text(tcl)
        proc = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], cwd=str(wdir), capture_output=True, text=True)
        out_txt = proc.stdout + "\n" + proc.stderr
        log_p.write_text(out_txt)
        drc_cnt = _count_drc(drc_p) if proc.returncode == 0 else -1
        print(f"    -> {name} u={util}: rc={proc.returncode} DRC={drc_cnt}", flush=True)
        if proc.returncode == 0 and drc_cnt == 0 and spef_p.exists() and "=== SPEF_POWER ===" in out_txt:
            used_util = util
            break
    else:
        raise RuntimeError(f"OpenROAD DRC!=0 for {name}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_um2 = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
    spef_delay_ps = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out_txt).group(1))
    hold_wns = float(re.search(r"HOLD_WNS_PS=([-0-9.]+)", out_txt).group(1))
    _, p_w, lk_w = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER")
    e_cyc_pj = (p_w - lk_w) * (clk_ps * 1e-12) * 1e12
    e_tok_pj = e_cyc_pj * 4
    tot_e_tok_pj = e_tok_pj * 36
    tot_die_mm2 = (die_um2 * 36) / 1e6
    return {
        "name": name, "util_used": used_util, "tritonroute_drc": 0, "equiv_errs": errs,
        "n_cells": n_cells, "n_lat_quad": qid,
        "active_area_um2": round(act, 1), "die_area_um2": round(die_um2, 1),
        "spef_delay_ps": round(spef_delay_ps, 1), "hold_wns_ps": round(hold_wns, 1),
        "spef_e_cyc_pj": round(e_cyc_pj, 4),
        "e_tok_pj_spef": round(e_tok_pj, 3),
        "total_chip_e_tok_pj_spef": round(tot_e_tok_pj, 2),
        "total_chip_die_mm2_spef": round(tot_die_mm2, 4),
        "leakage_uW": round(lk_w * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = WORK / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)
    orig_dir = WORK / "orig_v4"; orig_dir.mkdir(parents=True, exist_ok=True)
    gen_v4_cellonly_nm_rtl(orig_dir)

    W = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X = np.load(ROOT / "traces/L0_w1.npy")

    print("=== EXP 4B: POLISHING THE TWO POWER-BOUND MEP CHAMPIONS ===", flush=True)
    tag = "w1_v6_tight_stag_tcff"
    rtl_v = WORK / f"{tag}.v"
    binfo = build_w1_v6_tight_stag_tcff(tag, W, rtl_v)
    errs = verify_w1_v6(tag, rtl_v, W, X, False, 1, sim_seq)
    print(f"  [VERIFIED {errs}/768 errs] {tag:28s}: cuts={binfo['cuts']} | cells={binfo['cells']}", flush=True)

    w1_job = {"tag": tag, "rtl_v": str(rtl_v), "is_lat": False, "util_cands": [58, 55, 52, 49], "binfo": binfo, "verify_errs": errs}

    # Reuse already-completed DRC=0 u=58 run of w1_v6_tight_stag_tcff if present!
    prev_rdir = ITER_ROOT / "exp4a_custom_v6/w1/w1_v6_tight_stag_tcff"
    prev_log = prev_rdir / "openroad_u58.log"
    prev_drc = prev_rdir / "w1_v6_tight_stag_tcff.drc"
    prev_spef = prev_rdir / "w1_v6_tight_stag_tcff.spef"
    if prev_log.exists() and prev_spef.exists() and _count_drc(prev_drc) == 0 and "=== SPEF_POWER ===" in prev_log.read_text():
        out = prev_log.read_text()
        act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
        die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
        spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
        e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12
        m_h = re.search(r"HOLD_SLACK_PS=([-0-9.]+)", out)
        n_tcff = binfo["cells"].get("TCFF_1F_DUAL_CUST", 0)
        r_w1 = {
            "tag": tag, "util_used": 58, "tritonroute_drc": 0, "verify_errs": errs,
            "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1), "die_um2_per_mac": round(die_a / 9216.0, 3),
            "spef_delay_ps": round(spef_dly, 1), "hold_slack_ps": round(float(m_h.group(1)), 1) if m_h else 0.0,
            "spef_e_cyc_pj": round(e_cyc, 4), "spef_e_cyc_clk_eq_pj": round(e_cyc + n_tcff * 0.52e-3, 4),
            "leakage_uW": round(spef_lk * 1e6, 3), "cells": binfo["cells"], "wall_s": 0.1,
        }
        print(f"  [REUSED u=58 DRC=0] {tag}: SPEF={r_w1['spef_delay_ps']}ps E={r_w1['spef_e_cyc_pj']}pJ/cyc die={r_w1['die_area_um2']}um2", flush=True)
        r_cm = run_conv_mingru_quad(orig_dir, sim_seq)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(run_openroad_w1_v6, w1_job)
            f2 = ex.submit(run_conv_mingru_quad, orig_dir, sim_seq)
            r_w1 = f1.result()
            r_cm = f2.result()

    print(
        f"  [W1 POLISH] {r_w1['tag']:28s}: u={r_w1['util_used']} DRC={r_w1['tritonroute_drc']} | "
        f"SPEF={r_w1['spef_delay_ps']:6.1f}ps (hold={r_w1['hold_slack_ps']:+.0f}ps) | "
        f"E={r_w1['spef_e_cyc_pj']:.4f} pJ/cyc (clk_eq={r_w1['spef_e_cyc_clk_eq_pj']:.4f}) | "
        f"die={r_w1['die_area_um2']:.0f}um2 ({r_w1['die_um2_per_mac']} um2/MAC) ({r_w1['wall_s']}s)",
        flush=True,
    )
    print(
        f"  [CM POLISH] {r_cm['name']:28s}: u={r_cm['util_used']} DRC={r_cm['tritonroute_drc']} eq={r_cm['equiv_errs']} | "
        f"Tmin={r_cm['spef_delay_ps']:6.1f}ps (hold={r_cm['hold_wns_ps']:+.0f}ps) | "
        f"E_chip={r_cm['total_chip_e_tok_pj_spef']:6.1f} pJ/B | die_chip={r_cm['total_chip_die_mm2_spef']:.4f}mm2 ({r_cm['wall_s']}s)",
        flush=True,
    )

    out_p = WORK / "exp4b_polish_results.json"
    out_p.write_text(json.dumps({"w1_v6_tight_stag_tcff": r_w1, "blk_conv_mingru_v6_quad_cs": r_cm, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
