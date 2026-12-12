#!/usr/bin/env python3
"""Experiment 1: Arrival-Time Staggered Retiming + 2-Phase/4-Phase Latches + C=2 C-Slowing on w1 (32x288)!

Builds, bit-exact verifies (0 errors in iverilog, including 2-stream interleaved verification for C=2),
and hardens through OpenROAD TritonRoute (DRC=0) + OpenRCX 3D .spef (polite <=2 workers x 2 threads):
  1. w1_stag_p1_tcff   : 1-cut arrival-time staggered retiming (TCFF, same 1-cycle latency as w1_v5_phys!)
                         + self-dual FA24_1F Dadda + self-dual 2-level FA24_1F acc (eliminates slow COMP42!)
  2. w1_stag_p1_lat2p  : Pure 2-phase LAT_L/LAT_H staggered 1-cut + latch acc (ZERO TCFFs! Native time borrowing!)
  3. w1_stag_p2_tcff   : 2-cut arrival-time staggered retiming (TCFF, ~500ps, 35% fewer regs than wide lvl1/2!)
  4. w1_stag_p2_lat2p  : Pure 2-phase LAT_L/LAT_H 2-cut staggered (ZERO TCFFs! ~480ps + time borrowing!)
  5. w1_cslow2_p3_tcff : 3-cut staggered + C=2 C-slowed 2-stream interleaved FA24_1F acc (~380ps, ~180ps acc!)
  6. w1_cslow2_p3_lat4p: 3-cut staggered + C=2 C-slowed 2-stream interleaved acc with 4-phase LAT_H (ZERO TCFFs!)
"""
import collections
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_SC_LEF,
    ASAP7_TECH_LEF,
    OR_BIN,
    ROOT,
    SIM_COMB_V,
)
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import (
    RCX_RULES,
    SAFE_TRACKS_TCL,
    V5P_LEF,
    V5P_LIB,
    _count_drc,
    _parse_timing_power,
)

PHYS_LIB_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"
LAT_LEF = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lef"
LAT_LIB = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lib"
LAT_BEHAV = PHYS_LIB_DIR / "v5_phys_latch_ASAP7_behav.v"

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/exp1_w1")
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"

# Cell timing model (ps) from v5_phys_lib_summary.json for arrival-time staggered scheduler
D_P15, D_P7, D_FA, D_FA2, D_INV = 422.6, 246.9, 90.6, 58.3, 18.2


def build_w1_variant(
    mod_name: str,
    W: np.ndarray,
    stage_t_lims: list[float],
    cut_cells: list[tuple[str, str]],   # list of (cell_type, clk_pin_name) per cut
    lvl1_mode: str,                      # "p15", "p7", or "fa"
    acc_mode: str,                       # "tcff_c1", "lat2p_c1", "tcff_c2", "lat4p_c2"
    out_v: Path,
    use_2f_thr: float = 1e9,
) -> dict:
    """Emit bit-exact arrival-time staggered w1 matrix tile with self-dual FA24_1F tree & acc."""
    M, K = W.shape
    is_4ph = (acc_mode == "lat4p_c2")
    clk_ports = (
        "  input  wire phi0, input wire phi1, input wire phi2, input wire phi3,"
        if is_4ph else
        "  input  wire clk,"
    )
    lines = [
        "`timescale 1ns/1ps",
        f"module {mod_name} (",
        clk_ports,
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
        if sig in inv_cache:
            return inv_cache[sig]
        o = nw("ni")
        lines.append(f"  wire {o}; INV_1F_CUST u_{o} (.A({sig}), .Y({o}));")
        inv_cache[sig] = o
        stats["INV_1F_CUST"] += 1
        return o

    def mk_pol(sig: str, cur_pol: int, want_pol: int) -> str:
        return sig if cur_pol == want_pol else inv1(sig)

    def emit_dual_seq(d_list: list[str], cell_type: str, clk_sig: str, tag: str) -> list[str]:
        q_list = []
        idx = 0
        while idx < len(d_list):
            q0 = nw(f"{tag}q")
            if idx + 1 < len(d_list):
                q1 = nw(f"{tag}q")
                lines.append(f"  wire {q0}, {q1};")
                lines.append(
                    f"  {cell_type} u_{nw(tag)} (.CLK({clk_sig}), .D0({d_list[idx]}), .D1({d_list[idx+1]}), .Q0({q0}), .Q1({q1}));"
                )
                q_list.extend([q0, q1])
                idx += 2
            else:
                qd = nw(f"{tag}d")
                lines.append(f"  wire {q0}, {qd};")
                lines.append(
                    f"  {cell_type} u_{nw(tag)} (.CLK({clk_sig}), .D0({d_list[idx]}), .D1(tie0), .Q0({q0}), .Q1({qd}));"
                )
                q_list.append(q0)
                idx += 1
            stats[cell_type] += 1
        return q_list

    def insert_cut_cols(cols_in: dict, cell_type: str, clk_sig: str, tag: str, t_launch: float) -> tuple[dict, int]:
        flat = [(wt, pol, sig) for wt in sorted(cols_in.keys()) for _, pol, sig in cols_in[wt]]
        d_list = [x[2] for x in flat]
        q_list = emit_dual_seq(d_list, cell_type, clk_sig, tag)
        pcols = collections.defaultdict(list)
        for (wt, pol, _), q in zip(flat, q_list):
            pcols[wt].append((t_launch, pol, q))
        return pcols, len(flat)

    n_cuts = len(stage_t_lims)
    cut_wire_totals = [0] * len(cut_cells)

    for r in range(M):
        # Pipeline control signals (bit_start, bit_is_sign) through exact same sequence of cut_cells!
        bs_cur, sg_cur = "bit_start", "bit_is_sign"
        for ci, (ctype, csig) in enumerate(cut_cells):
            bs_n, sg_n = nw(f"bs{ci}_r{r}"), nw(f"sg{ci}_r{r}")
            lines.append(f"  wire {bs_n}, {sg_n};")
            lines.append(f"  {ctype} u_{nw(f'cr{r}c{ci}')} (.CLK({csig}), .D0({bs_cur}), .D1({sg_cur}), .Q0({bs_n}), .Q1({sg_n}));")
            stats[ctype] += 1
            bs_cur, sg_cur = bs_n, sg_n
        bs_f, sg_f = bs_cur, sg_cur
        bs_fn, sg_fn = nw(f"bsfn_r{r}"), nw(f"sgfn_r{r}")
        lines.append(f"  wire {bs_fn}, {sg_fn};")
        lines.append(f"  INVx2_ASAP7_75t_R u_{nw('ibsf')} (.A({bs_f}), .Y({bs_fn}));")
        lines.append(f"  INVx2_ASAP7_75t_R u_{nw('isgf')} (.A({sg_f}), .Y({sg_fn}));")

        # Build column 0 with arrival-time sorting (+1 direct inputs at 20ps, -1 inverted at 83.5ps!)
        cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:
                cols[0].append((20.0, 0, f"x_bit_vec[{c}]"))
            elif w == -1:
                cols[0].append((83.5, 0, f"x_inv[{c}]"))

        # Optional lvl=1 POP15_4 / POP7_3
        bits = sorted(cols[0], key=lambda x: x[0])
        nxt = collections.defaultdict(list)
        i, n = 0, len(bits)
        if lvl1_mode == "p15":
            while n - i >= 15:
                grp = bits[i:i+15]; d = max(x[0] for x in grp) + D_P15
                b0, b1, b2, b3 = nw("q0"), nw("q1"), nw("q2"), nw("q3")
                lines.append(f"  wire {b0}, {b1}, {b2}, {b3};")
                pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(15))
                lines.append(f"  MIRROR1F_POP15_4_GDS u_{nw('p15')} ({pin}, .B0({b0}), .B1({b1}), .B2({b2}), .B3({b3}));")
                for k, bs in enumerate((b0, b1, b2, b3)):
                    nxt[k].append((d, 0, bs))
                stats["MIRROR1F_POP15_4_GDS"] += 1; i += 15
            while n - i >= 7:
                grp = bits[i:i+7]; d = max(x[0] for x in grp) + D_P7
                c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                lines.append(f"  wire {c0}, {c1}, {c2};")
                pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(7))
                lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({pin}, .C0({c0}), .C1({c1}), .C2({c2}));")
                for k, cs in enumerate((c0, c1, c2)):
                    nxt[k].append((d, 0, cs))
                stats["MIRROR1F_POP7_3_GDS"] += 1; i += 7
            nxt[0].extend(bits[i:])
            cols = nxt
        elif lvl1_mode == "p7":
            while n - i >= 7:
                grp = bits[i:i+7]; d = max(x[0] for x in grp) + D_P7
                c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                lines.append(f"  wire {c0}, {c1}, {c2};")
                pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(7))
                lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({pin}, .C0({c0}), .C1({c1}), .C2({c2}));")
                for k, cs in enumerate((c0, c1, c2)):
                    nxt[k].append((d, 0, cs))
                stats["MIRROR1F_POP7_3_GDS"] += 1; i += 7
            nxt[0].extend(bits[i:])
            cols = nxt

        # Pre-cut stages: pure 3:2 self-dual FA24_1F/2F arrival-time staggered compression!
        for s in range(n_cuts):
            t_lim = stage_t_lims[s]
            while True:
                best = None
                for wt, v in cols.items():
                    if len(v) >= 3:
                        vs = sorted(v, key=lambda x: (x[0], x[1]))
                        a, b, c = vs[0], vs[1], vs[2]
                        ps = a[1] + b[1] + c[1]
                        out_pol = 0 if ps >= 2 else 1
                        want_in = 1 - out_pol
                        tin = max(a[0] + (D_INV if a[1] != want_in else 0),
                                  b[0] + (D_INV if b[1] != want_in else 0),
                                  c[0] + (D_INV if c[1] != want_in else 0))
                        use2f = (tin + D_FA > t_lim) and (tin + D_FA2 <= t_lim) and (tin >= use_2f_thr)
                        df = D_FA2 if use2f else D_FA
                        tout = tin + df
                        if tout <= t_lim:
                            cand = (tout, -len(v), wt, out_pol, want_in, use2f)
                            if best is None or cand < best:
                                best = cand
                if best is None:
                    break
                tout, _, wt, out_pol, want_in, use2f = best
                vs = sorted(cols[wt], key=lambda x: (x[0], x[1]))
                a, b, c = vs[0], vs[1], vs[2]
                cols[wt] = vs[3:]
                fa_cell = "FA24_2F_CUST" if use2f else "FA24_1F_CUST"
                sn, cn = nw("fs"), nw("fc")
                lines.append(f"  wire {sn}, {cn};")
                lines.append(
                    f"  {fa_cell} u_{nw('fa')} (.A({mk_pol(a[2], a[1], want_in)}), "
                    f".B({mk_pol(b[2], b[1], want_in)}), .CI({mk_pol(c[2], c[1], want_in)}), .SN({sn}), .CON({cn}));"
                )
                cols[wt].append((tout, out_pol, sn))
                if wt + 1 < 12:
                    cols[wt + 1].append((tout, out_pol, cn))
                stats[fa_cell] += 1

            ctype, csig = cut_cells[s]
            cols, nw_cut = insert_cut_cols(cols, ctype, csig, f"c{s}r{r}", 65.0)
            cut_wire_totals[s] += nw_cut

        # Final tree reduction: True Dadda (self-dual FA24_1F + minimal HA) down to <=2 per column!
        max_h = max((len(v) for v in cols.values()), default=0)
        d_seq = [2]
        while (3 * d_seq[-1]) // 2 < max_h:
            d_seq.append((3 * d_seq[-1]) // 2)
        d_seq.reverse()
        if max_h <= 2:
            d_seq = []
        for d_tgt in d_seq:
            nxt = collections.defaultdict(list)
            for wt in range(12):
                rem = sorted(cols.get(wt, []), key=lambda x: (x[0], x[1]))
                idx = 0
                while (len(rem) - idx) + len(nxt[wt]) > d_tgt:
                    excess = (len(rem) - idx) + len(nxt[wt]) - d_tgt
                    avail = len(rem) - idx
                    if excess >= 2 and avail >= 3:
                        a, b, c = rem[idx], rem[idx+1], rem[idx+2]; idx += 3
                        ps = a[1] + b[1] + c[1]
                        out_pol = 0 if ps >= 2 else 1
                        want_in = 1 - out_pol
                        tin = max(a[0] + (D_INV if a[1] != want_in else 0),
                                  b[0] + (D_INV if b[1] != want_in else 0),
                                  c[0] + (D_INV if c[1] != want_in else 0))
                        sn, cn = nw("fs"), nw("fc")
                        lines.append(f"  wire {sn}, {cn};")
                        lines.append(
                            f"  FA24_1F_CUST u_{nw('fa')} (.A({mk_pol(a[2], a[1], want_in)}), "
                            f".B({mk_pol(b[2], b[1], want_in)}), .CI({mk_pol(c[2], c[1], want_in)}), .SN({sn}), .CON({cn}));"
                        )
                        nxt[wt].append((tin + D_FA, out_pol, sn))
                        if wt + 1 < 12:
                            nxt[wt + 1].append((tin + D_FA, out_pol, cn))
                        stats["FA24_1F_CUST"] += 1
                    elif avail >= 2:
                        a, b = rem[idx], rem[idx+1]; idx += 2
                        ap, bp = mk_pol(a[2], a[1], 0), mk_pol(b[2], b[1], 0)
                        tin = max(a[0] + (D_INV if a[1] else 0), b[0] + (D_INV if b[1] else 0))
                        hs, hc = nw("hs"), nw("hc")
                        lines.append(f"  wire {hs}, {hc};")
                        lines.append(f"  XOR2xp5_ASAP7_75t_R u_{nw('hx')} (.A({ap}), .B({bp}), .Y({hs}));")
                        lines.append(f"  AND2x2_ASAP7_75t_R  u_{nw('ha')} (.A({ap}), .B({bp}), .Y({hc}));")
                        nxt[wt].append((tin + 50.0, 0, hs))
                        if wt + 1 < 12:
                            nxt[wt + 1].append((tin + 50.0, 0, hc))
                        stats["HA"] += 1
                    else:
                        break
                if idx < len(rem):
                    nxt[wt].extend(rem[idx:])
            cols = nxt

        # Optional post-Dadda pre-acc latch cut (e.g. for 2-phase latch pipelines!)
        for s_extra in range(n_cuts, len(cut_cells)):
            ctype, csig = cut_cells[s_extra]
            cols, nw_cut = insert_cut_cols(cols, ctype, csig, f"c{s_extra}r{r}", 65.0)
            cut_wire_totals[s_extra] += nw_cut

        # Self-dual 2-level FA24_1F Carry-Save shift-accumulator!
        # Polarity trick: (~a) ^ (~sg) == a ^ sg -> ZERO extra inverters on inverted tree outputs!
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, ns_{r}, nc_{r};")
        lines.append(f"  wire [11:0] sq_fb_{r}, cq_fb_{r};")
        lines.append(f"  wire [11:0] s1n_{r}, co1n_{r}, sh_cn_{r};")

        for b in range(12):
            v = cols.get(b, [])
            if len(v) >= 1:
                raw_a, pa = v[0][2], v[0][1]
                fa_in = nw("xa")
                lines.append(f"  wire {fa_in}; XOR2x2_ASAP7_75t_R u_{nw('xoa')} (.A({raw_a}), .B({sg_fn if pa else sg_f}), .Y({fa_in}));")
            else:
                fa_in = sg_f
            if len(v) >= 2:
                raw_b, pb = v[1][2], v[1][1]
                fb_in = nw("xb")
                lines.append(f"  wire {fb_in}; XOR2x2_ASAP7_75t_R u_{nw('xob')} (.A({raw_b}), .B({sg_fn if pb else sg_f}), .Y({fb_in}));")
            else:
                fb_in = sg_f

            if b == 0:
                sh_s = "tie0"
                lines.append(f"  assign sh_cn_{r}[0] = tie1;")
            else:
                sh_s = nw("shs")
                lines.append(f"  wire {sh_s}; AND2x2_ASAP7_75t_R u_{nw('as')} (.A({bs_fn}), .B(sq_fb_{r}[{b-1}]), .Y({sh_s}));")
                lines.append(f"  NAND2xp33_ASAP7_75t_R u_{nw('nc')} (.A({bs_fn}), .B(cq_fb_{r}[{b-1}]), .Y(sh_cn_{r}[{b}]));")

            # Level 1 of acc: FA24_1F(fa_in, fb_in, sh_s) -> inverted (s1n, co1n)!
            lines.append(
                f"  FA24_1F_CUST u_{nw('afa1')} (.A({fa_in}), .B({fb_in}), .CI({sh_s}), .SN(s1n_{r}[{b}]), .CON(co1n_{r}[{b}]));"
            )
            stats["FA24_1F_CUST"] += 1

        if acc_mode in ("tcff_c1", "lat2p_c1"):
            # Single-cycle 2-level self-dual FA24_1F acc (~182 ps vs 346 ps COMP42!)
            for b in range(12):
                co_prev = "tie1" if b == 0 else f"co1n_{r}[{b-1}]"
                lines.append(
                    f"  FA24_1F_CUST u_{nw('afa2')} (.A(s1n_{r}[{b}]), .B({co_prev}), .CI(sh_cn_{r}[{b}]), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));"
                )
                stats["FA24_1F_CUST"] += 1

            if acc_mode == "tcff_c1":
                for b in range(12):
                    c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
                    lines.append(
                        f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
                    )
                    stats["TCFF_1F_DUAL_CUST"] += 1
                lines.append(f"  assign sq_fb_{r} = sq_{r}; assign cq_fb_{r} = cq_{r};")
            else:
                # Pure 2-phase latch acc: LAT_L_acc (closes posedge) -> LAT_H_fb (closes negedge)!
                for b in range(12):
                    c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
                    lines.append(
                        f"  LAT_L_1F_DUAL_CUST u_{nw('alacc')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
                    )
                    lines.append(
                        f"  LAT_H_1F_DUAL_CUST u_{nw('ahfb')} (.CLK(clk), .D0(sq_{r}[{b}]), .D1(cq_{r}[{b}]), .Q0(sq_fb_{r}[{b}]), .Q1(cq_fb_{r}[{b}]));"
                    )
                    stats["LAT_L_1F_DUAL_CUST"] += 1
                    stats["LAT_H_1F_DUAL_CUST"] += 1

        elif acc_mode == "tcff_c2":
            # C=2 C-slowed 2-stream interleaved acc: TCFF cut right between FA24_1 and FA24_2!
            mid_d = [f"s1n_{r}[{b}]" for b in range(12)] + [f"co1n_{r}[{b}]" for b in range(11)] + [f"sh_cn_{r}[{b}]" for b in range(1, 12)]
            mid_q = emit_dual_seq(mid_d, "TCFF_1F_DUAL_CUST", "clk", f"am{r}")
            s1n_q = mid_q[:12]
            co1n_q = mid_q[12:23]
            shcn_q = mid_q[23:34]
            for b in range(12):
                co_prev = "tie1" if b == 0 else co1n_q[b - 1]
                sh_in = "tie1" if b == 0 else shcn_q[b - 1]
                lines.append(
                    f"  FA24_1F_CUST u_{nw('afa2')} (.A({s1n_q[b]}), .B({co_prev}), .CI({sh_in}), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));"
                )
                stats["FA24_1F_CUST"] += 1
            for b in range(12):
                c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
                lines.append(
                    f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
                )
                stats["TCFF_1F_DUAL_CUST"] += 1
            lines.append(f"  assign sq_fb_{r} = sq_{r}; assign cq_fb_{r} = cq_{r};")

        elif acc_mode == "lat4p_c2":
            # C=2 C-slowed 2-stream interleaved acc using 4-phase LAT_H clocks (phi0, phi1, phi2, phi3)!
            # Tree ends at phi3 latch -> FA24_1 -> phi0 -> phi1 -> phi2 -> FA24_2 -> phi3 (output!) ->
            # WAIT: for C=2 (2 full cycles = 8 phases), let's make it super clean & minimal latches:
            # Each full cycle = phi0 -> phi1 -> phi2 -> phi3 (4 phases = 1 cycle):
            #   Tree cut 0: phi0 (0.25T)  -> tree stage 1
            #   Tree cut 1: phi2 (0.75T)  -> tree stage 2
            #   Tree cut 2: phi0 (1.25T)  -> tree stage 3 (Dadda)
            #   Tree cut 3: phi2 (1.75T)  -> FA24_1 -> phi3 (2.0T) -> phi1 (2.5T) -> FA24_2 -> phi2 (2.75T, out!) -> phi0 (3.25T) -> phi2 (3.75T) = EXACT 2.0 cycles (1.75T -> 3.75T)!
            # Even cleaner (ZERO empty pass-through latches? Wait: in 2-cycle loop, 4 half-cycle latches = 2.0 cycles!):
            #   Tree ends at phi2 (closes 0.75T) -> FA24_1 -> phi0 (closes 1.25T) -> FA24_2 -> phi2 (closes 1.75T, output!) ->
            #   phi0_fb (closes 2.25T) -> phi2_fb (closes 2.75T) -> feeds FA24_1!
            #   Check loop period: phi2(0.75T) -> FA24_1 -> phi0(1.25T) -> FA24_2 -> phi2(1.75T) -> phi0_fb(2.25T) -> phi2_fb(2.75T)!
            #   Wait: phi2(0.75T) to phi2_fb(2.75T) is EXACTLY 2.0T (2 cycles = C=2!!)!
            #   AND every latch-to-latch step is 0.5T (phi2 -> phi0 -> phi2 -> phi0 -> phi2), so 25%-duty phi0/phi2 are
            #   100% NON-OVERLAPPING (ZERO hold violations!), AND FA24_1 and FA24_2 each get 0.5T (~175-200ps)!
            mid_d = [f"s1n_{r}[{b}]" for b in range(12)] + [f"co1n_{r}[{b}]" for b in range(11)] + [f"sh_cn_{r}[{b}]" for b in range(1, 12)]
            mid_q = emit_dual_seq(mid_d, "LAT_H_1F_DUAL_CUST", "phi0", f"am0_{r}")
            s1n_q = mid_q[:12]
            co1n_q = mid_q[12:23]
            shcn_q = mid_q[23:34]
            for b in range(12):
                co_prev = "tie1" if b == 0 else co1n_q[b - 1]
                sh_in = "tie1" if b == 0 else shcn_q[b - 1]
                lines.append(
                    f"  FA24_1F_CUST u_{nw('afa2')} (.A({s1n_q[b]}), .B({co_prev}), .CI({sh_in}), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));"
                )
                stats["FA24_1F_CUST"] += 1
            # Output latch on phi2 -> feedback delay phi0 -> phi2 (total 2.0T around loop!)
            lines.append(f"  wire [11:0] sq_m_{r}, cq_m_{r};")
            for b in range(12):
                c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
                lines.append(
                    f"  LAT_H_1F_DUAL_CUST u_{nw('aout')} (.CLK(phi2), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
                )
                lines.append(
                    f"  LAT_H_1F_DUAL_CUST u_{nw('afb1')} (.CLK(phi0), .D0(sq_{r}[{b}]), .D1(cq_{r}[{b}]), .Q0(sq_m_{r}[{b}]), .Q1(cq_m_{r}[{b}]));"
                )
                lines.append(
                    f"  LAT_H_1F_DUAL_CUST u_{nw('afb2')} (.CLK(phi2), .D0(sq_m_{r}[{b}]), .D1(cq_m_{r}[{b}]), .Q0(sq_fb_{r}[{b}]), .Q1(cq_fb_{r}[{b}]));"
                )
                stats["LAT_H_1F_DUAL_CUST"] += 3

        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return {"cells": dict(stats), "cut_wires": cut_wire_totals}


def verify_w1_iverilog(
    mod_name: str,
    rtl_v: Path,
    W: np.ndarray,
    X_full: np.ndarray,
    acc_mode: str,
    sample_latency: int,
    sim_seq: Path,
) -> tuple[int, int]:
    """Bit-exact iverilog verification:
      - C=1 modes (tcff_c1, lat2p_c1): 24 tokens x 32 rows = 768 dot products!
      - C=2 modes (tcff_c2, lat4p_c2): 24 tokens Stream A + 24 DIFFERENT tokens Stream B interleaved = 1,536 dot products!
    """
    M, K = W.shape
    abits = 4
    T_sim = 24
    is_c2 = acc_mode in ("tcff_c2", "lat4p_c2")
    is_4ph = (acc_mode == "lat4p_c2")
    is_lat2p = (acc_mode == "lat2p_c1")

    XA = X_full[:T_sim, :K]
    YA = XA.astype(np.int64) @ W.T.astype(np.int64)
    if is_c2:
        XB = X_full[T_sim:2*T_sim, :K]
        YB = XB.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]

    wdir = rtl_v.parent
    tb_v = wdir / f"tb_{mod_name}.v"
    sim_bin = wdir / f"sim_{mod_name}"

    mask_a = (1 << abits) - 1
    hex_k = (K + 3) // 4

    def pack_vec(xv, bi):
        bvec = 0
        for k in range(K - 1, -1, -1):
            bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
        return bvec

    stream = []  # (stream_id, tok_idx, bi, bit_start, bit_is_sign, bvec)
    for t in range(T_sim):
        for bi in range(abits - 1, -1, -1):
            st = 1 if bi == abits - 1 else 0
            stream.append((0, t, bi, st, st, pack_vec(XA[t], bi)))
            if is_c2:
                stream.append((1, t, bi, st, st, pack_vec(XB[t], bi)))
    for _ in range(sample_latency + 4):
        stream.append((-1, -1, -1, 1, 0, 0))

    if is_4ph:
        hdr = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg phi0=0, phi1=0, phi2=0, phi3=0, bit_start=0, bit_is_sign=0;",
            f"  reg [{K-1}:0] x_bit_vec = 0;", f"  wire [{M*12-1}:0] s_flat, c_flat;",
            f"  {mod_name} dut(.phi0(phi0),.phi1(phi1),.phi2(phi2),.phi3(phi3),.bit_start(bit_start),.bit_is_sign(bit_is_sign),.x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat));",
        ]
    else:
        hdr = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, bit_start=0, bit_is_sign=0;",
            f"  reg [{K-1}:0] x_bit_vec = 0;", f"  wire [{M*12-1}:0] s_flat, c_flat;",
            f"  {mod_name} dut(.clk(clk),.bit_start(bit_start),.bit_is_sign(bit_is_sign),.x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat));",
        ]
    tb_lines = hdr + ["  integer errs = 0; integer checks = 0; reg [11:0] got_sum; initial begin #20000;"]

    for idx_s, (sid, t, bi, is_st, is_sg, bvec) in enumerate(stream):
        if is_4ph:
            # Drive inputs at start of cycle (t=0); 4 non-overlapping 25% pulses phi0, phi1, phi2, phi3!
            tb_lines.append(f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #20000;")
            tb_lines.append("    phi0=1; #20000; phi0=0; #20000;")
            tb_lines.append("    phi1=1; #20000; phi1=0; #20000;")
            tb_lines.append("    phi2=1; #20000; phi2=0; #20000;")
            tb_lines.append("    phi3=1; #20000; phi3=0; #20000;")
        elif is_lat2p:
            # Inputs driven right after posedge clk (clk=1); LAT_L_acc locks at NEXT posedge clk!
            tb_lines.append("    clk=1; #5000;")
            tb_lines.append(f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #45000;")
            tb_lines.append("    clk=0; #50000;")
        else:
            tb_lines.append(f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #50000; clk=1; #50000; clk=0;")

        if idx_s >= sample_latency and stream[idx_s - sample_latency][2] == 0:
            s_done, t_done = stream[idx_s - sample_latency][0], stream[idx_s - sample_latency][1]
            Y_ref = YA if s_done == 0 else YB
            for r in range(M):
                bias = row_neg_cnt[r] + 16
                tb_lines.append(
                    f"    checks = checks + 1; got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias & 0xFFF:03x}; "
                    f"if (got_sum !== 12'h{int(Y_ref[t_done, r]) & 0xFFF:03x}) errs = errs + 1;"
                )

    tb_lines += ['    $display("POST_SYNTH_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_v.write_text("\n".join(tb_lines) + "\n")
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV), str(rtl_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"POST_SYNTH_ERRS=(\d+)\s+CHECKS=(\d+)", out)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks == (1536 if is_c2 else 768), f"VERIFY FAILED {mod_name}: {out}"
    return errs, checks


def run_openroad_w1(spec: dict) -> dict:
    t0 = time.perf_counter()
    tag = spec["tag"]
    rtl_v = Path(spec["rtl_v"])
    acc_mode = spec["acc_mode"]
    is_lat = acc_mode in ("lat2p_c1", "lat4p_c2")
    is_4ph = (acc_mode == "lat4p_c2")
    util_cands = spec["util_cands"]

    rdir = WORK / tag
    rdir.mkdir(parents=True, exist_ok=True)
    drc_p = rdir / f"{tag}.drc"
    spef_p = rdir / f"{tag}.spef"
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)

    def clk_setup_tcl(per_var: str) -> str:
        if is_4ph:
            return f"""
set p {per_var}
create_clock -name phi0 -period $p -waveform [list 0.0 [expr {{0.25 * $p}}]] [get_ports phi0]
create_clock -name phi1 -period $p -waveform [list [expr {{0.25 * $p}}] [expr {{0.50 * $p}}]] [get_ports phi1]
create_clock -name phi2 -period $p -waveform [list [expr {{0.50 * $p}}] [expr {{0.75 * $p}}]] [get_ports phi2]
create_clock -name phi3 -period $p -waveform [list [expr {{0.75 * $p}}] $p] [get_ports phi3]
set clk_ports [list [get_ports phi0] [get_ports phi1] [get_ports phi2] [get_ports phi3]]
set non_clk_in [lsearch -inline -all -not -exact [lsearch -inline -all -not -exact [lsearch -inline -all -not -exact [lsearch -inline -all -not -exact [all_inputs] [get_ports phi0]] [get_ports phi1]] [get_ports phi2]] [get_ports phi3]]
set_input_delay 20.0 -clock phi0 $non_clk_in
set_output_delay 20.0 -clock phi2 [all_outputs]
"""
        else:
            return f"""
create_clock -name clk -period {per_var} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
"""

    if is_lat:
        tsearch_tcl = f"""
set lo 220.0; set hi 1500.0; set best 1500.0
for {{set it 0}} {{$it < 13}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    {clk_setup_tcl('$mid')}
    set ws [sta::worst_slack -max]
    if {{$ws >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
{clk_setup_tcl('$best')}
puts "LATCH_TMIN_SPEF_PS=$best"
puts "LATCH_HOLD_SLACK_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
"""
    else:
        tsearch_tcl = """
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "HOLD_SLACK_PS=[sta::worst_slack -min]"
"""

    tried = []
    used_util = util_cands[0]
    out = ""
    for util in util_cands:
        used_util = util
        gp_dens = min(0.76, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = rdir / f"run_{tag}_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_verilog {rtl_v}
link_design {tag}

{clk_setup_tcl('1500.0')}

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
detailed_placement
set_routing_layers -signal M2-M7 -clock M3-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion -verbose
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
{tsearch_tcl}
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(rdir))
        out = p.stdout + "\n" + p.stderr
        (rdir / f"openroad_u{util}.log").write_text(out)
        drc = _count_drc(drc_p)
        tried.append({"util": util, "rc": p.returncode, "drc": drc})
        print(f"    -> {tag} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
            break
    else:
        raise RuntimeError(f"OpenROAD DRC=0 failed on {tag}: tried={tried}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    spef_e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12  # power evaluated at 1500 ps period!
    m_lt = re.search(r"LATCH_TMIN_SPEF_PS=([0-9.]+)", out)
    m_lh = re.search(r"(?:LATCH_)?HOLD_SLACK_PS=([-0-9.]+)", out)
    t_eff = float(m_lt.group(1)) if m_lt else spef_dly
    hold_ps = float(m_lh.group(1)) if m_lh else 0.0
    m_bor = re.search(r"time borrowed from endpoint\s+([-0-9.]+)", out)
    # Also extract sequential vs combinational power breakdown!
    psec = out.split("=== SPEF_POWER ===")[-1]
    m_seq = re.search(r"Sequential\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", psec)
    m_cmb = re.search(r"Combinational\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", psec)
    e_seq_pj = float(m_seq.group(4)) * 1.5e-9 * 1e12 if m_seq else 0.0
    e_cmb_pj = float(m_cmb.group(4)) * 1.5e-9 * 1e12 if m_cmb else 0.0

    # Consistency note: TCFF .lib has no CLK idle internal_power while LAT_H/L .lib has 0.52 fJ/dual CLK idle power.
    # Report BOTH raw OpenSTA SPEF energy AND idle-CLK-equalized energy (+0.52 fJ/dual per TCFF) for fair apples-to-apples!
    n_tcff = spec["build_info"]["cells"].get("TCFF_1F_DUAL_CUST", 0)
    spef_e_cyc_clk_eq = spef_e_cyc + n_tcff * 0.52e-3  # 0.52 fJ = 0.00052 pJ per TCFF_1F_DUAL_CUST

    return {
        "tag": tag, "desc": spec["desc"], "acc_mode": acc_mode,
        "util_used": used_util, "util_sweep": tried, "tritonroute_drc": _count_drc(drc_p),
        "verify_errs": spec["verify_errs"], "verify_checks": spec["verify_checks"],
        "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
        "die_um2_per_mac": round(die_a / 9216.0, 3),
        "spef_delay_ps": round(t_eff, 1),
        "hold_slack_ps": round(hold_ps, 1),
        "time_borrowed_ps": round(float(m_bor.group(1)), 1) if m_bor else 0.0,
        "spef_e_cyc_pj": round(spef_e_cyc, 4),
        "spef_e_cyc_clk_eq_pj": round(spef_e_cyc_clk_eq, 4),
        "e_seq_pj": round(e_seq_pj, 4),
        "e_comb_pj": round(e_cmb_pj, 4),
        "leakage_uW": round(spef_lk * 1e6, 3),
        "cut_wires": spec["build_info"]["cut_wires"],
        "cells": spec["build_info"]["cells"],
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = WORK / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)

    W = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X = np.load(ROOT / "traces/L0_w1.npy")

    configs = [
        # 1. Mission #1A: 1-cut Arrival-Time Staggered Retiming (TCFF, same 1-cycle latency as w1_v5_phys!)
        {
            "tag": "w1_stag_p1_tcff",
            "desc": "1-cut arrival-time staggered retiming (TCFF, 1-cyc lat, self-dual FA24 tree+acc)",
            "stage_t_lims": [715.0],
            "cut_cells": [("TCFF_1F_DUAL_CUST", "clk")],
            "lvl1_mode": "p15", "acc_mode": "tcff_c1", "sample_latency": 1,
            "use_2f_thr": 500.0, "util_cands": [58, 55, 52, 49],
        },
        # 2. Mission #1B: Narrow-neck staggered cut swapped to pure 2-phase LAT_L/LAT_H (ZERO TCFFs!)
        {
            "tag": "w1_stag_p1_lat2p",
            "desc": "Narrow-neck staggered cut -> pure 2-phase LAT_L/LAT_H (ZERO TCFFs, native time borrow)",
            "stage_t_lims": [715.0],
            "cut_cells": [("LAT_L_1F_DUAL_CUST", "clk"), ("LAT_H_1F_DUAL_CUST", "clk")],
            "lvl1_mode": "p15", "acc_mode": "lat2p_c1", "sample_latency": 1,
            "use_2f_thr": 500.0, "util_cands": [55, 52, 49, 46],
        },
        # 3. Mission #4A: 2-cut Arrival-Time Staggered Retiming (TCFF, ~500ps, 35% fewer regs!)
        {
            "tag": "w1_stag_p2_tcff",
            "desc": "2-cut staggered pure-FA24 retiming (TCFF, 2-cyc lat, ~500ps)",
            "stage_t_lims": [480.0, 420.0],
            "cut_cells": [("TCFF_1F_DUAL_CUST", "clk"), ("TCFF_1F_DUAL_CUST", "clk")],
            "lvl1_mode": "fa", "acc_mode": "tcff_c1", "sample_latency": 2,
            "use_2f_thr": 1e9, "util_cands": [55, 52, 49, 46],
        },
        # 4. Mission #4B: 2-cut Staggered with pure 2-phase LAT_L/LAT_H (ZERO TCFFs!)
        {
            "tag": "w1_stag_p2_lat2p",
            "desc": "2-cut staggered pure-FA24 -> pure 2-phase LAT_L/LAT_H (ZERO TCFFs, time borrow)",
            "stage_t_lims": [480.0, 260.0, 260.0],
            "cut_cells": [
                ("LAT_L_1F_DUAL_CUST", "clk"),
                ("LAT_H_1F_DUAL_CUST", "clk"),
                ("LAT_L_1F_DUAL_CUST", "clk"),
                ("LAT_H_1F_DUAL_CUST", "clk"),
            ],
            "lvl1_mode": "fa", "acc_mode": "lat2p_c1", "sample_latency": 2,
            "use_2f_thr": 1e9, "util_cands": [52, 49, 46, 43],
        },
        # 5. Mission #4C: 3-cut Staggered + C=2 C-Slowed 2-stream interleaved FA24_1F acc (TCFF!)
        {
            "tag": "w1_cslow2_p3_tcff",
            "desc": "3-cut staggered + C=2 C-slowed 2-stream interleaved FA24 acc (TCFF, ~380ps)",
            "stage_t_lims": [360.0, 340.0, 320.0],
            "cut_cells": [("TCFF_1F_DUAL_CUST", "clk")] * 3,
            "lvl1_mode": "fa", "acc_mode": "tcff_c2", "sample_latency": 4,
            "use_2f_thr": 1e9, "util_cands": [52, 49, 46, 43],
        },
        # 6. Mission #4D: 3-cut Staggered + C=2 C-Slowed 2-stream interleaved acc with 4-phase LAT_H (ZERO TCFFs!)
        # Phase map: inputs@phi0 -> S0(~360ps) -> phi2(0.75T) -> S1(~220ps) -> phi0(1.25T) -> S2(~220ps) -> phi2(1.75T) ->
        #            S3_dadda(~180ps) -> phi2? No: S2->phi1, S3_dadda->phi2 -> FA24_1 -> phi0 -> FA24_2 -> phi2 (out)!
        # Wait: let's check exact 4-phase non-overlapping sequence:
        #   cut0=phi2 (0.75T, gives 0.75T for S0=360ps!)
        #   cut1=phi0 (1.25T, gives 0.50T for S1=200ps!)
        #   cut2=phi2 (1.75T, gives 0.50T for S2=200ps!)
        #   post-Dadda cut3=phi0 (2.25T, wait: acc expects inputs at phi2 -> so use 3 cuts: phi2, phi0, phi2?
        #   Wait: if cut0=phi2(0.75T), cut1=phi0(1.25T), cut2=phi2(1.75T) -> after cut2 comes Dadda(180ps)+FA24_1(91ps) -> phi0(2.25T) -> FA24_2 -> phi2(2.75T)!
        #   Let's check latency! Cycle 0 input: cut0@c0.phi2, cut1@c1.phi0, cut2@c1.phi2, acc_A@c2.phi0, acc_B(out)@c2.phi2!
        #   Wait: sample_latency = 2 cycles! Let's check C=2 feedback: acc_B@c2.phi2 -> afb1@c3.phi0 -> afb2@c3.phi2 -> acc_A@c4.phi0 (EXACTLY 2 cycles after c2.phi0!!)
        {
            "tag": "w1_cslow2_p3_lat4p",
            "desc": "3-cut staggered + C=2 C-slowed 2-stream interleaved acc (4-phase LAT_H, ZERO TCFFs!)",
            "stage_t_lims": [360.0, 260.0, 220.0],
            "cut_cells": [
                ("LAT_H_1F_DUAL_CUST", "phi2"),
                ("LAT_H_1F_DUAL_CUST", "phi0"),
                ("LAT_H_1F_DUAL_CUST", "phi2"),
            ],
            "lvl1_mode": "fa", "acc_mode": "lat4p_c2", "sample_latency": 2,
            "use_2f_thr": 1e9, "util_cands": [49, 46, 43, 40],
        },
    ]

    print("=== EXP 1: GENERATING & BIT-EXACT VERIFYING ALL 6 w1 VARIANTS IN IVERILOG ===", flush=True)
    jobs = []
    for cfg in configs:
        rtl_v = WORK / f"{cfg['tag']}.v"
        binfo = build_w1_variant(
            cfg["tag"], W, cfg["stage_t_lims"], cfg["cut_cells"],
            cfg["lvl1_mode"], cfg["acc_mode"], rtl_v, use_2f_thr=cfg["use_2f_thr"],
        )
        errs, checks = verify_w1_iverilog(cfg["tag"], rtl_v, W, X, cfg["acc_mode"], cfg["sample_latency"], sim_seq)
        print(
            f"  [VERIFIED 0/{checks} errs] {cfg['tag']:18s}: cut_wires={binfo['cut_wires']} | cells={binfo['cells']}",
            flush=True,
        )
        jobs.append({**cfg, "rtl_v": str(rtl_v), "build_info": binfo, "verify_errs": errs, "verify_checks": checks})

    print("\n=== EXP 1: OPENROAD TRITONROUTE (DRC=0) + OPENRCX 3D .SPEF (2 workers x 2 threads) ===", flush=True)
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_openroad_w1, j): j["tag"] for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results[r["tag"]] = r
            print(
                f"  [DONE] {r['tag']:18s}: u={r['util_used']} DRC={r['tritonroute_drc']} | "
                f"SPEF={r['spef_delay_ps']:6.1f}ps (bor={r['time_borrowed_ps']:5.1f}ps hold={r['hold_slack_ps']:+5.1f}ps) | "
                f"E={r['spef_e_cyc_pj']:.4f} pJ/cyc (clk_eq={r['spef_e_cyc_clk_eq_pj']:.4f}) | "
                f"die={r['die_area_um2']:.0f}um2 ({r['die_um2_per_mac']} um2/MAC) | lk={r['leakage_uW']:.3f}uW ({r['wall_s']}s)",
                flush=True,
            )

    out_p = WORK / "exp1_w1_results.json"
    out_p.write_text(json.dumps({"w1_variants": results, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (total wall={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
