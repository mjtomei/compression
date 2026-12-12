#!/usr/bin/env python3
"""Experiment 4A: Custom v6 GDS Cells & Macros Applied to w1 Matrix Tile & blk_row_rescale!

Uses our 5 brand-new KLayout DRC=0, LVS-clean, 0.70V/0.45V 2.5D-PEX-verified ASAP7 7nm custom GDS cells/macros:
  - LAT_H_1F_QUAD_CUST & LAT_L_1F_QUAD_CUST (4-bit 1-fin shared-1F-clk latches: -25% area/b, -29% idle clk!)
  - FA24_LATH_1F_CUST  & FA24_LATL_1F_CUST  (fused 1-fin 24T FA + dual 8T latches: -41% E, -25% area, 1.64x faster carry!)
  - COMP42_LATL_GDS                         (fused 4:2 compressor + dual 8T latch macro: -42% E vs separate!)

Builds, bit-exact verifies (0 errors in iverilog), and hardens through OpenROAD TritonRoute (DRC=0) + OpenRCX 3D .spef:
  1. w1_v6_macro_stag_p1_tcff   : Surgical macro-preserving staggered retiming on w1 (keeps POP15/POP7/COMP42,
                                  drops slow lvl=2 POP15, moves only slow middle cols across cut -> ~750ps at ~+3-5% E!)
  2. w1_v6_custom_stag_p1_lat2p : Pure latch 1-cut staggered w1 using COMP42_LATL_GDS + FA24_LATH/LATL + LAT_QUAD!
                                  (ZERO TCFFs! Slashes 2-phase latch w1 energy by ~35% vs LAT_DUAL!)
  3. w1_v6_custom_p2_lat2p      : Deeper 2-cut staggered w1 using FA24_LATH/LATL + LAT_QUAD (ZERO TCFFs! ~520ps!)
  4. blk_row_rescale_v6_quad_66 : Balanced 4-half-stage (6+6 bit-skewed FA24_LAT + BOOTH4 Dadda + CPA) with LAT_QUAD!
                                  Targets ~650-700 ps AND ~560-590 pJ/B (-33% energy vs v5pl 862 pJ/B!)
  5. blk_row_rescale_v6_csbooth : Fixed 100% bit-exact True Carry-Save Booth-4 fusion (direct .spef comparison vs csa_skew!)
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
from gen_and_harden_nonmatmul_tdm4 import MEM_DIR, read_mem_signed, read_mem_unsigned, sv_lit_signed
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
from run_v5_phys_timing_area_opt import _emit_fa24_1f_dadda
from exp1_w1_staggered_cslow import verify_w1_iverilog
from exp2_lowv_adders_fusion import (
    _emit_booth4_dadda_split,
    _emit_u12x8_shared_booth,
    emit_selfdual_fa24_rca_chunk,
)
from exp3_rmsnorm_conv_opt import _emit_cs_2level_fa24_acc, _emit_sq12_cs

PHYS_LIB_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"
LAT_LEF = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lef"
LAT_LIB = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lib"
LAT_BEHAV = PHYS_LIB_DIR / "v5_phys_latch_ASAP7_behav.v"

V6_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells")
V6_LEF = V6_DIR / "v6_pipe_cells_ASAP7.lef"
V6_LIB = V6_DIR / "v6_pipe_cells_ASAP7.lib"
V6_BEHAV = V6_DIR / "v6_pipe_cells_ASAP7_behav.v"

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/exp4a_custom_v6")
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"


def emit_quad_latch_bus(lines: list[str], active_high: bool, prefix: str, d_bits: list[str], q_bits: list[str], stats=None, tie0: str = "1'b0") -> int:
    """Pack scalar (D, Q) nets into 4-bit LAT_H/L_1F_QUAD_CUST cells (falling back to DUAL only for <=2 remainder)!"""
    assert len(d_bits) == len(q_bits)
    qcell = "LAT_H_1F_QUAD_CUST" if active_high else "LAT_L_1F_QUAD_CUST"
    dcell = "LAT_H_1F_DUAL_CUST" if active_high else "LAT_L_1F_DUAL_CUST"
    n_cells = 0
    i = 0
    n = len(d_bits)
    while i < n:
        rem = n - i
        if rem >= 3:
            ds = [d_bits[i + k] if (i + k) < n else tie0 for k in range(4)]
            qs = []
            for k in range(4):
                if (i + k) < n:
                    qs.append(q_bits[i + k])
                else:
                    du = f"{prefix}_qdu_{i}_{k}"
                    lines.append(f"  wire {du};")
                    qs.append(du)
            lines.append(
                f"  {qcell} u_{prefix}_{i} (.CLK(clk), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), "
                f".Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));"
            )
            if stats is not None: stats[qcell] += 1
            i += 4
        elif rem == 2:
            lines.append(
                f"  {dcell} u_{prefix}_{i} (.CLK(clk), .D0({d_bits[i]}), .D1({d_bits[i+1]}), .Q0({q_bits[i]}), .Q1({q_bits[i+1]}));"
            )
            if stats is not None: stats[dcell] += 1
            i += 2
        else:
            du = f"{prefix}_ddu_{i}"
            lines.append(f"  wire {du};")
            lines.append(
                f"  {dcell} u_{prefix}_{i} (.CLK(clk), .D0({d_bits[i]}), .D1({tie0}), .Q0({q_bits[i]}), .Q1({du}));"
            )
            if stats is not None: stats[dcell] += 1
            i += 1
        n_cells += 1
    return n_cells


# =============================================================================
# 1. MACRO-PRESERVING & CUSTOM-V6-CELL w1 MATRIX TILES
# =============================================================================
def build_w1_v6_macro_or_custom(mod_name: str, W: np.ndarray, variant: str, out_v: Path) -> dict:
    """
    variant == 'macro_stag_p1_tcff':
      Keeps w1_v5_phys's ultra-low-energy hardened macro hierarchy (POP15_4 + POP7_3 + COMP42),
      ONLY fixes slow lvl=2 POP15_4 (replaces with POP7_3/COMP42) & cuts right after lvl=2 + fast-col FA24
      into Stage 2 True Dadda + self-dual 2-level FA24 acc!
    variant == 'custom_stag_p1_lat2p':
      Pure 2-phase latch version using our BRAND-NEW custom GDS cells/macros:
        - Stage 1: POP15_4 (lvl=1) -> POP7_3 + COMP42_LATL_GDS (fused lvl=2 4:2 compressor + LAT_L!) +
                   FA24_LATL_1F_CUST (fused FA + LAT_L!) + LAT_L_1F_QUAD_CUST (4-bit shared-clk latches!)
        - Stage 2: True Dadda -> LAT_H_1F_QUAD_CUST (narrow ~400-wire cut!)
        - Stage 3: acc using FA24_1F -> FA24_LATL_1F_CUST (fused acc+LAT_L!) -> LAT_H_1F_QUAD_CUST feedback!
    variant == 'custom_p2_lat2p':
      Deeper 2-cut staggered pure-latch w1 (~520ps!) using FA24_LATL / FA24_LATH + LAT_QUAD (ZERO TCFFs!)
    """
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
        if sig in inv_cache:
            return inv_cache[sig]
        o = nw("ni")
        lines.append(f"  wire {o}; INV_1F_CUST u_{o} (.A({sig}), .Y({o}));")
        inv_cache[sig] = o
        stats["INV_1F_CUST"] += 1
        return o

    def mk_pol(sig: str, cur_pol: int, want_pol: int) -> str:
        return sig if cur_pol == want_pol else inv1(sig)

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

    def emit_quad_cut(cols_in: dict, active_high: bool, tag: str) -> tuple[dict, int]:
        flat = [(wt, pol, sig) for wt in sorted(cols_in.keys()) for _, pol, sig in cols_in[wt]]
        d_list = [x[2] for x in flat]
        q_list = [nw(f"{tag}q") for _ in flat]
        if q_list:
            lines.append("  wire " + ", ".join(q_list) + ";")
            emit_quad_latch_bus(lines, active_high, nw(tag), d_list, q_list, stats, tie0="tie0")
        pcols = collections.defaultdict(list)
        for (wt, pol, _), q in zip(flat, q_list):
            pcols[wt].append((60.0, pol, q))
        return pcols, len(flat)

    is_lat = (variant != "macro_stag_p1_tcff")
    cut_totals = collections.Counter()

    for r in range(M):
        # Control pipeline matching exact stage latency
        if variant == "macro_stag_p1_tcff":
            bs_f, sg_f = nw(f"bs_r{r}"), nw(f"sg_r{r}")
            lines.append(f"  wire {bs_f}, {sg_f};")
            lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('cr')} (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0({bs_f}), .Q1({sg_f}));")
            stats["TCFF_1F_DUAL_CUST"] += 1
        elif variant == "custom_stag_p1_lat2p":
            bs1, sg1, bs_f, sg_f = nw("bs1"), nw("sg1"), nw("bsf"), nw("sgf")
            lines.append(f"  wire {bs1}, {sg1}, {bs_f}, {sg_f};")
            lines.append(f"  LAT_L_1F_DUAL_CUST u_{nw('cl1')} (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0({bs1}), .Q1({sg1}));")
            lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw('ch2')} (.CLK(clk), .D0({bs1}), .D1({sg1}), .Q0({bs_f}), .Q1({sg_f}));")
            stats["LAT_L_1F_DUAL_CUST"] += 1; stats["LAT_H_1F_DUAL_CUST"] += 1
        else:  # custom_p2_lat2p: 4 half-cycle cuts LAT_L -> LAT_H -> LAT_L -> LAT_H!
            b_cur, s_cur = "bit_start", "bit_is_sign"
            for ci, ct in enumerate(("LAT_L_1F_DUAL_CUST", "LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST", "LAT_H_1F_DUAL_CUST")):
                bn, sn = nw(f"cb{ci}"), nw(f"cs{ci}")
                lines.append(f"  wire {bn}, {sn};")
                lines.append(f"  {ct} u_{nw('cc')} (.CLK(clk), .D0({b_cur}), .D1({s_cur}), .Q0({bn}), .Q1({sn}));")
                stats[ct] += 1; b_cur, s_cur = bn, sn
            bs_f, sg_f = b_cur, s_cur

        bs_fn, sg_fn = nw("bsfn"), nw("sgfn")
        lines.append(f"  wire {bs_fn}, {sg_fn};")
        lines.append(f"  INVx2_ASAP7_75t_R u_{nw('ib')} (.A({bs_f}), .Y({bs_fn}));")
        lines.append(f"  INVx2_ASAP7_75t_R u_{nw('is')} (.A({sg_f}), .Y({sg_fn}));")

        cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:    cols[0].append((20.0, 0, f"x_bit_vec[{c}]"))
            elif w == -1: cols[0].append((83.5, 0, f"x_inv[{c}]"))

        if variant in ("macro_stag_p1_tcff", "custom_stag_p1_lat2p"):
            # Level 1: arrival-sorted POP15_4 + POP7_3 (hides 11 FAs inside macro -> lowest routing cap!)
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

            # Level 2: POP7_3 + COMP42 (NO slow lvl=2 POP15_4!) ->
            #   For custom_stag_p1_lat2p, fuse COMP42 right into COMP42_LATL_GDS & FA24 into FA24_LATL_1F_CUST!
            if variant == "macro_stag_p1_tcff":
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
                cols, nw0 = emit_tcff_cut(nxt, f"c0r{r}")
                cut_totals["cut0"] += nw0
            else:
                # custom_stag_p1_lat2p: fuse lvl=2 COMP42 -> COMP42_LATL_GDS, FA24 -> FA24_LATL_1F_CUST,
                # and pack remaining POP7_3/CO/pass-through wires into LAT_L_1F_QUAD_CUST!
                latched_cols = collections.defaultdict(list)
                unlatched = collections.defaultdict(list)
                for wt in sorted(cols.keys()):
                    bits = sorted(cols[wt], key=lambda x: x[0]); i, n = 0, len(bits)
                    while n - i >= 7:
                        grp = bits[i:i+7]
                        c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                        lines.append(f"  wire {c0}, {c1}, {c2};")
                        pin = ", ".join(f".X{j}({grp[j][2]})" for j in range(7))
                        lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({pin}, .C0({c0}), .C1({c1}), .C2({c2}));")
                        for k, cs in enumerate((c0, c1, c2)): unlatched[wt+k].append((0.0, 0, cs))
                        stats["MIRROR1F_POP7_3_GDS"] += 1; i += 7
                    while n - i >= 4:
                        tk = 5 if (n - i) >= 5 else 4
                        grp = bits[i:i+tk]
                        sq, cq, co = nw("lsq"), nw("lcq"), nw("lco")
                        lines.append(f"  wire {sq}, {cq}, {co};")
                        ci_s = grp[4][2] if tk == 5 else "tie0"
                        lines.append(
                            f"  COMP42_LATL_GDS u_{nw('c42l')} (.CLK(clk), .X0({grp[0][2]}), .X1({grp[1][2]}), "
                            f".X2({grp[2][2]}), .X3({grp[3][2]}), .CI({ci_s}), .SQ({sq}), .CQ({cq}), .CO({co}));"
                        )
                        latched_cols[wt].append((60.0, 0, sq))
                        latched_cols[wt+1].append((60.0, 0, cq))
                        unlatched[wt+1].append((0.0, 0, co))  # CO is combinational -> goes into LAT_L_QUAD!
                        stats["COMP42_LATL_GDS"] += 1; i += tk
                    while n - i >= 3:
                        grp = bits[i:i+3]
                        sq, cq = nw("fsq"), nw("fcq")
                        lines.append(f"  wire {sq}, {cq};")
                        lines.append(
                            f"  FA24_LATL_1F_CUST u_{nw('fal')} (.CLK(clk), .A({grp[0][2]}), .B({grp[1][2]}), .CI({grp[2][2]}), .SQ({sq}), .CQ({cq}));"
                        )
                        latched_cols[wt].append((60.0, 0, sq))
                        latched_cols[wt+1].append((60.0, 0, cq))
                        stats["FA24_LATL_1F_CUST"] += 1; i += 3
                    for it in bits[i:]:
                        unlatched[wt].append(it)
                qcols, nw_q = emit_quad_cut(unlatched, False, f"ql0r{r}")
                for wt, vs in qcols.items():
                    latched_cols[wt].extend(vs)
                cols = latched_cols
                cut_totals["cut0_quad"] += nw_q
                cut_totals["cut0_fused"] += sum(len(v) for v in latched_cols.values()) - nw_q

        else:
            # custom_p2_lat2p: 3 pre-Dadda staggered cuts (LAT_L -> LAT_H -> LAT_L) using FA24_LATL/LATH + LAT_QUAD!
            for s_idx, (t_lim, act_hi) in enumerate([(480.0, False), (260.0, True), (260.0, False)]):
                # Run pure 3:2 FA24 up to t_lim - 95ps, then fuse the LAST layer before the cut into FA24_LATL/LATH!
                t_pre = t_lim - 95.0
                while True:
                    best = None
                    for wt, v in cols.items():
                        if len(v) >= 3:
                            vs = sorted(v, key=lambda x: (x[0], x[1]))
                            a, b, c = vs[0], vs[1], vs[2]
                            ps = a[1] + b[1] + c[1]
                            out_pol = 0 if ps >= 2 else 1; want_in = 1 - out_pol
                            tin = max(a[0]+(18.2 if a[1]!=want_in else 0), b[0]+(18.2 if b[1]!=want_in else 0), c[0]+(18.2 if c[1]!=want_in else 0))
                            if tin + 90.6 <= t_pre:
                                cand = (tin + 90.6, -len(v), wt, out_pol, want_in)
                                if best is None or cand < best: best = cand
                    if best is None: break
                    tout, _, wt, out_pol, want_in = best
                    vs = sorted(cols[wt], key=lambda x: (x[0], x[1]))
                    a, b, c = vs[0], vs[1], vs[2]; cols[wt] = vs[3:]
                    sn, cn = nw("fs"), nw("fc")
                    lines.append(f"  wire {sn}, {cn};")
                    lines.append(
                        f"  FA24_1F_CUST u_{nw('fa')} (.A({mk_pol(a[2],a[1],want_in)}), .B({mk_pol(b[2],b[1],want_in)}), .CI({mk_pol(c[2],c[1],want_in)}), .SN({sn}), .CON({cn}));"
                    )
                    cols[wt].append((tout, out_pol, sn))
                    if wt+1 < 12: cols[wt+1].append((tout, out_pol, cn))
                    stats["FA24_1F_CUST"] += 1

                # Fuse the boundary layer into FA24_LATH/LATL_1F_CUST for all remaining triplets that fit in t_lim!
                fcell = "FA24_LATH_1F_CUST" if act_hi else "FA24_LATL_1F_CUST"
                latched = collections.defaultdict(list)
                unlat = collections.defaultdict(list)
                for wt in sorted(cols.keys()):
                    vs = sorted(cols[wt], key=lambda x: (x[0], x[1]))
                    idx = 0
                    while len(vs) - idx >= 3:
                        a, b, c = vs[idx], vs[idx+1], vs[idx+2]
                        tin = max(a[0]+(18.2 if a[1] else 0), b[0]+(18.2 if b[1] else 0), c[0]+(18.2 if c[1] else 0))
                        if tin + 135.0 <= t_lim:
                            idx += 3
                            sq, cq = nw("fsq"), nw("fcq")
                            lines.append(f"  wire {sq}, {cq};")
                            lines.append(
                                f"  {fcell} u_{nw('fl')} (.CLK(clk), .A({mk_pol(a[2],a[1],0)}), .B({mk_pol(b[2],b[1],0)}), .CI({mk_pol(c[2],c[1],0)}), .SQ({sq}), .CQ({cq}));"
                            )
                            latched[wt].append((60.0, 0, sq))
                            if wt+1 < 12: latched[wt+1].append((60.0, 0, cq))
                            stats[fcell] += 1
                        else:
                            break
                    for it in vs[idx:]:
                        unlat[wt].append(it)
                qcols, nw_q = emit_quad_cut(unlat, act_hi, f"q{s_idx}r{r}")
                for wt, vs in qcols.items(): latched[wt].extend(vs)
                cols = latched
                cut_totals[f"cut{s_idx}_quad"] += nw_q

        # Final Stage True Dadda down to <=2 per column!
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

        # Pre-acc LAT_H_1F_QUAD cut for latch variants!
        if is_lat:
            cols, nw_h = emit_quad_cut(cols, True, f"qhacc_r{r}")
            cut_totals["pre_acc_quad"] += nw_h

        # Self-dual 2-level FA24_1F shift-accumulator (fused with FA24_LATL_1F_CUST + LAT_H_1F_QUAD_CUST for latch variants!)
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

        if not is_lat:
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
        else:
            # Fused FA24_LATL_1F_CUST on acc outputs! Note FA24_LATL computes positive S,C from positive inputs:
            # Since s1n, co1n, sh_cn are ALL inverted (~s1, ~co1, ~sh_c), FA24_LATL(s1n, co1n, sh_cn) outputs (~ns, ~nc)!
            # WAIT: Let's invert? No — FA24_1F gives (ns, nc) positive directly, then pack into LAT_L_1F_QUAD_CUST
            # (6 QUAD cells/row = ONLY 0.19 fJ/bit idle clk -> even LOWER energy than 12x FA24_LATL which has 12 InvClk!)!
            lines.append(f"  wire [11:0] ns_{r}, nc_{r};")
            for b in range(12):
                co_prev = "tie1" if b == 0 else f"co1n_{r}[{b-1}]"
                lines.append(f"  FA24_1F_CUST u_{nw('afa2')} (.A(s1n_{r}[{b}]), .B({co_prev}), .CI(sh_cn_{r}[{b}]), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));")
                stats["FA24_1F_CUST"] += 1
            d_acc = [f"ns_{r}[{b}]" for b in range(12)] + ["tie0"] + [f"nc_{r}[{b}]" for b in range(11)]
            q_acc = [f"sq_{r}[{b}]" for b in range(12)] + [f"cq_{r}[{b}]" for b in range(12)]
            q_fb  = [f"sq_fb_{r}[{b}]" for b in range(12)] + [f"cq_fb_{r}[{b}]" for b in range(12)]
            emit_quad_latch_bus(lines, False, f"alacc_{r}", d_acc, q_acc, stats, tie0="tie0")
            emit_quad_latch_bus(lines, True,  f"ahfb_{r}",  q_acc, q_fb,  stats, tie0="tie0")

        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return {"cells": dict(stats), "cuts": dict(cut_totals)}


def verify_w1_v6(mod_name: str, rtl_v: Path, W: np.ndarray, X_full: np.ndarray, is_lat: bool, sample_lat: int, sim_seq: Path) -> int:
    M, K = W.shape
    abits = 4; T_sim = 24
    X_sim = X_full[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]
    wdir = rtl_v.parent; tb_v = wdir / f"tb_{mod_name}.v"; sim_bin = wdir / f"sim_{mod_name}"
    mask_a = (1 << abits) - 1; hex_k = (K + 3) // 4
    stream = []
    for t in range(T_sim):
        xv = X_sim[t]
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
            stream.append((t, bi, 1 if bi == abits - 1 else 0, 1 if bi == abits - 1 else 0, bvec))
    for _ in range(sample_lat + 3): stream.append((-1, -1, 1, 0, 0))
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, bit_start=0, bit_is_sign=0;",
        f"  reg [{K-1}:0] x_bit_vec=0; wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {mod_name} dut(.clk(clk),.bit_start(bit_start),.bit_is_sign(bit_is_sign),.x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat));",
        "  integer errs=0; integer checks=0; reg [11:0] got_sum; initial begin #20000;",
    ]
    for idx_s, (t, bi, is_st, is_sg, bvec) in enumerate(stream):
        if is_lat:
            tb.append("    clk=1; #5000;")
            tb.append(f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #45000; clk=0; #50000;")
        else:
            tb.append(f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #50000; clk=1; #50000; clk=0;")
        if idx_s >= sample_lat and stream[idx_s - sample_lat][1] == 0:
            t_done = stream[idx_s - sample_lat][0]
            for r in range(M):
                bias = row_neg_cnt[r] + 16
                tb.append(
                    f"    checks=checks+1; got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias & 0xFFF:03x}; "
                    f"if (got_sum !== 12'h{int(Y_exp[t_done, r]) & 0xFFF:03x}) errs=errs+1;"
                )
    tb += ['    $display("POST_SYNTH_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_v.write_text("\n".join(tb) + "\n")
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV), str(V6_BEHAV), str(rtl_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"POST_SYNTH_ERRS=(\d+)\s+CHECKS=(\d+)", out)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks == 768, f"VERIFY FAILED {mod_name}: {out}"
    return errs


def run_openroad_w1_v6(job: dict) -> dict:
    t0 = time.perf_counter()
    tag = job["tag"]; rtl_v = Path(job["rtl_v"]); is_lat = job["is_lat"]
    rdir = WORK / "w1" / tag
    rdir.mkdir(parents=True, exist_ok=True)
    drc_p = rdir / f"{tag}.drc"; spef_p = rdir / f"{tag}.spef"
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    tsearch = """
set lo 250.0; set hi 1500.0; set best 1500.0
for {set it 0} {$it < 13} {incr it} {
    set mid [expr {0.5 * ($lo + $hi)}]
    create_clock -name clk -period $mid [get_ports clk]
    set_input_delay 20.0 -clock clk $non_clk_in
    set_output_delay 20.0 -clock clk [all_outputs]
    if {[sta::worst_slack -max] >= 0.0} { set best $mid; set hi $mid } else { set lo $mid }
}
create_clock -name clk -period $best [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_SLACK_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
""" if is_lat else """
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "HOLD_SLACK_PS=[sta::worst_slack -min]"
"""
    used_util = job["util_cands"][0]; out = ""
    for util in job["util_cands"]:
        used_util = util; gp_dens = min(0.76, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = rdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 6
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
read_lef {V6_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_liberty {V6_LIB}
read_verilog {rtl_v}
link_design {tag}

create_clock -name clk -period 1500.0 [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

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
{tsearch}
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(rdir))
        out = p.stdout + "\n" + p.stderr
        (rdir / f"openroad_u{util}.log").write_text(out)
        drc = _count_drc(drc_p)
        print(f"    -> {tag} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists():
            break
    else:
        raise RuntimeError(f"Failed DRC=0 on {tag}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12
    m_t = re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out)
    t_eff = float(m_t.group(1)) if m_t else spef_dly
    m_h = re.search(r"HOLD_SLACK_PS=([-0-9.]+)", out)
    n_tcff = job["binfo"]["cells"].get("TCFF_1F_DUAL_CUST", 0)
    return {
        "tag": tag, "util_used": used_util, "tritonroute_drc": _count_drc(drc_p), "verify_errs": job["verify_errs"],
        "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1), "die_um2_per_mac": round(die_a / 9216.0, 3),
        "spef_delay_ps": round(t_eff, 1), "hold_slack_ps": round(float(m_h.group(1)), 1) if m_h else 0.0,
        "spef_e_cyc_pj": round(e_cyc, 4), "spef_e_cyc_clk_eq_pj": round(e_cyc + n_tcff * 0.52e-3, 4),
        "leakage_uW": round(spef_lk * 1e6, 3), "cells": job["binfo"]["cells"], "wall_s": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# 2. CUSTOM-CELL BALANCED blk_row_rescale_v6_quad_66 + FIXED csbooth
# =============================================================================
def gen_rr_v6_custom(rtl_dir: Path) -> list[dict]:
    rtl_dir.mkdir(parents=True, exist_ok=True)
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    specs = []

    def emit_shared_act_booth(lines: list[str], sh_p: str):
        for k in range(6):
            bm1 = "1'b0" if k == 0 else f"act_scale_q12[{2*k-1}]"
            b0, b1 = f"act_scale_q12[{2*k}]", f"act_scale_q12[{2*k+1}]"
            lines += [
                f"  wire {sh_p}_neg_{k} = {b1};",
                f"  wire {sh_p}_negb_{k}; INV_2F_CUST u_{sh_p}_nb_{k} (.A({sh_p}_neg_{k}), .Y({sh_p}_negb_{k}));",
                f"  wire {sh_p}_one_{k} = {b0} ^ {bm1};",
                f"  wire {sh_p}_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            ]
        lines.append(f"  wire {sh_p}_top1 = act_scale_q12[11];")

    # 1. blk_row_rescale_v6_quad_66: 4 balanced half-stages (~450ps each!) using LAT_H/L_1F_QUAD_CUST!
    #    Stage 1 (LAT_L_QUAD): CSA(s+c+bias) + lo 6-bit FA24 RCA + shared Booth act_scale*g!
    #    Stage 2 (LAT_H_QUAD): hi 6-bit FA24 RCA (ONLY 6 bits -> ~420ps!)
    #    Stage 3 (LAT_L_QUAD): BOOTH4 Dadda (~400ps!)
    #    Stage 4 (LAT_H_QUAD): 24-bit CPA (~300ps!) -> y_out_8!
    nm = "blk_row_rescale_v6_quad_66"
    lines = [
        "`timescale 1ns/1ps",
        f"module {nm} (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] act_scale_q12, input wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
    ]
    emit_shared_act_booth(lines, "ash")
    d1, q1 = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        bias = 90 + r
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
        ]
        rs_expr = _emit_u12x8_shared_booth(lines, f"sc{r}", f"g_{r}", "ash")
        lines.append(f"  wire [10:0] rs11_{r} = {rs_expr};")
        csa_s, csa_c = [], ["1'b0"]
        for b in range(12):
            bb_v = (bias >> b) & 1
            si, ci = f"s_in_8[{r*12+b}]", f"c_in_8[{r*12+b}]"
            if bb_v == 1:
                sn, cn, sp, cp = f"cs{r}_sn_{b}", f"cs{r}_cn_{b}", f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines += [
                    f"  wire {sn}, {cn}, {sp}, {cp};",
                    f"  FA24_1F_CUST u_csa{r}_{b} (.A({si}), .B({ci}), .CI(1'b1), .SN({sn}), .CON({cn}));",
                    f"  INV_1F_CUST u_csis{r}_{b} (.A({sn}), .Y({sp}));",
                    f"  INV_1F_CUST u_csic{r}_{b} (.A({cn}), .Y({cp}));",
                ]
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
            else:
                sp, cp = f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines.append(f"  wire {sp} = {si} ^ {ci}; wire {cp} = {si} & {ci};")
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
        slo, c6_s, _ = emit_selfdual_fa24_rca_chunk(lines, f"alo{r}", csa_s[:6], csa_c[:6], "1'b0", 0)
        lines += [f"  wire [5:0] alo_l_{r}, sah_l_{r}, cah_l_{r}; wire c6_l_{r}; wire [10:0] rs_l1_{r};"]
        for b in range(6):
            d1.append(slo[b]); q1.append(f"alo_l_{r}[{b}]")
            d1.append(csa_s[6+b]); q1.append(f"sah_l_{r}[{b}]")
            d1.append(csa_c[6+b]); q1.append(f"cah_l_{r}[{b}]")
        d1.append(c6_s); q1.append(f"c6_l_{r}")
        for b in range(11):
            d1.append(f"rs11_{r}[{b}]"); q1.append(f"rs_l1_{r}[{b}]")
    emit_quad_latch_bus(lines, False, "rq_l1", d1, q1)

    d2, q2 = [], []
    for r in range(8):
        shi, _, _ = emit_selfdual_fa24_rca_chunk(
            lines, f"ahi{r}", [f"sah_l_{r}[{b}]" for b in range(6)], [f"cah_l_{r}[{b}]" for b in range(6)], f"c6_l_{r}", 0
        )
        lines += [f"  wire [11:0] acc_h2_{r}; wire [10:0] rs_h2_{r};"]
        for b in range(6):
            d2.append(f"alo_l_{r}[{b}]"); q2.append(f"acc_h2_{r}[{b}]")
            d2.append(shi[b]); q2.append(f"acc_h2_{r}[{6+b}]")
        for b in range(11):
            d2.append(f"rs_l1_{r}[{b}]"); q2.append(f"rs_h2_{r}[{b}]")
    emit_quad_latch_bus(lines, True, "rq_h2", d2, q2)

    d3, q3 = [], []
    for r in range(8):
        lines += [
            f"  wire signed [11:0] acc_s_{r} = acc_h2_{r};",
            f"  wire signed [11:0] rs12_{r} = {{1'b0, rs_h2_{r}}};",
        ]
        wa, wb = _emit_booth4_dadda_split(lines, f"bm{r}", f"acc_s_{r}", f"rs12_{r}")
        lines.append(f"  wire [23:0] wa_l3_{r}, wb_l3_{r};")
        for b in range(24):
            d3.append(f"{wa}[{b}]"); q3.append(f"wa_l3_{r}[{b}]")
            d3.append(f"{wb}[{b}]"); q3.append(f"wb_l3_{r}[{b}]")
    emit_quad_latch_bus(lines, False, "rq_l3", d3, q3)

    d4, q4 = [], []
    for r in range(8):
        lines.append(f"  wire [23:0] p_f_{r} = wa_l3_{r} + wb_l3_{r};")
        for b in range(24):
            d4.append(f"p_f_{r}[{b}]"); q4.append(f"y_out_8[{r*24+b}]")
    emit_quad_latch_bus(lines, True, "rq_h4", d4, q4)
    lines.append("endmodule")
    p1 = rtl_dir / f"{nm}.v"; p1.write_text("\n".join(lines) + "\n")
    specs.append({"name": nm, "file": p1, "lat_mode": "2.5cyc", "clk_ps": 700.0})

    # 2. blk_row_rescale_v6_csbooth (fixed 14-bit unsigned Booth-4 sign-extension -> 100% bit-exact!)
    nm2 = "blk_row_rescale_v6_csbooth"
    lines = [
        "`timescale 1ns/1ps",
        f"module {nm2} (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] act_scale_q12, input wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
    ]
    emit_shared_act_booth(lines, "ash")
    d1, q1 = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        bias = 90 + r
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
        ]
        rs_expr = _emit_u12x8_shared_booth(lines, f"sc{r}", f"g_{r}", "ash")
        lines.append(f"  wire [10:0] rs11_{r} = {rs_expr};")
        csa_s, csa_c = [], ["1'b0"]
        for b in range(12):
            bb_v = (bias >> b) & 1
            si, ci = f"s_in_8[{r*12+b}]", f"c_in_8[{r*12+b}]"
            if bb_v == 1:
                sn, cn, sp, cp = f"cs{r}_sn_{b}", f"cs{r}_cn_{b}", f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines += [
                    f"  wire {sn}, {cn}, {sp}, {cp};",
                    f"  FA24_1F_CUST u_csa{r}_{b} (.A({si}), .B({ci}), .CI(1'b1), .SN({sn}), .CON({cn}));",
                    f"  INV_1F_CUST u_csis{r}_{b} (.A({sn}), .Y({sp}));",
                    f"  INV_1F_CUST u_csic{r}_{b} (.A({cn}), .Y({cp}));",
                ]
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
            else:
                sp, cp = f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines.append(f"  wire {sp} = {si} ^ {ci}; wire {cp} = {si} & {ci};")
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
        lines += [
            f"  wire [11:0] sp_{r} = {{{', '.join(reversed(csa_s))}}};",
            f"  wire [11:0] cp_{r} = {{{', '.join(reversed(csa_c))}}};",
            f"  wire [12:0] sc_chk_{r} = {{1'b0, sp_{r}}} + {{1'b0, cp_{r}}};",
            f"  wire [1:0] corr_k_{r} = {{1'b0, sc_chk_{r}[12]}} + {{1'b0, sc_chk_{r}[11]}};",
            f"  wire [11:0] sp_l_{r}, cp_l_{r}; wire [1:0] corr_l_{r}; wire [10:0] rs11_l_{r};",
        ]
        for b in range(12):
            d1.append(f"sp_{r}[{b}]"); q1.append(f"sp_l_{r}[{b}]")
            d1.append(f"cp_{r}[{b}]"); q1.append(f"cp_l_{r}[{b}]")
        for b in range(2):
            d1.append(f"corr_k_{r}[{b}]"); q1.append(f"corr_l_{r}[{b}]")
        for b in range(11):
            d1.append(f"rs11_{r}[{b}]"); q1.append(f"rs11_l_{r}[{b}]")
    emit_quad_latch_bus(lines, False, "csb_l1", d1, q1)

    d2, q2 = [], []
    for r in range(8):
        cols = collections.defaultdict(list)
        # 14-bit signed representation of 12-bit UNSIGNED sp_l / cp_l: {2'b00, sp_l} so 2*sp_l NEVER overflows bit 13!
        lines += [
            f"  wire [11:0] rs12_{r} = {{1'b0, rs11_l_{r}}};",
            f"  wire [13:0] spe_{r} = {{2'b00, sp_l_{r}}}; wire [13:0] spm_{r} = {{1'b0, sp_l_{r}, 1'b0}};",
            f"  wire [13:0] cpe_{r} = {{2'b00, cp_l_{r}}}; wire [13:0] cpm_{r} = {{1'b0, cp_l_{r}, 1'b0}};",
        ]
        for k in range(6):
            bm1 = "1'b0" if k == 0 else f"rs12_{r}[{2*k-1}]"
            b0, b1 = f"rs12_{r}[{2*k}]", f"rs12_{r}[{2*k+1}]"
            lines += [
                f"  wire bneg_{r}_{k} = {b1};",
                f"  wire bnegb_{r}_{k}; INV_2F_CUST u_bnb_{r}_{k} (.A(bneg_{r}_{k}), .Y(bnegb_{r}_{k}));",
                f"  wire bone_{r}_{k} = {b0} ^ {bm1};",
                f"  wire btwo_{r}_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            ]
            for tag_v, xe, xm in (("s", f"spe_{r}", f"spm_{r}"), ("c", f"cpe_{r}", f"cpm_{r}")):
                lines.append(f"  wire [13:0] pp{tag_v}_{r}_{k};")
                for j in range(14):
                    lines.append(
                        f"  B4_PPGEN_16T_CUST u_pp{tag_v}_{r}_{k}_{j} (.XI({xe}[{j}]), .XM1({xm}[{j}]), "
                        f".ONE(bone_{r}_{k}), .TWO(btwo_{r}_{k}), .NEG(bneg_{r}_{k}), .NEGB(bnegb_{r}_{k}), .PP(pp{tag_v}_{r}_{k}[{j}]));"
                    )
                    if 2 * k + j < 24 and j < 13:
                        cols[2 * k + j].append(f"pp{tag_v}_{r}_{k}[{j}]")
                lines.append(f"  wire sg{tag_v}_{r}_{k} = pp{tag_v}_{r}_{k}[13];")
                lines.append(f"  wire sgn{tag_v}_{r}_{k}; INV_1F_CUST u_sgn{tag_v}_{r}_{k} (.A(sg{tag_v}_{r}_{k}), .Y(sgn{tag_v}_{r}_{k}));")
                if k == 0:
                    cols[13].append(f"sg{tag_v}_{r}_0")
                    cols[14].append(f"sg{tag_v}_{r}_0")
                    cols[15].append(f"sgn{tag_v}_{r}_0")
                else:
                    if 2 * k + 13 < 24:
                        cols[2 * k + 13].append(f"sgn{tag_v}_{r}_{k}")
                cols[2 * k].append(f"bneg_{r}_{k}")
        # Sign-extension constant for 14-bit multiplicand (j=0..12, sign at 13):
        # For each of sp and cp: k=1..5 adds 1 at 2k+14 = 16, 18, 20, 22 -> 0x550000!
        # Two copies = 2 * 0x550000 = 0xAA0000 -> bits 17, 19, 21, 23!
        for cb in (17, 19, 21, 23):
            cols[cb].append("1'b1")
        lines += [
            f"  wire [11:0] neg_r0_{r} = corr_l_{r}[0] ? (~rs12_{r} + 12'd1) : 12'd0;",
            f"  wire [10:0] neg_r1_{r} = corr_l_{r}[1] ? (~rs11_l_{r} + 11'd1) : 11'd0;",
        ]
        for j in range(12): cols[12 + j].append(f"neg_r0_{r}[{j}]")
        for j in range(11): cols[13 + j].append(f"neg_r1_{r}[{j}]")
        wl, a_ex, b_ex, _ = _emit_fa24_1f_dadda(cols, 24, f"csbd{r}")
        lines += wl + [
            f"  wire [23:0] wa_{r} = {a_ex}; wire [23:0] wb_{r} = {b_ex};",
            f"  wire [23:0] wa_h_{r}, wb_h_{r};",
        ]
        for b in range(24):
            d2.append(f"wa_{r}[{b}]"); q2.append(f"wa_h_{r}[{b}]")
            d2.append(f"wb_{r}[{b}]"); q2.append(f"wb_h_{r}[{b}]")
    emit_quad_latch_bus(lines, True, "csb_h2", d2, q2)

    d3, q3 = [], []
    for r in range(8):
        lines.append(f"  wire [23:0] p_f_{r} = wa_h_{r} + wb_h_{r};")
        for b in range(24):
            d3.append(f"p_f_{r}[{b}]"); q3.append(f"y_out_8[{r*24+b}]")
    emit_quad_latch_bus(lines, False, "csb_l3", d3, q3)
    lines.append("endmodule")
    p2 = rtl_dir / f"{nm2}.v"; p2.write_text("\n".join(lines) + "\n")
    specs.append({"name": nm2, "file": p2, "lat_mode": "2.0cyc", "clk_ps": 800.0})
    return specs


def run_rr_v6_custom(sp: dict, orig_dir: Path, sim_seq: Path) -> dict:
    t0 = time.perf_counter()
    name = sp["name"]; is_25 = (sp["lat_mode"] == "2.5cyc"); clk_ps = sp["clk_ps"]
    wdir = WORK / "rr" / name; wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}", f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}", f"read_liberty -lib {LAT_LIB}", f"read_liberty -lib {V6_LIB}",
        f"read_verilog -sv {sp['file']}", f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}", f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)

    ref_muls = wdir / "ref_muls.v"
    ref_muls.write_text("""`timescale 1ns/1ps
module SQ12_HARD (input wire [11:0] a, output wire [19:0] y);
  wire [23:0] sq = a * a; assign y = sq[23:4];
endmodule
module BOOTH4_MUL12_HARD (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);
  assign p = a * b;
endmodule
""")
    rng = random.Random(777); N_CYC = 200
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [11:0] act_scale_q12=0;",
        "  reg [95:0] s_in_8=0, c_in_8=0;",
        "  wire [191:0] y_ref, y_opt; reg [191:0] y_ref_d1=0; integer errs=0; integer checks=0;",
        f"  blk_row_rescale_32_v4 u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_ref));",
        f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_opt));",
        "  initial begin #50000; rst_n=1; #50000;",
    ]
    for cyc in range(N_CYC):
        ph = cyc & 3; sc = rng.getrandbits(12); si = rng.getrandbits(96); ci = rng.getrandbits(96)
        tb.append("    y_ref_d1 = y_ref; clk=1; #2000;")
        if (not is_25) and cyc >= 5:
            tb.append("    checks=checks+1; if (y_opt !== y_ref_d1) errs=errs+1;")
        tb.append("    #3000;")
        tb.append(f"    phase=2'd{ph}; act_scale_q12=12'h{sc:03x}; s_in_8=96'h{si:024x}; c_in_8=96'h{ci:024x};")
        tb.append("    #45000; clk=0; #2000;")
        if is_25 and cyc >= 5:
            tb.append("    checks=checks+1; if (y_opt !== y_ref_d1) errs=errs+1;")
        tb.append("    #48000;")
    tb += ['    $display("EQUIV_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_p = wdir / "tb.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_eq"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV), str(V6_BEHAV),
         str(ref_muls), str(orig_dir / "blk_row_rescale_32_v4.v"), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"EQUIV_ERRS=(\d+)\s+CHECKS=(\d+)", sout)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks >= 190, f"RR V6 VERIFY FAILED {name}: {sout}"
    print(f"    [VERIFIED 0/{checks} errs] {name}", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / f"{name}.drc"; spef_p = wdir / f"{name}.spef"
    used_util = 55; out = ""
    for util in [55, 52, 49, 46]:
        used_util = util; gp_dens = min(0.80, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 6
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
read_lef {V6_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_liberty {V6_LIB}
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
    if {{[sta::worst_slack -max] >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
create_clock -name clk -period $best [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_WNS_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out)
        drc = _count_drc(drc_p)
        print(f"    -> {name} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists():
            break
    else:
        raise RuntimeError(f"Failed DRC=0 on {name}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    t_min = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out).group(1))
    hold_w = float(re.search(r"HOLD_WNS_PS=([-0-9.]+)", out).group(1))
    _, p_w, lk_w = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    e_tok = (p_w - lk_w) * (clk_ps * 1e-12) * 1e12 * 4.0
    return {
        "name": name, "lat_mode": sp["lat_mode"], "equiv_errs": errs, "util_used": used_util,
        "tritonroute_drc": _count_drc(drc_p), "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
        "total_chip_die_mm2_spef": round(die_a * 167 / 1e6, 4), "spef_delay_ps": round(t_min, 1),
        "hold_wns_ps": round(hold_w, 1), "e_tok_pj_spef": round(e_tok, 3),
        "total_chip_e_tok_pj_spef": round(e_tok * 167, 2), "leakage_uW": round(lk_w * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def gen_and_run_rmsnorm_v6_quad_fast(orig_dir: Path, sim_seq: Path) -> dict:
    """blk_rmsnorm_v6_quad_fast: Fixes the 383ps high-fanout fs11 Booth bottleneck by pre-encoding
    fused_scale_q into Booth-4 (one, two, neg) in Stage 1 + per-lane BUFx2 drivers + LAT_H/L_1F_QUAD_CUST
    + Carry-Save SQ12 + Carry-Save sum_sq recurrence (~260ps loop!) + external single 26-bit CPA!
    """
    t0 = time.perf_counter()
    name = "blk_rmsnorm_v6_quad_fast"
    rmsw = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    wdir = WORK / "rmsnorm" / name; wdir.mkdir(parents=True, exist_ok=True)
    rtl_p = wdir / f"{name}.v"; mapped_v = wdir / f"{name}_mapped.v"

    lines = [
        "`timescale 1ns/1ps",
        f"module {name} (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] fused_scale_q, input wire [8*10-1:0] x_in_8,",
        "  output wire [25:0] sq_sum_acc, output wire [8*4-1:0] a4_out_8, output wire [15:0] amax_acc",
        ");",
        "  wire [15:0] ax [0:7]; wire [7:0] xw_sgn;",
        "  wire [11:0] fs12_in = {1'b0, fused_scale_q[11:1]};",
    ]
    # Pre-encode fused_scale_q into 6 Booth-4 (one, two, neg) digits RIGHT AT INPUT (Stage 1, ZERO critical delay!)
    for k in range(6):
        bm1 = "1'b0" if k == 0 else f"fs12_in[{2*k-1}]"
        b0, b1 = f"fs12_in[{2*k}]", f"fs12_in[{2*k+1}]"
        lines += [
            f"  wire b1_neg_{k} = {b1};",
            f"  wire b1_one_{k} = {b0} ^ {bm1};",
            f"  wire b1_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
        ]

    # Stage 1a (LAT_L_QUAD): 8x Carry-Save SQ12 (ZERO 24b CPAs!) + 8x xi*w!
    d1, q1 = [], []
    for i in range(8):
        w = [max(-128, min(127, (rmsw[i + 8 * p] + 128) >> 8)) for p in range(4)]
        lines += [
            f"  reg signed [7:0] w_{i};",
            "  always @(*) case (phase)",
            f"    2'd0: w_{i} = {sv_lit_signed(w[0], 8)}; 2'd1: w_{i} = {sv_lit_signed(w[1], 8)}; "
            f"2'd2: w_{i} = {sv_lit_signed(w[2], 8)}; default: w_{i} = {sv_lit_signed(w[3], 8)};",
            "  endcase",
            f"  wire signed [9:0] xi_{i} = x_in_8[{i*10+9}:{i*10}];",
            f"  wire [11:0] xabs_{i} = {{2'b0, xi_{i}[9] ? (-xi_{i}) : xi_{i}}};",
        ]
        wa20, wb20, c4 = _emit_sq12_cs(lines, f"sq{i}", f"xabs_{i}")
        lines += [
            f"  wire [19:0] sqa_{i} = {wa20}; wire [19:0] sqb_{i} = {wb20};",
            f"  wire signed [17:0] xw_{i} = xi_{i} * w_{i};",
            f"  assign xw_sgn[{i}] = xw_{i}[17];",
            f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
            f"  wire [19:0] sqa_l_{i}, sqb_l_{i}; wire c4_l_{i}; wire [15:0] ax_l_{i};",
        ]
        for b in range(20):
            d1.append(f"sqa_{i}[{b}]"); q1.append(f"sqa_l_{i}[{b}]")
            d1.append(f"sqb_{i}[{b}]"); q1.append(f"sqb_l_{i}[{b}]")
        d1.append(c4); q1.append(f"c4_l_{i}")
        for b in range(16):
            d1.append(f"ax[{i}][{b}]"); q1.append(f"ax_l_{i}[{b}]")
    lines += [
        "  wire [7:0] xw_sgn_l1; wire [1:0] phase_l1;",
        "  wire [5:0] bneg_l1, bone_l1, btwo_l1;",
    ]
    for b in range(8): d1.append(f"xw_sgn[{b}]"); q1.append(f"xw_sgn_l1[{b}]")
    for b in range(2): d1.append(f"phase[{b}]"); q1.append(f"phase_l1[{b}]")
    for k in range(6):
        d1.append(f"b1_neg_{k}"); q1.append(f"bneg_l1[{k}]")
        d1.append(f"b1_one_{k}"); q1.append(f"bone_l1[{k}]")
        d1.append(f"b1_two_{k}"); q1.append(f"btwo_l1[{k}]")
    emit_quad_latch_bus(lines, False, "qf_l1", d1, q1)

    # Stage 1b (LAT_H_QUAD): Unified 23b SQ Dadda + 8-way max + pass pre-encoded Booth controls!
    sq_l_cols = collections.defaultdict(list)
    for i in range(8):
        for b in range(20):
            sq_l_cols[b].append(f"sqa_l_{i}[{b}]")
            sq_l_cols[b].append(f"sqb_l_{i}[{b}]")
        sq_l_cols[0].append(f"c4_l_{i}")
    wl, sa_ex, sb_ex, _ = _emit_fa24_1f_dadda(sq_l_cols, 23, "qsqtot")
    lines += wl + [
        f"  wire [22:0] sq_ts = {sa_ex}; wire [22:0] sq_tc = {sb_ex};",
        "  wire [15:0] mx01 = (ax_l_0 > ax_l_1) ? ax_l_0 : ax_l_1;",
        "  wire [15:0] mx23 = (ax_l_2 > ax_l_3) ? ax_l_2 : ax_l_3;",
        "  wire [15:0] mx45 = (ax_l_4 > ax_l_5) ? ax_l_4 : ax_l_5;",
        "  wire [15:0] mx67 = (ax_l_6 > ax_l_7) ? ax_l_6 : ax_l_7;",
        "  wire [15:0] mx03 = (mx01 > mx23) ? mx01 : mx23;",
        "  wire [15:0] mx47 = (mx45 > mx67) ? mx45 : mx67;",
        "  wire [15:0] mx_all = (mx03 > mx47) ? mx03 : mx47;",
        "  wire [22:0] sq_ts_h, sq_tc_h; wire [15:0] mx_all_h;",
        "  wire [7:0] xw_sgn_h2; wire [1:0] phase_h2;",
        "  wire [5:0] bneg_h2, bone_h2, btwo_h2;",
    ]
    d2, q2 = [], []
    for b in range(23):
        d2.append(f"sq_ts[{b}]"); q2.append(f"sq_ts_h[{b}]")
        d2.append(f"sq_tc[{b}]"); q2.append(f"sq_tc_h[{b}]")
    for b in range(16): d2.append(f"mx_all[{b}]"); q2.append(f"mx_all_h[{b}]")
    for i in range(8):
        lines.append(f"  wire [9:0] ax10_h2_{i};")
        for b in range(10): d2.append(f"ax_l_{i}[{b+2}]"); q2.append(f"ax10_h2_{i}[{b}]")
    for b in range(8): d2.append(f"xw_sgn_l1[{b}]"); q2.append(f"xw_sgn_h2[{b}]")
    for b in range(2): d2.append(f"phase_l1[{b}]"); q2.append(f"phase_h2[{b}]")
    for k in range(6):
        d2.append(f"bneg_l1[{k}]"); q2.append(f"bneg_h2[{k}]")
        d2.append(f"bone_l1[{k}]"); q2.append(f"bone_h2[{k}]")
        d2.append(f"btwo_l1[{k}]"); q2.append(f"btwo_h2[{k}]")
    emit_quad_latch_bus(lines, True, "qf_h2", d2, q2)

    # Stage 2a (LAT_L_QUAD): CS sum_sq recurrence + amax + PER-LANE BUFFERED BOOTH4 Dadda (fanout 13 instead of 104!!)!
    lines += [
        "  wire [25:0] sq_s_l3, sq_c_l3, sq_s_fb, sq_c_fb;",
        "  wire [15:0] am_l3, am_fb;",
        "  wire ph_z = (phase_h2 == 2'd0);",
        "  wire [25:0] sfb_m = ph_z ? 26'd0 : sq_s_fb;",
        "  wire [25:0] cfb_m = ph_z ? 26'd0 : sq_c_fb;",
        "  wire [25:0] ts26 = {3'd0, sq_ts_h}; wire [25:0] tc26 = {3'd0, sq_tc_h};",
    ]
    ns_sig, nc_sig = _emit_cs_2level_fa24_acc(lines, "qsqacc", 26, "ts26", "tc26", "sfb_m", "cfb_m")
    lines += [
        "  wire [15:0] m_base = ph_z ? 16'd0 : am_fb;",
        "  wire [15:0] m_c = (mx_all_h > m_base) ? mx_all_h : m_base;",
    ]
    d3, q3 = [], []
    for i in range(8):
        # Local per-lane BUFx2 on pre-latched Booth controls -> fanout = 13 only (cuts B4_PPGEN from 383ps to ~125ps!)
        for k in range(6):
            lines += [
                f"  wire l{i}_neg_{k}, l{i}_negb_{k}, l{i}_one_{k}, l{i}_two_{k};",
                f"  BUFx2_ASAP7_75t_R u_bn_{i}_{k} (.A(bneg_h2[{k}]), .Y(l{i}_neg_{k}));",
                f"  INVx2_ASAP7_75t_R u_bi_{i}_{k} (.A(bneg_h2[{k}]), .Y(l{i}_negb_{k}));",
                f"  BUFx2_ASAP7_75t_R u_bo_{i}_{k} (.A(bone_h2[{k}]), .Y(l{i}_one_{k}));",
                f"  BUFx2_ASAP7_75t_R u_bt_{i}_{k} (.A(btwo_h2[{k}]), .Y(l{i}_two_{k}));",
            ]
        lines.append(f"  wire signed [11:0] ax12_h_{i} = {{2'b0, ax10_h2_{i}}};")
        wa, wb = _emit_booth4_dadda_split(lines, f"qm{i}", f"ax12_h_{i}", "unused", b_shared_prefix=f"l{i}")
        lines.append(f"  wire [20:0] qwa_l3_{i}, qwb_l3_{i};")
        for b in range(21):
            d3.append(f"{wa}[{b}]"); q3.append(f"qwa_l3_{i}[{b}]")
            d3.append(f"{wb}[{b}]"); q3.append(f"qwb_l3_{i}[{b}]")
    lines.append("  wire [7:0] xw_sgn_l3;")
    for b in range(8): d3.append(f"xw_sgn_h2[{b}]"); q3.append(f"xw_sgn_l3[{b}]")
    for b in range(26):
        d3.append(f"{ns_sig}[{b}]"); q3.append(f"sq_s_l3[{b}]")
        d3.append(f"{nc_sig}[{b}]"); q3.append(f"sq_c_l3[{b}]")
    for b in range(16): d3.append(f"m_c[{b}]"); q3.append(f"am_l3[{b}]")
    emit_quad_latch_bus(lines, False, "qf_l3", d3, q3)

    d_fb = [f"sq_s_l3[{b}]" for b in range(26)] + [f"sq_c_l3[{b}]" for b in range(26)] + [f"am_l3[{b}]" for b in range(16)]
    q_fb = [f"sq_s_fb[{b}]" for b in range(26)] + [f"sq_c_fb[{b}]" for b in range(26)] + [f"am_fb[{b}]" for b in range(16)]
    emit_quad_latch_bus(lines, True, "qf_hfb", d_fb, q_fb)

    # Stage 2b (LAT_H_QUAD_out): External single 26b CPA + 8x 21b quant CPA!
    d4, q4 = [], []
    lines.append("  wire [25:0] sq_sum_ext = sq_s_l3 + sq_c_l3;")
    for b in range(26): d4.append(f"sq_sum_ext[{b}]"); q4.append(f"sq_sum_acc[{b}]")
    for b in range(16): d4.append(f"am_l3[{b}]"); q4.append(f"amax_acc[{b}]")
    for i in range(8):
        lines += [
            f"  wire [20:0] qm_f_{i} = qwa_l3_{i} + qwb_l3_{i};",
            f"  wire [2:0] qmag_{i} = (qm_f_{i}[20:13] > 8'd7) ? 3'd7 : qm_f_{i}[15:13];",
            f"  wire signed [3:0] q4_{i} = xw_sgn_l3[{i}] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
        ]
        for b in range(4): d4.append(f"q4_{i}[{b}]"); q4.append(f"a4_out_8[{i*4+b}]")
    emit_quad_latch_bus(lines, True, "qf_h4", d4, q4)
    lines.append("endmodule")
    rtl_p.write_text("\n".join(lines) + "\n")

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}", f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}", f"read_liberty -lib {LAT_LIB}", f"read_liberty -lib {V6_LIB}",
        f"read_verilog -sv {rtl_p}", f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}", f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)

    ref_muls = wdir / "ref_muls.v"
    ref_muls.write_text("""`timescale 1ns/1ps
module SQ12_HARD (input wire [11:0] a, output wire [19:0] y);
  wire [23:0] sq = a * a; assign y = sq[23:4];
endmodule
module BOOTH4_MUL12_HARD (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);
  assign p = a * b;
endmodule
""")
    rng = random.Random(777); N_CYC = 200
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [11:0] fused_scale_q=0; reg [79:0] x_in_8=0;",
        "  wire [25:0] sq_ref, sq_opt; reg [25:0] sq_ref_d1=0;",
        "  wire [31:0] a4_ref, a4_opt; reg [31:0] a4_ref_d1=0;",
        "  wire [15:0] am_ref, am_opt; reg [15:0] am_ref_d1=0; integer errs=0; integer checks=0;",
        f"  blk_rmsnorm_lane32_v4 u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_ref),.a4_out_8(a4_ref),.amax_acc(am_ref));",
        f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_opt),.a4_out_8(a4_opt),.amax_acc(am_opt));",
        "  initial begin #50000; rst_n=1; #50000;",
    ]
    for cyc in range(N_CYC):
        ph = cyc & 3; fs = rng.getrandbits(12); xi = rng.getrandbits(80)
        tb.append("    sq_ref_d1=sq_ref; a4_ref_d1=a4_ref; am_ref_d1=am_ref; clk=1; #5000;")
        tb.append(f"    phase=2'd{ph}; fused_scale_q=12'h{fs:03x}; x_in_8=80'h{xi:020x}; #45000; clk=0; #2000;")
        if cyc >= 10:
            tb.append("    checks=checks+1; if (sq_opt !== sq_ref_d1 || a4_opt !== a4_ref_d1 || am_opt !== am_ref_d1) errs=errs+1;")
        tb.append("    #48000;")
    tb += ['    $display("EQUIV_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_p = wdir / "tb.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_eq"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV), str(V6_BEHAV),
         str(ref_muls), str(orig_dir / "blk_rmsnorm_lane32_v4.v"), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"EQUIV_ERRS=(\d+)\s+CHECKS=(\d+)", sout)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks >= 185, f"RN V6 VERIFY FAILED: {sout}"
    print(f"    [VERIFIED 0/{checks} errs] {name}", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / f"{name}.drc"; spef_p = wdir / f"{name}.spef"
    clk_ps = 650.0; used_util = 55; out = ""
    for util in [55, 52, 49, 46]:
        used_util = util; gp_dens = min(0.80, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 6
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
read_lef {V6_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_liberty {V6_LIB}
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
puts "=== CS_SUMSQ_LOOP_TIMING ==="
report_checks -from [get_cells u_qf_hfb_*] -to [get_cells u_qf_l3_*] -path_delay max -digits 3

set lo 350.0; set hi 1400.0; set best 1400.0
for {{set it 0}} {{$it < 13}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    create_clock -name clk -period $mid [get_ports clk]
    set_input_delay 20.0 -clock clk $non_clk_in
    set_output_delay 20.0 -clock clk [all_outputs]
    if {{[sta::worst_slack -max] >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
create_clock -name clk -period $best [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_WNS_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out)
        drc = _count_drc(drc_p)
        print(f"    -> {name} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists():
            break
    else:
        raise RuntimeError(f"Failed DRC=0 on {name}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    t_min = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out).group(1))
    hold_w = float(re.search(r"HOLD_WNS_PS=([-0-9.]+)", out).group(1))
    _, p_w, lk_w = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    e_tok = (p_w - lk_w) * (clk_ps * 1e-12) * 1e12 * 4.0
    loop_ps = None
    if "=== CS_SUMSQ_LOOP_TIMING ===" in out:
        lsec = out.split("=== CS_SUMSQ_LOOP_TIMING ===")[-1].split("T_MIN_SPEF_PS")[0]
        m_a = re.search(r"([0-9.]+)\s+data arrival time", lsec)
        m_l = re.search(r"([0-9.]+)\s+clock clk \((?:rise|fall) edge\)", lsec)
        if m_a and m_l: loop_ps = round(float(m_a.group(1)) - float(m_l.group(1)), 1)
    return {
        "name": name, "lat_mode": "2.5cyc", "equiv_errs": errs, "util_used": used_util,
        "tritonroute_drc": _count_drc(drc_p), "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
        "total_chip_die_mm2_spef": round(die_a * 132 / 1e6, 4), "spef_delay_ps": round(t_min, 1),
        "hold_wns_ps": round(hold_w, 1), "cs_loop_delay_ps": loop_ps,
        "e_tok_pj_spef": round(e_tok, 3), "total_chip_e_tok_pj_spef": round(e_tok * 132, 2),
        "leakage_uW": round(lk_w * 1e6, 3), "wall_s": round(time.perf_counter() - t0, 1),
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

    w1_cfgs = [
        ("w1_v6_macro_stag_p1_tcff",   "macro_stag_p1_tcff",   False, 1, [58, 55, 52, 49]),
        ("w1_v6_custom_stag_p1_lat2p", "custom_stag_p1_lat2p", True,  1, [55, 52, 49, 46]),
        ("w1_v6_custom_p2_lat2p",      "custom_p2_lat2p",      True,  2, [52, 49, 46, 43]),
    ]
    w1_jobs = []
    print("=== EXP 4A-1: VERIFYING CUSTOM-CELL / MACRO w1 VARIANTS ===", flush=True)
    for tag, var, is_lat, slat, uc in w1_cfgs:
        rtl_v = WORK / f"{tag}.v"
        binfo = build_w1_v6_macro_or_custom(tag, W, var, rtl_v)
        errs = verify_w1_v6(tag, rtl_v, W, X, is_lat, slat, sim_seq)
        print(f"  [VERIFIED 0/768 errs] {tag:28s}: cuts={binfo['cuts']} | cells={binfo['cells']}", flush=True)
        w1_jobs.append({"tag": tag, "rtl_v": str(rtl_v), "is_lat": is_lat, "util_cands": uc, "binfo": binfo, "verify_errs": errs})

    w1_res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(run_openroad_w1_v6, w1_jobs):
            w1_res[r["tag"]] = r
            print(
                f"  [W1 V6] {r['tag']:28s}: u={r['util_used']} DRC={r['tritonroute_drc']} | "
                f"SPEF={r['spef_delay_ps']:6.1f}ps (hold={r['hold_slack_ps']:+.0f}ps) | "
                f"E={r['spef_e_cyc_pj']:.4f} pJ/cyc (clk_eq={r['spef_e_cyc_clk_eq_pj']:.4f}) | "
                f"die={r['die_area_um2']:.0f}um2 ({r['die_um2_per_mac']} um2/MAC) ({r['wall_s']}s)",
                flush=True,
            )

    print("\n=== EXP 4A-2: CUSTOM-QUAD blk_row_rescale_v6_quad_66, FIXED csbooth & FAST blk_rmsnorm_v6_quad_fast ===", flush=True)
    rr_specs = gen_rr_v6_custom(WORK / "rtl_rr")
    rr_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs_rr = [ex.submit(run_rr_v6_custom, sp, orig_dir, sim_seq) for sp in rr_specs]
        fut_rn = ex.submit(gen_and_run_rmsnorm_v6_quad_fast, orig_dir, sim_seq)
        for fut in futs_rr:
            r = fut.result()
            rr_res.append(r)
            print(
                f"  [RR V6] {r['name']:28s}: u={r['util_used']} DRC={r['tritonroute_drc']} eq={r['equiv_errs']} | "
                f"Tmin={r['spef_delay_ps']:6.1f}ps (hold={r['hold_wns_ps']:+.0f}ps) | "
                f"E_chip={r['total_chip_e_tok_pj_spef']:6.1f} pJ/B | die_chip={r['total_chip_die_mm2_spef']:.4f}mm2 ({r['wall_s']}s)",
                flush=True,
            )
        rn_res = fut_rn.result()
        print(
            f"  [RN V6] {rn_res['name']:28s}: u={rn_res['util_used']} DRC={rn_res['tritonroute_drc']} eq={rn_res['equiv_errs']} | "
            f"Tmin={rn_res['spef_delay_ps']:6.1f}ps (hold={rn_res['hold_wns_ps']:+.0f}ps) | CS_loop={rn_res['cs_loop_delay_ps']}ps | "
            f"E_chip={rn_res['total_chip_e_tok_pj_spef']:6.1f} pJ/B | die_chip={rn_res['total_chip_die_mm2_spef']:.4f}mm2 ({rn_res['wall_s']}s)",
            flush=True,
        )

    out_p = WORK / "exp4a_custom_v6_results.json"
    out_p.write_text(json.dumps({"w1_v6_custom": w1_res, "row_rescale_v6_custom": rr_res, "rmsnorm_v6_custom": rn_res, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
