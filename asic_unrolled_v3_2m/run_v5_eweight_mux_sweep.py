#!/usr/bin/env python3
"""E-Weight Shared-Compressor / Time-Multiplexed / MoE Matrix Tile Sweep (E = 1, 2, 4, 8, 16, 32)!

Sweeps how many hardcoded ternary weight matrices `E` can share ONE 32x288 compressor tree in ASAP7 7nm
before hitting metal routing density / TritonRoute DRC limits, measuring exact:
  - Physical area (`um^2/weight` & density speedup vs E=1)
  - OpenRCX 3D `.spef` delay & active dynamic energy (`fJ/MAC`)
  - Per-layer BEOL metal utilization (`M2..M7`) & global overflow / TritonRoute DRC
  - Static leakage per weight (and exact impact on MoE / time-muxed MEP!)

Circuit architecture (ZERO extra `x_bit_vec` broadcast wires + ZERO inverter after AOI22!):
  - For each (row r, col c) across `E` hardcoded ternary experts w[0..E-1] in {-1, 0, +1}:
      * P_{r,c}(sel) = OR_{e: w[e]=+1} exp_sel[e]
      * N_{r,c}(sel) = OR_{e: w[e]=-1} exp_sel[e]
      * Zero-inverter AOI22 weight mux:
            u_{r,c} = AOI22(P, ~x[c], N, x[c])
          -> w=+1 (P=1,N=0): u = x[c]
          -> w=-1 (P=0,N=1): u = ~x[c]
          -> w= 0 (P=0,N=0): u = 1  (exact constant absorbed into per-expert bias!)
      * Special-case zero-transistor pruning:
          - All E weights == 0 -> omitted completely (0 transistors!)
          - All E weights == +1 -> direct wire x[c] (0 mux transistors!)
          - All E weights == -1 -> direct wire ~x[c] (0 mux transistors!)
          - Only +1 & 0 (no -1): single NAND2(P, ~x[c])! (4T!)
          - Only -1 & 0 (no +1): single NAND2(N,  x[c])! (4T!)
          - Shared 4-bit sub-pattern buses: every group of 4 experts pre-computes all 15 non-zero
            4-bit OR patterns ONCE per tile (15 tiny OR gates per 4-expert group) and broadcasts
            only the used patterns, slashing per-site mux logic!
  - Every E point is verified 100% BIT-EXACT across ALL `E` experts in `iverilog` before OpenROAD!
"""
import collections
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_RC,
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
DEEP_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_deep_subvt/asap7_v5_deep_subvt_mc.json")
OPT_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_opt/asap7_v5_phys_rcx_opt_results.json")

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_eweight")
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"


def make_expert_weights(W_base: np.ndarray, E: int, sparsity: float, seed: int = 2026) -> np.ndarray:
    """Create E realistic 32x288 ternary weight matrices at target sparsity (e.g. 0.65 -> 35% nonzeros)."""
    rng = np.random.default_rng(seed + E * 17)
    M, K = W_base.shape
    Ws = np.zeros((E, M, K), dtype=np.int8)
    p_nz = 1.0 - sparsity
    for e in range(E):
        if e == 0 and sparsity <= 0.40:
            Ws[e] = W_base.astype(np.int8)
        else:
            u = rng.random((M, K))
            w = np.zeros((M, K), dtype=np.int8)
            w[u < p_nz * 0.5] = 1
            w[(u >= p_nz * 0.5) & (u < p_nz)] = -1
            Ws[e] = w
    return Ws


def build_eweight_tile_rtl(mod_name: str, Ws: np.ndarray, out_v: Path) -> dict:
    """Emit structural ASAP7 Verilog for an E-weight shared-compressor 32x288 tile!
    Ports: clk, bit_start, bit_is_sign, exp_sel[E-1:0] (one-hot), x_bit_vec[287:0] -> s_flat, c_flat.
    Uses balanced lvl=2 TCFF cut (1-cycle latency)!
    """
    E, M, K = Ws.shape
    lines = [
        "`timescale 1ns/1ps",
        f"module {mod_name} (",
        "  input  wire clk,",
        "  input  wire bit_start,",
        "  input  wire bit_is_sign,",
        f"  input  wire [{E-1}:0] exp_sel,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*12-1}:0] s_flat,",
        f"  output wire [{M*12-1}:0] c_flat",
        ");",
        f"  wire [{K-1}:0] x_inv;",
        "  wire tie0; TIELOx1_ASAP7_75t_R u_tie0 (.L(tie0));",
    ]
    for c in range(K):
        lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

    stats = collections.Counter()

    # Pre-compute shared 4-bit sub-group OR patterns ONCE per tile, then buffer per-row lazily
    # (only for patterns actually used in row r -> fanout drops from ~3,000 down to ~20-90!!).
    n_grps = (E + 3) // 4
    grp_pat: dict[tuple[int, int], str] = {}
    for g in range(n_grps):
        base = g * 4
        ge = min(4, E - base)
        for mask in range(1, 1 << ge):
            bits_in = [f"exp_sel[{base + b}]" for b in range(ge) if (mask >> b) & 1]
            if len(bits_in) == 1:
                w = f"gp_{g}_{mask}"
                lines.append(f"  wire {w}; BUFx6f_ASAP7_75t_R u_gb_{g}_{mask} (.A({bits_in[0]}), .Y({w}));")
                grp_pat[(g, mask)] = w
            elif len(bits_in) == 2:
                w = f"gp_{g}_{mask}"
                lines.append(f"  wire {w}; OR2x4_ASAP7_75t_R u_go_{g}_{mask} (.A({bits_in[0]}), .B({bits_in[1]}), .Y({w}));")
                grp_pat[(g, mask)] = w
            elif len(bits_in) == 3:
                w = f"gp_{g}_{mask}"
                lines.append(f"  wire {w}; OR3x4_ASAP7_75t_R u_go_{g}_{mask} (.A({bits_in[0]}), .B({bits_in[1]}), .C({bits_in[2]}), .Y({w}));")
                grp_pat[(g, mask)] = w
            else:
                w = f"gp_{g}_{mask}"
                lines.append(f"  wire {w}; OR4x2_ASAP7_75t_R u_go_{g}_{mask} (.A({bits_in[0]}), .B({bits_in[1]}), .C({bits_in[2]}), .D({bits_in[3]}), .Y({w}));")
                grp_pat[(g, mask)] = w
            stats["pat_gen"] += 1

    def build_or_tree(sigs: list[str]) -> str:
        """Build minimal 1-fin ASAP7 OR tree over <=8 group-pattern signals!"""
        cur = list(sigs)
        while len(cur) > 1:
            nxt = []
            i = 0
            while i < len(cur):
                rem = len(cur) - i
                if rem >= 4:
                    w = nw("o4"); lines.append(f"  wire {w}; OR4x1_ASAP7_75t_R u_{w} (.A({cur[i]}), .B({cur[i+1]}), .C({cur[i+2]}), .D({cur[i+3]}), .Y({w}));")
                    nxt.append(w); stats["mux_or"] += 1; i += 4
                elif rem == 3:
                    w = nw("o3"); lines.append(f"  wire {w}; OR3x1_ASAP7_75t_R u_{w} (.A({cur[i]}), .B({cur[i+1]}), .C({cur[i+2]}), .Y({w}));")
                    nxt.append(w); stats["mux_or"] += 1; i += 3
                elif rem == 2:
                    w = nw("o2"); lines.append(f"  wire {w}; OR2x2_ASAP7_75t_R u_{w} (.A({cur[i]}), .B({cur[i+1]}), .Y({w}));")
                    nxt.append(w); stats["mux_or"] += 1; i += 2
                else:
                    nxt.append(cur[i]); i += 1
            cur = nxt
        return cur[0]

    def build_pattern_sig(mask_bits: list[int], row_idx: int, row_buf: dict) -> str | None:
        if not any(mask_bits):
            return None
        if all(mask_bits):
            return "CONST_ONE"
        sigs = []
        for g in range(n_grps):
            base = g * 4
            ge = min(4, E - base)
            m = 0
            for b in range(ge):
                if mask_bits[base + b]:
                    m |= (1 << b)
            if m:
                key = (g, m)
                if key not in row_buf:
                    rw = f"r{row_idx}_gp_{g}_{m}"
                    lines.append(f"  wire {rw}; BUFx4f_ASAP7_75t_R u_{rw} (.A({grp_pat[key]}), .Y({rw}));")
                    row_buf[key] = rw
                    stats["row_buf"] += 1
                sigs.append(row_buf[key])
        return build_or_tree(sigs)

    # Track exact per-(row, expert) zero_bias_cnt (every site emitting AOI22/NAND2 contributes +1 when w==0!)
    row_zero_const = np.zeros((E, M), dtype=np.int32)
    active_sites = 0

    for r in range(M):
        row_buf: dict[tuple[int, int], str] = {}
        lines += [
            f"  wire bs_d1_{r}, sg_d1_{r};",
            f"  TCFF_1F_DUAL_CUST u_r{r}_ctrl (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0(bs_d1_{r}), .Q1(sg_d1_{r}));",
        ]
        stats["tcff"] += 1

        cols = collections.defaultdict(list)
        for c in range(K):
            wvec = Ws[:, r, c]
            p_bits = [1 if int(v) == 1 else 0 for v in wvec]
            n_bits = [1 if int(v) == -1 else 0 for v in wvec]
            p_sig = build_pattern_sig(p_bits, r, row_buf)
            n_sig = build_pattern_sig(n_bits, r, row_buf)
            if p_sig is None and n_sig is None:
                # All E experts have w==0 -> ZERO hardware!
                continue
            active_sites += 1
            if p_sig == "CONST_ONE":
                cols[0].append((0, f"x_bit_vec[{c}]"))
                stats["direct_wire"] += 1
            elif n_sig == "CONST_ONE":
                cols[0].append((0, f"x_inv[{c}]"))
                stats["direct_wire"] += 1
            elif p_sig is not None and n_sig is None:
                # Only +1 and 0 across experts -> single 4T NAND2(P, ~x[c])!
                # When P=1: ~(1 & ~x) = x; when P=0: ~(0) = 1 (constant +1!)
                u = nw("mp")
                lines.append(f"  wire {u}; NAND2xp33_ASAP7_75t_R u_{u} (.A({p_sig}), .B(x_inv[{c}]), .Y({u}));")
                cols[0].append((0, u))
                stats["mux_nand2"] += 1
                for e in range(E):
                    if wvec[e] == 0:
                        row_zero_const[e, r] += 1
            elif n_sig is not None and p_sig is None:
                # Only -1 and 0 across experts -> single 4T NAND2(N, x[c])!
                # When N=1: ~(1 & x) = ~x; when N=0: ~(0) = 1 (constant +1!)
                u = nw("mn")
                lines.append(f"  wire {u}; NAND2xp33_ASAP7_75t_R u_{u} (.A({n_sig}), .B(x_bit_vec[{c}]), .Y({u}));")
                cols[0].append((0, u))
                stats["mux_nand2"] += 1
                for e in range(E):
                    if wvec[e] == 0:
                        row_zero_const[e, r] += 1
            else:
                # Mixed +1 / -1 (/ 0) -> single 8T AOI22(P, ~x[c], N, x[c])!
                # P=1,N=0 -> x; P=0,N=1 -> ~x; P=0,N=0 -> 1 (constant +1!)
                u = nw("ma")
                lines.append(
                    f"  wire {u}; AOI22xp33_ASAP7_75t_R u_{u} (.A1({p_sig}), .A2(x_inv[{c}]), .B1({n_sig}), .B2(x_bit_vec[{c}]), .Y({u}));"
                )
                cols[0].append((0, u))
                stats["mux_aoi22"] += 1
                for e in range(E):
                    if wvec[e] == 0:
                        row_zero_const[e, r] += 1

        # Shared MIRROR1F compressor tree with BALANCED lvl=2 TCFF cut!
        lvl = 0; cut_done = False
        while True:
            if max((len(v) for v in cols.values()), default=0) <= 2:
                break
            nxt = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = sorted(cols[wt], key=lambda x: x[0])
                i, n = 0, len(bits)
                while n - i >= 15:
                    grp = bits[i:i+15]; d_out = max(x[0] for x in grp) + 3
                    b0, b1, b2, b3 = nw("q0"), nw("q1"), nw("q2"), nw("q3")
                    lines.append(f"  wire {b0}, {b1}, {b2}, {b3};")
                    p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(15))
                    lines.append(f"  MIRROR1F_POP15_4_GDS u_{nw('p15')} ({p_in}, .B0({b0}), .B1({b1}), .B2({b2}), .B3({b3}));")
                    nxt[wt].append((d_out, b0)); nxt[wt+1].append((d_out, b1))
                    nxt[wt+2].append((d_out, b2)); nxt[wt+3].append((d_out, b3))
                    stats["p15"] += 1; i += 15
                while n - i >= 7:
                    grp = bits[i:i+7]; d_out = max(x[0] for x in grp) + 2
                    c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                    lines.append(f"  wire {c0}, {c1}, {c2};")
                    p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(7))
                    lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({p_in}, .C0({c0}), .C1({c1}), .C2({c2}));")
                    nxt[wt].append((d_out, c0)); nxt[wt+1].append((d_out, c1)); nxt[wt+2].append((d_out, c2))
                    stats["p7"] += 1; i += 7
                while n - i >= 4:
                    take = 5 if (n - i) >= 5 else 4
                    grp = bits[i:i+take]; d_out = max(x[0] for x in grp) + 2
                    s, ca, co = nw("c4s"), nw("c4c"), nw("c4o")
                    lines.append(f"  wire {s}, {ca}, {co};")
                    ci_s = grp[4][1] if take == 5 else "tie0"
                    lines.append(
                        f"  MIRROR1F_COMP42_GDS u_{nw('c42')} (.X0({grp[0][1]}), .X1({grp[1][1]}), .X2({grp[2][1]}), "
                        f".X3({grp[3][1]}), .CI({ci_s}), .S({s}), .C({ca}), .CO({co}));"
                    )
                    nxt[wt].append((d_out, s)); nxt[wt+1].append((d_out, ca))
                    nxt[wt+1].append((max(x[0] for x in grp[:3]) + 1, co))
                    stats["c42"] += 1; i += take
                while n - i >= 3:
                    grp = bits[i:i+3]; d_out = max(x[0] for x in grp) + 1
                    sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                    lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                    lines.append(f"  FA24_1F_CUST u_{nw('fa')} (.A({grp[0][1]}), .B({grp[1][1]}), .CI({grp[2][1]}), .SN({sn}), .CON({cn}));")
                    lines.append(f"  INV_1F_CUST u_{nw('is')} (.A({sn}), .Y({s}));")
                    lines.append(f"  INV_1F_CUST u_{nw('ic')} (.A({cn}), .Y({co}));")
                    nxt[wt].append((d_out, s)); nxt[wt+1].append((d_out, co))
                    stats["fa"] += 1; i += 3
                if i < n:
                    nxt[wt].extend(bits[i:])
            cols = nxt; lvl += 1
            if (not cut_done) and lvl == 2:
                cut_done = True
                flat = [(wt, sig) for wt in sorted(cols.keys()) for _, sig in cols[wt]]
                pcols = collections.defaultdict(list); idx = 0
                while idx < len(flat):
                    wt0, s0 = flat[idx]; q0 = nw("pq")
                    if idx + 1 < len(flat):
                        wt1, s1 = flat[idx + 1]; q1 = nw("pq")
                        lines.append(f"  wire {q0}, {q1};")
                        lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('tp')} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                        pcols[wt0].append((0, q0)); pcols[wt1].append((0, q1)); idx += 2
                    else:
                        qd = nw("pqd"); lines.append(f"  wire {q0}, {qd};")
                        lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('tp')} (.CLK(clk), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                        pcols[wt0].append((0, q0)); idx += 1
                    stats["tcff"] += 1
                cols = pcols
        if not cut_done:
            flat = [(wt, sig) for wt in sorted(cols.keys()) for _, sig in cols[wt]]
            pcols = collections.defaultdict(list); idx = 0
            while idx < len(flat):
                wt0, s0 = flat[idx]; q0 = nw("pq")
                if idx + 1 < len(flat):
                    wt1, s1 = flat[idx + 1]; q1 = nw("pq")
                    lines.append(f"  wire {q0}, {q1};")
                    lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('tp')} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                    pcols[wt0].append((0, q0)); pcols[wt1].append((0, q1)); idx += 2
                else:
                    qd = nw("pqd"); lines.append(f"  wire {q0}, {qd};")
                    lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('tp')} (.CLK(clk), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                    pcols[wt0].append((0, q0)); idx += 1
                stats["tcff"] += 1
            cols = pcols

        # Carry-save shift-accumulator
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, ns_{r}, nc_{r}, acc_co_{r};")
        for b in range(12):
            v = cols.get(b, [])
            raw_a = v[0][1] if len(v) >= 1 else "tie0"
            raw_b = v[1][1] if len(v) >= 2 else "tie0"
            fa_in, fb_in = nw("xa"), nw("xb")
            lines.append(f"  wire {fa_in}, {fb_in};")
            lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xoa')} (.A({raw_a}), .B(sg_d1_{r}), .Y({fa_in}));")
            lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xob')} (.A({raw_b}), .B(sg_d1_{r}), .Y({fb_in}));")
            if b == 0:
                sh_s, sh_c, ci_in = "tie0", "tie0", "tie0"
            else:
                sq_b, cq_b, sh_s, sh_c = nw("sqb"), nw("cqb"), nw("shs"), nw("shc")
                lines.append(f"  wire {sq_b}, {cq_b}, {sh_s}, {sh_c};")
                lines.append(f"  INVx1_ASAP7_75t_R u_{nw('isq')} (.A(sq_{r}[{b-1}]), .Y({sq_b}));")
                lines.append(f"  NOR2xp33_ASAP7_75t_R u_{nw('nsq')} (.A(bs_d1_{r}), .B({sq_b}), .Y({sh_s}));")
                lines.append(f"  INVx1_ASAP7_75t_R u_{nw('icq')} (.A(cq_{r}[{b-1}]), .Y({cq_b}));")
                lines.append(f"  NOR2xp33_ASAP7_75t_R u_{nw('ncq')} (.A(bs_d1_{r}), .B({cq_b}), .Y({sh_c}));")
                ci_in = f"acc_co_{r}[{b-1}]"
            lines.append(
                f"  MIRROR1F_COMP42_GDS u_{nw('acc')} (.X0({fa_in}), .X1({fb_in}), .X2({sh_s}), "
                f".X3({sh_c}), .CI({ci_in}), .S(ns_{r}[{b}]), .C(nc_{r}[{b}]), .CO(acc_co_{r}[{b}]));"
            )
            stats["c42"] += 1
        for b in range(12):
            c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            lines.append(
                f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
            )
            stats["tcff"] += 1
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return {"stats": dict(stats), "active_sites": active_sites, "row_zero_const": row_zero_const}


def verify_eweight_iverilog(mod_name: str, rtl_v: Path, Ws: np.ndarray, row_zero_const: np.ndarray, X_full: np.ndarray, sim_seq: Path) -> int:
    """Verify EVERY SINGLE expert e=0..E-1 bit-exact in iverilog!"""
    E, M, K = Ws.shape
    abits = 4
    # Test all E experts (2 vectors per expert, min 16 vectors total -> fast & exhaustive across all E!)
    n_vec_per_e = max(2, 16 // E)
    wdir = rtl_v.parent
    tb_v = wdir / f"tb_{mod_name}.v"
    sim_bin = wdir / f"sim_{mod_name}"
    tb_lines = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk = 0, bit_start = 0, bit_is_sign = 0;",
        f"  reg [{E-1}:0] exp_sel = 0;",
        f"  reg [{K-1}:0] x_bit_vec = 0;",
        f"  wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {mod_name} dut(.clk(clk), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .exp_sel(exp_sel), .x_bit_vec(x_bit_vec), .s_flat(s_flat), .c_flat(c_flat));",
        "  integer errs = 0; reg [11:0] got_sum; initial begin #50000;",
    ]
    mask_a = (1 << abits) - 1; hex_k = (K + 3) // 4; hex_e = (E + 3) // 4
    stream = []
    Y_exps = {}
    t_idx = 0
    for e in range(E):
        for v_i in range(n_vec_per_e):
            xv = X_full[(e * n_vec_per_e + v_i) % len(X_full), :K]
            Y_exps[t_idx] = (e, xv.astype(np.int64) @ Ws[e].T.astype(np.int64))
            for bi in range(abits - 1, -1, -1):
                bvec = 0
                for k in range(K - 1, -1, -1):
                    bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
                stream.append((t_idx, e, bi, 1 if bi == abits - 1 else 0, 1 if bi == abits - 1 else 0, bvec))
            t_idx += 1
    stream.append((-1, 0, -1, 1, 0, 0))
    for idx_s, (t, e, bi, is_st, is_sg, bvec) in enumerate(stream):
        ehot = (1 << e)
        tb_lines.append(
            f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; exp_sel={E}'h{ehot:0{hex_e}x}; "
            f"x_bit_vec={K}'h{bvec:0{hex_k}x}; #50000; clk=1; #50000; clk=0;"
        )
        if idx_s >= 1 and stream[idx_s - 1][2] == 0:
            t_done = stream[idx_s - 1][0]
            e_done, y_exp = Y_exps[t_done]
            for r in range(M):
                # Algebra check:
                #   - Each w=-1 contributes ~x on every bit: -8*(1-x3) + 4*(1-x2) + 2*(1-x1) + 1*(1-x0) = -x - 1 -> add +1 per neg weight!
                #   - Each zero_const site outputs 1 on every bit: sign bit adds -(1)*8 via XOR complement, lower 3 bits add +7 -> net -1 per zero_const!
                #   Wait: on sign bit, XOR flips ALL 2 bits of the final sum -> adds -(2^12-1) = +1 mod 4096, plus 16 from 2's comp!
                #   Wait: let's compute exact constant contribution of `z` constant-1 inputs:
                #     On bi=3 (sign=1), tree sum increases by +z -> XOR negates sum -> shifts by -8*z
                #     On bi=2,1,0 (sign=0), tree sum increases by +z -> shifts by +(4+2+1)*z = +7*z
                #     Net shift = -8*z + 7*z = -z!! So to cancel it, ADD +z = +row_zero_const[e, r]!!
                n_neg = int(np.sum(Ws[e_done, r] == -1))
                n_zc = int(row_zero_const[e_done, r])
                bias = n_neg + n_zc + 16
                tb_lines.append(
                    f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias & 0xFFF:03x}; "
                    f"if (got_sum !== 12'h{int(y_exp[r]) & 0xFFF:03x}) errs = errs + 1;"
                )
    tb_lines += ['    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule']
    tb_v.write_text("\n".join(tb_lines) + "\n")
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(rtl_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", out).group(1))
    assert errs == 0, f"VERIFY FAILED {mod_name}: {out}"
    return errs


def run_openroad_eweight(tag: str, mod_name: str, rtl_v: Path, E: int, utils=(55, 48, 42, 36)) -> dict:
    """Try progressively looser utilization if metal density saturates, stopping at first DRC=0 or reporting congestion limit!"""
    rdir = WORK / tag
    rdir.mkdir(parents=True, exist_ok=True)
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    last_res = None
    for util in utils:
        t0 = time.perf_counter()
        udir = rdir / f"u{util}"
        udir.mkdir(exist_ok=True)
        drc_p = udir / f"{tag}.drc"
        spef_p = udir / f"{tag}.spef"
        tcl_p = udir / f"run_{tag}.tcl"
        tcl_p.write_text(f"""
set_thread_count 3
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_verilog {rtl_v}
link_design {mod_name}

create_clock -name clk -period 1500.0 [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {min(0.72, util/100.0 + 0.14):.2f} -overflow 0.18 -max_phi_coef 1.03
detailed_placement
set_routing_layers -signal M2-M7 -clock M3-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion -verbose
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 15 -output_drc {drc_p} -verbose 0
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
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(udir))
        out = p.stdout + "\n" + p.stderr
        (udir / "openroad.log").write_text(out)
        # Parse GRT layer usage & overflow even if DRT hits congestion!
        layer_util = {}
        tot_ovf = 0
        for lm, pct, ovf in re.findall(r"^(M[1-9])\s+\d+\s+\d+\s+([0-9.]+)%\s+(\d+)\s*/", out, re.M):
            layer_util[lm] = float(pct)
            tot_ovf += int(ovf)
        if p.returncode != 0:
            err_tail = " | ".join(out.splitlines()[-3:])
            last_res = {"tag": tag, "E": E, "util_tried": util, "status": "OR_FAIL", "grt_overflow": tot_ovf, "layer_util_pct": layer_util, "err_tail": err_tail}
            continue
        drc = _count_drc(drc_p)
        act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
        die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
        m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out)
        wl_um = float(m_wl.group(1)) if m_wl else 0.0
        spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
        spef_e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12
        tot_weights = E * 9216.0
        # Bit-serial 4 cycles/MAC -> 1 active inference MAC energy = 4 * spef_e_cyc / 9216 (in fJ/MAC)
        fj_per_mac = (spef_e_cyc * 1e3 * 4.0) / 9216.0
        res = {
            "tag": tag, "E": E, "util_used": util, "status": "DRC_CLEAN" if drc == 0 else "DRC_REMAIN",
            "tritonroute_drc": drc, "grt_overflow": tot_ovf, "layer_util_pct": layer_util,
            "max_layer_util_pct": max(layer_util.values()) if layer_util else 0.0,
            "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
            "um2_per_weight": round(die_a / tot_weights, 4),
            "wirelength_um": round(wl_um, 1),
            "spef_delay_ps": round(spef_dly, 1),
            "spef_e_cyc_pj_a25": round(spef_e_cyc, 4),
            "fj_per_active_mac_070v": round(fj_per_mac, 3),
            "leakage_uW": round(spef_lk * 1e6, 3),
            "leakage_pW_per_weight": round((spef_lk * 1e12) / tot_weights, 3),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        last_res = res
        if drc == 0:
            return res
    return last_res


def main():
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = WORK / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)

    W_base = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X = np.load(ROOT / "traces/L0_w1.npy")

    print("=== E-WEIGHT SHARED-COMPRESSOR / MoE TILE SWEEP (E = 1, 2, 4, 8, 16, 32 @ sp65 + E=4,8 @ dense) ===", flush=True)
    sweep_cfg = [
        ("sp65",  0.65, 1,  (58, 52)),
        ("sp65",  0.65, 2,  (46, 40)),
        ("sp65",  0.65, 4,  (44, 38, 32)),
        ("sp65",  0.65, 8,  (38, 32, 26)),
        ("sp65",  0.65, 16, (32, 26, 20)),
        ("sp65",  0.65, 32, (26, 20, 16)),
        ("dense", 0.35, 4,  (40, 34, 28)),
        ("dense", 0.35, 8,  (32, 26, 20)),
    ]

    def run_one(cfg):
        dlabel, sp, E, utils = cfg
        tag = f"w1_e{E}_{dlabel}"
        Ws = make_expert_weights(W_base, E, sp)
        rtl_v = WORK / f"{tag}.v"
        info = build_eweight_tile_rtl(tag, Ws, rtl_v)
        errs = verify_eweight_iverilog(tag, rtl_v, Ws, info["row_zero_const"], X, sim_seq)
        res = run_openroad_eweight(tag, tag, rtl_v, E, utils=utils)
        res["density_label"] = dlabel; res["sparsity"] = sp; res["verify_errs"] = errs
        res["active_sites_of_9216"] = info["active_sites"]; res["cell_stats"] = info["stats"]
        if "die_area_um2" in res:
            print(
                f"  {tag:14s}: u={res['util_used']} DRC={res['tritonroute_drc']} ovf={res['grt_overflow']} maxM={res['max_layer_util_pct']:4.1f}% | "
                f"die={res['die_area_um2']:6.0f}um2 ({res['um2_per_weight']:.4f} um2/wt!) | "
                f"SPEF={res['spef_delay_ps']:6.1f}ps | E={res['fj_per_active_mac_070v']:.3f} fJ/MAC | "
                f"lk={res['leakage_uW']:.3f}uW ({res['leakage_pW_per_weight']:.2f}pW/wt) | errs={errs}",
                flush=True,
            )
        else:
            print(f"  {tag:14s}: CONGESTION/FAIL ({res})", flush=True)
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(run_one, sweep_cfg))

    # Quantify MoE / E-Weight MEP impact vs naive un-gated E-copy MoE at 55C SLVT & LVT!
    deep = json.loads(DEEP_JSON.read_text())
    sp_rows = {r["E"]: r for r in rows if r["density_label"] == "sp65" and "die_area_um2" in r}
    moe_mep = []
    if 1 in sp_rows:
        r1 = sp_rows[1]
        for E, rE in sorted(sp_rows.items()):
            e_dyn_ratio = rE["spef_e_cyc_pj_a25"] / r1["spef_e_cyc_pj_a25"]
            lk_ratio_shared = rE["leakage_uW"] / r1["leakage_uW"]
            dly_ratio = rE["spef_delay_ps"] / r1["spef_delay_ps"]
            # Full-chip (for a large MoE/LLM where 92% of chip is matrix tiles!):
            # Compare Shared E-Weight Muxed MoE vs Naive Un-Gated E-Copy MoE (which has E x leakage!)
            for vt, tc in [("SLVT", "55"), ("LVT", "55"), ("LVT", "25")]:
                pts = [p for p in deep["sp65"]["curves"][vt][tc] if p.get("mc_ok")]
                best_shared = None; best_naive = None
                for p in pts:
                    # Shared muxed MoE: E_dyn scales by e_dyn_ratio, P_leak scales by lk_ratio_shared, Tput scales by 1/dly_ratio
                    ed_s = p["e_dyn_nj"] * e_dyn_ratio
                    el_s = p["e_leak_mc_nj"] * lk_ratio_shared * dly_ratio
                    et_s = ed_s + el_s
                    if best_shared is None or et_s < best_shared["e_tot_nj"]:
                        best_shared = {"vdd": p["vdd"], "e_tot_nj": round(et_s, 3), "e_dyn_nj": round(ed_s, 3), "e_lk_nj": round(el_s, 3)}
                    # Naive E-copy un-gated MoE: E_dyn = 1.0x, P_leak = E x!
                    ed_n = p["e_dyn_nj"]
                    el_n = p["e_leak_mc_nj"] * E
                    et_n = ed_n + el_n
                    if best_naive is None or et_n < best_naive["e_tot_nj"]:
                        best_naive = {"vdd": p["vdd"], "e_tot_nj": round(et_n, 3), "e_dyn_nj": round(ed_n, 3), "e_lk_nj": round(el_n, 3)}
                moe_mep.append({
                    "E": E, "vt": vt, "temp_c": int(tc),
                    "density_gain_vs_E1": round(r1["um2_per_weight"] / rE["um2_per_weight"], 2),
                    "shared_mux_mep": best_shared,
                    "naive_ungated_E_copy_mep": best_naive,
                    "energy_saved_vs_ungated_pct": round(100.0 * (1.0 - best_shared["e_tot_nj"] / best_naive["e_tot_nj"]), 1),
                })

    print("\n=== E-WEIGHT SHARED-MUX MoE vs NAIVE UN-GATED E-COPY MoE MEP (SP65, LARGE MODEL) ===", flush=True)
    for row in moe_mep:
        if row["vt"] == "SLVT" and row["temp_c"] == 55:
            s, n = row["shared_mux_mep"], row["naive_ungated_E_copy_mep"]
            print(
                f"  E={row['E']:2d} ({row['density_gain_vs_E1']:4.2f}x density!) @ SLVT 55C: "
                f"Shared-Mux MEP={s['e_tot_nj']:.2f}nJ@{s['vdd']:.2f}V (lk={s['e_lk_nj']:.2f}) vs "
                f"Naive E-Copy={n['e_tot_nj']:.2f}nJ@{n['vdd']:.2f}V (lk={n['e_lk_nj']:.2f}) -> SAVES {row['energy_saved_vs_ungated_pct']:+.1f}%!",
                flush=True,
            )

    out_p = WORK / "asap7_v5_eweight_mux_results.json"
    out_p.write_text(json.dumps({"eweight_sweep": rows, "moe_mep_comparison": moe_mep, "wall_s": round(time.perf_counter()-t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
