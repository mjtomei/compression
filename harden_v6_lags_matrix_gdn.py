#!/usr/bin/env python3
"""Step 3 (LAGS v6): Generate, Bit-Exact Verify (real silesia/dickens!), and Harden Matrix & Attention LAGS v6 Macros
in isolated ~/eda/hetero_pr/v6_lags_upgrade/matrix_gdn/ (TritonRoute DRC=0 + OpenRCX 3D .spef):

  1. w1_v6_lags_trim_32x288   : 32x288 L0_w1 dense self-timed matrix tile:
                                - LAT_H_1F_QUAD_CUST at narrow lvl=3 cut (-25% area, -29% l1_clk load!)
                                - TCFF_1F_QUAD_CUST (192x, new DRC=0/100%-MC GDS!) acc (-25% area, -40% req_out load!)
                                - Self-dual 2-level FA24_1F_CUST Stage-2 shift-acc (DELETES 384x COMP42 + 704x INV!)
                                - b1_wave_mode transparent wave-flow bypass (verified 0/768 across BOTH modes!)
  2. w2_v6_lags_chunk32_skip  : 32x276 L0_w2 post-ReLU2 self-timed matrix tile:
                                - Split +1/-1 zero-quiet popcount + 9x 32-col chunk_nz downstream zero-gating
                                - LAT_H_1F_QUAD_CUST + 192x TCFF_1F_QUAD_CUST + b1_wave_mode (0/768 across BOTH modes!)
                                - Self-dual 2-level FA24_1F subtractor + acc (DELETES 768x COMP42 + 1,088x INV!)
                                - Real silesia/dickens activity audit (63.6% zero chunks, alpha=0.0316!)
  3. IP1_GDN_4a_Lat2P_BS1b_v6 : 64-col 0.40V-safe GDN attention row:
                                - 16x LAT_H_1F_QUAD_CUST + 16x LAT_L_1F_QUAD_CUST (replaces 64x LAT_DUAL!)
                                - Single unified FA24_1F Dadda tree for pop64(pos) - pop64(neg) (replaces 18 Yosys CPAs!)

Preserves ALL prior files & directories untouched! Zero GPU usage!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v6_lags_upgrade/matrix_gdn
mkdir -p "$WORKDIR/blocks"
cd "$WORKDIR"

cat <<'PYEOF' > run_harden_v6_matrix_gdn.py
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
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc, _parse_timing_power
from run_v5_phys_timing_area_opt import _emit_fa24_1f_dadda

PHYS_V5_DIR  = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5_GDS_LEF, V5_GDS_LIB, V5_GDS_BEH = PHYS_V5_DIR/"v5_phys_gds_ASAP7.lef",   PHYS_V5_DIR/"v5_phys_gds_ASAP7.lib",   PHYS_V5_DIR/"v5_phys_gds_ASAP7_behav.v"
V5_LAT_LEF, V5_LAT_LIB             = PHYS_V5_DIR/"v5_phys_latch_ASAP7.lef", PHYS_V5_DIR/"v5_phys_latch_ASAP7.lib"

PHYS_V6_DIR  = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells")
V6_LEF, V6_LIB                     = PHYS_V6_DIR/"v6_pipe_cells_ASAP7.lef", PHYS_V6_DIR/"v6_pipe_cells_ASAP7.lib"

PHYS_TQ_DIR  = Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs")
V6_TQ_LEF, V6_TQ_LIB               = PHYS_TQ_DIR/"v6_tcff_quad_ASAP7.lef",  PHYS_TQ_DIR/"v6_tcff_quad_ASAP7.lib"

PHYS_AL_DIR  = Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/phys_libs")
V5_AL_LEF,  V5_AL_LIB              = PHYS_AL_DIR/"v5_attn_lags_ASAP7.lef",  PHYS_AL_DIR/"v5_attn_lags_ASAP7.lib"

PHYS_RTZ_DIR = Path("/home/matt/eda/hetero_pr/v5_lags_islands/gds_rtz/phys_libs")
V5_RTZ_LEF, V5_RTZ_LIB             = PHYS_RTZ_DIR/"v5_lags_rtz_ASAP7.lef",  PHYS_RTZ_DIR/"v5_lags_rtz_ASAP7.lib"

WORKDIR = Path.home() / "eda" / "hetero_pr" / "v6_lags_upgrade" / "matrix_gdn"
BLK_DIR = WORKDIR / "blocks"
SAFE_TRACKS = WORKDIR / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

LAGS_SIM_V = WORKDIR / "sim_lags_v6_unitdelay.v"
LAGS_SIM_V.write_text("""`timescale 1ps/1ps
module LAT_H_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
endmodule
module LAT_L_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (!CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
endmodule
module LAT_H_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
endmodule
module LAT_L_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end
  always @(*) if (!CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
endmodule
module TCFF_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end
  always @(posedge CLK) begin Q0 <= D0; Q1 <= D1; Q2 <= D2; Q3 <= D3; end
endmodule
module LAGS_CELEM_1F_CUST (input wire A, input wire B, output reg Z);
  initial Z = 1'b0;
  always @(*) begin
    if (A & B) Z <= #1000 1'b1;
    else if (~A & ~B) Z <= #1000 1'b0;
  end
endmodule
module CCA_BIT_RTZ_1F_CUST (input wire EVALB, input wire A, input wire B, input wire CI, input wire CIB, output wire CO, output wire COB, output wire DONE);
  assign #1000 CO   = (~EVALB) & ((A & B) | ((A | B) & CI));
  assign #1000 COB  = (~EVALB) & ((~A & ~B) | ((~A | ~B) & CIB));
  assign #1000 DONE = CO | COB;
endmodule
""")


def emit_ctree(lines: list[str], sigs: list[str], out_sig: str, pfx: str, stats: collections.Counter):
    cur = list(sigs)
    lvl = 0
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                w = out_sig if (len(cur) == 2) else f"{pfx}_c{lvl}_{i//2}"
                if w != out_sig:
                    lines.append(f"  wire {w};")
                lines.append(f"  LAGS_CELEM_1F_CUST u_{pfx}_{lvl}_{i//2} (.A({cur[i]}), .B({cur[i+1]}), .Z({w}));")
                stats["LAGS_CELEM_1F_CUST"] += 1
                nxt.append(w)
            else:
                nxt.append(cur[i])
        cur = nxt
        lvl += 1


def build_wallace_tree_quad(lines, cols_init, nw, stats, cut_lvl=3, cut_clk="l1_clk_b[0]", tag="h3"):
    """Exact single-rail 1-fin Wallace tree with narrow LAT_H_1F_QUAD_CUST cut at cut_lvl!"""
    cols = cols_init
    lvl = 0
    cut_done = False

    def insert_quad_lat_cut(cols_in):
        flat = [(wt, sig) for wt in sorted(cols_in.keys()) for _, sig in cols_in[wt]]
        pcols = collections.defaultdict(list)
        idx = 0
        n = len(flat)
        while idx < n:
            rem = n - idx
            if rem >= 3:
                ds, qs = [], []
                for k in range(4):
                    if idx + k < n:
                        wt_k, s_k = flat[idx + k]
                        q_k = nw(f"{tag}q")
                        lines.append(f"  wire {q_k};")
                        ds.append(s_k); qs.append(q_k)
                        pcols[wt_k].append((0, q_k))
                    else:
                        qd = nw(f"{tag}d")
                        lines.append(f"  wire {qd};")
                        ds.append("tie0"); qs.append(qd)
                lines.append(
                    f"  LAT_H_1F_QUAD_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), "
                    f".Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));"
                )
                stats["LAT_H_1F_QUAD_CUST"] += 1
                idx += 4
            elif rem == 2:
                wt0, s0 = flat[idx]; wt1, s1 = flat[idx + 1]
                q0, q1 = nw(f"{tag}q"), nw(f"{tag}q")
                lines.append(f"  wire {q0}, {q1};")
                lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                pcols[wt0].append((0, q0)); pcols[wt1].append((0, q1))
                stats["LAT_H_1F_DUAL_CUST"] += 1
                idx += 2
            else:
                wt0, s0 = flat[idx]
                q0, qd = nw(f"{tag}q"), nw(f"{tag}d")
                lines.append(f"  wire {q0}, {qd};")
                lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                pcols[wt0].append((0, q0))
                stats["LAT_H_1F_DUAL_CUST"] += 1
                idx += 1
        return pcols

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
                stats["MIRROR1F_POP15_4_GDS"] += 1; i += 15
            while n - i >= 7:
                grp = bits[i:i+7]; d_out = max(x[0] for x in grp) + 2
                c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                lines.append(f"  wire {c0}, {c1}, {c2};")
                p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(7))
                lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({p_in}, .C0({c0}), .C1({c1}), .C2({c2}));")
                nxt[wt].append((d_out, c0)); nxt[wt+1].append((d_out, c1)); nxt[wt+2].append((d_out, c2))
                stats["MIRROR1F_POP7_3_GDS"] += 1; i += 7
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
                stats["MIRROR1F_COMP42_GDS"] += 1; i += take
            while n - i >= 3:
                grp = bits[i:i+3]; d_out = max(x[0] for x in grp) + 1
                sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                lines.append(f"  FA24_1F_CUST u_{nw('fa')} (.A({grp[0][1]}), .B({grp[1][1]}), .CI({grp[2][1]}), .SN({sn}), .CON({cn}));")
                lines.append(f"  INV_1F_CUST u_{nw('is')} (.A({sn}), .Y({s}));")
                lines.append(f"  INV_1F_CUST u_{nw('ic')} (.A({cn}), .Y({co}));")
                nxt[wt].append((d_out, s)); nxt[wt+1].append((d_out, co))
                stats["FA24_1F_CUST"] += 1; i += 3
            if i < n:
                nxt[wt].extend(bits[i:])
        cols = nxt; lvl += 1
        if (not cut_done) and lvl == cut_lvl:
            cut_done = True
            cols = insert_quad_lat_cut(cols)
    if not cut_done:
        cols = insert_quad_lat_cut(cols)
    return cols


# ==============================================================================
# 1. w1_v6_lags_trim_32x288 (LAT_QUAD + TCFF_QUAD + Self-Dual 2-Level FA24 Acc!)
# ==============================================================================
def build_and_verify_w1_v6() -> tuple[Path, dict, int]:
    name = "w1_v6_lags_trim_32x288"
    wdir = BLK_DIR / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = wdir / f"{name}.v"
    W = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X = np.load(ROOT / "traces/L0_w1.npy")
    M, K = W.shape

    lines = [
        "`timescale 1ns/1ps",
        f"module {name} (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire bit_start, input wire bit_is_sign, input wire b1_wave_mode,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*12-1}:0] s_flat,",
        f"  output wire [{M*12-1}:0] c_flat",
        ");",
        "  wire tie0, tie1;",
        "  TIELOx1_ASAP7_75t_R u_tie0 (.L(tie0));",
        "  TIEHIx1_ASAP7_75t_R u_tie1 (.H(tie1));",
        "  wire eval_s1, mon_done, done_s1, req_out_b, c1_z, s1_fire, lat1_raw, lat1_clk;",
        "  wire ack_in_b, eval_s2, evalb_s2, done_s2, c2_z;",
        "  AND2x2_ASAP7_75t_R u_ev1 (.A(rst_n), .B(req_in), .Y(eval_s1));",
    ]
    stats = collections.Counter()
    for br in (0, 1):
        prev = "eval_s1"
        for st in range(6):
            a_pin, b_pin = ("tie1", "tie0") if (st % 2 == 0) else ("tie0", "tie1")
            sn, co = f"m{br}_s{st}", f"m{br}_c{st}"
            lines.append(f"  wire {sn}, {co};")
            lines.append(f"  FA24_2F_CUST u_mon_{br}_{st} (.A({a_pin}), .B({b_pin}), .CI({prev}), .SN({sn}), .CON({co}));")
            stats["FA24_2F_CUST"] += 1
            prev = co
    lines += [
        "  LAGS_CELEM_1F_CUST u_mon_cel (.A(m0_c5), .B(m1_c5), .Z(mon_done));",
        "  AND2x2_ASAP7_75t_R u_d1_and  (.A(eval_s1),  .B(mon_done),     .Y(done_s1));",
        "  INVx2_ASAP7_75t_R  u_ro_inv  (.A(req_out),  .Y(req_out_b));",
        "  LAGS_CELEM_1F_CUST u_c1_ctrl (.A(done_s1),  .B(req_out_b),    .Z(c1_z));",
        "  AND2x2_ASAP7_75t_R u_s1f_and (.A(rst_n),    .B(c1_z),         .Y(s1_fire));",
        "  BUFx4_ASAP7_75t_R  u_ack_buf (.A(s1_fire),  .Y(ack_out));",
        "  INVx6_ASAP7_75t_R  u_l1c_inv (.A(s1_fire),  .Y(lat1_raw));",
        "  OR2x6_ASAP7_75t_R  u_b1_byp  (.A(lat1_raw), .B(b1_wave_mode), .Y(lat1_clk));",
        "  INVx2_ASAP7_75t_R  u_ai_inv  (.A(ack_in),   .Y(ack_in_b));",
        "  AND2x2_ASAP7_75t_R u_ev2_and (.A(s1_fire),  .B(ack_in_b),     .Y(eval_s2));",
        "  INVx4_ASAP7_75t_R  u_eb2_inv (.A(eval_s2),  .Y(evalb_s2));",
        "  LAGS_CELEM_1F_CUST u_c2_ctrl (.A(done_s2),  .B(ack_in_b),     .Z(c2_z));",
        "  AND2x4_ASAP7_75t_R u_ro_and  (.A(rst_n),    .B(c2_z),         .Y(req_out));",
        "  wire [3:0] l1_clk_b, ro_clk_b;",
    ]
    stats["LAGS_CELEM_1F_CUST"] += 3
    for g in range(4):
        lines.append(f"  BUFx6f_ASAP7_75t_R u_l1b_{g} (.A(lat1_clk), .Y(l1_clk_b[{g}]));")
        lines.append(f"  BUFx6f_ASAP7_75t_R u_rob_{g} (.A(req_out),  .Y(ro_clk_b[{g}]));")

    lines.append(f"  wire [{K-1}:0] x_inv;")
    for c in range(K):
        if np.any(W[:, c] == -1):
            lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

    for r in range(M):
        grp_id = r // 8
        c_l1, c_ro = f"l1_clk_b[{grp_id}]", f"ro_clk_b[{grp_id}]"
        lines += [
            f"  wire bs_f_{r}, sg_f_{r}, bs_fb_{r};",
            f"  LAT_H_1F_DUAL_CUST u_r{r}_ctrl (.CLK({c_l1}), .D0(bit_start), .D1(bit_is_sign), .Q0(bs_f_{r}), .Q1(sg_f_{r}));",
            f"  INVx2_ASAP7_75t_R  u_r{r}_bsb  (.A(bs_f_{r}), .Y(bs_fb_{r}));",
        ]
        stats["LAT_H_1F_DUAL_CUST"] += 1
        cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1: cols[0].append((0, f"x_bit_vec[{c}]"))
            elif w == -1: cols[0].append((0, f"x_inv[{c}]"))
        cols = build_wallace_tree_quad(lines, cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"h3r{r}")

        # Stage 2: Self-dual 2-level FA24_1F_CUST shift-accumulator (ZERO COMP42s, ZERO per-bit sq/cq inverters!)
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, s1n_{r}, co1n_{r}, ns_{r}, nc_{r};")
        for b in range(12):
            v = cols.get(b, [])
            pa = v[0][1] if len(v) >= 1 else "tie0"
            pb = v[1][1] if len(v) >= 2 else "tie0"
            xa, xb = nw("xa"), nw("xb")
            lines.append(f"  wire {xa}, {xb};")
            lines.append(f"  XOR2xp5_ASAP7_75t_R u_{nw('xa')} (.A({pa}), .B(sg_f_{r}), .Y({xa}));")
            lines.append(f"  XOR2xp5_ASAP7_75t_R u_{nw('xb')} (.A({pb}), .B(sg_f_{r}), .Y({xb}));")
            if b == 0:
                sh_s, sh_cn, co1_prev = "tie0", "tie1", "tie1"
            else:
                sh_s, sh_cn = nw("shs"), nw("shcn")
                lines.append(f"  wire {sh_s}, {sh_cn};")
                lines.append(f"  AND2x2_ASAP7_75t_R   u_{nw('as')} (.A(bs_fb_{r}), .B(sq_{r}[{b-1}]), .Y({sh_s}));")
                lines.append(f"  NAND2xp5_ASAP7_75t_R u_{nw('nc')} (.A(bs_fb_{r}), .B(cq_{r}[{b-1}]), .Y({sh_cn}));")
                co1_prev = f"co1n_{r}[{b-1}]"
            # L1: FA24(xa, xb, sh_s) -> (s1n, co1n)
            # L2: FA24(s1n, co1n_prev, ~sh_c) -> (ns, nc) [self-dual -> positive polarity outputs!]
            lines.append(f"  FA24_1F_CUST u_{nw('f1')} (.A({xa}), .B({xb}), .CI({sh_s}), .SN(s1n_{r}[{b}]), .CON(co1n_{r}[{b}]));")
            lines.append(f"  FA24_1F_CUST u_{nw('f2')} (.A(s1n_{r}[{b}]), .B({co1_prev}), .CI({sh_cn}), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));")
            stats["FA24_1F_CUST"] += 2

        # Pack 24 acc bits (12 sq + 12 cq) into ONLY 6x TCFF_1F_QUAD_CUST per row (192x total vs 384x DUAL)!
        for b in range(0, 12, 2):
            c_d0 = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            c_d1 = f"nc_{r}[{b}]"
            lines.append(
                f"  TCFF_1F_QUAD_CUST u_{nw('aq')} (.CLK({c_ro}), "
                f".D0(ns_{r}[{b}]), .D1({c_d0}), .D2(ns_{r}[{b+1}]), .D3({c_d1}), "
                f".Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]), .Q2(sq_{r}[{b+1}]), .Q3(cq_{r}[{b+1}]));"
            )
            stats["TCFF_1F_QUAD_CUST"] += 1
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines += [
        "  wire [12:0] cca_c, cca_cb; wire [11:0] cca_dn;",
        "  assign cca_c[0] = tie0; assign cca_cb[0] = eval_s2;",
    ]
    for b in range(12):
        nc_in = "tie0" if b == 0 else f"nc_0[{b-1}]"
        lines.append(
            f"  CCA_BIT_RTZ_1F_CUST u_s2cca_{b} (.EVALB(evalb_s2), .A(ns_0[{b}]), .B({nc_in}), "
            f".CI(cca_c[{b}]), .CIB(cca_cb[{b}]), .CO(cca_c[{b+1}]), .COB(cca_cb[{b+1}]), .DONE(cca_dn[{b}]));"
        )
        stats["CCA_BIT_RTZ_1F_CUST"] += 1
    emit_ctree(lines, [f"cca_dn[{b}]" for b in range(12)], "done_s2", "s2ct", stats)
    lines.append("endmodule\n")
    rtl_v.write_text("\n".join(lines))

    # Bit-exact iverilog on real silesia/dickens L0_w1 across BOTH b1_wave_mode=0 & 1 (24x32 = 768 outputs!)
    T_sim = 24
    X_sim = X[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    n_neg = np.sum(W == -1, axis=1).astype(np.int64)
    abits = 4; mask = (1 << abits) - 1; hex_k = (K + 3) // 4
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg rst_n=0, req_in=0, ack_in=0, bit_start=0, bit_is_sign=0, b1_wave_mode=0;",
        f"  reg [{K-1}:0] x_bit_vec=0; wire ack_out, req_out; wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {name} dut(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.bit_start(bit_start),.bit_is_sign(bit_is_sign),.b1_wave_mode(b1_wave_mode),.x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat));",
        "  integer errs=0; reg [11:0] got_sum; initial begin #60000; rst_n=1; #60000;",
    ]
    for t in range(T_sim):
        xv = X_sim[t].astype(np.int64) & mask
        b1m = 1 if (t >= 12) else 0
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | int((xv[k] >> bi) & 1)
            is_st = 1 if bi == abits - 1 else 0
            is_sg = 1 if bi == abits - 1 else 0
            tb += [
                f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; b1_wave_mode=1'b{b1m}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #20000;",
                "    req_in=1; #60000; if (ack_out !== 1'b1) errs = errs + 1;",
                "    req_in=0; #80000; if (req_out !== 1'b1) errs = errs + 1;",
            ]
            if bi == 0:
                for r in range(M):
                    bias = (int(n_neg[r]) + 16) & 0xFFF
                    tb.append(
                        f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias:03x}; "
                        f"if (got_sum !== 12'h{int(Y_exp[t, r]) & 0xFFF:03x}) errs = errs + 1;"
                    )
            tb += [
                "    ack_in=1; #60000; if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    tb += ['    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule']
    tb_p = wdir / "tb_w1.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_w1"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(V5_GDS_BEH), str(LAGS_SIM_V), str(rtl_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", sout).group(1))
    assert errs == 0, f"{name} VERIFY FAILED: {sout}"
    print(f"[VERIFIED] {name:28s}: errs={errs}/768 (real dickens, b1_wave_mode 0 & 1!), custom={dict(stats)}", flush=True)
    return rtl_v, dict(stats), errs


# ==============================================================================
# 2. w2_v6_lags_chunk32_skip (LAT_QUAD + TCFF_QUAD + Self-Dual FA24 Sub & Acc!)
# ==============================================================================
def build_and_verify_w2_v6() -> tuple[Path, dict, int, dict]:
    name = "w2_v6_lags_chunk32_skip"
    wdir = BLK_DIR / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = wdir / f"{name}.v"
    W = np.load(ROOT / "tiles/hmacro_L0_w2_W.npy")
    X = np.load(ROOT / "traces/L0_w2.npy")[:, :276]
    M, K = W.shape
    n_chunks = (K + 31) // 32

    lines = [
        "`timescale 1ns/1ps",
        f"module {name} (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire bit_start, input wire b1_wave_mode,",
        f"  input  wire [{n_chunks-1}:0] chunk_nz,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*12-1}:0] s_flat,",
        f"  output wire [{M*12-1}:0] c_flat",
        ");",
        "  wire tie0, tie1;",
        "  TIELOx1_ASAP7_75t_R u_tie0 (.L(tie0));",
        "  TIEHIx1_ASAP7_75t_R u_tie1 (.H(tie1));",
        "  wire eval_s1, mon_done, done_s1, req_out_b, c1_z, s1_fire, lat1_raw, lat1_clk;",
        "  wire ack_in_b, eval_s2, evalb_s2, done_s2, c2_z, any_chunk_nz;",
        "  AND2x2_ASAP7_75t_R u_ev1 (.A(rst_n), .B(req_in), .Y(eval_s1));",
        "  wire cnz_01, cnz_23, cnz_45, cnz_67, cnz_03, cnz_47, cnz_07, all_zero_skip;",
        "  OR2x2_ASAP7_75t_R u_cz0 (.A(chunk_nz[0]), .B(chunk_nz[1]), .Y(cnz_01));",
        "  OR2x2_ASAP7_75t_R u_cz1 (.A(chunk_nz[2]), .B(chunk_nz[3]), .Y(cnz_23));",
        "  OR2x2_ASAP7_75t_R u_cz2 (.A(chunk_nz[4]), .B(chunk_nz[5]), .Y(cnz_45));",
        "  OR2x2_ASAP7_75t_R u_cz3 (.A(chunk_nz[6]), .B(chunk_nz[7]), .Y(cnz_67));",
        "  OR2x2_ASAP7_75t_R u_cz4 (.A(cnz_01),      .B(cnz_23),      .Y(cnz_03));",
        "  OR2x2_ASAP7_75t_R u_cz5 (.A(cnz_45),      .B(cnz_67),      .Y(cnz_47));",
        "  OR2x2_ASAP7_75t_R u_cz6 (.A(cnz_03),      .B(cnz_47),      .Y(cnz_07));",
        "  OR2x2_ASAP7_75t_R u_cz7 (.A(cnz_07),      .B(chunk_nz[8]), .Y(any_chunk_nz));",
        "  INVx2_ASAP7_75t_R u_azs (.A(any_chunk_nz), .Y(all_zero_skip));",
    ]
    stats = collections.Counter()
    for br in (0, 1):
        prev = "eval_s1"
        for st in range(6):
            a_pin, b_pin = ("tie1", "tie0") if (st % 2 == 0) else ("tie0", "tie1")
            sn, co = f"m{br}_s{st}", f"m{br}_c{st}"
            lines.append(f"  wire {sn}, {co};")
            lines.append(f"  FA24_2F_CUST u_mon_{br}_{st} (.A({a_pin}), .B({b_pin}), .CI({prev}), .SN({sn}), .CON({co}));")
            stats["FA24_2F_CUST"] += 1
            prev = co
    lines += [
        "  LAGS_CELEM_1F_CUST u_mon_cel (.A(m0_c5), .B(m1_c5), .Z(mon_done));",
        "  wire mon_or_skip;",
        "  OR2x2_ASAP7_75t_R  u_skp_or  (.A(mon_done),  .B(all_zero_skip), .Y(mon_or_skip));",
        "  AND2x2_ASAP7_75t_R u_d1_and  (.A(eval_s1),   .B(mon_or_skip),   .Y(done_s1));",
        "  INVx2_ASAP7_75t_R  u_ro_inv  (.A(req_out),   .Y(req_out_b));",
        "  LAGS_CELEM_1F_CUST u_c1_ctrl (.A(done_s1),   .B(req_out_b),     .Z(c1_z));",
        "  AND2x2_ASAP7_75t_R u_s1f_and (.A(rst_n),     .B(c1_z),          .Y(s1_fire));",
        "  BUFx4_ASAP7_75t_R  u_ack_buf (.A(s1_fire),   .Y(ack_out));",
        "  INVx6_ASAP7_75t_R  u_l1c_inv (.A(s1_fire),   .Y(lat1_raw));",
        "  OR2x6_ASAP7_75t_R  u_b1_byp  (.A(lat1_raw),  .B(b1_wave_mode),  .Y(lat1_clk));",
        "  INVx2_ASAP7_75t_R  u_ai_inv  (.A(ack_in),    .Y(ack_in_b));",
        "  AND2x2_ASAP7_75t_R u_ev2_and (.A(s1_fire),   .B(ack_in_b),      .Y(eval_s2));",
        "  INVx4_ASAP7_75t_R  u_eb2_inv (.A(eval_s2),   .Y(evalb_s2));",
        "  LAGS_CELEM_1F_CUST u_c2_ctrl (.A(done_s2),   .B(ack_in_b),      .Z(c2_z));",
        "  AND2x4_ASAP7_75t_R u_ro_and  (.A(rst_n),     .B(c2_z),          .Y(req_out));",
        "  wire [3:0] l1_clk_b, ro_clk_b;",
    ]
    stats["LAGS_CELEM_1F_CUST"] += 3
    for g in range(4):
        lines.append(f"  BUFx6f_ASAP7_75t_R u_l1b_{g} (.A(lat1_clk), .Y(l1_clk_b[{g}]));")
        lines.append(f"  BUFx6f_ASAP7_75t_R u_rob_{g} (.A(req_out),  .Y(ro_clk_b[{g}]));")

    lines.append(f"  wire [{K-1}:0] x_g;")
    for c in range(K):
        lines.append(f"  AND2x2_ASAP7_75t_R u_xg_{c} (.A(x_bit_vec[{c}]), .B(chunk_nz[{c // 32}]), .Y(x_g[{c}]));")

    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

    for r in range(M):
        grp_id = r // 8
        c_l1, c_ro = f"l1_clk_b[{grp_id}]", f"ro_clk_b[{grp_id}]"
        lines += [
            f"  wire bs_f_{r}, bs_du_{r}, bs_fb_{r};",
            f"  LAT_H_1F_DUAL_CUST u_r{r}_ctrl (.CLK({c_l1}), .D0(bit_start), .D1(tie0), .Q0(bs_f_{r}), .Q1(bs_du_{r}));",
            f"  INVx2_ASAP7_75t_R  u_r{r}_bsb  (.A(bs_f_{r}), .Y(bs_fb_{r}));",
        ]
        stats["LAT_H_1F_DUAL_CUST"] += 1
        p_cols = collections.defaultdict(list)
        n_cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1: p_cols[0].append((0, f"x_g[{c}]"))
            elif w == -1: n_cols[0].append((0, f"x_g[{c}]"))
        p_out = build_wallace_tree_quad(lines, p_cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"p3r{r}")
        n_out = build_wallace_tree_quad(lines, n_cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"n3r{r}")

        # Stage 2: Self-dual 2-level FA24_1F subtractor (ZERO inverter on nb!) + Self-dual 2-level FA24_1F acc!
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, d1n_{r}, dc1n_{r}, ds_{r}, dc_{r}, a1n_{r}, ac1n_{r}, ns_{r}, nc_{r};")
        for b in range(12):
            vp = p_out.get(b, []); vn = n_out.get(b, [])
            pa = vp[0][1] if len(vp) >= 1 else "tie0"
            pb = vp[1][1] if len(vp) >= 2 else "tie0"
            na = vn[0][1] if len(vn) >= 1 else "tie0"
            nb = vn[1][1] if len(vn) >= 2 else "tie0"
            nab = nw("nab")
            lines.append(f"  wire {nab}; INV_1F_CUST u_{nw('ina')} (.A({na}), .Y({nab}));")
            dc1_prev = "tie1" if b == 0 else f"dc1n_{r}[{b-1}]"
            # Self-dual sub: L1 FA24(pa, pb, ~na) -> (d1n, dc1n); L2 FA24(d1n, dc1n_prev, nb) -> (ds, dc)
            lines.append(f"  FA24_1F_CUST u_{nw('sf1')} (.A({pa}), .B({pb}), .CI({nab}), .SN(d1n_{r}[{b}]), .CON(dc1n_{r}[{b}]));")
            lines.append(f"  FA24_1F_CUST u_{nw('sf2')} (.A(d1n_{r}[{b}]), .B({dc1_prev}), .CI({nb}), .SN(ds_{r}[{b}]), .CON(dc_{r}[{b}]));")
            dc_in = "tie0" if b == 0 else f"dc_{r}[{b-1}]"
            if b == 0:
                sh_s, sh_cn, ac1_prev = "tie0", "tie1", "tie1"
            else:
                sh_s, sh_cn = nw("shs"), nw("shcn")
                lines.append(f"  wire {sh_s}, {sh_cn};")
                lines.append(f"  AND2x2_ASAP7_75t_R   u_{nw('as')} (.A(bs_fb_{r}), .B(sq_{r}[{b-1}]), .Y({sh_s}));")
                lines.append(f"  NAND2xp5_ASAP7_75t_R u_{nw('nc')} (.A(bs_fb_{r}), .B(cq_{r}[{b-1}]), .Y({sh_cn}));")
                ac1_prev = f"ac1n_{r}[{b-1}]"
            lines.append(f"  FA24_1F_CUST u_{nw('af1')} (.A(ds_{r}[{b}]), .B({dc_in}), .CI({sh_s}), .SN(a1n_{r}[{b}]), .CON(ac1n_{r}[{b}]));")
            lines.append(f"  FA24_1F_CUST u_{nw('af2')} (.A(a1n_{r}[{b}]), .B({ac1_prev}), .CI({sh_cn}), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));")
            stats["FA24_1F_CUST"] += 4

        for b in range(0, 12, 2):
            c_d0 = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            c_d1 = f"nc_{r}[{b}]"
            lines.append(
                f"  TCFF_1F_QUAD_CUST u_{nw('aq')} (.CLK({c_ro}), "
                f".D0(ns_{r}[{b}]), .D1({c_d0}), .D2(ns_{r}[{b+1}]), .D3({c_d1}), "
                f".Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]), .Q2(sq_{r}[{b+1}]), .Q3(cq_{r}[{b+1}]));"
            )
            stats["TCFF_1F_QUAD_CUST"] += 1
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines += [
        "  wire [12:0] cca_c, cca_cb; wire [11:0] cca_dn;",
        "  assign cca_c[0] = tie0; assign cca_cb[0] = eval_s2;",
    ]
    for b in range(12):
        nc_in = "tie0" if b == 0 else f"nc_0[{b-1}]"
        lines.append(
            f"  CCA_BIT_RTZ_1F_CUST u_s2cca_{b} (.EVALB(evalb_s2), .A(ns_0[{b}]), .B({nc_in}), "
            f".CI(cca_c[{b}]), .CIB(cca_cb[{b}]), .CO(cca_c[{b+1}]), .COB(cca_cb[{b+1}]), .DONE(cca_dn[{b}]));"
        )
        stats["CCA_BIT_RTZ_1F_CUST"] += 1
    emit_ctree(lines, [f"cca_dn[{b}]" for b in range(12)], "done_s2", "s2ct", stats)
    lines.append("endmodule\n")
    rtl_v.write_text("\n".join(lines))

    # Bit-exact iverilog on real silesia/dickens L0_w2 across BOTH b1_wave_mode=0 & 1!
    T_sim = 24
    X_sim = X[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    abits = 3; hex_k = (K + 3) // 4
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg rst_n=0, req_in=0, ack_in=0, bit_start=0, b1_wave_mode=0;",
        f"  reg [{n_chunks-1}:0] chunk_nz=0; reg [{K-1}:0] x_bit_vec=0;",
        f"  wire ack_out, req_out; wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {name} dut(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.bit_start(bit_start),.b1_wave_mode(b1_wave_mode),.chunk_nz(chunk_nz),.x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat));",
        "  integer errs=0; reg [11:0] got_sum; initial begin #60000; rst_n=1; #60000;",
    ]
    n_zero_chunks_sim = 0; n_tot_chunks_sim = 0
    for t in range(T_sim):
        xv = X_sim[t]
        b1m = 1 if (t >= 12) else 0
        for bi in range(abits - 1, -1, -1):
            bvec = 0; cnz = 0
            for k in range(K - 1, -1, -1):
                bit = (int(xv[k]) >> bi) & 1
                bvec = (bvec << 1) | bit
                if bit: cnz |= (1 << (k // 32))
            for g in range(n_chunks):
                n_tot_chunks_sim += 1
                if ((cnz >> g) & 1) == 0: n_zero_chunks_sim += 1
            is_st = 1 if bi == abits - 1 else 0
            tb += [
                f"    bit_start=1'b{is_st}; b1_wave_mode=1'b{b1m}; chunk_nz={n_chunks}'h{cnz:03x}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #20000;",
                "    req_in=1; #60000; if (ack_out !== 1'b1) errs = errs + 1;",
                "    req_in=0; #80000; if (req_out !== 1'b1) errs = errs + 1;",
            ]
            if bi == 0:
                for r in range(M):
                    tb.append(
                        f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'd14; "
                        f"if (got_sum !== 12'h{int(Y_exp[t, r]) & 0xFFF:03x}) errs = errs + 1;"
                    )
            tb += [
                "    ack_in=1; #60000; if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    tb += ['    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule']
    tb_p = wdir / "tb_w2.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_w2"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(V5_GDS_BEH), str(LAGS_SIM_V), str(rtl_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", sout).group(1))
    assert errs == 0, f"{name} VERIFY FAILED: {sout}"

    prev_b = np.zeros(K, dtype=np.int8)
    toggles = 0; total_bits = 0
    for t in range(T_sim):
        for bi in range(abits - 1, -1, -1):
            cur_b = ((X_sim[t] >> bi) & 1).astype(np.int8)
            toggles += int(np.sum(cur_b != prev_b)); total_bits += K; prev_b = cur_b
    dickens_alpha = toggles / total_bits
    act_info = {
        "dickens_chunk32_zero_pct": round(n_zero_chunks_sim / n_tot_chunks_sim * 100.0, 2),
        "dickens_input_toggle_alpha": round(dickens_alpha, 4),
    }
    print(f"[VERIFIED] {name:28s}: errs={errs}/768 (b1_wave_mode 0 & 1!), zero_chunks={act_info['dickens_chunk32_zero_pct']}%, alpha={act_info['dickens_input_toggle_alpha']}", flush=True)
    return rtl_v, dict(stats), errs, act_info


# ==============================================================================
# 3. IP1_GDN_4a_Lat2P_BS1b_v6 (LAT_QUAD + Unified FA24_1F Dadda pop64(pos-neg)!)
# ==============================================================================
def build_and_verify_ip1_v6() -> tuple[Path, dict, int]:
    name = "IP1_GDN_4a_Lat2P_BS1b_v6"
    wdir = BLK_DIR / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = wdir / f"{name}.v"
    mapped_v = wdir / f"{name}_mapped.v"

    lines = [
        "`timescale 1ns/1ps",
        f"module {name} (",
        "  input  wire        clk,",
        "  input  wire        rst_n,",
        "  input  wire        v_bit,",
        "  input  wire [63:0] s_dec_in,",
        "  input  wire [63:0] k_pos,",
        "  input  wire [63:0] k_neg,",
        "  input  wire [63:0] q_pos,",
        "  input  wire [63:0] q_neg,",
        "  output wire [63:0] s_state_q,",
        "  output wire signed [7:0] o_plane",
        ");",
        "  wire [63:0] s_lat_mid, s_next_d, s_upd;",
    ]
    for j in range(64):
        lines += [
            f"  wire kv_{j} = (k_pos[{j}] & v_bit) | (k_neg[{j}] & ~v_bit);",
            f"  assign s_upd[{j}] = (s_state_q[{j}] ^ s_dec_in[{j}]) ^ kv_{j};",
            f"  assign s_next_d[{j}] = rst_n ? s_upd[{j}] : 1'b0;",
        ]
    # 16x LAT_H_1F_QUAD_CUST + 16x LAT_L_1F_QUAD_CUST (replaces 64x LAT_DUAL!)
    for j in range(16):
        b = 4 * j
        lines.append(
            f"  LAT_H_1F_QUAD_CUST u_lh_{j} (.CLK(clk), "
            f".D0(s_next_d[{b}]), .D1(s_next_d[{b+1}]), .D2(s_next_d[{b+2}]), .D3(s_next_d[{b+3}]), "
            f".Q0(s_lat_mid[{b}]), .Q1(s_lat_mid[{b+1}]), .Q2(s_lat_mid[{b+2}]), .Q3(s_lat_mid[{b+3}]));"
        )
        lines.append(
            f"  LAT_L_1F_QUAD_CUST u_ll_{j} (.CLK(clk), "
            f".D0(s_lat_mid[{b}]), .D1(s_lat_mid[{b+1}]), .D2(s_lat_mid[{b+2}]), .D3(s_lat_mid[{b+3}]), "
            f".Q0(s_state_q[{b}]), .Q1(s_state_q[{b+1}]), .Q2(s_state_q[{b+2}]), .Q3(s_state_q[{b+3}]));"
        )

    # Single unified 8-bit FA24_1F Dadda tree computing popcount(pos_hits) - popcount(neg_hits)!
    # Uses 18x MIRROR1F_POP7_3_GDS (9 pos + 9 neg) + exact 2's-complement negation:
    #   -p_neg_k = (~p_neg_k + 1) mod 256 -> sum of 9 inverted 3-bit counts + ~neg_hits[63] + const!
    # Check exact constant (mod 256):
    #   Each 3-bit p_neg_k in [0..7]: -p_neg_k == (7 - p_neg_k) - 7 == (~p_neg_k[2:0]) - 7 (mod 256)
    #   And -neg_hits[63] == (~neg_hits[63]) - 1!
    #   Total offset across 9x 3-bit + 1x 1-bit = -(9*7 + 1) = -64 == +192 == 8'hC0 (bits 6 and 7 = 1)!
    lines += [
        "  wire [63:0] pos_hits = q_pos & s_state_q;",
        "  wire [63:0] neg_hits = q_neg & s_state_q;",
    ]
    dcols = collections.defaultdict(list)
    for g in range(9):
        o = 7 * g
        lines.append(f"  wire [2:0] pp_{g}, pn_{g};")
        lines.append(f"  MIRROR1F_POP7_3_GDS u_pp_{g} (.X0(pos_hits[{o}]), .X1(pos_hits[{o+1}]), .X2(pos_hits[{o+2}]), .X3(pos_hits[{o+3}]), .X4(pos_hits[{o+4}]), .X5(pos_hits[{o+5}]), .X6(pos_hits[{o+6}]), .C0(pp_{g}[0]), .C1(pp_{g}[1]), .C2(pp_{g}[2]));")
        lines.append(f"  MIRROR1F_POP7_3_GDS u_pn_{g} (.X0(neg_hits[{o}]), .X1(neg_hits[{o+1}]), .X2(neg_hits[{o+2}]), .X3(neg_hits[{o+3}]), .X4(neg_hits[{o+4}]), .X5(neg_hits[{o+5}]), .X6(neg_hits[{o+6}]), .C0(pn_{g}[0]), .C1(pn_{g}[1]), .C2(pn_{g}[2]));")
        for b in range(3):
            dcols[b].append(f"pp_{g}[{b}]")
            pnb = f"pnb_{g}_{b}"
            lines.append(f"  wire {pnb}; INV_1F_CUST u_ipn_{g}_{b} (.A(pn_{g}[{b}]), .Y({pnb}));")
            dcols[b].append(pnb)
    lines.append("  wire nh63b; INV_1F_CUST u_inh63 (.A(neg_hits[63]), .Y(nh63b));")
    dcols[0].append("pos_hits[63]")
    dcols[0].append("nh63b")
    # Constant +192 (0xC0 = bits 6 and 7) -> exact signed 8-bit pop(pos) - pop(neg)!
    dcols[6].append("1'b1")
    dcols[7].append("1'b1")
    wl, da, db, _ = _emit_fa24_1f_dadda(dcols, 8, "gdn_d")
    lines += wl + [
        f"  wire [7:0] da_w = {da}; wire [7:0] db_w = {db};",
        "  assign o_plane = da_w + db_w;",
        "endmodule\n",
    ]
    rtl_v.write_text("\n".join(lines))

    # Synthesize with Yosys preserving custom cells!
    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}", f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5_GDS_LIB}", f"read_liberty -lib {V6_LIB}",
        f"read_verilog -sv {rtl_v}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}", f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)

    # Bit-exact iverilog (200 cycles random stimulus!)
    rng = random.Random(777)
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0, v_bit=0;",
        "  reg [63:0] s_dec_in=0, k_pos=0, k_neg=0, q_pos=0, q_neg=0;",
        "  wire [63:0] s_state_q; wire signed [7:0] o_plane; integer errs=0;",
        f"  {name} dut(.clk(clk),.rst_n(rst_n),.v_bit(v_bit),.s_dec_in(s_dec_in),.k_pos(k_pos),.k_neg(k_neg),.q_pos(q_pos),.q_neg(q_neg),.s_state_q(s_state_q),.o_plane(o_plane));",
        "  initial begin #20000; clk=1; #20000; clk=0; #20000; rst_n=1; #20000;",
    ]
    s_cur = 0
    for cyc in range(200):
        vb = rng.getrandbits(1)
        sd = rng.getrandbits(64); kp = rng.getrandbits(64); kn = rng.getrandbits(64)
        qp = rng.getrandbits(64); qn = rng.getrandbits(64) & (~qp & ((1 << 64) - 1))
        kv = (kp if vb else kn)
        s_next = (s_cur ^ sd) ^ kv
        pc = bin(qp & s_next).count("1"); nc = bin(qn & s_next).count("1")
        exp_o = (pc - nc) & 0xFF
        s_cur = s_next
        tb += [
            f"    v_bit=1'b{vb}; s_dec_in=64'h{sd:016x}; k_pos=64'h{kp:016x}; k_neg=64'h{kn:016x}; q_pos=64'h{qp:016x}; q_neg=64'h{qn:016x}; #10000;",
            "    clk=1; #20000; clk=0; #20000;",
            f"    if (s_state_q !== 64'h{s_cur:016x} || o_plane !== 8'h{exp_o:02x}) errs = errs + 1;",
        ]
    tb += ['    $display("EQUIV_ERRS=%0d", errs); $finish; end endmodule']
    tb_p = wdir / "tb_ip1.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_ip1"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(V5_GDS_BEH), str(LAGS_SIM_V), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"EQUIV_ERRS=(\d+)", sout).group(1))
    assert errs == 0, f"{name} VERIFY FAILED: {sout}"
    net_txt = mapped_v.read_text()
    stats = {cn: len(re.findall(rf"\b{cn}\b", net_txt))
             for cn in ("LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST", "MIRROR1F_POP7_3_GDS", "FA24_1F_CUST") if cn in net_txt}
    print(f"[VERIFIED] {name:28s}: errs={errs}/200, custom={stats}", flush=True)
    return mapped_v, stats, errs


def harden_one_block(args) -> dict:
    name, net_v, util_cands, real_alpha, is_clocked = args
    t0 = time.perf_counter()
    wdir = net_v.parent
    drc_p, spef_p, def_p, lef_p = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef"
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    clk_ps = 2000.0
    clk_tcl = (
        f"create_clock -name clk -period {clk_ps:.1f} [get_ports clk]\n"
        f"set_input_delay 20.0 -clock clk [all_inputs]\n"
        f"set_output_delay 20.0 -clock clk [all_outputs]"
    ) if is_clocked else (
        f"create_clock -name vclk -period {clk_ps:.1f}\n"
        f"set_input_delay 20.0 -clock vclk [all_inputs]\n"
        f"set_output_delay 20.0 -clock vclk [all_outputs]\n"
        f"catch {{ set_disable_timing [get_cells -hier *u_c1_ctrl*] -from B -to Z }}"
    )

    used_util = util_cands[0]
    out_txt = ""
    reused = False
    for util in util_cands:
        log_p = wdir / f"openroad_u{util}.log"
        if spef_p.exists() and spef_p.stat().st_size > 1000 and _count_drc(drc_p) == 0 and log_p.exists() and "=== SPEF_POWER_REAL ===" in log_p.read_text():
            used_util = util
            out_txt = log_p.read_text()
            reused = True
            print(f"  -> {name} u={util}: REUSED existing DRC=0 .spef!", flush=True)
            break
    if not reused:
        for util in util_cands:
            used_util = util
            gp_dens = min(0.76, round(util / 100.0 + 0.14, 2))
            for p_rm in (drc_p, spef_p):
                if p_rm.exists(): p_rm.unlink()
            tcl_p = wdir / f"run_rcx_u{util}.tcl"
            tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5_GDS_LEF}
read_lef {V5_LAT_LEF}
read_lef {V6_LEF}
read_lef {V6_TQ_LEF}
read_lef {V5_AL_LEF}
read_lef {V5_RTZ_LEF}
{read_libs}
read_liberty {V5_GDS_LIB}
read_liberty {V5_LAT_LIB}
read_liberty {V6_LIB}
read_liberty {V6_TQ_LIB}
read_liberty {V5_AL_LIB}
read_liberty {V5_RTZ_LIB}
read_verilog {net_v}
link_design {name}

{clk_tcl}

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
source {ASAP7_RC}
estimate_parasitics -global_routing
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef {lef_p}

puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_POWER_A25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== SPEF_POWER_REAL ==="
set_power_activity -global -activity {real_alpha:.4f} -duty 0.5
report_power
""")
            p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
            out_txt = p.stdout + "\n" + p.stderr
            (wdir / f"openroad_u{util}.log").write_text(out_txt)
            drc_now = _count_drc(drc_p)
            print(f"  -> {name} u={util}: rc={p.returncode}, DRC={drc_now}", flush=True)
            if p.returncode == 0 and drc_now == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
                break
        else:
            raise RuntimeError(f"OpenROAD DRC=0 failed on {name}:\n" + "\n".join(out_txt.splitlines()[-25:]))

    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
    spef_dly, pw_a25, lw_a25 = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER_A25")
    _,        pw_rl,  lw_rl  = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER_REAL")
    clk_s = clk_ps * 1e-12
    e_a25_pj = max(0.0, pw_a25 - lw_a25) * clk_s * 1e12
    e_rl_pj  = max(0.0, pw_rl  - lw_rl)  * clk_s * 1e12

    return {
        "name": name, "util_used": used_util, "tritonroute_drc": _count_drc(drc_p),
        "spef_kb": round(spef_p.stat().st_size / 1024.0, 1),
        "active_area_um2": round(act_um2, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2), "spef_delay_ps": round(spef_dly, 1),
        "e_cyc_070v_a25_raw_pj": round(e_a25_pj, 4),
        "e_cyc_070v_real_alpha_raw_pj": round(e_rl_pj, 4),
        "real_alpha_used": real_alpha,
        "leakage_070v_uW": round(lw_a25 * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p)},
    }


def main():
    t0 = time.perf_counter()
    w1_v, w1_st, w1_err = build_and_verify_w1_v6()
    w2_v, w2_st, w2_err, w2_act = build_and_verify_w2_v6()
    ip1_v, ip1_st, ip1_err = build_and_verify_ip1_v6()

    jobs = [
        ("w1_v6_lags_trim_32x288",  w1_v,  [54, 50, 46], 0.25, False),
        ("w2_v6_lags_chunk32_skip", w2_v,  [50, 46, 42], w2_act["dickens_input_toggle_alpha"], False),
        ("IP1_GDN_4a_Lat2P_BS1b_v6", ip1_v, [52, 48, 44], 0.25, True),
    ]
    res_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(harden_one_block, jobs):
            res_map[r["name"]] = r

    # Attach SPICE-calibrated incremental handshake/clock energy (same formula as v5!)
    # TCFF_1F_QUAD_CUST idle clk = 1.3204 fJ/quad (vs TCFF_1F_DUAL 1.07 fJ/dual -> 192 quads vs 384 duals saves 38%!)
    # LAT_H_1F_QUAD_CUST idle clk = 0.7538 fJ/quad (vs LAT_H_1F_DUAL 0.53 fJ/dual -> saves 29%!)
    # Incremental beyond OpenSTA alpha=0.25 = 0.75 * (n_cca*0.75 + n_cel*0.76 + n_latq*0.7538 + n_latd*0.53 + n_tcffq*1.3204) fJ!
    for nm, st, err, extra in [
        ("w1_v6_lags_trim_32x288",   w1_st,  w1_err,  {}),
        ("w2_v6_lags_chunk32_skip",  w2_st,  w2_err,  {"dickens_activity": w2_act}),
        ("IP1_GDN_4a_Lat2P_BS1b_v6", ip1_st, ip1_err, {}),
    ]:
        r = res_map[nm]
        r["verify_errs"] = err
        r["cells"] = st
        r.update(extra)
        if not nm.startswith("IP1"):
            inc_fj = 0.75 * (
                st.get("CCA_BIT_RTZ_1F_CUST", 0) * 0.75
                + st.get("LAGS_CELEM_1F_CUST", 0) * 0.76
                + st.get("LAT_H_1F_QUAD_CUST", 0) * 0.7538
                + st.get("LAT_H_1F_DUAL_CUST", 0) * 0.53
                + st.get("TCFF_1F_QUAD_CUST", 0) * 1.3204
            )
            r["e_cyc_070v_a25_spice_pj"]  = round(r["e_cyc_070v_a25_raw_pj"] + inc_fj / 1000.0, 4)
            r["e_cyc_070v_real_spice_pj"] = round(r["e_cyc_070v_real_alpha_raw_pj"] + inc_fj / 1000.0, 4)
        print(
            f"[SUMMARY] {nm:26s} | Err={err} | DRC={r['tritonroute_drc']} | SPEF={r['spef_kb']}KB | "
            f"Act={r['active_area_um2']} Die={r['die_area_um2']}um2 | Dly={r['spef_delay_ps']}ps | "
            f"E_a25={r.get('e_cyc_070v_a25_spice_pj', r['e_cyc_070v_a25_raw_pj'])}pJ | "
            f"E_real={r.get('e_cyc_070v_real_spice_pj', r['e_cyc_070v_a25_raw_pj'])}pJ | Lk={r['leakage_070v_uW']}uW",
            flush=True,
        )

    (WORKDIR / "v6_lags_matrix_gdn_hardened.json").write_text(json.dumps(res_map, indent=2))
    print(f"\nALL 3 MATRIX & GDN LAGS V6 MACROS HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_v6_matrix_gdn.py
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
        raise RuntimeError(f"harden_v6_lags_matrix_gdn failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v6_lags_upgrade/matrix_gdn/v6_lags_matrix_gdn_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v6_lags_matrix_gdn_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v6_lags_matrix_gdn_hardened.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
