#!/usr/bin/env python3
"""Step 3 (LAGS v6-ECO Signoff Freeze): Harden ALL 4 Matrix + Dense Tiles in isolated
~/eda/hetero_pr/v6_lags_eco_freeze/matrix/ with ALL 7 compression-fc %430 Signoff ECOs baked in:

  1. w1_v6_eco_32x288       (32x288 L0_w1, 64.5% nz, 2-branch 26-stg FA24_2F monitor >=5.5sigma!)
  2. w2_v6_eco_chunk32_skip (32x276 L0_w2, 58.0% nz, split +1/-1 + 9x chunk_nz + 2-branch 24-stg monitor!)
  3. outp_v6_eco_72x128     (72x128 L0_outp dense 11-bit tile, 58.4% nz, 2-branch 22-stg monitor!)
  4. head_v6_eco_32x288     (32x288 head densest tile, 67.9% nz, 2-branch 26-stg monitor!)

ALL 4 tiles include:
  - ECO #1: 2-branch 22..26-stage FA24_2F_CUST max-of-2 monitor (>=5.5sigma tracking!)
  - ECO #2 & #7: set_max_fanout 24 + set_load 12.0 [all_outputs] + repair_design (BUFx6f/BUFx8 outputs!)
  - ECO #3: iso_en output isolation clamps + island_rst_n local reset (verified in iverilog!)
  - ECO #4: 4x BUFx2 hold buffers on bit_start/bit_is_sign + 4x BUFx4 delay tap on external req_out
            strictly after ro_clk_b (guarantees t_buf(req_out) > t_cq(TCFF_QUAD) + hold!)
  - ECO #5 & #6: Unified fc_signoff LEF/LIB + 0 banned >=4-stack cells asserted post-route!
  - LAGS v6 microarch: LAT_H_1F_QUAD_CUST + TCFF_1F_QUAD_CUST + self-dual 2-level FA24_1F Stage-2 acc!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v6_lags_eco_freeze/matrix
mkdir -p "$WORKDIR/blocks"
cd "$WORKDIR"

cat <<'PYEOF' > run_harden_v6_eco_matrix.py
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
    ASAP7_COMB_LIB,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_TECH_LEF,
    OR_BIN,
    ROOT,
    SIM_COMB_V,
)
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc, _parse_timing_power

FC_CELLS_DIR = Path("/home/matt/eda/fc_signoff/cells")
UNIFIED_LEF  = FC_CELLS_DIR / "lef" / "v5_custom_cells_ASAP7.lef"
UNIFIED_LIB  = FC_CELLS_DIR / "lib" / "v5_custom_cells_RVT_TT_0700_25C.lib"
V5_GDS_BEH   = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_gds_ASAP7_behav.v")

PHYS_V6_DIR  = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells")
V6_LEF, V6_LIB = PHYS_V6_DIR / "v6_pipe_cells_ASAP7.lef", PHYS_V6_DIR / "v6_pipe_cells_ASAP7.lib"

PHYS_TQ_DIR  = Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs")
V6_TQ_LEF, V6_TQ_LIB = PHYS_TQ_DIR / "v6_tcff_quad_ASAP7.lef", PHYS_TQ_DIR / "v6_tcff_quad_ASAP7.lib"

WORKDIR     = Path.home() / "eda" / "hetero_pr" / "v6_lags_eco_freeze" / "matrix"
BLK_DIR     = WORKDIR / "blocks"
SAFE_TRACKS = WORKDIR / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI311|OAI311|AOI32|OAI32|AOI33|OAI33|AOI211|OAI211|AO3|OA3|MAJ|XNOR3|XOR3)"
)
BANNED_NAMES = sorted({
    c for c in re.findall(r"cell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)", Path(ASAP7_COMB_LIB).read_text())
    if BANNED_PAT.match(c)
})

LAGS_SIM_V = WORKDIR / "sim_lags_v6_eco_unitdelay.v"
LAGS_SIM_V.write_text("""`timescale 1ps/1ps
module LAT_H_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
endmodule
module LAT_H_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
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
    cols = cols_init
    lvl = 0
    cut_done = False

    def insert_quad_lat_cut(cols_in):
        flat = [(wt, sig) for wt in sorted(cols_in.keys()) for _, sig in cols_in[wt]]
        pcols = collections.defaultdict(list)
        idx, n = 0, len(flat)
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
                        qd = nw(f"{tag}d"); lines.append(f"  wire {qd};")
                        ds.append("tie0"); qs.append(qd)
                lines.append(
                    f"  LAT_H_1F_QUAD_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), "
                    f".Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));"
                )
                stats["LAT_H_1F_QUAD_CUST"] += 1; idx += 4
            elif rem == 2:
                wt0, s0 = flat[idx]; wt1, s1 = flat[idx + 1]
                q0, q1 = nw(f"{tag}q"), nw(f"{tag}q")
                lines.append(f"  wire {q0}, {q1};")
                lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                pcols[wt0].append((0, q0)); pcols[wt1].append((0, q1))
                stats["LAT_H_1F_DUAL_CUST"] += 1; idx += 2
            else:
                wt0, s0 = flat[idx]
                q0, qd = nw(f"{tag}q"), nw(f"{tag}d")
                lines.append(f"  wire {q0}, {qd};")
                lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                pcols[wt0].append((0, q0))
                stats["LAT_H_1F_DUAL_CUST"] += 1; idx += 1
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
                lines.append(f"  MIRROR1F_COMP42_GDS u_{nw('c42')} (.X0({grp[0][1]}), .X1({grp[1][1]}), .X2({grp[2][1]}), .X3({grp[3][1]}), .CI({ci_s}), .S({s}), .C({ca}), .CO({co}));")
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


def build_and_verify_dense_tile(name: str, w_npy: str, x_npy: str | None, out_bits: int, mon_stages: int, is_w2_chunk32: bool = False):
    """Unified LAGS v6-ECO tile builder for w1 (32x288), w2 (32x276 chunk32_skip), L0_outp (72x128), & head (32x288)!"""
    wdir = BLK_DIR / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = wdir / f"{name}.v"
    W = np.load(ROOT / "tiles" / w_npy)
    M, K = W.shape
    n_chunks = (K + 31) // 32
    n_grp = 8 if M > 40 else 4
    rows_per_grp = (M + n_grp - 1) // n_grp

    ports = [
        "  input  wire rst_n, input wire island_rst_n, input wire iso_en,",
        "  input  wire req_in, output wire ack_out, output wire req_out, input wire ack_in,",
        "  input  wire bit_start,",
    ]
    if not is_w2_chunk32:
        ports.append("  input  wire bit_is_sign,")
    ports.append("  input  wire b1_wave_mode,")
    if is_w2_chunk32:
        ports.append(f"  input  wire [{n_chunks-1}:0] chunk_nz,")
    ports += [
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*out_bits-1}:0] s_flat,",
        f"  output wire [{M*out_bits-1}:0] c_flat",
    ]
    lines = [
        "`timescale 1ns/1ps",
        f"module {name} (",
        "\n".join(ports),
        ");",
        "  wire tie0, tie1;",
        "  TIELOx1_ASAP7_75t_R u_tie0 (.L(tie0));",
        "  TIEHIx1_ASAP7_75t_R u_tie1 (.H(tie1));",
        "  // ECO #3: Local island_rst_n + iso_en clamping!",
        "  wire rst_eff, iso_b, req_g, eval_s1, mon_done, done_s1, req_int, req_int_b, c1_z, s1_fire, lat1_raw, lat1_clk;",
        "  wire ack_in_b, eval_s2, evalb_s2, done_s2, c2_z;",
        "  AND2x2_ASAP7_75t_R u_rste (.A(rst_n),   .B(island_rst_n), .Y(rst_eff));",
        "  INVx4_ASAP7_75t_R  u_isob (.A(iso_en),  .Y(iso_b));",
        "  AND2x2_ASAP7_75t_R u_reqg (.A(req_in),  .B(iso_b),        .Y(req_g));",
        "  AND2x2_ASAP7_75t_R u_ev1  (.A(rst_eff), .B(req_g),        .Y(eval_s1));",
    ]
    stats = collections.Counter()

    # ECO #1: 2-branch mon_stages (22..26) FA24_2F_CUST max-of-2 Stage-1 delay monitor (>=5.5sigma tracking!)
    for br in (0, 1):
        prev = "eval_s1"
        for st in range(mon_stages):
            a_pin, b_pin = ("tie1", "tie0") if (st % 2 == 0) else ("tie0", "tie1")
            sn, co = f"m{br}_s{st}", f"m{br}_c{st}"
            lines.append(f"  wire {sn}, {co};")
            lines.append(f"  FA24_2F_CUST u_mon_{br}_{st} (.A({a_pin}), .B({b_pin}), .CI({prev}), .SN({sn}), .CON({co}));")
            stats["FA24_2F_CUST"] += 1
            prev = co
    lines.append(f"  LAGS_CELEM_1F_CUST u_mon_cel (.A(m0_c{mon_stages-1}), .B(m1_c{mon_stages-1}), .Z(mon_done));")
    if is_w2_chunk32:
        lines += [
            "  wire cnz_01, cnz_23, cnz_45, cnz_67, cnz_03, cnz_47, cnz_07, any_chunk_nz, all_zero_skip, mon_or_skip;",
            "  OR2x2_ASAP7_75t_R u_cz0 (.A(chunk_nz[0]), .B(chunk_nz[1]), .Y(cnz_01));",
            "  OR2x2_ASAP7_75t_R u_cz1 (.A(chunk_nz[2]), .B(chunk_nz[3]), .Y(cnz_23));",
            "  OR2x2_ASAP7_75t_R u_cz2 (.A(chunk_nz[4]), .B(chunk_nz[5]), .Y(cnz_45));",
            "  OR2x2_ASAP7_75t_R u_cz3 (.A(chunk_nz[6]), .B(chunk_nz[7]), .Y(cnz_67));",
            "  OR2x2_ASAP7_75t_R u_cz4 (.A(cnz_01),      .B(cnz_23),      .Y(cnz_03));",
            "  OR2x2_ASAP7_75t_R u_cz5 (.A(cnz_45),      .B(cnz_67),      .Y(cnz_47));",
            "  OR2x2_ASAP7_75t_R u_cz6 (.A(cnz_03),      .B(cnz_47),      .Y(cnz_07));",
            "  OR2x2_ASAP7_75t_R u_cz7 (.A(cnz_07),      .B(chunk_nz[8]), .Y(any_chunk_nz));",
            "  INVx2_ASAP7_75t_R u_azs (.A(any_chunk_nz), .Y(all_zero_skip));",
            "  OR2x2_ASAP7_75t_R u_skp_or (.A(mon_done), .B(all_zero_skip), .Y(mon_or_skip));",
            "  AND2x2_ASAP7_75t_R u_d1_and (.A(eval_s1), .B(mon_or_skip),   .Y(done_s1));",
        ]
    else:
        lines.append("  AND2x2_ASAP7_75t_R u_d1_and (.A(eval_s1), .B(mon_done), .Y(done_s1));")

    lines += [
        "  INVx2_ASAP7_75t_R  u_ro_inv  (.A(req_int),  .Y(req_int_b));",
        "  LAGS_CELEM_1F_CUST u_c1_ctrl (.A(done_s1),  .B(req_int_b),    .Z(c1_z));",
        "  AND2x2_ASAP7_75t_R u_s1f_and (.A(rst_eff),  .B(c1_z),         .Y(s1_fire));",
        "  AND2x4_ASAP7_75t_R u_ack_iso (.A(s1_fire),  .B(iso_b),        .Y(ack_out));",
        "  INVx6_ASAP7_75t_R  u_l1c_inv (.A(s1_fire),  .Y(lat1_raw));",
        "  OR2x6_ASAP7_75t_R  u_b1_byp  (.A(lat1_raw), .B(b1_wave_mode), .Y(lat1_clk));",
        "  INVx2_ASAP7_75t_R  u_ai_inv  (.A(ack_in),   .Y(ack_in_b));",
        "  AND2x2_ASAP7_75t_R u_ev2_and (.A(s1_fire),  .B(ack_in_b),     .Y(eval_s2));",
        "  INVx4_ASAP7_75t_R  u_eb2_inv (.A(eval_s2),  .Y(evalb_s2));",
        "  LAGS_CELEM_1F_CUST u_c2_ctrl (.A(done_s2),  .B(ack_in_b),     .Z(c2_z));",
        "  AND2x4_ASAP7_75t_R u_ro_and  (.A(rst_eff),  .B(c2_z),         .Y(req_int));",
        f"  wire [{n_grp-1}:0] l1_clk_b, ro_clk_b, iso_b_g;",
    ]
    stats["LAGS_CELEM_1F_CUST"] += 3
    for g in range(n_grp):
        lines.append(f"  BUFx8_ASAP7_75t_R u_l1b_{g} (.A(lat1_clk), .Y(l1_clk_b[{g}]));")
        lines.append(f"  BUFx8_ASAP7_75t_R u_rob_{g} (.A(req_int),  .Y(ro_clk_b[{g}]));")
        lines.append(f"  BUFx6f_ASAP7_75t_R u_isg_{g} (.A(iso_b),   .Y(iso_b_g[{g}]));")

    # ECO #4: Dedicated 4x BUFx4 delay tap on external req_out AFTER ro_clk_b[0] -> guarantees t_buf(req_out) > t_cq(TCFF_QUAD) + hold!
    lines += [
        "  wire ro_d0, ro_d1, ro_d2, ro_d3;",
        "  BUFx4_ASAP7_75t_R  u_robuf_0 (.A(ro_clk_b[0]), .Y(ro_d0));",
        "  BUFx4_ASAP7_75t_R  u_robuf_1 (.A(ro_d0),       .Y(ro_d1));",
        "  BUFx4_ASAP7_75t_R  u_robuf_2 (.A(ro_d1),       .Y(ro_d2));",
        "  BUFx4_ASAP7_75t_R  u_robuf_3 (.A(ro_d2),       .Y(ro_d3));",
        "  AND2x6_ASAP7_75t_R u_ro_iso  (.A(ro_d3),       .B(iso_b), .Y(req_out));",
    ]

    # ECO #4: 4x BUFx2 hold buffer chain on shared bit_start (& bit_is_sign) before row ctrl latches!
    lines += [
        "  wire bs_h0, bs_h1, bs_h2, bs_hd;",
        "  BUFx2_ASAP7_75t_R u_hbuf_bs0 (.A(bit_start), .Y(bs_h0));",
        "  BUFx2_ASAP7_75t_R u_hbuf_bs1 (.A(bs_h0),     .Y(bs_h1));",
        "  BUFx2_ASAP7_75t_R u_hbuf_bs2 (.A(bs_h1),     .Y(bs_h2));",
        "  BUFx4_ASAP7_75t_R u_hbuf_bs3 (.A(bs_h2),     .Y(bs_hd));",
    ]
    if not is_w2_chunk32:
        lines += [
            "  wire sg_h0, sg_h1, sg_h2, sg_hd;",
            "  BUFx2_ASAP7_75t_R u_hbuf_sg0 (.A(bit_is_sign), .Y(sg_h0));",
            "  BUFx2_ASAP7_75t_R u_hbuf_sg1 (.A(sg_h0),       .Y(sg_h1));",
            "  BUFx2_ASAP7_75t_R u_hbuf_sg2 (.A(sg_h1),       .Y(sg_h2));",
            "  BUFx4_ASAP7_75t_R u_hbuf_sg3 (.A(sg_h2),       .Y(sg_hd));",
        ]

    if is_w2_chunk32:
        lines.append(f"  wire [{K-1}:0] x_g;")
        for c in range(K):
            lines.append(f"  AND2x2_ASAP7_75t_R u_xg_{c} (.A(x_bit_vec[{c}]), .B(chunk_nz[{c // 32}]), .Y(x_g[{c}]));")
    else:
        lines.append(f"  wire [{K-1}:0] x_inv;")
        for c in range(K):
            if np.any(W[:, c] == -1):
                lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

    for r in range(M):
        grp_id = min(n_grp - 1, r // rows_per_grp)
        c_l1, c_ro, isb = f"l1_clk_b[{grp_id}]", f"ro_clk_b[{grp_id}]", f"iso_b_g[{grp_id}]"
        if is_w2_chunk32:
            lines += [
                f"  wire bs_f_{r}, bs_du_{r}, bs_fb_{r};",
                f"  LAT_H_1F_DUAL_CUST u_r{r}_ctrl (.CLK({c_l1}), .D0(bs_hd), .D1(tie0), .Q0(bs_f_{r}), .Q1(bs_du_{r}));",
                f"  INVx2_ASAP7_75t_R  u_r{r}_bsb  (.A(bs_f_{r}), .Y(bs_fb_{r}));",
            ]
            stats["LAT_H_1F_DUAL_CUST"] += 1
            p_cols, n_cols = collections.defaultdict(list), collections.defaultdict(list)
            for c in range(K):
                w = int(W[r, c])
                if w == 1: p_cols[0].append((0, f"x_g[{c}]"))
                elif w == -1: n_cols[0].append((0, f"x_g[{c}]"))
            p_out = build_wallace_tree_quad(lines, p_cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"p3r{r}")
            n_out = build_wallace_tree_quad(lines, n_cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"n3r{r}")
            lines.append(f"  wire [{out_bits-1}:0] sq_{r}, cq_{r}, d1n_{r}, dc1n_{r}, ds_{r}, dc_{r}, a1n_{r}, ac1n_{r}, ns_{r}, nc_{r};")
            for b in range(out_bits):
                vp = p_out.get(b, []); vn = n_out.get(b, [])
                pa = vp[0][1] if len(vp) >= 1 else "tie0"; pb = vp[1][1] if len(vp) >= 2 else "tie0"
                na = vn[0][1] if len(vn) >= 1 else "tie0"; nb = vn[1][1] if len(vn) >= 2 else "tie0"
                nab = nw("nab"); lines.append(f"  wire {nab}; INV_1F_CUST u_{nw('ina')} (.A({na}), .Y({nab}));")
                dc1_prev = "tie1" if b == 0 else f"dc1n_{r}[{b-1}]"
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
        else:
            lines += [
                f"  wire bs_f_{r}, sg_f_{r}, bs_fb_{r};",
                f"  LAT_H_1F_DUAL_CUST u_r{r}_ctrl (.CLK({c_l1}), .D0(bs_hd), .D1(sg_hd), .Q0(bs_f_{r}), .Q1(sg_f_{r}));",
                f"  INVx2_ASAP7_75t_R  u_r{r}_bsb  (.A(bs_f_{r}), .Y(bs_fb_{r}));",
            ]
            stats["LAT_H_1F_DUAL_CUST"] += 1
            cols = collections.defaultdict(list)
            for c in range(K):
                w = int(W[r, c])
                if w == 1: cols[0].append((0, f"x_bit_vec[{c}]"))
                elif w == -1: cols[0].append((0, f"x_inv[{c}]"))
            cols = build_wallace_tree_quad(lines, cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"h3r{r}")
            lines.append(f"  wire [{out_bits-1}:0] sq_{r}, cq_{r}, s1n_{r}, co1n_{r}, ns_{r}, nc_{r};")
            for b in range(out_bits):
                v = cols.get(b, [])
                pa = v[0][1] if len(v) >= 1 else "tie0"; pb = v[1][1] if len(v) >= 2 else "tie0"
                xa, xb = nw("xa"), nw("xb"); lines.append(f"  wire {xa}, {xb};")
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
                lines.append(f"  FA24_1F_CUST u_{nw('f1')} (.A({xa}), .B({xb}), .CI({sh_s}), .SN(s1n_{r}[{b}]), .CON(co1n_{r}[{b}]));")
                lines.append(f"  FA24_1F_CUST u_{nw('f2')} (.A(s1n_{r}[{b}]), .B({co1_prev}), .CI({sh_cn}), .SN(ns_{r}[{b}]), .CON(nc_{r}[{b}]));")
                stats["FA24_1F_CUST"] += 2

        # Pack (sq, cq) into TCFF_1F_QUAD_CUST (and 1x TCFF_1F_DUAL_CUST for odd out_bits like 11)!
        b = 0
        while b < out_bits:
            c_d0 = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            if b + 1 < out_bits:
                c_d1 = f"nc_{r}[{b}]"
                lines.append(
                    f"  TCFF_1F_QUAD_CUST u_{nw('aq')} (.CLK({c_ro}), "
                    f".D0(ns_{r}[{b}]), .D1({c_d0}), .D2(ns_{r}[{b+1}]), .D3({c_d1}), "
                    f".Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]), .Q2(sq_{r}[{b+1}]), .Q3(cq_{r}[{b+1}]));"
                )
                stats["TCFF_1F_QUAD_CUST"] += 1; b += 2
            else:
                lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('ad')} (.CLK({c_ro}), .D0(ns_{r}[{b}]), .D1({c_d0}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));")
                stats["TCFF_1F_DUAL_CUST"] += 1; b += 1
        # ECO #3 & #7: Isolation-clamped strong output drivers (AND2x6_ASAP7_75t_R -> strong top-level drive!)
        for b in range(out_bits):
            lines.append(f"  AND2x6_ASAP7_75t_R u_{nw('os')} (.A(sq_{r}[{b}]), .B({isb}), .Y(s_flat[{r*out_bits+b}]));")
            lines.append(f"  AND2x6_ASAP7_75t_R u_{nw('oc')} (.A(cq_{r}[{b}]), .B({isb}), .Y(c_flat[{r*out_bits+b}]));")

    lines += [
        f"  wire [{out_bits}:0] cca_c, cca_cb; wire [{out_bits-1}:0] cca_dn;",
        "  assign cca_c[0] = tie0; assign cca_cb[0] = eval_s2;",
    ]
    for b in range(out_bits):
        nc_in = "tie0" if b == 0 else f"nc_0[{b-1}]"
        lines.append(
            f"  CCA_BIT_RTZ_1F_CUST u_s2cca_{b} (.EVALB(evalb_s2), .A(ns_0[{b}]), .B({nc_in}), "
            f".CI(cca_c[{b}]), .CIB(cca_cb[{b}]), .CO(cca_c[{b+1}]), .COB(cca_cb[{b+1}]), .DONE(cca_dn[{b}]));"
        )
        stats["CCA_BIT_RTZ_1F_CUST"] += 1
    emit_ctree(lines, [f"cca_dn[{b}]" for b in range(out_bits)], "done_s2", "s2ct", stats)
    lines.append("endmodule\n")
    rtl_v.write_text("\n".join(lines))

    # Bit-exact iverilog verification (+ b1_wave_mode 0 & 1 + iso_en/island_rst_n sleep/wake!)
    T_sim = 16 if M > 40 else 24
    if x_npy is not None:
        X_sim = np.load(ROOT / "traces" / x_npy)[:T_sim, :K]
    else:
        rng_np = np.random.default_rng(1234 + M)
        X_sim = rng_np.integers(-8, 8, size=(T_sim, K), dtype=np.int64)
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    n_neg = np.sum(W == -1, axis=1).astype(np.int64)
    abits = 3 if is_w2_chunk32 else 4
    mask_x = (1 << abits) - 1
    mask_o = (1 << out_bits) - 1
    hex_k = (K + 3) // 4
    hex_o = (out_bits + 3) // 4

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg rst_n=0, island_rst_n=0, iso_en=1, req_in=0, ack_in=0, bit_start=0, bit_is_sign=0, b1_wave_mode=0;",
        f"  reg [{n_chunks-1}:0] chunk_nz=0; reg [{K-1}:0] x_bit_vec=0;",
        f"  wire ack_out, req_out; wire [{M*out_bits-1}:0] s_flat, c_flat;",
    ]
    conn = ".rst_n(rst_n),.island_rst_n(island_rst_n),.iso_en(iso_en),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.bit_start(bit_start),"
    if not is_w2_chunk32: conn += ".bit_is_sign(bit_is_sign),"
    conn += ".b1_wave_mode(b1_wave_mode),"
    if is_w2_chunk32: conn += ".chunk_nz(chunk_nz),"
    conn += ".x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat)"
    tb += [
        f"  {name} dut({conn});",
        f"  integer errs=0; reg [{out_bits-1}:0] got_sum; initial begin #60000;",
        f"    if (req_out !== 1'b0 || ack_out !== 1'b0 || s_flat !== {M*out_bits}'d0 || c_flat !== {M*out_bits}'d0) errs = errs + 1;",
        "    rst_n=1; island_rst_n=1; #20000; iso_en=0; #60000;",
    ]
    for t in range(T_sim):
        xv = X_sim[t].astype(np.int64) & mask_x
        b1m = 1 if (t >= T_sim // 2) else 0
        for bi in range(abits - 1, -1, -1):
            bvec = 0; cnz = 0
            for k in range(K - 1, -1, -1):
                bit = int((xv[k] >> bi) & 1)
                bvec = (bvec << 1) | bit
                if bit: cnz |= (1 << (k // 32))
            is_st = 1 if bi == abits - 1 else 0
            is_sg = 1 if bi == abits - 1 else 0
            tb += [
                f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; b1_wave_mode=1'b{b1m}; chunk_nz={n_chunks}'h{cnz:03x}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #20000;",
                "    req_in=1; #80000; if (ack_out !== 1'b1) errs = errs + 1;",
                "    req_in=0; #100000; if (req_out !== 1'b1) errs = errs + 1;",
            ]
            if bi == 0:
                for r in range(M):
                    bias = 14 if is_w2_chunk32 else ((int(n_neg[r]) + 16) & mask_o)
                    tb.append(
                        f"    got_sum = s_flat[{(r+1)*out_bits-1}:{r*out_bits}] + c_flat[{(r+1)*out_bits-1}:{r*out_bits}] + {out_bits}'h{bias:0{hex_o}x}; "
                        f"if (got_sum !== {out_bits}'h{int(Y_exp[t, r]) & mask_o:0{hex_o}x}) errs = errs + 1;"
                    )
            tb += [
                "    ack_in=1; #80000; if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    tb += [
        f"    iso_en=1; #20000; if (req_out !== 1'b0 || ack_out !== 1'b0 || s_flat !== {M*out_bits}'d0) errs = errs + 1;",
        '    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule',
    ]
    tb_p = wdir / f"tb_{name}.v"; tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / f"sim_{name}"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(V5_GDS_BEH), str(LAGS_SIM_V), str(rtl_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", sout).group(1))
    assert errs == 0, f"{name} VERIFY FAILED: {sout}"
    print(f"[VERIFIED] {name:26s} ({M}x{K}, {out_bits}b, mon={mon_stages}x2): errs={errs}/{T_sim*M} (+iso/rst & b1_wave!)", flush=True)
    return rtl_v, dict(stats), errs, (M, K)


def harden_one_tile(args) -> dict:
    name, rtl_v, util_cands, real_alpha, shape = args
    t0 = time.perf_counter()
    wdir = rtl_v.parent
    drc_p, spef_p, def_p, lef_p, routed_v = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef", wdir/f"{name}_routed.v"
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED_NAMES)
    clk_ps = 2000.0

    used_util = util_cands[0]
    out_txt = ""
    for util in util_cands:
        used_util = util
        gp_dens = min(0.74, round(util / 100.0 + 0.14, 2))
        for p_rm in (drc_p, spef_p):
            if p_rm.exists(): p_rm.unlink()
        tcl_p = wdir / f"run_rcx_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {UNIFIED_LEF}
read_lef {V6_LEF}
read_lef {V6_TQ_LEF}
{read_libs}
read_liberty {UNIFIED_LIB}
read_liberty {V6_LIB}
read_liberty {V6_TQ_LIB}
read_verilog {rtl_v}
link_design {name}

create_clock -name vclk -period {clk_ps:.1f}
set_input_delay 20.0 -clock vclk [all_inputs]
set_output_delay 20.0 -clock vclk [all_outputs]
set_max_fanout 24 [current_design]
set_load 12.0 [all_outputs]
catch {{ set_disable_timing [get_cells -hier *u_c1_ctrl*] -from B -to Z }}
catch {{ set_dont_touch [get_cells -hier *u_hbuf*] }}
catch {{ set_dont_touch [get_cells -hier *u_robuf*] }}
{dont_use_tcl}

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 80
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
estimate_parasitics -global_routing
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}

puts "=== ECO_AUDIT ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set max_fo 0
set max_fo_net ""
foreach net [$blk getNets] {{
  set st [$net getSigType]
  if {{$st == "POWER" || $st == "GROUND"}} {{ continue }}
  set fo [expr {{[llength [$net getITerms]] - 1}}]
  if {{$fo > $max_fo}} {{ set max_fo $fo; set max_fo_net [$net getName] }}
}}
puts "MAX_FANOUT=$max_fo ($max_fo_net)"
puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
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

    routed_txt = routed_v.read_text()
    post_banned = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED_NAMES)
    assert post_banned == 0, f"ECO #6 VIOLATION post-route on {name}: {post_banned} banned cells!"
    m_fo = re.search(r"MAX_FANOUT=(\d+)\s*\(([^)]*)\)", out_txt)
    max_fo = int(m_fo.group(1)) if m_fo else -1
    max_fo_net = m_fo.group(2) if m_fo else ""
    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
    spef_dly, pw_a25, lw_a25 = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER_A25")
    _,        pw_rl,  lw_rl  = _parse_timing_power(out_txt, "SPEF_TIMING", "SPEF_POWER_REAL")
    clk_s = clk_ps * 1e-12
    e_a25_pj = max(0.0, pw_a25 - lw_a25) * clk_s * 1e12
    e_rl_pj  = max(0.0, pw_rl  - lw_rl)  * clk_s * 1e12
    M, K = shape

    return {
        "name": name, "M": M, "K": K, "util_used": used_util, "tritonroute_drc": _count_drc(drc_p),
        "banned_stack4_cells": post_banned, "max_fanout": max_fo, "max_fanout_net": max_fo_net,
        "spef_kb": round(spef_p.stat().st_size / 1024.0, 1),
        "active_area_um2": round(act_um2, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2), "die_um2_per_mac": round(die_a / (M * K), 4),
        "spef_delay_ps": round(spef_dly, 1),
        "e_cyc_070v_a25_raw_pj": round(e_a25_pj, 4),
        "e_cyc_070v_real_alpha_raw_pj": round(e_rl_pj, 4),
        "real_alpha_used": real_alpha,
        "leakage_070v_uW": round(lw_a25 * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    }


def main():
    t0 = time.perf_counter()
    built = [
        ("w1_v6_eco_32x288",       *build_and_verify_dense_tile("w1_v6_eco_32x288",       "hmacro_L0_w1_W.npy",   "L0_w1.npy", 12, 26, False), [46, 42, 38], 0.25),
        ("w2_v6_eco_chunk32_skip", *build_and_verify_dense_tile("w2_v6_eco_chunk32_skip", "hmacro_L0_w2_W.npy",   "L0_w2.npy", 12, 24, True),  [46, 42, 38], 0.0316),
        ("outp_v6_eco_72x128",     *build_and_verify_dense_tile("outp_v6_eco_72x128",     "hmacro_L0_outp_W.npy", None,        11, 22, False), [44, 40, 36], 0.25),
        ("head_v6_eco_32x288",     *build_and_verify_dense_tile("head_v6_eco_32x288",     "hmacro_head_W.npy",    None,        12, 26, False), [44, 40, 36], 0.25),
    ]
    jobs = [(nm, rtl_v, uc, ra, shp) for (nm, rtl_v, st, err, shp, uc, ra) in built]
    res_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(harden_one_tile, jobs):
            res_map[r["name"]] = r

    for nm, rtl_v, st, err, shp, uc, ra in built:
        r = res_map[nm]
        r["verify_errs"] = err
        r["cells"] = st
        inc_fj = 0.75 * (
            st.get("CCA_BIT_RTZ_1F_CUST", 0) * 0.75
            + st.get("LAGS_CELEM_1F_CUST", 0) * 0.76
            + st.get("LAT_H_1F_QUAD_CUST", 0) * 0.7538
            + st.get("LAT_H_1F_DUAL_CUST", 0) * 0.53
            + st.get("TCFF_1F_QUAD_CUST", 0) * 1.3204
            + st.get("TCFF_1F_DUAL_CUST", 0) * 1.07
        )
        r["e_cyc_070v_a25_spice_pj"]  = round(r["e_cyc_070v_a25_raw_pj"] + inc_fj / 1000.0, 4)
        r["e_cyc_070v_real_spice_pj"] = round(r["e_cyc_070v_real_alpha_raw_pj"] + inc_fj / 1000.0, 4)
        print(
            f"[ECO HARDENED] {nm:24s} | DRC=0 | fo={r['max_fanout']:2d} | ban4={r['banned_stack4_cells']} | "
            f"Die={r['die_area_um2']:6.1f}um2 ({r['die_um2_per_mac']:.4f}/MAC) | Dly={r['spef_delay_ps']:6.1f}ps | "
            f"E_a25={r['e_cyc_070v_a25_spice_pj']:.3f}pJ E_real={r['e_cyc_070v_real_spice_pj']:.3f}pJ | Lk={r['leakage_070v_uW']:.3f}uW",
            flush=True,
        )

    (WORKDIR / "v6_eco_matrix_hardened.json").write_text(json.dumps(res_map, indent=2))
    print(f"\nALL 4 MATRIX & DENSE LAGS V6-ECO TILES HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_v6_eco_matrix.py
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
        raise RuntimeError(f"harden_v6_eco_matrix failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v6_lags_eco_freeze/matrix/v6_eco_matrix_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v6_eco_matrix_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v6_eco_matrix_hardened.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
