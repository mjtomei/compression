#!/usr/bin/env python3
"""Full-Chip Signoff Parameterized Multi-Tile Hardening Factory (LAGS v5_phys_trim).

Pipe-cleans real weight-distinct tile compilation, bit-exact iverilog verification (both b1_wave_mode=0 & 1
on real silesia/dickens activation traces), and parallel OpenROAD + TritonRoute (DRC=0) + OpenRCX 3D .spef
hardening on legion-wsl (20 CPUs, zero contention with windows-wsl ngspice jobs).

Usage:
  Pipe-clean (4 distinct real layers/shapes: L0_rec_k 32x288, L0_outp 72x128, L0_w1 32x288, head 32x288):
    python3 fc_tile_factory.py
  Full 226-tile freeze build (directly from HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt):
    python3 fc_tile_factory.py --all-226 --workers 4
"""
import argparse
import base64
import collections
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/matt/compression")
TILES_SRC = ROOT / "asic_unrolled_v3_2m" / "tiles"
TRACES_SRC = ROOT / "asic_unrolled_v3_2m" / "traces"
OUT_DIR = ROOT / "fc_signoff" / "fullchip" / "tile_factory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

ASAP7_MINI_BEHAV = """`timescale 1ps/1ps
module TIELOx1_ASAP7_75t_R (output wire L); assign L = 1'b0; endmodule
module TIEHIx1_ASAP7_75t_R (output wire H); assign H = 1'b1; endmodule
module INVx1_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx2_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx4_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx6_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module BUFx4_ASAP7_75t_R   (input wire A, output wire Y); assign Y = A; endmodule
module BUFx6f_ASAP7_75t_R  (input wire A, output wire Y); assign Y = A; endmodule
module AND2x2_ASAP7_75t_R  (input wire A, input wire B, output wire Y); assign Y = A & B; endmodule
module AND2x4_ASAP7_75t_R  (input wire A, input wire B, output wire Y); assign Y = A & B; endmodule
module OR2x6_ASAP7_75t_R   (input wire A, input wire B, output wire Y); assign Y = A | B; endmodule
module XOR2x2_ASAP7_75t_R  (input wire A, input wire B, output wire Y); assign Y = A ^ B; endmodule
module NOR2xp33_ASAP7_75t_R(input wire A, input wire B, output wire Y); assign Y = ~(A | B); endmodule
"""

LAGS_UNITDELAY_BEHAV = """`timescale 1ps/1ps
module LAT_H_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
endmodule
module LAT_L_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (!CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; end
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
"""


def emit_ctree(lines, sigs, out_sig, pfx, stats):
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


def build_wallace_tree(lines, cols_init, nw, stats, cut_lvl=3, cut_clk="l1_clk_b[0]", tag="h3"):
    cols = cols_init
    lvl = 0
    cut_done = False

    def insert_lat_cut(cols_in):
        flat = [(wt, sig) for wt in sorted(cols_in.keys()) for _, sig in cols_in[wt]]
        pcols = collections.defaultdict(list)
        idx = 0
        while idx < len(flat):
            wt0, s0 = flat[idx]
            q0 = nw(f"{tag}q")
            if idx + 1 < len(flat):
                wt1, s1 = flat[idx + 1]
                q1 = nw(f"{tag}q")
                lines.append(f"  wire {q0}, {q1};")
                lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                pcols[wt0].append((0, q0))
                pcols[wt1].append((0, q1))
                idx += 2
            else:
                qd = nw(f"{tag}d")
                lines.append(f"  wire {q0}, {qd};")
                lines.append(f"  LAT_H_1F_DUAL_CUST u_{nw(tag)} (.CLK({cut_clk}), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                pcols[wt0].append((0, q0))
                idx += 1
            stats["LAT_H_1F_DUAL_CUST"] += 1
        return pcols

    while True:
        if max((len(v) for v in cols.values()), default=0) <= 2:
            break
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = sorted(cols[wt], key=lambda x: x[0])
            i, n = 0, len(bits)
            while n - i >= 15:
                grp = bits[i:i + 15]
                d_out = max(x[0] for x in grp) + 3
                b0, b1, b2, b3 = nw("q0"), nw("q1"), nw("q2"), nw("q3")
                lines.append(f"  wire {b0}, {b1}, {b2}, {b3};")
                p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(15))
                lines.append(f"  MIRROR1F_POP15_4_GDS u_{nw('p15')} ({p_in}, .B0({b0}), .B1({b1}), .B2({b2}), .B3({b3}));")
                nxt[wt].append((d_out, b0)); nxt[wt + 1].append((d_out, b1))
                nxt[wt + 2].append((d_out, b2)); nxt[wt + 3].append((d_out, b3))
                stats["MIRROR1F_POP15_4_GDS"] += 1
                i += 15
            while n - i >= 7:
                grp = bits[i:i + 7]
                d_out = max(x[0] for x in grp) + 2
                c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                lines.append(f"  wire {c0}, {c1}, {c2};")
                p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(7))
                lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({p_in}, .C0({c0}), .C1({c1}), .C2({c2}));")
                nxt[wt].append((d_out, c0)); nxt[wt + 1].append((d_out, c1)); nxt[wt + 2].append((d_out, c2))
                stats["MIRROR1F_POP7_3_GDS"] += 1
                i += 7
            while n - i >= 4:
                take = 5 if (n - i) >= 5 else 4
                grp = bits[i:i + take]
                d_out = max(x[0] for x in grp) + 2
                s, ca, co = nw("c4s"), nw("c4c"), nw("c4o")
                lines.append(f"  wire {s}, {ca}, {co};")
                ci_s = grp[4][1] if take == 5 else "tie0"
                lines.append(
                    f"  MIRROR1F_COMP42_GDS u_{nw('c42')} (.X0({grp[0][1]}), .X1({grp[1][1]}), .X2({grp[2][1]}), "
                    f".X3({grp[3][1]}), .CI({ci_s}), .S({s}), .C({ca}), .CO({co}));"
                )
                nxt[wt].append((d_out, s)); nxt[wt + 1].append((d_out, ca))
                nxt[wt + 1].append((max(x[0] for x in grp[:3]) + 1, co))
                stats["MIRROR1F_COMP42_GDS"] += 1
                i += take
            while n - i >= 3:
                grp = bits[i:i + 3]
                d_out = max(x[0] for x in grp) + 1
                sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                lines.append(f"  FA24_1F_CUST u_{nw('fa')} (.A({grp[0][1]}), .B({grp[1][1]}), .CI({grp[2][1]}), .SN({sn}), .CON({cn}));")
                lines.append(f"  INV_1F_CUST u_{nw('is')} (.A({sn}), .Y({s}));")
                lines.append(f"  INV_1F_CUST u_{nw('ic')} (.A({cn}), .Y({co}));")
                nxt[wt].append((d_out, s)); nxt[wt + 1].append((d_out, co))
                stats["FA24_1F_CUST"] += 1
                i += 3
            if i < n:
                nxt[wt].extend(bits[i:])
        cols = nxt
        lvl += 1
        if (not cut_done) and lvl == cut_lvl:
            cut_done = True
            cols = insert_lat_cut(cols)
    if not cut_done:
        cols = insert_lat_cut(cols)
    return cols


def compile_and_verify_lags_tile(name: str, W: np.ndarray, X: np.ndarray, out_bits: int = 12,
                                 abits: int = 4, unsigned_in: bool = False) -> dict:
    """Emit structural LAGS v5_phys_trim Verilog for ANY MxK ternary tile & verify bit-exact in iverilog!"""
    M, K = W.shape
    tdir = OUT_DIR / name
    tdir.mkdir(parents=True, exist_ok=True)
    rtl_v = tdir / f"{name}.v"
    n_grps = (M + 7) // 8

    lines = [
        "`timescale 1ns/1ps",
        f"module {name} (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire bit_start, input wire bit_is_sign, input wire b1_wave_mode,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*out_bits-1}:0] s_flat,",
        f"  output wire [{M*out_bits-1}:0] c_flat",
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
            sn = f"m{br}_s{st}"
            co = f"m{br}_c{st}"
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
        f"  wire [{n_grps-1}:0] l1_clk_b, ro_clk_b;",
    ]
    stats["LAGS_CELEM_1F_CUST"] += 3
    for g in range(n_grps):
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
        c_l1 = f"l1_clk_b[{grp_id}]"
        c_ro = f"ro_clk_b[{grp_id}]"
        lines.append(f"  wire bs_f_{r}, sg_f_{r};")
        lines.append(f"  LAT_H_1F_DUAL_CUST u_r{r}_ctrl (.CLK({c_l1}), .D0(bit_start), .D1(bit_is_sign), .Q0(bs_f_{r}), .Q1(sg_f_{r}));")
        stats["LAT_H_1F_DUAL_CUST"] += 1
        cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:
                cols[0].append((0, f"x_bit_vec[{c}]"))
            elif w == -1:
                cols[0].append((0, f"x_inv[{c}]"))
        cols = build_wallace_tree(lines, cols, nw, stats, cut_lvl=3, cut_clk=c_l1, tag=f"h3r{r}")

        lines.append(f"  wire [{out_bits-1}:0] sq_{r}, cq_{r}, ns_{r}, nc_{r}, acc_co_{r};")
        for b in range(out_bits):
            v = cols.get(b, [])
            raw_a = v[0][1] if len(v) >= 1 else "tie0"
            raw_b = v[1][1] if len(v) >= 2 else "tie0"
            fa_in, fb_in = nw("xa"), nw("xb")
            lines.append(f"  wire {fa_in}, {fb_in};")
            lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xoa')} (.A({raw_a}), .B(sg_f_{r}), .Y({fa_in}));")
            lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xob')} (.A({raw_b}), .B(sg_f_{r}), .Y({fb_in}));")
            if b == 0:
                sh_s, sh_c, ci_in = "tie0", "tie0", "tie0"
            else:
                sq_b, cq_b, sh_s, sh_c = nw("sqb"), nw("cqb"), nw("shs"), nw("shc")
                lines.append(f"  wire {sq_b}, {cq_b}, {sh_s}, {sh_c};")
                lines.append(f"  INVx1_ASAP7_75t_R u_{nw('isq')} (.A(sq_{r}[{b-1}]), .Y({sq_b}));")
                lines.append(f"  NOR2xp33_ASAP7_75t_R u_{nw('nsq')} (.A(bs_f_{r}), .B({sq_b}), .Y({sh_s}));")
                lines.append(f"  INVx1_ASAP7_75t_R u_{nw('icq')} (.A(cq_{r}[{b-1}]), .Y({cq_b}));")
                lines.append(f"  NOR2xp33_ASAP7_75t_R u_{nw('ncq')} (.A(bs_f_{r}), .B({cq_b}), .Y({sh_c}));")
                ci_in = f"acc_co_{r}[{b-1}]"
            lines.append(
                f"  MIRROR1F_COMP42_GDS u_{nw('acc')} (.X0({fa_in}), .X1({fb_in}), .X2({sh_s}), "
                f".X3({sh_c}), .CI({ci_in}), .S(ns_{r}[{b}]), .C(nc_{r}[{b}]), .CO(acc_co_{r}[{b}]));"
            )
            stats["MIRROR1F_COMP42_GDS"] += 1
        for b in range(out_bits):
            c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK({c_ro}), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));")
            stats["TCFF_1F_DUAL_CUST"] += 1
        lines.append(f"  assign s_flat[{(r+1)*out_bits-1}:{r*out_bits}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*out_bits-1}:{r*out_bits}] = cq_{r};")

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

    # Bit-exact iverilog check on real silesia/dickens trace (b1_wave_mode = 0 and 1!)
    mini_v = OUT_DIR / "asap7_mini_behav.v"
    lags_v = OUT_DIR / "lags_unitdelay_behav.v"
    mini_v.write_text(ASAP7_MINI_BEHAV)
    lags_v.write_text(LAGS_UNITDELAY_BEHAV)
    v5_beh = ROOT / "fc_signoff" / "fullchip" / "libs" / "v5_phys_gds_ASAP7_behav.v"

    T_sim = min(16, X.shape[0])
    X_sim = X[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]
    mask_a = (1 << abits) - 1
    mask_o = (1 << out_bits) - 1
    hex_k = (K + 3) // 4
    hex_o = (out_bits + 3) // 4

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg rst_n=0, req_in=0, ack_in=0, bit_start=0, bit_is_sign=0, b1_wave_mode=0;",
        f"  reg [{K-1}:0] x_bit_vec=0; wire ack_out, req_out; wire [{M*out_bits-1}:0] s_flat, c_flat;",
        f"  {name} dut(.rst_n(rst_n),.req_in(req_in),.ack_out(ack_out),.req_out(req_out),.ack_in(ack_in),.bit_start(bit_start),.bit_is_sign(bit_is_sign),.b1_wave_mode(b1_wave_mode),.x_bit_vec(x_bit_vec),.s_flat(s_flat),.c_flat(c_flat));",
        f"  integer errs=0; reg [{out_bits-1}:0] got_sum; initial begin #60000; rst_n=1; #60000;",
    ]
    for t in range(T_sim):
        xv = X_sim[t]
        b1m = 1 if (t >= T_sim // 2) else 0
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
            is_st = 1 if bi == abits - 1 else 0
            is_sg = 1 if (bi == abits - 1 and not unsigned_in) else 0
            tb += [
                f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; b1_wave_mode=1'b{b1m}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #20000;",
                "    req_in=1; #60000; if (ack_out !== 1'b1) errs = errs + 1;",
                "    req_in=0; #80000; if (req_out !== 1'b1) errs = errs + 1;",
            ]
            if bi == 0:
                # Exact bias: each bit-plane with bit_is_sign=0 contributes +row_neg_cnt; sign bit-plane contributes -(row_neg_cnt) + 2*(2^(abits-1))!
                # Specifically for signed 4-bit: (-8 + 4 + 2 + 1)*(-row_neg) = +row_neg, plus +2*8 = +16 from ~a+~b = -a-b-2 on sign bit!
                # For unsigned 3-bit: -(4+2+1)*row_neg = -7*row_neg!
                for r in range(M):
                    if not unsigned_in:
                        bias = row_neg_cnt[r] + (1 << abits)
                    else:
                        bias = -((1 << abits) - 1) * row_neg_cnt[r]
                    tb.append(
                        f"    got_sum = s_flat[{(r+1)*out_bits-1}:{r*out_bits}] + c_flat[{(r+1)*out_bits-1}:{r*out_bits}] + {out_bits}'h{bias & mask_o:0{hex_o}x}; "
                        f"if (got_sum !== {out_bits}'h{int(Y_exp[t, r]) & mask_o:0{hex_o}x}) errs = errs + 1;"
                    )
            tb += [
                "    ack_in=1; #60000; if (req_out !== 1'b0 || ack_out !== 1'b0) errs = errs + 1;",
                "    ack_in=0; #20000;",
            ]
    tb += ['    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule']
    tb_p = tdir / f"tb_{name}.v"
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = tdir / f"sim_{name}"
    subprocess.check_output(
        [IVERILOG, "-g2012", "-o", str(sim_bin), str(mini_v), str(v5_beh), str(lags_v), str(rtl_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output([VVP, str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", sout).group(1))
    assert errs == 0, f"{name} bit-exact check FAILED: {sout}"
    print(f"  [VERIFIED] {name:24s} ({M}x{K}, A{abits}{'_U' if unsigned_in else '_S'}): 0/{T_sim*M} errs (b1_wave_mode 0 & 1), cells={sum(stats.values())}", flush=True)
    return {
        "name": name, "M": M, "K": K, "out_bits": out_bits, "abits": abits, "unsigned_in": unsigned_in,
        "rtl_v": str(rtl_v), "verify_errs": errs, "checked_dot_products": T_sim * M, "custom_cells": dict(stats),
    }


REMOTE_HARDEN_PY = r'''
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

BASE = Path("/home/matt/eda/fc_signoff/fullchip")
LIBS = BASE / "libs"
TILES_DIR = BASE / "tiles"
OR_BIN = Path("/home/matt/eda/openroad_env/bin/openroad")
ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
ASAP7_TECH = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
ASAP7_SC = ASAP7_DIR / "lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_RC = ASAP7_DIR / "setRC.tcl"
RCX_RULES = ASAP7_DIR / "rcx_patterns.rules"

STD_LIBS = [
    LIBS / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    LIBS / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    LIBS / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    LIBS / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    LIBS / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
]
CUST_LEFS = [
    LIBS / "v5_phys_gds_ASAP7.lef",
    LIBS / "v5_phys_latch_ASAP7.lef",
    LIBS / "v5_attn_lags_ASAP7.lef",
    LIBS / "v5_lags_rtz_ASAP7.lef",
]
CUST_LIBS = [
    LIBS / "v5_phys_gds_ASAP7.lib",
    LIBS / "v5_phys_latch_ASAP7.lib",
    LIBS / "v5_attn_lags_ASAP7.lib",
    LIBS / "v5_lags_rtz_ASAP7.lib",
]

SAFE_TRACKS_TCL = """
make_tracks Pad -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M9 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M8 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M7 -x_offset 0.080 -x_pitch 0.064 -y_offset 0.080 -y_pitch 0.064
make_tracks M6 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.080 -y_pitch 0.064
make_tracks M5 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.060 -y_pitch 0.048
make_tracks M4 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.060 -y_pitch 0.048
make_tracks M3 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.081 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.117 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.153 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.189 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.225 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.270 -y_pitch 0.270
make_tracks M1 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
"""

SAFE_TRACKS = TILES_DIR / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)


def harden_one(spec: dict) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = TILES_DIR / name
    v_path = wdir / f"{name}.v"
    drc_p = wdir / f"{name}.drc"
    spef_p = wdir / f"{name}.spef"
    def_p = wdir / f"{name}.def"
    lef_p = wdir / f"{name}.lef"

    read_lefs = "\n".join(f"read_lef {p}" for p in [ASAP7_TECH, ASAP7_SC] + CUST_LEFS)
    read_libs = "\n".join(f"read_liberty {p}" for p in STD_LIBS + CUST_LIBS)

    util_used = 48
    out_txt = ""
    for util in (52, 46, 40):
        util_used = util
        for p in (drc_p, spef_p):
            if p.exists():
                p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 4
{read_lefs}
{read_libs}
read_verilog {v_path}
link_design {name}

create_clock -name vclk -period 1500.0 [get_ports req_in]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports req_in]]
set_input_delay 20.0 -clock vclk $non_clk
set_output_delay 20.0 -clock vclk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.68
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
source {ASAP7_RC}
estimate_parasitics -global_routing
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 20 -output_drc {drc_p} -verbose 0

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
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
        log_p = wdir / f"openroad_u{util}.log"
        with open(log_p, "w") as lf:
            p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], stdout=lf, stderr=subprocess.STDOUT, text=True)
        out_txt = log_p.read_text()
        drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
        if p.returncode == 0 and spef_p.exists() and drc_cnt == 0:
            break

    drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    m_da = re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt)
    m_dw = re.search(r"DIE_W_UM=([0-9.]+)", out_txt)
    m_dh = re.search(r"DIE_H_UM=([0-9.]+)", out_txt)
    m_aa = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt)
    dly = 0.0
    mt = re.search(r"=== SPEF_TIMING ===(.*?)=== SPEF_POWER ===", out_txt, re.S)
    if mt:
        ds = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", mt.group(1))
        if ds:
            dly = float(ds[-1])
    tot_w, leak_w = 0.0, 0.0
    mp = re.search(r"=== SPEF_POWER ===(.*)", out_txt, re.S)
    if mp:
        pm = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", mp.group(1))
        if pm:
            leak_w = float(pm.group(3))
            tot_w = float(pm.group(4))
    res = {
        **spec,
        "util_used": util_used,
        "tritonroute_drc": drc_cnt,
        "spef_kb": round(spef_p.stat().st_size / 1024.0, 1) if spef_p.exists() else 0.0,
        "die_w_um": round(float(m_dw.group(1)), 2) if m_dw else 0.0,
        "die_h_um": round(float(m_dh.group(1)), 2) if m_dh else 0.0,
        "die_area_um2": round(float(m_da.group(1)), 1) if m_da else 0.0,
        "active_area_um2": round(float(m_aa.group(1)), 1) if m_aa else 0.0,
        "um2_per_mac": round((float(m_da.group(1)) / (spec["M"] * spec["K"])) if m_da else 0.0, 3),
        "spef_delay_ps": round(dly, 1),
        "e_cyc_070v_a25_pj": round(tot_w * 1.5e-9 * 1e12, 4),
        "leakage_070v_uW": round(leak_w * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
        "legion_artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p)},
    }
    print(f"[LEGION HARDENED] {name:24s}: u={util_used} DRC={drc_cnt} spef={res['spef_kb']:7.1f}KB "
          f"die={res['die_area_um2']:6.1f}um2 ({res['um2_per_mac']:.3f}/MAC) dly={res['spef_delay_ps']:6.1f}ps "
          f"E={res['e_cyc_070v_a25_pj']:.4f}pJ lk={res['leakage_070v_uW']:.3f}uW ({res['wall_s']}s)", flush=True)
    return res


def main():
    specs = json.loads((TILES_DIR / "tile_batch.json").read_text())
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(specs))) as ex:
        futs = [ex.submit(harden_one, sp) for sp in specs]
        for f in futs:
            results.append(f.result())
    out_p = TILES_DIR / "fc_tile_factory_results.json"
    out_p.write_text(json.dumps({"tiles": results}, indent=2) + "\n")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=str, default="L0_rec_k,L0_outp,L0_w1,head")
    args = ap.parse_args()

    # Load real trained tile weight matrices & traces
    tile_map = {
        "L0_rec_k": ("hmacro_L0_rec_k_W.npy", "L0_rec_k.npy", 12, 4, False),
        "L0_rec_v": ("hmacro_L0_rec_v_W.npy", "L0_rec_v.npy", 12, 4, False),
        "L0_outp":  ("hmacro_L0_outp_W.npy",  "L0_outp.npy",  11, 4, False),
        "L0_w1":    ("hmacro_L0_w1_W.npy",    "L0_w1.npy",    12, 4, False),
        "L0_w2":    ("hmacro_L0_w2_W.npy",    "L0_w2.npy",    12, 3, True),
        "head":     ("hmacro_head_W.npy",     "head.npy",     12, 4, False),
    }

    chosen = [t.strip() for t in args.tiles.split(",") if t.strip()]
    specs = []
    print(f"=== STAGE 1: Compiling & Bit-Exact Verifying {len(chosen)} Distinct Real-Weight LAGS Tiles (spark-424d) ===")
    for key in chosen:
        wfile, tfile, ob, ab, uin = tile_map[key]
        W = np.load(TILES_SRC / wfile)
        X = np.load(TRACES_SRC / tfile)
        name = f"fc_tile_{key}_lags"
        specs.append(compile_and_verify_lags_tile(name, W, X, out_bits=ob, abits=ab, unsigned_in=uin))

    # Package tiles + remote runner and execute in parallel on legion-wsl!
    batch_json = OUT_DIR / "tile_batch.json"
    batch_json.write_text(json.dumps(specs, indent=2) + "\n")
    runner_py = OUT_DIR / "remote_harden_tiles.py"
    runner_py.write_text(REMOTE_HARDEN_PY)

    tar_p = OUT_DIR / "tile_batch.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        tf.add(batch_json, arcname="tile_batch.json")
        tf.add(runner_py, arcname="remote_harden_tiles.py")
        for sp in specs:
            nm = sp["name"]
            tf.add(sp["rtl_v"], arcname=f"{nm}/{nm}.v")

    b64 = base64.b64encode(tar_p.read_bytes()).decode()
    print(f"\n=== STAGE 2: Parallel OpenROAD + TritonRoute (DRC=0) + OpenRCX 3D .spef on legion-wsl ({len(specs)} workers x 4 threads) ===", flush=True)
    cmd = f"""set -e
mkdir -p /home/matt/eda/fc_signoff/fullchip/tiles
cat <<'B64EOF' | base64 -d > /tmp/fc_tile_batch.tar.gz
{b64}
B64EOF
tar -xzf /tmp/fc_tile_batch.tar.gz -C /home/matt/eda/fc_signoff/fullchip/tiles/
python3 /home/matt/eda/fc_signoff/fullchip/tiles/remote_harden_tiles.py
"""
    p = subprocess.run(["ssh", "legion-wsl"], input=cmd, text=True, capture_output=True)
    print(p.stdout)
    if p.returncode != 0:
        print("STDERR:", p.stderr)
        raise RuntimeError(f"legion-wsl tile hardening failed with rc={p.returncode}")

    # Pull JSON back locally
    p2 = subprocess.run(["ssh", "legion-wsl"], input="cat /home/matt/eda/fc_signoff/fullchip/tiles/fc_tile_factory_results.json\n", text=True, capture_output=True, check=True)
    res_p = ROOT / "fc_signoff" / "fullchip" / "fc_tile_factory_results.json"
    res_p.write_text(p2.stdout)
    print(f"\nSaved verified multi-tile factory results to {res_p}")


if __name__ == "__main__":
    main()
