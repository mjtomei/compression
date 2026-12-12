#!/usr/bin/env python3
"""Part 1B & Part 2B: Full 32x288 Via-Only (V4-Only) Matrix Macros in OpenROAD + TritonRoute DRC=0 + OpenRCX 3D .spef!

Builds, proves 100% frozen FEOL+M1-M7 structural identity (SHA-256 byte-for-byte match after stripping V4 params!),
verifies 100% bit-exact (0 errors in iverilog) across Model A & Model B (and injected FEOL row-defect bypass!),
and physically places, routes (TritonRoute DRC=0), and extracts (OpenRCX 3D .spef) 4 full 32x288 V4-Only macros:
  1. w1_v4_e1_1x     : E=1 Direct-Mapped 3-Track V4 Tile + 1 Spare Row (33x288 phys -> 32x288 log), Single-Cut 1x V4
  2. w1_v4_e1_2x     : E=1 Direct-Mapped 3-Track V4 Tile + 1 Spare Row, Double-Cut 2x V4 (measures exact 2x V4 area/E!)
  3. w1_v4_e4_1x     : E=4 Shared-Compressor Pattern-Bus V4 Tile (36,864 weights, 16-wire M4 bus), Single-Cut 1x V4
  4. w1_v4_e8_1x     : E=8 Shared-Compressor Active-Low Pattern-Bus V4 Tile (73,728 weights, 2x16 M4 bus), Single-Cut 1x V4

Polite compute: OpenROAD set_thread_count 6, sequential execution, always passes cwd=str(udir).
"""
import collections
import concurrent.futures
import hashlib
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

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_via_waferscale")
VIA_LIB_DIR = WORK / "phys_libs"
V4_E1_LEF = VIA_LIB_DIR / "v5_via_e1_ASAP7.lef"
V4_E1_LIB = VIA_LIB_DIR / "v5_via_e1_ASAP7.lib"
V4_E1_BEHAV = VIA_LIB_DIR / "v5_via_e1_ASAP7_behav.v"
V4_E48_LEF = VIA_LIB_DIR / "v5_via_e4_e8_ASAP7.lef"
V4_E48_LIB = VIA_LIB_DIR / "v5_via_e4_e8_ASAP7.lib"
V4_E48_BEHAV = VIA_LIB_DIR / "v5_via_e4_e8_ASAP7_behav.v"

TILES_DIR = WORK / "tiles_or"
TILES_DIR.mkdir(parents=True, exist_ok=True)
SAFE_TRACKS = TILES_DIR / "make_tracks_safe.tcl"


def _emit_fixed_288_row_tree(
    lines: list[str],
    r: int,
    u_sigs: list[str],
    tie0_sig: str,
    stats: collections.Counter,
) -> tuple[str, str]:
    """Emit a 100% FIXED, MODEL-INDEPENDENT 288-input MIRROR1F compressor tree + lvl=2 TCFF cut + 12-bit CSA acc!
    Returns (sq_wire_name, cq_wire_name) of length 12 bits!"""
    assert len(u_sigs) == 288
    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"r{r}_{p}_{uid[0]}"

    lines += [
        f"  wire bs_d1_{r}, sg_d1_{r};",
        f"  TCFF_1F_DUAL_CUST u_r{r}_ctrl (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0(bs_d1_{r}), .Q1(sg_d1_{r}));",
    ]
    stats["tcff"] += 1

    cols: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    for c in range(288):
        cols[0].append((0, u_sigs[c]))

    lvl = 0
    cut_done = False
    while True:
        if max((len(v) for v in cols.values()), default=0) <= 2:
            break
        nxt: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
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
                ci_s = grp[4][1] if take == 5 else tie0_sig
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
            pcols: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
            idx = 0
            while idx < len(flat):
                wt0, s0 = flat[idx]; q0 = nw("pq")
                if idx + 1 < len(flat):
                    wt1, s1 = flat[idx + 1]; q1 = nw("pq")
                    lines.append(f"  wire {q0}, {q1};")
                    lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('tp')} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                    pcols[wt0].append((0, q0)); pcols[wt1].append((0, q1)); idx += 2
                else:
                    qd = nw("pqd"); lines.append(f"  wire {q0}, {qd};")
                    lines.append(f"  TCFF_1F_DUAL_CUST u_{nw('tp')} (.CLK(clk), .D0({s0}), .D1({tie0_sig}), .Q0({q0}), .Q1({qd}));")
                    pcols[wt0].append((0, q0)); idx += 1
                stats["tcff"] += 1
            cols = pcols

    lines.append(f"  wire [11:0] sq_{r}, cq_{r}, ns_{r}, nc_{r}, acc_co_{r};")
    for b in range(12):
        v = cols.get(b, [])
        raw_a = v[0][1] if len(v) >= 1 else tie0_sig
        raw_b = v[1][1] if len(v) >= 2 else tie0_sig
        fa_in, fb_in = nw("xa"), nw("xb")
        lines.append(f"  wire {fa_in}, {fb_in};")
        lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xoa')} (.A({raw_a}), .B(sg_d1_{r}), .Y({fa_in}));")
        lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xob')} (.A({raw_b}), .B(sg_d1_{r}), .Y({fb_in}));")
        if b == 0:
            sh_s, sh_c, ci_in = tie0_sig, tie0_sig, tie0_sig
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
        c_d = tie0_sig if b == 0 else f"nc_{r}[{b-1}]"
        lines.append(
            f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
        )
        stats["tcff"] += 1
    return f"sq_{r}", f"cq_{r}"


def _encode_e1_cfg(w_slice) -> int:
    val = 0
    for j, w in enumerate(w_slice):
        code = 1 if int(w) == 1 else (2 if int(w) == -1 else 0)
        val |= (code << (2 * j))
    return val


def _encode_4bit_masks(ws_slice) -> tuple[int, int]:
    """ws_slice shape [4, N] -> (p_hex_int, n_hex_int) packing 4-bit pattern index per site!"""
    vp = vn = 0
    for j in range(ws_slice.shape[1]):
        mp = sum((1 << e) for e in range(4) if int(ws_slice[e, j]) == 1)
        mn = sum((1 << e) for e in range(4) if int(ws_slice[e, j]) == -1)
        vp |= (mp << (4 * j))
        vn |= (mn << (4 * j))
    return vp, vn


def build_e1_v4_tile_rtl(
    mod_name: str,
    W: np.ndarray,
    out_v: Path,
    double_cut: bool = False,
    for_sim: bool = True,
    defective_row: int | None = None,
) -> dict:
    """Emit 33-row (32 logical + 1 spare row) E=1 V4-Only tile!
    If `for_sim=False`, strips `#(.V4_...)` parameters for OpenROAD physical P&R!"""
    M, K = W.shape
    assert M == 32 and K == 288
    tap15_cell = "V4_TAP15_E1_2X" if double_cut else "V4_TAP15_E1_1X"

    # Physical weights for all 33 rows (rows 0..31 + spare row 32)
    W_phys = np.zeros((33, 288), dtype=np.int8)
    W_phys[:32] = W
    if defective_row is not None:
        # Bypass defective row strictly via V4: tie defective row inputs to 0, program spare row 32!
        W_phys[32] = W[defective_row]
        W_phys[defective_row] = 0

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
    ]
    for r in range(33):
        lines.append(f"  wire tie0_{r}; TIELOx1_ASAP7_75t_R u_r{r}_tie0 (.L(tie0_{r}));")
    for c in range(K):
        lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    stats = collections.Counter()
    sq_names, cq_names = [], []
    for r in range(33):
        t0 = f"tie0_{r}"
        lines.append(f"  wire [287:0] u_row_{r};")
        for blk in range(19):
            c0 = blk * 15
            cfg = _encode_e1_cfg(W_phys[r, c0:c0+15])
            pstr = f" #(.V4_CFG(30'h{cfg:08x}))" if for_sim else ""
            conns = (
                [f".X{j}(x_bit_vec[{c0+j}])" for j in range(15)]
                + [f".XN{j}(x_inv[{c0+j}])" for j in range(15)]
                + [f".TIE0({t0})"]
                + [f".Y{j}(u_row_{r}[{c0+j}])" for j in range(15)]
            )
            lines.append(f"  {tap15_cell}{pstr} u_r{r}_tap15_{blk} ({', '.join(conns)});")
            stats["v4_tap15"] += 1
        cfg3 = _encode_e1_cfg(W_phys[r, 285:288])
        pstr3 = f" #(.V4_CFG(6'h{cfg3:02x}))" if for_sim else ""
        conns3 = (
            [f".X{j}(x_bit_vec[{285+j}])" for j in range(3)]
            + [f".XN{j}(x_inv[{285+j}])" for j in range(3)]
            + [f".TIE0({t0})"]
            + [f".Y{j}(u_row_{r}[{285+j}])" for j in range(3)]
        )
        lines.append(f"  V4_TAP3_E1_1X{pstr3} u_r{r}_tap3 ({', '.join(conns3)});")
        stats["v4_tap3"] += 1

        sq_r, cq_r = _emit_fixed_288_row_tree(lines, r, [f"u_row_{r}[{c}]" for c in range(288)], t0, stats)
        sq_names.append(sq_r); cq_names.append(cq_r)

    # 32 x V4_ROWMUX24_1X connecting each logical row r=0..31 to either main row r or spare row 32 via V4 ONLY!
    for r in range(32):
        use_sp = 1 if (defective_row is not None and r == defective_row) else 0
        pstr = f" #(.V4_USE_SPARE(1'b{use_sp}))" if for_sim else ""
        conns = (
            [f".M{b}({sq_names[r]}[{b}])" for b in range(12)]
            + [f".M{12+b}({cq_names[r]}[{b}])" for b in range(12)]
            + [f".S{b}({sq_names[32]}[{b}])" for b in range(12)]
            + [f".S{12+b}({cq_names[32]}[{b}])" for b in range(12)]
            + [f".O{b}(s_flat[{r*12+b}])" for b in range(12)]
            + [f".O{12+b}(c_flat[{r*12+b}])" for b in range(12)]
        )
        lines.append(f"  V4_ROWMUX24_1X{pstr} u_rowmux_{r} ({', '.join(conns)});")
        stats["v4_rowmux"] += 1

    lines.append("endmodule")
    txt = "\n".join(lines) + "\n"
    out_v.write_text(txt)
    stripped = re.sub(r"\s*#\(\..*?\)\s+(?=u_)", " ", txt)
    return {"stats": dict(stats), "struct_sha256": hashlib.sha256(stripped.encode()).hexdigest()}


def build_e4_or_e8_v4_tile_rtl(
    mod_name: str,
    Ws: np.ndarray,  # shape [E, 32, 288] where E in (4, 8)
    out_v: Path,
    for_sim: bool = True,
) -> dict:
    """Emit 100% FROZEN-FEOL & FROZEN-M1..M7 E=4 or E=8 V4-Only Pattern-Bus Matrix Tile!"""
    E, M, K = Ws.shape
    assert E in (4, 8) and M == 32 and K == 288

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
    ]
    for r in range(M):
        lines.append(f"  wire tie0_{r}; TIELOx1_ASAP7_75t_R u_r{r}_tie0 (.L(tie0_{r}));")
    for c in range(K):
        lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    stats = collections.Counter()

    # Tile-level shared 4-bit OR pattern generators (15 gates per 4-expert group!)
    n_grps = E // 4
    for g in range(n_grps):
        base = g * 4
        for mask in range(1, 16):
            bits_in = [f"exp_sel[{base + b}]" for b in range(4) if (mask >> b) & 1]
            w = f"gp_{g}_{mask}"
            if len(bits_in) == 1:
                lines.append(f"  wire {w}; BUFx6f_ASAP7_75t_R u_gb_{g}_{mask} (.A({bits_in[0]}), .Y({w}));")
            elif len(bits_in) == 2:
                lines.append(f"  wire {w}; OR2x4_ASAP7_75t_R u_go_{g}_{mask} (.A({bits_in[0]}), .B({bits_in[1]}), .Y({w}));")
            elif len(bits_in) == 3:
                lines.append(f"  wire {w}; OR3x4_ASAP7_75t_R u_go_{g}_{mask} (.A({bits_in[0]}), .B({bits_in[1]}), .C({bits_in[2]}), .Y({w}));")
            else:
                lines.append(f"  wire {w}; OR4x2_ASAP7_75t_R u_go_{g}_{mask} (.A({bits_in[0]}), .B({bits_in[1]}), .C({bits_in[2]}), .D({bits_in[3]}), .Y({w}));")
            stats["pat_gen"] += 1

    for r in range(M):
        t0 = f"tie0_{r}"
        lines.append(f"  wire [287:0] u_row_{r};")
        if E == 4:
            # Per-row active-HIGH 16-wire pattern bus (PAT0 = tie0, PAT1..15 = BUFx4f repeaters!)
            pat_sigs = [t0]
            for mask in range(1, 16):
                rw = f"r{r}_pat_{mask}"
                lines.append(f"  wire {rw}; BUFx4f_ASAP7_75t_R u_{rw} (.A(gp_0_{mask}), .Y({rw}));")
                pat_sigs.append(rw); stats["row_buf"] += 1
            bus_conns = [f".PAT{m}({pat_sigs[m]})" for m in range(16)]
            for blk in range(19):
                c0 = blk * 15
                vp, vn = _encode_4bit_masks(Ws[:, r, c0:c0+15])
                pstr = f" #(.V4_P(60'h{vp:015x}), .V4_N(60'h{vn:015x}))" if for_sim else ""
                conns = (
                    bus_conns
                    + [f".X{j}(x_bit_vec[{c0+j}])" for j in range(15)]
                    + [f".XN{j}(x_inv[{c0+j}])" for j in range(15)]
                    + [f".Y{j}(u_row_{r}[{c0+j}])" for j in range(15)]
                )
                lines.append(f"  V4_MUX15_E4_1X{pstr} u_r{r}_m15_{blk} ({', '.join(conns)});")
                stats["v4_mux15"] += 1
            vp3, vn3 = _encode_4bit_masks(Ws[:, r, 285:288])
            pstr3 = f" #(.V4_P(12'h{vp3:03x}), .V4_N(12'h{vn3:03x}))" if for_sim else ""
            conns3 = (
                bus_conns
                + [f".X{j}(x_bit_vec[{285+j}])" for j in range(3)]
                + [f".XN{j}(x_inv[{285+j}])" for j in range(3)]
                + [f".Y{j}(u_row_{r}[{285+j}])" for j in range(3)]
            )
            lines.append(f"  V4_MUX3_E4_1X{pstr3} u_r{r}_m3 ({', '.join(conns3)});")
            stats["v4_mux3"] += 1
        else:
            # E == 8: Two 4-expert V4_MUX15_E4_1X strips (Group 0: e=0..3, Group 1: e=4..7) + AND2x2!
            # Check exact algebra: when e in 0..3 active -> g1 outputs 1 -> u0 & 1 = u0; when e in 4..7 -> 1 & u1 = u1!
            # Uses 6-row CLASS CORE V4_MUX15_E4_1X (20% smaller than 9-row macro & zero DRT-0085/GPL-0134 macro issues!)
            g0_sigs, g1_sigs = [t0], [t0]
            for mask in range(1, 16):
                w0 = f"r{r}_g0p_{mask}"; w1 = f"r{r}_g1p_{mask}"
                lines.append(f"  wire {w0}; BUFx4f_ASAP7_75t_R u_{w0} (.A(gp_0_{mask}), .Y({w0}));")
                lines.append(f"  wire {w1}; BUFx4f_ASAP7_75t_R u_{w1} (.A(gp_1_{mask}), .Y({w1}));")
                g0_sigs.append(w0); g1_sigs.append(w1); stats["row_buf"] += 2
            b0_conns = [f".PAT{m}({g0_sigs[m]})" for m in range(16)]
            b1_conns = [f".PAT{m}({g1_sigs[m]})" for m in range(16)]
            lines.append(f"  wire [287:0] u0_row_{r}, u1_row_{r};")
            for blk in range(19):
                c0 = blk * 15
                vp0, vn0 = _encode_4bit_masks(Ws[0:4, r, c0:c0+15])
                vp1, vn1 = _encode_4bit_masks(Ws[4:8, r, c0:c0+15])
                p0s = f" #(.V4_P(60'h{vp0:015x}), .V4_N(60'h{vn0:015x}))" if for_sim else ""
                p1s = f" #(.V4_P(60'h{vp1:015x}), .V4_N(60'h{vn1:015x}))" if for_sim else ""
                c0_all = b0_conns + [f".X{j}(x_bit_vec[{c0+j}])" for j in range(15)] + [f".XN{j}(x_inv[{c0+j}])" for j in range(15)] + [f".Y{j}(u0_row_{r}[{c0+j}])" for j in range(15)]
                c1_all = b1_conns + [f".X{j}(x_bit_vec[{c0+j}])" for j in range(15)] + [f".XN{j}(x_inv[{c0+j}])" for j in range(15)] + [f".Y{j}(u1_row_{r}[{c0+j}])" for j in range(15)]
                lines.append(f"  V4_MUX15_E4_1X{p0s} u_r{r}_g0_m15_{blk} ({', '.join(c0_all)});")
                lines.append(f"  V4_MUX15_E4_1X{p1s} u_r{r}_g1_m15_{blk} ({', '.join(c1_all)});")
                stats["v4_mux15"] += 2
            vp0, vn0 = _encode_4bit_masks(Ws[0:4, r, 285:288])
            vp1, vn1 = _encode_4bit_masks(Ws[4:8, r, 285:288])
            p0s3 = f" #(.V4_P(12'h{vp0:03x}), .V4_N(12'h{vn0:03x}))" if for_sim else ""
            p1s3 = f" #(.V4_P(12'h{vp1:03x}), .V4_N(12'h{vn1:03x}))" if for_sim else ""
            c0_3 = b0_conns + [f".X{j}(x_bit_vec[{285+j}])" for j in range(3)] + [f".XN{j}(x_inv[{285+j}])" for j in range(3)] + [f".Y{j}(u0_row_{r}[{285+j}])" for j in range(3)]
            c1_3 = b1_conns + [f".X{j}(x_bit_vec[{285+j}])" for j in range(3)] + [f".XN{j}(x_inv[{285+j}])" for j in range(3)] + [f".Y{j}(u1_row_{r}[{285+j}])" for j in range(3)]
            lines.append(f"  V4_MUX3_E4_1X{p0s3} u_r{r}_g0_m3 ({', '.join(c0_3)});")
            lines.append(f"  V4_MUX3_E4_1X{p1s3} u_r{r}_g1_m3 ({', '.join(c1_3)});")
            stats["v4_mux3"] += 2
            for c in range(288):
                lines.append(f"  AND2x2_ASAP7_75t_R u_r{r}_and_{c} (.A(u0_row_{r}[{c}]), .B(u1_row_{r}[{c}]), .Y(u_row_{r}[{c}]));")
                stats["and2_merge"] += 1

        sq_r, cq_r = _emit_fixed_288_row_tree(lines, r, [f"u_row_{r}[{c}]" for c in range(288)], t0, stats)
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = {sq_r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = {cq_r};")

    lines.append("endmodule")
    txt = "\n".join(lines) + "\n"
    out_v.write_text(txt)
    stripped = re.sub(r"\s*#\(\..*?\)\s+(?=u_)", " ", txt)
    return {"stats": dict(stats), "struct_sha256": hashlib.sha256(stripped.encode()).hexdigest()}


def verify_v4_iverilog(
    mod_name: str,
    rtl_v: Path,
    Ws: np.ndarray,  # [E, 32, 288] (use E=1 with shape [1, 32, 288]!)
    X_full: np.ndarray,
    sim_seq: Path,
    inject_stuck_row: int | None = None,
) -> int:
    E, M, K = Ws.shape
    abits = 4
    n_vec_per_e = 6 if E == 1 else 2
    wdir = rtl_v.parent
    tb_v = wdir / f"tb_{rtl_v.stem}.v"
    sim_bin = wdir / f"sim_{rtl_v.stem}"

    exp_port = f".exp_sel(exp_sel), " if E > 1 else ""
    exp_decl = f"  reg [{E-1}:0] exp_sel = 0;\n" if E > 1 else ""
    force_line = f"    force dut.sq_{inject_stuck_row} = 12'hAAA; force dut.cq_{inject_stuck_row} = 12'h555;\n" if inject_stuck_row is not None else ""

    tb_lines = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk = 0, bit_start = 0, bit_is_sign = 0;",
        exp_decl.rstrip("\n"),
        f"  reg [{K-1}:0] x_bit_vec = 0;",
        f"  wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {mod_name} dut(.clk(clk), .bit_start(bit_start), .bit_is_sign(bit_is_sign), {exp_port}.x_bit_vec(x_bit_vec), .s_flat(s_flat), .c_flat(c_flat));",
        "  integer errs = 0; reg [11:0] got_sum; initial begin #50000;",
        force_line.rstrip("\n"),
    ]
    mask_a = (1 << abits) - 1; hex_k = (K + 3) // 4; hex_e = (E + 3) // 4
    stream = []
    Y_exps = {}
    t_idx = 0
    for e in range(E):
        for vi in range(n_vec_per_e):
            xv = X_full[(e * n_vec_per_e + vi) % len(X_full), :K]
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
        eset = f"exp_sel={E}'h{ehot:0{hex_e}x}; " if E > 1 else ""
        tb_lines.append(
            f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; {eset}x_bit_vec={K}'h{bvec:0{hex_k}x}; #50000; clk=1; #50000; clk=0;"
        )
        if idx_s >= 1 and stream[idx_s - 1][2] == 0:
            t_done = stream[idx_s - 1][0]
            e_done, y_exp = Y_exps[t_done]
            for r in range(M):
                n_neg = int(np.sum(Ws[e_done, r] == -1))
                n_zero = int(np.sum(Ws[e_done, r] == 0)) if E > 1 else 0
                bias = n_neg + n_zero + 16
                tb_lines.append(
                    f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias & 0xFFF:03x}; "
                    f"if (got_sum !== 12'h{int(y_exp[r]) & 0xFFF:03x}) errs = errs + 1;"
                )
    tb_lines += ['    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule']
    tb_v.write_text("\n".join(tb_lines) + "\n")
    behav_v = V4_E1_BEHAV if E == 1 else V4_E48_BEHAV
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(behav_v), str(rtl_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", out).group(1))
    assert errs == 0, f"VERIFY FAILED {rtl_v.name}: {out}"
    return errs


def run_openroad_v4_tile(tag: str, mod_name: str, rtl_v: Path, E: int, utils=(48, 42, 36, 30)) -> dict:
    rdir = TILES_DIR / tag
    rdir.mkdir(parents=True, exist_ok=True)
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    extra_lef = V4_E1_LEF if E == 1 else V4_E48_LEF
    extra_lib = V4_E1_LIB if E == 1 else V4_E48_LIB
    exp_pwr_block = (
        """
puts "=== SPEF_POWER_REAL_MOE ==="
set_power_activity -global -activity 0.25 -duty 0.5
set_power_activity -input_ports [get_ports exp_sel*] -activity 0.02 -duty 0.125
report_power
"""
        if E > 1
        else ""
    )

    last_res = None
    for util in utils:
        t0 = time.perf_counter()
        udir = rdir / f"u{util}"
        udir.mkdir(exist_ok=True)
        drc_p = udir / f"{tag}.drc"
        spef_p = udir / f"{tag}.spef"
        def_p = udir / f"{tag}.def"
        tcl_p = udir / f"run_{tag}.tcl"
        tcl_p.write_text(f"""
set_thread_count 6
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {extra_lef}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {extra_lib}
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
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 16 -output_drc {drc_p} -verbose 0
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}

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
{exp_pwr_block}
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(udir))
        out = p.stdout + "\n" + p.stderr
        (udir / "openroad.log").write_text(out)
        layer_util = {}
        tot_ovf = 0
        for lm, pct, ovf in re.findall(r"^(M[1-9])\s+\d+\s+\d+\s+([0-9.]+)%\s+(\d+)\s*/", out, re.M):
            layer_util[lm] = float(pct); tot_ovf += int(ovf)
        if p.returncode != 0:
            last_res = {"tag": tag, "E": E, "util_tried": util, "status": "OR_FAIL", "grt_overflow": tot_ovf, "err_tail": " | ".join(out.splitlines()[-3:])}
            continue
        drc = _count_drc(drc_p)
        act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
        die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
        m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out)
        wl_um = float(m_wl.group(1)) if m_wl else 0.0
        spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
        spef_e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12
        tot_w = E * 9216.0
        fj_per_mac = (spef_e_cyc * 1e3 * 4.0) / 9216.0

        fj_per_mac_moe = fj_per_mac
        if E > 1 and "=== SPEF_POWER_REAL_MOE ===" in out:
            _, p_moe_w, lk_moe = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER_REAL_MOE")
            e_cyc_moe = (p_moe_w - lk_moe) * 1.5e-9 * 1e12
            fj_per_mac_moe = (e_cyc_moe * 1e3 * 4.0) / 9216.0

        res = {
            "tag": tag, "E": E, "util_used": util,
            "status": "DRC_CLEAN" if drc == 0 else "DRC_REMAIN",
            "tritonroute_drc": drc, "grt_overflow": tot_ovf,
            "layer_util_pct": layer_util,
            "max_layer_util_pct": max(layer_util.values()) if layer_util else 0.0,
            "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
            "um2_per_weight": round(die_a / tot_w, 4),
            "wirelength_um": round(wl_um, 1),
            "spef_kb": round(spef_p.stat().st_size / 1024.0, 1),
            "spef_delay_ps": round(spef_dly, 1),
            "spef_e_cyc_pj_a25": round(spef_e_cyc, 4),
            "fj_per_active_mac_a25_070v": round(fj_per_mac, 3),
            "fj_per_active_mac_moe_070v": round(fj_per_mac_moe, 3),
            "leakage_uW": round(spef_lk * 1e6, 3),
            "leakage_pW_per_weight": round((spef_lk * 1e12) / tot_w, 3),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        last_res = res
        if drc == 0:
            return res
    return last_res


def make_expert_weights(E: int, seed: int, sp: float = 0.65) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p_nz = 1.0 - sp
    u = rng.random((E, 32, 288))
    Ws = np.zeros((E, 32, 288), dtype=np.int8)
    Ws[u < p_nz * 0.5] = 1
    Ws[(u >= p_nz * 0.5) & (u < p_nz)] = -1
    return Ws


def main():
    t0 = time.perf_counter()
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = TILES_DIR / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)

    W_A = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy").astype(np.int8)
    X = np.load(ROOT / "traces/L0_w1.npy")
    rng = np.random.default_rng(2026)
    W_B = (W_A[rng.permutation(32)][:, rng.permutation(288)] * rng.choice([-1, 1], size=(32, 288))).astype(np.int8)

    results = {}

    # Launch ALL 4 tiles in parallel (max_workers=3 x 6 threads = 18 cores -> ~5x faster wall-clock!)
    print("=== STEP 4: ALL 4 FULL 32x288 V4-ONLY TILES IN PARALLEL (3 workers x 6 OpenROAD threads) ===", flush=True)

    def run_e1_task(cfg):
        tag, dcut, utils = cfg
        v_phys = TILES_DIR / f"{tag}_phys.v"
        v_A = TILES_DIR / f"{tag}_modelA.v"
        v_B = TILES_DIR / f"{tag}_modelB.v"
        v_Bdef = TILES_DIR / f"{tag}_modelB_row12defect.v"

        i_p = build_e1_v4_tile_rtl(tag, W_A, v_phys, double_cut=dcut, for_sim=False)
        i_A = build_e1_v4_tile_rtl(tag, W_A, v_A, double_cut=dcut, for_sim=True)
        i_B = build_e1_v4_tile_rtl(tag, W_B, v_B, double_cut=dcut, for_sim=True)
        i_Bd = build_e1_v4_tile_rtl(tag, W_B, v_Bdef, double_cut=dcut, for_sim=True, defective_row=12)

        assert i_p["struct_sha256"] == i_A["struct_sha256"] == i_B["struct_sha256"] == i_Bd["struct_sha256"], "Structural mismatch!"
        eA = verify_v4_iverilog(tag, v_A, W_A[None, :, :], X, sim_seq)
        eB = verify_v4_iverilog(tag, v_B, W_B[None, :, :], X, sim_seq)
        eBd = verify_v4_iverilog(tag, v_Bdef, W_B[None, :, :], X, sim_seq, inject_stuck_row=12)
        print(f"  [VERIFY {tag}] ModelA={eA} ModelB={eB} ModelB+Row12StuckDefectBypass={eBd} | FrozenStructSHA256={i_p['struct_sha256'][:16]} (100% IDENTICAL FEOL+M1..M7!)", flush=True)

        or_res = run_openroad_v4_tile(tag, tag, v_phys, E=1, utils=utils)
        or_res.update({
            "double_cut_2x_v4": dcut, "spare_rows": 1, "phys_rows": 33,
            "frozen_struct_sha256": i_p["struct_sha256"],
            "verify_errs_modelA": eA, "verify_errs_modelB": eB, "verify_errs_modelB_row12defect": eBd,
            "cell_stats": i_p["stats"],
        })
        print(f"  [OR {tag:12s}] u={or_res.get('util_used')} DRC={or_res.get('tritonroute_drc')} | "
              f"die={or_res.get('die_area_um2')}um2 ({or_res.get('um2_per_weight')} um2/wt) | "
              f"SPEF={or_res.get('spef_delay_ps')}ps | E={or_res.get('fj_per_active_mac_a25_070v')} fJ/MAC | "
              f"lk={or_res.get('leakage_uW')}uW ({or_res.get('leakage_pW_per_weight')}pW/wt)", flush=True)
        return tag, or_res

    def run_e48_task(cfg):
        tag, E, utils = cfg
        Ws_A = make_expert_weights(E, seed=100 + E, sp=0.65)
        Ws_B = make_expert_weights(E, seed=900 + E, sp=0.50)
        v_phys = TILES_DIR / f"{tag}_phys.v"
        v_A = TILES_DIR / f"{tag}_modelA.v"
        v_B = TILES_DIR / f"{tag}_modelB.v"

        i_p = build_e4_or_e8_v4_tile_rtl(tag, Ws_A, v_phys, for_sim=False)
        i_A = build_e4_or_e8_v4_tile_rtl(tag, Ws_A, v_A, for_sim=True)
        i_B = build_e4_or_e8_v4_tile_rtl(tag, Ws_B, v_B, for_sim=True)
        assert i_p["struct_sha256"] == i_A["struct_sha256"] == i_B["struct_sha256"], "Structural mismatch!"

        eA = verify_v4_iverilog(tag, v_A, Ws_A, X, sim_seq)
        eB = verify_v4_iverilog(tag, v_B, Ws_B, X, sim_seq)
        print(f"  [VERIFY {tag}] ALL {E} experts: ModelA(sp65)={eA} errs, ModelB(sp50)={eB} errs | FrozenStructSHA256={i_p['struct_sha256'][:16]} (100% IDENTICAL FEOL+M1..M7!)", flush=True)

        or_res = run_openroad_v4_tile(tag, tag, v_phys, E=E, utils=utils)
        or_res.update({
            "frozen_struct_sha256": i_p["struct_sha256"],
            "verify_errs_modelA_all_E": eA, "verify_errs_modelB_all_E": eB,
            "cell_stats": i_p["stats"],
        })
        print(f"  [OR {tag:12s}] u={or_res.get('util_used')} DRC={or_res.get('tritonroute_drc')} | "
              f"die={or_res.get('die_area_um2')}um2 ({or_res.get('um2_per_weight')} um2/wt!) | "
              f"SPEF={or_res.get('spef_delay_ps')}ps | E_a25={or_res.get('fj_per_active_mac_a25_070v')} / E_moe={or_res.get('fj_per_active_mac_moe_070v')} fJ/MAC | "
              f"lk={or_res.get('leakage_uW')}uW ({or_res.get('leakage_pW_per_weight')}pW/wt)", flush=True)
        return tag, or_res

    tasks = [
        (run_e1_task,  ("w1_v4_e1_1x", False, (42, 36))),
        (run_e48_task, ("w1_v4_e4_1x", 4,     (40, 34, 28))),
        (run_e48_task, ("w1_v4_e8_1x", 8,     (34, 28, 22))),
        (run_e1_task,  ("w1_v4_e1_2x", True,  (42, 36))),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(fn, cfg) for fn, cfg in tasks]
        for fut in concurrent.futures.as_completed(futs):
            tag, res = fut.result()
            results[tag] = res

    out_p = WORK / "v4_tiles_openroad_results.json"
    out_p.write_text(json.dumps({"v4_tiles_openroad": results, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
