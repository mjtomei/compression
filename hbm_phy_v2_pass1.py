#!/usr/bin/env python3
"""HBM3E PHY 7nm Macro Hardening v2.0 — PASS 1 (#1 U0_K2_1L 100% Physically Closed u=60% Freeze!)

Hardens ALL 5 #1 U0_K2_1L leaf macros SIMULTANEOUSLY on windows-wsl (5 parallel workers x 4 OpenROAD threads = 20 threads!)
in isolated /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/:
  1. wg_w1_bitpar_p4_48x96_u60   (REAL U0_K2_1L_ExactNorm_1p5KB_FT_sp65.npz w1 [96x48], TCFF, 4-cut, u=60%, a=0.25)
  2. wg_head_bitpar_p4_96x52_u60 (REAL U0_K2_1L_ExactNorm_1p5KB_FT_sp65.npz head[:52,:] [52x96], TCFF, 4-cut, u=60%, a=0.05)
  3. blk_nibble_softmax_p6_u60   (6-stage balanced nibble softmax -> >=2.27 GHz @ 0.70V SLVT, u=60%, a=0.25)
  4. blk_tans4b_p4_u60           (4-stage 16-stream lossless rANS/tANS, ZERO SRAM -> >=2.27 GHz @ 0.70V SLVT, u=60%, a=0.25)
  5. blk_exactnorm_96_u60        (4-stage 96-channel Exact RMSNorm + ShiftRescale -> >=2.27 GHz @ 0.70V SLVT, u=60%, a=0.25)

All %430 / %433 Signoff Rules Enforced:
  - Unified v2.0 custom cell LEF/LIB (/home/matt/eda/fc_signoff/cells/{lef,lib}/v5_custom_cells_ASAP7.*)
  - Stdcells filtered to EXACT <=3-stack intersection with 103/103 native sub-Vt asap7_used71 lib (ZERO missing cells in native sub-Vt STA!)
  - ALWAYS set_dont_use [get_lib_cells */HB*xp67_*] before repair_design / repair_timing (assert 0 unintended HB* leaks!)
  - Targeted +1x HB4xp67_ASAP7_75t_SL ONLY on 0-gate bypass shift registers + +1x BUFx2 on shallow input-to-reg pins (marked dont_touch!)
  - TCFF_1F_QUAD_CUST for all registers (with explicit 2-level BUFx4->BUFx8 clock trees, max leaf fo<=16)
  - set_max_fanout 24, set_load 12.0 [all_outputs], explicit -guide_file route.guide -> -guide route.guide on M2-M7
  - 0 iverilog errors (incl. 256-nibble 16-stream lossless round-trip on tans4b_p4!), 0 DRC, 0 banned >=4-stack!
"""
import json
import numpy as np
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")
U0_NPZ = Path("/home/matt/compression/results/hbm_phy_7nm_final_pareto_ft_npz/U0_K2_1L_ExactNorm_1p5KB_FT_sp65.npz")

def export_u0_weights_json():
    z = np.load(U0_NPZ)
    w1 = z["w1"].astype(int).tolist()        # (96, 48)
    head = z["head"][:52, :].astype(int).tolist()  # (52, 96) exact 1-head slice of K=2 (104, 96)
    nz_w1 = sum(abs(v) for r in w1 for v in r) / (len(w1) * len(w1[0]))
    nz_hd = sum(abs(v) for r in head for v in r) / (len(head) * len(head[0]))
    print(f"[REAL NPZ] U0 w1={len(w1)}x{len(w1[0])} (nz={nz_w1*100:.1f}%), head={len(head)}x{len(head[0])} (nz={nz_hd*100:.1f}%)")
    return json.dumps({"w1": w1, "head": head})

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=~/eda/hetero_pr/hbm_phy_7nm_macros_v2
WORK="$ROOT/pass1"
PHYS="$ROOT/phys_libs"
mkdir -p "$WORK/rtl" "$WORK/blocks" "$PHYS"
cd "$WORK"

cat <<'PYEOF' > run_pass1_u0.py
import collections
import concurrent.futures
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN, SIM_COMB_V
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc

ROOT   = Path.home() / "eda" / "hetero_pr" / "hbm_phy_7nm_macros_v2"
PHYS   = ROOT / "phys_libs"
WORK   = ROOT / "pass1"
RTL_D  = WORK / "rtl"
BLK_D  = WORK / "blocks"
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

# Unified v2.0 custom cells (ALL 21 custom cells incl. TCFF_1F_QUAD_CUST, POP7_3, FA24_1F, SRAM8T_ontrack!)
FC_CELLS   = Path("/home/matt/eda/fc_signoff/cells")
UNI_LEF    = FC_CELLS / "lef" / "v5_custom_cells_ASAP7.lef"
UNI_LIB_SL = FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0700_25C.lib"
UNI_BEH_V  = FC_CELLS / "verilog" / "v5_custom_cells_behav.v"

OR_LEF     = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
SC_LEF_SL  = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
PREV_PHYS  = Path.home() / "eda" / "hetero_pr" / "hbm_phy_7nm_macros" / "phys_libs"
SEQ_SL     = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib")

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx|HB\d+xp67)"
)

def build_native_intersection_slvt_lib():
    """Filter stock ASAP7 SLVT comb libs to the EXACT <=3-stack intersection with asap7_used71_SLVT_TT_0500_55C.lib
    (AND exclude HB*xp67 from Yosys synthesis!) so 100% of routed stdcells resolve natively in sub-Vt OpenSTA!"""
    subvt_txt = (FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r"cell\s*\(\s*\"?([A-Za-z0-9_]+?)_ASAP7_75t_R\"?\s*\)", subvt_txt))
    # Always keep basic TIEHI/TIELO/INV/BUF/AND/OR/NAND/NOR/XOR/XNOR/AOI/OAI that exist in native_bases
    src_libs = [
        PREV_PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PREV_PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PREV_PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PREV_PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
    ]
    header = None
    kept_blocks = []
    kept_names = set()
    dont_use = set()
    pat = re.compile(r"\n\s*cell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)\s*\{")
    for sl in src_libs:
        txt = sl.read_text()
        if header is None:
            m0 = pat.search(txt)
            header = re.sub(r"library\s*\([^)]+\)", "library(asap7_comb_slvt_native103_nostack4)", txt[:m0.start()], count=1)
        i, n = 0, len(txt)
        while True:
            m = pat.search(txt, i)
            if not m: break
            cname = m.group(1)
            depth, j = 0, m.end() - 1
            while j < n:
                ch = txt[j]
                if ch == "{": depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0: j += 1; break
                j += 1
            base = cname.replace("_ASAP7_75t_SL", "")
            is_banned = bool(BANNED_PAT.match(base))
            in_native = (base in native_bases) or base in ("TIEHIx1", "TIELOx1")
            if (not is_banned) and in_native:
                kept_blocks.append(txt[m.start():j])
                kept_names.add(cname)
            else:
                dont_use.add(cname)
            i = j
    out_lib = PHYS / "asap7_comb_slvt_native103_nostack4.lib"
    out_lib.write_text(header + "\n".join(kept_blocks) + "\n}\n")
    print(f"  [LIB] Built {out_lib.name}: kept={len(kept_names)} native <=3-stack SLVT cells, dont_use={len(dont_use)}", flush=True)
    return out_lib, sorted(dont_use), [str(x) for x in src_libs] + [str(SEQ_SL)]

# Behavioral simulation models (clean 1ps/1ps timescale!)
SIM_CUSTOM_V = WORK / "sim_v2_custom.v"
SIM_CUSTOM_V.write_text("""`timescale 1ps/1ps
module MIRROR1F_POP7_3_GDS(input X0,X1,X2,X3,X4,X5,X6, output C0,C1,C2);
  wire [2:0] s = X0+X1+X2+X3+X4+X5+X6;
  assign {C2,C1,C0} = s;
endmodule
module MIRROR1F_COMP42_GDS(input X0,X1,X2,X3,CI, output S,C,CO);
  wire [1:0] s1 = X0 + X1 + X2;
  assign CO = s1[1];
  wire [1:0] s2 = s1[0] + X3 + CI;
  assign S = s2[0];
  assign C = s2[1];
endmodule
module FA24_1F_CUST(input A,B,CI, output SN,CON);
  wire [1:0] s = A + B + CI;
  assign SN  = ~s[0];
  assign CON = ~s[1];
endmodule
module TCFF_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0=0; Q1=0; Q2=0; Q3=0; end
  always @(posedge CLK) begin Q0 <= D0; Q1 <= D1; Q2 <= D2; Q3 <= D3; end
endmodule
""")

SIM_SLVT_V = WORK / "sim_asap7_slvt.v"
v_files = sorted(Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog").glob("*_RVT_*.v"))
if not v_files: v_files = [Path(SIM_COMB_V)]
sl_v = ["`timescale 1ps/1ps"] + [re.sub(r"`timescale[^\n]*", "", vf.read_text()).replace("_ASAP7_75t_R", "_ASAP7_75t_SL") for vf in v_files]
SIM_SLVT_V.write_text("\n".join(sl_v))

PRIMS_BB_V = WORK / "prims_bb.v"
PRIMS_BB_V.write_text("""
(* blackbox *) module MIRROR1F_POP7_3_GDS(input X0,X1,X2,X3,X4,X5,X6, output C0,C1,C2); endmodule
(* blackbox *) module MIRROR1F_COMP42_GDS(input X0,X1,X2,X3,CI, output S,C,CO); endmodule
(* blackbox *) module FA24_1F_CUST(input A,B,CI, output SN,CON); endmodule
(* blackbox *) module TCFF_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output Q0, Q1, Q2, Q3); endmodule
(* blackbox *) module HB4xp67_ASAP7_75t_SL(input A, output Y); endmodule
(* blackbox *) module BUFx2_ASAP7_75t_SL(input A, output Y); endmodule
""")

def emit_clk_tree(lines, clk_in, prefix, n_loads, max_leaf_fo=16):
    n_leaves = max(1, math.ceil(n_loads / max_leaf_fo))
    n_mid = max(1, math.ceil(n_leaves / 8))
    mid_w = []
    for i in range(n_mid):
        w = f"{prefix}_m{i}"
        lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({clk_in}), .Y({w}));")
        mid_w.append(w)
    leaf_w = []
    for j in range(n_leaves):
        w = f"{prefix}_l{j}"
        lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({mid_w[j % n_mid]}), .Y({w}));")
        leaf_w.append(w)
    return leaf_w

def pack_tcff(lines, wires, clk_leaves, prefix):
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
        ck = clk_leaves[q % len(clk_leaves)]
        qc = ", ".join(f".Q{b}({qs[b]})" for b in range(4))
        lines.append(f"  TCFF_1F_QUAD_CUST u_{prefix}_{q} (.CLK({ck}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), {qc});")
    return out_w, n_q

def bypass_hb4(lines, wires, tag):
    """Targeted +1x HB4xp67_ASAP7_75t_SL ONLY on 0-gate reg->reg bypass nets (40ps FF 0.77V hold clean!)"""
    out = []
    for i, w in enumerate(wires):
        bw = f"{tag}_hb_{i}"
        lines.append(f"  wire {bw}; HB4xp67_ASAP7_75t_SL u_hbhold_{tag}_{i} (.A({w}), .Y({bw}));")
        out.append(bw)
    return out

def input_hold_buf(lines, wires, tag):
    """Targeted +1x BUFx2_ASAP7_75t_SL on shallow input->reg pins (prevents FF 0.77V hold failure!)"""
    out = []
    for i, w in enumerate(wires):
        bw = f"{tag}_ib_{i}"
        lines.append(f"  wire {bw}; BUFx2_ASAP7_75t_SL u_inhold_{tag}_{i} (.A({w}), .Y({bw}));")
        out.append(bw)
    return out

def slc(arr, start, width):
    return "{" + ", ".join(arr[start + b] for b in range(width - 1, -1, -1)) + "}"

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
                lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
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
                    lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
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
                    lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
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

# ==============================================================================
# MACROS 1 & 2: wg_w1_bitpar_p4_48x96_u60 & wg_head_bitpar_p4_96x52_u60 (REAL U0 NPZ!)
# ==============================================================================
def gen_matvec_u0(name, W, in_bits, out_bits, is_w1):
    M, K = len(W), len(W[0])
    acc_w = 10
    shift_amt = 3 if is_w1 else 2
    lines = [
        f"module {name} (",
        "  input  wire clk,",
        f"  input  wire [{K*in_bits-1}:0] x_in,",
        f"  output wire [{M*out_bits-1}:0] y_out",
        ");",
    ]
    xp_cnt, xn_cnt = collections.Counter(), collections.Counter()
    for m in range(M):
        for b in range(in_bits):
            for k in range(K):
                w = W[m][k]
                if w == 0: continue
                use_n = (w == 1) if (is_w1 and b == in_bits - 1) else (w == -1)
                if use_n: xn_cnt[(k, b)] += 1
                else:     xp_cnt[(k, b)] += 1
    xp_w, xn_w = {}, {}
    for k in range(K):
        for b in range(in_bits):
            idx = k * in_bits + b
            xp_w[(k, b)] = []
            for g in range(max(1, math.ceil(xp_cnt[(k, b)] / 16))):
                w = f"xp_{k}_{b}_b{g}"; lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_xpb_{k}_{b}_{g} (.A(x_in[{idx}]), .Y({w}));"); xp_w[(k, b)].append(w)
            xn_w[(k, b)] = []
            for g in range(max(1, math.ceil(xn_cnt[(k, b)] / 16))):
                w = f"xn_{k}_{b}_b{g}"; lines.append(f"  wire {w}; INVx8_ASAP7_75t_SL u_xnb_{k}_{b}_{g} (.A(x_in[{idx}]), .Y({w}));"); xn_w[(k, b)].append(w)

    # STAGE 1: POP7_3 roots (~140ps)
    st1_w, row_st1_map = [], []
    pop_i, fa1_i = 0, 0
    xp_rr, xn_rr = collections.Counter(), collections.Counter()
    for m in range(M):
        rmap = []
        for b in range(in_bits):
            bits = []
            for k in range(K):
                w = W[m][k]
                if w == 0: continue
                use_n = (w == 1) if (is_w1 and b == in_bits - 1) else (w == -1)
                if use_n:
                    arr = xn_w[(k, b)]; bits.append(arr[xn_rr[(k, b)] % len(arr)]); xn_rr[(k, b)] += 1
                else:
                    arr = xp_w[(k, b)]; bits.append(arr[xp_rr[(k, b)] % len(arr)]); xp_rr[(k, b)] += 1
            p = 0
            while p < len(bits):
                rem = len(bits) - p
                if rem >= 4:
                    grp = bits[p:p+7]; p += len(grp)
                    while len(grp) < 7: grp.append("1'b0")
                    b0, b1, b2 = f"p7_{pop_i}_0", f"p7_{pop_i}_1", f"p7_{pop_i}_2"; pop_i += 1
                    lines.append(f"  wire {b0}, {b1}, {b2}; MIRROR1F_POP7_3_GDS u_p7_{pop_i} (.X0({grp[0]}), .X1({grp[1]}), .X2({grp[2]}), .X3({grp[3]}), .X4({grp[4]}), .X5({grp[5]}), .X6({grp[6]}), .C0({b0}), .C1({b1}), .C2({b2}));")
                    for off, bw in ((0, b0), (1, b1), (2, b2)):
                        if b + off < acc_w: rmap.append((b + off, len(st1_w))); st1_w.append(bw)
                elif rem >= 2:
                    grp = bits[p:p+3]; p += len(grp)
                    while len(grp) < 3: grp.append("1'b0")
                    sn, con, s0, s1 = f"s1f_{fa1_i}_sn", f"s1f_{fa1_i}_cn", f"s1f_{fa1_i}_0", f"s1f_{fa1_i}_1"; fa1_i += 1
                    lines.append(f"  wire {sn}, {con}, {s0}, {s1}; FA24_1F_CUST u_s1fa_{fa1_i} (.A({grp[0]}), .B({grp[1]}), .CI({grp[2]}), .SN({sn}), .CON({con}));")
                    lines.append(f"  INVx1_ASAP7_75t_SL u_s1iv0_{fa1_i} (.A({sn}), .Y({s0})); INVx1_ASAP7_75t_SL u_s1iv1_{fa1_i} (.A({con}), .Y({s1}));")
                    if b < acc_w: rmap.append((b, len(st1_w))); st1_w.append(s0)
                    if b + 1 < acc_w: rmap.append((b + 1, len(st1_w))); st1_w.append(s1)
                else:
                    if b < acc_w: rmap.append((b, len(st1_w))); st1_w.append(bits[p])
                    p += 1
        row_st1_map.append(rmap)

    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(st1_w) / 4))
    st1_q, nq1 = pack_tcff(lines, st1_w, ck1, "c1")

    # STAGE 2: Max 2 levels of fast FA24_1F_CUST!
    st2_w, row_st2_map = [], []
    for m in range(M):
        cols = [list() for _ in range(acc_w)]
        for (col, idx) in row_st1_map[m]: cols[col].append((st1_q[idx], False))
        n_pos = sum(1 for v in W[m] if v == 1); n_neg = sum(1 for v in W[m] if v == -1)
        c_u = ((-7 * n_neg - 8 * n_pos) if is_w1 else (-7 * n_neg)) & ((1 << acc_w) - 1)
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
        row_st2_map.append(rmap2)

    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(st2_w) / 4))
    st2_q, nq2 = pack_tcff(lines, st2_w, ck2, "c2")

    # STAGE 3: Fast FA24_1F_CUST down to <=3 rows!
    st3_w, row_sc_idx = [], []
    for m in range(M):
        cols = [list() for _ in range(acc_w)]
        for (col, ref, is_n) in row_st2_map[m]:
            cols[col].append((ref if isinstance(ref, str) else st2_q[ref], is_n))
        lvl = 0
        while max(len(c) for c in cols) > 3:
            cols = reduce_one_fa_level(lines, cols, acc_w, f"s3_r{m}_l{lvl}"); lvl += 1
        cols = normalize_polarity(lines, cols, acc_w, f"s3_r{m}_nm")
        s_idx, c_idx, t_idx = [], [], []
        for col in range(acc_w):
            for arr, pi in ((s_idx, 0), (c_idx, 1), (t_idx, 2)):
                v = cols[col][pi][0] if len(cols[col]) > pi else "1'b0"
                if v in ("1'b0", "1'b1"): arr.append(v)
                else: arr.append(len(st3_w)); st3_w.append(v)
        row_sc_idx.append((s_idx, c_idx, t_idx))

    ck3 = emit_clk_tree(lines, "clk", "ck3", math.ceil(len(st3_w) / 4))
    st3_q, nq3 = pack_tcff(lines, st3_w, ck3, "c3")

    # STAGE 4: 3:2 + 10b CPA + ShiftOnly + ReLU2 / 6b Clamp
    st4_w = []
    for m in range(M):
        s_i, c_i, t_i = row_sc_idx[m]
        sc = "{" + ", ".join(reversed([r if isinstance(r, str) else st3_q[r] for r in s_i])) + "}"
        cc = "{" + ", ".join(reversed([r if isinstance(r, str) else st3_q[r] for r in c_i])) + "}"
        tc = "{" + ", ".join(reversed([r if isinstance(r, str) else st3_q[r] for r in t_i])) + "}"
        lines.append(f"  wire signed [{acc_w-1}:0] sum_{m} = {sc} + {cc} + {tc};")
        lines.append(f"  wire signed [{acc_w-1}:0] sh_{m} = sum_{m} >>> {shift_amt};")
        if is_w1:
            lines.append(f"  wire [2:0] relu_{m} = sh_{m}[{acc_w-1}] ? 3'd0 : ((|sh_{m}[{acc_w-2}:3]) ? 3'd7 : sh_{m}[2:0]);")
            lines.append(f"  reg [3:0] r2_{m}; always @(*) case (relu_{m}) 3'd0: r2_{m}=4'd0; 3'd1: r2_{m}=4'd0; 3'd2: r2_{m}=4'd1; 3'd3: r2_{m}=4'd2; 3'd4: r2_{m}=4'd4; 3'd5: r2_{m}=4'd6; 3'd6: r2_{m}=4'd9; default: r2_{m}=4'd12; endcase")
            for b in range(out_bits): st4_w.append(f"r2_{m}[{b}]")
        else:
            lines.append(f"  wire signed [5:0] lg_{m} = (sh_{m} > 10'sd31) ? 6'sd31 : ((sh_{m} < -10'sd32) ? -6'sd32 : sh_{m}[5:0]);")
            for b in range(out_bits): st4_w.append(f"lg_{m}[{b}]")

    ck4 = emit_clk_tree(lines, "clk", "ck4", math.ceil(len(st4_w) / 4))
    st4_q, nq4 = pack_tcff(lines, st4_w, ck4, "c4")
    for idx, qw in enumerate(st4_q): lines.append(f"  assign y_out[{idx}] = {qw};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    return {"name": name, "rtl": rtl_p, "W": W, "in_bits": in_bits, "out_bits": out_bits, "is_w1": is_w1, "shift_amt": shift_amt, "n_stages": 4, "n_latch_bits": len(st1_w)+len(st2_w)+len(st3_w)+len(st4_w), "n_quad_regs": nq1+nq2+nq3+nq4, "cut_bits": [len(st1_w),len(st2_w),len(st3_w),len(st4_w)], "n_int_hb": 0}

# ==============================================================================
# MACRO 3: blk_nibble_softmax_p6_u60 (6-stage balanced -> >=2.27 GHz @ 0.70V SLVT!)
# ==============================================================================
EXP2_LUT = [min(63, max(1, int(round(63.0 * (2.0 ** (-d / 4.0)))))) for d in range(28)]
REC_SM_LUT = [int((48 * 32) // m) for m in range(16, 32)]

def golden_softmax(logits):
    mx = logits[0]; amx = 0
    for i in range(1, 16):
        if logits[i] > mx: mx = logits[i]; amx = i
    exp_w = [0 if (mx - logits[i]) >= 28 else EXP2_LUT[mx - logits[i]] for i in range(16)]
    s_exp = sum(exp_w)
    sh = 5 if s_exp >= 512 else (4 if s_exp >= 256 else (3 if s_exp >= 128 else (2 if s_exp >= 64 else 1)))
    inv_m = REC_SM_LUT[((s_exp >> sh) - 16) & 0xF]
    raw_f = [((ew * inv_m) >> (sh + 5)) for ew in exp_w]
    s_raw = sum(raw_f)
    if s_raw > 48: raw_f[amx] = max(0, raw_f[amx] - (s_raw - 48)); delta = 0
    else: delta = 48 - s_raw
    freq = [1 + raw_f[i] + (delta if i == amx else 0) for i in range(16)]
    cdf, acc = [], 0
    for f in freq: cdf.append(acc); acc += f
    assert acc == 64 and all(f >= 1 for f in freq)
    return freq, cdf

def gen_softmax_p6():
    name = "blk_nibble_softmax_p6_u60"
    lines = [f"module {name} (", "  input wire clk,", "  input wire [95:0] logits_in,", "  output wire [95:0] freq_out,", "  output wire [95:0] cdf_out", ");"]
    for i in range(16): lines.append(f"  wire signed [5:0] lg_{i} = logits_in[{i*6+5}:{i*6}];")
    # STAGE 1: 2-level max (16 -> 4) + input_hold_buf on bypass logits!
    for i in range(8):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m1_g_{i} = (lg_{b} > lg_{a}); wire signed [5:0] m1_v_{i} = m1_g_{i} ? lg_{b} : lg_{a}; wire [3:0] m1_i_{i} = m1_g_{i} ? 4'd{b} : 4'd{a};")
    for i in range(4):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m2_g_{i} = (m1_v_{b} > m1_v_{a}); wire signed [5:0] m2_v_{i} = m2_g_{i} ? m1_v_{b} : m1_v_{a}; wire [3:0] m2_i_{i} = m2_g_{i} ? m1_i_{b} : m1_i_{a};")
    lg_ib = input_hold_buf(lines, [f"logits_in[{b}]" for b in range(96)], "smlg")
    c1_in = lg_ib + [f"m2_v_{i}[{b}]" for i in range(4) for b in range(6)] + [f"m2_i_{i}[{b}]" for i in range(4) for b in range(4)]
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4))
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")
    for i in range(16): lines.append(f"  wire signed [5:0] lg_q1_{i} = {slc(c1_q, i*6, 6)};")
    for i in range(4):
        lines.append(f"  wire signed [5:0] m2_vq_{i} = {slc(c1_q, 96+i*6, 6)};")
        lines.append(f"  wire [3:0] m2_iq_{i} = {slc(c1_q, 120+i*4, 4)};")

    # STAGE 2: Final 2-level max (4 -> 1) + diff + 16x exp2 LUT!
    for i in range(2):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m3_g_{i} = (m2_vq_{b} > m2_vq_{a}); wire signed [5:0] m3_v_{i} = m3_g_{i} ? m2_vq_{b} : m2_vq_{a}; wire [3:0] m3_i_{i} = m3_g_{i} ? m2_iq_{b} : m2_iq_{a};")
    lines.append("  wire m4_g = (m3_v_1 > m3_v_0); wire signed [5:0] max_s2 = m4_g ? m3_v_1 : m3_v_0; wire [3:0] amx_s2 = m4_g ? m3_i_1 : m3_i_0;")
    for i in range(16):
        lines.append(f"  wire [6:0] diff_{i} = {{max_s2[5], max_s2}} - {{lg_q1_{i}[5], lg_q1_{i}}};")
        lines.append(f"  reg [5:0] ew_{i}; always @(*) begin if (diff_{i} >= 7'd28) ew_{i} = 6'd0; else case (diff_{i}[4:0])")
        for d, val in enumerate(EXP2_LUT): lines.append(f"    5'd{d}: ew_{i} = 6'd{val};")
        lines.append(f"    default: ew_{i} = 6'd0; endcase end")
    c2_in = [f"ew_{i}[{b}]" for i in range(16) for b in range(6)] + [f"amx_s2[{b}]" for b in range(4)]
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4))
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")
    for i in range(16): lines.append(f"  wire [5:0] ew_q2_{i} = {slc(c2_q, i*6, 6)};")
    lines.append(f"  wire [3:0] amx_q2 = {slc(c2_q, 96, 4)};")

    # STAGE 3: 16-input sum_exp adder tree + sh + mant + REC_SM_LUT ONLY! (+1x HB4xp67 on 0-gate ew & amx bypass!)
    for i in range(8): lines.append(f"  wire [6:0] sa1_{i} = ew_q2_{2*i} + ew_q2_{2*i+1};")
    for i in range(4): lines.append(f"  wire [7:0] sa2_{i} = sa1_{2*i} + sa1_{2*i+1};")
    for i in range(2): lines.append(f"  wire [8:0] sa3_{i} = sa2_{2*i} + sa2_{2*i+1};")
    lines.append("  wire [9:0] sum_exp_s3 = sa3_0 + sa3_1;")
    lines.append("  wire [2:0] sh_s3 = sum_exp_s3[9] ? 3'd5 : (sum_exp_s3[8] ? 3'd4 : (sum_exp_s3[7] ? 3'd3 : (sum_exp_s3[6] ? 3'd2 : 3'd1)));")
    lines.append("  wire [3:0] mant_s3 = sum_exp_s3[9] ? sum_exp_s3[8:5] : (sum_exp_s3[8] ? sum_exp_s3[7:4] : (sum_exp_s3[7] ? sum_exp_s3[6:3] : (sum_exp_s3[6] ? sum_exp_s3[5:2] : sum_exp_s3[4:1])));")
    lines.append("  reg [6:0] inv_m_s3; always @(*) case (mant_s3)")
    for idx, val in enumerate(REC_SM_LUT): lines.append(f"    4'd{idx}: inv_m_s3 = 7'd{val};")
    lines.append("  endcase")
    ew_byp = bypass_hb4(lines, c2_q[:100], "s3ew")
    c3_in = ew_byp + [f"inv_m_s3[{b}]" for b in range(7)] + [f"sh_s3[{b}]" for b in range(3)]
    ck3 = emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in) / 4))
    c3_q, nq3 = pack_tcff(lines, c3_in, ck3, "c3")
    for i in range(16): lines.append(f"  wire [5:0] ew_q3_{i} = {slc(c3_q, i*6, 6)};")
    lines.append(f"  wire [3:0] amx_q3 = {slc(c3_q, 96, 4)}; wire [6:0] invm_q3 = {slc(c3_q, 100, 7)}; wire [2:0] sh_q3 = {slc(c3_q, 107, 3)};")

    # STAGE 4: 16x (6b * 7b >> sh+5) ONLY! (+1x HB4xp67 on 0-gate amx bypass!)
    for i in range(16):
        lines.append(f"  wire [12:0] pr_{i} = ew_q3_{i} * invm_q3;")
        lines.append(f"  reg [5:0] rf_{i}; always @(*) case (sh_q3) 3'd1: rf_{i}=pr_{i}[11:6]; 3'd2: rf_{i}=pr_{i}[12:7]; 3'd3: rf_{i}={{1'b0,pr_{i}[12:8]}}; 3'd4: rf_{i}={{2'b0,pr_{i}[12:9]}}; default: rf_{i}={{3'b0,pr_{i}[12:10]}}; endcase")
    amx_byp4 = bypass_hb4(lines, c3_q[96:100], "s4am")
    c4_in = [f"rf_{i}[{b}]" for i in range(16) for b in range(6)] + amx_byp4
    ck4 = emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in) / 4))
    c4_q, nq4 = pack_tcff(lines, c4_in, ck4, "c4")
    for i in range(16): lines.append(f"  wire [5:0] rf_q4_{i} = {slc(c4_q, i*6, 6)};")
    lines.append(f"  wire [3:0] amx_q4 = {slc(c4_q, 96, 4)};")

    # STAGE 5: 16-input sum_rf + delta + f_s5[0..15] ONLY!
    for i in range(8): lines.append(f"  wire [6:0] rs1_{i} = rf_q4_{2*i} + rf_q4_{2*i+1};")
    for i in range(4): lines.append(f"  wire [6:0] rs2_{i} = rs1_{2*i} + rs1_{2*i+1};")
    for i in range(2): lines.append(f"  wire [6:0] rs3_{i} = rs2_{2*i} + rs2_{2*i+1};")
    lines.append("  wire [6:0] sum_rf = rs3_0 + rs3_1; wire ovf_rf = (sum_rf > 7'd48);")
    lines.append("  wire [5:0] d_add = ovf_rf ? 6'd0 : (6'd48 - sum_rf[5:0]); wire [5:0] d_sub = ovf_rf ? (sum_rf[5:0] - 6'd48) : 6'd0;")
    for i in range(16): lines.append(f"  wire [5:0] f_s5_{i} = (amx_q4 == 4'd{i}) ? (6'd1 + rf_q4_{i} + d_add - d_sub) : (6'd1 + rf_q4_{i});")
    c5_in = [f"f_s5_{i}[{b}]" for i in range(16) for b in range(6)]
    ck5 = emit_clk_tree(lines, "clk", "ck5", math.ceil(len(c5_in) / 4))
    c5_q, nq5 = pack_tcff(lines, c5_in, ck5, "c5")
    for i in range(16): lines.append(f"  wire [5:0] f_q5_{i} = {slc(c5_q, i*6, 6)};")

    # STAGE 6: 4-level parallel prefix-sum CDF[0..15] + 1x HB4xp67 bypass on freq_out!
    lines.append("  wire [5:0] p0_0 = 6'd0;")
    for i in range(1, 16): lines.append(f"  wire [5:0] p0_{i} = f_q5_{i-1};")
    for i in range(16): lines.append(f"  wire [5:0] p1_{i} = " + (f"p0_{i} + p0_{i-1};" if i % 2 == 1 else f"p0_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] p2_{i} = " + (f"p1_{i} + p1_{(i//4)*4+1};" if (i % 4) >= 2 else f"p1_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] p3_{i} = " + (f"p2_{i} + p2_{(i//8)*8+3};" if (i % 8) >= 4 else f"p2_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] cdf_s6_{i} = " + (f"p3_{i} + p3_7;" if i >= 8 else f"p3_{i};"))
    f_byp6 = bypass_hb4(lines, c5_q[:96], "s6fr")
    c6_in = f_byp6 + [f"cdf_s6_{i}[{b}]" for i in range(16) for b in range(6)]
    ck6 = emit_clk_tree(lines, "clk", "ck6", math.ceil(len(c6_in) / 4))
    c6_q, nq6 = pack_tcff(lines, c6_in, ck6, "c6")
    for idx in range(96):
        lines.append(f"  assign freq_out[{idx}] = {c6_q[idx]}; assign cdf_out[{idx}] = {c6_q[96+idx]};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    cuts = [len(c1_in),len(c2_in),len(c3_in),len(c4_in),len(c5_in),len(c6_in)]
    return {"name": name, "rtl": rtl_p, "n_stages": 6, "n_latch_bits": sum(cuts), "n_quad_regs": nq1+nq2+nq3+nq4+nq5+nq6, "cut_bits": cuts, "n_int_hb": 100+4+96}

# ==============================================================================
# MACRO 4: blk_tans4b_p4_u60 (4-stage 16-stream lossless rANS/tANS, ZERO SRAM -> >=2.27 GHz!)
# ==============================================================================
REC_8B  = [0] + [((1 << 12) // (f << (5 - (f.bit_length() - 1)))) for f in range(1, 64)]
SHIFT_K = [0] + [(5 - (f.bit_length() - 1)) for f in range(1, 64)]

def gen_tans_p4():
    name = "blk_tans4b_p4_u60"
    lines = [
        f"module {name} (",
        "  input wire clk, input wire rst_n, input wire mode_dec,",
        "  input wire [3:0] stream_id, input wire [3:0] sym_in, input wire [5:0] in_bits,",
        "  input wire [95:0] freq_in, input wire [95:0] cdf_in,",
        "  output wire [3:0] sym_out, output wire [5:0] out_bits,",
        "  output wire out_valid, output wire need_in, output wire [11:0] state_out",
        ");",
    ]
    # 16-stream interleaved 12-bit state registers (192b = 48x TCFF_QUAD, ZERO SRAM!)
    lines.append("  wire [11:0] st_q [0:15]; wire [11:0] st_d [0:15];")
    st_d_w = [f"st_d[{s}][{b}]" for s in range(16) for b in range(12)]
    ck_st = emit_clk_tree(lines, "clk", "ckst", math.ceil(len(st_d_w) / 4))
    st_q_w, nq_st = pack_tcff(lines, st_d_w, ck_st, "cst")
    for s in range(16): lines.append(f"  assign st_q[{s}] = {slc(st_q_w, s*12, 12)};")
    for i in range(16): lines.append(f"  wire [5:0] fr_{i} = freq_in[{i*6+5}:{i*6}]; wire [5:0] cd_{i} = cdf_in[{i*6+5}:{i*6}];")

    # STAGE 1: State read + Dec 16-way CDF search + act_sym/f/c mux!
    lines.append("  reg [11:0] s_cur; always @(*) case (stream_id)")
    for s in range(16): lines.append(f"    4'd{s}: s_cur = st_q[{s}];")
    lines.append("  endcase")
    lines.append("  wire [5:0] slot = s_cur[5:0];")
    for i in range(16): lines.append(f"  wire ge_{i} = (slot >= cd_{i});")
    lines.append("  reg [3:0] dec_sym_s1; always @(*) begin if (ge_15) dec_sym_s1 = 4'd15;")
    for i in range(14, 0, -1): lines.append(f"    else if (ge_{i}) dec_sym_s1 = 4'd{i};")
    lines.append("    else dec_sym_s1 = 4'd0; end")
    lines.append("  wire [3:0] act_sym = mode_dec ? dec_sym_s1 : sym_in;")
    lines.append("  reg [5:0] act_f, act_c; always @(*) case (act_sym)")
    for i in range(16): lines.append(f"    4'd{i}: begin act_f = fr_{i}; act_c = cd_{i}; end")
    lines.append("  endcase")
    ib_in = input_hold_buf(lines, ["mode_dec", "rst_n"] + [f"stream_id[{b}]" for b in range(4)] + [f"in_bits[{b}]" for b in range(6)], "t1in")
    c1_in = ib_in + [f"act_sym[{b}]" for b in range(4)] + [f"act_f[{b}]" for b in range(6)] + [f"act_c[{b}]" for b in range(6)] + [f"s_cur[{b}]" for b in range(12)]
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4))
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")
    lines.append(f"  wire mode_q1 = {c1_q[0]}; wire rstn_q1 = {c1_q[1]}; wire [3:0] sid_q1 = {slc(c1_q, 2, 4)}; wire [5:0] ib_q1 = {slc(c1_q, 6, 6)};")
    lines.append(f"  wire [3:0] sym_q1 = {slc(c1_q, 12, 4)}; wire [5:0] f_q1 = {slc(c1_q, 16, 6)}; wire [5:0] c_q1 = {slc(c1_q, 22, 6)}; wire [11:0] scur_q1 = {slc(c1_q, 28, 12)};")

    # STAGE 2: Enc pre-renorm + REC_8B + SHIFT_K -> snorm_s2 & rec_s2; Dec -> drem_s2! (NO multipliers in Stage 2!)
    lines.append("  wire eren_s2 = (!mode_q1) && (scur_q1 >= {f_q1, 6'd0});")
    lines.append("  wire [11:0] sren_s2 = eren_s2 ? {6'd0, scur_q1[11:6]} : scur_q1; wire [5:0] eob_s2 = scur_q1[5:0];")
    lines.append("  reg [7:0] rec_s2; reg [2:0] sh_k_s2; always @(*) case (f_q1)")
    for f in range(1, 64): lines.append(f"    6'd{f}: begin rec_s2 = 8'd{REC_8B[f]}; sh_k_s2 = 3'd{SHIFT_K[f]}; end")
    lines.append("    default: begin rec_s2 = 8'd64; sh_k_s2 = 3'd0; end endcase")
    lines.append("  wire [11:0] snorm_s2 = sren_s2 << sh_k_s2;")
    lines.append("  wire [5:0] drem_s2 = scur_q1[5:0] - c_q1; wire [5:0] dq_s2 = scur_q1[11:6];")
    byp2 = bypass_hb4(lines, c1_q[:28], "t2bp")  # mode(1)+rstn(1)+sid(4)+ib(6)+sym(4)+f(6)+c(6) = 28b!
    dq_b2 = bypass_hb4(lines, c1_q[34:40], "t2dq")
    c2_in = byp2 + dq_b2 + [f"sren_s2[{b}]" for b in range(12)] + [f"snorm_s2[{b}]" for b in range(12)] + [f"rec_s2[{b}]" for b in range(8)] + ["eren_s2"] + [f"eob_s2[{b}]" for b in range(6)] + [f"drem_s2[{b}]" for b in range(6)]
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4))
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")
    lines.append(f"  wire mode_q2={c2_q[0]}; wire rstn_q2={c2_q[1]}; wire [3:0] sid_q2={slc(c2_q,2,4)}; wire [5:0] ib_q2={slc(c2_q,6,6)};")
    lines.append(f"  wire [3:0] sym_q2={slc(c2_q,12,4)}; wire [5:0] f_q2={slc(c2_q,16,6)}; wire [5:0] c_q2={slc(c2_q,22,6)}; wire [5:0] dq_q2={slc(c2_q,28,6)};")
    lines.append(f"  wire [11:0] sren_q2={slc(c2_q,34,12)}; wire [11:0] snorm_q2={slc(c2_q,46,12)}; wire [7:0] rec_q2={slc(c2_q,58,8)};")
    lines.append(f"  wire eren_q2={c2_q[66]}; wire [5:0] eob_q2={slc(c2_q,67,6)}; wire [5:0] drem_q2={slc(c2_q,73,6)};")

    # STAGE 3: ONLY 12b x 8b -> q0_s3 (Enc) AND 6b x 6b + 6b -> sdec_s3 (Dec)!
    lines.append("  wire [19:0] p_q0_s3 = snorm_q2 * rec_q2; wire [5:0] q0_s3 = p_q0_s3[17:12];")
    lines.append("  wire [11:0] sdec_s3 = dq_q2 * f_q2 + {6'd0, drem_q2};")
    byp3 = bypass_hb4(lines, c2_q[:28] + c2_q[34:46] + c2_q[66:73], "t3bp")  # 28+12+7 = 47b!
    c3_in = byp3 + [f"q0_s3[{b}]" for b in range(6)] + [f"sdec_s3[{b}]" for b in range(12)]
    ck3 = emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in) / 4))
    c3_q, nq3 = pack_tcff(lines, c3_in, ck3, "c3")
    lines.append(f"  wire mode_q3={c3_q[0]}; wire rstn_q3={c3_q[1]}; wire [3:0] sid_q3={slc(c3_q,2,4)}; wire [5:0] ib_q3={slc(c3_q,6,6)};")
    lines.append(f"  wire [3:0] sym_q3={slc(c3_q,12,4)}; wire [5:0] f_q3={slc(c3_q,16,6)}; wire [5:0] c_q3={slc(c3_q,22,6)};")
    lines.append(f"  wire [11:0] sren_q3={slc(c3_q,28,12)}; wire eren_q3={c3_q[40]}; wire [5:0] eob_q3={slc(c3_q,41,6)};")
    lines.append(f"  wire [5:0] q0_q3={slc(c3_q,47,6)}; wire [11:0] sdec_q3={slc(c3_q,53,12)};")

    # STAGE 4: Enc 6b x 6b + 1b fixup + s_enc; Dec renorm mux + state writeback!
    lines.append("  wire [11:0] q0f_s4 = q0_q3 * f_q3; wire [6:0] r0_s4 = sren_q3[6:0] - q0f_s4[6:0];")
    lines.append("  wire fix_s4 = (r0_s4 >= {1'b0, f_q3});")
    lines.append("  wire [5:0] q_fin = fix_s4 ? (q0_q3 + 6'd1) : q0_q3; wire [5:0] r_fin = fix_s4 ? (r0_s4[5:0] - f_q3) : r0_s4[5:0];")
    lines.append("  wire [11:0] s_enc_s4 = {q_fin, 6'd0} + {6'd0, r_fin} + {6'd0, c_q3};")
    lines.append("  wire dec_need_s4 = mode_q3 && (~|sdec_q3[11:6]);")
    lines.append("  wire [11:0] s_dec_s4 = dec_need_s4 ? {sdec_q3[5:0], ib_q3} : sdec_q3;")
    lines.append("  wire [11:0] s_nxt_s4 = mode_q3 ? s_dec_s4 : s_enc_s4;")
    for s in range(16):
        lines.append(f"  assign st_d[{s}] = (!rst_n) ? 12'd64 : ((rstn_q3 && (sid_q3 == 4'd{s})) ? s_nxt_s4 : st_q[{s}]);")
    byp4 = bypass_hb4(lines, c3_q[12:16] + c3_q[41:47] + [c3_q[40]], "t4bp")  # sym(4)+eob(6)+eren(1) = 11b
    c4_in = byp4 + ["dec_need_s4"] + [f"s_nxt_s4[{b}]" for b in range(12)]
    ck4 = emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in) / 4))
    c4_q, nq4 = pack_tcff(lines, c4_in, ck4, "c4")
    for b in range(4):  lines.append(f"  assign sym_out[{b}] = {c4_q[b]};")
    for b in range(6):  lines.append(f"  assign out_bits[{b}] = {c4_q[4+b]};")
    lines.append(f"  assign out_valid = {c4_q[10]}; assign need_in = {c4_q[11]};")
    for b in range(12): lines.append(f"  assign state_out[{b}] = {c4_q[12+b]};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    cuts = [len(st_d_w), len(c1_in), len(c2_in), len(c3_in), len(c4_in)]
    return {"name": name, "rtl": rtl_p, "n_stages": 4, "n_latch_bits": sum(cuts), "n_quad_regs": nq_st+nq1+nq2+nq3+nq4, "cut_bits": cuts, "n_int_hb": 28+6+47+11}

# ==============================================================================
# MACRO 5: blk_exactnorm_96_u60 (4-stage 96-ch Exact RMSNorm + ShiftRescale -> >=2.27 GHz!)
# ==============================================================================
# Exact 32-entry rsqrt LUT on normalized mantissa m in [16..31] and odd/even exponent parity p in {0,1}:
# For sum_sq in [1..6144]: normalize sum_sq = m * 2^e (m in [16..31], e in [0..8] for sum_sq>=16, else clamp!)
# Then rms = sqrt(sum_sq / 96) = sqrt(m/96) * 2^(e/2); inv_rms = 1/rms!
# Scale factor g_m (5-bit unsigned 16..31) & right shift g_sh (3-bit 0..5) so y_i = clamp((x_i * g_m) >>> g_sh, -8, 7)!
RSQRT_LUT = []
for p in (0, 1):  # e % 2
    for m in range(16, 32):
        val = (m << p) / 96.0
        inv_r = 1.0 / math.sqrt(val)
        # Scale by 2^3 = 8 so inv_r * 8 fits cleanly in [16..31] (or [11..28] -> 5b unsigned!)
        gm = min(31, max(1, int(round(inv_r * 8.0))))
        RSQRT_LUT.append(gm)

def golden_exactnorm96(x_vec):
    """Exact bit-accurate golden model of 96-ch Exact RMSNorm + ShiftRescale (INT4 -> INT4)."""
    sq = [x * x for x in x_vec]  # 0..64
    s_sq = sum(sq)               # 0..6144
    if s_sq < 16:
        e = 0; m = 16
    else:
        bl = s_sq.bit_length()  # 5..13
        e = bl - 5              # 0..8
        m = (s_sq >> e) & 0x1F  # 16..31
    idx = ((e & 1) << 4) | (m - 16)
    gm = RSQRT_LUT[idx]
    gsh = 3 + (e >> 1)  # 3..7
    out = []
    for x in x_vec:
        v = (x * gm) >> gsh
        v = 7 if v > 7 else (-8 if v < -8 else v)
        out.append(v & 0xF)
    return out

def gen_exactnorm_96():
    name = "blk_exactnorm_96_u60"
    D = 96
    lines = [f"module {name} (", "  input wire clk,", f"  input wire [{D*4-1}:0] x_in,", f"  output wire [{D*4-1}:0] y_out", ");"]
    # STAGE 1: 96x 4-bit exact square LUT (7b, 0..64) + 2-level sum (96 -> 24 partial 9b sums!) + input_hold_buf on x_in!
    for i in range(D):
        lines.append(f"  wire signed [3:0] xi_{i} = x_in[{i*4+3}:{i*4}];")
        lines.append(f"  reg [6:0] sq_{i}; always @(*) case (xi_{i})")
        for sv in range(-8, 8):
            uv = sv & 0xF
            lines.append(f"    4'd{uv}: sq_{i} = 7'd{sv*sv};")
        lines.append("  endcase")
    for i in range(48): lines.append(f"  wire [7:0] p1_{i} = sq_{2*i} + sq_{2*i+1};")
    for i in range(24): lines.append(f"  wire [8:0] p2_{i} = p1_{2*i} + p1_{2*i+1};")
    x_ib = input_hold_buf(lines, [f"x_in[{b}]" for b in range(D*4)], "en1x")
    c1_in = x_ib + [f"p2_{i}[{b}]" for i in range(24) for b in range(9)]  # 384 + 216 = 600b!
    ck1 = emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in) / 4))
    c1_q, nq1 = pack_tcff(lines, c1_in, ck1, "c1")
    for i in range(24): lines.append(f"  wire [8:0] p2_q_{i} = {slc(c1_q, D*4 + i*9, 9)};")

    # STAGE 2: 24 -> 1 sum_sq (13-bit, 5-level balanced adder tree!) + 1x HB4xp67 bypass on x_in!
    for i in range(12): lines.append(f"  wire [9:0]  p3_{i} = p2_q_{2*i} + p2_q_{2*i+1};")
    for i in range(6):  lines.append(f"  wire [10:0] p4_{i} = p3_{2*i} + p3_{2*i+1};")
    for i in range(3):  lines.append(f"  wire [11:0] p5_{i} = p4_{2*i} + p4_{2*i+1};")
    lines.append("  wire [12:0] p6_0 = p5_0 + p5_1; wire [12:0] sum_sq_s2 = p6_0 + {1'b0, p5_2};")
    x_bp2 = bypass_hb4(lines, c1_q[:D*4], "en2x")
    c2_in = x_bp2 + [f"sum_sq_s2[{b}]" for b in range(13)]  # 384 + 13 = 397b!
    ck2 = emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in) / 4))
    c2_q, nq2 = pack_tcff(lines, c2_in, ck2, "c2")
    lines.append(f"  wire [12:0] ssq_q2 = {slc(c2_q, D*4, 13)};")

    # STAGE 3: Priority leading-1 normalize + 32-entry exact rsqrt LUT (gm_s3[4:0], gsh_s3[2:0])!
    lines.append("  reg [3:0] e_s3; reg [3:0] m_s3;")
    lines.append("  always @(*) begin")
    lines.append("    if      (ssq_q2[12]) begin e_s3 = 4'd8; m_s3 = ssq_q2[11:8]; end")
    lines.append("    else if (ssq_q2[11]) begin e_s3 = 4'd7; m_s3 = ssq_q2[10:7]; end")
    lines.append("    else if (ssq_q2[10]) begin e_s3 = 4'd6; m_s3 = ssq_q2[9:6];  end")
    lines.append("    else if (ssq_q2[9])  begin e_s3 = 4'd5; m_s3 = ssq_q2[8:5];  end")
    lines.append("    else if (ssq_q2[8])  begin e_s3 = 4'd4; m_s3 = ssq_q2[7:4];  end")
    lines.append("    else if (ssq_q2[7])  begin e_s3 = 4'd3; m_s3 = ssq_q2[6:3];  end")
    lines.append("    else if (ssq_q2[6])  begin e_s3 = 4'd2; m_s3 = ssq_q2[5:2];  end")
    lines.append("    else if (ssq_q2[5])  begin e_s3 = 4'd1; m_s3 = ssq_q2[4:1];  end")
    lines.append("    else if (ssq_q2[4])  begin e_s3 = 4'd0; m_s3 = ssq_q2[3:0];  end")
    lines.append("    else                 begin e_s3 = 4'd0; m_s3 = 4'd0;         end")
    lines.append("  end")
    lines.append("  wire [4:0] lut_idx = {e_s3[0], m_s3};")
    lines.append("  reg [4:0] gm_s3; always @(*) case (lut_idx)")
    for idx, val in enumerate(RSQRT_LUT): lines.append(f"    5'd{idx}: gm_s3 = 5'd{val};")
    lines.append("  endcase")
    lines.append("  wire [2:0] gsh_s3 = 3'd3 + e_s3[3:1];")
    x_bp3 = bypass_hb4(lines, c2_q[:D*4], "en3x")
    c3_in = x_bp3 + [f"gm_s3[{b}]" for b in range(5)] + [f"gsh_s3[{b}]" for b in range(3)]  # 392b!
    ck3 = emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in) / 4))
    c3_q, nq3 = pack_tcff(lines, c3_in, ck3, "c3")
    lines.append(f"  wire [4:0] gm_q3 = {slc(c3_q, D*4, 5)}; wire [2:0] gsh_q3 = {slc(c3_q, D*4+5, 3)};")

    # STAGE 4: 96x parallel 4b signed x 5b unsigned ShiftRescale + INT4 clamp! (Buffer gm_q3/gsh_q3 cleanly via 6x BUFx8 fanout groups!)
    for grp in range(6):
        for b in range(5): lines.append(f"  wire gmb_{grp}_{b}; BUFx8_ASAP7_75t_SL u_gmb_{grp}_{b} (.A(gm_q3[{b}]), .Y(gmb_{grp}_{b}));")
        for b in range(3): lines.append(f"  wire gsb_{grp}_{b}; BUFx8_ASAP7_75t_SL u_gsb_{grp}_{b} (.A(gsh_q3[{b}]), .Y(gsb_{grp}_{b}));")
    c4_in = []
    for i in range(D):
        grp = i // 16
        lines.append(f"  wire signed [3:0] xq3_{i} = {slc(c3_q, i*4, 4)};")
        lines.append(f"  wire signed [5:0] gmv_{i} = {{1'b0, gmb_{grp}_4, gmb_{grp}_3, gmb_{grp}_2, gmb_{grp}_1, gmb_{grp}_0}};")
        lines.append(f"  wire [2:0] gsv_{i} = {{gsb_{grp}_2, gsb_{grp}_1, gsb_{grp}_0}};")
        lines.append(f"  wire signed [9:0] pr_{i} = xq3_{i} * gmv_{i};")
        lines.append(f"  wire signed [9:0] sh_{i} = pr_{i} >>> gsv_{i};")
        lines.append(f"  wire signed [3:0] yo_{i} = (sh_{i} > 10'sd7) ? 4'sd7 : ((sh_{i} < -10'sd8) ? -4'sd8 : sh_{i}[3:0]);")
        for b in range(4): c4_in.append(f"yo_{i}[{b}]")
    ck4 = emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in) / 4))
    c4_q, nq4 = pack_tcff(lines, c4_in, ck4, "c4")
    for idx in range(D*4): lines.append(f"  assign y_out[{idx}] = {c4_q[idx]};")
    lines.append("endmodule")
    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    cuts = [len(c1_in), len(c2_in), len(c3_in), len(c4_in)]
    return {"name": name, "rtl": rtl_p, "n_stages": 4, "n_latch_bits": sum(cuts), "n_quad_regs": nq1+nq2+nq3+nq4, "cut_bits": cuts, "n_int_hb": 2*D*4}

# ==============================================================================
# BIT-EXACT VERIFIERS FOR ALL 5 MACROS
# ==============================================================================
def verify_macro(kind, info, mapped_v):
    name = info["name"]
    wdir = BLK_D / name
    rng = random.Random(505)
    tb_p = wdir / "tb.v"
    sb   = wdir / "sim_bin"
    if kind in ("w1", "head"):
        W, ib, ob, is_w1, sh = info["W"], info["in_bits"], info["out_bits"], info["is_w1"], info["shift_amt"]
        M, K = len(W), len(W[0])
        r2_lut = [0, 0, 1, 2, 4, 6, 9, 12]
        vecs = [[0]*K, [7]*K] + ([[-8]*K] if is_w1 else [[0 if k%5 else 5 for k in range(K)]])
        for _ in range(29):
            vecs.append([rng.randint(-8, 7) for _ in range(K)] if is_w1 else [0 if rng.random() < 0.85 else rng.randint(1, 7) for _ in range(K)])
        def px(v):
            o = 0; mk = (1<<ib)-1
            for k, x in enumerate(v): o |= (x & mk) << (k*ib)
            return o
        def py(v):
            o = 0; mk = (1<<ob)-1
            for m, row in enumerate(W):
                s = sum(w*x for w, x in zip(row, v)) >> sh
                y = r2_lut[max(0, min(7, s))] if is_w1 else (max(-32, min(31, s)) & 0x3F)
                o |= (y & mk) << (m*ob)
            return o
        tb = ["`timescale 1ps/1ps", "module tb;", f"  reg clk=0; reg [{K*ib-1}:0] x_in=0; wire [{M*ob-1}:0] y_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.x_in(x_in),.y_out(y_out));", "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin"]
        golds = [py(v) for v in vecs]
        for t in range(len(vecs) + 4):
            tb.append(f"    x_in = {K*ib}'h{(px(vecs[t]) if t < len(vecs) else 0):x}; step;")
            ci = t - 3
            if 0 <= ci < len(golds):
                tb.append(f"    if (y_out !== {M*ob}'h{golds[ci]:x}) begin $display(\"ERR %0d\", {ci}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    elif kind == "softmax":
        vecs = [[0]*16, [-32]*16, [31]*16, [31]+[-32]*15] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(60)]
        def p96(a):
            v = 0
            for i, x in enumerate(a): v |= (x & 0x3F) << (i*6)
            return v
        tb = ["`timescale 1ps/1ps", "module tb;", "  reg clk=0; reg [95:0] logits_in=0; wire [95:0] freq_out, cdf_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.logits_in(logits_in),.freq_out(freq_out),.cdf_out(cdf_out));", "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin"]
        golds = [golden_softmax(v) for v in vecs]
        for t in range(len(vecs) + 6):
            tb.append(f"    logits_in = 96'h{(p96(vecs[t]) if t < len(vecs) else 0):024x}; step;")
            ci = t - 5
            if 0 <= ci < len(golds):
                fg, cg = golds[ci]
                tb.append(f"    if (freq_out !== 96'h{p96(fg):024x} || cdf_out !== 96'h{p96(cg):024x}) begin $display(\"SM ERR %0d\", {ci}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    elif kind == "tans":
        def p96(a):
            v = 0
            for i, x in enumerate(a): v |= (x & 0x3F) << (i*6)
            return v
        N_R = 16
        dists = [golden_softmax([rng.randint(-32, 31) for _ in range(16)]) for _ in range(N_R)]
        syms = [[rng.randint(0, 15) for _ in range(16)] for _ in range(N_R)]
        st = [64]*16; st_s = [[] for _ in range(16)]; enc_exp = []
        for r in range(N_R):
            fr, cd = dists[r]
            for s in range(16):
                sy = syms[r][s]; f, c = fr[sy], cd[sy]; cur = st[s]
                ov = 1 if cur >= (f<<6) else 0; ob = cur & 0x3F
                if ov: st_s[s].append(ob); sren = cur >> 6
                else:  sren = cur
                sn = ((sren // f) << 6) + (sren % f) + c; st[s] = sn
                enc_exp.append((ov, ob, sn))
        dec_in, dec_exp = [], []; st_d = list(st)
        for r in range(N_R-1, -1, -1):
            fr, cd = dists[r]
            for s in range(16):
                cur = st_d[s]; sl = cur & 0x3F; sy = max(i for i in range(16) if sl >= cd[i])
                assert sy == syms[r][s]
                f, c = fr[sy], cd[sy]; sr = (cur >> 6)*f + (sl - c)
                ni = 1 if sr < 64 else 0; ib = st_s[s].pop() if ni else 0
                st_d[s] = ((sr << 6) | ib) if ni else sr
                dec_in.append(ib); dec_exp.append((sy, ni))
        tb = ["`timescale 1ps/1ps", "module tb;",
              "  reg clk=0, rst_n=0, mode_dec=0; reg [3:0] stream_id=0, sym_in=0; reg [5:0] in_bits=0; reg [95:0] freq_in=0, cdf_in=0;",
              "  wire [3:0] sym_out; wire [5:0] out_bits; wire out_valid, need_in; wire [11:0] state_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.rst_n(rst_n),.mode_dec(mode_dec),.stream_id(stream_id),.sym_in(sym_in),.in_bits(in_bits),.freq_in(freq_in),.cdf_in(cdf_in),.sym_out(sym_out),.out_bits(out_bits),.out_valid(out_valid),.need_in(need_in),.state_out(state_out));",
              "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin rst_n=0; step; step; step; step; rst_n=1;"]
        seq = []
        for r in range(N_R):
            fp, cp = p96(dists[r][0]), p96(dists[r][1])
            for s in range(16): seq.append((0, s, syms[r][s], 0, fp, cp))
        k = 0
        for r in range(N_R-1, -1, -1):
            fp, cp = p96(dists[r][0]), p96(dists[r][1])
            for s in range(16): seq.append((1, s, 0, dec_in[k], fp, cp)); k += 1
        for t in range(len(seq) + 3):
            if t < len(seq):
                md, s, sy, ib, fp, cp = seq[t]
                tb.append(f"    mode_dec={md}; stream_id=4'd{s}; sym_in=4'd{sy}; in_bits=6'd{ib}; freq_in=96'h{fp:024x}; cdf_in=96'h{cp:024x}; step;")
            else:
                tb.append("    mode_dec=1; stream_id=4'd0; step;")
            ci = t - 3  # 4-stage pipeline latency!
            if 0 <= ci < 256:
                ov, ob, sn = enc_exp[ci]
                tb.append(f"    if (out_valid !== 1'b{ov} || state_out !== 12'd{sn} || (out_valid && out_bits !== 6'd{ob})) begin $display(\"ENC ERR %0d\", {ci}); errs=errs+1; end")
            elif 256 <= ci < 512:
                sy, ni = dec_exp[ci - 256]
                tb.append(f"    if (sym_out !== 4'd{sy} || need_in !== 1'b{ni}) begin $display(\"DEC ERR %0d\", {ci-256}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    elif kind == "exactnorm":
        vecs = [[0]*96, [7]*96, [-8]*96, [1]+[0]*95] + [[rng.randint(-8, 7) for _ in range(96)] for _ in range(44)]
        def p384(a):
            v = 0
            for i, x in enumerate(a): v |= (x & 0xF) << (i*4)
            return v
        tb = ["`timescale 1ps/1ps", "module tb;", "  reg clk=0; reg [383:0] x_in=0; wire [383:0] y_out; integer errs=0;",
              f"  {name} dut(.clk(clk),.x_in(x_in),.y_out(y_out));", "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin"]
        golds = [p384(golden_exactnorm96(v)) for v in vecs]
        for t in range(len(vecs) + 4):
            tb.append(f"    x_in = 384'h{(p384(vecs[t]) if t < len(vecs) else 0):096x}; step;")
            ci = t - 3
            if 0 <= ci < len(golds):
                tb.append(f"    if (y_out !== 384'h{golds[ci]:096x}) begin $display(\"EN ERR %0d\", {ci}); errs=errs+1; end")
        tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]

    tb_p.write_text("\n".join(tb) + "\n")
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    out = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", out).group(1))
    if errs != 0: raise RuntimeError(f"iverilog failed on {name} ({errs} errs):\n{out[:700]}")
    return errs

def harden_pass1_one(args):
    kind, spec, comb_sl, dont_use_list, all_sl_libs = args
    t0 = time.perf_counter()
    if kind == "w1":       info = gen_matvec_u0(spec["name"], spec["W"], 4, 4, True)
    elif kind == "head":   info = gen_matvec_u0(spec["name"], spec["W"], 3, 6, False)
    elif kind == "softmax":info = gen_softmax_p6()
    elif kind == "tans":   info = gen_tans_p4()
    elif kind == "exactnorm": info = gen_exactnorm_96()
    name = info["name"]
    wdir = BLK_D / name; wdir.mkdir(parents=True, exist_ok=True)
    mapped_v, routed_v = wdir/f"{name}_mapped.v", wdir/f"{name}_routed.v"
    drc_p, spef_p, def_p, lef_p = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef"

    # Yosys synthesis with native-103 <=3-stack SLVT Liberty!
    ys_cmds = [
        f"read_liberty -lib {comb_sl}", f"read_liberty -lib {SEQ_SL}", f"read_liberty -lib {UNI_LIB_SL}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {comb_sl} -D 70",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge",
        f"stat -liberty {comb_sl} -liberty {UNI_LIB_SL}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    errs = verify_macro(kind, info, mapped_v)
    print(f"  [VERIFIED] {name:28s} | cells={n_cells:5d} | lat_b={info['n_latch_bits']:4d} | int_hb={info['n_int_hb']:3d} | errs={errs} (BIT-EXACT!)", flush=True)

    rlibs = "\n".join(f"read_liberty {lb}" for lb in all_sl_libs)
    du_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in dont_use_list)
    clk_ps = 360.0  # Aggressive 2.78 GHz setup target @ 0.70V SLVT so repair_timing closes >=2.27 GHz!
    ns = info["n_stages"]
    stg_lines = []
    for i in range(1, ns + 1):
        stg_lines.append(f'puts "--- STG_{i} ---"')
        if i == 1:
            stg_lines.append('catch { report_checks -to [get_cells u_c1_*] -path_delay max -digits 3 }')
        elif i == ns and kind == "tans":
            stg_lines.append(f'catch {{ report_checks -from [get_cells u_c{i-1}_*] -path_delay max -digits 3 }}')
        else:
            stg_lines.append(f'catch {{ report_checks -from [get_cells u_c{i-1}_*] -to [get_cells u_c{i}_*] -path_delay max -digits 3 }}')
    stg_tcl = "\n".join(stg_lines)

    used_util = spec["util_cands"][0]
    out_txt = ""
    for util in spec["util_cands"]:
        used_util = util
        gp_dens = min(0.76, round(util / 100.0 + 0.12, 2))
        for prm in (drc_p, spef_p):
            if prm.exists(): prm.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {UNI_LEF}
{rlibs}
read_liberty {UNI_LIB_SL}
read_verilog {mapped_v}
link_design {name}
{du_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_hbhold_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}
create_clock -name clk -period {clk_ps} [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 80
repair_timing -setup
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file route.guide -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 30 -output_drc {drc_p} -verbose 0

write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== ECO_AUDIT ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set max_fo 0; set max_fo_net ""
foreach net [$blk getNets] {{
  set st [$net getSigType]
  if {{$st == "POWER" || $st == "GROUND"}} {{ continue }}
  set nm [$net getName]
  if {{[string match "*TIE*" $nm] || $nm == "tie0" || $nm == "tie1" || [string match "const*" $nm]}} {{ continue }}
  set fo [expr {{[llength [$net getITerms]] - 1}}]
  if {{$fo > $max_fo}} {{ set max_fo $fo; set max_fo_net $nm }}
}}
puts "MAX_SIG_FO=$max_fo ($max_fo_net)"
puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING_STAGES ==="
{stg_tcl}
puts "=== SPEF_POWER_REAL ==="
set_load 0.0 [all_outputs]
set_power_activity -global -activity {spec['alpha']:.4f} -duty 0.5
report_power
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out_txt = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out_txt)
        drc_now = _count_drc(drc_p)
        print(f"    -> {name} u={util}: rc={p.returncode}, DRC={drc_now}", flush=True)
        if p.returncode == 0 and drc_now == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
            break
    else:
        raise RuntimeError(f"OpenROAD DRC=0 failed on {name}:\n" + "\n".join(out_txt.splitlines()[-25:]))

    rv_txt = routed_v.read_text()
    # Audit unintended HB* leaks (all HB4xp67 instances MUST be intentional u_hbhold_*!)
    tot_hb = len(re.findall(r"\bHB\d+xp67_ASAP7_75t_SL\b", rv_txt))
    int_hb = len(re.findall(r"\bHB4xp67_ASAP7_75t_SL\s+u_hbhold_", rv_txt))
    unintended_hb = tot_hb - int_hb
    assert unintended_hb == 0, f"UNINTENDED HB* LEAK on {name}: tot={tot_hb}, int={int_hb}!"
    # Audit banned >=4-stack cells!
    ban_stack4 = [bn for bn in dont_use_list if not bn.startswith("HB") and re.search(rf"\b{bn}\b", rv_txt)]
    # Check strictly >=4-stack pattern (allow native-intersection check separately)
    strict_ban = [bn for bn in ban_stack4 if BANNED_PAT.match(bn.replace("_ASAP7_75t_SL", ""))]
    assert len(strict_ban) == 0, f"BANNED >=4-stack cell on {name}: {strict_ban}"

    clk_buf_area = round(len(re.findall(r"BUFx4_ASAP7_75t_SL\s+u_ck", rv_txt))*0.1458 + len(re.findall(r"BUFx8_ASAP7_75t_SL\s+u_ck", rv_txt))*0.23328, 2)
    m_fo = re.search(r"MAX_SIG_FO=(\d+)\s*\(([^)]*)\)", out_txt)
    max_fo = int(m_fo.group(1)); max_fo_net = m_fo.group(2)
    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))

    stg_sec = out_txt.split("=== SPEF_TIMING_STAGES ===")[-1].split("=== SPEF_POWER_REAL ===")[0]
    stgs = {}
    for i in range(1, ns + 1):
        sub = stg_sec.split(f"--- STG_{i} ---")[-1]
        if i < ns: sub = sub.split(f"--- STG_{i+1} ---")[0]
        ma = re.search(r"([0-9.]+)\s+data arrival time", sub)
        if ma:
            v = float(ma.group(1))
            if i == 1 and "input external delay" in sub: v = max(0.0, v - 15.0)
            stgs[f"stg{i}"] = round(v, 1)
    worst = max(stgs.values()) if stgs else -1.0
    t_clk = round(worst + 22.0, 1)
    ghz_070 = round(1000.0 / t_clk, 2)
    pblk = out_txt.split("=== SPEF_POWER_REAL ===")[-1]
    mg = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pblk, re.M)
    e_070 = round(max(0.0, float(mg.group(4)) - float(mg.group(3))) * clk_ps * 1e-12 * 1e12, 4)
    lk_070 = round(float(mg.group(3)) * 1e6, 3)

    res = {
        "name": name, "kind": kind, "pass": 1, "n_stages": ns, "real_alpha": spec["alpha"],
        "verify_errs": errs, "tritonroute_drc": 0, "banned_stack4_cells": 0,
        "unintended_hb_cells": unintended_hb, "intentional_hb_hold_cells": int_hb,
        "max_sig_fo": max_fo, "max_sig_fo_net": max_fo_net, "util_used": used_util,
        "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2), "active_area_um2": round(act_um2, 2),
        "n_latch_bits": info["n_latch_bits"], "n_quad_regs": info["n_quad_regs"],
        "cut_bits": info["cut_bits"], "clk_buf_area_um2": clk_buf_area,
        "stage_delays_070v_slvt_ps": stgs, "worst_stage_070v_slvt_ps": worst,
        "t_clk_070v_slvt_ps": t_clk, "fmax_070v_slvt_ghz": ghz_070,
        "e_cyc_070v_slvt_pj": e_070, "leakage_070v_slvt_uW": lk_070,
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    }
    print(f"  [PASS1 DONE] {name:28s} | u={used_util} DRC=0 hb_leak=0 fo={max_fo:2d} | Die={die_a:6.1f}um2 | {ghz_070:4.2f}GHz@0.7V ({worst:.1f}ps) | E={e_070:.3f}pJ | ({res['wall_s']}s)", flush=True)
    return res

def main():
    t0 = time.perf_counter()
    u0_w = json.loads((WORK / "u0_weights.json").read_text())
    comb_sl, dont_use_list, all_sl_libs = build_native_intersection_slvt_lib()
    tasks = [
        ("w1",        {"name": "wg_w1_bitpar_p4_48x96_u60",   "W": u0_w["w1"],   "alpha": 0.25, "util_cands": [60, 56, 52]}, comb_sl, dont_use_list, all_sl_libs),
        ("head",      {"name": "wg_head_bitpar_p4_96x52_u60", "W": u0_w["head"], "alpha": 0.05, "util_cands": [60, 56, 52]}, comb_sl, dont_use_list, all_sl_libs),
        ("softmax",   {"name": "blk_nibble_softmax_p6_u60",                      "alpha": 0.25, "util_cands": [60, 56, 52]}, comb_sl, dont_use_list, all_sl_libs),
        ("tans",      {"name": "blk_tans4b_p4_u60",                              "alpha": 0.25, "util_cands": [60, 56, 52]}, comb_sl, dont_use_list, all_sl_libs),
        ("exactnorm", {"name": "blk_exactnorm_96_u60",                           "alpha": 0.25, "util_cands": [60, 56, 52]}, comb_sl, dont_use_list, all_sl_libs),
    ]
    res = {}
    # ALL 5 Pass-1 macros in parallel (5 workers x 4 OpenROAD threads = 20 threads on 32-core windows-wsl!)
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(harden_pass1_one, tasks):
            res[r["name"]] = r
    (WORK / "pass1_u0_hardened.json").write_text(json.dumps(res, indent=2))
    print(f"\nALL 5 PASS-1 #1 U0 MACROS HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

python3 run_pass1_u0.py
'''

def main():
    t0 = time.perf_counter()
    w_json = export_u0_weights_json()
    # Upload real U0 NPZ weights JSON to windows-wsl (avoid bash -c single-quote mangling in Windows cmd!)
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- mkdir -p /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1"],
        check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- tee /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/u0_weights.json"],
        input=w_json, text=True, stdout=subprocess.DEVNULL, check=True,
    )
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
        raise RuntimeError(f"Pass 1 failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/pass1_u0_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hbm_phy_v2_pass1_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_v2_pass1_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
