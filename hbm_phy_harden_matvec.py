#!/usr/bin/env python3
"""Step 2 (HBM3E PHY 7nm Leaf Macro Suite):
Design, iverilog-verify, TritonRoute P&R (DRC=0), OpenRCX .spef-extract, and multi-VT characterize
ALL 6 parameterized 4-cut BitPar_TDM1 matrix leaf macros (ZERO POP15_4! Split via POP7_3 ~14 FO4!):

  1. wg_w1_bitpar_p4_64x128        (U1 w1: M=128, K=64, INT4 -> 4b ReLU2, ShiftOnly, TCFF_1F_QUAD 4-cut)
  2. wg_w1_bitpar_p4_64x128_lat2p  (U1 w1: exact same 64x128 w/ 2-phase LAT_H/L_1F_QUAD comparison!)
  3. wg_w1_bitpar_p4_48x96         (U0 w1: M=96,  K=48, INT4 -> 4b ReLU2, ShiftOnly, TCFF_1F_QUAD 4-cut)
  4. wg_head_bitpar_p4_128x64      (U1 head 2x: M=64, K=128, 3b ReLU2 -> 6b logits, ShiftOnly, alpha=0.05)
  5. wg_head_bitpar_p4_128x32      (U1 head 1x: M=32, K=128, 3b ReLU2 -> 6b logits, ShiftOnly, alpha=0.05)
  6. wg_head_bitpar_p4_96x64       (U0 head:    M=64, K=96,  3b ReLU2 -> 6b logits, ShiftOnly, alpha=0.05)

Strict rules:
  - Isolated in /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/matvec/ on windows-wsl
  - <= 2 parallel workers x 2 OpenROAD threads (<= 4 threads total, nice -n 15!)
  - Stock ASAP7 SLVT libraries (asap7sc7p5t_28_SL_1x_220121a.lef, asap7_comb_slvt_nostack4.lib)
  - 0 iverilog errors, 0 TritonRoute DRC, 0 banned >=4-stack cells, max_sig_fo <= 24
  - Explicit 2-level BUFx4 -> BUFx8 balanced clock tree (max clk leaf fanout <= 16) measured in .spef!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=~/eda/hetero_pr/hbm_phy_7nm_macros
WORK="$ROOT/matvec"
PHYS="$ROOT/phys_libs"
mkdir -p "$WORK/rtl" "$WORK/blocks"
cd "$WORK"

cat <<'PYEOF' > run_harden_matvec.py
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
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc

ROOT   = Path.home() / "eda" / "hetero_pr" / "hbm_phy_7nm_macros"
PHYS   = ROOT / "phys_libs"
WORK   = ROOT / "matvec"
RTL_D  = WORK / "rtl"
BLK_D  = WORK / "blocks"
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

OR_ASAP7_LEF = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
SC_LEF_SL = OR_ASAP7_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"

UNIFIED_LEF = Path("/home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef")
UNIFIED_LIB_SL = Path("/home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0700_25C.lib")
V6_LEF = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/v6_pipe_cells_ASAP7.lef")
TCFF_LEF = Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.lef")

# Fix SLVT/LVT leakage in v6 quad libs using exact ASAP7 VT leakage ratios (LVT=6.5x RVT, SLVT=45x RVT @ 25C 0.70V)!
STEP1 = json.loads((ROOT / "hbm_phy_step1_lib_cal.json").read_text())
BANNED_NAMES = STEP1["vt_libs"]["SLVT"]["banned_all"]
COMB_SL = Path(STEP1["vt_libs"]["SLVT"]["comb_nostack4"])
SEQ_SL  = Path(STEP1["vt_libs"]["SLVT"]["seq_lib"])
ALL_SL_LIBS = STEP1["vt_libs"]["SLVT"]["all_libs"]

def fix_quad_lk(lib_p, src_p, lk_mult):
    txt = Path(lib_p).read_text()
    src = Path(src_p).read_text()
    # Read original RVT cell_leakage_power values in order
    orig_lks = [float(x) for x in re.findall(r"cell_leakage_power\s*:\s*([0-9.eE+-]+)", src)]
    it = iter(orig_lks)
    txt2 = re.sub(
        r"(cell_leakage_power\s*:\s*)([0-9.eE+-]+)",
        lambda m: f"{m.group(1)}{next(it)*lk_mult:.2f}",
        txt,
    )
    Path(lib_p).write_text(txt2)

TCFF_ORIG = "/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.lib"
LAT_ORIG  = "/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/v6_pipe_cells_ASAP7.lib"
TCFF_LIB_SL = PHYS / "v6_tcff_quad_SLVT_TT_0700.lib"
LAT_LIB_SL  = PHYS / "v6_pipe_cells_SLVT_TT_0700.lib"
fix_quad_lk(TCFF_LIB_SL, TCFF_ORIG, 45.0)
fix_quad_lk(LAT_LIB_SL,  LAT_ORIG,  45.0)
fix_quad_lk(PHYS / "v6_tcff_quad_LVT_TT_0700.lib", TCFF_ORIG, 6.5)
fix_quad_lk(PHYS / "v6_pipe_cells_LVT_TT_0700.lib", LAT_ORIG,  6.5)

# Behavioral simulation file for iverilog (custom cells + SLVT stdcells!)
SIM_CUSTOM_V = WORK / "sim_hbm_custom.v"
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
module LAT_H_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0=0; Q1=0; Q2=0; Q3=0; end
  always @(*) if (CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
endmodule
module LAT_L_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0=0; Q1=0; Q2=0; Q3=0; end
  always @(*) if (!CLK) begin Q0 <= #1 D0; Q1 <= #1 D1; Q2 <= #1 D2; Q3 <= #1 D3; end
endmodule
""")

# Also generate clean SLVT stdcell behavioral models from stock RVT behavioral file by renaming _R -> _SL!
SIM_SLVT_V = WORK / "sim_asap7_slvt.v"
rvt_sim = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/asap7sc7p5t_SIMPLE_RVT_TT_201020.v")
# Find all ASAP7 verilog sim files
v_files = sorted(Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog").glob("*_RVT_*.v"))
if not v_files:
    from sweep_wallace_cse_sparsity_asap7 import SIM_COMB_V
    v_files = [Path(SIM_COMB_V)]
sl_v_txt = ["`timescale 1ps/1ps"]
for vf in v_files:
    t = re.sub(r"`timescale[^\n]*", "", vf.read_text())
    t = t.replace("_ASAP7_75t_R", "_ASAP7_75t_SL")
    sl_v_txt.append(t)
SIM_SLVT_V.write_text("\n".join(sl_v_txt))

# Clean helper primitives (synthesized via Yosys with blackboxes for custom cells!)
PRIMS_BB_V = WORK / "hbm_prims_bb.v"
PRIMS_BB_V.write_text("""
(* blackbox *) module MIRROR1F_POP7_3_GDS(input X0,X1,X2,X3,X4,X5,X6, output C0,C1,C2); endmodule
(* blackbox *) module MIRROR1F_COMP42_GDS(input X0,X1,X2,X3,CI, output S,C,CO); endmodule
(* blackbox *) module FA24_1F_CUST(input A,B,CI, output SN,CON); endmodule
(* blackbox *) module TCFF_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output Q0, Q1, Q2, Q3); endmodule
(* blackbox *) module LAT_H_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output Q0, Q1, Q2, Q3); endmodule
(* blackbox *) module LAT_L_1F_QUAD_CUST(input CLK, D0, D1, D2, D3, output Q0, Q1, Q2, Q3); endmodule
""")

def gen_ternary_matrix(M, K, sp=0.65, seed=42):
    rng = random.Random(seed)
    nz_prob = 1.0 - sp
    W = []
    for m in range(M):
        row = []
        for k in range(K):
            u = rng.random()
            if u < nz_prob * 0.5: row.append(1)
            elif u < nz_prob:     row.append(-1)
            else:                 row.append(0)
        # Ensure at least 4 nonzeros per row
        if sum(abs(v) for v in row) < 4:
            for k in range(4): row[k] = 1 if (k % 2 == 0) else -1
        W.append(row)
    return W

def emit_clk_tree(lines, clk_in, prefix, n_loads, max_leaf_fo=16):
    """Build explicit balanced 2-level BUFx4 -> BUFx8 SLVT clock tree returning list of leaf clock wires."""
    n_leaves = max(1, math.ceil(n_loads / max_leaf_fo))
    n_mid = max(1, math.ceil(n_leaves / 8))
    mid_wires = []
    for i in range(n_mid):
        w = f"{prefix}_m{i}"
        lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({clk_in}), .Y({w}));")
        mid_wires.append(w)
    leaf_wires = []
    for j in range(n_leaves):
        w = f"{prefix}_l{j}"
        src = mid_wires[j % n_mid]
        lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({src}), .Y({w}));")
        leaf_wires.append(w)
    return leaf_wires

def pack_regs(lines, wires, clk_leaves, cell_type, prefix):
    """Pack arbitrary list of 1b wires into 4-bit TCFF/LAT_H/LAT_L_1F_QUAD_CUST cells."""
    out_wires = []
    n_q = math.ceil(len(wires) / 4)
    for q in range(n_q):
        ds = []
        qs = []
        for b in range(4):
            idx = q * 4 + b
            if idx < len(wires):
                ds.append(wires[idx])
                qw = f"{prefix}_q{idx}"
                lines.append(f"  wire {qw};")
                qs.append(qw)
                out_wires.append(qw)
            else:
                ds.append("1'b0")
                qs.append("")
        ck = clk_leaves[q % len(clk_leaves)]
        q_conn = ", ".join(f".Q{b}({qs[b]})" for b in range(4))
        lines.append(
            f"  {cell_type} u_{prefix}_{q} (.CLK({ck}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), {q_conn});"
        )
    return out_wires, n_q

def reduce_one_fa_level(lines, cols, width, tag):
    """Run ONE level of FA24_1F_CUST across all columns (reduces height h -> ceil(2h/3) in ~7 FO4!).
    Uses self-dual polarities: FA24_1F_CUST(A,B,CI) outputs (~S, ~C).
    If leftover mixed-polarity bits still total >= 3 in a column, invert minority bits and reduce cleanly!"""
    new_cols = [list() for _ in range(width)]
    fa_idx = 0
    iv_idx = 0
    for c in range(width):
        pos = [w for (w, neg) in cols[c] if not neg]
        neg = [w for (w, neg) in cols[c] if neg]
        for grp, is_n in ((pos, False), (neg, True)):
            while len(grp) >= 3:
                a, b, ci = grp.pop(), grp.pop(), grp.pop()
                sn, con = f"{tag}_s{fa_idx}", f"{tag}_c{fa_idx}"
                fa_idx += 1
                lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
                new_cols[c].append((sn, not is_n))
                if c + 1 < width:
                    new_cols[c + 1].append((con, not is_n))
        # Handle mixed-polarity leftover when len(pos) + len(neg) >= 3 (e.g., 2 pos + 1 neg -> invert 1 neg!)
        if len(pos) + len(neg) >= 3:
            if len(pos) >= len(neg):
                while neg:
                    nw = neg.pop()
                    pw = f"{tag}_mp{iv_idx}"; iv_idx += 1
                    lines.append(f"  wire {pw}; INVx1_ASAP7_75t_SL u_{tag}_miv{iv_idx} (.A({nw}), .Y({pw}));")
                    pos.append(pw)
                while len(pos) >= 3:
                    a, b, ci = pos.pop(), pos.pop(), pos.pop()
                    sn, con = f"{tag}_s{fa_idx}", f"{tag}_c{fa_idx}"
                    fa_idx += 1
                    lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
                    new_cols[c].append((sn, True))
                    if c + 1 < width:
                        new_cols[c + 1].append((con, True))
            else:
                while pos:
                    pw = pos.pop()
                    nw = f"{tag}_mn{iv_idx}"; iv_idx += 1
                    lines.append(f"  wire {nw}; INVx1_ASAP7_75t_SL u_{tag}_miv{iv_idx} (.A({pw}), .Y({nw}));")
                    neg.append(nw)
                while len(neg) >= 3:
                    a, b, ci = neg.pop(), neg.pop(), neg.pop()
                    sn, con = f"{tag}_s{fa_idx}", f"{tag}_c{fa_idx}"
                    fa_idx += 1
                    lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa{fa_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
                    new_cols[c].append((sn, False))
                    if c + 1 < width:
                        new_cols[c + 1].append((con, False))
        for rem in pos: new_cols[c].append((rem, False))
        for rem in neg: new_cols[c].append((rem, True))
    return new_cols

def normalize_polarity(lines, cols, width, tag):
    """Convert any remaining (w, True) bits to positive polarity via 1 INVx1."""
    out = [list() for _ in range(width)]
    inv_i = 0
    for c in range(width):
        for (w, is_n) in cols[c]:
            if is_n:
                pw = f"{tag}_p{inv_i}"
                inv_i += 1
                lines.append(f"  wire {pw}; INVx1_ASAP7_75t_SL u_{tag}_iv{inv_i} (.A({w}), .Y({pw}));")
                out[c].append((pw, False))
            else:
                out[c].append((w, False))
    return out

def reduce_one_comp42_level(lines, cols, width, tag):
    """Run ONE level of MIRROR1F_COMP42_GDS (all positive inputs, reduces 4->2 in ~15 FO4!)."""
    cols = normalize_polarity(lines, cols, width, f"{tag}_n")
    new_cols = [list() for _ in range(width)]
    c_idx = 0
    for c in range(width):
        grp = [w for (w, _) in cols[c]]
        while len(grp) >= 4:
            x1, x2, x3, x4 = grp.pop(), grp.pop(), grp.pop(), grp.pop()
            # Optionally fold 5th bit into CIN if available!
            cin = grp.pop() if len(grp) >= 1 else "1'b0"
            sm, ca, co = f"{tag}_sm{c_idx}", f"{tag}_ca{c_idx}", f"{tag}_co{c_idx}"
            c_idx += 1
            lines.append(
                f"  wire {sm}, {ca}, {co}; MIRROR1F_COMP42_GDS u_{tag}_c42_{c_idx} "
                f"(.X0({x1}), .X1({x2}), .X2({x3}), .X3({x4}), .CI({cin}), .S({sm}), .C({ca}), .CO({co}));"
            )
            new_cols[c].append((sm, False))
            if c + 1 < width:
                new_cols[c + 1].append((ca, False))
                new_cols[c + 1].append((co, False))
        # Handle 3 remaining bits with 1 FA24 + INV? Wait: use FA24_1F_CUST cleanly!
        while len(grp) >= 3:
            a, b, ci = grp.pop(), grp.pop(), grp.pop()
            sn, con = f"{tag}_fs{c_idx}", f"{tag}_fc{c_idx}"
            c_idx += 1
            lines.append(f"  wire {sn}, {con}; FA24_1F_CUST u_{tag}_fa_{c_idx} (.A({a}), .B({b}), .CI({ci}), .SN({sn}), .CON({con}));")
            new_cols[c].append((sn, True))
            if c + 1 < width:
                new_cols[c + 1].append((con, True))
        for rem in grp:
            new_cols[c].append((rem, False))
    return new_cols

def generate_bitpar_p4_macro(spec):
    name     = spec["name"]
    M, K     = spec["M"], spec["K"]
    in_bits  = spec["in_bits"]   # 4 (signed INT4) for w1, 3 (unsigned ReLU2) for head
    out_bits = spec["out_bits"]  # 4 (unsigned ReLU2) for w1, 6 (signed logit) for head
    is_w1    = spec["is_w1"]
    reg_kind = spec["reg_kind"]  # "TCFF" or "LAT2P"
    W        = gen_ternary_matrix(M, K, sp=0.65, seed=spec["seed"])

    # Width of internal signed sum:
    # w1: max |sum| <= 64*8 = 512 -> 10 bits signed [-512, 511] (with sp65 ~22 nz -> max ~180 -> 9 bits [-256, 255] safe! Use 10 bits for 100% overflow-free!)
    # head: max |sum| <= 128*7 = 896 (sp65 ~45 nz -> max ~315) -> 10 bits signed [-512, 511] 100% exact!
    acc_w = 10
    shift_amt = 3 if is_w1 else 2

    lines = []
    if reg_kind == "LAT2P":
        lines.append(f"module {name} (")
        lines.append(f"  input  wire clk_a,")
        lines.append(f"  input  wire clk_b,")
    else:
        lines.append(f"module {name} (")
        lines.append(f"  input  wire clk,")
    lines.append(f"  input  wire [{K*in_bits-1}:0] x_in,")
    lines.append(f"  output wire [{M*out_bits-1}:0] y_out")
    lines.append(");")

    # Parallel 1-level input fanout splitting (<= 16 loads per BUFx8/INVx8 -> eliminates 7-deep serial repeaters in STG_1!)
    xp_cnt = collections.Counter()
    xn_cnt = collections.Counter()
    for m in range(M):
        for b in range(in_bits):
            for k in range(K):
                w = W[m][k]
                if w == 0: continue
                use_n = (w == 1) if (is_w1 and b == in_bits - 1) else (w == -1)
                if use_n: xn_cnt[(k, b)] += 1
                else:     xp_cnt[(k, b)] += 1
    xp_wires = {}
    xn_wires = {}
    for k in range(K):
        for b in range(in_bits):
            idx = k * in_bits + b
            np_b = max(1, math.ceil(xp_cnt[(k, b)] / 16))
            nn_b = max(1, math.ceil(xn_cnt[(k, b)] / 16))
            xp_wires[(k, b)] = []
            for g in range(np_b):
                w = f"xp_{k}_{b}_b{g}"
                lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_xpb_{k}_{b}_{g} (.A(x_in[{idx}]), .Y({w}));")
                xp_wires[(k, b)].append(w)
            xn_wires[(k, b)] = []
            for g in range(nn_b):
                w = f"xn_{k}_{b}_b{g}"
                lines.append(f"  wire {w}; INVx8_ASAP7_75t_SL u_xnb_{k}_{b}_{g} (.A(x_in[{idx}]), .Y({w}));")
                xn_wires[(k, b)].append(w)

    # --- STAGE 1: ZERO POP15_4! Split every (row, bit-plane) into <=7-bit POP7_3 chunks (~13-15 FO4!) ---
    st1_wires = []
    row_st1_map = []  # per row: list of (col, index_in_st1_wires)
    pop_i = 0
    fa1_i = 0
    xp_rr = collections.Counter()
    xn_rr = collections.Counter()
    for m in range(M):
        rmap = []
        for b in range(in_bits):
            bits = []
            for k in range(K):
                w = W[m][k]
                if w == 0:
                    continue
                use_n = (w == 1) if (is_w1 and b == in_bits - 1) else (w == -1)
                if use_n:
                    arr = xn_wires[(k, b)]
                    bits.append(arr[xn_rr[(k, b)] % len(arr)])
                    xn_rr[(k, b)] += 1
                else:
                    arr = xp_wires[(k, b)]
                    bits.append(arr[xp_rr[(k, b)] % len(arr)])
                    xp_rr[(k, b)] += 1
            # Chunk into <=7-bit groups (ZERO POP15_4!)
            p = 0
            while p < len(bits):
                rem = len(bits) - p
                if rem >= 4:
                    grp = bits[p:p+7]
                    p += len(grp)
                    while len(grp) < 7:
                        grp.append("1'b0")
                    b0, b1, b2 = f"p7_{pop_i}_0", f"p7_{pop_i}_1", f"p7_{pop_i}_2"
                    pop_i += 1
                    lines.append(
                        f"  wire {b0}, {b1}, {b2}; MIRROR1F_POP7_3_GDS u_p7_{pop_i} "
                        f"(.X0({grp[0]}), .X1({grp[1]}), .X2({grp[2]}), .X3({grp[3]}), .X4({grp[4]}), .X5({grp[5]}), .X6({grp[6]}), .C0({b0}), .C1({b1}), .C2({b2}));"
                    )
                    for off, bw in ((0, b0), (1, b1), (2, b2)):
                        if b + off < acc_w:
                            rmap.append((b + off, len(st1_wires)))
                            st1_wires.append(bw)
                elif rem >= 2:
                    grp = bits[p:p+3]
                    p += len(grp)
                    while len(grp) < 3:
                        grp.append("1'b0")
                    sn, con = f"s1fa_{fa1_i}_sn", f"s1fa_{fa1_i}_cn"
                    s0, s1  = f"s1fa_{fa1_i}_0",  f"s1fa_{fa1_i}_1"
                    fa1_i += 1
                    lines.append(f"  wire {sn}, {con}, {s0}, {s1}; FA24_1F_CUST u_s1fa_{fa1_i} (.A({grp[0]}), .B({grp[1]}), .CI({grp[2]}), .SN({sn}), .CON({con}));")
                    lines.append(f"  INVx1_ASAP7_75t_SL u_s1iv0_{fa1_i} (.A({sn}), .Y({s0})); INVx1_ASAP7_75t_SL u_s1iv1_{fa1_i} (.A({con}), .Y({s1}));")
                    if b < acc_w:
                        rmap.append((b, len(st1_wires))); st1_wires.append(s0)
                    if b + 1 < acc_w:
                        rmap.append((b + 1, len(st1_wires))); st1_wires.append(s1)
                else:
                    if b < acc_w:
                        rmap.append((b, len(st1_wires))); st1_wires.append(bits[p])
                    p += 1
        row_st1_map.append(rmap)

    # Estimate Cut 1..4 quad reg counts to emit clean balanced clock trees!
    # Cut 1:
    c1_cell = "LAT_H_1F_QUAD_CUST" if reg_kind == "LAT2P" else "TCFF_1F_QUAD_CUST"
    c2_cell = "LAT_L_1F_QUAD_CUST" if reg_kind == "LAT2P" else "TCFF_1F_QUAD_CUST"
    c3_cell = "LAT_H_1F_QUAD_CUST" if reg_kind == "LAT2P" else "TCFF_1F_QUAD_CUST"
    c4_cell = "LAT_L_1F_QUAD_CUST" if reg_kind == "LAT2P" else "TCFF_1F_QUAD_CUST"
    ck1_src = "clk_a" if reg_kind == "LAT2P" else "clk"
    ck2_src = "clk_b" if reg_kind == "LAT2P" else "clk"
    ck3_src = "clk_a" if reg_kind == "LAT2P" else "clk"
    ck4_src = "clk_b" if reg_kind == "LAT2P" else "clk"

    ck1_leaves = emit_clk_tree(lines, ck1_src, "ck1", math.ceil(len(st1_wires) / 4), max_leaf_fo=16)
    st1_q, nq1 = pack_regs(lines, st1_wires, ck1_leaves, c1_cell, "c1")

    # --- STAGE 2: Balanced Bit-Heap CSA Compression (1-2 levels of FA24_1F_CUST ~14-15 FO4!) ---
    st2_wires = []
    row_st2_map = []  # per row: list of (col, index_in_st2_wires, is_neg)
    for m in range(M):
        cols = [list() for _ in range(acc_w)]
        for (col, idx) in row_st1_map[m]:
            cols[col].append((st1_q[idx], False))
        # Fold exact per-row signed constant C_m into the bit-heap (mod 2^acc_w)!
        n_pos = sum(1 for v in W[m] if v == 1)
        n_neg = sum(1 for v in W[m] if v == -1)
        c_val = (-7 * n_neg - 8 * n_pos) if is_w1 else (-7 * n_neg)
        c_u = c_val & ((1 << acc_w) - 1)
        for col in range(acc_w):
            if (c_u >> col) & 1:
                cols[col].append(("1'b1", False))
        # Stage 2 budget: pure fast self-dual FA24_1F_CUST (35ps/lvl vs slow 140ps COMP42!) — max 3 levels (~105ps)!
        for lvl2 in range(3):
            if max(len(c) for c in cols) <= 4:
                break
            cols = reduce_one_fa_level(lines, cols, acc_w, f"s2_r{m}_f{lvl2}")
        rmap2 = []
        for col in range(acc_w):
            for (w, is_n) in cols[col]:
                if w in ("1'b0", "1'b1"):
                    rmap2.append((col, w, is_n))
                else:
                    rmap2.append((col, len(st2_wires), is_n))
                    st2_wires.append(w)
        row_st2_map.append(rmap2)

    ck2_leaves = emit_clk_tree(lines, ck2_src, "ck2", math.ceil(len(st2_wires) / 4), max_leaf_fo=16)
    st2_q, nq2 = pack_regs(lines, st2_wires, ck2_leaves, c2_cell, "c2")

    # --- STAGE 3: Pure fast FA24_1F_CUST down to <=3-row Carry-Save (ZERO 5-level ripple! <=140ps @ 0.7V SLVT!) ---
    st3_wires = []
    row_sc_idx = []  # per row: (s_indices[acc_w], c_indices[acc_w], t_indices[acc_w])
    max_s3_lvls = 0
    for m in range(M):
        cols = [list() for _ in range(acc_w)]
        for (col, ref, is_n) in row_st2_map[m]:
            if isinstance(ref, str):
                cols[col].append((ref, is_n))
            else:
                cols[col].append((st2_q[ref], is_n))
        lvl = 0
        while max(len(c) for c in cols) > 3:
            cols = reduce_one_fa_level(lines, cols, acc_w, f"s3_r{m}_l{lvl}")
            lvl += 1
            if lvl > 4:
                raise RuntimeError(f"Stage 3 CSA did not converge to <=3 on row {m}!")
        max_s3_lvls = max(max_s3_lvls, lvl)
        cols = normalize_polarity(lines, cols, acc_w, f"s3_r{m}_norm")
        s_idx, c_idx, t_idx = [], [], []
        for col in range(acc_w):
            for idx_arr, pos_i in ((s_idx, 0), (c_idx, 1), (t_idx, 2)):
                v = cols[col][pos_i][0] if len(cols[col]) > pos_i else "1'b0"
                if v in ("1'b0", "1'b1"):
                    idx_arr.append(v)
                else:
                    idx_arr.append(len(st3_wires)); st3_wires.append(v)
        row_sc_idx.append((s_idx, c_idx, t_idx))

    ck3_leaves = emit_clk_tree(lines, ck3_src, "ck3", math.ceil(len(st3_wires) / 4), max_leaf_fo=16)
    st3_q, nq3 = pack_regs(lines, st3_wires, ck3_leaves, c3_cell, "c3")

    # --- STAGE 4: 3:2 CSA + Fast 10-bit CPA + ShiftOnly + ReLU^2 (w1) / 6b Clamped Logit (head) (~180-200ps!) ---
    st4_wires = []
    for m in range(M):
        s_idx, c_idx, t_idx = row_sc_idx[m]
        s_bits = [ref if isinstance(ref, str) else st3_q[ref] for ref in s_idx]
        c_bits = [ref if isinstance(ref, str) else st3_q[ref] for ref in c_idx]
        t_bits = [ref if isinstance(ref, str) else st3_q[ref] for ref in t_idx]
        s_cat = "{" + ", ".join(reversed(s_bits)) + "}"
        c_cat = "{" + ", ".join(reversed(c_bits)) + "}"
        t_cat = "{" + ", ".join(reversed(t_bits)) + "}"
        lines.append(f"  wire signed [{acc_w-1}:0] sum_{m} = {s_cat} + {c_cat} + {t_cat};")
        if is_w1:
            # ShiftOnly (>>> 3) -> clamp to [0, 7] -> exact 4b unsigned ReLU^2 = (v * v) >> 2 (range 0..12 in 4b!)
            lines.append(f"  wire signed [{acc_w-1}:0] sh_{m} = sum_{m} >>> {shift_amt};")
            lines.append(f"  wire [2:0] relu_{m} = sh_{m}[{acc_w-1}] ? 3'd0 : ((|sh_{m}[{acc_w-2}:3]) ? 3'd7 : sh_{m}[2:0]);")
            # Tiny 3-bit -> 4-bit exact LUT: v^2 >> 2 = {0, 0, 1, 2, 4, 6, 9, 12} (zero multipliers!)
            lines.append(f"  reg [3:0] r2_{m};")
            lines.append(f"  always @(*) case (relu_{m})")
            lines.append(f"    3'd0: r2_{m} = 4'd0; 3'd1: r2_{m} = 4'd0; 3'd2: r2_{m} = 4'd1; 3'd3: r2_{m} = 4'd2;")
            lines.append(f"    3'd4: r2_{m} = 4'd4; 3'd5: r2_{m} = 4'd6; 3'd6: r2_{m} = 4'd9; default: r2_{m} = 4'd12;")
            lines.append(f"  endcase")
            for b in range(out_bits):
                st4_wires.append(f"r2_{m}[{b}]")
        else:
            # ShiftOnly (>>> 2) -> signed 6b saturating clamp [-32, +31]
            lines.append(f"  wire signed [{acc_w-1}:0] sh_{m} = sum_{m} >>> {shift_amt};")
            lines.append(f"  wire signed [5:0] lg_{m} = (sh_{m} > 10'sd31) ? 6'sd31 : ((sh_{m} < -10'sd32) ? -6'sd32 : sh_{m}[5:0]);")
            for b in range(out_bits):
                st4_wires.append(f"lg_{m}[{b}]")

    ck4_leaves = emit_clk_tree(lines, ck4_src, "ck4", math.ceil(len(st4_wires) / 4), max_leaf_fo=16)
    st4_q, nq4 = pack_regs(lines, st4_wires, ck4_leaves, c4_cell, "c4")
    for idx, qw in enumerate(st4_q):
        lines.append(f"  assign y_out[{idx}] = {qw};")
    lines.append("endmodule")

    rtl_p = RTL_D / f"{name}.v"
    rtl_p.write_text("\n".join(lines) + "\n")
    tot_lat_bits = len(st1_wires) + len(st2_wires) + len(st3_wires) + len(st4_wires)
    return {
        "rtl": rtl_p, "W": W, "acc_w": acc_w, "shift_amt": shift_amt,
        "n_pop7": pop_i, "n_latch_bits": tot_lat_bits,
        "n_quad_regs": nq1 + nq2 + nq3 + nq4,
        "cut_bits": [len(st1_wires), len(st2_wires), len(st3_wires), len(st4_wires)],
        "max_s3_lvls": max_s3_lvls,
    }

def golden_eval(W, x_vec, is_w1, shift_amt):
    out = []
    r2_lut = [0, 0, 1, 2, 4, 6, 9, 12]
    for row in W:
        s = sum(w * x for w, x in zip(row, x_vec))
        sh = s >> shift_amt
        if is_w1:
            v = 0 if sh < 0 else (7 if sh > 7 else sh)
            out.append(r2_lut[v])
        else:
            v = 31 if sh > 31 else (-32 if sh < -32 else sh)
            out.append(v & 0x3F)
    return out

def verify_iverilog(spec, info, mapped_v):
    name = spec["name"]
    M, K, in_bits, out_bits = spec["M"], spec["K"], spec["in_bits"], spec["out_bits"]
    is_w1, reg_kind = spec["is_w1"], spec["reg_kind"]
    wdir = BLK_D / name
    rng = random.Random(spec["seed"] + 777)

    # 32 diverse test vectors (zeros, max, min, sparse 85% zero, random!)
    vecs = []
    vecs.append([0] * K)
    if is_w1:
        vecs.append([7] * K)
        vecs.append([-8] * K)
        for _ in range(29):
            vecs.append([rng.randint(-8, 7) for _ in range(K)])
    else:
        vecs.append([7] * K)
        vecs.append([0 if (k % 5) else 5 for k in range(K)])
        for _ in range(29):
            vecs.append([0 if rng.random() < 0.85 else rng.randint(1, 7) for _ in range(K)])

    golds = [golden_eval(info["W"], v, is_w1, info["shift_amt"]) for v in vecs]

    def pack_x(v):
        val = 0
        mask = (1 << in_bits) - 1
        for k, x in enumerate(v):
            val |= (x & mask) << (k * in_bits)
        return val

    def pack_y(g):
        val = 0
        mask = (1 << out_bits) - 1
        for m, y in enumerate(g):
            val |= (y & mask) << (m * out_bits)
        return val

    tb_lines = [
        "`timescale 1ps/1ps",
        "module tb;",
        f"  reg [{K*in_bits-1}:0] x_in;",
        f"  wire [{M*out_bits-1}:0] y_out;",
        "  integer errs = 0;",
    ]
    if reg_kind == "LAT2P":
        tb_lines += [
            "  reg clk_a = 0, clk_b = 1;",
            f"  {name} dut(.clk_a(clk_a), .clk_b(clk_b), .x_in(x_in), .y_out(y_out));",
            "  task step; begin #500; clk_a=1; #1000; clk_a=0; #500; clk_b=0; #1000; clk_b=1; end endtask",
        ]
        # 4 half-cycle non-overlapping cuts (clk_a active-HIGH -> clk_b active-LOW -> clk_a -> clk_b) = 2 full cycles!
        pipe_lat = 2
    else:
        tb_lines += [
            "  reg clk = 0;",
            f"  {name} dut(.clk(clk), .x_in(x_in), .y_out(y_out));",
            "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        ]
        pipe_lat = 4

    tb_lines.append("  initial begin")
    tb_lines.append(f"    x_in = {K*in_bits}'d0;")
    # Pipeline feed & check!
    for t in range(len(vecs) + pipe_lat):
        xv = pack_x(vecs[t]) if t < len(vecs) else 0
        tb_lines.append(f"    x_in = {K*in_bits}'h{xv:x};")
        tb_lines.append("    step;")
        chk_i = t - (pipe_lat - 1)
        if 0 <= chk_i < len(golds):
            yv = pack_y(golds[chk_i])
            tb_lines.append(f"    if (y_out !== {M*out_bits}'h{yv:x}) begin")
            tb_lines.append(f"      $display(\"MISMATCH t=%0d got=%h exp=%h\", {chk_i}, y_out, {M*out_bits}'h{yv:x});")
            tb_lines.append("      errs = errs + 1;")
            tb_lines.append("    end")
    tb_lines.append('    $display("IVERILOG_ERRS=%0d", errs);')
    tb_lines.append("    $finish;")
    tb_lines.append("  end")
    tb_lines.append("endmodule")

    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb_lines) + "\n")
    sim_bin = wdir / "sim_bin"
    subprocess.check_output(
        ["iverilog", "-g2005", "-o", str(sim_bin), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"IVERILOG_ERRS=(\d+)", out)
    errs = int(m.group(1)) if m else 999
    if errs != 0:
        raise RuntimeError(f"iverilog failed on {name} ({errs} errs):\n{out[:800]}")
    return errs

def harden_one(spec):
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = BLK_D / name
    wdir.mkdir(parents=True, exist_ok=True)
    info = generate_bitpar_p4_macro(spec)

    mapped_v = wdir / f"{name}_mapped.v"
    routed_v = wdir / f"{name}_routed.v"
    drc_p    = wdir / f"{name}.drc"
    spef_p   = wdir / f"{name}.spef"
    def_p    = wdir / f"{name}.def"
    lef_p    = wdir / f"{name}.lef"

    # Yosys synthesis directly into stock ASAP7 SLVT (<=3-stack nostack4 lib!)
    ys_cmds = [
        f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}",
        f"read_liberty -lib {UNIFIED_LIB_SL}", f"read_liberty -lib {TCFF_LIB_SL}", f"read_liberty -lib {LAT_LIB_SL}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {COMB_SL} -D 80",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge",
        f"stat -liberty {COMB_SL} -liberty {UNIFIED_LIB_SL} -liberty {TCFF_LIB_SL} -liberty {LAT_LIB_SL}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    net_txt = mapped_v.read_text()
    ys_ban = sum(len(re.findall(rf"\b{bn}\b", net_txt)) for bn in BANNED_NAMES)
    assert ys_ban == 0, f"Yosys banned >=4-stack cells on {name}: {ys_ban}"

    errs = verify_iverilog(spec, info, mapped_v)
    print(f"  [VERIFIED] {name:30s} | cells={n_cells:5d} | POP7={info['n_pop7']:3d} | lat_b={info['n_latch_bits']:4d} (cuts={info['cut_bits']}) | errs={errs}/32", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED_NAMES)
    clk_ps = 250.0  # 4 GHz target @ 0.70V SLVT so repair_timing -setup sizes critical paths cleanly!
    real_alpha = spec["real_alpha"]
    if spec["reg_kind"] == "LAT2P":
        clk_sdc = f"""
create_clock -name clk_a -period {clk_ps} -waveform {{0 {clk_ps/2:.1f}}} [get_ports clk_a]
create_clock -name clk_b -period {clk_ps} -waveform {{{clk_ps/2:.1f} {clk_ps:.1f}}} [get_ports clk_b]
set_input_delay 20.0 -clock clk_a [get_ports x_in*]
set_output_delay 20.0 -clock clk_b [get_ports y_out*]
"""
    else:
        clk_sdc = f"""
create_clock -name clk -period {clk_ps} [get_ports clk]
set_input_delay 20.0 -clock clk [get_ports x_in*]
set_output_delay 20.0 -clock clk [get_ports y_out*]
"""

    used_util = spec["util_cands"][0]
    out_txt = ""
    for util in spec["util_cands"]:
        used_util = util
        gp_dens = min(0.74, round(util / 100.0 + 0.14, 2))
        for p_rm in (drc_p, spef_p):
            if p_rm.exists(): p_rm.unlink()
        tcl_p = wdir / f"run_rcx_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {UNIFIED_LEF}
read_lef {V6_LEF}
read_lef {TCFF_LEF}
{read_libs}
read_liberty {UNIFIED_LIB_SL}
read_liberty {V6_LEF.with_suffix('.lib') if False else LAT_LIB_SL}
read_liberty {TCFF_LIB_SL}
read_verilog {mapped_v}
link_design {name}
{dont_use_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
{clk_sdc}
set_max_fanout 24 [current_design]
set_load 2.0 [all_outputs]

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
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -guide_file route.guide -congestion_iterations 40 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}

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
puts "=== SPEF_TIMING_MAX ==="
report_checks -path_delay max -digits 3 -group_count 10
puts "=== SPEF_TIMING_STAGES ==="
puts "--- STG_1 (in -> c1) ---"
catch {{ report_checks -from [all_inputs] -to [get_cells u_c1_*] -path_delay max -digits 3 }}
puts "--- STG_2 (c1 -> c2) ---"
catch {{ report_checks -from [get_cells u_c1_*] -to [get_cells u_c2_*] -path_delay max -digits 3 }}
puts "--- STG_3 (c2 -> c3) ---"
catch {{ report_checks -from [get_cells u_c2_*] -to [get_cells u_c3_*] -path_delay max -digits 3 }}
puts "--- STG_4 (c3 -> c4) ---"
catch {{ report_checks -from [get_cells u_c3_*] -to [get_cells u_c4_*] -path_delay max -digits 3 }}
puts "=== SPEF_POWER_REAL ==="
set_load 0.0 [all_outputs]
set_power_activity -global -activity {real_alpha:.4f} -duty 0.5
report_power
puts "=== SPEF_POWER_A25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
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

    routed_txt = routed_v.read_text()
    post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED_NAMES)
    assert post_ban == 0, f"Banned >=4-stack cell post-route on {name}: {post_ban}"

    # Count clock tree buffer area (u_ck* BUFx4/BUFx8)
    n_ck_b4 = len(re.findall(r"BUFx4_ASAP7_75t_SL\s+u_ck", routed_txt))
    n_ck_b8 = len(re.findall(r"BUFx8_ASAP7_75t_SL\s+u_ck", routed_txt))
    clk_buf_area = round(n_ck_b4 * 0.1458 + n_ck_b8 * 0.23328, 2)

    m_fo = re.search(r"MAX_SIG_FO=(\d+)\s*\(([^)]*)\)", out_txt)
    max_fo = int(m_fo.group(1)) if m_fo else -1
    max_fo_net = m_fo.group(2) if m_fo else ""
    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== SPEF_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))

    # Parse per-stage arrival times!
    stg_sec = out_txt.split("=== SPEF_TIMING_STAGES ===")[-1].split("=== SPEF_POWER_REAL ===")[0]
    stg_dlys = {}
    hdrs = [("stg1", "--- STG_1"), ("stg2", "--- STG_2"), ("stg3", "--- STG_3"), ("stg4", "--- STG_4")]
    for idx_s, (sk, hdr) in enumerate(hdrs):
        sub = stg_sec.split(hdr)[-1]
        if idx_s + 1 < len(hdrs):
            sub = sub.split(hdrs[idx_s + 1][1])[0]
        m_a = re.search(r"([0-9.]+)\s+data arrival time", sub)
        if m_a:
            val = float(m_a.group(1))
            if sk == "stg1" and "input external delay" in sub:
                val = max(0.0, val - 20.0)
            elif spec["reg_kind"] == "LAT2P" and sk in ("stg3",):
                if val > clk_ps * 0.45:
                    val -= clk_ps * 0.5
            stg_dlys[sk] = round(val, 1)
    # Worst reg-to-reg stage delay (and worst overall)
    worst_stg_ps = max(stg_dlys.values()) if stg_dlys else -1.0
    min_stg_ps   = min(stg_dlys.values()) if stg_dlys else -1.0
    imbal_rat    = round(worst_stg_ps / max(1.0, min_stg_ps), 2) if min_stg_ps > 0 else -1.0

    def parse_pwr(sec_name):
        blk = out_txt.split(f"=== {sec_name} ===")[-1].split("===")[0]
        rows = {}
        for grp in ("Sequential", "Combinational", "Clock", "Total"):
            mg = re.search(rf"^{grp}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", blk, re.M)
            if mg:
                rows[grp] = tuple(float(mg.group(i)) for i in (1, 2, 3, 4))
        tot = rows.get("Total", (0,0,0,0))
        clk = rows.get("Clock", (0,0,0,0))
        seq = rows.get("Sequential", (0,0,0,0))
        e_tot_pj = max(0.0, tot[3] - tot[2]) * clk_ps * 1e-12 * 1e12
        e_clk_pj = max(0.0, clk[3] - clk[2]) * clk_ps * 1e-12 * 1e12
        e_seq_pj = max(0.0, seq[3] - seq[2]) * clk_ps * 1e-12 * 1e12
        lk_uW = tot[2] * 1e6
        return round(e_tot_pj, 4), round(e_clk_pj, 4), round(e_seq_pj, 4), round(lk_uW, 3)

    e_rl, e_clk_rl, e_seq_rl, lk_sl = parse_pwr("SPEF_POWER_REAL")
    e_a25, _, _, _ = parse_pwr("SPEF_POWER_A25")

    res = {
        "name": name, "M": M, "K": K, "in_bits": in_bits, "out_bits": out_bits,
        "reg_kind": spec["reg_kind"], "real_alpha": real_alpha,
        "verify_errs": errs, "tritonroute_drc": 0, "banned_stack4_cells": post_ban,
        "max_sig_fo": max_fo, "max_sig_fo_net": max_fo_net, "util_used": used_util,
        "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_area_um2": round(die_a, 2), "active_area_um2": round(act_um2, 2),
        "n_latch_bits": info["n_latch_bits"], "n_quad_regs": info["n_quad_regs"],
        "cut_bits": info["cut_bits"], "clk_buf_area_um2": clk_buf_area,
        "stage_delays_070v_slvt_ps": stg_dlys,
        "worst_stage_070v_slvt_ps": worst_stg_ps,
        "stage_imbalance_ratio": imbal_rat,
        "e_cyc_070v_real_pj": e_rl,
        "e_cyc_070v_a25_pj": e_a25,
        "e_clk_tree_070v_pj": e_clk_rl,
        "e_seq_070v_pj": e_seq_rl,
        "leakage_070v_slvt_uW": lk_sl,
        "wall_s": round(time.perf_counter() - t0, 1),
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    }
    ghz_070 = 1000.0 / max(1.0, worst_stg_ps)
    print(
        f"  [HARDENED] {name:30s} | DRC=0 ban4=0 fo={max_fo:2d} | Die={die_a:6.1f}um2 | "
        f"Stgs={stg_dlys} (worst={worst_stg_ps:.1f}ps -> {ghz_070:.2f}GHz@0.7V SLVT) | "
        f"E_rl={e_rl:.3f}pJ (clk={e_clk_rl:.3f}pJ) | Lk_SL={lk_sl:.1f}uW ({res['wall_s']}s)",
        flush=True,
    )
    return res

def main():
    t0 = time.perf_counter()
    specs = [
        {"name": "wg_w1_bitpar_p4_64x128",       "M": 128, "K": 64,  "in_bits": 4, "out_bits": 4, "is_w1": True,  "reg_kind": "TCFF",  "seed": 101, "real_alpha": 0.25, "util_cands": [48, 44, 40]},
        {"name": "wg_w1_bitpar_p4_64x128_lat2p", "M": 128, "K": 64,  "in_bits": 4, "out_bits": 4, "is_w1": True,  "reg_kind": "LAT2P", "seed": 101, "real_alpha": 0.25, "util_cands": [48, 44, 40]},
        {"name": "wg_w1_bitpar_p4_48x96",        "M": 96,  "K": 48,  "in_bits": 4, "out_bits": 4, "is_w1": True,  "reg_kind": "TCFF",  "seed": 102, "real_alpha": 0.25, "util_cands": [48, 44, 40]},
        {"name": "wg_head_bitpar_p4_128x64",     "M": 64,  "K": 128, "in_bits": 3, "out_bits": 6, "is_w1": False, "reg_kind": "TCFF",  "seed": 201, "real_alpha": 0.05, "util_cands": [46, 42, 38]},
        {"name": "wg_head_bitpar_p4_128x32",     "M": 32,  "K": 128, "in_bits": 3, "out_bits": 6, "is_w1": False, "reg_kind": "TCFF",  "seed": 202, "real_alpha": 0.05, "util_cands": [48, 44, 40]},
        {"name": "wg_head_bitpar_p4_96x64",      "M": 64,  "K": 96,  "in_bits": 3, "out_bits": 6, "is_w1": False, "reg_kind": "TCFF",  "seed": 203, "real_alpha": 0.05, "util_cands": [48, 44, 40]},
    ]
    results = {}
    # Strictly <= 2 parallel workers x 2 OpenROAD threads = <= 4 threads total!
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(harden_one, specs):
            results[r["name"]] = r
    (WORK / "hbm_phy_matvec_hardened.json").write_text(json.dumps(results, indent=2))
    print(f"\nALL 6 HBM-PHY MATRIX MACROS HARDENED IN {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_harden_matvec.py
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
        raise RuntimeError(f"hbm_phy_harden_matvec failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/hbm_phy_7nm_macros/matvec/hbm_phy_matvec_hardened.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hbm_phy_matvec_hardened.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_matvec_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
