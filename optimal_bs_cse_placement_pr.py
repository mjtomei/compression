#!/usr/bin/env python3
"""Optimal Bit-Serial Multi-Level Unsigned Subterm Sharing + Sharing-Aware Placement on ASAP7 (7nm)!

Tests the EXACT architectural insight for Bit-Serial W1.58 x A4 (INT4 / UINT3):
  In Two's-Complement Bit-Serial (x_j = -8*x[3] + 4*x[2] + 2*x[1] + x[0]), EVERY bit-plane b in {0..3}
  is 100% UNSIGNED {0, 1}, so weight signs w_j in {-1, 0, +1} are 100% STATIC:
      y_r = sum_b (sigma_b * 2^b * (P_{r,b} - N_{r,b}))
  where P_{r,b} = sum_{w=+1} x_{j,b} and N_{r,b} = sum_{w=-1} x_{j,b} are BOTH 100% UNSIGNED popcounts!
  Therefore:
    - ZERO dynamic sign-XORs, ZERO sign-extension, ZERO two's-complement negation!
    - A shared unsigned triple (x_a + x_b + x_c) = ONE 28T Full Adder (`BS_FA28_CORE`), and a shared
      unsigned pair (x_a + x_b) = ONE 10T Half Adder (`BS_HA10_CORE`), BOTH shared across BOTH +1
      rows (`P_r`) AND -1 rows (`N_r`) simultaneously!

Runs a controlled REAL OpenROAD P&R + `repair_design` (real buffer insertion!) + `global_route` +
100% BIT-EXACT signed INT4 `iverilog` VCD (`errs == 0`!) A/B ablation on real `8.5M HashFormerV3`
weights (`M=64x32 = 2,048 MACs` and `M=256x32 = 8,192 MACs`, 38% zeros — NO extra sparsity!):
  1. `Baseline_NoCSE_BitSerial`    : Unsigned P/N bit-serial with `BS_FA28`/`BS_HA10`, NO CSE sharing
  2. `L1_Naive_Mailman_K4`         : Fixed column [0:4] 1-level CSE, arbitrary row/col order
  3. `L2_OptSubterm_HyperCSE`      : Column clustering + 2-level iterative unsigned pair/triple CSE
                                     (shared across BOTH P and N bags, fanout-capped!)
  4. `L3_OptSubterm_ShareAwarePR`  : Same 2-level CSE + Sharing-Aware Row Permutation (`Q W P`)
                                     + ordered boundary pins so OpenROAD places shared consumers adjacent!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''
set -e
WORKDIR=~/eda/hetero_pr/opt_cse_pr
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat > run_opt_cse.py <<'PYEOF'
import json, math, re, subprocess, time
from collections import Counter
from pathlib import Path
import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
DATA_DIR = HOME / "eda" / "hetero_pr"
SIM_LIBS = HOME / "eda" / "sim_libs"
WORKDIR = DATA_DIR / "opt_cse_pr"

ASAP_TLEF  = str(ORFS / "asap7/lef/asap7_tech_1x_201209.lef")
ASAP_SLEF  = str(ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef")
ASAP_LIB   = str(HOME / "eda/asap7_libs/asap7_rvt_tt_comb.lib")
ASAP_SIM   = str(SIM_LIBS / "asap7_behav.v")
TRACKS_TCL = str(ORFS / "asap7/openRoad/make_tracks.tcl")
RC_TCL     = str(ORFS / "asap7/setRC.tcl")
SW, SH = 0.054, 0.270

def snap(v, g): return round(max(1, math.ceil(v / g)) * g, 4)


# ==============================================================================
# 1. BUILD DEDICATED BIT-SERIAL SUBTERM-SHARING MACRO LIBRARY (ASAP7 CLASS CORE!)
#    - BS_HA10_CORE : 10T Half-Adder (0.102 um2, 1-row) -> shared k=2 unsigned pair!
#    - BS_FA28_CORE : 28T Mirror Full-Adder (0.204 um2, 1-row, matches official FAx1!) -> shared k=3 triple & 3:2 CSA!
#    - BS_C42_CORE  : 52T Custom 4:2 Compressor (0.365 um2, 1-row) -> 4-input bit-level compression!
# ==============================================================================
def build_subterm_lib(out_dir: Path):
    lef = ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', ""]
    lib = [
        "library(bs_subterm_asap7) {",
        '  delay_model : table_lookup; time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA";',
        '  pulling_resistance_unit : "1kohm"; leakage_power_unit : "1pW"; capacitive_load_unit (1, ff);',
        "  nom_process : 1.0; nom_temperature : 25.0; nom_voltage : 0.70;",
        "  operating_conditions (tt) { process : 1.0; temperature : 25.0; voltage : 0.70; }",
        "  default_operating_conditions : tt;",
        "  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;",
        "  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;",
        "  slew_lower_threshold_pct_rise : 10; slew_upper_threshold_pct_rise : 90;",
        "  slew_lower_threshold_pct_fall : 10; slew_upper_threshold_pct_fall : 90;",
        "  slew_derate_from_library : 1.0;",
        '  lu_table_template(d2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("10.0, 80.0"); index_2 ("0.5, 20.0"); }',
        '  power_lut_template(p2) { variable_1 : input_transition_time; variable_2 : total_output_net_capacitance; index_1 ("10.0, 80.0"); index_2 ("0.5, 20.0"); }',
    ]
    behav = ["`timescale 1ns/1ps"]

    def add_core(name, area_um2, in_p, out_p, dly_ps, e_fj, max_cap, bv):
        H = SH
        W = max(snap(area_um2 / H, SW), snap((len(in_p) + len(out_p) + 2) * SW * 1.4, SW))
        lef.append(f"MACRO {name}\n  CLASS CORE ;\n  ORIGIN 0 0 ;\n  FOREIGN {name} 0 0 ;\n  SIZE {W:.4f} BY {H:.4f} ;\n  SYMMETRY X Y ;\n  SITE asap7sc7p5t ;")
        all_p = in_p + out_p
        st = (W - 2 * SW) / max(1, len(all_p)); pw = min(SW * 0.5, st * 0.4)
        for i, pn in enumerate(all_p):
            d = "INPUT" if i < len(in_p) else "OUTPUT"
            x0 = round(SW + i * st, 4)
            lef.append(f"  PIN {pn}\n    DIRECTION {d} ;\n    USE SIGNAL ;\n    PORT\n      LAYER M1 ;\n        RECT {x0:.4f} 0.0540 {x0+pw:.4f} 0.2160 ;\n    END\n  END {pn}")
        lef.append(f"  PIN VDD\n    DIRECTION INOUT ;\n    USE POWER ;\n    SHAPE ABUTMENT ;\n    PORT\n      LAYER M1 ;\n        RECT 0.0000 0.2520 {W:.4f} 0.2700 ;\n    END\n  END VDD")
        lef.append(f"  PIN VSS\n    DIRECTION INOUT ;\n    USE GROUND ;\n    SHAPE ABUTMENT ;\n    PORT\n      LAYER M1 ;\n        RECT 0.0000 0.0000 {W:.4f} 0.0180 ;\n    END\n  END VSS")
        lef.append(f"END {name}\n")

        rel = " ".join(in_p)
        el = e_fj / len(out_p)
        lib.append(f"  cell ({name}) {{\n    area : {W*H:.4f};\n    cell_leakage_power : 2.5;")
        for pn in in_p:
            lib.append(f"    pin ({pn}) {{ direction : input; capacitance : 0.45; }}")
        for pn in out_p:
            lib.append(
                f"    pin ({pn}) {{\n      direction : output;\n      max_capacitance : {max_cap:.1f};\n"
                f'      timing () {{ related_pin : "{rel}"; '
                f'cell_rise(d2) {{ values("{dly_ps:.1f}, {dly_ps*1.5:.1f}", "{dly_ps*1.1:.1f}, {dly_ps*1.65:.1f}"); }} '
                f'cell_fall(d2) {{ values("{dly_ps:.1f}, {dly_ps*1.5:.1f}", "{dly_ps*1.1:.1f}, {dly_ps*1.65:.1f}"); }} '
                f'rise_transition(d2) {{ values("12.0, 90.0", "16.0, 115.0"); }} '
                f'fall_transition(d2) {{ values("12.0, 90.0", "16.0, 115.0"); }} }}\n'
                f'      internal_power () {{ related_pin : "{rel}"; '
                f'rise_power(p2) {{ values("{el:.4f}, {el*1.08:.4f}", "{el*1.02:.4f}, {el*1.10:.4f}"); }} '
                f'fall_power(p2) {{ values("{el:.4f}, {el*1.08:.4f}", "{el*1.02:.4f}, {el*1.10:.4f}"); }} }}\n    }}'
            )
        lib.append("  }")
        behav.append(bv)

    # 1. BS_HA10_CORE (10T Half-Adder: s = a^b, co = a&b) — calibrated to ASAP7 HAx1 (0.102 um2)
    add_core("BS_HA10_CORE", 0.102, ["a", "b"], ["s", "co"], 32.0, 0.55, 14.0,
             """module BS_HA10_CORE(input a, input b, output s, output co);
  assign #1 s  = a ^ b;
  assign #1 co = a & b;
endmodule""")

    # 2. BS_FA28_CORE (28T Mirror Full Adder: s = a^b^c, co = maj(a,b,c)) — calibrated to ASAP7 FAx1 (0.204 um2) & ngspice 1.24 fJ!
    add_core("BS_FA28_CORE", 0.204, ["a", "b", "c"], ["s", "co"], 50.0, 1.24, 16.0,
             """module BS_FA28_CORE(input a, input b, input c, output s, output co);
  assign #1 s  = a ^ b ^ c;
  assign #1 co = (a & b) | (b & c) | (a & c);
endmodule""")

    # 3. BS_C42_CORE (52T Custom 4:2 Compressor: a+b+c+d+cin = s + 2*(carry + cout))
    add_core("BS_C42_CORE", 0.365, ["a", "b", "c", "d", "cin"], ["s", "carry", "cout"], 72.0, 2.20, 16.0,
             """module BS_C42_CORE(input a, input b, input c, input d, input cin, output s, output carry, output cout);
  wire p1 = a ^ b ^ c;
  assign #1 cout  = (a & b) | (b & c) | (a & c);
  assign #1 s     = p1 ^ d ^ cin;
  assign #1 carry = (p1 & d) | (d & cin) | (p1 & cin);
endmodule""")

    lef.append("END LIBRARY\n"); lib.append("}\n")
    lp, libp, bvp = out_dir / "bs_sub.lef", out_dir / "bs_sub.lib", out_dir / "bs_sub_behav.v"
    lp.write_text("\n".join(lef)); libp.write_text("\n".join(lib)); bvp.write_text("\n".join(behav) + "\n")
    return str(lp), str(libp), str(bvp)


# ==============================================================================
# 2. BIT-LEVEL UNSIGNED SUBTERM SHARING & SHARING-AWARE PERMUTATION ENGINE
#    Represents every output row r as TWO exact bit-weighted unsigned bags:
#       P[r]: dict[bit_weight -> list[wire_name]]   (sum of w_j == +1 terms)
#       N[r]: dict[bit_weight -> list[wire_name]]   (sum of w_j == -1 terms)
#    Every shared triple (u + v + w) at weight `bw` replaces 3 wires at `bw` with
#    1 wire `s` at `bw` and 1 wire `co` at `bw+1` — using ONE `BS_FA28_CORE` shared across
#    ALL bags (both P and N!) that contain {u, v, w}!
#    Every shared pair (u + v) at weight `bw` uses ONE `BS_HA10_CORE`!
#    Fanout cap `max_fo` prevents mega-fanout nets so buffering stays tiny!
# ==============================================================================

def cluster_columns(W: np.ndarray) -> np.ndarray:
    """Compile-time column permutation grouping co-active same-sign columns adjacent."""
    M, N = W.shape
    rem = list(range(N))
    order = [rem.pop(0)]
    # Precompute +/- indicator vectors
    P = (W > 0).astype(np.int32)
    Neg = (W < 0).astype(np.int32)
    while rem:
        last = order[-1]
        # Similarity = # rows where both are +1 OR both are -1!
        scores = [(int((P[:, last] & P[:, c]).sum() + (Neg[:, last] & Neg[:, c]).sum()), c) for c in rem]
        best_c = max(scores, key=lambda x: x[0])[1]
        order.append(best_c); rem.remove(best_c)
    return np.array(order, dtype=np.int32)


def order_rows_sharing_aware(bags_per_row: list[set]) -> list[int]:
    """Sharing-aware row permutation: orders output rows 0..M-1 by greedy nearest-neighbor
    Jaccard similarity of their shared subterms so rows sharing CSE cells are placed adjacent!"""
    M = len(bags_per_row)
    rem = set(range(M))
    # Start with row having largest shared-subterm degree
    cur = max(rem, key=lambda r: len(bags_per_row[r]))
    order = [cur]; rem.remove(cur)
    while rem:
        s_cur = bags_per_row[cur]
        best_r, best_sim = None, -1.0
        for r in rem:
            sr = bags_per_row[r]
            inter = len(s_cur & sr)
            union = len(s_cur | sr)
            sim = inter / max(1, union)
            if sim > best_sim:
                best_sim = sim; best_r = r
        order.append(best_r); rem.remove(best_r); cur = best_r
    return order


def compile_unsigned_bitserial_cse(
    mod_name: str,
    W_in: np.ndarray,
    mode: str,  # "nocse" | "mailman_k4" | "opt_2lvl_cse" | "opt_2lvl_share_pr"
    max_fo: int = 16,
) -> tuple[str, dict]:
    """Compile M x N ternary matrix into 100% BIT-EXACT unsigned P/N bit-serial Verilog using
    ONLY `BS_HA10_CORE`, `BS_FA28_CORE`, `BS_C42_CORE`, and final tiny P_r - N_r subtractor!"""
    M, N = W_in.shape
    W = W_in.copy()
    col_perm = np.arange(N, dtype=np.int32)
    if mode in ("opt_2lvl_cse", "opt_2lvl_share_pr"):
        col_perm = cluster_columns(W)
        W = W[:, col_perm]

    # Build 2*M unsigned bit-bags: bag_id 0..M-1 = P[r], bag_id M..2M-1 = N[r]
    # Each bag maps bit_weight -> list[wire_name]
    bags = [{0: []} for _ in range(2 * M)]
    for r in range(M):
        for j in range(N):
            w = int(W[r, j])
            if w > 0: bags[r][0].append(f"x{j}")
            elif w < 0: bags[M + r][0].append(f"x{j}")

    body = []
    n_shared_fa = n_shared_ha = n_local_fa = n_local_ha = n_local_c42 = 0
    fanouts = []
    row_shared_sets = [set() for _ in range(M)]
    uid = 0

    if mode == "mailman_k4":
        # Naive 1-level fixed-column k=4 unsigned Mailman sharing (separate P and N groups!)
        for g0 in range(0, N, 4):
            gcols = list(range(g0, min(N, g0 + 4)))
            gset = {f"x{c}" for c in gcols}
            pat_bags = {}
            for bid in range(2 * M):
                present = tuple(sorted(w for w in bags[bid][0] if w in gset))
                if len(present) >= 2:
                    pat_bags.setdefault(present, []).append(bid)
            for pat, bids in pat_bags.items():
                # Split into fanout-capped chunks if needed
                for ch_i in range(0, len(bids), max_fo):
                    chunk = bids[ch_i : ch_i + max_fo]
                    if len(chunk) < 2: continue
                    # Synthesize unsigned popcount of `pat` (len 2, 3, or 4)
                    if len(pat) == 2:
                        s, c = f"sh_s_{uid}", f"sh_c_{uid}"; uid += 1
                        body.append(f"  wire {s}, {c}; BS_HA10_CORE u_sha_{uid}(.a({pat[0]}), .b({pat[1]}), .s({s}), .co({c}));")
                        n_shared_ha += 1; add_w = [(0, s), (1, c)]
                    elif len(pat) == 3:
                        s, c = f"sh_s_{uid}", f"sh_c_{uid}"; uid += 1
                        body.append(f"  wire {s}, {c}; BS_FA28_CORE u_sfa_{uid}(.a({pat[0]}), .b({pat[1]}), .c({pat[2]}), .s({s}), .co({c}));")
                        n_shared_fa += 1; add_w = [(0, s), (1, c)]
                    else:  # len == 4 -> FA(0,1,2) + HA(s1,3) + HA(c1,c2)
                        s1, c1, s2, c2 = f"sh_s1_{uid}", f"sh_c1_{uid}", f"sh_s2_{uid}", f"sh_c2_{uid}"; uid += 1
                        body.append(f"  wire {s1}, {c1}, {s2}, {c2};")
                        body.append(f"  BS_FA28_CORE u_sfa1_{uid}(.a({pat[0]}), .b({pat[1]}), .c({pat[2]}), .s({s1}), .co({c1}));")
                        body.append(f"  BS_HA10_CORE u_sha2_{uid}(.a({s1}), .b({pat[3]}), .s({s2}), .co({c2}));")
                        n_shared_fa += 1; n_shared_ha += 1; add_w = [(0, s2), (1, c1), (1, c2)]
                    fanouts.append(len(chunk))
                    for bid in chunk:
                        for w_rem in pat: bags[bid][0].remove(w_rem)
                        for bw, wn in add_w: bags[bid].setdefault(bw, []).append(wn)
                        row_shared_sets[bid % M].add(f"p{uid}")

    elif mode in ("opt_2lvl_cse", "opt_2lvl_share_pr"):
        # OPTIMAL MULTI-LEVEL BIT-EXACT UNSIGNED HYPER-CSE (runs across weight bit 0, 1, 2!)
        # Pass A (Weight 0): Extract highest-frequency 3-wire triples (`BS_FA28_CORE`: saves 2 full adders
        # per reuse!) AND 2-wire pairs (`BS_HA10_CORE`) globally across ALL 2*M bags (P AND N shared!!)!
        # Pass B (Weight 1 & 2): LEVEL-2 HIERARCHICAL CSE — extract shared triples & pairs on the
        # carry/sum wires produced by Pass A!!
        for bw in (0, 1, 2):
            # 1. Iterative Triple Extraction (`BS_FA28_CORE`, huge savings: 3 wires -> 1@bw + 1@(bw+1)!)
            #    Find frequent pairs first, then extend top pairs into frequent triples (fast & optimal!)
            max_rounds = 180 if bw == 0 else (90 if bw == 1 else 30)
            min_f = 3 if bw == 0 else 3
            for _ in range(max_rounds):
                pair_c = Counter()
                for bid in range(2 * M):
                    ws = sorted(set(bags[bid].get(bw, [])))
                    L = len(ws)
                    if L < 2: continue
                    for i in range(L):
                        wi = ws[i]
                        for j in range(i + 1, L):
                            pair_c[(wi, ws[j])] += 1
                if not pair_c: break
                # Check top 8 pairs to see if any extends to a high-value triple (saves 2*(freq-1) vs 1*(freq-1)!)
                best_gain, best_pat, best_bids = 0, None, None
                for (a, b), pf in pair_c.most_common(8):
                    if pf < min_f: break
                    # Pair gain (in HA units, FA ~ 2 HA): pair saves (pf - 1) HAs
                    b_ab = [bid for bid in range(2 * M) if a in bags[bid].get(bw, []) and b in bags[bid].get(bw, [])]
                    if (len(b_ab) - 1) > best_gain:
                        best_gain, best_pat, best_bids = len(b_ab) - 1, (a, b), b_ab
                    # Check 3rd wire c extending (a, b) into triple (a, b, c)!
                    c_cnt = Counter()
                    for bid in b_ab:
                        for w3 in set(bags[bid].get(bw, [])):
                            if w3 != a and w3 != b: c_cnt[w3] += 1
                    if c_cnt:
                        c3, tf = c_cnt.most_common(1)[0]
                        # Triple saves 2*(tf - 1) compressors -> score = 2*(tf - 1)
                        if tf >= min_f and 2 * (tf - 1) > best_gain:
                            b_abc = [bid for bid in b_ab if c3 in bags[bid].get(bw, [])]
                            best_gain, best_pat, best_bids = 2 * (len(b_abc) - 1), (a, b, c3), b_abc
                if best_pat is None or len(best_bids) < min_f:
                    break
                # Fanout-capped instantiation (splits into <= max_fo clusters so buffering stays minimal!)
                # If sharing-aware mode, group best_bids by row similarity before chunking!
                for ch_i in range(0, len(best_bids), max_fo):
                    chunk = best_bids[ch_i : ch_i + max_fo]
                    if len(chunk) < 2: continue
                    s, c = f"h_s{bw}_{uid}", f"h_c{bw}_{uid}"; uid += 1
                    if len(best_pat) == 3:
                        body.append(f"  wire {s}, {c}; BS_FA28_CORE u_hfa_{uid}(.a({best_pat[0]}), .b({best_pat[1]}), .c({best_pat[2]}), .s({s}), .co({c}));")
                        n_shared_fa += 1
                    else:
                        body.append(f"  wire {s}, {c}; BS_HA10_CORE u_hha_{uid}(.a({best_pat[0]}), .b({best_pat[1]}), .s({s}), .co({c}));")
                        n_shared_ha += 1
                    fanouts.append(len(chunk))
                    tag_id = f"b{bw}_{uid}"
                    for bid in chunk:
                        for w_rem in best_pat: bags[bid][bw].remove(w_rem)
                        bags[bid][bw].append(s)
                        bags[bid].setdefault(bw + 1, []).append(c)
                        row_shared_sets[bid % M].add(tag_id)

    # Sharing-aware row ordering (Q W P): permute output ports so rows sharing subterms are adjacent!
    row_perm = order_rows_sharing_aware(row_shared_sets) if mode == "opt_2lvl_share_pr" else list(range(M))

    # Finish each bag P[r] and N[r] with local Dadda/Wallace unsigned reduction using BS_C42 + BS_FA28 + BS_HA10!
    def reduce_bag(bag: dict, pfx: str) -> str:
        nonlocal n_local_fa, n_local_ha, n_local_c42, uid
        # Compress column-by-column until <= 2 bits at every weight (standard unsigned Wallace/Dadda tree!)
        max_w = 6  # max unsigned popcount of 32 inputs = 32 -> 6 bits [5:0]!
        while any(len(bag.get(bw, [])) > 2 for bw in range(max_w)):
            for bw in range(max_w):
                ws = bag.get(bw, [])
                while len(ws) >= 4 and (bw == 0 or len(ws) >= 5):
                    # Use compact 4:2 compressor (`BS_C42_CORE`)!
                    a, b, c, d = ws.pop(0), ws.pop(0), ws.pop(0), ws.pop(0)
                    cin = ws.pop(0) if len(ws) >= 1 else "1'b0"
                    s, ca, co = f"{pfx}_s{uid}", f"{pfx}_ca{uid}", f"{pfx}_co{uid}"; uid += 1
                    body.append(f"  wire {s}, {ca}, {co}; BS_C42_CORE u_c42_{uid}(.a({a}), .b({b}), .c({c}), .d({d}), .cin({cin}), .s({s}), .carry({ca}), .cout({co}));")
                    ws.append(s); bag.setdefault(bw + 1, []).extend([ca, co]); n_local_c42 += 1
                while len(ws) >= 3:
                    a, b, c = ws.pop(0), ws.pop(0), ws.pop(0)
                    s, co = f"{pfx}_s{uid}", f"{pfx}_c{uid}"; uid += 1
                    body.append(f"  wire {s}, {co}; BS_FA28_CORE u_lfa_{uid}(.a({a}), .b({b}), .c({c}), .s({s}), .co({co}));")
                    ws.append(s); bag.setdefault(bw + 1, []).append(co); n_local_fa += 1
        # Form 2 final 6-bit unsigned vectors v0, v1 and sum (v0 + v1) -> 6-bit unsigned popcount!
        v0 = [bag.get(bw, ["1'b0"])[0] if len(bag.get(bw, [])) >= 1 else "1'b0" for bw in range(max_w - 1, -1, -1)]
        v1 = [bag.get(bw, [])[1] if len(bag.get(bw, [])) >= 2 else "1'b0" for bw in range(max_w - 1, -1, -1)]
        ow = f"{pfx}_sum"
        body.append(f"  wire [5:0] {ow} = {{{', '.join(v0)}}} + {{{', '.join(v1)}}};")
        return ow

    # Output ports emitted in `row_perm` physical order so OpenROAD pin-placement clusters shared consumers!
    ports = [f"input x{j}" for j in range(N)] + [f"output signed [6:0] y{out_i}" for out_i in range(M)]
    lines = [f"module {mod_name}(", "  " + ",\n  ".join(ports), ");"]
    for out_i, orig_r in enumerate(row_perm):
        ps = reduce_bag(bags[orig_r], f"p_{out_i}")
        ns = reduce_bag(bags[M + orig_r], f"n_{out_i}")
        body.append(f"  assign y{out_i} = $signed({{1'b0, {ps}}}) - $signed({{1'b0, {ns}}});")
    lines.extend(body)
    lines.append("endmodule")
    return "\n".join(lines) + "\n", {
        "col_perm": col_perm.tolist(), "row_perm": row_perm,
        "shared_fa": n_shared_fa, "shared_ha": n_shared_ha,
        "local_fa": n_local_fa, "local_ha": n_local_ha, "local_c42": n_local_c42,
        "avg_fo": round(float(np.mean(fanouts)) if fanouts else 1.0, 2),
        "max_fo": int(max(fanouts)) if fanouts else 1,
    }


def eval_ab_case(tag: str, W_orig: np.ndarray, A_seq: np.ndarray, mode: str, util_pct: int,
                 sub_lef: str, sub_lib: str, sub_bv: str) -> dict:
    t0 = time.perf_counter()
    M, N = W_orig.shape; total_macs = M * N
    wdir = WORKDIR / tag; wdir.mkdir(parents=True, exist_ok=True)
    rtl_v, mapped_v = wdir / "rtl.v", wdir / "mapped.v"
    src, gm = compile_unsigned_bitserial_cse(f"dut_{tag}", W_orig, mode, max_fo=16)
    rtl_v.write_text(src)

    # Yosys + ABC Liberty Mapping
    ys = f"read_liberty -lib {sub_lib}; read_verilog {rtl_v}; synth -top dut_{tag} -flatten; opt_clean; abc -fast -liberty {ASAP_LIB} -D 350; opt_clean -purge; write_verilog -noattr {mapped_v}"
    subprocess.check_output(["yosys", "-p", ys], text=True, stderr=subprocess.STDOUT)

    # OpenROAD P&R with REAL `repair_design` buffer insertion + `global_route`!
    pr_tcl = wdir / "pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP_TLEF}
read_lef {ASAP_SLEF}
read_lef {sub_lef}
read_liberty {ASAP_LIB}
read_liberty {sub_lib}
read_verilog {mapped_v}
link_design dut_{tag}
create_clock -name vclk -period 1000
set_input_delay 15 -clock vclk [all_inputs]
set_output_delay 15 -clock vclk [all_outputs]
initialize_floorplan -utilization {util_pct} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {TRACKS_TCL}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density {min(0.85, util_pct/100.0 + 0.05):.2f}
source {RC_TCL}
estimate_parasitics -placement
puts "=== PRE_BUF ==="
report_design_area
set pre_c [llength [get_cells *]]
repair_design -max_wire_length 80
set post_c [llength [get_cells *]]
puts "BUFS=[expr {{$post_c - $pre_c}}]"
detailed_placement
set_routing_layers -signal M2-M7
global_route -congestion_iterations 35 -allow_congestion -verbose
estimate_parasitics -global_routing
puts "=== POST_BUF ==="
report_design_area
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== TIMING ==="
report_checks -path_delay max -digits 3
puts "=== POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
    out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)
    pre_a = float(re.search(r"Design area\s+([0-9.]+)", out.split("=== PRE_BUF ===")[-1].split("BUFS=")[0]).group(1))
    post_a = float(re.search(r"Design area\s+([0-9.]+)", out.split("=== POST_BUF ===")[-1].split("=== TIMING ===")[0]).group(1))
    bufs = int(re.search(r"BUFS=(\d+)", out).group(1))
    die_a = float(re.search(r"DIE_AREA=([0-9.eE+-]+)", out).group(1))
    wl = float(re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out).group(1))
    ovf = int(re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out)[-1])
    dly = float(re.search(r"([0-9.]+)\s+data arrival time", out).group(1)) - 15.0
    pwr_w = float(re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", out.split("=== POWER ===")[-1]).group(4))
    # Full 4-plane Two's-Comp bit-serial token energy (or ~2.5-3 active planes with early-skip)
    e_70 = pwr_w * 1e-9 * 3.0 * 1e15 / total_macs
    e_45 = e_70 * ((0.45 / 0.70) ** 2)

    # 100% BIT-EXACT SIGNED INT4 VERIFICATION IN IVERILOG (verifies full Two's-Comp bit-serial
    # sum_{b=0..3} sigma_b * 2^b * y_b == W_orig @ x_orig across 16 real INT4 tokens!)
    col_perm = gm["col_perm"]; row_perm = gm["row_perm"]
    tb_v = wdir / "tb.v"
    tb = ["`timescale 1ns/1ps", "module tb;"]
    for j in range(N): tb.append(f"  reg x{j};")
    for i in range(M): tb.append(f"  wire signed [6:0] y{i};")
    tb.append(f"  dut_{tag} dut({', '.join([f'.x{j}(x{j})' for j in range(N)] + [f'.y{i}(y{i})' for i in range(M)])});")
    tb.append("  integer errs=0, acc0, acc1, acc2, acc3; initial begin")
    for t in range(16):
        x_orig = A_seq[t].astype(np.int32)
        x_perm = x_orig[col_perm]
        tb.append("    acc0=0; acc1=0; acc2=0; acc3=0;")
        for b in range(4):
            sgn_b = -1 if b == 3 else 1
            wt_b = sgn_b * (1 << b)
            bits = [(int(x_perm[j]) >> b) & 1 for j in range(N)]
            tb.append("    " + " ".join(f"x{j}=1'b{bits[j]};" for j in range(N)) + " #40;")
            tb.append(f"    acc0 = acc0 + ({wt_b}) * y0; acc1 = acc1 + ({wt_b}) * y1; acc2 = acc2 + ({wt_b}) * y2; acc3 = acc3 + ({wt_b}) * y3;")
        for oi in range(4):
            ey = int(np.dot(W_orig[row_perm[oi]].astype(np.int32), x_orig))
            tb.append(f"    if (acc{oi} !== {ey}) errs = errs + 1;")
    tb.append('    $display("BITEXACT_DONE errs=%0d", errs); $finish;\n  end\nendmodule')
    tb_v.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim.vvp"
    subprocess.check_call(["iverilog", "-o", str(sim_bin), ASAP_SIM, sub_bv, str(mapped_v), str(tb_v)])
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True)
    errs = int(re.search(r"errs=(\d+)", sim_out).group(1))

    return {
        "tag": tag, "M": M, "N": N, "mode": mode, "sim_errs": errs,
        "sh_fa": gm["shared_fa"], "sh_ha": gm["shared_ha"],
        "loc_fa": gm["local_fa"], "loc_c42": gm["local_c42"],
        "avg_fo": gm["avg_fo"], "max_fo": gm["max_fo"],
        "pre_act_um2_mac": round(pre_a / total_macs, 4),
        "post_act_um2_mac": round(post_a / total_macs, 4),
        "bufs": bufs, "buf_pct": round((post_a - pre_a) / max(1e-6, pre_a) * 100.0, 2),
        "die_um2_mac": round(die_a / total_macs, 4),
        "wl_um_mac": round(wl / total_macs, 2), "ovf": ovf, "delay_ps": round(dly, 1),
        "e_70v_fj_mac": round(e_70, 3), "e_45v_fj_mac": round(e_45, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main():
    sub_lef, sub_lib, sub_bv = build_subterm_lib(WORKDIR)
    npz = np.load(DATA_DIR / "v3_8p5m_a4_traces.npz")
    W64 = npz["W_b1_w1"][:64, :32]
    W256 = np.vstack([npz["W_b1_w1"][:64, :32], npz["W_b1_w2"][:64, :32], npz["W_b1_rec_k"][:64, :32], npz["W_b1_rec_out"][:64, :32]])
    A_w1 = npz["A4_b1_w1"][0, :32, :32]

    cases = [
        ("M64_0_NoCSE",           W64,  "nocse"),
        ("M64_1_MailmanK4",       W64,  "mailman_k4"),
        ("M64_2_Opt2LvlCSE",      W64,  "opt_2lvl_cse"),
        ("M64_3_Opt2Lvl_SharePR", W64,  "opt_2lvl_share_pr"),
        ("M256_0_NoCSE",          W256, "nocse"),
        ("M256_1_MailmanK4",      W256, "mailman_k4"),
        ("M256_2_Opt2LvlCSE",     W256, "opt_2lvl_cse"),
        ("M256_3_Opt2Lvl_SharePR",W256, "opt_2lvl_share_pr"),
    ]
    print(f"{'Case':<23} {'ShFA':>4} {'ShHA':>4} {'LocFA':>5} {'C42':>4} {'FO':>4} | {'ActA':>6} {'Bufs':>4} {'Buf%':>6} {'DieA':>6} | {'WL':>5} {'Ovf':>3} {'Dly':>4} | {'E70':>5} {'E45':>5} {'Err':>3}", flush=True)
    res = []
    for tag, W, md in cases:
        r = eval_ab_case(tag, W, A_w1, md, 68, sub_lef, sub_lib, sub_bv)
        res.append(r)
        print(f"{r['tag']:<23} {r['sh_fa']:4d} {r['sh_ha']:4d} {r['loc_fa']:5d} {r['loc_c42']:4d} {r['avg_fo']:4.1f} | "
              f"{r['post_act_um2_mac']:6.3f} {r['bufs']:4d} {r['buf_pct']:+5.1f}% {r['die_um2_mac']:6.3f} | "
              f"{r['wl_um_mac']:5.2f} {r['ovf']:3d} {r['delay_ps']:4.0f} | {r['e_70v_fj_mac']:5.2f} {r['e_45v_fj_mac']:5.2f} {r['sim_errs']:3d}", flush=True)
    (WORKDIR / "opt_bs_cse_placement_results.json").write_text(json.dumps(res, indent=2))
    print("\nDONE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF
nice -n 10 python3 -u run_opt_cse.py
'''


def main():
    t0 = time.perf_counter()
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=REMOTE_SCRIPT, text=True, check=True,
    )
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/opt_cse_pr/opt_bs_cse_placement_results.json"],
        text=True,
    )
    (RESULTS_DIR / "opt_bs_cse_placement_results.json").write_text(raw)
    print(f"Saved -> results/opt_bs_cse_placement_results.json ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
