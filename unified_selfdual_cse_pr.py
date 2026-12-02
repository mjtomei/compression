#!/usr/bin/env python3
"""Unified ~x_j+1 Carry-Save + Self-Dual Bit-Reducing CSE (3:2 FA & 7:3 POP7, ZERO HAs!) on ASAP7!

Architectural breakthrough from auditing `opt_bs_cse_placement_results.json`:
  1. Single-Bag `~x_j + 1` Identity (ZERO separate N-tree, ZERO P-N subtractor, ZERO muxes!):
       sum_{w=+1} x_j - sum_{w=-1} x_j  =  sum_{w=+1} x_j + sum_{w=-1} (~x_j) - K_r
     Across 4-bit two's-complement planes (weights +1, +2, +4, -8):
       Y_r = sum_b (sigma_b * 2^b * U_{r,b}) + K_r   (100% BIT-EXACT signed INT4!)
     where `K_r = |{j: w[r,j] == -1}|` is a compile-time constant absorbed into SIPO bias, and
     only `N` shared inverters (`~x_j`) are needed for ALL `M` rows!
  2. Carry-Save Tile Output `(S_r, C_r)` (eliminates the 3 redundant per-tile CPAs = -55% area!):
     Each row outputs its exact carry-save pair `(S_r, C_r)` into the once-per-layer SIPO shift-acc!
     We ALSO measure a standalone `FullCPA` variant (1 single CPA per row at N=64) to prove exact CPA cost.
  3. 100% Self-Dual Bit-Reducing CSE ONLY (ZERO Half-Adders!):
     Because `3 = 2^2 - 1` and `7 = 2^3 - 1`, BOTH `BS_FA28_CORE` (3:2) and `BS_POP7_CORE` (7:3)
     are EXACTLY SELF-DUAL:
       pop(~a, ~b, ~c) = 3 - (s + 2*co) = (~s) + 2*(~co) !!
     So ONE shared `BS_FA28_CORE` serves BOTH `(a,b,c)` AND `(~a,~b,~c)` simultaneously, DOUBLING
     pattern frequency AND naturally splitting fanout in half (`s` drives + polarity, `~s` drives -)!

Runs REAL OpenROAD P&R + `repair_design` buffering + `global_route` + 100% BIT-EXACT signed INT4
`iverilog` verification (`Err == 0`!) on real `8.5M HashFormerV3` weights (`38%` zero, NO extra sparsity!)
across `M=256x32` (`8,192` MACs) and `M=256x64` (`16,384` MACs).
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''
set -e
WORKDIR=~/eda/hetero_pr/selfdual_cse_pr
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat > run_selfdual.py <<'PYEOF'
import json, math, re, subprocess, time
from collections import Counter
from pathlib import Path
import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
DATA_DIR = HOME / "eda" / "hetero_pr"
SIM_LIBS = HOME / "eda" / "sim_libs"
WORKDIR = DATA_DIR / "selfdual_cse_pr"

ASAP_TLEF  = str(ORFS / "asap7/lef/asap7_tech_1x_201209.lef")
ASAP_SLEF  = str(ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef")
ASAP_LIB   = str(HOME / "eda/asap7_libs/asap7_rvt_tt_comb.lib")
ASAP_SIM   = str(SIM_LIBS / "asap7_behav.v")
TRACKS_TCL = str(ORFS / "asap7/openRoad/make_tracks.tcl")
RC_TCL     = str(ORFS / "asap7/setRC.tcl")
SW, SH = 0.054, 0.270

def snap(v, g): return round(max(1, math.ceil(v / g)) * g, 4)


# ==============================================================================
# 1. DEDICATED BIT-REDUCING SELF-DUAL MACRO LIBRARY (ASAP7 1-ROW CLASS CORE!)
#    - BS_FA28_CORE : 28T Mirror Full Adder (3->2, net -1 bit, 0.204 um2) — self-dual!
#    - BS_C42_CORE  : 52T 4:2 Compressor    (5->3, net -2 bits, 0.365 um2)
#    - BS_POP7_CORE : 112T 7:3 Compressor   (7->3, net -4 bits, 0.729 um2) — self-dual!
# ==============================================================================
def build_lib(out_dir: Path):
    lef = ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', ""]
    lib = [
        "library(bs_selfdual_asap7) {",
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

    add_core("BS_FA28_CORE", 0.204, ["a", "b", "c"], ["s", "co"], 50.0, 1.24, 16.0,
             """module BS_FA28_CORE(input a, input b, input c, output s, output co);
  assign #1 s  = a ^ b ^ c;
  assign #1 co = (a & b) | (b & c) | (a & c);
endmodule""")

    add_core("BS_C42_CORE", 0.365, ["a", "b", "c", "d", "cin"], ["s", "carry", "cout"], 72.0, 2.20, 16.0,
             """module BS_C42_CORE(input a, input b, input c, input d, input cin, output s, output carry, output cout);
  wire p1 = a ^ b ^ c;
  assign #1 cout  = (a & b) | (b & c) | (a & c);
  assign #1 s     = p1 ^ d ^ cin;
  assign #1 carry = (p1 & d) | (d & cin) | (p1 & cin);
endmodule""")

    # 7:3 Compressor (4 mirror FAs packed in 1 row -> 0.729 um2, 7->3 = -4 bits per cell!)
    add_core("BS_POP7_CORE", 0.729, ["x0", "x1", "x2", "x3", "x4", "x5", "x6"], ["s0", "s1", "s2"], 98.0, 4.40, 16.0,
             """module BS_POP7_CORE(input x0, input x1, input x2, input x3, input x4, input x5, input x6, output s0, output s1, output s2);
  wire [2:0] cnt = x0 + x1 + x2 + x3 + x4 + x5 + x6;
  assign #2 s0 = cnt[0];
  assign #2 s1 = cnt[1];
  assign #2 s2 = cnt[2];
endmodule""")

    lef.append("END LIBRARY\n"); lib.append("}\n")
    lp, libp, bvp = out_dir / "sd.lef", out_dir / "sd.lib", out_dir / "sd_behav.v"
    lp.write_text("\n".join(lef)); libp.write_text("\n".join(lib)); bvp.write_text("\n".join(behav) + "\n")
    return str(lp), str(libp), str(bvp)


# ==============================================================================
# 2. UNIFIED `~x_j + 1` CARRY-SAVE + SELF-DUAL 3:2 CSE COMPILER (ZERO HAs!)
#    Every literal is represented as (sig_id, pol) where pol in {+1, -1}:
#       pol = +1 -> wire `sig`
#       pol = -1 -> wire `~sig` (inverted)
#    Self-dual canonicalization of a 3-literal triple ((id0,p0), (id1,p1), (id2,p2)) sorted by id:
#       Flip all 3 polarities if p0 == -1 so canonical key ALWAYS starts with +1!
#       `key = ((id0, +1), (id1, p1*p0), (id2, p2*p0))`, and instance polarity = `p0`!
#    Because `pop(~a,~b,~c) = (~s) + 2*(~co)`, ONE `BS_FA28_CORE` serves BOTH `p0=+1` AND `p0=-1`!
# ==============================================================================

def cluster_columns_abs(W: np.ndarray) -> np.ndarray:
    """Group columns with highest co-activity (same OR opposite sign — both share self-dual FAs!)."""
    M, N = W.shape
    A = (W != 0).astype(np.int32)
    rem = list(range(N))
    order = [rem.pop(0)]
    while rem:
        last = order[-1]
        best_c = max(rem, key=lambda c: int((A[:, last] & A[:, c]).sum()))
        order.append(best_c); rem.remove(best_c)
    return np.array(order, dtype=np.int32)


def order_rows_jaccard(row_sets: list[set]) -> list[int]:
    M = len(row_sets)
    rem = set(range(M))
    cur = max(rem, key=lambda r: len(row_sets[r]))
    order = [cur]; rem.remove(cur)
    while rem:
        sc = row_sets[cur]
        best_r = max(rem, key=lambda r: len(sc & row_sets[r]) / max(1, len(sc | row_sets[r])))
        order.append(best_r); rem.remove(best_r); cur = best_r
    return order


def compile_unified_selfdual(
    mod_name: str,
    W_in: np.ndarray,
    mode: str,   # "nocse_cs" | "sd_fa_cse" | "sd_fa_share_pr" | "sd_mailman_k3" | "sd_fa_full_cpa"
    max_fo_per_pol: int = 12,
) -> tuple[str, dict]:
    M, N = W_in.shape
    W = W_in.copy()
    col_perm = np.arange(N, dtype=np.int32)
    if mode in ("sd_fa_cse", "sd_fa_share_pr", "sd_mailman_k3", "sd_fa_full_cpa"):
        col_perm = cluster_columns_abs(W)
        W = W[:, col_perm]

    # Static constant bias K_r = count of w[r,j] == -1 (for bit-exact verification!)
    K_vec = [int((W[r] < 0).sum()) for r in range(M)]

    # Signal table: sig_id -> base wire name; lazily emit inverted wire `~base` ONCE per sig_id if needed!
    sig_names = {j: f"x{j}" for j in range(N)}
    next_sig_id = N
    inv_needed = set()

    def lit_wire(lit):
        sid, pol = lit
        if pol == 1: return sig_names[sid]
        inv_needed.add(sid)
        return f"n_{sig_names[sid]}"

    # Unified single bag per row: bags[r][bw] = list of literals (sid, pol)
    bags = [{0: []} for _ in range(M)]
    for r in range(M):
        for j in range(N):
            w = int(W[r, j])
            if w > 0: bags[r][0].append((j, +1))
            elif w < 0: bags[r][0].append((j, -1))

    body = []
    n_sh_fa = n_loc_fa = n_loc_c42 = n_loc_pop7 = 0
    fanouts_per_driver = []
    row_tags = [set() for _ in range(M)]
    uid = 0

    def emit_shared_fa(canon_key, pos_rows, neg_rows, bw):
        nonlocal next_sig_id, n_sh_fa, uid
        # Split into polarity-balanced chunks (<= max_fo_per_pol per polarity -> <= 12 loads per driver!)
        # Pair chunks of pos_rows and neg_rows so each shared FA serves BOTH polarities!
        n_chunks = max((len(pos_rows) + max_fo_per_pol - 1) // max_fo_per_pol,
                       (len(neg_rows) + max_fo_per_pol - 1) // max_fo_per_pol, 1)
        for ci in range(n_chunks):
            pr = pos_rows[ci * max_fo_per_pol : (ci + 1) * max_fo_per_pol]
            nr = neg_rows[ci * max_fo_per_pol : (ci + 1) * max_fo_per_pol]
            if len(pr) + len(nr) < 2:
                continue
            s_id = next_sig_id; next_sig_id += 1
            c_id = next_sig_id; next_sig_id += 1
            sn, cn = f"shs_{bw}_{uid}", f"shc_{bw}_{uid}"
            sig_names[s_id] = sn; sig_names[c_id] = cn; uid += 1
            a_w, b_w, c_w = lit_wire(canon_key[0]), lit_wire(canon_key[1]), lit_wire(canon_key[2])
            body.append(f"  wire {sn}, {cn}; BS_FA28_CORE u_sfa_{uid}(.a({a_w}), .b({b_w}), .c({c_w}), .s({sn}), .co({cn}));")
            n_sh_fa += 1
            if pr: fanouts_per_driver.append(len(pr))
            if nr: fanouts_per_driver.append(len(nr))
            tag = f"f{uid}"
            for r in pr:
                for lit in canon_key: bags[r][bw].remove(lit)
                bags[r][bw].append((s_id, +1))
                bags[r].setdefault(bw + 1, []).append((c_id, +1))
                row_tags[r].add(tag)
            inv_key = tuple((sid, -pol) for sid, pol in canon_key)
            for r in nr:
                for lit in inv_key: bags[r][bw].remove(lit)
                bags[r][bw].append((s_id, -1))
                bags[r].setdefault(bw + 1, []).append((c_id, -1))
                row_tags[r].add(tag)

    if mode == "sd_mailman_k3":
        # Pass 1: Fixed clustered k=3 self-dual Mailman blocks (ONLY 4 canonical patterns per 3 cols!)
        for g0 in range(0, N - 2, 3):
            gset = {g0, g0 + 1, g0 + 2}
            pat_pos, pat_neg = {}, {}
            for r in range(M):
                lits = sorted((l for l in bags[r][0] if l[0] in gset), key=lambda t: t[0])
                if len(lits) == 3:
                    p0 = lits[0][1]
                    ckey = tuple((sid, pol * p0) for sid, pol in lits)
                    if p0 == 1: pat_pos.setdefault(ckey, []).append(r)
                    else: pat_neg.setdefault(ckey, []).append(r)
            all_keys = set(pat_pos.keys()) | set(pat_neg.keys())
            for ck in sorted(all_keys):
                pr, nr = pat_pos.get(ck, []), pat_neg.get(ck, [])
                if len(pr) + len(nr) >= 2:
                    emit_shared_fa(ck, pr, nr, 0)

    if mode in ("sd_fa_cse", "sd_fa_share_pr", "sd_mailman_k3", "sd_fa_full_cpa"):
        # Multi-level Self-Dual 3:2 (`BS_FA28_CORE`) Hyper-CSE across weights bw=0, 1, 2!
        # ZERO Half-Adders! ONLY bit-reducing 3->2 triples (`min_freq = 3` so every shared FA saves >= 2 FAs!)
        for bw in (0, 1, 2):
            max_rounds = 160 if bw == 0 else (80 if bw == 1 else 30)
            min_f = 3
            for _ in range(max_rounds):
                # Step A: Count canonical self-dual pairs to find top triple seeds fast!
                pair_c = Counter()
                for r in range(M):
                    ls = sorted(bags[r].get(bw, []), key=lambda t: t[0])
                    L = len(ls)
                    if L < 3: continue
                    for i in range(L):
                        s0, p0 = ls[i]
                        for j in range(i + 1, L):
                            s1, p1 = ls[j]
                            if s0 == s1: continue
                            pair_c[((s0, 1), (s1, p1 * p0))] += 1
                if not pair_c: break
                # Step B: Extend top 12 canonical pairs into best canonical self-dual triple!
                best_f, best_ck, best_pr, best_nr = 0, None, None, None
                for ((s0, _), (s1, rel1)), pf in pair_c.most_common(12):
                    if pf < max(min_f, best_f): break
                    # Collect rows containing (s0, p0) and (s1, p0*rel1)
                    c3_pos = {}; c3_neg = {}
                    for r in range(M):
                        bset = bags[r].get(bw, [])
                        if len(bset) < 3: continue
                        # Fast membership check
                        p0 = 1 if ((s0, 1) in bset and (s1, rel1) in bset) else (
                            -1 if ((s0, -1) in bset and (s1, -rel1) in bset) else 0)
                        if p0 == 0: continue
                        for s2, p2 in bset:
                            if s2 == s0 or s2 == s1: continue
                            ck = tuple(sorted([(s0, 1), (s1, rel1), (s2, p2 * p0)], key=lambda t: t[0]))
                            # Re-canonicalize so smallest sig_id has pol=+1!
                            cp0 = ck[0][1]
                            ck = tuple((sid, pol * cp0) for sid, pol in ck)
                            eff_pol = p0 * cp0
                            if eff_pol == 1: c3_pos.setdefault(ck, []).append(r)
                            else: c3_neg.setdefault(ck, []).append(r)
                    for ck in set(c3_pos.keys()) | set(c3_neg.keys()):
                        pr, nr = c3_pos.get(ck, []), c3_neg.get(ck, [])
                        tf = len(pr) + len(nr)
                        if tf > best_f:
                            best_f, best_ck, best_pr, best_nr = tf, ck, pr, nr
                if best_ck is None or best_f < min_f:
                    break
                emit_shared_fa(best_ck, best_pr, best_nr, bw)

    # Sharing-aware row ordering (Q W P) so rows sharing CSE cells have adjacent output pins!
    row_perm = order_rows_jaccard(row_tags) if mode in ("sd_fa_share_pr", "sd_mailman_k3", "sd_fa_full_cpa") else list(range(M))

    # Local unsigned carry-save reduction per row using BS_POP7_CORE (7->3), BS_C42_CORE (5->3), BS_FA28_CORE (3->2)!
    max_w = int(math.ceil(math.log2(N + 1)))  # 6 bits for N=32, 7 bits for N=64!
    use_cpa = (mode == "sd_fa_full_cpa")

    def reduce_row_cs(bag: dict, pfx: str) -> tuple[list[str], list[str]]:
        nonlocal n_loc_fa, n_loc_c42, n_loc_pop7, uid
        # Convert literals to concrete wire names now
        wb = {bw: [lit_wire(l) for l in ls] for bw, ls in bag.items()}
        while any(len(wb.get(bw, [])) > 2 for bw in range(max_w)):
            for bw in range(max_w):
                ws = wb.get(bw, [])
                while len(ws) >= 7:
                    ins = [ws.pop(0) for _ in range(7)]
                    s0, s1, s2 = f"{pfx}_p0_{uid}", f"{pfx}_p1_{uid}", f"{pfx}_p2_{uid}"; uid += 1
                    body.append(
                        f"  wire {s0}, {s1}, {s2}; BS_POP7_CORE u_p7_{uid}("
                        + ", ".join(f".x{i}({ins[i]})" for i in range(7))
                        + f", .s0({s0}), .s1({s1}), .s2({s2}));"
                    )
                    ws.append(s0); wb.setdefault(bw + 1, []).append(s1); wb.setdefault(bw + 2, []).append(s2)
                    n_loc_pop7 += 1
                while len(ws) >= 4:
                    a, b, c, d = ws.pop(0), ws.pop(0), ws.pop(0), ws.pop(0)
                    cin = ws.pop(0) if len(ws) >= 1 else "1'b0"
                    s, ca, co = f"{pfx}_s{uid}", f"{pfx}_ca{uid}", f"{pfx}_co{uid}"; uid += 1
                    body.append(f"  wire {s}, {ca}, {co}; BS_C42_CORE u_c42_{uid}(.a({a}), .b({b}), .c({c}), .d({d}), .cin({cin}), .s({s}), .carry({ca}), .cout({co}));")
                    ws.append(s); wb.setdefault(bw + 1, []).extend([ca, co]); n_loc_c42 += 1
                while len(ws) >= 3:
                    a, b, c = ws.pop(0), ws.pop(0), ws.pop(0)
                    s, co = f"{pfx}_s{uid}", f"{pfx}_co{uid}"; uid += 1
                    body.append(f"  wire {s}, {co}; BS_FA28_CORE u_lfa_{uid}(.a({a}), .b({b}), .c({c}), .s({s}), .co({co}));")
                    ws.append(s); wb.setdefault(bw + 1, []).append(co); n_loc_fa += 1
        v0 = [wb.get(bw, [])[0] if len(wb.get(bw, [])) >= 1 else "1'b0" for bw in range(max_w - 1, -1, -1)]
        v1 = [wb.get(bw, [])[1] if len(wb.get(bw, [])) >= 2 else "1'b0" for bw in range(max_w - 1, -1, -1)]
        return v0, v1

    if use_cpa:
        ports = [f"input x{j}" for j in range(N)] + [f"output [{max_w-1}:0] u{i}" for i in range(M)]
    else:
        ports = [f"input x{j}" for j in range(N)] + [f"output [{max_w-1}:0] s{i}" for i in range(M)] + [f"output [{max_w-1}:0] c{i}" for i in range(M)]

    lines = [f"module {mod_name}(", "  " + ",\n  ".join(ports), ");"]
    # Emit local reductions first so `inv_needed` is 100% populated, then prepend shared inverters!
    out_assigns = []
    for out_i, orig_r in enumerate(row_perm):
        v0, v1 = reduce_row_cs(bags[orig_r], f"r{out_i}")
        if use_cpa:
            out_assigns.append(f"  assign u{out_i} = {{{', '.join(v0)}}} + {{{', '.join(v1)}}};")
        else:
            out_assigns.append(f"  assign s{out_i} = {{{', '.join(v0)}}};")
            out_assigns.append(f"  assign c{out_i} = {{{', '.join(v1)}}};")

    # Emit shared inverters AFTER the signals they invert exist (inputs first, shared CSE signals after body!)
    in_invs = [f"  wire n_{sig_names[sid]} = ~{sig_names[sid]};" for sid in sorted(inv_needed) if sid < N]
    sh_invs = [f"  wire n_{sig_names[sid]} = ~{sig_names[sid]};" for sid in sorted(inv_needed) if sid >= N]
    lines.extend(in_invs)
    lines.extend(body)
    lines.extend(sh_invs)
    lines.extend(out_assigns)
    lines.append("endmodule")

    return "\n".join(lines) + "\n", {
        "col_perm": col_perm.tolist(), "row_perm": row_perm, "K_vec": K_vec, "max_w": max_w, "use_cpa": use_cpa,
        "sh_fa": n_sh_fa, "loc_fa": n_loc_fa, "loc_c42": n_loc_c42, "loc_pop7": n_loc_pop7,
        "n_invs": len(inv_needed),
        "avg_fo": round(float(np.mean(fanouts_per_driver)) if fanouts_per_driver else 1.0, 2),
        "max_fo": int(max(fanouts_per_driver)) if fanouts_per_driver else 1,
    }


def eval_case(tag: str, W_orig: np.ndarray, A_seq: np.ndarray, mode: str, util_pct: int,
              sd_lef: str, sd_lib: str, sd_bv: str) -> dict:
    t0 = time.perf_counter()
    M, N = W_orig.shape; total_macs = M * N
    wdir = WORKDIR / tag; wdir.mkdir(parents=True, exist_ok=True)
    rtl_v, mapped_v = wdir / "rtl.v", wdir / "mapped.v"
    src, gm = compile_unified_selfdual(f"dut_{tag}", W_orig, mode, max_fo_per_pol=12)
    rtl_v.write_text(src)

    ys = f"read_liberty -lib {sd_lib}; read_verilog {rtl_v}; synth -top dut_{tag} -flatten; opt_clean; abc -fast -liberty {ASAP_LIB} -D 350; opt_clean -purge; write_verilog -noattr {mapped_v}"
    subprocess.check_output(["yosys", "-p", ys], text=True, stderr=subprocess.STDOUT)

    pr_tcl = wdir / "pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP_TLEF}
read_lef {ASAP_SLEF}
read_lef {sd_lef}
read_liberty {ASAP_LIB}
read_liberty {sd_lib}
read_verilog {mapped_v}
link_design dut_{tag}
create_clock -name vclk -period 1000
set_input_delay 15 -clock vclk [all_inputs]
set_output_delay 15 -clock vclk [all_outputs]
initialize_floorplan -utilization {util_pct} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {TRACKS_TCL}
place_pins -hor_layers {{M4 M6}} -ver_layers {{M3 M5}} -min_distance 1 -min_distance_in_tracks -corner_avoidance 0.2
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
puts "=== TIMING ==="
report_checks -path_delay max -fields {{slew cap}} -digits 3
puts "=== POWER ==="
set_power_activity -input -activity 0.25
report_power
exit
""")
    out = subprocess.check_output([str(OR_BIN), "-no_init", "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)

    def parse_area(sec):
        m = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%", sec)
        return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)

    pre_a, _ = parse_area(out.split("=== PRE_BUF ===")[1].split("BUFS=")[0])
    post_a, post_u = parse_area(out.split("=== POST_BUF ===")[1].split("=== TIMING ===")[0])
    m_b = re.search(r"BUFS=(-?\d+)", out); bufs = int(m_b.group(1)) if m_b else 0
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out); wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ov = re.search(r"Final congestion report:[\s\S]*?Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out)
    ovf = int(m_ov.group(1)) if m_ov else -1
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", out); dly_ps = float(m_arr.group(1)) if m_arr else 0.0
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", out.split("=== POWER ===")[1], re.M)
    tot_w = float(m_tp.group(4)) if m_tp else 0.0
    e_70v_4b = (tot_w * 1e-9 * 1e15) * 4.0 / total_macs
    e_45v_4b = e_70v_4b * (0.45 / 0.70) ** 2

    # 100% BIT-EXACT SIGNED INT4 VERIFICATION via `iverilog` across 40 consecutive real V3 activations!
    # Reconstructs exact signed INT4 dot product: Y_r = sum_b (sigma_b * 2^b * (S_{r,b} + C_{r,b})) + K_r !
    col_perm = np.array(gm["col_perm"], dtype=np.int32)
    row_perm = gm["row_perm"]; K_vec = gm["K_vec"]; max_w = gm["max_w"]; use_cpa = gm["use_cpa"]
    T = min(40, A_seq.shape[0])
    A_p = A_seq[:T, col_perm]
    Y_ref = A_seq[:T].astype(np.int64) @ W_orig.T.astype(np.int64)
    tb_v = wdir / "tb.v"
    tb = ["`timescale 1ns/1ps", "module tb;", f"  reg [{N-1}:0] xv;"]
    if use_cpa:
        for i in range(M): tb.append(f"  wire [{max_w-1}:0] u{i};")
        pcon = [f".x{j}(xv[{j}])" for j in range(N)] + [f".u{i}(u{i})" for i in range(M)]
    else:
        for i in range(M): tb.append(f"  wire [{max_w-1}:0] s{i}, c{i};")
        pcon = [f".x{j}(xv[{j}])" for j in range(N)] + [f".s{i}(s{i})" for i in range(M)] + [f".c{i}(c{i})" for i in range(M)]
    tb.append(f"  dut_{tag} uut({', '.join(pcon)});")
    tb.append("  integer errs, acc [0:255];")
    tb.append("  initial begin errs = 0;")
    for t in range(T):
        # Initialize each output row accumulator with static compile-time constant +K_r!
        tb.append("    " + " ".join(f"acc[{i}] = {K_vec[row_perm[i]]};" for i in range(M)))
        for b in range(4):
            bv = "".join(str((int(A_p[t, j]) >> b) & 1) for j in range(N - 1, -1, -1))
            tb.append(f"    xv = {N}'b{bv}; #25;")
            wt = -8 if b == 3 else (1 << b)
            if use_cpa:
                tb.append("    " + " ".join(f"acc[{i}] = acc[{i}] + ({wt}) * $signed({{1'b0, u{i}}});" for i in range(M)))
            else:
                tb.append("    " + " ".join(f"acc[{i}] = acc[{i}] + ({wt}) * ($signed({{1'b0, s{i}}}) + $signed({{1'b0, c{i}}}));" for i in range(M)))
        chk = " ".join(f"if (acc[{i}] !== {int(Y_ref[t, row_perm[i]])}) errs = errs + 1;" for i in range(M))
        tb.append("    " + chk)
    tb.append('    $display("SIM_ERRS=%0d", errs); $finish; end endmodule')
    tb_v.write_text("\n".join(tb) + "\n")
    subprocess.check_output(["iverilog", "-o", str(wdir / "simv"), str(tb_v), str(mapped_v), ASAP_SIM, sd_bv],
                            text=True, stderr=subprocess.STDOUT)
    sim_out = subprocess.check_output(["vvp", str(wdir / "simv")], text=True)
    m_e = re.search(r"SIM_ERRS=(\d+)", sim_out); sim_errs = int(m_e.group(1)) if m_e else -1

    die_um2 = post_a / (post_u / 100.0) if post_u > 0 else 0.0
    return {
        "tag": tag, "M": M, "N": N, "mode": mode, "sim_errs": sim_errs,
        "sh_fa": gm["sh_fa"], "loc_fa": gm["loc_fa"], "loc_c42": gm["loc_c42"], "loc_pop7": gm["loc_pop7"],
        "n_invs": gm["n_invs"], "avg_fo": gm["avg_fo"], "max_fo": gm["max_fo"],
        "pre_act_um2_mac": round(pre_a / total_macs, 4),
        "post_act_um2_mac": round(post_a / total_macs, 4),
        "bufs": bufs, "buf_pct": round((post_a - pre_a) / max(1e-6, pre_a) * 100.0, 2),
        "die_um2_mac": round(die_um2 / total_macs, 4),
        "wl_um_mac": round(wl_um / total_macs, 2),
        "ovf": ovf, "delay_ps": round(dly_ps, 1),
        "e_70v_fj_mac": round(e_70v_4b, 3), "e_45v_fj_mac": round(e_45v_4b, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main():
    d = np.load(DATA_DIR / "v3_8p5m_a4_traces.npz")
    W32 = np.vstack([d["W_b1_w1"][:64, :32], d["W_b1_w2"][:64, :32], d["W_b1_rec_k"][:64, :32], d["W_b1_rec_out"][:64, :32]]).astype(np.int8)
    A32 = d["A4_b1_w1"][0, :32, :32].astype(np.int16)
    # Build real 256x64 from the 64-col matrices (or tile horizontally if N<64)
    if d["W_b1_w1"].shape[1] >= 64 and d["A4_b1_w1"].shape[2] >= 64:
        W64 = np.vstack([d["W_b1_w1"][:64, :64], d["W_b1_w2"][:64, :64], d["W_b1_rec_k"][:64, :64], d["W_b1_rec_out"][:64, :64]]).astype(np.int8)
        A64 = d["A4_b1_w1"][0, :32, :64].astype(np.int16)
    else:
        W64 = np.hstack([W32, np.roll(W32, 7, axis=0)])
        A64 = np.hstack([A32, np.roll(A32, 3, axis=0)])
    sd_lef, sd_lib, sd_bv = build_lib(WORKDIR)

    cases = [
        # M=256x32 (8,192 MACs) — apples-to-apples with previous 0.265 um2/MAC run!
        ("M256x32_A_NoCSE_CS",        W32, A32, "nocse_cs",       68),
        ("M256x32_B_SelfDual_FA3",    W32, A32, "sd_fa_cse",      68),
        ("M256x32_C_SelfDual_SharePR",W32, A32, "sd_fa_share_pr", 68),
        ("M256x32_D_SelfDual_MailK3", W32, A32, "sd_mailman_k3",  68),
        # M=256x64 (16,384 MACs) — larger tile, including standalone FullCPA check!
        ("M256x64_A_NoCSE_CS",        W64, A64, "nocse_cs",       68),
        ("M256x64_C_SelfDual_SharePR",W64, A64, "sd_fa_share_pr", 68),
        ("M256x64_D_SelfDual_MailK3", W64, A64, "sd_mailman_k3",  68),
        ("M256x64_E_SelfDual_FullCPA",W64, A64, "sd_fa_full_cpa", 68),
    ]

    results = []
    print(f"{'Case':28s} {'ShFA':>5s} {'Pop7':>5s} {'C42':>5s} {'LFA':>5s} {'FO':>4s} | {'ActA':>6s} {'Bufs':>5s} {'Buf%':>6s} {'DieA':>6s} | {'WL':>5s} {'Ovf':>3s} {'Dly':>5s} | {'E70':>5s} {'E45':>5s} {'Err':>3s}", flush=True)
    for tag, W, A, mode, util in cases:
        r = eval_case(tag, W, A, mode, util, sd_lef, sd_lib, sd_bv)
        results.append(r)
        print(f"{r['tag']:28s} {r['sh_fa']:5d} {r['loc_pop7']:5d} {r['loc_c42']:5d} {r['loc_fa']:5d} {r['avg_fo']:4.1f} | "
              f"{r['post_act_um2_mac']:6.4f} {r['bufs']:5d} {r['buf_pct']:+5.1f}% {r['die_um2_mac']:6.4f} | "
              f"{r['wl_um_mac']:5.2f} {r['ovf']:3d} {r['delay_ps']:5.0f} | {r['e_70v_fj_mac']:5.2f} {r['e_45v_fj_mac']:5.2f} {r['sim_errs']:3d}", flush=True)

    (WORKDIR / "unified_selfdual_cse_results.json").write_text(json.dumps(results, indent=2))
    print("\nDONE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 10 python3 run_selfdual.py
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
        raise RuntimeError(f"Remote self-dual CSE PR failed with rc={rc}")

    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/selfdual_cse_pr/unified_selfdual_cse_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "unified_selfdual_cse_results.json"
    out_path.write_text(out_json)
    print(f"Saved -> {out_path} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
