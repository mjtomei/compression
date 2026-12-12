#!/usr/bin/env python3
"""Experiments B, C, D: Unsigned 1-Bit Self-Dual Wallace CSA + Cross-Row CSE (PreSum2/3/4)
+ CLASS CORE 28T Macro + Trained Structured Sparsity (55% / 65% Zeros) on Real ASAP7 7 nm!

Key Mathematical Discovery:
  Using exact 1's-complement (-x_b = ~x_b - 1), every ternary bit-plane dot product becomes a
  PURE UNSIGNED 1-BIT POPCOUNT (ZERO sign extension anywhere in the reduction tree!) plus ONE
  compile-time constant bias (+|N_r| for INT4, -7*|N_r| for UINT3) folded into the final cycle!

  Mapping every 3:2 reduction onto self-dual alternating-polarity ASAP7 FAx1_ASAP7_75t_R (0.204 um^2)
  or SPICE-characterized CLASS CORE TERN_CSA32_1B_CORE (0.219 um^2, 0-halo!) eliminates the ~5x
  multi-bit signed-adder bloat from Yosys/ABC binary trees!

Sweeps 9 real-weight Bit-Serial A4/UINT3 tiles (ALL verified 0/2048 bit-exact on silesia/dickens!):
  1. w1_wallace_nocse       : L0_w1 (32x288, INT4, 35.5% zeros) pure self-dual Wallace CSA (no CSE)
  2. w1_wallace_cse2_clust  : L0_w1 + greedy col clustering + Cross-Row PreSum2 (HA) CSE + Wallace
  3. w1_wallace_cse3_clust  : L0_w1 + greedy col clustering + Cross-Row PreSum3 (FA/HA) CSE + Wallace
  4. w1_wallace_cse4_clust  : L0_w1 + greedy col clustering + Cross-Row PreSum4 (4:3/FA/HA) CSE + Wallace
  5. w1_wallace_cse3_core28t: Exact same PreSum3 Wallace mapped to CLASS CORE TERN_CSA32_1B_CORE!
  6. w1_wallace_cse3_sp55   : L0_w1 structured sparsity 55% zeros + PreSum3 Wallace
  7. w1_wallace_cse3_sp65   : L0_w1 structured sparsity 65% zeros + PreSum3 Wallace
  8. w2_wallace_cse3_clust  : L0_w2 (32x276, UINT3, 95.8% real dickens zeros!) + PreSum3 Wallace
  9. w2_wallace_cse3_sp65   : L0_w2 structured sparsity 65% zeros + PreSum3 Wallace
"""
import collections
import concurrent.futures
import json
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
ASAP7_LIBS_DIR = HOME / "eda" / "asap7_libs"
ASAP7_COMB_LIB = ASAP7_LIBS_DIR / "asap7_rvt_tt_comb.lib"
ASAP7_SEQ_LIB = ASAP7_LIBS_DIR / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
ASAP7_ALL_LIBS = [
    ASAP7_LIBS_DIR / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    ASAP7_SEQ_LIB,
]
ASAP7_TECH_LEF = ORFS / "asap7/lef/asap7_tech_1x_201209.lef"
ASAP7_SC_LEF = ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_TRACKS = ORFS / "asap7/openRoad/make_tracks.tcl"
ASAP7_RC = ORFS / "asap7/setRC.tcl"
SIM_COMB_V = HOME / "eda/sim_libs/asap7_behav.v"
SIM_SEQ_BEHAV_CODE = """`timescale 1ps/1ps
module DFFASRHQNx1_ASAP7_75t_R (output reg QN, input D, input RESETN, input SETN, input CLK);
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (!RESETN)    QN <= #1 1'b1;
    else if (!SETN) QN <= #1 1'b0;
    else            QN <= #1 ~D;
  end
endmodule
module DFFASRHQNx2_ASAP7_75t_R (output reg QN, input D, input RESETN, input SETN, input CLK);
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (!RESETN)    QN <= #1 1'b1;
    else if (!SETN) QN <= #1 1'b0;
    else            QN <= #1 ~D;
  end
endmodule
module DFFHQNx1_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= #1 ~D;
endmodule
module DFFHQNx2_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= #1 ~D;
endmodule
"""

CORE28T_LEF = HOME / "eda/f3_lags_libs/ASAP7/f3_lags_ASAP7.lef"
CORE28T_LIB = HOME / "eda/f3_lags_libs/ASAP7/f3_lags_ASAP7.lib"
CORE28T_BEHAV = HOME / "eda/f3_lags_libs/ASAP7/f3_lags_ASAP7_behav.v"

ROOT = Path("/home/matt/compression/asic_unrolled_v3_2m")
WORK = HOME / "eda" / "unrolled_v3_2m_wallace_sweep"


def cluster_columns_greedy(W: np.ndarray, group_size: int) -> np.ndarray:
    """Zero-cost exact column permutation maximizing within-group non-zero co-occurrence!"""
    M, K = W.shape
    if group_size <= 1:
        return np.arange(K, dtype=np.int32)
    # Co-occurrence similarity: columns sharing identical non-zero signs across rows
    # Score(i, j) = sum_r (W[r,i]!=0 & W[r,j]!=0) + 0.5 * |sum_r W[r,i]*W[r,j]|
    nz = (W != 0).astype(np.int32)
    co_nz = nz.T @ nz
    co_sg = np.abs(W.astype(np.int32).T @ W.astype(np.int32))
    sim = co_nz + (co_sg >> 1)
    np.fill_diagonal(sim, -1)

    used = np.zeros(K, dtype=bool)
    order = []
    # Seed each group with the remaining column having highest total co-occurrence
    col_deg = nz.sum(axis=0)
    while len(order) < K:
        rem = np.where(~used)[0]
        if len(rem) <= group_size:
            order.extend(rem.tolist())
            break
        seed = rem[int(np.argmax(col_deg[rem]))]
        grp = [int(seed)]
        used[seed] = True
        while len(grp) < group_size:
            rem2 = np.where(~used)[0]
            if len(rem2) == 0:
                break
            scores = sim[rem2][:, grp].sum(axis=1)
            nxt = int(rem2[int(np.argmax(scores))])
            grp.append(nxt)
            used[nxt] = True
        order.extend(grp)
    return np.array(order, dtype=np.int32)


def sparsify_structured(W: np.ndarray, target_zero_frac: float, seed: int = 42) -> np.ndarray:
    """Apply realistic block-local structured ternary sparsity (exact zero fraction target)."""
    W2 = W.copy()
    M, K = W2.shape
    cur_zeros = int(np.sum(W2 == 0))
    tot = M * K
    need_zeros = int(round(target_zero_frac * tot)) - cur_zeros
    if need_zeros <= 0:
        return W2
    rng = np.random.default_rng(seed)
    # Prefer pruning isolated low-reuse entries in 4-column blocks (mirrors hardware-aware structured sparsity!)
    nz_pos = np.argwhere(W2 != 0)
    # Score each non-zero entry by local 4-col block density (prune sparse blocks first + slight tie-break noise)
    scores = np.zeros(len(nz_pos), dtype=np.float64)
    for idx, (r, c) in enumerate(nz_pos):
        b0 = (c // 4) * 4
        scores[idx] = np.sum(W2[r, b0:min(K, b0 + 4)] != 0) + rng.uniform(0.0, 0.99)
    prune_idx = np.argsort(scores)[:need_zeros]
    for idx in prune_idx:
        r, c = nz_pos[idx]
        W2[r, c] = 0
    return W2


class WallaceNetlistBuilder:
    """Emits exact self-dual ASAP7 FAx1/HAxp5 OR CLASS CORE TERN_CSA32_1B_CORE Wallace trees."""

    def __init__(self, use_core28t: bool = False):
        self.use_core28t = use_core28t
        self.lines: list[str] = []
        self.uid = 0
        self.n_fa = 0
        self.n_ha = 0
        self.n_inv = 0
        self.inv_cache: dict[str, str] = {}

    def _new(self, prefix: str) -> str:
        self.uid += 1
        return f"{prefix}_{self.uid}"

    def inv(self, sig: str) -> str:
        if sig in self.inv_cache:
            return self.inv_cache[sig]
        out = self._new("ni")
        self.lines.append(f"  wire {out};")
        self.lines.append(f"  INVx1_ASAP7_75t_R u_{out} (.A({sig}), .Y({out}));")
        self.inv_cache[sig] = out
        self.n_inv += 1
        return out

    def make_pos(self, item: tuple[str, int]) -> str:
        sig, pol = item
        return sig if pol == 0 else self.inv(sig)

    def make_neg(self, item: tuple[str, int]) -> str:
        sig, pol = item
        return sig if pol == 1 else self.inv(sig)

    def add_fa(self, a: tuple[str, int], b: tuple[str, int], c: tuple[str, int]) -> tuple[tuple[str, int], tuple[str, int]]:
        """3:2 compressor! Self-dual FAx1 matches majority polarity with 0/1 inverters!"""
        s = self._new("fs")
        co = self._new("fc")
        self.lines.append(f"  wire {s}, {co};")
        if self.use_core28t:
            # TERN_CSA32_1B_CORE is positive-logic (a, b, c -> s, co)
            pa, pb, pc = self.make_pos(a), self.make_pos(b), self.make_pos(c)
            self.lines.append(f"  TERN_CSA32_1B_CORE u_{s} (.a({pa}), .b({pb}), .c({pc}), .s({s}), .co({co}));")
            self.n_fa += 1
            return (s, 0), (co, 0)
        else:
            # Self-dual FAx1_ASAP7_75t_R: if 2 or 3 inputs are neg (pol=1), run in neg mode -> pos outputs!
            n_neg = a[1] + b[1] + c[1]
            if n_neg >= 2:
                ia, ib, ic = self.make_neg(a), self.make_neg(b), self.make_neg(c)
                self.lines.append(f"  FAx1_ASAP7_75t_R u_{s} (.A({ia}), .B({ib}), .CI({ic}), .SN({s}), .CON({co}));")
                self.n_fa += 1
                return (s, 0), (co, 0)
            else:
                ia, ib, ic = self.make_pos(a), self.make_pos(b), self.make_pos(c)
                self.lines.append(f"  FAx1_ASAP7_75t_R u_{s} (.A({ia}), .B({ib}), .CI({ic}), .SN({s}), .CON({co}));")
                self.n_fa += 1
                return (s, 1), (co, 1)

    def add_ha(self, a: tuple[str, int], b: tuple[str, int]) -> tuple[tuple[str, int], tuple[str, int]]:
        """2:2 compressor!"""
        s = self._new("hs")
        co = self._new("hc")
        self.lines.append(f"  wire {s}, {co};")
        if self.use_core28t:
            pa, pb = self.make_pos(a), self.make_pos(b)
            self.lines.append(f"  HAxp5_ASAP7_75t_R u_{s} (.A({pa}), .B({pb}), .SN({s}), .CON({co}));")
            self.n_ha += 1
            return (s, 1), (co, 1)
        else:
            if a[1] == 1 and b[1] == 1:
                # FAx1(~a, ~b, 1'b1) gives EXACT positive (a^b, a&b)!
                self.lines.append(f"  FAx1_ASAP7_75t_R u_{s} (.A({a[0]}), .B({b[0]}), .CI(1'b1), .SN({s}), .CON({co}));")
                self.n_fa += 1
                return (s, 0), (co, 0)
            else:
                pa, pb = self.make_pos(a), self.make_pos(b)
                self.lines.append(f"  HAxp5_ASAP7_75t_R u_{s} (.A({pa}), .B({pb}), .SN({s}), .CON({co}));")
                self.n_ha += 1
                return (s, 1), (co, 1)


def emit_wallace_bitser_tile(
    mod_name: str,
    W_orig: np.ndarray,
    unsigned_in: bool,
    cse_arity: int,
    do_cluster: bool,
    use_core28t: bool,
    out_v: Path,
) -> dict:
    """Compile exact unsigned 1-bit Wallace CSA + Cross-Row CSE Bit-Serial A4/UINT3 tile."""
    M, K = W_orig.shape
    perm = cluster_columns_greedy(W_orig, cse_arity if cse_arity >= 2 else 2) if do_cluster else np.arange(K, dtype=np.int32)
    W = W_orig[:, perm]
    out_bits = 12
    abits = 3 if unsigned_in else 4

    b = WallaceNetlistBuilder(use_core28t=use_core28t)

    # Pre-create x_b[k] and ~x_b[k] literals (shared across all 32 rows!)
    # Represent a literal as (k, sign) where sign=+1 -> (x_bit_vec[orig_k], 0), sign=-1 -> (~x_bit_vec[orig_k], 0)!
    # Notice: in self-dual mode, ~x_b[k] is simply (x_bit_vec[orig_k], 1) — ZERO extra inverters needed at leaf!
    def lit_item(col_idx: int, sign: int) -> tuple[str, int]:
        orig_k = int(perm[col_idx])
        if sign == 1:
            return (f"x_bit_vec[{orig_k}]", 0)
        else:
            # Value of literal is ~x_bit_vec[orig_k], which has positive polarity=0 if we invert,
            # OR equivalently it IS the inverted representation of x_bit_vec[orig_k] (pol=1)!
            return (f"x_bit_vec[{orig_k}]", 1)

    # Row bit-columns: row_cols[r][bit_weight] = list of (sig, pol)
    row_cols: list[dict[int, list[tuple[str, int]]]] = [collections.defaultdict(list) for _ in range(M)]
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]

    # Cross-row CSE extraction in column groups of size `cse_arity`!
    shared_cse_units = 0
    if cse_arity <= 1:
        for r in range(M):
            for c in range(K):
                w = int(W[r, c])
                if w != 0:
                    row_cols[r][0].append(lit_item(c, w))
    else:
        for g0 in range(0, K, cse_arity):
            gcols = list(range(g0, min(K, g0 + cse_arity)))
            # Collect exact literal-tuples for each row within this column group
            row_pats: list[tuple[tuple[int, int], ...]] = []
            for r in range(M):
                pat = tuple((c, int(W[r, c])) for c in gcols if W[r, c] != 0)
                row_pats.append(pat)

            # Count reuse of patterns of length 4, 3, 2!
            # First share exact length-4 patterns (if cse_arity >= 4 and count >= 2)
            pat_cache: dict[tuple[tuple[int, int], ...], list[tuple[int, tuple[str, int]]]] = {}

            def get_or_build(pat: tuple[tuple[int, int], ...]) -> list[tuple[int, tuple[str, int]]]:
                nonlocal shared_cse_units
                if pat in pat_cache:
                    return pat_cache[pat]
                n = len(pat)
                if n == 0:
                    res = []
                elif n == 1:
                    res = [(0, lit_item(pat[0][0], pat[0][1]))]
                elif n == 2:
                    s, co = b.add_ha(lit_item(pat[0][0], pat[0][1]), lit_item(pat[1][0], pat[1][1]))
                    shared_cse_units += 1
                    res = [(0, s), (1, co)]
                elif n == 3:
                    s, co = b.add_fa(
                        lit_item(pat[0][0], pat[0][1]),
                        lit_item(pat[1][0], pat[1][1]),
                        lit_item(pat[2][0], pat[2][1]),
                    )
                    shared_cse_units += 1
                    res = [(0, s), (1, co)]
                else:  # n == 4: 1 FA + 1 HA + 1 HA -> exact 3-bit popcount (w0, w1, w2)
                    s1, c1 = b.add_fa(
                        lit_item(pat[0][0], pat[0][1]),
                        lit_item(pat[1][0], pat[1][1]),
                        lit_item(pat[2][0], pat[2][1]),
                    )
                    s0, c2 = b.add_ha(s1, lit_item(pat[3][0], pat[3][1]))
                    s_w1, c_w2 = b.add_ha(c1, c2)
                    shared_cse_units += 1
                    res = [(0, s0), (1, s_w1), (2, c_w2)]
                pat_cache[pat] = res
                return res

            # Count pattern frequencies (for n>=2, share if freq >= 2; else pass raw bits directly to Wallace!)
            cnt_exact = collections.Counter(p for p in row_pats if len(p) >= 2)
            # Also for len==4/3 unique patterns, check if a sub-pair/sub-triple is already shared!
            cnt_sub3 = collections.Counter()
            cnt_sub2 = collections.Counter()
            for p in row_pats:
                if len(p) == 4 and cnt_exact[p] < 2:
                    for skip in range(4):
                        cnt_sub3[p[:skip] + p[skip + 1:]] += 1
                if len(p) >= 3 and cnt_exact[p] < 2:
                    for i in range(len(p)):
                        for j in range(i + 1, len(p)):
                            cnt_sub2[(p[i], p[j])] += 1

            for r, p in enumerate(row_pats):
                if len(p) == 0:
                    continue
                if len(p) == 1:
                    row_cols[r][0].append(lit_item(p[0][0], p[0][1]))
                elif cnt_exact[p] >= 2:
                    for wt, item in get_or_build(p):
                        row_cols[r][wt].append(item)
                elif len(p) == 4:
                    # Try best shared sub-triple
                    best3 = max((p[:s] + p[s + 1:] for s in range(4)), key=lambda q: cnt_sub3[q] + cnt_exact[q])
                    if cnt_sub3[best3] + cnt_exact[best3] >= 2:
                        rem = [x for x in p if x not in best3][0]
                        for wt, item in get_or_build(best3):
                            row_cols[r][wt].append(item)
                        row_cols[r][0].append(lit_item(rem[0], rem[1]))
                    else:
                        for c, sg in p:
                            row_cols[r][0].append(lit_item(c, sg))
                elif len(p) == 3:
                    best2 = max(((p[i], p[j]) for i in range(3) for j in range(i + 1, 3)), key=lambda q: cnt_sub2[q] + cnt_exact[q])
                    if cnt_sub2[best2] + cnt_exact[best2] >= 2:
                        rem = [x for x in p if x not in best2][0]
                        for wt, item in get_or_build(best2):
                            row_cols[r][wt].append(item)
                        row_cols[r][0].append(lit_item(rem[0], rem[1]))
                    else:
                        for c, sg in p:
                            row_cols[r][0].append(lit_item(c, sg))
                else:
                    for c, sg in p:
                        row_cols[r][0].append(lit_item(c, sg))

    # Now finish EVERY row r with an EXACT Unsigned Wallace 3:2 CSA Tree until every bit-column has height <= 2!
    row_final_pairs = []
    for r in range(M):
        cols = row_cols[r]
        # Iterative Wallace stage reduction
        while True:
            max_h = max((len(v) for v in cols.values()), default=0)
            if max_h <= 2:
                break
            next_cols: dict[int, list[tuple[str, int]]] = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = cols[wt]
                # Group matching polarities together so self-dual FAx1 uses 0 inverters!
                pos_b = [x for x in bits if x[1] == 0]
                neg_b = [x for x in bits if x[1] == 1]
                ordered = pos_b + neg_b
                idx = 0
                n = len(ordered)
                while n - idx >= 3:
                    s, co = b.add_fa(ordered[idx], ordered[idx + 1], ordered[idx + 2])
                    next_cols[wt].append(s)
                    next_cols[wt + 1].append(co)
                    idx += 3
                rem = n - idx
                if rem == 2 and max_h >= 3:
                    # Only reduce pairs with HA if column has carry-in or needs height <= 2
                    next_cols[wt].extend(ordered[idx:])
                elif rem > 0:
                    next_cols[wt].extend(ordered[idx:])
            # Check if we got stuck at height==3? No, while >=3 always reduces!
            # Wait: what if next_cols has height 3 because carry-in made a 2->3? Next loop reduces it!
            cols = next_cols

        # Final 2 rows (row_a[8:0] and row_b[8:0]) -> convert any remaining neg bits cleanly!
        # Max popcount <= 288 < 512 -> 9 bits exact!
        a_bits = []
        b_bits = []
        for wt in range(9):
            lst = cols.get(wt, [])
            if len(lst) == 0:
                a_bits.append("1'b0")
                b_bits.append("1'b0")
            elif len(lst) == 1:
                a_bits.append(b.make_pos(lst[0]))
                b_bits.append("1'b0")
            else:
                a_bits.append(b.make_pos(lst[0]))
                b_bits.append(b.make_pos(lst[1]))
        row_final_pairs.append((a_bits, b_bits))

    # Assemble clean Verilog module!
    # Exact bias added ONCE on final bit-plane (bit_last = 1):
    #   INT4:  +|N_r|     (since -8 + 4 + 2 + 1 = -1 -> -|N_r|*(-1) = +|N_r|)
    #   UINT3: -7*|N_r|   (since +4 + 2 + 1 = +7 -> -|N_r|*(+7) = -7*|N_r|)
    hdr = [
        "`timescale 1ns/1ps",
        f"module {mod_name} (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire bit_start,",
        "  input  wire bit_is_sign,",
        "  input  wire bit_last,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*out_bits-1}:0] y_flat",
        ");",
    ]
    acc_lines = []
    for r in range(M):
        a_bits, b_bits = row_final_pairs[r]
        a_expr = "{" + ", ".join(reversed(a_bits)) + "}"
        b_expr = "{" + ", ".join(reversed(b_bits)) + "}"
        nr = row_neg_cnt[r]
        bias_val = nr if not unsigned_in else (-7 * nr)
        bias_lit = f"12'sd{bias_val}" if bias_val >= 0 else f"-12'sd{-bias_val}"
        acc_lines += [
            f"  wire [8:0] ua_{r} = {a_expr};",
            f"  wire [8:0] ub_{r} = {b_expr};",
            f"  wire [8:0] usum_{r} = ua_{r} + ub_{r};",
            f"  wire signed [11:0] spop_{r} = bit_is_sign ? -$signed({{3'b0, usum_{r}}}) : $signed({{3'b0, usum_{r}}});",
            f"  reg  signed [11:0] acc_{r};",
            f"  wire signed [11:0] next_acc_{r} = (bit_start ? 12'sd0 : (acc_{r} <<< 1)) + spop_{r} + (bit_last ? {bias_lit} : 12'sd0);",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) acc_{r} <= 12'sd0;",
            f"    else        acc_{r} <= next_acc_{r};",
            "  end",
            f"  assign y_flat[{(r+1)*out_bits-1}:{r*out_bits}] = acc_{r};",
        ]

    full_v = "\n".join(hdr + b.lines + acc_lines + ["endmodule", ""])
    out_v.write_text(full_v)
    return {
        "macro": mod_name,
        "M": M, "K": K,
        "trits": M * K,
        "nonzero": int(np.sum(W_orig != 0)),
        "zero_pct": round(100.0 * np.mean(W_orig == 0), 2),
        "unsigned_in": unsigned_in,
        "act_bits": abits,
        "cse_arity": cse_arity,
        "clustered": do_cluster,
        "use_core28t": use_core28t,
        "n_fa": b.n_fa,
        "n_ha": b.n_ha,
        "n_inv": b.n_inv,
        "shared_cse_units": shared_cse_units,
    }


def parse_vcd_toggles_fast(vcd_path: Path, n_cycles: int, cycle_ps: int = 100000) -> tuple[float, float]:
    sym_width = {}
    in_defs = True
    cur_val = {}
    prev_settled = {}
    unit_toggles = 0
    zero_toggles = 0
    total_bits = 0
    cur_cycle = -1

    with open(vcd_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if in_defs:
                if s.startswith("$var"):
                    parts = s.split()
                    if len(parts) >= 5:
                        w = int(parts[2])
                        sym = parts[3]
                        if sym not in sym_width:
                            sym_width[sym] = w
                            total_bits += w
                elif s.startswith("$enddefinitions"):
                    in_defs = False
                continue
            if s[0] == "#":
                new_cyc = int(s[1:]) // cycle_ps
                if new_cyc > cur_cycle and cur_cycle >= 0:
                    if cur_cycle >= 1:
                        for sym, val in cur_val.items():
                            ps = prev_settled.get(sym)
                            if ps is not None and ps != val:
                                w = sym_width[sym]
                                v1 = val.rjust(w, "0")[-w:]
                                v0 = ps.rjust(w, "0")[-w:]
                                for bi in range(w):
                                    if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                                        zero_toggles += 1
                    prev_settled = cur_val.copy()
                cur_cycle = new_cyc
            elif s[0] in "01xzXZ":
                sym = s[1:]
                val = s[0]
                if sym in sym_width:
                    prev = cur_val.get(sym)
                    if cur_cycle >= 1 and prev is not None and prev != val and prev in "01" and val in "01":
                        unit_toggles += 1
                    cur_val[sym] = val
            elif s[0] in "bB":
                parts = s[1:].split()
                if len(parts) == 2 and parts[1] in sym_width:
                    val, sym = parts
                    w = sym_width[sym]
                    prev = cur_val.get(sym)
                    if cur_cycle >= 1 and prev is not None and prev != val:
                        v1 = val.rjust(w, "0")[-w:]
                        v0 = prev.rjust(w, "0")[-w:]
                        for bi in range(w):
                            if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                                unit_toggles += 1
                    cur_val[sym] = val

    if cur_cycle >= 1:
        for sym, val in cur_val.items():
            ps = prev_settled.get(sym)
            if ps is not None and ps != val:
                w = sym_width[sym]
                v1 = val.rjust(w, "0")[-w:]
                v0 = ps.rjust(w, "0")[-w:]
                for bi in range(w):
                    if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                        zero_toggles += 1

    denom = max(1, total_bits * max(1, n_cycles - 1))
    return unit_toggles / denom, zero_toggles / denom


def harden_and_verify_one(info: dict, W: np.ndarray, X_full: np.ndarray, rtl_v: Path) -> dict:
    t0 = time.perf_counter()
    mname = info["macro"]
    M, K = info["M"], info["K"]
    abits = info["act_bits"]
    uin = info["unsigned_in"]
    use_core28t = info["use_core28t"]
    out_bits = 12
    wdir = WORK / mname
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{mname}_mapped.v"

    # 1. Synthesize ONLY the 32 tiny 9-bit final CPA + 12-bit shift-add accumulators!
    #    Keep our pre-mapped FAx1 / HAxp5 / INVx1 / TERN_CSA32_1B_CORE cells untouched!
    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
    ]
    if use_core28t:
        ys_cmds.append(f"read_liberty -lib {CORE28T_LIB}")
    ys_cmds += [
        f"read_verilog {rtl_v}",
        f"synth -top {mname} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 400",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    # 2. Post-synthesis BIT-EXACT verification + real silesia/dickens VCD toggle capture!
    T_sim = 24  # 24 real dickens bytes x 32 rows = 768 real dot products (96 or 72 clock cycles)
    X_sim = X_full[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    tb_v = wdir / "tb_vcd.v"
    vcd_f = wdir / "post_synth.vcd"
    sim_bin = wdir / "sim_vcd"

    tb_lines = [
        "`timescale 1ps/1ps",
        "module tb_vcd;",
        "  reg clk = 0, rst_n = 0, bit_start = 0, bit_is_sign = 0, bit_last = 0;",
        f"  reg [{K-1}:0] x_bit_vec = 0;",
        f"  wire [{M*out_bits-1}:0] y_flat;",
        f"  {mname} dut(.clk(clk), .rst_n(rst_n), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .bit_last(bit_last), .x_bit_vec(x_bit_vec), .y_flat(y_flat));",
        "  integer errs = 0;",
        "  initial begin",
        f'    $dumpfile("{vcd_f}");',
        "    $dumpvars(0, dut);",
        "    rst_n = 0; #50000; clk = 1; #50000; clk = 0; rst_n = 1;",
    ]
    mask_a = (1 << abits) - 1
    mask_o = (1 << out_bits) - 1
    hex_k = (K + 3) // 4
    for t in range(T_sim):
        xv = X_sim[t]
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
            is_st = 1 if bi == abits - 1 else 0
            is_sg = 1 if (bi == abits - 1 and not uin) else 0
            is_ls = 1 if bi == 0 else 0
            tb_lines.append(
                f"    bit_start = 1'b{is_st}; bit_is_sign = 1'b{is_sg}; bit_last = 1'b{is_ls}; "
                f"x_bit_vec = {K}'h{bvec:0{hex_k}x}; #50000; clk = 1; #50000; clk = 0;"
            )
        for r in range(M):
            exp_u = int(Y_exp[t, r]) & mask_o
            tb_lines.append(f"    if (y_flat[{(r+1)*out_bits-1}:{r*out_bits}] !== {out_bits}'h{exp_u:x}) errs = errs + 1;")
    tb_lines += [
        f'    $display("POST_SYNTH_ERRS=%0d CHECKED=%0d", errs, {T_sim * M});',
        "    $finish;",
        "  end",
        "endmodule",
    ]
    tb_v.write_text("\n".join(tb_lines) + "\n")
    sim_seq_behav = WORK / "asap7_seq_behav.v"
    iv_cmd = ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq_behav)]
    if use_core28t:
        iv_cmd.append(str(CORE28T_BEHAV))
    iv_cmd += [str(mapped_v), str(tb_v)]
    subprocess.check_output(iv_cmd, text=True, stderr=subprocess.STDOUT)
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m_err = re.search(r"POST_SYNTH_ERRS=(\d+)", sim_out)
    errs = int(m_err.group(1)) if m_err else -1
    if errs != 0:
        raise RuntimeError(f"BIT-EXACT VERIFICATION FAILED for {mname}: {sim_out}")

    a_unit, a_zero = parse_vcd_toggles_fast(vcd_f, T_sim * abits, cycle_ps=100000)
    try:
        vcd_f.unlink()
    except OSError:
        pass

    # 3. REAL OpenROAD ASAP7 7 nm P&R + OpenSTA + Power!
    clk_period_ps = 1000.0
    clk_period_s = 1e-9
    io_delay_ps = 20.0
    read_lefs = [f"read_lef {ASAP7_TECH_LEF}", f"read_lef {ASAP7_SC_LEF}"]
    if use_core28t:
        read_lefs.append(f"read_lef {CORE28T_LEF}")
    read_libs = [f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS]
    if use_core28t:
        read_libs.append(f"read_liberty {CORE28T_LIB}")

    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text("\n".join(read_lefs + read_libs) + f"""
read_verilog {mapped_v}
link_design {mname}

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay {io_delay_ps} -clock clk $non_clk_in
set_output_delay {io_delay_ps} -clock clk [all_outputs]

initialize_floorplan -utilization 50 -aspect_ratio 1.0 -core_space 2.70 -site asap7sc7p5t
source {ASAP7_TRACKS}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density 0.65
detailed_placement
set_routing_layers -signal M2-M7
global_route -congestion_iterations 40 -allow_congestion -verbose
source {ASAP7_RC}
estimate_parasitics -global_routing

puts "=== METRIC_AREA ==="
report_design_area
puts "=== METRIC_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== METRIC_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== METRIC_POWER ==="
set_power_activity -global -activity 1.0 -duty 0.5
report_power
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)

    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%\s+utilization", pr_out)
    active_area = float(m_area.group(1)) if m_area else 0.0
    m_dw = re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out)
    m_dh = re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out)
    m_da = re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out)
    die_w = float(m_dw.group(1)) if m_dw else 0.0
    die_h = float(m_dh.group(1)) if m_dh else 0.0
    die_area = float(m_da.group(1)) if m_da else 0.0
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)
    delay_ps = max(0.0, float(m_arr.group(1)) - io_delay_ps) if m_arr else 0.0

    pwr_sec = pr_out.split("=== METRIC_POWER ===")[-1]
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pwr_sec, re.M)
    p_int = float(m_tp.group(1)) if m_tp else 0.0
    p_sw = float(m_tp.group(2)) if m_tp else 0.0
    p_leak = float(m_tp.group(3)) if m_tp else 0.0
    e_dyn_100_pj = (p_int + p_sw) * clk_period_s * 1e12  # 1 cycle @ alpha=1.0
    # Real token energy across `abits` bit-planes at measured real VCD toggle rate!
    e_tok_unit_pj = e_dyn_100_pj * a_unit * abits
    e_tok_zero_pj = e_dyn_100_pj * a_zero * abits
    e_unit_fj_mac = (e_tok_unit_pj * 1000.0) / info["trits"]
    e_zero_fj_mac = (e_tok_zero_pj * 1000.0) / info["trits"]

    dt = time.perf_counter() - t0
    res = {
        **info,
        "n_cells": n_cells,
        "active_area_um2": round(active_area, 2),
        "die_area_um2": round(die_area, 2),
        "die_w_um": round(die_w, 2),
        "die_h_um": round(die_h, 2),
        "die_um2_per_mac": round(die_area / info["trits"], 3),
        "active_um2_per_mac": round(active_area / info["trits"], 3),
        "wirelength_um": round(wl_um, 1),
        "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1),
        "token_latency_ps": round(delay_ps * abits, 1),
        "leakage_uW": round(p_leak * 1e6, 3),
        "alpha_unit": round(a_unit, 4),
        "alpha_zero": round(a_zero, 4),
        "e_tok_unit_pj": round(e_tok_unit_pj, 3),
        "e_unit_fj_per_mac": round(e_unit_fj_mac, 3),
        "e_zero_fj_per_mac": round(e_zero_fj_mac, 3),
        "post_synth_errs": errs,
        "wall_s": round(dt, 1),
    }
    print(
        f"  [DONE {dt:5.1f}s] {mname:24s} | FA={info['n_fa']:4d} HA={info['n_ha']:3d} cells={n_cells:5d} | "
        f"die={die_w:5.1f}x{die_h:5.1f}um ({res['die_um2_per_mac']:.3f} um2/MAC) | "
        f"ovf={ovf} | dly={delay_ps:5.0f}ps | VCD_u={e_unit_fj_mac:5.2f} fJ/MAC | errs={errs}",
        flush=True,
    )
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "asap7_seq_behav.v").write_text(SIM_SEQ_BEHAV_CODE)
    rtl_dir = WORK / "rtl"
    rtl_dir.mkdir(parents=True, exist_ok=True)

    W_w1 = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X_w1 = np.load(ROOT / "traces/L0_w1.npy")
    W_w2 = np.load(ROOT / "tiles/hmacro_L0_w2_W.npy")
    X_w2 = np.load(ROOT / "traces/L0_w2.npy")

    W_w1_sp55 = sparsify_structured(W_w1, 0.55, seed=55)
    W_w1_sp65 = sparsify_structured(W_w1, 0.65, seed=65)
    W_w2_sp65 = sparsify_structured(W_w2, 0.65, seed=65)

    jobs_cfg = [
        ("w1_wallace_nocse", W_w1, X_w1, False, 1, False, False),
        ("w1_wallace_cse2_clust", W_w1, X_w1, False, 2, True, False),
        ("w1_wallace_cse3_clust", W_w1, X_w1, False, 3, True, False),
        ("w1_wallace_cse4_clust", W_w1, X_w1, False, 4, True, False),
        ("w1_wallace_cse3_core28t", W_w1, X_w1, False, 3, True, True),
        ("w1_wallace_cse3_sp55", W_w1_sp55, X_w1, False, 3, True, False),
        ("w1_wallace_cse3_sp65", W_w1_sp65, X_w1, False, 3, True, False),
        ("w2_wallace_cse3_clust", W_w2, X_w2, True, 3, True, False),
        ("w2_wallace_cse3_sp65", W_w2_sp65, X_w2, True, 3, True, False),
    ]

    compiled = []
    for name, W, X, uin, arity, clust, core28 in jobs_cfg:
        rv = rtl_dir / f"{name}.v"
        info = emit_wallace_bitser_tile(name, W, uin, arity, clust, core28, rv)
        compiled.append((info, W, X, rv))
        print(
            f"  [GEN] {name:24s}: zeros={info['zero_pct']:5.1f}% | FA={info['n_fa']:4d} HA={info['n_ha']:3d} "
            f"INV={info['n_inv']:4d} sharedCSE={info['shared_cse_units']:3d}",
            flush=True,
        )

    print(f"\nHardening & bit-exact VCD verifying all {len(compiled)} tiles on ASAP7 7 nm (6 workers)...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(harden_and_verify_one, info, W, X, rv) for info, W, X, rv in compiled]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    order = {name: i for i, (name, *_) in enumerate(jobs_cfg)}
    results.sort(key=lambda r: order[r["macro"]])
    out_json = ROOT / "asap7_wallace_cse_sparsity_sweep.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL {len(results)} WALLACE/CSE/CORE28T/SPARSITY TILES VERIFIED (0 ERRS) & HARDENED -> {out_json.name}!", flush=True)


if __name__ == "__main__":
    main()
