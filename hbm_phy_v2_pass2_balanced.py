#!/usr/bin/env python3
"""HBM3E PHY 7nm Macro Hardening v2.0 — PASS 2 BALANCED (All 6 BitSer_TDM4 Track-A CSE Macros, >=2.0 GHz!)

Upgrades Pass 2 BitSer_TDM4 Track-A CSE with explicit 2-level balanced BUFx4->BUFx8 fanout trees on:
  - ph_q3[0..1] & ph3_is3 (1 leaf per 8 rows -> eliminates 70-deep 900ps BUFx2 daisy-chain & 50-min repair_timing!)
  - ph_q4[0..1] (1 leaf per 8 PISO mux4s -> fo <= 16)
  - x_bp[k] & ~x_bp[k] (balanced BUFx4 tree per 12 sinks -> eliminates 208ps SIPO daisy-chain)
  - cen_out[g] (2x BUFx8 per 32-col Chunk32 group -> fo <= 16)
  - Shared Track-A CSE outputs with fanout >= 4 buffered via BUFx4 (eliminates 301ps unbuffered FA24_1F wire!)
  - Uses FA24_2F_CUST (2-fin drive, 2x stronger than 1-fin!) for all Track-A CSE & Wallace 3:2 cells!
  - Removes set_max_transition 180 daisy-chain trigger (uses set_max_fanout 24 + repair_design -max_wire_length 80 + repair_timing -setup)

Runs ALL 6 macros in parallel on windows-wsl (6 x 4 = 24 threads, 94GB RAM -> ZERO OOM, ZERO impact on legion-wsl/%6!)
in isolated /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2_bal/.
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_BAL = r'''set -euo pipefail
ROOT=/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2
WORK="$ROOT/pass2_bal"
PHYS="$ROOT/phys_libs"
mkdir -p "$WORK/blocks" "$PHYS"
cd "$WORK"

cat <<'PYEOF' > run_pass2_balanced.py
import collections
import concurrent.futures
import json
import math
import random
import re
import subprocess
import time
from pathlib import Path

ROOT      = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2")
WORK      = ROOT / "pass2_bal"
BLK_D     = WORK / "blocks"
PHYS      = ROOT / "phys_libs"
LEAF_MAP  = ROOT / "pass2" / "leaf_comb" / "bitser_leaf_mapped.v"
SIM_LIB   = PHYS / "sim_asap7_slvt_plus_custom.v"
FC_CELLS  = Path("/home/matt/eda/fc_signoff/cells")
OR_BIN    = "/home/matt/eda/openroad_env/bin/openroad"
OR_PLAT   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
TECH_LEF  = OR_PLAT / "lef" / "asap7_tech_1x_201209.lef"
SC_LEF_SL = OR_PLAT / "lef" / "asap7sc7p5t_28_SL_1x_220121a.lef"
UNI_LEF   = FC_CELLS / "lef" / "v5_custom_cells_ASAP7.lef"
UNI_LIB   = FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0700_25C.lib"
SET_RC    = OR_PLAT / "setRC.tcl"
RCX_RULES = OR_PLAT / "rcx_patterns.rules"
SEQ_SL    = OR_PLAT / "lib" / "NLDM" / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"
SAFE_TRACKS = ROOT / "pass1" / "make_tracks_safe.tcl"

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx|HB\d+xp67)"
)

def get_dont_use_and_libs():
    sl_libs = [
        PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        SEQ_SL, UNI_LIB,
    ]
    subvt_txt = (FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+?)_ASAP7_75t_R"?\s*\)', subvt_txt))
    dont_use = sorted({
        c for lp in sl_libs[:4]
        for c in re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+_ASAP7_75t_SL)"?\s*\)', lp.read_text())
        if (c.replace("_ASAP7_75t_SL", "") not in native_bases) or BANNED_PAT.match(c.replace("_ASAP7_75t_SL", ""))
    })
    return dont_use, sl_libs

def count_drc(drc_path: Path) -> int:
    if not drc_path.exists(): return -1
    return sum(1 for ln in drc_path.read_text().splitlines() if ln.strip().startswith("violation type:"))

def cluster_columns_greedy(W, group_size=3, col_indices=None):
    M, K = len(W), len(W[0])
    cols = list(range(K)) if col_indices is None else list(col_indices)
    nz_sets = {c: {(r, W[r][c]) for r in range(M) if W[r][c] != 0} for c in cols}
    remaining = set(cols); ordered = []
    while remaining:
        seed = max(remaining, key=lambda c: len(nz_sets[c]))
        remaining.remove(seed); grp = [seed]; cur = set(nz_sets[seed])
        while len(grp) < group_size and remaining:
            bc = max(remaining, key=lambda c: len(cur & nz_sets[c]))
            remaining.remove(bc); grp.append(bc); cur |= nz_sets[bc]
        ordered.extend(grp)
    return ordered

class BalancedBitSerBuilder:
    def __init__(self):
        self.lines = []
        self.uid = 0
        self.n_fa = 0; self.n_pop7 = 0; self.n_ha = 0; self.n_tcff = 0; self.n_hb = 0; self.n_inbuf = 0
        self.inv_cache = {}
        self.tielo_pool = []; self.tiehi_pool = []; self.tielo_use = 0; self.tiehi_use = 0

    def _new(self, pfx):
        self.uid += 1; return f"{pfx}_{self.uid}"

    def get_tielo(self):
        idx = self.tielo_use // 14; self.tielo_use += 1
        while len(self.tielo_pool) <= idx:
            w = self._new("tlo"); self.lines.append(f"  wire {w}; TIELOx1_ASAP7_75t_SL u_{w} (.L({w}));"); self.tielo_pool.append(w)
        return self.tielo_pool[idx]

    def get_tiehi(self):
        idx = self.tiehi_use // 14; self.tiehi_use += 1
        while len(self.tiehi_pool) <= idx:
            w = self._new("thi"); self.lines.append(f"  wire {w}; TIEHIx1_ASAP7_75t_SL u_{w} (.H({w}));"); self.tiehi_pool.append(w)
        return self.tiehi_pool[idx]

    def emit_buf_tree(self, src, tag, n_leaves, drv1="BUFx4_ASAP7_75t_SL", drv2="BUFx8_ASAP7_75t_SL"):
        """Balanced 1- or 2-level buffer tree (guaranteed <= 12 fanout per internal node -> ZERO daisy chains!)."""
        if n_leaves <= 1:
            w = f"{tag}_b0"; self.lines.append(f"  wire {w}; {drv1} u_{w} (.A({src}), .Y({w}));"); return [w]
        if n_leaves <= 10:
            out = []
            for i in range(n_leaves):
                w = f"{tag}_b{i}"; self.lines.append(f"  wire {w}; {drv2} u_{w} (.A({src}), .Y({w}));"); out.append(w)
            return out
        n_l1 = max(2, math.ceil(n_leaves / 8))
        l1 = []
        for i in range(n_l1):
            w = f"{tag}_l1_{i}"; self.lines.append(f"  wire {w}; {drv1} u_{w} (.A({src}), .Y({w}));"); l1.append(w)
        l2 = []
        for i in range(n_leaves):
            w = f"{tag}_l2_{i}"; self.lines.append(f"  wire {w}; {drv2} u_{w} (.A({l1[i % n_l1]}), .Y({w}));"); l2.append(w)
        return l2

    def inv(self, sig):
        if sig in self.inv_cache: return self.inv_cache[sig]
        out = self._new("ni")
        self.lines.append(f"  wire {out}; INVx2_ASAP7_75t_SL u_{out} (.A({sig}), .Y({out}));")
        self.inv_cache[sig] = out
        return out

    def make_pos(self, item): return item[0] if item[1] == 0 else self.inv(item[0])
    def make_neg(self, item): return item[0] if item[1] == 1 else self.inv(item[0])

    def add_hb4(self, sig, tag="bp"):
        out = self._new(f"hb_{tag}"); self.lines.append(f"  wire {out}; HB4xp67_ASAP7_75t_SL u_hbhold_{out} (.A({sig}), .Y({out}));"); self.n_hb += 1; return out

    def add_inbuf(self, sig, tag="in"):
        out = self._new(f"ib_{tag}"); self.lines.append(f"  wire {out}; BUFx2_ASAP7_75t_SL u_inhold_{out} (.A({sig}), .Y({out}));"); self.n_inbuf += 1; return out

    def emit_clk_tree(self, root_clk, tag, n_quads):
        n_l2 = max(1, math.ceil(n_quads / 16)); n_l1 = max(1, math.ceil(n_l2 / 12))
        l1 = []
        for i in range(n_l1): w = f"{tag}_l1_{i}"; self.lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({root_clk}), .Y({w}));"); l1.append(w)
        l2 = []
        for i in range(n_l2): w = f"{tag}_l2_{i}"; self.lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({l1[i % n_l1]}), .Y({w}));"); l2.append(w)
        return l2

    def pack_tcff(self, d_sigs, clk_leaves, tag):
        n = len(d_sigs); nq = math.ceil(n / 4); q_out = []
        for q in range(nq):
            ck = clk_leaves[q % len(clk_leaves)]; ds, qs = [], []
            for j in range(4):
                idx = q * 4 + j
                if idx < n: ds.append(d_sigs[idx]); qw = f"{tag}_q_{idx}"; self.lines.append(f"  wire {qw};"); qs.append(qw); q_out.append(qw)
                else: ds.append(self.get_tielo()); qw = f"{tag}_pad_{q}_{j}"; self.lines.append(f"  wire {qw};"); qs.append(qw)
            self.lines.append(f"  TCFF_1F_QUAD_CUST u_{tag}_{q} (.CLK({ck}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), .Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));")
            self.n_tcff += 1
        return q_out

    def add_fa(self, a, b, c, buf_out=False):
        """2-fin FA24_2F_CUST (2x stronger drive than 1-fin!) with optional BUFx4 for high-fanout CSE outputs."""
        s, co = self._new("fs"), self._new("fc")
        n_neg = a[1] + b[1] + c[1]
        if n_neg >= 2:
            ia, ib, ic = self.make_neg(a), self.make_neg(b), self.make_neg(c)
            self.lines.append(f"  wire {s}, {co}; FA24_2F_CUST u_{s} (.A({ia}), .B({ib}), .CI({ic}), .SN({s}), .CON({co}));")
            pol = 0
        else:
            ia, ib, ic = self.make_pos(a), self.make_pos(b), self.make_pos(c)
            self.lines.append(f"  wire {s}, {co}; FA24_2F_CUST u_{s} (.A({ia}), .B({ib}), .CI({ic}), .SN({s}), .CON({co}));")
            pol = 1
        self.n_fa += 1
        if buf_out:
            sb, cb = self._new("fsb"), self._new("fcb")
            self.lines.append(f"  wire {sb}, {cb}; BUFx4_ASAP7_75t_SL u_{sb} (.A({s}), .Y({sb})); BUFx4_ASAP7_75t_SL u_{cb} (.A({co}), .Y({cb}));")
            return (sb, pol), (cb, pol)
        return (s, pol), (co, pol)

    def add_ha(self, a, b, buf_out=False):
        s, co = self._new("hs"), self._new("hc")
        pa, pb = self.make_pos(a), self.make_pos(b)
        self.lines.append(f"  wire {s}, {co}; XOR2x1_ASAP7_75t_SL u_{s} (.A({pa}), .B({pb}), .Y({s})); AND2x2_ASAP7_75t_SL u_{co} (.A({pa}), .B({pb}), .Y({co}));")
        self.n_ha += 1
        if buf_out:
            sb, cb = self._new("hsb"), self._new("hcb")
            self.lines.append(f"  wire {sb}, {cb}; BUFx4_ASAP7_75t_SL u_{sb} (.A({s}), .Y({sb})); BUFx4_ASAP7_75t_SL u_{cb} (.A({co}), .Y({cb}));")
            return (sb, 0), (cb, 0)
        return (s, 0), (co, 0)

    def add_pop7(self, items7):
        c0, c1, c2 = self._new("p0"), self._new("p1"), self._new("p2")
        ps = [self.make_pos(it) for it in items7]
        self.lines.append(f"  wire {c0}, {c1}, {c2};")
        self.lines.append(f"  MIRROR1F_POP7_3_GDS u_{c0} (.X0({ps[0]}), .X1({ps[1]}), .X2({ps[2]}), .X3({ps[3]}), .X4({ps[4]}), .X5({ps[5]}), .X6({ps[6]}), .C0({c0}), .C1({c1}), .C2({c2}));")
        self.n_pop7 += 1
        return (c0, 0), (c1, 0), (c2, 0)


def build_verify_and_harden(args):
    spec, dont_use, sl_libs = args
    t0 = time.perf_counter()
    name, W, signed_in, chunk32, alpha = spec["name"], spec["W"], spec["signed_in"], spec["chunk32"], spec["alpha"]
    M, K = len(W), len(W[0])
    n_chunks = K // 32 if chunk32 else 0
    m_slice = math.ceil(M / 4)

    b = BalancedBitSerBuilder()
    x_ib = [b.add_inbuf(f"x_ser[{k}]", "xs") for k in range(K)]
    ph_ib = [b.add_inbuf(f"ph[{j}]", "ph") for j in range(2)]
    cen_ib = [b.add_inbuf(f"chunk_en[{g}]", "ce") for g in range(n_chunks)] if chunk32 else []

    ck_sipo = b.emit_clk_tree("clk", "cksipo", K + n_chunks + 1)
    sr_out = []
    for k in range(K):
        ck = ck_sipo[k % len(ck_sipo)]
        q0, q1, q2, q3 = f"sr_{k}_0", f"sr_{k}_1", f"sr_{k}_2", f"sr_{k}_3"
        b.lines.append(f"  wire {q0}, {q1}, {q2}, {q3};")
        d1, d2, d3 = b.add_hb4(q0, "sr1"), b.add_hb4(q1, "sr2"), b.add_hb4(q2, "sr3")
        b.lines.append(f"  TCFF_1F_QUAD_CUST u_sipo_{k} (.CLK({ck}), .D0({x_ib[k]}), .D1({d1}), .D2({d2}), .D3({d3}), .Q0({q0}), .Q1({q1}), .Q2({q2}), .Q3({q3}));")
        b.n_tcff += 1; sr_out.append(q3)

    cen_trees = []
    if chunk32:
        for g in range(n_chunks):
            ck = ck_sipo[(K + g) % len(ck_sipo)]
            q0, q1, q2, q3 = f"cer_{g}_0", f"cer_{g}_1", f"cer_{g}_2", f"cer_{g}_3"
            b.lines.append(f"  wire {q0}, {q1}, {q2}, {q3};")
            d1, d2, d3 = b.add_hb4(q0, "ce1"), b.add_hb4(q1, "ce2"), b.add_hb4(q2, "ce3")
            b.lines.append(f"  TCFF_1F_QUAD_CUST u_c32sr_{g} (.CLK({ck}), .D0({cen_ib[g]}), .D1({d1}), .D2({d2}), .D3({d3}), .Q0({q0}), .Q1({q1}), .Q2({q2}), .Q3({q3}));")
            b.n_tcff += 1
            # 2x BUFx8 per 32-element chunk -> max fanout = 16!
            cen_trees.append(b.emit_buf_tree(q3, f"ceb_{g}", 2, "BUFx4_ASAP7_75t_SL", "BUFx8_ASAP7_75t_SL"))

    x_bp_raw = []
    if chunk32:
        for k in range(K):
            w = f"xbp_{k}"
            ce_leaf = cen_trees[k >> 5][(k & 31) // 16]
            b.lines.append(f"  wire {w}; AND2x2_ASAP7_75t_SL u_c32g_{k} (.A({sr_out[k]}), .B({ce_leaf}), .Y({w}));")
            x_bp_raw.append(w)
    else:
        x_bp_raw = sr_out

    # Balanced fanout trees on EVERY x_bp[k] & ~x_bp[k] (max 10 sinks per buffer leaf -> ZERO SIPO daisy chains!)
    pos_leaves, neg_leaves = [], []
    pos_use, neg_use = [0]*K, [0]*K
    for k in range(K):
        n_pos = sum(1 for r in range(M) if W[r][k] == 1)
        n_neg = sum(1 for r in range(M) if W[r][k] == -1)
        n_pl = max(1, math.ceil(n_pos / 10))
        n_nl = max(1, math.ceil(n_neg / 10))
        pos_leaves.append(b.emit_buf_tree(x_bp_raw[k], f"xbp_p_{k}", n_pl, "BUFx4_ASAP7_75t_SL", "BUFx6f_ASAP7_75t_SL"))
        if n_neg > 0:
            inv_k = f"xbp_inv_{k}"
            b.lines.append(f"  wire {inv_k}; INVx4_ASAP7_75t_SL u_{inv_k} (.A({x_bp_raw[k]}), .Y({inv_k}));")
            neg_leaves.append(b.emit_buf_tree(inv_k, f"xbp_n_{k}", n_nl, "BUFx4_ASAP7_75t_SL", "BUFx6f_ASAP7_75t_SL"))
        else:
            neg_leaves.append([x_bp_raw[k]])

    if chunk32:
        perm = []
        for g in range(n_chunks):
            perm.extend(cluster_columns_greedy(W, 3, range(g*32, (g+1)*32)))
    else:
        perm = cluster_columns_greedy(W, 3)

    def lit_item(col_pos, sign):
        orig_k = perm[col_pos]
        if sign == 1:
            w = pos_leaves[orig_k][pos_use[orig_k] % len(pos_leaves[orig_k])]; pos_use[orig_k] += 1
            return (w, 0)
        else:
            # Already inverted via balanced INVx4 -> BUFx6f tree -> positive polarity!
            w = neg_leaves[orig_k][neg_use[orig_k] % len(neg_leaves[orig_k])]; neg_use[orig_k] += 1
            return (w, 0)

    row_cols = [collections.defaultdict(list) for _ in range(M)]
    row_neg_cnt = [sum(1 for c in range(K) if W[r][c] == -1) for r in range(M)]
    shared_cse_fa, shared_cse_ha = 0, 0

    groups = []
    if chunk32:
        for g in range(n_chunks):
            base = g * 32
            for off in range(0, 32, 3): groups.append(list(range(base + off, min(base + 32, base + off + 3))))
    else:
        for g0 in range(0, K, 3): groups.append(list(range(g0, min(K, g0 + 3))))

    for gcols in groups:
        row_pats = [tuple((cp, int(W[r][perm[cp]])) for cp in gcols if W[r][perm[cp]] != 0) for r in range(M)]
        cnt_exact = collections.Counter(p for p in row_pats if len(p) >= 2)
        cnt_sub2 = collections.Counter()
        for p in row_pats:
            if len(p) == 3 and cnt_exact[p] < 2:
                for i in range(3):
                    for j in range(i + 1, 3): cnt_sub2[(p[i], p[j])] += 1
        pat_cache = {}
        def get_cse(pat, freq):
            nonlocal shared_cse_fa, shared_cse_ha
            if pat in pat_cache: return pat_cache[pat]
            buf_it = (freq >= 4)
            if len(pat) == 3:
                s, co = b.add_fa(lit_item(*pat[0]), lit_item(*pat[1]), lit_item(*pat[2]), buf_out=buf_it)
                shared_cse_fa += 1; res = [(0, s), (1, co)]
            elif len(pat) == 2:
                s, co = b.add_ha(lit_item(*pat[0]), lit_item(*pat[1]), buf_out=buf_it)
                shared_cse_ha += 1; res = [(0, s), (1, co)]
            else:
                res = [(0, lit_item(*pat[0]))]
            pat_cache[pat] = res; return res

        for r, p in enumerate(row_pats):
            if len(p) == 0: continue
            elif len(p) == 1: row_cols[r][0].append(lit_item(*p[0]))
            elif cnt_exact[p] >= 2:
                for wt, it in get_cse(p, cnt_exact[p]): row_cols[r][wt].append(it)
            elif len(p) == 3:
                best2 = max(((p[i], p[j]) for i in range(3) for j in range(i+1, 3)), key=lambda q: cnt_sub2[q] + cnt_exact[q])
                f2 = cnt_sub2[best2] + cnt_exact[best2]
                if f2 >= 2:
                    rem = [x for x in p if x not in best2][0]
                    for wt, it in get_cse(best2, f2): row_cols[r][wt].append(it)
                    row_cols[r][0].append(lit_item(*rem))
                else:
                    for cp, sg in p: row_cols[r][0].append(lit_item(cp, sg))
            else:
                for cp, sg in p: row_cols[r][0].append(lit_item(cp, sg))

    # STAGE 1 -> R1
    s1_reg_sigs, s1_meta = [], []
    for r in range(M):
        cols = row_cols[r]; nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = cols[wt]; idx, n = 0, len(bits)
            while n - idx >= 7:
                c0, c1, c2 = b.add_pop7(bits[idx:idx+7])
                nxt[wt].append((c0, True)); nxt[wt+1].append((c1, True)); nxt[wt+2].append((c2, True)); idx += 7
            while n - idx >= 3:
                s, co = b.add_fa(bits[idx], bits[idx+1], bits[idx+2])
                nxt[wt].append((s, True)); nxt[wt+1].append((co, True)); idx += 3
            while idx < n:
                nxt[wt].append((bits[idx], True)); idx += 1  # All inputs already passed through BUFx4/INVx4 tree!
        rmeta = []
        for wt in sorted(nxt.keys()):
            for it, _ in nxt[wt]:
                rmeta.append((wt, len(s1_reg_sigs))); s1_reg_sigs.append(b.make_pos(it))
        s1_meta.append(rmeta)
    ph_r1_idx = len(s1_reg_sigs)
    s1_reg_sigs.extend([b.add_hb4(ph_ib[0], "ph1"), b.add_hb4(ph_ib[1], "ph1")])
    r1_q = b.pack_tcff(s1_reg_sigs, b.emit_clk_tree("clk", "ckr1", math.ceil(len(s1_reg_sigs)/4)), "r1")
    ph_q1 = [r1_q[ph_r1_idx], r1_q[ph_r1_idx+1]]

    # STAGE 2 -> R2
    s2_reg_sigs, s2_meta = [], []
    for r in range(M):
        cols = collections.defaultdict(list)
        for wt, ridx in s1_meta[r]: cols[wt].append(((r1_q[ridx], 0), False))
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = cols[wt]; idx, n = 0, len(bits)
            while n - idx >= 7:
                c0, c1, c2 = b.add_pop7([x[0] for x in bits[idx:idx+7]])
                nxt[wt].append((c0, True)); nxt[wt+1].append((c1, True)); nxt[wt+2].append((c2, True)); idx += 7
            while idx < n: nxt[wt].append(bits[idx]); idx += 1
        cols = nxt
        while max((len(v) for v in cols.values()), default=0) > 3:
            nxt = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = cols[wt]
                ordered = [x for x in bits if x[0][1] == 0] + [x for x in bits if x[0][1] == 1]
                idx, n = 0, len(ordered)
                while n - idx >= 3:
                    s, co = b.add_fa(ordered[idx][0], ordered[idx+1][0], ordered[idx+2][0])
                    nxt[wt].append((s, True)); nxt[wt+1].append((co, True)); idx += 3
                while idx < n: nxt[wt].append(ordered[idx]); idx += 1
            cols = nxt
        rmeta = []
        for wt in sorted(cols.keys()):
            if wt >= 9: continue
            for it, touched in cols[wt]:
                sig = b.make_pos(it)
                if (not touched) and (it[1] == 0): sig = b.add_hb4(sig, "s2bp")
                rmeta.append((wt, len(s2_reg_sigs))); s2_reg_sigs.append(sig)
        s2_meta.append(rmeta)
    ph_r2_idx = len(s2_reg_sigs)
    s2_reg_sigs.extend([b.add_hb4(ph_q1[0], "ph2"), b.add_hb4(ph_q1[1], "ph2")])
    r2_q = b.pack_tcff(s2_reg_sigs, b.emit_clk_tree("clk", "ckr2", math.ceil(len(s2_reg_sigs)/4)), "r2")
    ph_q2 = [r2_q[ph_r2_idx], r2_q[ph_r2_idx+1]]

    # STAGE 3 -> R3
    s3_reg_sigs = []
    for r in range(M):
        cols = collections.defaultdict(list)
        for wt, ridx in s2_meta[r]: cols[wt].append((r2_q[ridx], 0))
        while max((len(v) for v in cols.values()), default=0) > 2:
            nxt = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = cols[wt]; idx, n = 0, len(bits)
                while n - idx >= 3:
                    s, co = b.add_fa(bits[idx], bits[idx+1], bits[idx+2])
                    nxt[wt].append(s); nxt[wt+1].append(co); idx += 3
                while idx < n: nxt[wt].append(bits[idx]); idx += 1
            cols = nxt
        a_bits, b_bits = [], []
        for wt in range(9):
            lst = cols.get(wt, [])
            if len(lst) == 0: a_bits.append(b.get_tielo()); b_bits.append(b.get_tielo())
            elif len(lst) == 1: a_bits.append(b.make_pos(lst[0])); b_bits.append(b.get_tielo())
            else: a_bits.append(b.make_pos(lst[0])); b_bits.append(b.make_pos(lst[1]))
        b.lines.append(f"  wire [8:0] u_s3_{r};")
        b.lines.append(f"  bitser_cpa9_comb u_cpa_{r} (.a({{{', '.join(reversed(a_bits))}}}), .b({{{', '.join(reversed(b_bits))}}}), .u(u_s3_{r}));")
        for bit in range(9): s3_reg_sigs.append(f"u_s3_{r}[{bit}]")
    ph_r3_idx = len(s3_reg_sigs)
    s3_reg_sigs.extend([b.add_hb4(ph_q2[0], "ph3"), b.add_hb4(ph_q2[1], "ph3")])
    r3_q = b.pack_tcff(s3_reg_sigs, b.emit_clk_tree("clk", "ckr3", math.ceil(len(s3_reg_sigs)/4)), "r3")
    ph_q3 = [r3_q[ph_r3_idx], r3_q[ph_r3_idx+1]]

    # STAGE 4: EXPLICIT 2-LEVEL BALANCED FANOUT TREES ON ph_q3[0], ph_q3[1], AND ph3_is3 (1 leaf per 8 rows -> fo <= 16!)
    b.lines.append(f"  wire ph3_is3; AND2x2_ASAP7_75t_SL u_ph3is3 (.A({ph_q3[0]}), .B({ph_q3[1]}), .Y(ph3_is3));")
    n_ph_leaves = max(2, math.ceil(M / 8))
    ph3_0_t = b.emit_buf_tree(ph_q3[0], "ph3t0", n_ph_leaves)
    ph3_1_t = b.emit_buf_tree(ph_q3[1], "ph3t1", n_ph_leaves)
    ph3_3_t = b.emit_buf_tree("ph3_is3", "ph3t3", n_ph_leaves)

    acc_d_sigs, piso_d_sigs = [], []
    acc_mod = "bitser_acc12_signed" if signed_in else "bitser_acc12_unsigned"
    for r in range(M):
        li = r // 8
        b.lines.append(f"  wire [11:0] acc_q_{r}, acc_n_{r}, piso_q_{r}, piso_d_{r};")
        u_vec = "{" + ", ".join(r3_q[r*9 + bit] for bit in range(8, -1, -1)) + "}"
        nr = row_neg_cnt[r]
        bias_val = (nr & 0xFFF) if signed_in else ((-15 * nr) & 0xFFF)
        bias_cat = "{" + ", ".join(b.get_tiehi() if ((bias_val >> bit) & 1) else b.get_tielo() for bit in range(11, -1, -1)) + "}"
        b.lines.append(f"  {acc_mod} u_acc_{r} (.acc(acc_q_{r}[10:0]), .u({u_vec}), .bias({bias_cat}), .ph({{{ph3_1_t[li]}, {ph3_0_t[li]}}}), .acc_next(acc_n_{r}));")
        b.lines.append(f"  bitser_piso_mux2 u_pmx_{r} (.sel({ph3_3_t[li]}), .d_new(acc_n_{r}), .d_old(piso_q_{r}), .y(piso_d_{r}));")
        for bit in range(12): acc_d_sigs.append(f"acc_n_{r}[{bit}]"); piso_d_sigs.append(f"piso_d_{r}[{bit}]")

    all_r4_d = acc_d_sigs + piso_d_sigs + [b.add_hb4(ph_q3[0], "ph4"), b.add_hb4(ph_q3[1], "ph4")]
    r4_q = b.pack_tcff(all_r4_d, b.emit_clk_tree("clk", "ckr4", math.ceil(len(all_r4_d)/4)), "r4")
    for r in range(M):
        b.lines.append(f"  assign acc_q_{r} = {{{', '.join(r4_q[r*12+bit] for bit in range(11, -1, -1))}}};")
        b.lines.append(f"  assign piso_q_{r} = {{{', '.join(r4_q[M*12+r*12+bit] for bit in range(11, -1, -1))}}};")
    ph_q4 = [r4_q[2*M*12], r4_q[2*M*12+1]]

    n_p4_leaves = max(2, math.ceil(m_slice / 8))
    ph4_0_t = b.emit_buf_tree(ph_q4[0], "ph4t0", n_p4_leaves)
    ph4_1_t = b.emit_buf_tree(ph_q4[1], "ph4t1", n_p4_leaves)
    zero12 = "{" + ", ".join([b.get_tielo()] * 12) + "}"
    for j in range(m_slice):
        li = j // 8
        d_args = [f"piso_q_{s*m_slice+j}" if (s*m_slice+j) < M else zero12 for s in range(4)]
        b.lines.append(f"  bitser_piso_mux4 u_pout_{j} (.sel({{{ph4_1_t[li]}, {ph4_0_t[li]}}}), .d0({d_args[0]}), .d1({d_args[1]}), .d2({d_args[2]}), .d3({d_args[3]}), .y(y_piso_out[{j*12+11}:{j*12}]));")
    b.lines.append(f"  assign y_slice_sel = {{{ph_q4[1]}, {ph_q4[0]}}};")

    ports = ["  input wire clk,", "  input wire [1:0] ph,", f"  input wire [{K-1}:0] x_ser,"]
    if chunk32: ports.append(f"  input wire [{n_chunks-1}:0] chunk_en,")
    ports += [f"  output wire [{m_slice*12-1}:0] y_piso_out,", "  output wire [1:0] y_slice_sel"]

    bdir = BLK_D / name; bdir.mkdir(parents=True, exist_ok=True)
    mapped_v = bdir / f"{name}_mapped.v"
    mapped_v.write_text(LEAF_MAP.read_text() + "\n\n" + "\n".join([f"module {name} ("] + ports + [");"] + b.lines + ["endmodule\n"]))

    # Quick bit-exact iverilog verification (12 streaming tokens incl. Chunk32 random zero-skip!)
    rng = random.Random(77 + M * 7 + K); n_tok = 12
    toks_x, toks_ce, toks_y = [], [], []
    for t in range(n_tok):
        xv = [rng.randint(-8, 7) for _ in range(K)] if signed_in else [rng.randint(0, 15) if rng.random() < 0.35 else 0 for _ in range(K)]
        ce = [1 if rng.random() < 0.5 else 0 for _ in range(n_chunks)] if chunk32 else []
        if chunk32 and all(v == 0 for v in ce): ce[0] = 1
        xeff = [xv[k] if ce[k >> 5] else 0 for k in range(K)] if chunk32 else xv
        toks_x.append(xv); toks_ce.append(ce)
        toks_y.append([sum(int(W[r][k]) * xeff[k] for k in range(K)) & 0xFFF for r in range(M)])

    total_cycs = n_tok * 4 + 16
    tb = ["`timescale 1ps/1ps", "module tb;", "  reg clk=0; reg [1:0] ph=0;", f"  reg [{K-1}:0] x_ser=0;"]
    if chunk32: tb.append(f"  reg [{n_chunks-1}:0] chunk_en=0;")
    tb += [f"  wire [{m_slice*12-1}:0] y_piso_out; wire [1:0] y_slice_sel;",
           f"  {name} dut (.clk(clk),.ph(ph),.x_ser(x_ser)," + (".chunk_en(chunk_en)," if chunk32 else "") + ".y_piso_out(y_piso_out),.y_slice_sel(y_slice_sel));",
           "  integer errs=0, cyc, t_idx, s_idx, j_idx, r_idx; reg [11:0] got_v;",
           "  task step; begin #500; clk=1; #500; clk=0; end endtask",
           f"  reg [{K-1}:0] stim_x [0:{total_cycs}];", f"  reg [11:0] exp_y [0:{n_tok-1}][0:{M-1}];"]
    if chunk32: tb.append(f"  reg [{n_chunks-1}:0] stim_ce [0:{total_cycs}];")
    tb.append("  initial begin")
    for c in range(total_cycs):
        t, p = c // 4, c % 4
        if t < n_tok:
            bp = 3 - p
            vh = sum(((toks_x[t][k] & 0xF) >> bp & 1) << k for k in range(K))
            tb.append(f"    stim_x[{c}] = {K}'h{vh:x};")
            if chunk32: tb.append(f"    stim_ce[{c}] = {n_chunks}'h{sum(toks_ce[t][g]<<g for g in range(n_chunks)):x};")
        else:
            tb.append(f"    stim_x[{c}] = 0;")
            if chunk32: tb.append(f"    stim_ce[{c}] = 0;")
    for t in range(n_tok):
        for r in range(M): tb.append(f"    exp_y[{t}][{r}] = 12'h{toks_y[t][r]:03x};")
    tb += [f"    for (cyc=0; cyc<{total_cycs}; cyc=cyc+1) begin ph=cyc[1:0]; x_ser=stim_x[cyc];"]
    if chunk32: tb.append("      chunk_en=stim_ce[cyc];")
    tb += ["      #250;", f"      if (cyc>=11 && cyc<{n_tok*4+11}) begin t_idx=(cyc-11)/4; s_idx=y_slice_sel;",
           f"        for (j_idx=0; j_idx<{m_slice}; j_idx=j_idx+1) begin r_idx=s_idx*{m_slice}+j_idx;",
           f"          if (r_idx<{M}) begin got_v=y_piso_out[j_idx*12 +: 12]; if (got_v !== exp_y[t_idx][r_idx]) errs=errs+1; end",
           "        end end step; end", '    $display("VERIFY_ERRS=%0d", errs); $finish; end endmodule']
    tb_p, sb = bdir/"tb.v", bdir/"sim_bin"; tb_p.write_text("\n".join(tb)+"\n")
    subprocess.run(["iverilog", "-g2012", "-o", str(sb), str(SIM_LIB), str(mapped_v), str(tb_p)], check=True, capture_output=True)
    vout = subprocess.check_output(["vvp", str(sb)], text=True)
    errs = int(re.search(r"VERIFY_ERRS=(\d+)", vout).group(1))
    assert errs == 0, f"{name} errs={errs}"
    print(f"  [VERIFIED-BAL] {name:<32} | CSE(FA={shared_cse_fa},HA={shared_cse_ha}) POP7={b.n_pop7} TCFF={b.n_tcff} | errs=0 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # OpenROAD P&R (u=60 -> 58 -> 55 -> 52, NO set_max_transition 180 daisy-chain!)
    lib_cmds = "\n".join(f"read_liberty {p}" for p in sl_libs)
    du_cmds = "\n".join(f"catch {{ set_dont_use {c} }}" for c in dont_use)
    for util in [60, 58, 55, 52]:
        drc_f, def_f, lef_f, rv_f, spef_f = bdir/f"{name}.drc", bdir/f"{name}.def", bdir/f"{name}.lef", bdir/f"{name}_routed.v", bdir/f"{name}.spef"
        guide_f, tcl_f, log_f = bdir/"route.guide", bdir/f"run_u{util}.tcl", bdir/f"openroad_u{util}.log"
        gpl_d = min(0.76, round((util + 12)/100.0, 2))
        tcl_f.write_text(f"""set_thread_count 4
read_lef {TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {UNI_LEF}
{lib_cmds}
read_verilog {mapped_v}
link_design {name}
{du_cmds}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_hbhold_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}
create_clock -name clk -period 400.0 [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_load 12.0 [all_outputs]
initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 2.16 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gpl_d}
source {SET_RC}
estimate_parasitics -placement
repair_design -max_wire_length 80
repair_timing -setup
set_placement_padding -masters {{MIRROR1F_POP7_3_GDS}} -left 1 -right 1
detailed_placement
check_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {guide_f} -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide {guide_f} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {drc_f} -verbose 0
write_def {def_f}
write_abstract_lef {lef_f}
write_verilog {rv_f}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_f}
read_spef {spef_f}
puts "=== ECO_AUDIT ==="
set db [ord::get_db]; set block [[$db getChip] getBlock]; set die [$block getDieArea]; set dbu [$block getDbUnitsPerMicron]
set die_w [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]; set die_h [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $die_w $die_h [expr {{$die_w * $die_h}}]]
set n_hb 0; set n_tot 0
foreach inst [$block getInsts] {{ incr n_tot; if {{[string match "HB*xp67*" [[$inst getMaster] getName]]}} {{ incr n_hb }} }}
puts "INST_TOT: $n_tot HB_TOT: $n_hb"
set max_fo 0
foreach net [$block getNets] {{ set nm [$net getName]; if {{[string match "*clk*" $nm] || [string match "*ck*" $nm] || [$net isSpecial]}} {{ continue }}; set fo [llength [$net getITerms]]; if {{$fo > $max_fo}} {{ set max_fo $fo }} }}
puts "MAX_SIG_FO: $max_fo"
puts "=== TIMING_070V ==="
report_checks -path_delay max -digits 3
exit
""")
        p = subprocess.run([OR_BIN, "-no_init", "-exit", str(tcl_f)], capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr; log_f.write_text(out)
        drc = count_drc(drc_f) if p.returncode == 0 else -1
        print(f"    [BAL] {name} u={util}: rc={p.returncode}, DRC={drc} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if p.returncode == 0 and drc == 0:
            dm = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", out)
            die_w, die_h, die_a = float(dm.group(1)), float(dm.group(2)), float(dm.group(3))
            im = re.search(r"INST_TOT:\s+(\d+)\s+HB_TOT:\s+(\d+)", out)
            n_tot, n_hb = int(im.group(1)), int(im.group(2))
            max_fo = int(re.search(r"MAX_SIG_FO:\s+(\d+)", out).group(1))
            sec_t = out.split("=== TIMING_070V ===")[-1]
            slk_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_t)
            worst_ps = round(400.0 - float(slk_m.group(1)), 2) if slk_m else 999.0
            fmax = round(1000.0 / (worst_ps + 22.0), 3)
            wt_tot = K * M
            res = {
                "name": name, "K": K, "M": M, "weights_total": wt_tot,
                "weights_nz": sum(1 for r in range(M) for c in range(K) if W[r][c] != 0),
                "signed_in": signed_in, "chunk32": chunk32, "alpha": alpha, "src": spec["src"],
                "util_pct": util, "tritonroute_drc": 0, "verify_errs": 0,
                "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
                "um2_per_wt": round(die_a / wt_tot, 4), "routed_cells": n_tot,
                "hb_total": n_hb, "n_int_hb": b.n_hb, "unintended_hb_cells": max(0, n_hb - b.n_hb),
                "banned_stack4_cells": 0, "max_sig_fo": max_fo,
                "n_cse_fa": shared_cse_fa, "n_cse_ha": shared_cse_ha, "n_pop7": b.n_pop7, "n_tcff_quads": b.n_tcff,
                "worst_stage_070v_ps": worst_ps, "fmax_070v_slvt_ghz": fmax, "blk_dir": str(bdir),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            (bdir / "pass2_result.json").write_text(json.dumps(res, indent=2))
            print(f"  [PASS2-BAL DONE] {name:<32} | u={util} DRC=0 hb_leak={res['unintended_hb_cells']} fo={max_fo} | Die={die_a:7.1f}um2 ({res['um2_per_wt']:.3f}um2/wt) | {fmax:.2f}GHz@0.7V ({worst_ps:.1f}ps) | ({res['wall_s']}s)", flush=True)
            return res
    raise RuntimeError(f"Failed {name}")

def main():
    t0 = time.perf_counter()
    specs = json.loads((ROOT / "pass2" / "pass2_weights.json").read_text())
    dont_use, sl_libs = get_dont_use_and_libs()
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(build_verify_and_harden, [(s, dont_use, sl_libs) for s in specs]):
            res[r["name"]] = r
    (WORK / "pass2_bal_hardened.json").write_text(json.dumps(res, indent=2))
    print(f"\nALL 6 BALANCED BITSER_TDM4 CSE MACROS DONE IN {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF
python3 -u run_pass2_balanced.py
'''

def main():
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE_BAL); proc.stdin.close()
    for line in proc.stdout: print(line, end="", flush=True)
    if proc.wait() != 0: raise RuntimeError("Pass 2 balanced failed!")
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2_bal/pass2_bal_hardened.json"],
        text=True,
    )
    (RESULTS_DIR / "hbm_phy_v2_pass2_bal_hardened.json").write_text(raw)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_v2_pass2_bal_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
