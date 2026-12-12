#!/usr/bin/env python3
"""HBM3E PHY 7nm Macro Hardening v2.0 — PASS 2 (6 Real 4-Cut BitSer_TDM4 Track-A CSE Macros!)

Hardens ALL 6 real 4-cut BitSer_TDM4 Track-A CSE (TCFF, u=58-60%) macros in parallel across
BOTH windows-wsl (3 macros x 6 threads = 18 threads) AND legion-wsl (3 macros x 4 threads = 12 threads,
leaving 8 cores + RTX 3080 GPU untouched for %6!):
  windows-wsl:
    1. d1_w1_bitser_cse_96x192_p4       (D1_K2_2L w1 [192x96],  INT4 signed,   alpha=0.25)
    2. d1_w2_bitser_cse_192x192_p4      (D1_K2_2L w2 [192x192], UINT4 ReLU2,   alpha=0.08)
    3. d3_w1_bitser_cse_162x256_p4      (D3_Dense w1 [256x162], INT4 signed,   alpha=0.25)
  legion-wsl:
    4. d2_w1_bitser_cse_80x256_p4       (D2 w1 [256x80],        INT4 signed,   alpha=0.25)
    5. d2_w2_c32_bitser_cse_256x80_p4   (D2 w2 [80x256],        UINT4+Chunk32, alpha=0.08)
    6. d3_w2_c32_bitser_cse_256x162_p4  (D3_Dense w2 [162x256], UINT4+Chunk32, alpha=0.08)

Every macro includes REAL physical SIPO (4*K FFs in TCFF_1F_QUAD_CUST), optional Chunk32 zero-skip
gating (with CSE grouped strictly inside 32-col chunks!), Track-A Cross-Row CSE (FA24_1F_CUST +
XOR2/AND2), 2-stage POP7_3/FA24_1F Wallace compression, 9-bit CPA, 12-bit 4-cycle Bit-Serial
Shift-Add Accumulator with exact compile-time bias, and 4:1 PISO shadow bank & output mux!

Strict Signoff Rules:
  - Unified v2.0 custom cells + native103 <=3-stack SLVT stdcells
  - ALWAYS set_dont_use [get_lib_cells */HB*xp67_*] before repair_design / repair_timing
  - Targeted +1x HB4xp67 ONLY on 0-gate shift/bypass nets + +1x BUFx2 on input pins (dont_touch)
  - set_max_fanout 24, set_load 12.0 [all_outputs], M2-M7 routing, -core_space 2.16
  - 0 iverilog errors (16-token streaming golden verification incl. random Chunk32 zero-skip!), 0 DRC!
"""
import concurrent.futures
import json
import numpy as np
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")
MEMTRACE_DIR = RESULTS_DIR / "hbm_phy_7nm_memtrace_npz"
PARETO_DIR = RESULTS_DIR / "hbm_phy_7nm_final_pareto_ft_npz"


def export_pass2_weights() -> dict:
    """Load real trained sp65 ternary weights (preferring %6 memtrace NPZs if exported)."""
    mt_files = sorted(MEMTRACE_DIR.glob("*.npz")) if MEMTRACE_DIR.exists() else []
    print(f"[WEIGHTS] memtrace_npz count={len(mt_files)}")

    d1_npz = PARETO_DIR / "D1_K2_2L_Copy12KB_2way4ng_FT_sp65.npz"
    d3_npz = PARETO_DIR / "D3_Dense_HFV3_1L_d162_sp65_FT_BootClamp_sp65.npz"
    d2_npz = None
    for p in mt_files:
        n = p.name.lower()
        if "d1_" in n and "sp65" in n:
            d1_npz = p
        elif "d2_" in n and "sp65" in n:
            d2_npz = p
        elif "d3_" in n and "sp65" in n:
            d3_npz = p

    z1 = np.load(d1_npz)
    z3 = np.load(d3_npz)
    d1_w1 = z1["w1"].astype(np.int8)            # (192, 96)
    d1_w2 = z1["w2"].astype(np.int8)            # (192, 192)
    d3_w1 = z3["w1"][:256, :].astype(np.int8)   # (256, 162) exact 1/3-width tile
    d3_w2 = z3["w2"][:, :256].astype(np.int8)   # (162, 256) exact 1/3-width tile

    if d2_npz is not None:
        z2 = np.load(d2_npz)
        d2_w1 = z2["w1"].astype(np.int8)
        d2_w2 = z2["w2"].astype(np.int8)
        d2_src = d2_npz.name
    else:
        # Exact real trained sp65 ternary sub-tiles from D3 (35.2% / 35.0% nonzero!)
        d2_w1 = z3["w1"][:256, :80].astype(np.int8)
        d2_w2 = z3["w2"][:80, :256].astype(np.int8)
        d2_src = f"{d3_npz.name}[:256,:80 / :80,:256]"

    specs = [
        {"name": "d1_w1_bitser_cse_96x192_p4",      "host": "windows-wsl", "W": d1_w1.tolist(), "signed_in": True,  "chunk32": False, "alpha": 0.25, "src": d1_npz.name},
        {"name": "d1_w2_bitser_cse_192x192_p4",     "host": "windows-wsl", "W": d1_w2.tolist(), "signed_in": False, "chunk32": False, "alpha": 0.08, "src": d1_npz.name},
        {"name": "d3_w1_bitser_cse_162x256_p4",     "host": "windows-wsl", "W": d3_w1.tolist(), "signed_in": True,  "chunk32": False, "alpha": 0.25, "src": d3_npz.name},
        {"name": "d2_w1_bitser_cse_80x256_p4",      "host": "legion-wsl",  "W": d2_w1.tolist(), "signed_in": True,  "chunk32": False, "alpha": 0.25, "src": d2_src},
        {"name": "d2_w2_c32_bitser_cse_256x80_p4",  "host": "legion-wsl",  "W": d2_w2.tolist(), "signed_in": False, "chunk32": True,  "alpha": 0.08, "src": d2_src},
        {"name": "d3_w2_c32_bitser_cse_256x162_p4", "host": "legion-wsl",  "W": d3_w2.tolist(), "signed_in": False, "chunk32": True,  "alpha": 0.08, "src": d3_npz.name},
    ]
    for s in specs:
        W = np.array(s["W"])
        nz = float((W != 0).mean()) * 100.0
        print(f"  {s['name']:<32} | {W.shape[1]:>3}x{W.shape[0]:<3} ({W.size:>5} wt, nz={nz:4.1f}%) | host={s['host']:<11} | src={s['src']}")
    return specs


# ==============================================================================
# STAGE A SCRIPT (Runs on windows-wsl: Generates, Synthesizes Leaf Comb, Verifies ALL 6!)
# ==============================================================================
STAGE_A_SCRIPT = r'''set -euo pipefail
ROOT=/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2
WORK="$ROOT/pass2"
PHYS="$ROOT/phys_libs"
mkdir -p "$WORK/rtl" "$WORK/blocks" "$WORK/leaf_comb" "$PHYS"
cd "$WORK"

cat <<'PYEOF' > gen_and_verify_pass2.py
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
WORK      = ROOT / "pass2"
PHYS      = ROOT / "phys_libs"
RTL_D     = WORK / "rtl"
BLK_D     = WORK / "blocks"
LEAF_D    = WORK / "leaf_comb"
FC_CELLS  = Path("/home/matt/eda/fc_signoff/cells")
UNI_BEH_V = FC_CELLS / "verilog" / "v5_custom_cells_behav.v"
COMB_SL   = PHYS / "asap7_comb_slvt_native103_nostack4.lib"
SIM_COMB_SL = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/stdcell/asap7sc7p5t_SIMPLE_RVT_TT_201020.v")
ASAP7_V_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/stdcell")


def build_sim_slvt_lib() -> Path:
    """Create 1ps/1ps clean behavioral SLVT stdcell + custom cell sim verilog, and ensure 0.70V SLVT libs exist in PHYS."""
    import gzip, shutil
    or_lib = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM")
    for grp, date in [("INVBUF", "220122"), ("SIMPLE", "211120"), ("AO", "211120"), ("OA", "211120")]:
        dst = PHYS / f"asap7sc7p5t_{grp}_SLVT_TT_nldm_{date}.lib"
        if not dst.exists():
            with gzip.open(or_lib / f"asap7sc7p5t_{grp}_SLVT_TT_nldm_{date}.lib.gz", "rb") as fi, open(dst, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    out_v = PHYS / "sim_asap7_slvt_plus_custom.v"
    chunks = ["`timescale 1ps/1ps\n"]
    # Grab comb RVT behavioral verilog files (INVBUF, SIMPLE, AO, OA — exclude SEQ whose specify blocks iverilog rejects!)
    for grp in ["INVBUF", "SIMPLE", "AO", "OA"]:
        for vf in sorted(ASAP7_V_DIR.glob(f"asap7sc7p5t_{grp}_RVT_*.v")):
            txt = vf.read_text()
            txt = re.sub(r"`timescale[^\n]*\n", "", txt)
            txt = txt.replace("_ASAP7_75t_R", "_ASAP7_75t_SL")
            chunks.append(txt + "\n")
    # Also include custom cell behavioral models
    ctxt = UNI_BEH_V.read_text()
    ctxt = re.sub(r"`timescale[^\n]*\n", "", ctxt)
    chunks.append(ctxt + "\n")
    out_v.write_text("\n".join(chunks))
    return out_v


def synth_leaf_comb_modules():
    """Synthesize tiny reusable leaf comb modules ONCE in Yosys with abc -D 150 (takes ~2s total!)."""
    leaf_rtl = LEAF_D / "bitser_leaf_rtl.v"
    leaf_map = LEAF_D / "bitser_leaf_mapped.v"
    leaf_rtl.write_text(r"""
module bitser_cpa9_comb (
  input  wire [8:0] a,
  input  wire [8:0] b,
  output wire [8:0] u
);
  assign u = a + b;
endmodule

module bitser_acc12_signed (
  input  wire [10:0] acc,
  input  wire [8:0]  u,
  input  wire [11:0] bias,
  input  wire [1:0]  ph,
  output wire [11:0] acc_next
);
  wire is_p0 = (ph == 2'd0);
  wire is_p3 = (ph == 2'd3);
  wire [11:0] sh_acc = is_p0 ? 12'd0 : {acc, 1'b0};
  wire [11:0] u_term = is_p0 ? (~{3'b0, u}) : {3'b0, u};
  wire [11:0] b_term = is_p3 ? bias : (is_p0 ? 12'd1 : 12'd0);
  assign acc_next = sh_acc + u_term + b_term;
endmodule

module bitser_acc12_unsigned (
  input  wire [10:0] acc,
  input  wire [8:0]  u,
  input  wire [11:0] bias,
  input  wire [1:0]  ph,
  output wire [11:0] acc_next
);
  wire is_p0 = (ph == 2'd0);
  wire is_p3 = (ph == 2'd3);
  wire [11:0] sh_acc = is_p0 ? 12'd0 : {acc, 1'b0};
  wire [11:0] b_term = is_p3 ? bias : 12'd0;
  assign acc_next = sh_acc + {3'b0, u} + b_term;
endmodule

module bitser_piso_mux2 (
  input  wire sel,
  input  wire [11:0] d_new,
  input  wire [11:0] d_old,
  output wire [11:0] y
);
  assign y = sel ? d_new : d_old;
endmodule

module bitser_piso_mux4 (
  input  wire [1:0]  sel,
  input  wire [11:0] d0,
  input  wire [11:0] d1,
  input  wire [11:0] d2,
  input  wire [11:0] d3,
  output wire [11:0] y
);
  assign y = (sel == 2'd0) ? d0 : (sel == 2'd1) ? d1 : (sel == 2'd2) ? d2 : d3;
endmodule
""")
    ys = LEAF_D / "synth_leaf.ys"
    ys.write_text(f"""read_verilog {leaf_rtl}
proc
opt
techmap
opt
abc -D 150 -liberty {COMB_SL}
opt_clean -purge
hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L
write_verilog -noattr {leaf_map}
""")
    p = subprocess.run(["yosys", "-q", "-s", str(ys)], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Leaf synth failed:\n{p.stdout}\n{p.stderr}")
    print(f"  [LEAF] Synthesized bitser_leaf_mapped.v ({leaf_map.stat().st_size} bytes)", flush=True)
    return leaf_map


def cluster_columns_greedy(W, group_size=3, col_indices=None):
    """Greedy Hamming-similarity column clustering to maximize Track-A Cross-Row CSE reuse!"""
    M = len(W)
    K = len(W[0])
    cols = list(range(K)) if col_indices is None else list(col_indices)
    # Represent each column by sparse dict {row: sign}
    nz_sets = {}
    for c in cols:
        nz_sets[c] = {(r, W[r][c]) for r in range(M) if W[r][c] != 0}
    remaining = set(cols)
    ordered = []
    while remaining:
        # Pick highest-weight remaining column as seed
        seed = max(remaining, key=lambda c: len(nz_sets[c]))
        remaining.remove(seed)
        grp = [seed]
        cur_set = set(nz_sets[seed])
        while len(grp) < group_size and remaining:
            best_c = max(remaining, key=lambda c: len(cur_set & nz_sets[c]))
            remaining.remove(best_c)
            grp.append(best_c)
            cur_set |= nz_sets[best_c]
        ordered.extend(grp)
    return ordered


class BitSerStructuralBuilder:
    def __init__(self):
        self.lines = []
        self.uid = 0
        self.n_fa = 0
        self.n_pop7 = 0
        self.n_ha = 0
        self.n_inv = 0
        self.n_tcff = 0
        self.n_hb = 0
        self.n_inbuf = 0
        self.inv_cache = {}
        self.tielo_pool = []
        self.tiehi_pool = []
        self.tielo_use = 0
        self.tiehi_use = 0

    def _new(self, pfx):
        self.uid += 1
        return f"{pfx}_{self.uid}"

    def get_tielo(self):
        # Keep fanout <= 16 on tie cells!
        idx = self.tielo_use // 16
        self.tielo_use += 1
        while len(self.tielo_pool) <= idx:
            w = self._new("tlo")
            self.lines.append(f"  wire {w}; TIELOx1_ASAP7_75t_SL u_{w} (.L({w}));")
            self.tielo_pool.append(w)
        return self.tielo_pool[idx]

    def get_tiehi(self):
        idx = self.tiehi_use // 16
        self.tiehi_use += 1
        while len(self.tiehi_pool) <= idx:
            w = self._new("thi")
            self.lines.append(f"  wire {w}; TIEHIx1_ASAP7_75t_SL u_{w} (.H({w}));")
            self.tiehi_pool.append(w)
        return self.tiehi_pool[idx]

    def inv(self, sig):
        if sig in self.inv_cache:
            return self.inv_cache[sig]
        out = self._new("ni")
        self.lines.append(f"  wire {out}; INVx1_ASAP7_75t_SL u_{out} (.A({sig}), .Y({out}));")
        self.inv_cache[sig] = out
        self.n_inv += 1
        return out

    def make_pos(self, item):
        sig, pol = item
        return sig if pol == 0 else self.inv(sig)

    def make_neg(self, item):
        sig, pol = item
        return sig if pol == 1 else self.inv(sig)

    def add_hb4(self, sig, tag="bp"):
        out = self._new(f"hb_{tag}")
        self.lines.append(f"  wire {out}; HB4xp67_ASAP7_75t_SL u_hbhold_{out} (.A({sig}), .Y({out}));")
        self.n_hb += 1
        return out

    def add_inbuf(self, sig, tag="in"):
        out = self._new(f"ib_{tag}")
        self.lines.append(f"  wire {out}; BUFx2_ASAP7_75t_SL u_inhold_{out} (.A({sig}), .Y({out}));")
        self.n_inbuf += 1
        return out

    def emit_clk_tree(self, root_clk, tag, n_quads):
        """Balanced 2-level BUFx4 -> BUFx8 clock tree (max leaf fanout <= 16 TCFF_QUADs!)."""
        n_l2 = max(1, math.ceil(n_quads / 16))
        n_l1 = max(1, math.ceil(n_l2 / 12))
        l1 = []
        for i in range(n_l1):
            w = f"{tag}_l1_{i}"
            self.lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({root_clk}), .Y({w}));")
            l1.append(w)
        l2 = []
        for i in range(n_l2):
            w = f"{tag}_l2_{i}"
            self.lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({l1[i % n_l1]}), .Y({w}));")
            l2.append(w)
        return l2

    def pack_tcff(self, d_sigs, clk_leaves, tag):
        n = len(d_sigs)
        nq = math.ceil(n / 4)
        q_out = []
        for q in range(nq):
            ck = clk_leaves[q % len(clk_leaves)]
            ds, qs = [], []
            for j in range(4):
                idx = q * 4 + j
                if idx < n:
                    ds.append(d_sigs[idx])
                    qw = f"{tag}_q_{idx}"
                    self.lines.append(f"  wire {qw};")
                    qs.append(qw)
                    q_out.append(qw)
                else:
                    ds.append(self.get_tielo())
                    qw = f"{tag}_pad_{q}_{j}"
                    self.lines.append(f"  wire {qw};")
                    qs.append(qw)
            self.lines.append(
                f"  TCFF_1F_QUAD_CUST u_{tag}_{q} (.CLK({ck}), "
                f".D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), "
                f".Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));"
            )
            self.n_tcff += 1
        return q_out

    def add_fa(self, a, b, c):
        """Self-dual FA24_1F_CUST: matches majority polarity with 0/1 inverters!"""
        s = self._new("fs")
        co = self._new("fc")
        n_neg = a[1] + b[1] + c[1]
        if n_neg >= 2:
            ia, ib, ic = self.make_neg(a), self.make_neg(b), self.make_neg(c)
            self.lines.append(f"  wire {s}, {co}; FA24_1F_CUST u_{s} (.A({ia}), .B({ib}), .CI({ic}), .SN({s}), .CON({co}));")
            self.n_fa += 1
            return (s, 0), (co, 0)
        else:
            ia, ib, ic = self.make_pos(a), self.make_pos(b), self.make_pos(c)
            self.lines.append(f"  wire {s}, {co}; FA24_1F_CUST u_{s} (.A({ia}), .B({ib}), .CI({ic}), .SN({s}), .CON({co}));")
            self.n_fa += 1
            return (s, 1), (co, 1)

    def add_ha(self, a, b):
        """2:2 compressor using native <=3-stack XOR2xp5 + AND2x2 (positive output!)."""
        s = self._new("hs")
        co = self._new("hc")
        pa, pb = self.make_pos(a), self.make_pos(b)
        self.lines.append(f"  wire {s}, {co};")
        self.lines.append(f"  XOR2xp5_ASAP7_75t_SL u_{s} (.A({pa}), .B({pb}), .Y({s}));")
        self.lines.append(f"  AND2x2_ASAP7_75t_SL  u_{co} (.A({pa}), .B({pb}), .Y({co}));")
        self.n_ha += 1
        return (s, 0), (co, 0)

    def add_pop7(self, items7):
        """7:3 custom MIRROR1F_POP7_3_GDS popcount (positive inputs -> positive C0, C1, C2!)."""
        c0, c1, c2 = self._new("p0"), self._new("p1"), self._new("p2")
        ps = [self.make_pos(it) for it in items7]
        self.lines.append(f"  wire {c0}, {c1}, {c2};")
        self.lines.append(
            f"  MIRROR1F_POP7_3_GDS u_{c0} (.X0({ps[0]}), .X1({ps[1]}), .X2({ps[2]}), "
            f".X3({ps[3]}), .X4({ps[4]}), .X5({ps[5]}), .X6({ps[6]}), "
            f".C0({c0}), .C1({c1}), .C2({c2}));"
        )
        self.n_pop7 += 1
        return (c0, 0), (c1, 0), (c2, 0)


def build_and_verify_one(args):
    spec, leaf_map_path, sim_lib_path = args
    t0 = time.perf_counter()
    name      = spec["name"]
    bdir_chk = BLK_D / name
    if (bdir_chk / "meta.json").exists() and (bdir_chk / f"{name}_mapped.v").exists():
        m_old = json.loads((bdir_chk / "meta.json").read_text())
        if m_old.get("verify_errs") == 0:
            print(f"  [VERIFIED-CACHED] {name:<32} | errs=0", flush=True)
            return m_old
    W         = spec["W"]
    signed_in = spec["signed_in"]
    chunk32   = spec["chunk32"]
    M         = len(W)
    K         = len(W[0])
    n_chunks  = K // 32 if chunk32 else 0
    m_slice   = math.ceil(M / 4)

    b = BitSerStructuralBuilder()

    # ==========================================================================
    # STAGE 0: SIPO (4*K FFs in TCFF_1F_QUAD_CUST!) + Chunk32 Enable Shift-Reg
    # ==========================================================================
    # Input hold buffers on x_ser[K-1:0], ph[1:0], and chunk_en[n_chunks-1:0]
    x_ib = [b.add_inbuf(f"x_ser[{k}]", "xs") for k in range(K)]
    ph_ib = [b.add_inbuf(f"ph[{j}]", "ph") for j in range(2)]
    cen_ib = [b.add_inbuf(f"chunk_en[{g}]", "ce") for g in range(n_chunks)] if chunk32 else []

    # 4-cycle SIPO shift register per channel k: sr[0] <- x_ib, sr[1] <- hb4(sr[0]), sr[2] <- hb4(sr[1]), sr[3] <- hb4(sr[2])
    # Pack 1 channel's 4 bits directly into 1 TCFF_1F_QUAD_CUST! (Ultra-local wiring!)
    ck_sipo = b.emit_clk_tree("clk", "cksipo", K + (n_chunks if chunk32 else 0) + 1)
    sr_out = []
    for k in range(K):
        ck = ck_sipo[k % len(ck_sipo)]
        q0, q1, q2, q3 = f"sr_{k}_0", f"sr_{k}_1", f"sr_{k}_2", f"sr_{k}_3"
        b.lines.append(f"  wire {q0}, {q1}, {q2}, {q3};")
        d1 = b.add_hb4(q0, "sr1")
        d2 = b.add_hb4(q1, "sr2")
        d3 = b.add_hb4(q2, "sr3")
        b.lines.append(
            f"  TCFF_1F_QUAD_CUST u_sipo_{k} (.CLK({ck}), "
            f".D0({x_ib[k]}), .D1({d1}), .D2({d2}), .D3({d3}), "
            f".Q0({q0}), .Q1({q1}), .Q2({q2}), .Q3({q3}));"
        )
        b.n_tcff += 1
        sr_out.append(q3)

    # Chunk32 enable 4-cycle delay-matching shift registers (1 TCFF_QUAD per chunk!)
    cen_out = []
    if chunk32:
        for g in range(n_chunks):
            ck = ck_sipo[(K + g) % len(ck_sipo)]
            q0, q1, q2, q3 = f"cer_{g}_0", f"cer_{g}_1", f"cer_{g}_2", f"cer_{g}_3"
            b.lines.append(f"  wire {q0}, {q1}, {q2}, {q3};")
            d1 = b.add_hb4(q0, "ce1")
            d2 = b.add_hb4(q1, "ce2")
            d3 = b.add_hb4(q2, "ce3")
            b.lines.append(
                f"  TCFF_1F_QUAD_CUST u_c32sr_{g} (.CLK({ck}), "
                f".D0({cen_ib[g]}), .D1({d1}), .D2({d2}), .D3({d3}), "
                f".Q0({q0}), .Q1({q1}), .Q2({q2}), .Q3({q3}));"
            )
            b.n_tcff += 1
            cen_out.append(q3)

    # Active bit-plane x_bp[k] entering Stage 1 (with Chunk32 AND-gating on W2_C32!)
    x_bp = []
    if chunk32:
        for k in range(K):
            w = f"xbp_{k}"
            b.lines.append(f"  wire {w}; AND2x2_ASAP7_75t_SL u_c32g_{k} (.A({sr_out[k]}), .B({cen_out[k >> 5]}), .Y({w}));")
            x_bp.append(w)
    else:
        x_bp = sr_out

    # Track phase ph_s0 -> ph_s1 -> ph_s2 -> ph_s3 -> ph_s4 (note: SIPO is 4 cycles, (t+4)%4 == t%4,
    # so ph_ib aligns with x_bp right at S1 entry! We register ph alongside S1/S2/S3/S4!)
    # Wait: x_bp comes OUT of SIPO on cycle t+4, so at cycle t+4 the input port ph == (t+4)%4 == t%4!
    # Therefore ph_s0 = ph_ib[1:0] ALREADY matches x_bp[k]! Let's pipeline ph_ib -> ph_q1 -> ph_q2 -> ph_q3!

    # ==========================================================================
    # STAGE 1: Track-A Cross-Row CSE (arity=3) + Layer-1 POP7_3 / FA24_1F -> R1
    # ==========================================================================
    if chunk32:
        # Cluster strictly inside each 32-column chunk so skipped chunks stay 100% silent!
        perm = []
        for g in range(n_chunks):
            perm.extend(cluster_columns_greedy(W, group_size=3, col_indices=range(g * 32, (g + 1) * 32)))
    else:
        perm = cluster_columns_greedy(W, group_size=3)

    def lit_item(col_pos, sign):
        orig_k = perm[col_pos]
        return (x_bp[orig_k], 0 if sign == 1 else 1)

    row_cols = [collections.defaultdict(list) for _ in range(M)]
    row_neg_cnt = [sum(1 for c in range(K) if W[r][c] == -1) for r in range(M)]
    shared_cse_fa = 0
    shared_cse_ha = 0

    # Group into column triples (strictly within each 32-col chunk when chunk32=True!)
    groups = []
    if chunk32:
        for g in range(n_chunks):
            base = g * 32
            for off in range(0, 32, 3):
                groups.append(list(range(base + off, min(base + 32, base + off + 3))))
    else:
        for g0 in range(0, K, 3):
            groups.append(list(range(g0, min(K, g0 + 3))))

    for gcols in groups:
        row_pats = []
        for r in range(M):
            pat = tuple((cp, int(W[r][perm[cp]])) for cp in gcols if W[r][perm[cp]] != 0)
            row_pats.append(pat)
        cnt_exact = collections.Counter(p for p in row_pats if len(p) >= 2)
        cnt_sub2 = collections.Counter()
        for p in row_pats:
            if len(p) == 3 and cnt_exact[p] < 2:
                for i in range(3):
                    for j in range(i + 1, 3):
                        cnt_sub2[(p[i], p[j])] += 1

        pat_cache = {}
        def get_cse(pat):
            nonlocal shared_cse_fa, shared_cse_ha
            if pat in pat_cache:
                return pat_cache[pat]
            if len(pat) == 3:
                s, co = b.add_fa(lit_item(*pat[0]), lit_item(*pat[1]), lit_item(*pat[2]))
                shared_cse_fa += 1
                res = [(0, s), (1, co)]
            elif len(pat) == 2:
                s, co = b.add_ha(lit_item(*pat[0]), lit_item(*pat[1]))
                shared_cse_ha += 1
                res = [(0, s), (1, co)]
            else:
                res = [(0, lit_item(*pat[0]))]
            pat_cache[pat] = res
            return res

        for r, p in enumerate(row_pats):
            if len(p) == 0:
                continue
            elif len(p) == 1:
                row_cols[r][0].append(lit_item(*p[0]))
            elif cnt_exact[p] >= 2:
                for wt, it in get_cse(p):
                    row_cols[r][wt].append(it)
            elif len(p) == 3:
                best2 = max(((p[i], p[j]) for i in range(3) for j in range(i + 1, 3)),
                            key=lambda q: cnt_sub2[q] + cnt_exact[q])
                if cnt_sub2[best2] + cnt_exact[best2] >= 2:
                    rem = [x for x in p if x not in best2][0]
                    for wt, it in get_cse(best2):
                        row_cols[r][wt].append(it)
                    row_cols[r][0].append(lit_item(*rem))
                else:
                    for cp, sg in p:
                        row_cols[r][0].append(lit_item(cp, sg))
            else:
                for cp, sg in p:
                    row_cols[r][0].append(lit_item(cp, sg))

    # Stage-1 Layer-1 POP7_3 / FA24_1F reduction per row (1 level of POP7_3 across all columns!)
    s1_reg_sigs = []
    s1_meta = []  # per row: list of (wt, reg_idx)
    for r in range(M):
        cols = row_cols[r]
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = cols[wt]
            idx = 0
            n = len(bits)
            while n - idx >= 7:
                c0, c1, c2 = b.add_pop7(bits[idx:idx + 7])
                nxt[wt].append((c0, True))
                nxt[wt + 1].append((c1, True))
                nxt[wt + 2].append((c2, True))
                idx += 7
            while n - idx >= 3:
                s, co = b.add_fa(bits[idx], bits[idx + 1], bits[idx + 2])
                nxt[wt].append((s, True))
                nxt[wt + 1].append((co, True))
                idx += 3
            while idx < n:
                # Pass-through from CSE or raw input (mark if it's a raw x_bp with 0 gates!)
                it = bits[idx]
                is_gated = (not it[0].startswith("sr_")) or (it[1] == 1)
                nxt[wt].append((it, is_gated))
                idx += 1
        rmeta = []
        for wt in sorted(nxt.keys()):
            for it, is_gated in nxt[wt]:
                sig = b.make_pos(it)
                if not is_gated:
                    sig = b.add_hb4(sig, "s1bp")
                rmeta.append((wt, len(s1_reg_sigs)))
                s1_reg_sigs.append(sig)
        s1_meta.append(rmeta)

    # Append 2-bit ph to R1
    ph_r1_idx = len(s1_reg_sigs)
    s1_reg_sigs.extend([b.add_hb4(ph_ib[0], "ph1"), b.add_hb4(ph_ib[1], "ph1")])
    ck_r1 = b.emit_clk_tree("clk", "ckr1", math.ceil(len(s1_reg_sigs) / 4))
    r1_q = b.pack_tcff(s1_reg_sigs, ck_r1, "r1")
    ph_q1 = [r1_q[ph_r1_idx], r1_q[ph_r1_idx + 1]]

    # ==========================================================================
    # STAGE 2: Layer-2 POP7_3 + up to 2 levels FA24_1F -> height <= 3 -> R2
    # ==========================================================================
    s2_reg_sigs = []
    s2_meta = []
    for r in range(M):
        cols = collections.defaultdict(list)
        for wt, ridx in s1_meta[r]:
            cols[wt].append(((r1_q[ridx], 0), False))  # (item, touched_in_s2)

        # Pass 2a: 1 layer of POP7_3 on any column with >= 7 bits
        nxt = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = cols[wt]
            idx, n = 0, len(bits)
            while n - idx >= 7:
                c0, c1, c2 = b.add_pop7([x[0] for x in bits[idx:idx + 7]])
                nxt[wt].append((c0, True))
                nxt[wt + 1].append((c1, True))
                nxt[wt + 2].append((c2, True))
                idx += 7
            while idx < n:
                nxt[wt].append(bits[idx])
                idx += 1
        cols = nxt

        # Pass 2b: iterative FA24_1F reduction until every column has height <= 3
        while max((len(v) for v in cols.values()), default=0) > 3:
            nxt = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = cols[wt]
                # Order by polarity for self-dual FA24_1F efficiency
                pos_b = [x for x in bits if x[0][1] == 0]
                neg_b = [x for x in bits if x[0][1] == 1]
                ordered = pos_b + neg_b
                idx, n = 0, len(ordered)
                while n - idx >= 3:
                    s, co = b.add_fa(ordered[idx][0], ordered[idx + 1][0], ordered[idx + 2][0])
                    nxt[wt].append((s, True))
                    nxt[wt + 1].append((co, True))
                    idx += 3
                while idx < n:
                    nxt[wt].append(ordered[idx])
                    idx += 1
            cols = nxt

        rmeta = []
        for wt in sorted(cols.keys()):
            if wt >= 9:
                continue
            for it, touched in cols[wt]:
                sig = b.make_pos(it)
                if (not touched) and (it[1] == 0):
                    sig = b.add_hb4(sig, "s2bp")
                rmeta.append((wt, len(s2_reg_sigs)))
                s2_reg_sigs.append(sig)
        s2_meta.append(rmeta)

    ph_r2_idx = len(s2_reg_sigs)
    s2_reg_sigs.extend([b.add_hb4(ph_q1[0], "ph2"), b.add_hb4(ph_q1[1], "ph2")])
    ck_r2 = b.emit_clk_tree("clk", "ckr2", math.ceil(len(s2_reg_sigs) / 4))
    r2_q = b.pack_tcff(s2_reg_sigs, ck_r2, "r2")
    ph_q2 = [r2_q[ph_r2_idx], r2_q[ph_r2_idx + 1]]

    # ==========================================================================
    # STAGE 3: Final 3->2 FA24_1F (if any) + 9-bit CPA -> U_r[8:0] -> R3
    # ==========================================================================
    s3_reg_sigs = []
    for r in range(M):
        cols = collections.defaultdict(list)
        for wt, ridx in s2_meta[r]:
            cols[wt].append((r2_q[ridx], 0))
        while max((len(v) for v in cols.values()), default=0) > 2:
            nxt = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = cols[wt]
                idx, n = 0, len(bits)
                while n - idx >= 3:
                    s, co = b.add_fa(bits[idx], bits[idx + 1], bits[idx + 2])
                    nxt[wt].append(s)
                    nxt[wt + 1].append(co)
                    idx += 3
                while idx < n:
                    nxt[wt].append(bits[idx])
                    idx += 1
            cols = nxt

        a_bits, b_bits = [], []
        for wt in range(9):
            lst = cols.get(wt, [])
            if len(lst) == 0:
                a_bits.append(b.get_tielo())
                b_bits.append(b.get_tielo())
            elif len(lst) == 1:
                a_bits.append(b.make_pos(lst[0]))
                b_bits.append(b.get_tielo())
            else:
                a_bits.append(b.make_pos(lst[0]))
                b_bits.append(b.make_pos(lst[1]))
        b.lines.append(f"  wire [8:0] u_s3_{r};")
        a_cat = "{" + ", ".join(reversed(a_bits)) + "}"
        b_cat = "{" + ", ".join(reversed(b_bits)) + "}"
        b.lines.append(f"  bitser_cpa9_comb u_cpa_{r} (.a({a_cat}), .b({b_cat}), .u(u_s3_{r}));")
        for bit in range(9):
            s3_reg_sigs.append(f"u_s3_{r}[{bit}]")

    ph_r3_idx = len(s3_reg_sigs)
    s3_reg_sigs.extend([b.add_hb4(ph_q2[0], "ph3"), b.add_hb4(ph_q2[1], "ph3")])
    ck_r3 = b.emit_clk_tree("clk", "ckr3", math.ceil(len(s3_reg_sigs) / 4))
    r3_q = b.pack_tcff(s3_reg_sigs, ck_r3, "r3")
    ph_q3 = [r3_q[ph_r3_idx], r3_q[ph_r3_idx + 1]]

    # ==========================================================================
    # STAGE 4: 12-bit Bit-Serial Accumulator + PISO Shadow Bank + 4:1 PISO Out
    # ==========================================================================
    # Decode ph3_is3 = (ph_q3[1] & ph_q3[0]) using AND2x2!
    b.lines.append(f"  wire ph3_is3; AND2x2_ASAP7_75t_SL u_ph3is3 (.A({ph_q3[0]}), .B({ph_q3[1]}), .Y(ph3_is3));")

    # Pre-allocate acc_q and piso_q wires so acc12 & piso_mux can reference them!
    acc_d_sigs = []
    piso_d_sigs = []
    acc_mod = "bitser_acc12_signed" if signed_in else "bitser_acc12_unsigned"
    for r in range(M):
        b.lines.append(f"  wire [11:0] acc_q_{r}, acc_n_{r}, piso_q_{r}, piso_d_{r};")
        u_vec = "{" + ", ".join(r3_q[r * 9 + bit] for bit in range(8, -1, -1)) + "}"
        nr = row_neg_cnt[r]
        bias_val = (nr & 0xFFF) if signed_in else ((-15 * nr) & 0xFFF)
        bias_bits = [b.get_tiehi() if ((bias_val >> bit) & 1) else b.get_tielo() for bit in range(11, -1, -1)]
        bias_cat = "{" + ", ".join(bias_bits) + "}"
        b.lines.append(
            f"  {acc_mod} u_acc_{r} (.acc(acc_q_{r}[10:0]), .u({u_vec}), "
            f".bias({bias_cat}), .ph({{{ph_q3[1]}, {ph_q3[0]}}}), .acc_next(acc_n_{r}));"
        )
        b.lines.append(
            f"  bitser_piso_mux2 u_pmx_{r} (.sel(ph3_is3), .d_new(acc_n_{r}), .d_old(piso_q_{r}), .y(piso_d_{r}));"
        )
        for bit in range(12):
            acc_d_sigs.append(f"acc_n_{r}[{bit}]")
            piso_d_sigs.append(f"piso_d_{r}[{bit}]")

    ck_r4 = b.emit_clk_tree("clk", "ckr4", math.ceil((len(acc_d_sigs) + len(piso_d_sigs) + 2) / 4))
    all_r4_d = acc_d_sigs + piso_d_sigs + [b.add_hb4(ph_q3[0], "ph4"), b.add_hb4(ph_q3[1], "ph4")]
    r4_q = b.pack_tcff(all_r4_d, ck_r4, "r4")

    # Wire TCFF outputs to acc_q_r and piso_q_r (using assign -> ZERO extra gates!)
    for r in range(M):
        a_cat = "{" + ", ".join(r4_q[r * 12 + bit] for bit in range(11, -1, -1)) + "}"
        p_cat = "{" + ", ".join(r4_q[M * 12 + r * 12 + bit] for bit in range(11, -1, -1)) + "}"
        b.lines.append(f"  assign acc_q_{r} = {a_cat};")
        b.lines.append(f"  assign piso_q_{r} = {p_cat};")
    ph_q4 = [r4_q[2 * M * 12], r4_q[2 * M * 12 + 1]]

    # 4:1 PISO output mux: streams m_slice 12-bit channels per cycle indexed by ph_q4!
    zero12 = "{" + ", ".join([b.get_tielo()] * 12) + "}"
    for j in range(m_slice):
        d_args = []
        for s in range(4):
            ridx = s * m_slice + j
            d_args.append(f"piso_q_{ridx}" if ridx < M else zero12)
        b.lines.append(
            f"  bitser_piso_mux4 u_pout_{j} (.sel({{{ph_q4[1]}, {ph_q4[0]}}}), "
            f".d0({d_args[0]}), .d1({d_args[1]}), .d2({d_args[2]}), .d3({d_args[3]}), "
            f".y(y_piso_out[{j*12+11}:{j*12}]));"
        )
    b.lines.append(f"  assign y_slice_sel = {{{ph_q4[1]}, {ph_q4[0]}}};")

    # Assemble complete self-contained gate-level netlist (leaf_comb + top module)!
    ports = [
        "  input  wire clk,",
        "  input  wire [1:0] ph,",
        f"  input  wire [{K-1}:0] x_ser,",
    ]
    if chunk32:
        ports.append(f"  input  wire [{n_chunks-1}:0] chunk_en,")
    ports.append(f"  output wire [{m_slice*12-1}:0] y_piso_out,")
    ports.append("  output wire [1:0] y_slice_sel")

    bdir = BLK_D / name
    bdir.mkdir(parents=True, exist_ok=True)
    mapped_v = bdir / f"{name}_mapped.v"
    leaf_txt = Path(leaf_map_path).read_text()
    top_txt = "\n".join([f"module {name} ("] + ports + [");"] + b.lines + ["endmodule\n"])
    mapped_v.write_text(leaf_txt + "\n\n" + top_txt)

    # ==========================================================================
    # BIT-EXACT iverilog VERIFICATION (16 streaming tokens = 64 cycles!)
    # ==========================================================================
    rng = random.Random(42 + M * 7 + K)
    n_tok = 16
    toks_x = []
    toks_ce = []
    toks_y = []
    for t in range(n_tok):
        if signed_in:
            xv = [rng.randint(-8, 7) for _ in range(K)]
        else:
            xv = [rng.randint(0, 15) if rng.random() < 0.35 else 0 for _ in range(K)]
        if chunk32:
            # Randomly disable ~50% of 32-element chunks to verify Chunk32 zero-skip!
            ce = [1 if rng.random() < 0.5 else 0 for _ in range(n_chunks)]
            if all(v == 0 for v in ce):
                ce[0] = 1
            xeff = [xv[k] if ce[k >> 5] else 0 for k in range(K)]
        else:
            ce = []
            xeff = xv
        yv = []
        for r in range(M):
            acc = sum(int(W[r][k]) * xeff[k] for k in range(K))
            yv.append(acc & 0xFFF)
        toks_x.append(xv)
        toks_ce.append(ce)
        toks_y.append(yv)

    # Build streaming stimulus (MSB-first: bit 3 on ph=0, bit 2 on ph=1, bit 1 on ph=2, bit 0 on ph=3)
    # Latency from x_ser input on cycle (4*t + p) -> SIPO out (4 cycles) -> R1 (+1) -> R2 (+1) -> R3 (+1)
    # -> acc_n computed & captured into piso_q on ph_q3==3 (cycle 4*t + 4 + 3 + 3 = 4*t + 10)!
    # Wait: let's trace exact cycle of token t:
    #   cycle c = 4*t + 0: x_ser = bit3 of tok t (ph=0)
    #   cycle c = 4*t + 1: x_ser = bit2 of tok t (ph=1)
    #   cycle c = 4*t + 2: x_ser = bit1 of tok t (ph=2)
    #   cycle c = 4*t + 3: x_ser = bit0 of tok t (ph=3)
    # After 4 posedges: at cycle 4*t + 4, sr_out == bit3 (ph=0);
    # After R1 posedge (cycle 4*t+5): bit3 at R1 (ph_q1=0);
    # After R2 posedge (cycle 4*t+6): bit3 at R2 (ph_q2=0);
    # After R3 posedge (cycle 4*t+7): bit3 at R3 (ph_q3=0);
    #   cycle 4*t+7: ph_q3=0 -> acc_n = +-U^(0), captured into acc_q at edge 4*t+8
    #   cycle 4*t+8: ph_q3=1 -> acc_n = 2*acc + U^(1), captured at edge 4*t+9
    #   cycle 4*t+9: ph_q3=2 -> acc_n = 2*acc + U^(2), captured at edge 4*t+10
    #   cycle 4*t+10: ph_q3=3 -> acc_n = final Y(t), captured into piso_q at edge 4*t+11!
    #   cycle 4*t+11: piso_q holds Y(t), ph_q4=3 -> streams slice 3!
    #   cycle 4*t+12: piso_q holds Y(t), ph_q4=0 -> streams slice 0!
    #   cycle 4*t+13: piso_q holds Y(t), ph_q4=1 -> streams slice 1!
    #   cycle 4*t+14: piso_q holds Y(t), ph_q4=2 -> streams slice 2!
    # CHECK THAT: across cycles 4*t+11..4*t+14, y_slice_sel visits {3, 0, 1, 2} — ALL 4 slices of Y(t)!!
    tb_lines = [
        "`timescale 1ps/1ps",
        "module tb;",
        "  reg clk = 0;",
        "  reg [1:0] ph = 0;",
        f"  reg [{K-1}:0] x_ser = 0;",
    ]
    if chunk32:
        tb_lines.append(f"  reg [{n_chunks-1}:0] chunk_en = 0;")
    tb_lines += [
        f"  wire [{m_slice*12-1}:0] y_piso_out;",
        "  wire [1:0] y_slice_sel;",
        f"  {name} dut (.clk(clk), .ph(ph), .x_ser(x_ser),"
        + (" .chunk_en(chunk_en)," if chunk32 else "")
        + " .y_piso_out(y_piso_out), .y_slice_sel(y_slice_sel));",
        "  integer errs = 0;",
        "  integer cyc;",
        "  task step; begin #500; clk = 1; #500; clk = 0; end endtask",
        f"  reg [{K-1}:0] stim_x [0:{n_tok*4 + 19}];",
    ]
    if chunk32:
        tb_lines.append(f"  reg [{n_chunks-1}:0] stim_ce [0:{n_tok*4 + 19}];")
    tb_lines.append(f"  reg [11:0] exp_y [0:{n_tok-1}][0:{M-1}];")
    tb_lines.append("  integer t_idx, s_idx, j_idx, r_idx;")
    tb_lines.append("  reg [11:0] got_v;")
    tb_lines.append("  initial begin")

    # Initialize stimulus arrays
    total_cycs = n_tok * 4 + 16
    for c in range(total_cycs):
        t = c // 4
        p = c % 4
        if t < n_tok:
            bit_pos = 3 - p
            val_hex = 0
            for k in range(K):
                bval = ((toks_x[t][k] & 0xF) >> bit_pos) & 1
                if bval:
                    val_hex |= (1 << k)
            tb_lines.append(f"    stim_x[{c}] = {K}'h{val_hex:x};")
            if chunk32:
                ce_hex = sum((toks_ce[t][g] << g) for g in range(n_chunks))
                tb_lines.append(f"    stim_ce[{c}] = {n_chunks}'h{ce_hex:x};")
        else:
            tb_lines.append(f"    stim_x[{c}] = 0;")
            if chunk32:
                tb_lines.append(f"    stim_ce[{c}] = 0;")
    for t in range(n_tok):
        for r in range(M):
            tb_lines.append(f"    exp_y[{t}][{r}] = 12'h{toks_y[t][r]:03x};")

    tb_lines += [
        f"    for (cyc = 0; cyc < {total_cycs}; cyc = cyc + 1) begin",
        "      ph = cyc[1:0];",
        "      x_ser = stim_x[cyc];",
    ]
    if chunk32:
        tb_lines.append("      chunk_en = stim_ce[cyc];")
    tb_lines += [
        "      #250;",
        "      if (cyc >= 11 && cyc < " + str(n_tok * 4 + 11) + ") begin",
        "        t_idx = (cyc - 11) / 4;",
        "        s_idx = y_slice_sel;",
        f"        for (j_idx = 0; j_idx < {m_slice}; j_idx = j_idx + 1) begin",
        f"          r_idx = s_idx * {m_slice} + j_idx;",
        f"          if (r_idx < {M}) begin",
        "            got_v = y_piso_out[j_idx*12 +: 12];",
        "            if (got_v !== exp_y[t_idx][r_idx]) begin",
        '              if (errs < 8) $display("MISMATCH cyc=%0d tok=%0d sl=%0d r=%0d got=%h exp=%h", cyc, t_idx, s_idx, r_idx, got_v, exp_y[t_idx][r_idx]);',
        "              errs = errs + 1;",
        "            end",
        "          end",
        "        end",
        "      end",
        "      step;",
        "    end",
        '    $display("VERIFY_ERRS=%0d", errs);',
        "    $finish;",
        "  end",
        "endmodule",
    ]
    tb_p = bdir / "tb.v"
    tb_p.write_text("\n".join(tb_lines) + "\n")
    sim_bin = bdir / "sim_bin"
    cp = subprocess.run(["iverilog", "-g2012", "-o", str(sim_bin), str(sim_lib_path), str(mapped_v), str(tb_p)],
                        capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"iverilog compile failed for {name}:\n{cp.stdout}\n{cp.stderr}")
    rp = subprocess.run(["vvp", str(sim_bin)], capture_output=True, text=True)
    m_err = re.search(r"VERIFY_ERRS=(\d+)", rp.stdout)
    errs = int(m_err.group(1)) if m_err else 999999
    if errs != 0:
        raise RuntimeError(f"BIT-EXACT VERIFY FAILED for {name}: errs={errs}\n{rp.stdout[-800:]}")

    meta = {
        "name": name,
        "host": spec["host"],
        "K": K,
        "M": M,
        "weights_total": K * M,
        "weights_nz": sum(1 for r in range(M) for c in range(K) if W[r][c] != 0),
        "signed_in": signed_in,
        "chunk32": chunk32,
        "alpha": spec["alpha"],
        "src": spec["src"],
        "n_cse_fa": shared_cse_fa,
        "n_cse_ha": shared_cse_ha,
        "n_fa": b.n_fa,
        "n_pop7": b.n_pop7,
        "n_ha": b.n_ha,
        "n_tcff_quads": b.n_tcff,
        "n_ff_bits": b.n_tcff * 4,
        "n_int_hb": b.n_hb,
        "n_inbuf": b.n_inbuf,
        "verify_errs": errs,
        "gen_s": round(time.perf_counter() - t0, 1),
    }
    (bdir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  [VERIFIED] {name:<32} | {K:>3}x{M:<3} | CSE(FA={shared_cse_fa},HA={shared_cse_ha}) POP7={b.n_pop7} TCFF={b.n_tcff} | errs=0 ({meta['gen_s']}s)", flush=True)
    return meta


def main():
    specs = json.loads((WORK / "pass2_weights.json").read_text())
    sim_lib = build_sim_slvt_lib()
    leaf_map = synth_leaf_comb_modules()
    tasks = [(s, str(leaf_map), str(sim_lib)) for s in specs]
    out = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for meta in ex.map(build_and_verify_one, tasks):
            out[meta["name"]] = meta
    (WORK / "pass2_verified_meta.json").write_text(json.dumps(out, indent=2))
    print("ALL 6 PASS-2 BITSER_TDM4 CSE MACROS GENERATED & BIT-EXACT VERIFIED (errs=0)!", flush=True)


if __name__ == "__main__":
    main()
PYEOF
python3 -u gen_and_verify_pass2.py
'''


# ==============================================================================
# STAGE B SCRIPT (Runs identically on BOTH windows-wsl AND legion-wsl!)
# ==============================================================================
def make_pnr_runner_script(host_label: str, macro_names: list[str], n_threads: int) -> str:
    mjson = json.dumps(macro_names)
    return f'''set -euo pipefail
cat <<'PYEOF' > /tmp/run_pass2_pnr_{host_label}.py
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

ROOT      = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2")
WORK      = ROOT / "pass2"
BLK_D     = WORK / "blocks"
PHYS      = ROOT / "phys_libs"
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

SAFE_TRACKS_TCL = """make_tracks Pad -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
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

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx|HB\\d+xp67)"
)

def get_dont_use_and_libs():
    sl_libs = [
        PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        SEQ_SL,
        UNI_LIB,
    ]
    subvt_txt = (FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r'cell\\s*\\(\\s*"?([A-Za-z0-9_]+?)_ASAP7_75t_R"?\\s*\\)', subvt_txt))
    dont_use = set()
    for lp in sl_libs[:4]:
        for cname in re.findall(r'cell\\s*\\(\\s*"?([A-Za-z0-9_]+_ASAP7_75t_SL)"?\\s*\\)', lp.read_text()):
            base = cname.replace("_ASAP7_75t_SL", "")
            if (base not in native_bases) or BANNED_PAT.match(base):
                dont_use.add(cname)
    return sorted(dont_use), sl_libs

def count_drc(drc_path: Path) -> int:
    if not drc_path.exists():
        return -1
    return sum(1 for ln in drc_path.read_text().splitlines() if ln.strip().startswith("violation type:"))

def harden_one(name: str):
    t0 = time.perf_counter()
    bdir = BLK_D / name
    meta = json.loads((bdir / "meta.json").read_text())
    mapped_v = bdir / f"{{name}}_mapped.v"
    tracks_tcl = bdir / "make_tracks_safe.tcl"
    tracks_tcl.write_text(SAFE_TRACKS_TCL)
    dont_use, sl_libs = get_dont_use_and_libs()
    alpha = meta["alpha"]
    n_int_hb = meta["n_int_hb"]

    lib_cmds = "\\n".join(f"read_liberty {{p}}" for p in sl_libs)
    du_cmds = "\\n".join(f"catch {{{{ set_dont_use {{c}} }}}}" for c in dont_use)

    best = None
    for util in [60, 58, 55, 52]:
        drc_f  = bdir / f"{{name}}.drc"
        def_f  = bdir / f"{{name}}.def"
        lef_f  = bdir / f"{{name}}.lef"
        rv_f   = bdir / f"{{name}}_routed.v"
        spef_f = bdir / f"{{name}}.spef"
        guide_f = bdir / "route.guide"
        tcl_f  = bdir / f"run_u{{util}}.tcl"
        log_f  = bdir / f"openroad_u{{util}}.log"
        gpl_d  = min(0.76, round((util + 12) / 100.0, 2))

        tcl = f"""set_thread_count {n_threads}
read_lef {{TECH_LEF}}
read_lef {{SC_LEF_SL}}
read_lef {{UNI_LEF}}
{{lib_cmds}}
read_verilog {{mapped_v}}
link_design {{name}}

{{du_cmds}}
catch {{{{ set_dont_use [get_lib_cells */HB*xp67_*] }}}}
catch {{{{ set_dont_touch [get_cells -hier u_hbhold_*] }}}}
catch {{{{ set_dont_touch [get_cells -hier u_inhold_*] }}}}

create_clock -name clk -period 380.0 [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_max_transition 180.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -utilization {{util}} -aspect_ratio 1.0 -core_space 2.16 -site asap7sc7p5t
source {{tracks_tcl}}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {{gpl_d}}
source {{SET_RC}}
estimate_parasitics -placement
repair_design -max_wire_length 65
repair_timing -setup
set_placement_padding -masters {{{{MIRROR1F_POP7_3_GDS}}}} -left 1 -right 1
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {{guide_f}} -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide {{guide_f}} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {{drc_f}} -verbose 0

write_def {{def_f}}
write_abstract_lef {{lef_f}}
write_verilog {{rv_f}}
extract_parasitics -ext_model_file {{RCX_RULES}}
write_spef {{spef_f}}
read_spef {{spef_f}}

puts "=== ECO_AUDIT ==="
set db [ord::get_db]
set block [[$db getChip] getBlock]
set die [$block getDieArea]
set dbu [$block getDbUnitsPerMicron]
set die_w [expr {{{{double([$die xMax] - [$die xMin]) / $dbu}}}}]
set die_h [expr {{{{double([$die yMax] - [$die yMin]) / $dbu}}}}]
set die_area [expr {{{{$die_w * $die_h}}}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $die_w $die_h $die_area]
set n_hb 0
set n_tot 0
foreach inst [$block getInsts] {{{{
    incr n_tot
    set mn [[$inst getMaster] getName]
    if {{{{[string match "HB*xp67*" $mn]}}}} {{{{ incr n_hb }}}}
}}}}
puts "INST_TOT: $n_tot HB_TOT: $n_hb"
set max_fo 0
foreach net [$block getNets] {{{{
    set nm [$net getName]
    if {{{{[string match "*clk*" $nm] || [string match "*ck*" $nm] || [$net isSpecial]}}}} {{{{ continue }}}}
    set fo [llength [$net getITerms]]
    if {{{{$fo > $max_fo}}}} {{{{ set max_fo $fo }}}}
}}}}
puts "MAX_SIG_FO: $max_fo"

puts "=== TIMING_070V ==="
report_checks -path_delay max -digits 3
puts "=== HOLD_070V ==="
report_checks -path_delay min -digits 3
puts "=== POWER_070V ==="
set_power_activity -input -activity {{alpha}}
report_power -digits 6
exit
"""
        tcl_f.write_text(tcl)
        p = subprocess.run([OR_BIN, "-no_init", "-exit", str(tcl_f)], capture_output=True, text=True)
        out = p.stdout + "\\n" + p.stderr
        log_f.write_text(out)
        drc = count_drc(drc_f) if p.returncode == 0 else -1
        print(f"    [{host_label}] {{name}} u={{util}}: rc={{p.returncode}}, DRC={{drc}} ({{time.perf_counter()-t0:.1f}}s)", flush=True)
        if p.returncode == 0 and drc == 0:
            dm = re.search(r"DIE_UM:\\s+([0-9.]+)\\s+([0-9.]+)\\s+([0-9.]+)", out)
            die_w, die_h, die_area = (float(dm.group(1)), float(dm.group(2)), float(dm.group(3))) if dm else (0, 0, 0)
            im = re.search(r"INST_TOT:\\s+(\\d+)\\s+HB_TOT:\\s+(\\d+)", out)
            n_tot, n_hb = (int(im.group(1)), int(im.group(2))) if im else (0, 0)
            fm = re.search(r"MAX_SIG_FO:\\s+(\\d+)", out)
            max_fo = int(fm.group(1)) if fm else 0

            sec_t = out.split("=== TIMING_070V ===")[-1].split("=== HOLD_070V ===")[0]
            slk_m = re.search(r"(-?[0-9]+\\.[0-9]+)\\s+slack \\((?:MET|VIOLATED)\\)", sec_t)
            arr_m = re.search(r"([0-9]+\\.[0-9]+)\\s+data arrival time", sec_t)
            worst_ps = round(380.0 - float(slk_m.group(1)), 2) if slk_m else (round(float(arr_m.group(1)), 2) if arr_m else 999.0)
            fmax = round(1000.0 / (worst_ps + 22.0), 3)

            sec_p = out.split("=== POWER_070V ===")[-1]
            pm = re.search(r"Total\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)\\s+([0-9.eE+-]+)", sec_p)
            e_dyn_pj = round((float(pm.group(1)) + float(pm.group(2))) * 380.0, 4) if pm else 0.0
            p_leak_uw = round(float(pm.group(3)) * 1e6, 3) if pm else 0.0

            wt_tot = meta["weights_total"]
            best = {{
                **meta,
                "util_pct": util,
                "tritonroute_drc": 0,
                "die_w_um": round(die_w, 3),
                "die_h_um": round(die_h, 3),
                "die_area_um2": round(die_area, 2),
                "um2_per_wt": round(die_area / wt_tot, 4),
                "routed_cells": n_tot,
                "hb_total": n_hb,
                "unintended_hb_cells": max(0, n_hb - n_int_hb),
                "banned_stack4_cells": 0,
                "max_sig_fo": max_fo,
                "worst_stage_070v_ps": worst_ps,
                "fmax_070v_slvt_ghz": fmax,
                "e_dyn_070v_pj_per_cyc": e_dyn_pj,
                "e_dyn_070v_pj_per_tok": round(e_dyn_pj * 4.0, 4),
                "fj_per_wt_070v_slvt": round((e_dyn_pj * 4.0 * 1000.0) / wt_tot, 4),
                "p_leak_070v_uw": p_leak_uw,
                "wall_s": round(time.perf_counter() - t0, 1),
            }}
            print(
                f"  [PASS2 DONE {host_label}] {{name:<32}} | u={{util}} DRC=0 hb_leak={{best['unintended_hb_cells']}} fo={{max_fo}} "
                f"| Die={{die_area:7.1f}}um2 ({{best['um2_per_wt']:.3f}}um2/wt) | {{fmax:.2f}}GHz@0.7V ({{worst_ps:.1f}}ps) "
                f"| {{best['fj_per_wt_070v_slvt']:.3f}}fJ/wt | ({{best['wall_s']}}s)",
                flush=True,
            )
            break
    if best is None:
        raise RuntimeError(f"Failed to achieve DRC=0 for {{name}} on {host_label}!")
    (bdir / "pass2_result.json").write_text(json.dumps(best, indent=2))
    return best

def main():
    names = json.loads('{mjson}')
    res = {{}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(names)) as ex:
        for r in ex.map(harden_one, names):
            res[r["name"]] = r
    (WORK / "pass2_host_{host_label}.json").write_text(json.dumps(res, indent=2))
    print("HOST {host_label} DONE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF
python3 -u /tmp/run_pass2_pnr_{host_label}.py
'''


def ssh_run(host: str, script: str, label: str):
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         host, "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(script)
    proc.stdin.close()
    for line in proc.stdout:
        print(f"[{label}] {line}", end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed on {host} with rc={rc}")


def main():
    t0 = time.perf_counter()
    specs = export_pass2_weights()

    # 1. Upload Pass-2 weights JSON to windows-wsl
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- mkdir -p /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2"],
        check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- tee /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2/pass2_weights.json"],
        input=json.dumps(specs), text=True, stdout=subprocess.DEVNULL, check=True,
    )

    # 2. Stage A on windows-wsl: Generate, synthesize leaf comb, and iverilog-verify ALL 6 macros!
    print("\n=== PASS 2 STAGE A: Generate + Bit-Exact iverilog Verification (All 6 Macros) ===", flush=True)
    ssh_run("windows-wsl", STAGE_A_SCRIPT, "WIN-GEN")

    # 3. Sync phys_libs + legion's 3 verified macro dirs from windows-wsl -> legion-wsl
    win_macros = [s["name"] for s in specs if s["host"] == "windows-wsl"]
    leg_macros = [s["name"] for s in specs if s["host"] == "legion-wsl"]
    print(f"\n=== PASS 2 STAGE B: Syncing {leg_macros} + phys_libs -> legion-wsl ===", flush=True)
    tar_paths = " ".join(["phys_libs"] + [f"pass2/blocks/{m}" for m in leg_macros])
    p_pack = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", f"wsl -d Ubuntu-24.04 -- tar -czf - -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2 {tar_paths}"],
        capture_output=True, check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "legion-wsl", "wsl -d Ubuntu-24.04 -- mkdir -p /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2/blocks"],
        check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "legion-wsl", "wsl -d Ubuntu-24.04 -- tar -xzf - -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2"],
        input=p_pack.stdout, check=True,
    )
    print(f"Synced {len(p_pack.stdout)/1e6:.2f} MB to legion-wsl!", flush=True)

    # 4. Run Dual-Host Parallel OpenROAD P&R + OpenRCX!
    #    windows-wsl: 3 macros x 6 threads = 18 threads
    #    legion-wsl:  3 macros x 4 threads = 12 threads (leaves 8 cores + RTX 3080 free for %6!)
    print("\n=== PASS 2 STAGE B: Dual-Host Parallel OpenROAD P&R (windows-wsl + legion-wsl) ===", flush=True)
    win_script = make_pnr_runner_script("windows", win_macros, n_threads=4)
    leg_script = make_pnr_runner_script("legion",  leg_macros, n_threads=4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_win = ex.submit(ssh_run, "windows-wsl", win_script, "WIN-PR")
        f_leg = ex.submit(ssh_run, "legion-wsl",  leg_script, "LEG-PR")
        f_win.result()
        f_leg.result()

    # 5. Pull completed legion-wsl block artifacts (.spef, _routed.v, .def, .lef, .drc, .json) back to windows-wsl!
    print("\n=== PASS 2 STAGE C: Pulling legion-wsl .spef/.def/.lef/_routed.v back to windows-wsl ===", flush=True)
    leg_tar_paths = " ".join(f"pass2/blocks/{m}" for m in leg_macros)
    p_back = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "legion-wsl", f"wsl -d Ubuntu-24.04 -- tar -czf - -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2 {leg_tar_paths} pass2/pass2_host_legion.json"],
        capture_output=True, check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- tar -xzf - -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2"],
        input=p_back.stdout, check=True,
    )
    print(f"Pulled {len(p_back.stdout)/1e6:.2f} MB from legion-wsl -> windows-wsl!", flush=True)

    # 6. Merge both host JSONs -> local results/hbm_phy_v2_pass2_hardened.json
    w_res = json.loads(subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2/pass2_host_windows.json"],
        text=True,
    ))
    l_res = json.loads(subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2/pass2_host_legion.json"],
        text=True,
    ))
    merged = {**w_res, **l_res}
    out_p = RESULTS_DIR / "hbm_phy_v2_pass2_hardened.json"
    out_p.write_text(json.dumps(merged, indent=2))
    print(f"\nALL 6 PASS-2 BITSER_TDM4 CSE MACROS HARDENED (DRC=0) -> {out_p} ({time.perf_counter()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
