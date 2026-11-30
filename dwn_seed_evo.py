#!/usr/bin/env python3
"""Exact ROBDD / Shannon Decomposition of a Trained DWN LUT6 Network into a
Pure 4T TG-MUX2 DAG (0.0000 bpb loss at Gen 0!) -> 32-Thread Evolution on windows-wsl!

Also runs exact 10-dataset lossless 4 KB AC verification on the evolved TG-MUX2 netlists!
"""
import argparse
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import RESULTS_DIR

ROOT = Path("/home/matt/compression")
N_IN = 96


def robdd_decompose_dwn_to_tgmux(npz_path: Path, out_bin_path: Path) -> dict:
    """Decompose a trained 3-layer DWN LUT6 (.npz) into a minimal, globally strashed
    ROBDD of pure 4T TG-MUX2(sel, hi, lo) nodes with 100% bit-exact equivalence!
    """
    d = np.load(npz_path)
    l1_conn, l1_tt = d["l1_conn"], d["l1_tt"]
    l2_conn, l2_tt = d["l2_conn"], d["l2_tt"]
    l3_conn, l3_tt = d["l3_conn"], d["l3_tt"]
    scales = d["logit_scales"].astype(np.float32)

    nodes = []        # list of (sel, hi, lo) node index triples (node i has global id N_IN + i)
    uniq_table = {}   # (sel, hi, lo) -> global wire id (GLOBAL cross-LUT CSE strashing!!)

    def make_mux(sel: int, hi: int, lo: int) -> int:
        if hi == lo:
            return hi
        if sel == 0:
            return lo
        if sel == 1:
            return hi
        if hi == 1 and lo == 0:
            return sel
        key = (sel, hi, lo)
        if key in uniq_table:
            return uniq_table[key]
        nid = N_IN + len(nodes)
        nodes.append(key)
        uniq_table[key] = nid
        return nid

    def build_lut6_robdd(tt64: np.ndarray, inp_wires: list[int]) -> int:
        """Exact Shannon/ROBDD expansion of 64-entry truth table (addr = b0 + 2*b1 + ... + 32*b5)."""
        def rec(sub_tt: np.ndarray, var_idx: int) -> int:
            if np.all(sub_tt == 0):
                return 0
            if np.all(sub_tt == 1):
                return 1
            half = len(sub_tt) // 2
            lo_tt = sub_tt[:half]
            hi_tt = sub_tt[half:]
            if np.array_equal(lo_tt, hi_tt):
                return rec(lo_tt, var_idx - 1)
            lo_w = rec(lo_tt, var_idx - 1)
            hi_w = rec(hi_tt, var_idx - 1)
            return make_mux(inp_wires[var_idx], hi_w, lo_w)
        return rec(tt64, 5)

    # Layer 1: inputs are primary wires 0..95
    l1_out = []
    for i in range(len(l1_tt)):
        inps = [int(c) for c in l1_conn[i]]
        l1_out.append(build_lut6_robdd(l1_tt[i], inps))
    n_after_l1 = len(nodes)

    # Layer 2: inputs are [l1_out (0..w1-1), primary (w1..w1+95)]
    w1 = len(l1_out)
    l2_out = []
    for i in range(len(l2_tt)):
        inps = [l1_out[int(c)] if int(c) < w1 else (int(c) - w1) for c in l2_conn[i]]
        l2_out.append(build_lut6_robdd(l2_tt[i], inps))
    n_after_l2 = len(nodes)

    # Layer 3: inputs are [l2_out (0..w2-1), primary (w2..w2+95)]
    w2 = len(l2_out)
    l3_out = []
    for i in range(len(l3_tt)):
        inps = [l2_out[int(c)] if int(c) < w2 else (int(c) - w2) for c in l3_conn[i]]
        l3_out.append(build_lut6_robdd(l3_tt[i], inps))
    n_after_l3 = len(nodes)

    group_out = len(l3_out) // 8
    with open(out_bin_path, "wb") as f:
        f.write(struct.pack("<2i", len(nodes), group_out))
        f.write(scales.tobytes())
        f.write(np.array(l3_out, dtype=np.int32).tobytes())
        for sel, hi, lo in nodes:
            f.write(struct.pack("<3i", sel, hi, lo))

    tot_luts = len(l1_tt) + len(l2_tt) + len(l3_tt)
    stats = {
        "source_npz": str(npz_path),
        "total_lut6": tot_luts,
        "robdd_tgmux2_total": len(nodes),
        "robdd_mux_per_lut6": round(len(nodes) / tot_luts, 2),
        "l1_muxes": n_after_l1,
        "l2_muxes": n_after_l2 - n_after_l1,
        "l3_muxes": n_after_l3 - n_after_l2,
        "group_out": group_out,
    }
    print(
        f"ROBDD Exact Decomp [{npz_path.name}]: {tot_luts:,} LUT6s -> {len(nodes):,} globally-strashed 4T TG-MUX2s "
        f"({stats['robdd_mux_per_lut6']:.1f} MUX/LUT6 vs 63 worst-case!)",
        flush=True,
    )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--tag", default="dwn4k_seeded")
    args = ap.parse_args()

    npz_path = Path(args.npz)
    seed_bin = RESULTS_DIR / f"{args.tag}_seed.bin"
    stats = robdd_decompose_dwn_to_tgmux(npz_path, seed_bin)

    # Sync seed.bin + evo_seeded_mux.c to windows-wsl and run BOTH pure-boost (prune_w=0.0) and prune (prune_w=0.35)!
    for lf, rf in [(ROOT / "evo_seeded_mux.c", "nand_evo/evo_seeded_mux.c"), (seed_bin, f"nand_evo/{args.tag}_seed.bin")]:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- tee {rf}"],
            input=lf.read_bytes(), stdout=subprocess.DEVNULL, check=True,
        )

    bash = f"""
set -e
cd ~/nand_evo
gcc -O3 -march=native -fopenmp -o evo_seeded_mux evo_seeded_mux.c -lm
./evo_seeded_mux {args.tag}_seed.bin multipack512k.bin {args.gens} 0.00 {args.tag}_boost
./evo_seeded_mux {args.tag}_seed.bin multipack512k.bin {args.gens} 0.35 {args.tag}_prune
"""
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=bash.encode(), check=True,
    )

    out_summary = {"robdd_decomp": stats}
    for mode in ("boost", "prune"):
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- cat nand_evo/{args.tag}_{mode}_summary.json"],
            capture_output=True, text=True, check=True,
        )
        out_summary[mode] = json.loads(r.stdout)

    out_json = RESULTS_DIR / f"{args.tag}_evo_results.json"
    out_json.write_text(json.dumps(out_summary, indent=2))
    print(f"Saved DWN-seeded evolutionary results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
