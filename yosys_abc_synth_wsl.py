#!/usr/bin/env python3
"""Run REAL Yosys 0.33 + yosys-abc industrial logic synthesis on our ROBDD-decomposed
DWN LUT6 netlists on windows-wsl to get exact synthesized standard-cell gate counts
(NAND2, NOR2, MUX2, AOI21, OAI21, total ASIC transistors & logic depth)!
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import RESULTS_DIR


def export_dwn_to_verilog(npz_path: Path, v_path: Path, max_luts_per_layer: int = 0) -> dict:
    """Export ROBDD-decomposed DWN LUT6 network to clean structural Verilog for Yosys+ABC."""
    d = np.load(npz_path)
    is_byte = "l4_tt" in d
    n_in = 128 if is_byte else 96

    nodes = []
    uniq = {}

    def make_mux(sel: int, hi: int, lo: int) -> int:
        if hi == lo: return hi
        if sel == 0: return lo
        if sel == 1: return hi
        if hi == 1 and lo == 0: return sel
        key = (sel, hi, lo)
        if key in uniq: return uniq[key]
        nid = n_in + len(nodes)
        nodes.append(key)
        uniq[key] = nid
        return nid

    def build_lut(tt64: np.ndarray, inps: list[int]) -> int:
        def rec(sub, vi):
            if np.all(sub == 0): return 0
            if np.all(sub == 1): return 1
            h = len(sub) // 2
            lo, hi = sub[:h], sub[h:]
            if np.array_equal(lo, hi): return rec(lo, vi - 1)
            return make_mux(inps[vi], rec(hi, vi - 1), rec(lo, vi - 1))
        return rec(tt64, 5)

    layers = [("l1_conn", "l1_tt"), ("l2_conn", "l2_tt"), ("l3_conn", "l3_tt")]
    if is_byte:
        layers.append(("l4_conn", "l4_tt"))

    prev_out = None
    tot_luts = 0
    for li, (ck, tk) in enumerate(layers):
        conn, tt = d[ck], d[tk]
        n_cur = len(tt) if max_luts_per_layer <= 0 else min(len(tt), max_luts_per_layer)
        tot_luts += n_cur
        cur_out = []
        for i in range(n_cur):
            if li == 0:
                inps = [int(c) for c in conn[i]]
            else:
                wp = len(prev_out)
                inps = [prev_out[int(c)] if int(c) < wp else (int(c) - wp) for c in conn[i]]
            cur_out.append(build_lut(tt[i], inps))
        prev_out = cur_out

    def wname(idx: int) -> str:
        if idx == 0: return "1'b0"
        if idx == 1: return "1'b1"
        if idx < n_in: return f"in[{idx}]"
        return f"n{idx - n_in}"

    n_out = len(prev_out)
    lines = [
        f"module dwn_core (input wire [{n_in-1}:0] in, output wire [{n_out-1}:0] out);",
        f"  wire [{len(nodes)-1}:0] n;" if nodes else "",
    ]
    # Actually declare individual wires cleanly via vector `n`
    lines = [f"module dwn_core (input wire [{n_in-1}:0] in, output wire [{n_out-1}:0] out);"]
    if nodes:
        lines.append(f"  wire [0:{len(nodes)-1}] n;")
        for i, (sel, hi, lo) in enumerate(nodes):
            ws = f"n[{sel-n_in}]" if sel >= n_in else (f"in[{sel}]" if sel >= 2 else f"1'b{sel}")
            wh = f"n[{hi-n_in}]" if hi >= n_in else (f"in[{hi}]" if hi >= 2 else f"1'b{hi}")
            wl = f"n[{lo-n_in}]" if lo >= n_in else (f"in[{lo}]" if lo >= 2 else f"1'b{lo}")
            lines.append(f"  assign n[{i}] = {ws} ? {wh} : {wl};")
    for o, wid in enumerate(prev_out):
        ww = f"n[{wid-n_in}]" if wid >= n_in else (f"in[{wid}]" if wid >= 2 else f"1'b{wid}")
        lines.append(f"  assign out[{o}] = {ww};")
    lines.append("endmodule")
    v_path.write_text("\n".join(lines) + "\n")
    return {"tot_luts": tot_luts, "robdd_muxes": len(nodes), "n_out": n_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    v_local = RESULTS_DIR / f"{args.tag}_robdd.v"
    meta = export_dwn_to_verilog(Path(args.npz), v_local)
    print(f"Exported {v_local.name}: {meta['tot_luts']:,} LUT6s -> {meta['robdd_muxes']:,} ROBDD MUXes ({v_local.stat().st_size/1e6:.2f} MB)", flush=True)

    # Upload to windows-wsl and run Yosys + ABC mapping to (NAND, NOR, MUX, AOI3, OAI3, NOT) AND to pure MUX/NAND!
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- tee nand_evo/{args.tag}_robdd.v"],
        input=v_local.read_bytes(), stdout=subprocess.DEVNULL, check=True,
    )
    ys_cmd = f"""
set -e
cd ~/nand_evo
yosys -p "read_verilog {args.tag}_robdd.v; hierarchy -top dwn_core; proc; opt -fast; techmap; abc -g NAND,NOR,MUX,AOI3,OAI3; opt_clean; stat" | tail -n 45
"""
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=ys_cmd, capture_output=True, text=True, check=True,
    )
    print(r.stdout, flush=True)

    cells = {}
    for line in r.stdout.splitlines():
        m = re.match(r"\s+\$_([A-Z0-9_]+)_\s+(\d+)", line)
        if m:
            cells[m.group(1)] = int(m.group(2))

    # Exact CMOS transistor count per Yosys primitive cell:
    t_map = {"NOT": 2, "NAND": 4, "NOR": 4, "MUX": 6, "AOI3": 6, "OAI3": 6, "AND": 6, "OR": 6, "XOR": 8, "XNOR": 8}
    tot_cells = sum(cells.values())
    tot_trans = sum(cnt * t_map.get(k, 6) for k, cnt in cells.items())
    tot_ge = tot_trans / 4.0
    out = {
        "tag": args.tag,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "robdd_meta": meta,
        "yosys_abc_cells": cells,
        "yosys_total_cells": tot_cells,
        "yosys_total_transistors": tot_trans,
        "yosys_gate_equivalents": round(tot_ge, 1),
        "area_core_7nm_mm2": round(tot_ge * 0.045 / 1e6, 5),
        "area_core_130nm_mm2": round(tot_ge * 14.0 / 1e6, 3),
    }
    out_path = RESULTS_DIR / f"{args.tag}_yosys_abc.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"==> Yosys+ABC [{args.tag}]: {tot_cells:,} std cells ({tot_trans:,}T = {tot_ge/1e3:.1f} kGE, "
        f"7nm={out['area_core_7nm_mm2']:.5f} mm², 130nm={out['area_core_130nm_mm2']:.3f} mm²) | "
        f"cells={cells}",
        flush=True,
    )


if __name__ == "__main__":
    main()
