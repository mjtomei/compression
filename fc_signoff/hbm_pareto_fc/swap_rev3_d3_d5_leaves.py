#!/usr/bin/env python3
"""Batch Zero-DRC Physical MIXED_LVT_SLVT In-Place Swapper for Rev-3 D3 & D5 Leaf Macros.

Swaps:
  - D5: 8x d5_gpu_head_r{0,1}_c{0..3} + blk_hfv3_online_ctrl_d384 + ref/wg_w1_bitpar_p4_48x96_u60 (10 macros)
  - D3: blk_hfv3_online_ctrl_d162 + all 118 d3_gpu_* leaves (119 macros)
Writes outputs cleanly into rev3_macros/<name>/ (originals 100% untouched!).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import time
from pathlib import Path

EDA = Path.home() / "eda"
BAKED = EDA / "hetero_pr/hbm_phy_7nm_macros_v2_baked"
OUT_ROOT = BAKED / "rev3_macros"
SWAP_PY = EDA / "fc_signoff/hbm_pareto_fc/swap_vt_inplace.py"


def swap_one(name: str, src_dir: Path, period_070: float, period_050: float, guard_070: float, guard_050: float) -> dict:
    out_dir = OUT_ROOT / name
    sum_p = out_dir / "vt_swap_summary.json"
    if sum_p.exists() and (out_dir / f"{name}_routed.v").exists() and (out_dir / f"{name}.def").exists():
        d = json.loads(sum_p.read_text())
        if d.get("timing_vt") == "MIXED_LVT_SLVT":
            return {"name": name, "status": "CACHED", "lvt_pct": d["lvt_cell_pct"], "fmax_070": d["sta_070v_tt"]["fmax_ghz"], "fmax_050": d["sta_050v_tt"]["fmax_ghz"], "ff_hold": d["sta_ff_hold"]["hold_slack_ps"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    in_def = src_dir / f"{name}.def"
    in_spef = src_dir / f"{name}.spef"
    in_lef = src_dir / f"{name}.lef"
    assert in_def.exists() and in_spef.exists() and in_lef.exists(), f"Missing files in {src_dir}"
    cmd = [
        "python3", "-u", str(SWAP_PY),
        "--top", name,
        "--in-def", str(in_def),
        "--in-spef", str(in_spef),
        "--in-lef", str(in_lef),
        "--out-dir", str(out_dir),
        "--period-070-ps", str(period_070),
        "--period-050-ps", str(period_050),
        "--margin-070-ps", "50.0",
        "--guard-070-ps", str(guard_070),
        "--guard-050-ps", str(guard_050),
        "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_lane_icg|u_icg_|bclamp|bist|bootclamp",
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        (out_dir / "vt_swap_err.log").write_text(p.stdout)
        return {"name": name, "status": f"FAIL(rc={p.returncode})", "tail": p.stdout[-400:]}
    d = json.loads(sum_p.read_text())
    return {
        "name": name, "status": "OK",
        "lvt_pct": d["lvt_cell_pct"], "slvt_pct": d["slvt_cell_pct"],
        "lk_cut_x": d["leakage_reduction_070v_x"],
        "fmax_070": d["sta_070v_tt"]["fmax_ghz"],
        "fmax_050": d["sta_050v_tt"]["fmax_ghz"],
        "ff_hold": d["sta_ff_hold"]["hold_slack_ps"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=["d5", "d3"], choices=["d5", "d3"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    jobs = []
    if "d5" in args.set:
        d5_heads = [f"d5_gpu_head_r{r}_c{c}" for r in range(2) for c in range(4)]
        for nm in d5_heads + ["blk_hfv3_online_ctrl_d384"]:
            jobs.append((nm, BAKED / "d5" / nm, 666.7, 2924.0, 40.0, 750.0))
        jobs.append(("wg_w1_bitpar_p4_48x96_u60", EDA / "hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks/wg_w1_bitpar_p4_48x96_u60", 666.7, 2924.0, 40.0, 750.0))
    if "d3" in args.set:
        d3_root = BAKED / "d3"
        d3_all = sorted([d.name for d in d3_root.iterdir() if d.is_dir() and (d / f"{d.name}.def").exists()])
        for nm in d3_all:
            jobs.append((nm, d3_root / nm, 666.7, 2924.0, 40.0, 750.0))

    print(f"[REV3 D3/D5 SWAP] Launching {len(jobs)} leaf macros with {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    results = []
    n_ok = n_fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(swap_one, *j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["status"] in ("OK", "CACHED"):
                n_ok += 1
            else:
                n_fail += 1
                print(f"  [FAIL] {r['name']}: {r.get('tail','')}", flush=True)
            if (n_ok + n_fail) % 10 == 0 or (n_ok + n_fail) == len(jobs):
                print(f"  [{n_ok+n_fail}/{len(jobs)}] ok={n_ok} fail={n_fail} ({time.perf_counter()-t0:.1f}s) last={r['name']} lvt={r.get('lvt_pct')}% 070={r.get('fmax_070')}G 050={r.get('fmax_050')}G hold={r.get('ff_hold')}ps", flush=True)

    out_p = OUT_ROOT / f"rev3_swap_summary_{'_'.join(args.set)}.json"
    out_p.write_text(json.dumps({"n_total": len(jobs), "n_ok": n_ok, "n_fail": n_fail, "elapsed_s": round(time.perf_counter() - t0, 1), "results": sorted(results, key=lambda x: x["name"])}, indent=2) + "\n")
    print(f"[REV3 D3/D5 SWAP DONE] {n_ok}/{len(jobs)} OK, {n_fail} FAIL in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
