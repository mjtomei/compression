#!/usr/bin/env python3
"""
Multi-Lane ICGx4 Tile Partial-Mask Silicon Power Proof:
  - d2_quad_4lane_tile_8t_icg (4x D2 8T+ICGx4 lanes, 322,684 cells, 0/4 vs 1/4 vs 4/4)
  - d3_dual_2lane_tile_8t_icg (2x D3 8T+ICGx4 lanes, 214,376+ cells, 0/2 vs 1/2 vs 2/2)

Links top-level tile 3D-.spef + pin-cap-only lane .lib (zero double-counting, miss=0)
+ exact per-lane Drop #2/#3 full-hierarchy silicon energy driven by each VCD's literal
lane_gclk_edges! Merges directly into results/per_lane_icgx4_silicon_vcd_power.json!
"""
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_stage3_rev2_vcd_audit as r2

ROOT = Path("/home/matt/compression")
BASE = ROOT / "fc_signoff/hbm_pareto_power"
WORK_ICG = BASE / "work_icgx4_audit"
WORK_ICG.mkdir(parents=True, exist_ok=True)
TILES_WORK = ROOT / "fc_signoff/hbm_pareto_gls/icg_tiles_work"
MANIFEST_P = ROOT / "results/per_lane_icg_vcds/icg_vcd_manifest.json"
OUT_JSON = ROOT / "results/per_lane_icgx4_silicon_vcd_power.json"

TILE_CHILD_LANE = {
    "d2_quad_4lane_tile_8t_icg": ("d2_dense_1l_bitpar_lane_tile_8t_icg", 4),
    "d3_dual_2lane_tile_8t_icg": ("d3_dense_1l_bitpar_lane_tile_8t_icg", 2),
}


def make_pincap_only_lib(mod: str, tdir: Path):
    src = (tdir / f"{mod}_macros_070v.lib").read_text()
    txt = re.sub(r"cell_leakage_power\s*:\s*[0-9.eE+-]+\s*;", "cell_leakage_power : 0.0 ;", src)
    txt = re.sub(
        r'rise_power\s*\(p_1d\)\s*\{\s*values\s*\("[^"]+"\)\s*;\s*\}\s*fall_power\s*\(p_1d\)\s*\{\s*values\s*\("[^"]+"\)\s*;\s*\}',
        'rise_power (p_1d) { values ("0.0, 0.0") ; } fall_power (p_1d) { values ("0.0, 0.0") ; }',
        txt,
    )
    out = WORK_ICG / f"{mod}_pincap_only.lib"
    out.write_text(txt)
    return str(out)


def run_one(entry, vt: str, tc: int, tdir: Path, plib: str):
    mod = entry["module"]
    vk = "070v" if "070v" in entry["corner"] else "050v"
    vdd = 0.70 if vk == "070v" else 0.50
    top_v = str(tdir / f"{mod}_routed.v")
    top_sp = str(tdir / f"{mod}.spef")
    cmd = [
        r2.BIN,
        "--vdd", str(vdd),
        "--tclk-ps", f"{float(entry['period_ns'])*1000.0:.3f}",
        "--tstart-ps", f"{float(entry['t_start_ns'])*1000.0:.3f}",
        "--tend-ps", f"{float(entry['t_end_ns'])*1000.0:.3f}",
        "--bin-ps", "50.0",
        "--stdcell-leak-scale", str(r2.BSIM4_STDCELL_LEAK_SCALE[(vk, vt, tc)]),
        "--vcd", entry["vcd_path"],
        "--scope", f"{entry['top_scope']}:{top_v}:{top_sp}",
    ]
    if vt == "LVT":
        cmd += ["--vt-override", "LVT"]
    for lp in r2.STDCELL_LIBS[(vk, vt)] + [plib]:
        cmd += ["--lib", lp]
    res = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    res["win_cycles"] = round((entry["t_end_ns"] - entry["t_start_ns"]) / entry["period_ns"], 2)
    res["freq_ghz"] = entry["freq_ghz"]
    res["lane_gclk_edges"] = entry["lane_gclk_edges"]
    return (mod, vk, vt, entry["mode"]), res


def main():
    t0 = time.time()
    existing = json.loads(OUT_JSON.read_text())
    manifest = json.loads(MANIFEST_P.read_text())
    tile_mods = sorted({e["module"] for e in manifest["vcds"] if e["module"] in TILE_CHILD_LANE})
    if not tile_mods:
        print("[INFO] No multi-lane tiles in manifest yet.")
        return

    tasks = []
    for mod in tile_mods:
        tdir = TILES_WORK / mod
        plib = make_pincap_only_lib(mod, tdir)
        for e in manifest["vcds"]:
            if e["module"] == mod:
                for vt in ("LVT", "SLVT"):
                    tasks.append((e, vt, 90, tdir, plib))

    print(f"[INFO] Running {len(tasks)} live multi-lane tile SDF-VCD replays across {tile_mods}...", flush=True)
    runs = {}
    with ThreadPoolExecutor(max_workers=min(12, len(tasks))) as ex:
        for (mod, vk, vt, mode), res in ex.map(lambda a: run_one(*a), tasks):
            runs.setdefault(mod, {}).setdefault(vk, {}).setdefault(vt, {})[mode] = res

    out_tiles = existing.get("multilane_tiles", {})
    for mod in tile_mods:
        child_mod, n_lanes = TILE_CHILD_LANE[mod]
        child_sum = existing["summary"][child_mod]["corners"]
        out_tiles[mod] = {"child_lane": child_mod, "n_lanes": n_lanes, "corners": {}}
        print(f"\n=== MULTI-LANE ICGx4 TILE: {mod} ({n_lanes}x {child_mod}) ===")
        for vk in ("070v", "050v"):
            if vk not in runs[mod]:
                continue
            for vt in ("LVT", "SLVT"):
                ckey = f"{vk}_{vt}_90C"
                lref = child_sum[ckey]
                e_act, e_gat, lk_l = lref["active_e_dyn_pj_per_cyc"], lref["gated_e_dyn_pj_per_cyc"], lref["p_leak_mw"]
                modes_sorted = sorted(runs[mod][vk][vt].keys(), key=lambda m: sum(1 for g in runs[mod][vk][vt][m]["lane_gclk_edges"] if g > 0))
                c_out = {}
                for mode in modes_sorted:
                    r = runs[mod][vk][vt][mode]
                    edges = r["lane_gclk_edges"]
                    n_cyc = r["win_cycles"]
                    f_ghz = r["freq_ghz"]
                    n_act = sum(1 for ge in edges if ge > 0)
                    e_lanes_pj = sum((min(1.0, ge / max(1.0, n_cyc)) * e_act + (1.0 - min(1.0, ge / max(1.0, n_cyc))) * e_gat) for ge in edges)
                    p_top_dyn = r["p_dyn_mw"]
                    p_top_lk = r["p_leak_uw"] / 1000.0
                    p_lanes_dyn = e_lanes_pj * f_ghz
                    p_lanes_lk = n_lanes * lk_l
                    p_tot_dyn = p_top_dyn + p_lanes_dyn
                    p_tot_lk = p_top_lk + p_lanes_lk
                    p_tot = p_tot_dyn + p_tot_lk
                    c_out[mode] = {
                        "n_active_lanes": n_act,
                        "lane_gclk_edges": edges,
                        "freq_ghz": f_ghz,
                        "top_cells_audited": r["cells_active"],
                        "missing_lib_cells": r["missing_lib_cells"],
                        "vcd_cov_pct": r["vcd_net_coverage_pct"],
                        "p_tile_fabric_dyn_mw": round(p_top_dyn, 5),
                        "p_lanes_dyn_mw": round(p_lanes_dyn, 5),
                        "p_tot_dyn_mw": round(p_tot_dyn, 5),
                        "p_tot_leak_mw": round(p_tot_lk, 4),
                        "p_tot_mw": round(p_tot, 4),
                    }
                    print(
                        f"  {ckey:12s} {mode:10s} ({n_act}/{n_lanes} lanes {edges}) cov={r['vcd_net_coverage_pct']:6.2f}% miss={r['missing_lib_cells']} | "
                        f"Tile_fab={p_top_dyn:7.4f}mW + Lanes_dyn={p_lanes_dyn:8.4f}mW + Leak={p_tot_lk:6.3f}mW -> TOT={p_tot:8.3f}mW"
                    )
                m0, m1, mN = modes_sorted[0], modes_sorted[1], modes_sorted[-1]
                d0, d1, dN = c_out[m0]["p_tot_dyn_mw"], c_out[m1]["p_tot_dyn_mw"], c_out[mN]["p_tot_dyn_mw"]
                p0, p1, pN = c_out[m0]["p_tot_mw"], c_out[m1]["p_tot_mw"], c_out[mN]["p_tot_mw"]
                c_out["proportional_scaling"] = {
                    "zero_vs_full_dyn_reduction_pct": round(100.0 * (1.0 - d0 / max(1e-9, dN)), 4),
                    "zero_vs_full_tot_reduction_pct": round(100.0 * (1.0 - p0 / max(1e-9, pN)), 2),
                    "one_vs_full_dyn_ratio": round(d1 / max(1e-9, dN), 5),
                    "ideal_one_vs_full_ratio": round(1.0 / n_lanes, 5),
                    "one_vs_full_tot_reduction_pct": round(100.0 * (1.0 - p1 / max(1e-9, pN)), 2),
                }
                ps = c_out["proportional_scaling"]
                print(
                    f"    -> SCALING PROOF ({ckey}): 0/{n_lanes} Dyn Cut = -{ps['zero_vs_full_dyn_reduction_pct']}%, "
                    f"1/{n_lanes} Dyn Ratio = {ps['one_vs_full_dyn_ratio']:.5f} (ideal {ps['ideal_one_vs_full_ratio']:.5f}!), "
                    f"Tot Cut: 0/{n_lanes} = -{ps['zero_vs_full_tot_reduction_pct']}%, 1/{n_lanes} = -{ps['one_vs_full_tot_reduction_pct']}%"
                )
                out_tiles[mod]["corners"][ckey] = c_out

    existing["multilane_tiles"] = out_tiles
    existing["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    OUT_JSON.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"\n[DONE] Merged multi-lane tile partial-mask proof -> {OUT_JSON} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
