#!/usr/bin/env python3
"""Rev-3 Multi-Lane ICGx4 Tile Full-3-Level MIXED_LVT_SLVT SDF-VCD Power Auditor.

Directly audits ALL 3 silicon levels simultaneously inside C++17 vcd_timebased_power (--strict-vt,
ZERO --vt-override, simultaneous LVT + SLVT .libs at 0.70V & 0.50V, exact per-VT BSIM4 thermal scales):
  - L1 multi-lane wrapper (e.g. d2_quad_4lane_tile_rev3_icg, d3_dual_2lane_tile_rev3_icg)
  - L2 N x lane tiles (e.g. u_l0..u_l3)
  - L3 N x real-SDF MIXED_LVT_SLVT submacros + N x calibrated MIXED_LVT_SLVT GPU leaves + N x 8T SRAM + ROM
Verifies REV3_SIGNOFF_SPEC.json max_proportional_scaling_err_pct <= 1.0% directly from silicon!
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_rev3_mixed_vt_audit as r3
import audit_rev3_icgx4_lanes as al

MANIFEST_PATH = "/home/matt/compression/results/rev3_per_lane_icg_vcds/rev3_icg_vcd_manifest.json"
OUT_JSON_PATH = "/home/matt/compression/results/rev3_per_lane_icgx4_silicon_vcd_power.json"
MAC_DIR = f"{r3.S3_DIR}/rev3_macros"
LANE_BASE = f"{r3.S3_DIR}/rev3_lanes"

TILE_CONFIGS: dict[str, dict[str, Any]] = {
    "d2_quad_4lane_tile_rev3_icg": {
        "lane_mod": "d2_dense_1l_bitpar_lane_tile_rev3_icg",
        "lane_insts": ["u_l0", "u_l1", "u_l2", "u_l3"],
        "lane_stub_lib": f"{LANE_BASE}/d2_quad_4lane_tile_rev3_icg/d2_rev3_lane_pincap_stub.lib",
        "modes": ("mask_0of4", "mask_1of4", "mask_4of4"),
        "num_lanes": 4,
        "max_scaling_err_pct": 1.0,
    },
    "d3_dual_2lane_tile_rev3_icg": {
        "lane_mod": "d3_dense_1l_bitpar_lane_tile_rev3_icg",
        "lane_insts": ["u_l0", "u_l1"],
        "lane_stub_lib": f"{LANE_BASE}/d3_dual_2lane_tile_rev3_icg/d3_rev3_lane_pincap_stub.lib",
        "modes": ("mask_0of2", "mask_1of2", "mask_2of2"),
        "num_lanes": 2,
        "max_scaling_err_pct": 1.0,
    },
}


def build_tile_scopes(tile_mod: str, rail: str) -> list[str]:
    tcfg = TILE_CONFIGS[tile_mod]
    lmod = tcfg["lane_mod"]
    lcfg = al.LANE_CONFIGS[lmod]
    tdir = f"{LANE_BASE}/{tile_mod}"
    ldir = f"{LANE_BASE}/{lmod}"
    scopes = [f"dut:{tdir}/{tile_mod}_routed.v:{tdir}/{tile_mod}.spef:{tdir}/{tile_mod}@{rail}_MIXED.slew.tsv"]
    for linst in tcfg["lane_insts"]:
        scopes.append(f"dut.{linst}:{ldir}/{lmod}_routed.v:{ldir}/{lmod}.spef:{ldir}/{lmod}@{rail}_MIXED.slew.tsv")
        for cinst, cmod in lcfg["children"]:
            scopes.append(
                f"dut.{linst}.{cinst}:{MAC_DIR}/{cmod}/{cmod}_routed.v:{MAC_DIR}/{cmod}/{cmod}.spef:{MAC_DIR}/{cmod}/{cmod}@{rail}_MIXED.slew.tsv"
            )
    return scopes


def build_tile_extra_libs(tile_mod: str, rail: str, temp_c: int) -> list[str]:
    tcfg = TILE_CONFIGS[tile_mod]
    lmod = tcfg["lane_mod"]
    # Zero-leakage/zero-internal-power pin-only stub for the lane wrapper (L2+L3 audited directly!)
    # Wait: d2_rev3_lane_pincap_stub.lib has cell_leakage_power=0 and no internal_power -> zero double-counting!
    libs = [tcfg["lane_stub_lib"]] + al.build_extra_libs(lmod, rail, temp_c)
    return libs


def run_one(entry: dict[str, Any], temp_c: int) -> tuple[str, str, int, dict[str, Any]]:
    tmod = entry["module"]
    rail = "070v" if entry["corner"].startswith("070v") else "050v"
    mode = entry["mode"]
    tclk_ps = float(entry["period_ns"]) * 1000.0
    tstart_ps = float(entry["t_start_ns"]) * 1000.0
    tend_ps = float(entry["t_end_ns"]) * 1000.0
    scopes = build_tile_scopes(tmod, rail)
    extra_libs = build_tile_extra_libs(tmod, rail, temp_c)
    t0 = time.time()
    res = r3.run_strict_vt_power(
        rail=rail,
        temp_c=temp_c,
        tclk_ps=tclk_ps,
        scopes=scopes,
        vcd_path=entry["vcd_path"],
        tstart_ps=tstart_ps,
        tend_ps=tend_ps,
        extra_libs=extra_libs,
        validate_only=False,
    )
    res["wall_s"] = round(time.time() - t0, 2)
    res["mode"] = mode
    res["vcd_path"] = entry["vcd_path"]
    res["routed_v_sha256_8"] = entry["routed_v_sha256_8"]
    return (rail, mode, temp_c, res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    man = json.loads(pathlib.Path(MANIFEST_PATH).read_text())
    entries = [e for e in man["vcds"] if e["module"] in TILE_CONFIGS and (not args.only or e["module"] == args.only)]
    if not entries:
        print("No matching multi-lane tile VCD entries found!", file=sys.stderr)
        return 1

    if os.path.isfile(OUT_JSON_PATH):
        master = json.loads(pathlib.Path(OUT_JSON_PATH).read_text())
    else:
        master = {"schema_version": "rev3_per_lane_icgx4_silicon_vcd_power_v1.0", "lanes": {}}
    master.setdefault("multilane_tiles", {})

    t_all = time.time()
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_mod.setdefault(e["module"], []).append(e)

    for tmod, mod_entries in sorted(by_mod.items()):
        tcfg = TILE_CONFIGS[tmod]
        m0, m1, mN = tcfg["modes"]
        N = tcfg["num_lanes"]
        jobs = [(e, tc) for e in mod_entries for tc in (55, 90)]
        raw: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, e, tc): (e, tc) for e, tc in jobs}
            for fut in as_completed(futs):
                rail, mode, tc, res = fut.result()
                key = f"{rail}_{tc}C_{mode}"
                raw[key] = res
                print(
                    f"[{tmod}] {key:22s} | cov={res['vcd_net_coverage_pct']:6.2f}% miss={res['missing_lib_cells']} "
                    f"| power_vt={res['power_vt']} (LVT={res['lvt_cell_pct']:.2f}% SLVT={res['slvt_cell_pct']:.2f}%) "
                    f"| E_dyn={res['e_dyn_pj_per_cyc']:9.4f}pJ P_tot={res['p_tot_mw']:9.3f}mW "
                    f"(dyn={res['p_dyn_mw']:9.3f} lk={res['p_leak_mw']:6.3f}) di/dt={res['peak_didt_ma_per_ns']:9.1f}mA/ns [{res['wall_s']}s]",
                    flush=True,
                )

        vt_top = json.loads(pathlib.Path(f"{LANE_BASE}/{tmod}/vt_swap_summary.json").read_text())
        summary: dict[str, Any] = {}
        all_scaling_pass = True
        for rail in ("070v", "050v"):
            for tc in (55, 90):
                k0, k1, kN = f"{rail}_{tc}C_{m0}", f"{rail}_{tc}C_{m1}", f"{rail}_{tc}C_{mN}"
                if k0 not in raw or k1 not in raw or kN not in raw:
                    continue
                r0, r1, rN = raw[k0], raw[k1], raw[kN]
                # Measure incremental 1-lane dyn over 0-lane baseline vs N-lane dyn over 0-lane baseline
                # AND raw 1-lane / N-lane dynamic ratio!
                raw_ratio = r1["e_dyn_pj_per_cyc"] / max(1e-12, rN["e_dyn_pj_per_cyc"])
                inc_ratio = (r1["e_dyn_pj_per_cyc"] - r0["e_dyn_pj_per_cyc"]) / max(1e-12, rN["e_dyn_pj_per_cyc"] - r0["e_dyn_pj_per_cyc"])
                ideal = 1.0 / N
                raw_err_pct = abs(raw_ratio - ideal) / ideal * 100.0
                inc_err_pct = abs(inc_ratio - ideal) / ideal * 100.0
                if raw_err_pct > tcfg["max_scaling_err_pct"]:
                    all_scaling_pass = False
                summary[f"{rail}_{tc}C"] = {
                    "freq_ghz": rN["freq_ghz"],
                    "timing_vt": "MIXED_LVT_SLVT",
                    "power_vt": rN["power_vt"],
                    "synthetic_vt_remap": rN["synthetic_vt_remap"],
                    "strict_vt": rN["strict_vt"],
                    "top_lvt_cell_pct": vt_top["lvt_cell_pct"],
                    "top_slvt_cell_pct": vt_top["slvt_cell_pct"],
                    "hier_vcd_lvt_cell_pct": round(rN["lvt_cell_pct"], 2),
                    "hier_vcd_slvt_cell_pct": round(rN["slvt_cell_pct"], 2),
                    "cells_active_vcd_scopes": rN["cells_active"],
                    "vcd_cov_pct_min": round(min(r0["vcd_net_coverage_pct"], r1["vcd_net_coverage_pct"], rN["vcd_net_coverage_pct"]), 3),
                    "mask_0_e_dyn_pj": round(r0["e_dyn_pj_per_cyc"], 5),
                    "mask_1_e_dyn_pj": round(r1["e_dyn_pj_per_cyc"], 4),
                    "mask_N_e_dyn_pj": round(rN["e_dyn_pj_per_cyc"], 4),
                    "mask_0_p_tot_mw": round(r0["p_tot_mw"], 4),
                    "mask_1_p_tot_mw": round(r1["p_tot_mw"], 4),
                    "mask_N_p_tot_mw": round(rN["p_tot_mw"], 4),
                    "mask_0_p_dyn_mw": round(r0["p_dyn_mw"], 5),
                    "p_leak_mw": round(rN["p_leak_mw"], 4),
                    "mask_0_vs_N_tot_cut_pct": round(100.0 * (1.0 - r0["p_tot_mw"] / max(1e-12, rN["p_tot_mw"])), 2),
                    "mask_1_vs_N_tot_cut_pct": round(100.0 * (1.0 - r1["p_tot_mw"] / max(1e-12, rN["p_tot_mw"])), 2),
                    "mask_0_vs_N_dyn_cut_factor": round(rN["e_dyn_pj_per_cyc"] / max(1e-12, r0["e_dyn_pj_per_cyc"]), 1),
                    "measured_1ofN_raw_dyn_ratio": round(raw_ratio, 5),
                    "measured_1ofN_inc_dyn_ratio": round(inc_ratio, 5),
                    "ideal_1ofN_ratio": ideal,
                    "raw_scaling_err_pct": round(raw_err_pct, 3),
                    "inc_scaling_err_pct": round(inc_err_pct, 3),
                    "scaling_spec_pass": raw_err_pct <= tcfg["max_scaling_err_pct"],
                    "mask_0_didt_ma_per_ns": round(r0["peak_didt_ma_per_ns"], 2),
                    "mask_1_didt_ma_per_ns": round(r1["peak_didt_ma_per_ns"], 2),
                    "mask_N_didt_ma_per_ns": round(rN["peak_didt_ma_per_ns"], 2),
                }

        master["multilane_tiles"][tmod] = {
            "routed_v_sha256": r3.sha256_file(f"{LANE_BASE}/{tmod}/{tmod}_routed.v"),
            "n_scopes_audited": len(build_tile_scopes(tmod, "050v")),
            "timing_vt": "MIXED_LVT_SLVT",
            "power_vt": "MIXED_LVT_SLVT",
            "synthetic_vt_remap": False,
            "top_lvt_cell_pct": vt_top["lvt_cell_pct"],
            "top_slvt_cell_pct": vt_top["slvt_cell_pct"],
            "hier_vcd_lvt_cell_pct": summary["050v_90C"]["hier_vcd_lvt_cell_pct"],
            "hier_vcd_slvt_cell_pct": summary["050v_90C"]["hier_vcd_slvt_cell_pct"],
            "all_scaling_spec_pass": all_scaling_pass,
            "max_scaling_err_pct_spec": tcfg["max_scaling_err_pct"],
            "summary": summary,
            "raw_runs": raw,
        }

    master["generated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    pathlib.Path(OUT_JSON_PATH).write_text(json.dumps(master, indent=2) + "\n")
    print(f"\nDONE in {time.time() - t_all:.2f}s -> {OUT_JSON_PATH}")
    for tmod, d in master["multilane_tiles"].items():
        print(f"=== {tmod} (sha={d['routed_v_sha256'][:8]}, {d['n_scopes_audited']} scopes, scaling_pass={d['all_scaling_spec_pass']}) ===")
        for ck in ("070v_90C", "050v_90C"):
            s = d["summary"][ck]
            print(
                f"  {ck} @{s['freq_ghz']:.3f}G: 0/{N}={s['mask_0_p_tot_mw']:.3f}mW (dyn={s['mask_0_p_dyn_mw']:.4f}mW) "
                f"| 1/{N}={s['mask_1_p_tot_mw']:.3f}mW | {N}/{N}={s['mask_N_p_tot_mw']:.3f}mW (lk={s['p_leak_mw']:.3f}mW) "
                f"| ratio={s['measured_1ofN_raw_dyn_ratio']:.5f} (inc={s['measured_1ofN_inc_dyn_ratio']:.5f}, ideal={s['ideal_1ofN_ratio']:.4f}, err={s['raw_scaling_err_pct']:.3f}%)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
