#!/usr/bin/env python3
"""Rev-3 Physical MIXED_LVT_SLVT Full-Hierarchy Per-Lane ICGx4 SDF-VCD Power Auditor.

Runs C++17 vcd_timebased_power with --strict-vt, simultaneous LVT + SLVT .libs at BOTH 0.70V and 0.50V,
ZERO --vt-override, and exact per-VT BSIM4 thermal leakage scaling across ALL scopes (top lane + all
real MIXED_LVT_SLVT leaf macros + Compact-v2 8T SRAM + ROM).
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

MANIFEST_PATH = "/home/matt/compression/results/rev3_per_lane_icg_vcds/rev3_icg_vcd_manifest.json"
OUT_JSON_PATH = "/home/matt/compression/results/rev3_per_lane_icgx4_silicon_vcd_power.json"
MAC_DIR = f"{r3.S3_DIR}/rev3_macros"
LANE_BASE = f"{r3.S3_DIR}/rev3_lanes"

LANE_CONFIGS: dict[str, dict[str, Any]] = {
    "u0_k2_1l_lane_tile_rev3_icg": {
        "spec_min_icg_cut": 10000.0,
        "sram_macros": ["sram_copy_24kb_8t"],
        "rom_macros": ["rom_lean_4p75kb"],
        "stub_lib": f"{LANE_BASE}/u0_k2_1l_lane_tile_rev3_icg/u0_rev3_children_zero_stub.lib",
        "children": [
            ("u_w1", "u0_gpu_w1_r0_c0_bootclamp"),
            ("u_head0", "u0_gpu_head_0"),
            ("u_head1", "u0_gpu_head_1"),
            ("u_exactnorm", "blk_exactnorm_96_p7_u60"),
            ("u_sm0", "blk_nibble_softmax_p11_m1024"),
            ("u_sm1", "blk_nibble_softmax_p11_m1024"),
            ("u_sm2", "blk_nibble_softmax_p11_m1024"),
            ("u_sm3", "blk_nibble_softmax_p11_m1024"),
            ("u_tans0", "blk_tans4b_p8_m1024"),
            ("u_tans1", "blk_tans4b_p8_m1024"),
            ("u_tans2", "blk_tans4b_p8_m1024"),
            ("u_tans3", "blk_tans4b_p8_m1024"),
        ],
    },
}


def build_extra_libs(mod: str, rail: str, temp_c: int) -> list[str]:
    cfg = LANE_CONFIGS[mod]
    v_str = "0700" if rail == "070v" else "0500"
    t_str = f"{temp_c}C"
    libs = [
        f"{r3.S3_DIR}/stdcell_lvt/v5_custom_cells_LVT_TT_{'0700_25C' if rail == '070v' else '0500_55C'}.lib",
        cfg["stub_lib"],
    ]
    for sm in cfg["sram_macros"]:
        libs.append(f"{r3.S3_DIR}/sram_libs_8t/{sm}/{sm}_TT_{v_str}_{t_str}.lib")
    for rm in cfg["rom_macros"]:
        libs.append(f"{r3.S3_DIR}/sram_libs/{rm}/{rm}_TT_{v_str}_{t_str}.lib")
    return libs


def build_scopes(mod: str, rail: str) -> list[str]:
    cfg = LANE_CONFIGS[mod]
    ldir = f"{LANE_BASE}/{mod}"
    scopes = [f"dut:{ldir}/{mod}_routed.v:{ldir}/{mod}.spef:{ldir}/{mod}@{rail}_MIXED.slew.tsv"]
    for inst, cmod in cfg["children"]:
        scopes.append(
            f"dut.{inst}:{MAC_DIR}/{cmod}/{cmod}_routed.v:{MAC_DIR}/{cmod}/{cmod}.spef:{MAC_DIR}/{cmod}/{cmod}@{rail}_MIXED.slew.tsv"
        )
    return scopes


def run_one(entry: dict[str, Any], temp_c: int) -> tuple[str, str, int, dict[str, Any]]:
    mod = entry["module"]
    rail = "070v" if entry["corner"].startswith("070v") else "050v"
    mode = entry["mode"]
    tclk_ps = float(entry["period_ns"]) * 1000.0
    tstart_ps = float(entry["t_start_ns"]) * 1000.0
    tend_ps = float(entry["t_end_ns"]) * 1000.0
    scopes = build_scopes(mod, rail)
    extra_libs = build_extra_libs(mod, rail, temp_c)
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
    res["win_clk_edges"] = entry["win_clk_edges"]
    res["win_gclk_edges"] = entry["win_gclk_edges"]
    res["routed_v_sha256_8"] = entry["routed_v_sha256_8"]
    return (rail, mode, temp_c, res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="Audit only this module")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    man = json.loads(pathlib.Path(MANIFEST_PATH).read_text())
    entries = [e for e in man["vcds"] if e["module"] in LANE_CONFIGS and (not args.only or e["module"] == args.only)]
    if not entries:
        print("No matching VCD entries found!", file=sys.stderr)
        return 1

    # Load existing output JSON for incremental merge
    if os.path.isfile(OUT_JSON_PATH):
        master = json.loads(pathlib.Path(OUT_JSON_PATH).read_text())
    else:
        master = {"schema_version": "rev3_per_lane_icgx4_silicon_vcd_power_v1.0", "lanes": {}}

    t_all = time.time()
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_mod.setdefault(e["module"], []).append(e)

    for mod, mod_entries in sorted(by_mod.items()):
        jobs = [(e, temp_c) for e in mod_entries for temp_c in (55, 90)]
        raw: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, e, tc): (e, tc) for e, tc in jobs}
            for fut in as_completed(futs):
                rail, mode, tc, res = fut.result()
                key = f"{rail}_{tc}C_{mode}"
                raw[key] = res
                print(
                    f"[{mod}] {key:18s} | cov={res['vcd_net_coverage_pct']:6.2f}% miss={res['missing_lib_cells']} "
                    f"| power_vt={res['power_vt']} (LVT={res['lvt_cell_pct']:.2f}% SLVT={res['slvt_cell_pct']:.2f}%) "
                    f"| E_dyn={res['e_dyn_pj_per_cyc']:8.5f}pJ P_tot={res['p_tot_mw']:8.3f}mW "
                    f"(dyn={res['p_dyn_mw']:8.3f} lk={res['p_leak_mw']:6.3f} clk={res['p_clk_mw']:7.3f}) "
                    f"di/dt={res['peak_didt_ma_per_ns']:8.1f}mA/ns [{res['wall_s']}s]",
                    flush=True,
                )

        # Build concise summary per rail & temp
        vt_top = json.loads(pathlib.Path(f"{LANE_BASE}/{mod}/vt_swap_summary.json").read_text())
        summary: dict[str, Any] = {}
        for rail in ("070v", "050v"):
            for tc in (55, 90):
                ka, kg = f"{rail}_{tc}C_active", f"{rail}_{tc}C_gated"
                if ka not in raw or kg not in raw:
                    continue
                ra, rg = raw[ka], raw[kg]
                dyn_cut_x = ra["e_dyn_pj_per_cyc"] / max(1e-12, rg["e_dyn_pj_per_cyc"])
                dyn_cut_pct = 100.0 * (1.0 - rg["e_dyn_pj_per_cyc"] / max(1e-12, ra["e_dyn_pj_per_cyc"]))
                tot_cut_pct = 100.0 * (1.0 - rg["p_tot_mw"] / max(1e-12, ra["p_tot_mw"]))
                clk_cut_pct = 100.0 * (1.0 - rg["e_clk_total_pj_per_cyc"] / max(1e-12, ra["e_clk_total_pj_per_cyc"]))
                summary[f"{rail}_{tc}C"] = {
                    "freq_ghz": ra["freq_ghz"],
                    "timing_vt": "MIXED_LVT_SLVT",
                    "power_vt": ra["power_vt"],
                    "synthetic_vt_remap": ra["synthetic_vt_remap"],
                    "strict_vt": ra["strict_vt"],
                    "hier_lvt_cell_pct": round(ra["lvt_cell_pct"], 2),
                    "hier_slvt_cell_pct": round(ra["slvt_cell_pct"], 2),
                    "top_lvt_cell_pct": vt_top["lvt_cell_pct"],
                    "top_slvt_cell_pct": vt_top["slvt_cell_pct"],
                    "cells_active": ra["cells_active"],
                    "vcd_cov_active_pct": ra["vcd_net_coverage_pct"],
                    "vcd_cov_gated_pct": rg["vcd_net_coverage_pct"],
                    "active_e_dyn_pj": round(ra["e_dyn_pj_per_cyc"], 5),
                    "gated_e_dyn_pj": round(rg["e_dyn_pj_per_cyc"], 6),
                    "icg_dyn_cut_factor": round(dyn_cut_x, 1),
                    "icg_dyn_cut_pct": round(dyn_cut_pct, 5),
                    "icg_clk_cut_pct": round(clk_cut_pct, 4),
                    "active_p_tot_mw": round(ra["p_tot_mw"], 4),
                    "gated_p_tot_mw": round(rg["p_tot_mw"], 4),
                    "tot_power_cut_pct": round(tot_cut_pct, 2),
                    "active_p_dyn_mw": round(ra["p_dyn_mw"], 4),
                    "gated_p_dyn_mw": round(rg["p_dyn_mw"], 6),
                    "p_leak_mw": round(ra["p_leak_mw"], 4),
                    "p_lvt_leak_uw": round(ra["p_lvt_leak_uw"], 2),
                    "p_slvt_leak_uw": round(ra["p_slvt_leak_uw"], 2),
                    "p_macro_leak_uw": round(ra["p_macro_leak_uw"], 2),
                    "active_peak_cyc_mw": round(ra["p_peak_cyc_mw"], 3),
                    "active_didt_ma_per_ns": round(ra["peak_didt_ma_per_ns"], 2),
                    "gated_didt_ma_per_ns": round(rg["peak_didt_ma_per_ns"], 2),
                    "active_glitch_pct_of_dyn": round(ra["glitch_intra_pct_of_dyn"], 2),
                }

        spec_min = LANE_CONFIGS[mod]["spec_min_icg_cut"]
        cut_050 = summary["050v_90C"]["icg_dyn_cut_factor"]
        master["lanes"][mod] = {
            "routed_v_sha256": r3.sha256_file(f"{LANE_BASE}/{mod}/{mod}_routed.v"),
            "n_scopes_audited": 1 + len(LANE_CONFIGS[mod]["children"]),
            "timing_vt": "MIXED_LVT_SLVT",
            "power_vt": "MIXED_LVT_SLVT",
            "synthetic_vt_remap": False,
            "top_lvt_cell_pct": vt_top["lvt_cell_pct"],
            "top_slvt_cell_pct": vt_top["slvt_cell_pct"],
            "hier_lvt_cell_pct": summary["050v_90C"]["hier_lvt_cell_pct"],
            "hier_slvt_cell_pct": summary["050v_90C"]["hier_slvt_cell_pct"],
            "icg_050v_dyn_cut_factor": cut_050,
            "spec_min_icg_dyn_cut_factor": spec_min,
            "icg_spec_pass": cut_050 >= spec_min,
            "summary": summary,
            "raw_runs": raw,
        }

    master["generated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    master["wall_s"] = round(time.time() - t_all, 2)
    pathlib.Path(OUT_JSON_PATH).write_text(json.dumps(master, indent=2) + "\n")
    print(f"\nDONE in {master['wall_s']}s -> {OUT_JSON_PATH}")
    for mod, d in master["lanes"].items():
        print(f"=== {mod} (sha={d['routed_v_sha256'][:8]}, {d['n_scopes_audited']} scopes, icg_spec_pass={d['icg_spec_pass']}) ===")
        for ck in ("070v_90C", "050v_90C"):
            s = d["summary"][ck]
            print(
                f"  {ck} @{s['freq_ghz']:.3f}G: Active={s['active_p_tot_mw']:.3f}mW (E_dyn={s['active_e_dyn_pj']:.3f}pJ, lk={s['p_leak_mw']:.3f}mW) "
                f"-> Gated={s['gated_p_tot_mw']:.3f}mW (E_dyn={s['gated_e_dyn_pj']:.6f}pJ) | "
                f"DynCut={s['icg_dyn_cut_factor']:,.1f}x (-{s['icg_dyn_cut_pct']:.4f}%) | "
                f"TotCut=-{s['tot_power_cut_pct']:.2f}% | di/dt={s['active_didt_ma_per_ns']:.1f}->{s['gated_didt_ma_per_ns']:.2f} mA/ns"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
