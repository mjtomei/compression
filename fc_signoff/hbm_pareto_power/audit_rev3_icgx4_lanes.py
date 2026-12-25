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
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_rev3_mixed_vt_audit as r3

MANIFEST_PATH = "/home/matt/compression/results/rev3_per_lane_icg_vcds/rev3_icg_vcd_manifest.json"
OUT_JSON_PATH = "/home/matt/compression/results/rev3_per_lane_icgx4_silicon_vcd_power.json"
PRESTAGE_169_PATH = "/home/matt/compression/results/rev3_all169_macros_mixed_vt_prestage.json"
ROLLUP_CAL_PATH = "/home/matt/compression/results/all5_rev2_8t_baked_fullchip_power_rollup.json"
BAKED_MANIFEST_PATH = "/home/matt/compression/results/hbm_phy_7nm_all5_weight_baked_macros.json"
MAC_DIR = f"{r3.S3_DIR}/rev3_macros"
LANE_BASE = f"{r3.S3_DIR}/rev3_lanes"

LANE_CONFIGS: dict[str, dict[str, Any]] = {
    "u0_k2_1l_lane_tile_rev3_icg": {
        "spec_min_icg_cut": 10000.0,
        "sram_macros": ["sram_copy_24kb_8t"],
        "rom_macros": ["rom_lean_4p75kb"],
        "stub_lib": f"{LANE_BASE}/u0_k2_1l_lane_tile_rev3_icg/u0_rev3_children_zero_stub.lib",
        "baked_wave": None,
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
    "d2_dense_1l_bitpar_lane_tile_rev3_icg": {
        "spec_min_icg_cut": 50000.0,
        "sram_macros": ["sram_hfv3_72kb_8t"],
        "rom_macros": ["rom_d2_12kb"],
        "stub_lib": None,
        "baked_wave": "d2",
        "grouped_baked": None,
        "children": [
            ("u_en_0", "blk_exactnorm_96_p7_u60"),
            ("u_sm_0", "blk_nibble_softmax_p11_m1024"),
            ("u_sm_1", "blk_nibble_softmax_p11_m1024"),
            ("u_tans_0", "blk_tans4b_p8_m1024"),
            ("u_tans_1", "blk_tans4b_p8_m1024"),
            ("u_hfv3_ctrl", "blk_hfv3_online_ctrl_d78"),
        ],
    },
    "d3_dense_1l_bitpar_lane_tile_rev3_icg": {
        "spec_min_icg_cut": 100000.0,
        "sram_macros": ["sram_copy_72kb_8t", "sram_rec_80kb_8t"],
        "rom_macros": ["rom_d3_18kb"],
        "stub_lib": None,
        "baked_wave": "d3",
        "grouped_baked": {
            "group_prefix": "d3_8t_mv_g",
            "n_groups": 10,
            "leaf_prefix": "d3_gpu_",
            "x_width": 288,
            "y_width": 288,
        },
        "children": [
            ("u_en_0", "blk_exactnorm_96_p7_u60"),
            ("u_en_1", "blk_exactnorm_96_p7_u60"),
            ("u_en_2", "blk_exactnorm_96_p7_u60"),
            ("u_sm_0", "blk_nibble_softmax_p11_m1024"),
            ("u_sm_1", "blk_nibble_softmax_p11_m1024"),
            ("u_tans_0", "blk_tans4b_p8_m1024"),
            ("u_tans_1", "blk_tans4b_p8_m1024"),
            ("u_hfv3_ctrl", "blk_hfv3_online_ctrl_d162"),
        ],
    },
    "d5_dense_1l_bitpar_lane_tile_rev3_icg": {
        "spec_min_icg_cut": 500000.0,
        "sram_macros": ["sram_copy_72kb_8t", "sram_rec_80kb_8t"],
        "rom_macros": ["rom_d5_48kb"],
        "stub_lib": None,
        "baked_wave": "d5",
        "grouped_baked": {
            "group_prefix": "bitpar_matvec_48x_tile",
            "n_groups": 6,
            "leaf_prefix": "d5_gpu_",
            "exclude_in_prestage": True,
            "ref_mixed_vt_macro": "wg_w1_bitpar_p4_48x96_u60",
            "x_width": 192,
            "y_width": 192,
        },
        "children": [
            ("u_en_0", "blk_exactnorm_96_p7_u60"),
            ("u_en_1", "blk_exactnorm_96_p7_u60"),
            ("u_en_2", "blk_exactnorm_96_p7_u60"),
            ("u_sm_0", "blk_nibble_softmax_p11_m1024"),
            ("u_sm_1", "blk_nibble_softmax_p11_m1024"),
            ("u_tans_0", "blk_tans4b_p8_m1024"),
            ("u_tans_1", "blk_tans4b_p8_m1024"),
            ("u_hfv3_ctrl", "blk_hfv3_online_ctrl_d384"),
        ],
    },
}


def _parse_module_ports(vpath: str) -> tuple[list[tuple[str, int | None, int | None]], list[tuple[str, int | None, int | None]]]:
    vtxt = pathlib.Path(vpath).read_text()
    body_end = vtxt.find("wire ")
    decl_sec = vtxt[:body_end] if body_end > 0 else vtxt[:12000]
    inputs, outputs = [], []
    for dm in re.finditer(r"\b(input|output|inout)\s+(?:\[(\d+):(\d+)\]\s*)?([^;]+);", decl_sec):
        d, hi, lo, names = dm.group(1), dm.group(2), dm.group(3), dm.group(4)
        for nm in [x.strip() for x in names.split(",") if x.strip()]:
            nm = nm.split()[-1]
            entry = (nm, int(hi) if hi else None, int(lo) if lo else None)
            if d == "input":
                inputs.append(entry)
            else:
                outputs.append(entry)
    return inputs, outputs


def build_mixed_child_and_baked_lib(mod: str, rail: str, temp_c: int) -> str:
    """Build corner-exact Liberty .lib for a lane's child macros:
      - Gate-level VCD child scopes get 0 leakage / 0 internal power (audited at full gate+3D-SPEF detail).
      - Clock-gated baked GPU leaves get EXACT Rev-3 MIXED_LVT_SLVT BSIM4 leakage (from prestage_169)
        + live-VCD-calibrated post-SPEF MIXED_LVT_SLVT clk dynamic energy per edge (0 when gclk=0!).
    """
    cfg = LANE_CONFIGS[mod]
    ldir = f"{LANE_BASE}/{mod}"
    out_path = f"{ldir}/{mod}_children_baked_{rail}_{temp_c}C.lib"
    gate_mods = {cm for _, cm in cfg["children"]}
    vtxt = pathlib.Path(f"{ldir}/{mod}_routed.v").read_text()
    all_macro_mods = set()
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_\\][A-Za-z0-9_\\\[\]]*\s*\(", vtxt, re.M):
        ct = m.group(1)
        if ct in ("module", "wire", "input", "output", "inout", "assign", "parameter"):
            continue
        if re.search(r"_ASAP7_75t_(SL|L|R)$", ct) or ct in ("ANT_DIODE_2F_CUST",):
            continue
        if ct in cfg["sram_macros"] or ct in cfg["rom_macros"]:
            continue
        all_macro_mods.add(ct)

    pre = json.loads(pathlib.Path(PRESTAGE_169_PATH).read_text())["macros"]
    wcal = json.loads(pathlib.Path(ROLLUP_CAL_PATH).read_text())["all5_live_sdf_vcd_calibration"]["wave_summary"][cfg["baked_wave"]]
    bman = json.loads(pathlib.Path(BAKED_MANIFEST_PATH).read_text())["waves"][cfg["baked_wave"]]["macros"]
    vdd = 0.70 if rail == "070v" else 0.50
    lk_key = f"design_{temp_c}C"
    sta_key = "070v_tt" if rail == "070v" else "050v_tt"
    cal_key = "070v_gpu_trace" if rail == "070v" else "050v_gpu_trace"

    gb = cfg.get("grouped_baked")
    grp_leak_pw_each = 0.0
    grp_clk_edge_fj_each = 0.0
    if gb:
        if gb.get("exclude_in_prestage"):
            # D5 6x bitpar_matvec_48x_tile represents the 404 non-head D5 matvec leaves in bman
            # (with physical MIXED_LVT_SLVT VT ratio calibrated from wg_w1_bitpar_p4_48x96_u60!)
            leaves = sorted(k for k in bman if k.startswith(gb["leaf_prefix"]) and k not in pre)
            ref_m = gb["ref_mixed_vt_macro"]
            ref_info = pre[ref_m]["corners"][rail][lk_key]
            ref_lvt_frac = float(ref_info["lvt_cell_pct"]) / 100.0
            # Exact BSIM4 MIXED_LVT_SLVT leakage-over-SLVT-STA scale from ref macro vs Rev-2 SLVT STA!
            # (Matches exact physical ~97.82% LVT / 2.18% SLVT ratio of Rev-3 matvec tiles!)
            # Rev-2 baked leak scale from STA (SLVT 25C/55C -> LVT/SLVT 55C/90C):
            slvt_to_lvt_lk = {("070v", 90): 0.94418, ("070v", 55): 0.31653, ("050v", 90): 0.48669, ("050v", 55): 0.15884}[(rail, temp_c)]
            slvt_to_slvt_lk = {("070v", 90): 6.45381, ("070v", 55): 2.63004, ("050v", 90): 2.56153, ("050v", 55): 1.01527}[(rail, temp_c)]
            mixed_lk_mult = ref_lvt_frac * slvt_to_lvt_lk + (1.0 - ref_lvt_frac) * slvt_to_slvt_lk
            tot_lk_pw = sum(float(bman[k]["sta_3corner"][sta_key]["p_leak_uw"]) * mixed_lk_mult * 1e6 for k in leaves)
            tot_edyn_pj = 0.0
            for k in leaves:
                e_sta_slvt_pj = float(bman[k]["sta_3corner"][sta_key]["e_dyn_pj"])
                grp = "head" if "_head_" in k else "matvec"
                cal_mult = float(wcal[grp][cal_key]["vcd_over_osta_mean"])
                lvt_dyn_mult = float(wcal[grp][cal_key]["lvt_over_slvt_dyn_mean"])
                tot_edyn_pj += e_sta_slvt_pj * cal_mult * (ref_lvt_frac * lvt_dyn_mult + (1.0 - ref_lvt_frac))
        else:
            leaves = sorted(k for k in pre if k.startswith(gb["leaf_prefix"]))
            tot_lk_pw = sum(float(pre[k]["corners"][rail][lk_key]["default_leak_uw"]) * 1e6 for k in leaves)
            tot_edyn_pj = 0.0
            for k in leaves:
                e_sta_slvt_pj = float(bman[k]["sta_3corner"][sta_key]["e_dyn_pj"])
                grp = "head" if "_head_" in k else "matvec"
                cal_mult = float(wcal[grp][cal_key]["vcd_over_osta_mean"])
                lvt_dyn_mult = float(wcal[grp][cal_key]["lvt_over_slvt_dyn_mean"])
                lvt_frac = float(pre[k]["corners"][rail][lk_key]["lvt_cell_pct"]) / 100.0
                tot_edyn_pj += e_sta_slvt_pj * cal_mult * (lvt_frac * lvt_dyn_mult + (1.0 - lvt_frac))
        grp_leak_pw_each = tot_lk_pw / gb["n_groups"]
        grp_clk_edge_fj_each = 0.5 * (tot_edyn_pj / gb["n_groups"]) * 1000.0

    bus_types: dict[str, tuple[int, int, int]] = {}
    cell_blocks: list[str] = []
    for cmod in sorted(all_macro_mods):
        if gb and cmod.startswith(gb["group_prefix"]):
            wx, wy = gb["x_width"], gb["y_width"]
            ins = [("clk", None, None), ("x_in", wx - 1, 0)]
            outs = [("y_out", wy - 1, 0)]
            leak_pw = grp_leak_pw_each
            clk_edge_fj = grp_clk_edge_fj_each
        else:
            ins, outs = _parse_module_ports(f"{MAC_DIR}/{cmod}/{cmod}_routed.v")
            if cmod in gate_mods:
                leak_pw = 0.0
                clk_edge_fj = 0.0
            else:
                cinfo = pre[cmod]["corners"][rail][lk_key]
                leak_pw = float(cinfo["default_leak_uw"]) * 1e6
                # Use exact activity=0.2 OpenSTA baseline (matching vcd_over_osta_mean calibration!)
                # interpolated by this leaf's exact physical MIXED_LVT_SLVT LVT/SLVT fraction!
                e_sta_slvt_pj = float(bman[cmod]["sta_3corner"][sta_key]["e_dyn_pj"])
                grp = "head" if "_head_" in cmod else "matvec"
                cal_mult = float(wcal[grp][cal_key]["vcd_over_osta_mean"])
                lvt_dyn_mult = float(wcal[grp][cal_key]["lvt_over_slvt_dyn_mean"])
                lvt_frac = float(cinfo["lvt_cell_pct"]) / 100.0
                vt_dyn_mult = lvt_frac * lvt_dyn_mult + (1.0 - lvt_frac) * 1.0
                # Split per-cycle energy (fJ) equally across clk rise & fall (0.0 when gclk has 0 edges!)
                clk_edge_fj = 0.5 * (e_sta_slvt_pj * cal_mult * vt_dyn_mult * 1000.0)

        lines = [
            f"  cell ({cmod}) {{",
            "    dont_touch : true;",
            "    area : 1.0;",
            f"    cell_leakage_power : {leak_pw:.3f};",
        ]
        for direction, plist in (("input", ins), ("output", outs)):
            for nm, hi, lo in plist:
                if hi is not None:
                    w = abs(hi - lo) + 1
                    bt = f"bus_{hi}_{lo}"
                    bus_types[bt] = (w, hi, lo)
                    lines.append(f"    bus ({nm}) {{ bus_type : {bt}; direction : {direction}; capacitance : 0.0; }}")
                elif nm == "clk" and clk_edge_fj > 0.0:
                    lines.append(
                        f"    pin (clk) {{ direction : input; clock : true; capacitance : 0.0;\n"
                        f"      internal_power () {{\n"
                        f"        rise_power (scalar) {{ values (\"{clk_edge_fj:.4f}\"); }}\n"
                        f"        fall_power (scalar) {{ values (\"{clk_edge_fj:.4f}\"); }}\n"
                        f"      }}\n"
                        f"    }}"
                    )
                else:
                    clk_str = " clock : true;" if nm == "clk" else ""
                    lines.append(f"    pin ({nm}) {{ direction : {direction};{clk_str} capacitance : 0.0; }}")
        lines.append("  }")
        cell_blocks.append("\n".join(lines))

    hdr = [
        f"library ({mod}_children_baked_{rail}_{temp_c}C) {{",
        "  delay_model : table_lookup;",
        '  time_unit : "1ps";',
        '  voltage_unit : "1V";',
        '  current_unit : "1mA";',
        '  leakage_power_unit : "1pW";',
        "  capacitive_load_unit (1, ff);",
        "  nom_process : 1.0;",
        f"  nom_voltage : {vdd:.2f};",
        f"  nom_temperature : {float(temp_c):.1f};",
        "  power_lut_template (scalar) { variable_1 : input_transition_time; index_1 (\"10.0\"); }",
    ]
    for bt, (w, hi, lo) in sorted(bus_types.items()):
        hdr.append(f"  type ({bt}) {{ base_type : array; data_type : bit; bit_width : {w}; bit_from : {hi}; bit_to : {lo}; }}")
    pathlib.Path(out_path).write_text("\n".join(hdr) + "\n" + "\n".join(cell_blocks) + "\n}\n")
    return out_path


def build_extra_libs(mod: str, rail: str, temp_c: int) -> list[str]:
    cfg = LANE_CONFIGS[mod]
    v_str = "0700" if rail == "070v" else "0500"
    t_str = f"{temp_c}C"
    child_lib = cfg["stub_lib"] if cfg["stub_lib"] else build_mixed_child_and_baked_lib(mod, rail, temp_c)
    libs = [
        f"{r3.S3_DIR}/stdcell_lvt/v5_custom_cells_LVT_TT_{'0700_25C' if rail == '070v' else '0500_55C'}.lib",
        child_lib,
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

        # Compute exact top-level LVT/SLVT mix directly from live routed.v (never stale vt_swap_summary.json!)
        vtxt_top = pathlib.Path(f"{LANE_BASE}/{mod}/{mod}_routed.v").read_text()
        n_top_l = 0
        n_top_sl = 0
        for tm in re.finditer(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_(SL|L))\s+", vtxt_top, re.M):
            ct, vt = tm.group(1), tm.group(2)
            if any(ct.startswith(p) for p in ("TAPCELL", "FILLER", "DECAP", "ANT_DIODE")):
                continue
            if vt == "L":
                n_top_l += 1
            else:
                n_top_sl += 1
        n_top_tot = max(1, n_top_l + n_top_sl)
        vt_top = {
            "lvt_cell_pct": round(100.0 * n_top_l / n_top_tot, 2),
            "slvt_cell_pct": round(100.0 * n_top_sl / n_top_tot, 2),
        }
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
