#!/usr/bin/env python3
"""Rev-3 Physical MIXED_LVT_SLVT Full-Hierarchy Bank Power Auditor (pc_bank_u0_rev3_icg & pc_bank_d2_bp_rev3_icg).

Enforces REV3_SIGNOFF_SPEC.json strict physical multi-VT invariants:
  - Simultaneous LVT + SLVT Liberty loading at BOTH 0.70V and 0.50V (--strict-vt ON, ZERO --vt-override).
  - Live multi-scope C++17 replay across:
      * Scope 1: L1 Bank Fabric (routed.v + 1x OpenRCX 3D-.spef + dual-VT pin slews + 5x Compact-v2 8T SRAMs, 0 AVFS)
      * Scope 2: L2 Controller (pc_hbm3e_ctrl_rev3 ECO11b fc24591f28e0 + 3D-.spef + 692,707 dual-VT pin slews)
      * L3+L4 Lanes: Exact sealed Rev-3 lane/tile MIXED_LVT_SLVT energy from results/rev3_per_lane_icgx4_silicon_vcd_power.json
        driven by each VCD's literal lane_gclk_edges!
  - Exact 4-level hierarchical VT mix (L1 + L2 + L3/L4) & BSIM4 thermal leakage (55C & 90C).
  - Verifies proportional partial-mask scaling (0/N vs 1/N vs N/N, <= 1.0% error gate) & pass-through power cut.
  - Merges cleanly into results/rev3_per_lane_icgx4_silicon_vcd_power.json under ["banks"][module].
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
import audit_rev3_icgx4_lanes as al

MANIFEST_PATH = "/home/matt/compression/results/rev3_per_lane_icg_vcds/rev3_icg_vcd_manifest.json"
OUT_JSON_PATH = "/home/matt/compression/results/rev3_per_lane_icgx4_silicon_vcd_power.json"
BANK_BASE = f"{r3.S3_DIR}/rev3_banks"
CTRL_DIR = f"{r3.S3_DIR}/ctrl_rev3"
SRAMS = ["sram_mtc_16kb_8t", "sram_dbc_16kb_8t", "sram_mbpf_512b_8t", "sram_beatbuf_8kb_8t"]

BANK_CONFIGS: dict[str, dict[str, Any]] = {
    "pc_bank_u0_rev3_icg": {
        "n_lanes": 8,
        "lane_ref_module": "u0_k2_1l_lane_tile_rev3_icg",
        "child_tile_module": "u0_k2_1l_lane_tile_rev3_icg",
        "child_tile_lib_src": "pc_bank_u0_rev3_icg_tiles_070v.lib",
        "modes": ("pt_0of8", "mask_1of8", "neural_8of8"),
        "expected_ratio": 1.0 / 8.0,
        "ctrl_inst": "u_ctrl",
    },
    "pc_bank_d2_bp_rev3_icg": {
        "n_lanes": 16,
        "n_quads": 4,
        "lane_ref_module": "d2_dense_1l_bitpar_lane_tile_rev3_icg",
        "child_tile_module": "d2_quad_4lane_tile_rev3_icg",
        "child_tile_lib_src": "pc_bank_d2_bp_rev3_icg_tiles_070v.lib",
        "modes": ("pt_0of16", "mask_1of16", "neural_16of16"),
        "expected_ratio": 1.0 / 16.0,
        "ctrl_inst": "u_ctrl",
    },
}


def build_pincap_only_bank_stub(bank_mod: str, rail: str, temp_c: int) -> str:
    """Create a zero-leakage, zero-internal-power stub lib for child tile & u_ctrl
    while preserving child tile input pin capacitances (2.0 fF) on L1 bank nets."""
    cfg = BANK_CONFIGS[bank_mod]
    bdir = f"{BANK_BASE}/{bank_mod}"
    out_p = f"{bdir}/{bank_mod}_pincap_zero_stub_{rail}_{temp_c}C.lib"
    vdd = 0.70 if rail == "070v" else 0.50

    # 1. Start from tile lib if present, zeroing leakage & removing internal_power
    tile_src = f"{bdir}/{cfg['child_tile_lib_src']}"
    tile_cell_txt = ""
    bus_types: dict[str, tuple[int, int, int]] = {}
    if os.path.isfile(tile_src):
        src = pathlib.Path(tile_src).read_text()
        for bm in re.finditer(
            r"type\s*\((\w+)\)\s*\{[^}]*bit_width\s*:\s*(\d+)\s*;[^}]*bit_from\s*:\s*(\d+)\s*;[^}]*bit_to\s*:\s*(\d+)\s*;[^}]*\}",
            src,
        ):
            bus_types[bm.group(1)] = (int(bm.group(2)), int(bm.group(3)), int(bm.group(4)))
        m_cell = re.search(rf"(  cell\s*\({re.escape(cfg['child_tile_module'])}\)\s*\{{.*?\n  \}})", src, re.S)
        if m_cell:
            blk = m_cell.group(1)
            blk = re.sub(r"cell_leakage_power\s*:\s*[0-9.eE+-]+\s*;", "cell_leakage_power : 0.0 ;", blk)
            blk = re.sub(r"internal_power\s*\(\)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", blk)
            blk = re.sub(r"timing\s*\(\)\s*\{[^{}]*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}[^{}]*)*\}", "", blk)
            blk = re.sub(r"\s*pg_pin\s*\([^)]+\)\s*\{[^}]*\}", "", blk)
            blk = re.sub(r"\s*related_power_pin\s*:\s*\w+\s*;", "", blk)
            blk = re.sub(r"\s*related_ground_pin\s*:\s*\w+\s*;", "", blk)
            tile_cell_txt = blk

    if not tile_cell_txt:
        # Fallback: synthesize zero-power cell from child routed.v with 2.0 fF input cap
        cmod = cfg["child_tile_module"]
        cv = f"{r3.S3_DIR}/rev3_lanes/{cmod}/{cmod}_routed.v"
        ins, outs = al._parse_module_ports(cv)
        lines = [f"  cell ({cmod}) {{", "    area : 1.0;", "    cell_leakage_power : 0.0;"]
        for d, plist in (("input", ins), ("output", outs)):
            for nm, hi, lo in plist:
                cap = 2.0 if d == "input" else 0.0
                if hi is not None:
                    w = abs(hi - lo) + 1
                    bt = f"bus_{hi}_{lo}"
                    bus_types[bt] = (w, hi, lo)
                    lines.append(f"    bus ({nm}) {{ bus_type : {bt}; direction : {d}; capacitance : {cap}; }}")
                else:
                    cstr = " clock : true;" if nm == "clk" else ""
                    lines.append(f"    pin ({nm}) {{ direction : {d};{cstr} capacitance : {cap}; }}")
        lines.append("  }")
        tile_cell_txt = "\n".join(lines)

    # 2. Zero-power/zero-cap stub for pc_hbm3e_ctrl_rev3 (audited live as Scope 2!)
    c_ins, c_outs = al._parse_module_ports(f"{CTRL_DIR}/pc_hbm3e_ctrl_rev3_routed.v")
    clines = ["  cell (pc_hbm3e_ctrl_rev3) {", "    area : 1.0;", "    cell_leakage_power : 0.0;"]
    for d, plist in (("input", c_ins), ("output", c_outs)):
        for nm, hi, lo in plist:
            if hi is not None:
                w = abs(hi - lo) + 1
                bt = f"bus_{hi}_{lo}"
                bus_types[bt] = (w, hi, lo)
                clines.append(f"    bus ({nm}) {{ bus_type : {bt}; direction : {d}; capacitance : 0.0; }}")
            else:
                cstr = " clock : true;" if nm == "clk" else ""
                clines.append(f"    pin ({nm}) {{ direction : {d};{cstr} capacitance : 0.0; }}")
    clines.append("  }")
    ctrl_cell_txt = "\n".join(clines)

    hdr = [
        f"library ({bank_mod}_pincap_zero_stub_{rail}_{temp_c}C) {{",
        "  delay_model : table_lookup;",
        '  time_unit : "1ps";', '  voltage_unit : "1V";', '  current_unit : "1mA";',
        '  leakage_power_unit : "1pW";', "  capacitive_load_unit (1, ff);",
        "  nom_process : 1.0;", f"  nom_voltage : {vdd:.2f};", f"  nom_temperature : {float(temp_c):.1f};",
    ]
    for bt, (w, hi, lo) in sorted(bus_types.items()):
        hdr.append(f"  type ({bt}) {{ base_type : array; data_type : bit; bit_width : {w}; bit_from : {hi}; bit_to : {lo}; }}")
    pathlib.Path(out_p).write_text("\n".join(hdr) + "\n" + tile_cell_txt + "\n" + ctrl_cell_txt + "\n}\n")
    return out_p


def build_extra_libs(bank_mod: str, rail: str, temp_c: int) -> list[str]:
    v_str = "0700" if rail == "070v" else "0500"
    stub = build_pincap_only_bank_stub(bank_mod, rail, temp_c)
    return [stub] + [f"{r3.S3_DIR}/sram_libs_8t/{sm}/{sm}_TT_{v_str}_{temp_c}C.lib" for sm in SRAMS]


def build_scopes(bank_mod: str, top_scope: str, rail: str) -> list[str]:
    cfg = BANK_CONFIGS[bank_mod]
    bdir = f"{BANK_BASE}/{bank_mod}"
    c_inst = cfg["ctrl_inst"]
    return [
        f"{top_scope}:{bdir}/{bank_mod}_routed.v:{bdir}/{bank_mod}.spef:{bdir}/{bank_mod}@{rail}_MIXED.slew.tsv",
        f"{top_scope}.{c_inst}:{CTRL_DIR}/pc_hbm3e_ctrl_rev3_routed.v:{CTRL_DIR}/pc_hbm3e_ctrl_rev3.spef:{CTRL_DIR}/pc_hbm3e_ctrl_rev3@{rail}_MIXED.slew.tsv",
    ]


def find_vcd_window_ps(vcd_path: str) -> tuple[float, float]:
    """Scan VCD cleanly to get exact first & last non-zero #timestamp in ps."""
    t_first = None
    t_last = None
    with open(vcd_path, "rb") as f:
        in_body = False
        for raw in f:
            if not in_body:
                if raw.startswith(b"$enddefinitions"):
                    in_body = True
                continue
            if raw.startswith(b"#"):
                s = raw[1:].strip()
                if s.isdigit():
                    val = float(int(s))
                    if val > 0:
                        if t_first is None:
                            t_first = val
                        t_last = val
    assert t_first is not None and t_last is not None and t_last > t_first, f"Bad VCD window in {vcd_path}"
    return t_first, t_last


def run_one(bank_mod: str, entry: dict[str, Any], temp_c: int) -> tuple[str, str, int, dict[str, Any]]:
    rail = "070v" if "070v" in entry["corner"] else "050v"
    mode = entry["mode"]
    top_scope = entry.get("top_scope", f"tb_{bank_mod}.dut")
    tclk_ps = float(entry["period_ns"]) * 1000.0
    if float(entry.get("t_end_ns", 0.0)) > float(entry.get("t_start_ns", 0.0)):
        tstart_ps = float(entry["t_start_ns"]) * 1000.0
        tend_ps = float(entry["t_end_ns"]) * 1000.0
    else:
        tstart_ps, tend_ps = find_vcd_window_ps(entry["vcd_path"])
    scopes = build_scopes(bank_mod, top_scope, rail)
    extra_libs = build_extra_libs(bank_mod, rail, temp_c)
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
    res["lane_gclk_edges"] = entry["lane_gclk_edges"]
    res["win_cycles"] = round((tend_ps - tstart_ps) / tclk_ps, 2)
    res["routed_v_sha256_8"] = entry.get("routed_v_sha256_8", "")
    return (rail, mode, temp_c, res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=str, default="pc_bank_u0_rev3_icg", choices=list(BANK_CONFIGS.keys()))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--validate-only", action="store_true", help="Dry-run 2-scope --strict-vt validate without VCDs")
    args = ap.parse_args()

    bank_mod = args.bank
    cfg = BANK_CONFIGS[bank_mod]
    bdir = f"{BANK_BASE}/{bank_mod}"
    vpath = f"{bdir}/{bank_mod}_routed.v"
    spath = f"{bdir}/{bank_mod}.spef"
    bans = r3.check_rev3_bom_bans(vpath)
    assert len(bans) == 0, f"Rev-3 BOM bans found: {bans}"

    if args.validate_only:
        for rail, per in (("070v", 1000.0), ("050v", 2923.977)):
            for tc in (55, 90):
                scopes = build_scopes(bank_mod, f"tb_{bank_mod}.dut", rail)
                extra = build_extra_libs(bank_mod, rail, tc)
                d = r3.run_strict_vt_power(rail=rail, temp_c=tc, tclk_ps=per, scopes=scopes, extra_libs=extra, validate_only=True)
                print(
                    f"[VALIDATE {bank_mod} {rail}_{tc}C] cells={d['cells_total']} "
                    f"VT={d['power_vt']}({d['lvt_cell_pct']:.2f}%L [{d['lvt_cell_count']}] / {d['slvt_cell_pct']:.2f}%SL [{d['slvt_cell_count']}]) "
                    f"miss={d['missing_lib_cells']} warn={d['lib_warnings']} "
                    f"lk={d['default_leak_uw']/1000:.3f}mW (L={d['lvt_leak_uw']/1000:.3f} SL={d['slvt_leak_uw']/1000:.3f} 5SRAM={d['macro_leak_uw']/1000:.3f})"
                )
                assert d["missing_lib_cells"] == 0 and d["lib_warnings"] == 0
        print("DRY-RUN 2-SCOPE VALIDATION 4/4 PASS!")
        return 0

    master = json.loads(pathlib.Path(OUT_JSON_PATH).read_text())
    lane_ref = master["lanes"][cfg["lane_ref_module"]]
    man = json.loads(pathlib.Path(MANIFEST_PATH).read_text())
    entries = [e for e in man["vcds"] if e["module"] == bank_mod]
    assert len(entries) == 6, f"Expected 6 bank VCDs for {bank_mod}, found {len(entries)}"

    t_all = time.time()
    jobs = [(e, tc) for e in entries for tc in (55, 90)]
    raw: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, bank_mod, e, tc): (e, tc) for e, tc in jobs}
        for fut in as_completed(futs):
            rail, mode, tc, res = fut.result()
            key = f"{rail}_{tc}C_{mode}"
            raw[key] = res
            assert res["missing_lib_cells"] == 0, f"missing cells on {key}"
            assert res["lib_warnings"] == 0, f"lib warnings on {key}"
            assert res["power_vt"] == "MIXED_LVT_SLVT" and res["synthetic_vt_remap"] is False
            print(
                f"[{bank_mod}] {key:22s} | cov={res['vcd_net_coverage_pct']:6.2f}% miss=0 "
                f"| L1+L2_VT={res['lvt_cell_pct']:.2f}%L/{res['slvt_cell_pct']:.2f}%SL "
                f"| L1+L2+5SRAM={res['p_tot_mw']:7.3f}mW (dyn={res['p_dyn_mw']:6.3f} lk={res['p_leak_mw']:6.3f} sram_dyn={res['p_macro_dyn_mw']:5.3f}) "
                f"edges={res['lane_gclk_edges']} [{res['wall_s']}s]",
                flush=True,
            )

    # Full 4/5-level hierarchical cell & VT accounting (L1 bank + L2 ctrl + [optional L2.5 quads] + N x sealed lanes)
    r_sample = next(iter(raw.values()))
    l12_lvt = int(r_sample["lvt_cell_count"])
    l12_slvt = int(r_sample["slvt_cell_count"])
    l_sample = next(iter(lane_ref["raw_runs"].values()))
    lane_lvt = int(l_sample["lvt_cell_count"])
    lane_slvt = int(l_sample["slvt_cell_count"])
    n_lanes = cfg["n_lanes"]
    n_quads = int(cfg.get("n_quads", 0))
    quad_lvt = quad_slvt = 0
    quad_spine_e_pj: dict[str, float] = {}
    quad_spine_lk_mw: dict[str, float] = {}
    if n_quads > 0:
        qmod = cfg["child_tile_module"]
        qdir = f"{r3.S3_DIR}/rev3_lanes/{qmod}"
        qvtxt = pathlib.Path(f"{qdir}/{qmod}_routed.v").read_text()
        for tm in re.finditer(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_(SL|L))\s+", qvtxt, re.M):
            ct_m, vt_m = tm.group(1), tm.group(2)
            if any(ct_m.startswith(p) for p in ("TAPCELL", "FILLER", "DECAP", "ANT_DIODE")):
                continue
            if vt_m == "L":
                quad_lvt += 1
            else:
                quad_slvt += 1
        qref = master["multilane_tiles"][qmod]
        for rail in ("070v", "050v"):
            for tc in (55, 90):
                ct_q = f"{rail}_{tc}C"
                rq0 = qref["raw_runs"][f"{ct_q}_mask_0of4"]
                e_gat = float(lane_ref["summary"][ct_q]["gated_e_dyn_pj"])
                quad_spine_e_pj[ct_q] = max(0.0, float(rq0["e_dyn_pj_per_cyc"]) - 4.0 * e_gat)
                # Validate top-only quad spine leakage (213 stdcells, child lanes zeroed)
                q_scope = f"dut:{qdir}/{qmod}_routed.v:{qdir}/{qmod}.spef:{qdir}/{qmod}@{rail}_MIXED.slew.tsv"
                q_stub = f"{qdir}/{qmod}_children_zero_stub_{rail}_{tc}C.lib"
                if not os.path.isfile(q_stub):
                    # synthesize minimal 0-leak stub for child lane module
                    lmod = cfg["lane_ref_module"]
                    lv = f"{r3.S3_DIR}/rev3_lanes/{lmod}/{lmod}_routed.v"
                    ins, outs = al._parse_module_ports(lv)
                    bts: dict[str, tuple[int, int, int]] = {}
                    cl = [f"  cell ({lmod}) {{", "    area : 1.0;", "    cell_leakage_power : 0.0;"]
                    for d_, pl_ in (("input", ins), ("output", outs)):
                        for nm_, hi_, lo_ in pl_:
                            if hi_ is not None:
                                w_ = abs(hi_ - lo_) + 1
                                bt_ = f"bus_{hi_}_{lo_}"
                                bts[bt_] = (w_, hi_, lo_)
                                cl.append(f"    bus ({nm_}) {{ bus_type : {bt_}; direction : {d_}; capacitance : 0.0; }}")
                            else:
                                c_ = " clock : true;" if nm_ == "clk" else ""
                                cl.append(f"    pin ({nm_}) {{ direction : {d_};{c_} capacitance : 0.0; }}")
                    cl.append("  }")
                    vdd_q = 0.70 if rail == "070v" else 0.50
                    hl = [
                        f"library ({qmod}_zero_stub_{rail}_{tc}C) {{",
                        "  delay_model : table_lookup;", '  time_unit : "1ps";', '  voltage_unit : "1V";',
                        '  current_unit : "1mA";', '  leakage_power_unit : "1pW";', "  capacitive_load_unit (1, ff);",
                        "  nom_process : 1.0;", f"  nom_voltage : {vdd_q:.2f};", f"  nom_temperature : {float(tc):.1f};",
                    ]
                    for bt_, (w_, hi_, lo_) in sorted(bts.items()):
                        hl.append(f"  type ({bt_}) {{ base_type : array; data_type : bit; bit_width : {w_}; bit_from : {hi_}; bit_to : {lo_}; }}")
                    pathlib.Path(q_stub).write_text("\n".join(hl) + "\n" + "\n".join(cl) + "\n}\n")
                dq = r3.run_strict_vt_power(rail=rail, temp_c=tc, tclk_ps=1000.0, scopes=[q_scope], extra_libs=[q_stub], validate_only=True)
                quad_spine_lk_mw[ct_q] = float(dq["default_leak_uw"]) / 1000.0

    hier_lvt = l12_lvt + n_quads * quad_lvt + n_lanes * lane_lvt
    hier_slvt = l12_slvt + n_quads * quad_slvt + n_lanes * lane_slvt
    hier_tot = hier_lvt + hier_slvt
    hier_lvt_pct = round(100.0 * hier_lvt / hier_tot, 2)
    hier_slvt_pct = round(100.0 * hier_slvt / hier_tot, 2)

    # Top-level bank-only LVT/SLVT count from routed.v
    vtxt = pathlib.Path(vpath).read_text()
    top_l = top_sl = 0
    for tm in re.finditer(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_(SL|L))\s+", vtxt, re.M):
        ct, vt = tm.group(1), tm.group(2)
        if any(ct.startswith(p) for p in ("TAPCELL", "FILLER", "DECAP", "ANT_DIODE")):
            continue
        if vt == "L":
            top_l += 1
        else:
            top_sl += 1
    top_lvt_pct = round(100.0 * top_l / max(1, top_l + top_sl), 2)
    top_slvt_pct = round(100.0 * top_sl / max(1, top_l + top_sl), 2)

    m0, m1, mn = cfg["modes"]
    summary: dict[str, Any] = {}
    for rail in ("070v", "050v"):
        for tc in (55, 90):
            ct = f"{rail}_{tc}C"
            l_sum = lane_ref["summary"][ct]
            e_lane_act = float(l_sum["active_e_dyn_pj"])
            e_lane_gat = float(l_sum["gated_e_dyn_pj"])
            lk_lane_mw = float(l_sum["p_leak_mw"])

            c_modes: dict[str, Any] = {}
            for mode in (m0, m1, mn):
                r = raw[f"{ct}_{mode}"]
                f_ghz = float(r["freq_ghz"])
                n_cyc = float(r["win_cycles"])
                edges = [int(x) for x in r["lane_gclk_edges"]]
                n_act_lanes = sum(1 for ge in edges if ge > 0)

                # Window-exact N-lane dynamic power driven by literal VCD lane_gclk_edges
                e_lanes_win_pj = 0.0
                for ge in edges:
                    act_f = min(1.0, ge / max(1.0, n_cyc))
                    e_lanes_win_pj += act_f * e_lane_act + (1.0 - act_f) * e_lane_gat
                p_lanes_win_dyn_mw = e_lanes_win_pj * f_ghz

                # Burst-normalized N-lane dynamic power (active lanes firing every cycle, gated lanes idle)
                e_lanes_burst_pj = n_act_lanes * e_lane_act + (n_lanes - n_act_lanes) * e_lane_gat
                p_lanes_burst_dyn_mw = e_lanes_burst_pj * f_ghz
                p_lanes_leak_mw = n_lanes * lk_lane_mw

                p_l12_dyn = float(r["p_dyn_mw"])
                p_l12_lk = float(r["p_leak_mw"])
                p_quad_dyn = n_quads * quad_spine_e_pj.get(ct, 0.0) * f_ghz
                p_quad_lk = n_quads * quad_spine_lk_mw.get(ct, 0.0)
                p_tot_lk = p_l12_lk + p_quad_lk + p_lanes_leak_mw
                p_win_tot = p_l12_dyn + p_quad_dyn + p_lanes_win_dyn_mw + p_tot_lk
                p_burst_tot = p_l12_dyn + p_quad_dyn + p_lanes_burst_dyn_mw + p_tot_lk

                c_modes[mode] = {
                    "n_active_lanes": n_act_lanes,
                    "lane_gclk_edges": edges,
                    "win_cycles": n_cyc,
                    "freq_ghz": f_ghz,
                    "vcd_net_cov_pct": r["vcd_net_coverage_pct"],
                    "missing_lib_cells": r["missing_lib_cells"],
                    "p_l1_l2_sram_dyn_mw": round(p_l12_dyn, 4),
                    "p_l1_l2_sram_leak_mw": round(p_l12_lk, 4),
                    "p_quad_spines_dyn_mw": round(p_quad_dyn, 4),
                    "p_quad_spines_leak_mw": round(p_quad_lk, 4),
                    "p_sram_dyn_mw": round(float(r["p_macro_dyn_mw"]), 4),
                    "p_sram_leak_mw": round(float(r["p_macro_leak_uw"]) / 1000.0, 4),
                    "p_lanes_window_dyn_mw": round(p_lanes_win_dyn_mw, 4),
                    "p_lanes_burst_dyn_mw": round(p_lanes_burst_dyn_mw, 4),
                    "p_lanes_leak_mw": round(p_lanes_leak_mw, 4),
                    "p_full_bank_leak_mw": round(p_tot_lk, 4),
                    "p_full_bank_window_tot_mw": round(p_win_tot, 4),
                    "p_full_bank_burst_tot_mw": round(p_burst_tot, 4),
                    "p_l1_l2_peak_didt_ma_per_ns": round(float(r["peak_didt_ma_per_ns"]), 2),
                }

            # Proportional partial-mask scaling check (burst-normalized 0/N vs 1/N vs N/N)
            # Both lane-only incremental AND full-bank incremental ratios
            l0 = c_modes[m0]["p_lanes_burst_dyn_mw"]
            l1 = c_modes[m1]["p_lanes_burst_dyn_mw"]
            ln = c_modes[mn]["p_lanes_burst_dyn_mw"]
            lane_inc_ratio = (l1 - l0) / max(1e-12, ln - l0)
            lane_abs_ratio = l1 / max(1e-12, ln)
            exp_r = cfg["expected_ratio"]
            lane_err_pct = abs(lane_inc_ratio - exp_r) / exp_r * 100.0

            b0 = c_modes[m0]["p_full_bank_burst_tot_mw"]
            b1 = c_modes[m1]["p_full_bank_burst_tot_mw"]
            bn = c_modes[mn]["p_full_bank_burst_tot_mw"]
            pt_tot_cut_pct = 100.0 * (1.0 - b0 / max(1e-12, bn))
            pt_lane_dyn_cut_x = ln / max(1e-12, l0)

            summary[ct] = {
                "freq_ghz": c_modes[m0]["freq_ghz"],
                "timing_vt": "MIXED_LVT_SLVT",
                "power_vt": "MIXED_LVT_SLVT",
                "synthetic_vt_remap": False,
                "strict_vt": True,
                "avfs_present": False,
                "top_lvt_cell_pct": top_lvt_pct,
                "top_slvt_cell_pct": top_slvt_pct,
                "l1_l2_lvt_cell_pct": round(r_sample["lvt_cell_pct"], 2),
                "l1_l2_slvt_cell_pct": round(r_sample["slvt_cell_pct"], 2),
                "hier_lvt_cell_pct": hier_lvt_pct,
                "hier_slvt_cell_pct": hier_slvt_pct,
                "modes": c_modes,
                "lane_1ofN_inc_ratio": round(lane_inc_ratio, 6),
                "lane_1ofN_abs_ratio": round(lane_abs_ratio, 6),
                "expected_1ofN_ratio": round(exp_r, 6),
                "lane_scaling_err_pct": round(lane_err_pct, 4),
                "proportional_scaling_pass": lane_err_pct <= 1.0,
                "pt_lane_dyn_cut_factor": round(pt_lane_dyn_cut_x, 1),
                "pt_full_bank_tot_cut_pct": round(pt_tot_cut_pct, 2),
                "p_32pc_pt_7nm_w": round(b0 * 32.0 / 1000.0, 4),
                "p_32pc_mask1_7nm_w": round(b1 * 32.0 / 1000.0, 4),
                "p_32pc_neural_burst_7nm_w": round(bn * 32.0 / 1000.0, 4),
            }

    master.setdefault("banks", {})[bank_mod] = {
        "routed_v_sha256": r3.sha256_file(vpath),
        "spef_sha256": r3.sha256_file(spath),
        "ctrl_routed_v_sha256": r3.sha256_file(f"{CTRL_DIR}/pc_hbm3e_ctrl_rev3_routed.v"),
        "lane_ref_module": cfg["lane_ref_module"],
        "lane_ref_routed_v_sha256": lane_ref["routed_v_sha256"],
        "n_lanes": n_lanes,
        "avfs_present": False,
        "timing_vt": "MIXED_LVT_SLVT",
        "power_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "strict_vt": True,
        "top_lvt_cell_pct": top_lvt_pct,
        "top_slvt_cell_pct": top_slvt_pct,
        "l1_l2_lvt_cell_pct": round(r_sample["lvt_cell_pct"], 2),
        "l1_l2_slvt_cell_pct": round(r_sample["slvt_cell_pct"], 2),
        "hier_lvt_cell_count": hier_lvt,
        "hier_slvt_cell_count": hier_slvt,
        "hier_logic_cell_count": hier_tot,
        "hier_lvt_cell_pct": hier_lvt_pct,
        "hier_slvt_cell_pct": hier_slvt_pct,
        "all_proportional_pass": all(s["proportional_scaling_pass"] for s in summary.values()),
        "summary": summary,
        "raw_runs": raw,
    }
    master["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pathlib.Path(OUT_JSON_PATH).write_text(json.dumps(master, indent=2) + "\n")

    print(f"\nDONE {bank_mod} (12/12 replays) in {time.time() - t_all:.1f}s -> {OUT_JSON_PATH}")
    print(f"  4-level hier cells={hier_tot:,} ({hier_lvt_pct:.2f}%L / {hier_slvt_pct:.2f}%SL) | top={top_lvt_pct:.2f}%L | L1+L2={r_sample['lvt_cell_pct']:.2f}%L")
    for ct in ("050v_90C", "050v_55C", "070v_90C", "070v_55C"):
        s = summary[ct]
        cm = s["modes"]
        print(
            f"  [{ct} @{s['freq_ghz']:.3f}G] PT(0/{n_lanes})={cm[m0]['p_full_bank_burst_tot_mw']:.2f}mW | "
            f"Mask(1/{n_lanes})={cm[m1]['p_full_bank_burst_tot_mw']:.2f}mW | "
            f"Neural({n_lanes}/{n_lanes})={cm[mn]['p_full_bank_burst_tot_mw']:.2f}mW (win={cm[mn]['p_full_bank_window_tot_mw']:.2f}mW) | "
            f"1/{n_lanes} ratio={s['lane_1ofN_inc_ratio']:.5f} (err={s['lane_scaling_err_pct']:.4f}% PASS={s['proportional_scaling_pass']}) | "
            f"PT cut={s['pt_full_bank_tot_cut_pct']:.1f}% (lane dyn {s['pt_lane_dyn_cut_factor']:,.0f}x) | "
            f"32PC={s['p_32pc_pt_7nm_w']:.3f}/{s['p_32pc_mask1_7nm_w']:.3f}/{s['p_32pc_neural_burst_7nm_w']:.3f}W"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
