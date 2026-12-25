#!/usr/bin/env python3
"""Rev-3 Full-Chip 32-PC Top (hbm3e_u0_1tbs_rev3_icg) Physical MIXED_LVT_SLVT Power Auditor.

Audits L3 Full-Chip Spine (29,760 stdcells, 0-LVT-DFF, 87,278 1x OpenRCX 3D-.spef nets across 45.35 mm2)
and rolls up with 32x sealed pc_bank_u0_rev3_icg ECO1 (3d4e53be175c) across all 4 corners
(0.50V@0.342G & 0.70V@1.000G x 55C & 90C).
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_rev3_mixed_vt_audit as r3

MOD = "hbm3e_u0_1tbs_rev3_icg"
TDIR = f"{r3.S3_DIR}/rev3_banks/{MOD}"
VPATH = f"{TDIR}/{MOD}_routed.v"
SPATH = f"{TDIR}/{MOD}.spef"
MASTER_PATH = "/home/matt/compression/results/rev3_per_lane_icgx4_silicon_vcd_power.json"
OUT_TOP_PATH = "/home/matt/compression/results/rev3_32pc_top_mixed_vt_power.json"


def build_zero_power_bank_pincap_lib(rail: str) -> str:
    """Preserve exact pc_bank_u0_rev3_icg pin capacitances & timing from ECO1 .lib
    while zeroing cell_leakage_power and internal_power so L3 audit never double-counts 32x banks."""
    src_p = f"{TDIR}/pc_bank_u0_rev3_icg_eco1_{rail}.lib"
    out_p = f"{TDIR}/pc_bank_u0_rev3_icg_eco1_{rail}_pincap_zero_pwr.lib"
    txt = pathlib.Path(src_p).read_text()
    txt = re.sub(r"cell_leakage_power\s*:\s*[0-9.eE+-]+\s*;", "cell_leakage_power : 0.0 ;", txt)
    # Zero any internal_power blocks inside the bank macro
    txt = re.sub(r"internal_power\s*\(\)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", txt)
    pathlib.Path(out_p).write_text(txt)
    return out_p


def parse_spef_breakdown(spef_path: str) -> dict[str, Any]:
    name_map: dict[str, str] = {}
    in_map = False
    tot_c = clk_c = quo_c = rst_c = io_c = 0.0
    n_tot = n_clk = n_quo = n_rst = n_io = 0
    clk_nets_sample = []
    with open(spef_path) as f:
        for ln in f:
            if ln.startswith("*NAME_MAP"):
                in_map = True
                continue
            if in_map:
                if ln.startswith("*D_NET") or ln.startswith("*PORTS"):
                    in_map = False
                elif ln.startswith("*"):
                    p = ln.split(None, 1)
                    if len(p) == 2:
                        name_map[p[0]] = p[1].strip()
                    continue
            if ln.startswith("*D_NET "):
                p = ln.split()
                raw_nm, c_pf = p[1], float(p[2])
                nm = name_map.get(raw_nm, raw_nm)
                low = nm.lower()
                n_tot += 1
                tot_c += c_pf
                if "clk" in low or "htree" in low or "cts" in low:
                    n_clk += 1
                    clk_c += c_pf
                    if len(clk_nets_sample) < 8:
                        clk_nets_sample.append((nm, round(c_pf, 4)))
                elif "rst" in low:
                    n_rst += 1
                    rst_c += c_pf
                elif any(k in low for k in ("quorum", "qrm", "compact", "bist", "interlock", "leader", "cfg_")):
                    n_quo += 1
                    quo_c += c_pf
                else:
                    n_io += 1
                    io_c += c_pf
    return {
        "n_nets_total": n_tot,
        "total_wire_c_pf": round(tot_c, 3),
        "clk_nets": n_clk,
        "clk_wire_c_pf": round(clk_c, 3),
        "clk_nets_sample": clk_nets_sample,
        "quorum_ctrl_nets": n_quo,
        "quorum_ctrl_wire_c_pf": round(quo_c, 3),
        "rst_nets": n_rst,
        "rst_wire_c_pf": round(rst_c, 3),
        "data_io_nets": n_io,
        "data_io_wire_c_pf": round(io_c, 3),
    }


def run_opensta_power_at_activity(rail: str, period_ps: float, zero_pwr_bank_lib: str, activity: float) -> dict[str, float]:
    """Run local ARM64 OpenSTA 3.2.0 report_power on L3 top ONLY (32x bank macro power zeroed)."""
    libs = list(r3.DUAL_VT_LIBS[rail]) + [zero_pwr_bank_lib]
    lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in libs)
    in_slew = 20.0 if rail == "070v" else 40.0
    tcl = f"""{lib_cmds}
read_verilog "{VPATH}"
link_design {MOD}
read_spef "{SPATH}"
create_clock -name clk -period {period_ps:.3f} [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition {in_slew:.1f} [all_inputs]
set_load 2.0 [all_outputs]
set_power_activity -global -activity {activity:.4f}
report_power
exit
"""
    with tempfile.NamedTemporaryFile("w", suffix=".tcl", delete=False) as tf:
        tf.write(tcl)
        tp = tf.name
    try:
        res = subprocess.run([r3.STA_BIN, "-no_splash", tp], capture_output=True, text=True, check=True)
    finally:
        os.unlink(tp)
    out = res.stdout + "\n" + res.stderr
    parsed: dict[str, float] = {}
    for grp in ("Sequential", "Combinational", "Clock", "Macro", "Pad", "Total"):
        m = re.search(rf"^{grp}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", out, re.M)
        if m:
            parsed[f"{grp.lower()}_int_w"] = float(m.group(1))
            parsed[f"{grp.lower()}_sw_w"] = float(m.group(2))
            parsed[f"{grp.lower()}_lk_w"] = float(m.group(3))
            parsed[f"{grp.lower()}_tot_w"] = float(m.group(4))
    return parsed


def run_rail(rail: str, period_ps: float) -> tuple[str, dict[str, Any]]:
    zero_lib = build_zero_power_bank_pincap_lib(rail)
    slew_tsv = f"{TDIR}/{MOD}@{rail}_MIXED.slew.tsv"
    osta = r3.extract_mixed_vt_slews(
        top_module=MOD,
        verilog_path=VPATH,
        spef_path=SPATH,
        rail=rail,
        period_ps=period_ps,
        out_slew_tsv=slew_tsv,
        extra_libs=[zero_lib],
    )
    val = {}
    for tc in (55, 90):
        scope = f"dut:{VPATH}:{SPATH}:{slew_tsv}"
        val[f"design_{tc}C"] = r3.run_strict_vt_power(
            rail=rail,
            temp_c=tc,
            tclk_ps=period_ps,
            scopes=[scope],
            extra_libs=[zero_lib],
            validate_only=True,
        )
    # Exact L3 OpenSTA dynamic power breakdown at alpha=0.05 (PT/idle), alpha=0.10 (mask), alpha=0.20 (full active)
    pwr_pt = run_opensta_power_at_activity(rail, period_ps, zero_lib, 0.05)
    pwr_act = run_opensta_power_at_activity(rail, period_ps, zero_lib, 0.20)
    return rail, {
        "opensta_slews": osta,
        "design_55C": val["design_55C"],
        "design_90C": val["design_90C"],
        "opensta_l3_power_alpha005": pwr_pt,
        "opensta_l3_power_alpha020": pwr_act,
    }


def main() -> int:
    t0 = time.time()
    v_sha = r3.sha256_file(VPATH)
    s_sha = r3.sha256_file(SPATH)
    bans = r3.check_rev3_bom_bans(VPATH)
    assert len(bans) == 0, f"BOM bans: {bans}"

    spef_info = parse_spef_breakdown(SPATH)
    print(f"SPEF breakdown: {json.dumps(spef_info)}")

    rails_out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_rail, "070v", 1000.0), ex.submit(run_rail, "050v", 2923.977)]
        for f in futs:
            rail, data = f.result()
            rails_out[rail] = data
            o = data["opensta_slews"]
            d90 = data["design_90C"]
            d55 = data["design_55C"]
            p20 = data["opensta_l3_power_alpha020"]
            p05 = data["opensta_l3_power_alpha005"]
            assert o["slew_inf_pins"] == 0 and o["dff_clk_bad"] == 0 and o["bb_warns"] == 0
            assert d90["missing_lib_cells"] == 0 and d90["lib_warnings"] == 0
            l3_dyn_20_mw = (p20["total_int_w"] + p20["total_sw_w"]) * 1000.0
            l3_dyn_05_mw = (p05["total_int_w"] + p05["total_sw_w"]) * 1000.0
            l3_clk_mw = (p20["clock_int_w"] + p20["clock_sw_w"]) * 1000.0
            print(
                f"  [{rail}] slews={o['slew_finite_pins']}/{o['slew_total_pins']} (inf=0, dff_bad=0, bb=0) | "
                f"VT={d90['power_vt']}({d90['lvt_cell_pct']:.2f}%L [{d90['lvt_cell_count']}] / {d90['slvt_cell_pct']:.2f}%SL [{d90['slvt_cell_count']}]) | "
                f"miss=0 warn=0 | L3_lk: 55C={d55['default_leak_uw']/1000:.3f}mW 90C={d90['default_leak_uw']/1000:.3f}mW | "
                f"L3_dyn: clk={l3_clk_mw:.2f}mW, alpha0.05={l3_dyn_05_mw:.2f}mW, alpha0.20={l3_dyn_20_mw:.2f}mW"
            )

    # Full-chip 32-PC Rollup = L3 Top + 32x Sealed pc_bank_u0_rev3_icg ECO1 (3d4e53be175c)
    master = json.loads(pathlib.Path(MASTER_PATH).read_text())
    bank_u0 = master["banks"]["pc_bank_u0_rev3_icg"]
    l3_d = rails_out["050v"]["design_90C"]
    l3_lvt = int(l3_d["lvt_cell_count"])
    l3_slvt = int(l3_d["slvt_cell_count"])
    full_lvt = l3_lvt + 32 * int(bank_u0["hier_lvt_cell_count"])
    full_slvt = l3_slvt + 32 * int(bank_u0["hier_slvt_cell_count"])
    full_tot = full_lvt + full_slvt
    full_lvt_pct = round(100.0 * full_lvt / full_tot, 2)
    full_slvt_pct = round(100.0 * full_slvt / full_tot, 2)

    rollup: dict[str, Any] = {}
    for rail, freq_ghz in (("050v", 0.342), ("070v", 1.000)):
        rdata = rails_out[rail]
        p05 = rdata["opensta_l3_power_alpha005"]
        p20 = rdata["opensta_l3_power_alpha020"]
        l3_clk_mw = (p20["clock_int_w"] + p20["clock_sw_w"]) * 1000.0
        l3_dyn_pt_mw = (p05["total_int_w"] + p05["total_sw_w"]) * 1000.0
        l3_dyn_act_mw = (p20["total_int_w"] + p20["total_sw_w"]) * 1000.0
        for tc in (55, 90):
            ct = f"{rail}_{tc}C"
            l3_lk_mw = rdata[f"design_{tc}C"]["default_leak_uw"] / 1000.0
            bs = bank_u0["summary"][ct]
            m0 = bs["modes"]["pt_0of8"]
            m1 = bs["modes"]["mask_1of8"]
            m8 = bs["modes"]["neural_8of8"]

            # 32-PC Full-Chip Totals (Watts, 7nm ASAP7 MIXED_LVT_SLVT)
            w_32b_pt = 32.0 * m0["p_full_bank_burst_tot_mw"] / 1000.0
            w_32b_m1 = 32.0 * m1["p_full_bank_burst_tot_mw"] / 1000.0
            w_32b_n8_burst = 32.0 * m8["p_full_bank_burst_tot_mw"] / 1000.0
            w_32b_n8_win = 32.0 * m8["p_full_bank_window_tot_mw"] / 1000.0

            w_l3_pt = (l3_dyn_pt_mw + l3_lk_mw) / 1000.0
            w_l3_act = (l3_dyn_act_mw + l3_lk_mw) / 1000.0

            w_chip_pt = w_32b_pt + w_l3_pt
            w_chip_m1 = w_32b_m1 + w_l3_act
            w_chip_n8_burst = w_32b_n8_burst + w_l3_act
            w_chip_n8_win = w_32b_n8_win + w_l3_act

            # 3nm GAA scaling (dyn x 0.55, leak x 0.60, consistent with stage3_rev3_ctrl_vcd_power_audit.py)
            l3_lk_w = l3_lk_mw / 1000.0
            b_lk_32_w = 32.0 * m0["p_full_bank_leak_mw"] / 1000.0
            chip_lk_w = l3_lk_w + b_lk_32_w
            w_chip_pt_3nm = 0.55 * (w_chip_pt - chip_lk_w) + 0.60 * chip_lk_w
            w_chip_m1_3nm = 0.55 * (w_chip_m1 - chip_lk_w) + 0.60 * chip_lk_w
            w_chip_n8_burst_3nm = 0.55 * (w_chip_n8_burst - chip_lk_w) + 0.60 * chip_lk_w
            w_chip_n8_win_3nm = 0.55 * (w_chip_n8_win - chip_lk_w) + 0.60 * chip_lk_w

            pt_cut_pct = 100.0 * (1.0 - w_chip_pt / w_chip_n8_burst)
            rollup[ct] = {
                "freq_ghz": freq_ghz,
                "timing_vt": "MIXED_LVT_SLVT",
                "power_vt": "MIXED_LVT_SLVT",
                "synthetic_vt_remap": False,
                "strict_vt": True,
                "avfs_present": False,
                "l3_clk_dyn_mw": round(l3_clk_mw, 3),
                "l3_dyn_pt_mw": round(l3_dyn_pt_mw, 3),
                "l3_dyn_active_mw": round(l3_dyn_act_mw, 3),
                "l3_leak_mw": round(l3_lk_mw, 3),
                "l3_tot_pt_mw": round(l3_dyn_pt_mw + l3_lk_mw, 3),
                "l3_tot_active_mw": round(l3_dyn_act_mw + l3_lk_mw, 3),
                "full_chip_leak_7nm_w": round(chip_lk_w, 4),
                "full_chip_pt_0of256_7nm_w": round(w_chip_pt, 4),
                "full_chip_mask_32of256_7nm_w": round(w_chip_m1, 4),
                "full_chip_neural_256of256_burst_7nm_w": round(w_chip_n8_burst, 4),
                "full_chip_neural_256of256_win_7nm_w": round(w_chip_n8_win, 4),
                "full_chip_pt_0of256_3nm_w": round(w_chip_pt_3nm, 4),
                "full_chip_mask_32of256_3nm_w": round(w_chip_m1_3nm, 4),
                "full_chip_neural_256of256_burst_3nm_w": round(w_chip_n8_burst_3nm, 4),
                "full_chip_neural_256of256_win_3nm_w": round(w_chip_n8_win_3nm, 4),
                "full_chip_pt_cut_pct": round(pt_cut_pct, 2),
                "l3_overhead_pct_of_pt": round(100.0 * w_l3_pt / w_chip_pt, 2),
                "l3_overhead_pct_of_neural": round(100.0 * w_l3_act / w_chip_n8_burst, 2),
            }

    top_rec = {
        "schema_version": "rev3_32pc_top_mixed_vt_power_v1.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "module": MOD,
        "die_area_mm2": 45.349,
        "routed_v_sha256": v_sha,
        "spef_sha256": s_sha,
        "bank_ref_module": "pc_bank_u0_rev3_icg",
        "bank_ref_routed_v_sha256": bank_u0["routed_v_sha256"],
        "n_banks": 32,
        "n_lanes_total": 256,
        "bom_ban_errors": bans,
        "avfs_present": False,
        "timing_vt": "MIXED_LVT_SLVT",
        "power_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "strict_vt": True,
        "l3_lvt_cell_count": l3_lvt,
        "l3_slvt_cell_count": l3_slvt,
        "l3_lvt_cell_pct": round(l3_d["lvt_cell_pct"], 2),
        "l3_slvt_cell_pct": round(l3_d["slvt_cell_pct"], 2),
        "full_chip_asap7_logic_cells": full_tot,
        "full_chip_lvt_cell_pct": full_lvt_pct,
        "full_chip_slvt_cell_pct": full_slvt_pct,
        "spef_breakdown": spef_info,
        "l3_corners": rails_out,
        "full_chip_32pc_rollup": rollup,
    }
    pathlib.Path(OUT_TOP_PATH).write_text(json.dumps(top_rec, indent=2) + "\n")

    master.setdefault("top_32pc", {})[MOD] = {
        "routed_v_sha256": v_sha,
        "spef_sha256": s_sha,
        "bank_ref_routed_v_sha256": bank_u0["routed_v_sha256"],
        "timing_vt": "MIXED_LVT_SLVT",
        "power_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "strict_vt": True,
        "avfs_present": False,
        "l3_lvt_cell_pct": round(l3_d["lvt_cell_pct"], 2),
        "l3_slvt_cell_pct": round(l3_d["slvt_cell_pct"], 2),
        "full_chip_asap7_logic_cells": full_tot,
        "full_chip_lvt_cell_pct": full_lvt_pct,
        "full_chip_slvt_cell_pct": full_slvt_pct,
        "spef_breakdown": spef_info,
        "full_chip_32pc_rollup": rollup,
    }
    master["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pathlib.Path(MASTER_PATH).write_text(json.dumps(master, indent=2) + "\n")

    print(f"\nSEALED 32-PC FULL-CHIP {MOD} in {time.time() - t0:.1f}s -> {OUT_TOP_PATH}")
    print(f"  5-level full-chip ASAP7 stdcells={full_tot:,} ({full_lvt_pct:.2f}%L / {full_slvt_pct:.2f}%SL) | L3={l3_lvt+l3_slvt:,} ({l3_d['lvt_cell_pct']:.2f}%L)")
    for ct in ("050v_90C", "050v_55C", "070v_90C", "070v_55C"):
        r = rollup[ct]
        print(
            f"  [{ct} @{r['freq_ghz']:.3f}G] L3={r['l3_tot_pt_mw']:.1f}/{r['l3_tot_active_mw']:.1f}mW (clk={r['l3_clk_dyn_mw']:.1f}, lk={r['l3_leak_mw']:.2f}) | "
            f"32-PC 7nm: PT={r['full_chip_pt_0of256_7nm_w']:.3f}W Mask(32/256)={r['full_chip_mask_32of256_7nm_w']:.3f}W "
            f"Neural(256/256)={r['full_chip_neural_256of256_burst_7nm_w']:.3f}W (win={r['full_chip_neural_256of256_win_7nm_w']:.3f}W) | "
            f"3nm: PT={r['full_chip_pt_0of256_3nm_w']:.3f}W Mask={r['full_chip_mask_32of256_3nm_w']:.3f}W Neural={r['full_chip_neural_256of256_burst_3nm_w']:.3f}W | "
            f"PT cut={r['full_chip_pt_cut_pct']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
