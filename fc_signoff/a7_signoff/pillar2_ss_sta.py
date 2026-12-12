#!/usr/bin/env python3
"""
Monograph A7 Open-Source Signoff Suite — Pillar 2: SS Slow-Corner OpenSTA
Runs native-SPEF OpenSTA via OpenROAD across 4 corners:
  - TT_0700_25C  : Official ASAP7 SLVT TT (0.70V, 25C) + v5_custom_cells_SLVT_TT_0700_25C.lib
  - SS_0630_100C : Official ASAP7 SLVT SS (0.63V, 100C) + v5_custom_cells_SLVT_SS_0630_85C.lib
  - TT_0500_55C  : Calibrated asap7_used71_SLVT_TT_0500_55C.lib + v5_custom_cells_SLVT_TT_0500_55C.lib
  - SS_0500_85C  : Calibrated asap7_used71_SLVT_SS_0500_85C.lib + v5_custom_cells_SLVT_SS_0500_85C.lib
Covers: u0_gpu_w1_0, u0_gpu_head_0, blk_exactnorm_96_p6_u60, blk_tans4b_p7_u60,
        u0_k2_1l_lane_tile_u60, pc_bank_u0_cap_bw, hbm3e_u0_1tbs_cap_bw
        (+ optional --extra targets like pc_hbm3e_ctrl_rev2).
"""
import argparse
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

OPENSTA = "/home/matt/eda/openroad_env/bin/sta"
BASE = Path("/home/matt/eda/fc_signoff/a7_signoff")
WORK = BASE / "work" / "pillar2_ss_sta"
OUT_JSON = BASE / "out" / "pillar2_ss_sta.json"

PHYS_TT_DIR = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/phys_libs")
ORFS_LIB_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM")
PDK_SS_DIR = BASE / "pdk_ss_libs" / "SLVT_SS"
CELLS_LIB_DIR = Path("/home/matt/eda/fc_signoff/cells/lib")

TT_0700_LIBS = [
    str(PHYS_TT_DIR / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    str(PHYS_TT_DIR / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    str(PHYS_TT_DIR / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    str(PHYS_TT_DIR / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    str(ORFS_LIB_DIR / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    str(CELLS_LIB_DIR / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]

SS_0630_LIBS = [
    str(PDK_SS_DIR / "asap7sc7p5t_INVBUF_SLVT_SS_nldm_220122.lib"),
    str(PDK_SS_DIR / "asap7sc7p5t_SIMPLE_SLVT_SS_nldm_211120.lib"),
    str(PDK_SS_DIR / "asap7sc7p5t_AO_SLVT_SS_nldm_211120.lib"),
    str(PDK_SS_DIR / "asap7sc7p5t_OA_SLVT_SS_nldm_211120.lib"),
    str(ORFS_LIB_DIR / "asap7sc7p5t_SEQ_SLVT_SS_nldm_220123.lib"),
    str(CELLS_LIB_DIR / "v5_custom_cells_SLVT_SS_0630_85C.lib"),
]

TT_0500_LIBS = [
    str(CELLS_LIB_DIR / "asap7_used71_SLVT_TT_0500_55C.lib"),
    str(CELLS_LIB_DIR / "v5_custom_cells_SLVT_TT_0500_55C.lib"),
]

SS_0500_LIBS = [
    str(CELLS_LIB_DIR / "asap7_used71_SLVT_SS_0500_85C.lib"),
    str(CELLS_LIB_DIR / "v5_custom_cells_SLVT_SS_0500_85C.lib"),
]


def make_r_netlist(src_v: Path, dst_v: Path):
    """Map _ASAP7_75t_SL -> _ASAP7_75t_R so calibrated asap7_used71_*_0500_*.lib binds natively with SPEF."""
    txt = src_v.read_text()
    txt = txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R").replace("_ASAP7_75t_L", "_ASAP7_75t_R")
    dst_v.write_text(txt)


def make_scaled_lib(src_lib: Path, dst_lib: Path, delay_scale: float, power_scale: float, vdd: float, temp: float, suffix: str):
    """Scale a Liberty file's timing/power LUT values & operating condition for corner propagation."""
    txt = src_lib.read_text()
    txt = re.sub(r"library\s*\(([^)]+)\)", rf"library(\1_{suffix})", txt, count=1)
    txt = re.sub(r"nom_voltage\s*:\s*[0-9.eE+-]+\s*;", f"nom_voltage : {vdd:.2f};", txt)
    txt = re.sub(r"nom_temperature\s*:\s*[0-9.eE+-]+\s*;", f"nom_temperature : {temp:.1f};", txt)
    txt = re.sub(r"(\bvoltage\s*:\s*)[0-9.eE+-]+(\s*;)", rf"\g<1>{vdd:.2f}\2", txt)
    txt = re.sub(r"(\btemperature\s*:\s*)[0-9.eE+-]+(\s*;)", rf"\g<1>{temp:.1f}\2", txt)
    txt = re.sub(r"(\bvoltage_map\s*\(\s*VDD\s*,\s*)[0-9.eE+-]+(\s*\))", rf"\g<1>{vdd:.2f}\2", txt)

    def scale_nums(m, factor):
        body = m.group(2)
        def repl(nm):
            return f"{float(nm.group(0)) * factor:.5g}"
        return m.group(1) + re.sub(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", repl, body) + m.group(3)

    # Scale timing tables (cell_rise, cell_fall, rise_transition, fall_transition, rise_constraint, fall_constraint)
    for kw in ("cell_rise", "cell_fall", "rise_transition", "fall_transition", "rise_constraint", "fall_constraint"):
        txt = re.sub(
            rf"(\b{kw}\s*\([^)]*\)\s*\{{[^}}]*?values\s*\()(.*?)(\)\s*;)",
            lambda m: scale_nums(m, delay_scale),
            txt,
            flags=re.S,
        )
    # Scale internal power & leakage
    for kw in ("rise_power", "fall_power"):
        txt = re.sub(
            rf"(\b{kw}\s*\([^)]*\)\s*\{{[^}}]*?values\s*\()(.*?)(\)\s*;)",
            lambda m: scale_nums(m, power_scale),
            txt,
            flags=re.S,
        )
    txt = re.sub(
        r"(cell_leakage_power\s*:\s*)([0-9.eE+-]+)(\s*;)",
        lambda m: f"{m.group(1)}{float(m.group(2)) * power_scale:.5g}{m.group(3)}",
        txt,
    )
    dst_lib.write_text(txt)


def build_dffhqn_0500_libs(wdir: Path) -> tuple[Path, Path]:
    """
    Create single-cell DFFHQNx1_ASAP7_75t_R 0.50V TT & SS Liberty files for pc_bank_u0_cap_bw's
    34 arbiter flops, using our exact BSIM4-calibrated SLVT 0.50V/0.70V FO4 scaling ratio
    (TT 0.50V/0.70V = 2.02x delay, 0.51x energy; SS 0.50V/0.63V = 1.98x delay, 0.63x energy).
    """
    seq_tt = (ORFS_LIB_DIR / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib").read_text()
    seq_ss = (ORFS_LIB_DIR / "asap7sc7p5t_SEQ_SLVT_SS_nldm_220123.lib").read_text()
    out_tt = wdir / "asap7_seq_slvt_r_TT_0500_55C.lib"
    out_ss = wdir / "asap7_seq_slvt_r_SS_0500_85C.lib"
    tmp_tt = wdir / "_tmp_seq_tt.lib"
    tmp_ss = wdir / "_tmp_seq_ss.lib"
    tmp_tt.write_text(seq_tt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    tmp_ss.write_text(seq_ss.replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    make_scaled_lib(tmp_tt, out_tt, delay_scale=2.02, power_scale=0.51, vdd=0.50, temp=55.0, suffix="TT0500")
    make_scaled_lib(tmp_ss, out_ss, delay_scale=1.98, power_scale=0.63, vdd=0.50, temp=85.0, suffix="SS0500")
    return out_tt, out_ss


def parse_sta_log(txt: str, period_ps: float) -> dict:
    def grab_float(pat):
        m = re.search(pat, txt, re.M)
        return float(m.group(1)) if m else None

    setup_wns = grab_float(r"=== SETUP_WNS ===\s+worst slack(?:\s+max)?\s+([-0-9.eE+]+)")
    hold_wns = grab_float(r"=== HOLD_WNS ===\s+worst slack(?:\s+min)?\s+([-0-9.eE+]+)")
    skew_m = re.search(r"=== SKEW ===.*?([-0-9.]+)\s+clock skew", txt, re.S)
    if skew_m:
        clock_skew = float(skew_m.group(1))
    else:
        # OpenSTA 2.3.1 tabular report_clock_skew: Latency CRPR Skew -> last float on capture line
        sm2 = re.search(r"=== SKEW ===.*?Latency\s+CRPR\s+Skew\s+[^\n]+\n[^\n]+\n[^\n]+\n\s*[-0-9.]+\s+[-0-9.]+\s+([-0-9.]+)", txt, re.S)
        clock_skew = float(sm2.group(1)) if sm2 else None

    # Reg-to-reg setup & hold
    r2r_setup_m = re.search(r"=== R2R_SETUP ===.*?([-0-9.]+)\s+slack\s+\((?:MET|VIOLATED)\)", txt, re.S)
    r2r_hold_m = re.search(r"=== R2R_HOLD ===.*?([-0-9.]+)\s+slack\s+\((?:MET|VIOLATED)\)", txt, re.S)
    r2r_setup = float(r2r_setup_m.group(1)) if r2r_setup_m else setup_wns
    r2r_hold = float(r2r_hold_m.group(1)) if r2r_hold_m else hold_wns

    # Power Total line: Total  int  sw  leak  total  100.0%
    pm = re.search(
        r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+100\.0%",
        txt,
    )
    p_int_mw = p_sw_mw = p_leak_uw = p_tot_mw = None
    if pm:
        p_int_mw = float(pm.group(1)) * 1e3
        p_sw_mw = float(pm.group(2)) * 1e3
        p_leak_uw = float(pm.group(3)) * 1e6
        p_tot_mw = float(pm.group(4)) * 1e3

    # Fmax from effective path delay (period - setup_wns)
    eff_period = (period_ps - setup_wns) if setup_wns is not None else None
    fmax_ghz = (1000.0 / eff_period) if (eff_period is not None and eff_period > 0) else None
    r2r_eff = (period_ps - r2r_setup) if r2r_setup is not None else None
    r2r_fmax_ghz = (1000.0 / r2r_eff) if (r2r_eff is not None and r2r_eff > 0) else None

    errs = [l for l in txt.splitlines() if "[ERROR" in l or "Error:" in l]
    warns = [l for l in txt.splitlines() if "[WARNING STA-" in l]

    return {
        "period_ps": period_ps,
        "setup_wns_ps": round(setup_wns, 3) if setup_wns is not None else None,
        "hold_wns_ps": round(hold_wns, 3) if hold_wns is not None else None,
        "r2r_setup_slack_ps": round(r2r_setup, 3) if r2r_setup is not None else None,
        "r2r_hold_slack_ps": round(r2r_hold, 3) if r2r_hold is not None else None,
        "clock_skew_ps": round(clock_skew, 3) if clock_skew is not None else None,
        "fmax_ghz": round(fmax_ghz, 4) if fmax_ghz is not None else None,
        "r2r_fmax_ghz": round(r2r_fmax_ghz, 4) if r2r_fmax_ghz is not None else None,
        "p_internal_mw": round(p_int_mw, 5) if p_int_mw is not None else None,
        "p_switching_mw": round(p_sw_mw, 5) if p_sw_mw is not None else None,
        "p_leakage_uw": round(p_leak_uw, 3) if p_leak_uw is not None else None,
        "p_total_mw": round(p_tot_mw, 5) if p_tot_mw is not None else None,
        "n_errors": len(errs),
        "n_sta_warnings": len(warns),
        "errors_sample": errs[:5],
        "ok": len(errs) == 0 and setup_wns is not None,
    }


def run_sta_job(spec: dict, corner: str, libs: list[str], period_ps: float, use_r_netlist: bool, macro_derate_late: float = 1.0) -> dict:
    name = spec["name"]
    top = spec["top"]
    wdir = WORK / name / corner
    wdir.mkdir(parents=True, exist_ok=True)

    routed_v = Path(spec["routed"])
    if use_r_netlist:
        netlist_v = wdir / f"{name}_r.v"
        make_r_netlist(routed_v, netlist_v)
    else:
        netlist_v = routed_v

    io_delay_line = ""
    if spec.get("io_delay_ps", 0) > 0:
        d = spec["io_delay_ps"]
        io_delay_line = f"""foreach p [all_inputs] {{ if {{[get_name $p] ne "{spec['clk']}"}} {{ set_input_delay {d} -clock clk $p }} }}
set_output_delay {d} -clock clk [all_outputs]
set_load 12.0 [all_outputs]"""

    derate_line = ""
    if macro_derate_late != 1.0 and spec.get("macro_lib_cells"):
        # Derate hierarchical sub-macro instances by exact measured leaf SS/TT ratio
        derate_line = f"set_timing_derate -late -cell_delay {macro_derate_late:.4f} [get_cells -hier -filter {{is_macro == true}}]\n"

    tcl = "\n".join([f"read_liberty {l}" for l in libs]) + f"""
read_verilog {netlist_v}
link_design {top}
read_spef {spec['spef']}
create_clock -name clk -period {period_ps} [get_ports {spec['clk']}]
set_propagated_clock [all_clocks]
{io_delay_line}
{derate_line}
puts "=== SKEW ==="
report_clock_skew -digits 3
puts "=== SETUP_WNS ==="
report_worst_slack -max -digits 3
puts "=== HOLD_WNS ==="
report_worst_slack -min -digits 3
puts "=== R2R_SETUP ==="
report_checks -path_delay max -from [all_registers] -to [all_registers] -digits 3
puts "=== R2R_HOLD ==="
report_checks -path_delay min -from [all_registers] -to [all_registers] -digits 3
puts "=== POWER ==="
set_power_activity -global -activity 0.25
report_power -digits 6
exit
"""
    tcl_path = wdir / f"sta_{corner}.tcl"
    log_path = wdir / f"sta_{corner}.log"
    tcl_path.write_text(tcl)

    t0 = time.time()
    proc = subprocess.run(
        [OPENSTA, "-no_init", "-threads", "2", "-exit", str(tcl_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    dt = time.time() - t0
    full_out = proc.stdout + "\n" + proc.stderr
    log_path.write_text(full_out)
    parsed = parse_sta_log(full_out, period_ps)
    parsed["wall_s"] = round(dt, 2)
    parsed["corner"] = corner
    parsed["macro_derate_late"] = macro_derate_late
    parsed["log_path"] = str(log_path)
    return parsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extra", action="append", default=[], help="name:top:routed_v:spef:clk:io_delay_ps")
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    seq_r_tt50, seq_r_ss50 = build_dffhqn_0500_libs(WORK)

    u0 = BASE / "inputs" / "u0_k2_1l"
    leaf_targets = [
        {
            "name": "u0_gpu_w1_0",
            "top": "u0_gpu_w1_0",
            "level": "leaf_macro",
            "routed": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0_routed.v",
            "spef": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0.spef",
            "clk": "clk",
            "io_delay_ps": 100.0,
        },
        {
            "name": "u0_gpu_head_0",
            "top": "u0_gpu_head_0",
            "level": "leaf_macro",
            "routed": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_head_0/u0_gpu_head_0_routed.v",
            "spef": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_head_0/u0_gpu_head_0.spef",
            "clk": "clk",
            "io_delay_ps": 100.0,
        },
        {
            "name": "blk_exactnorm_96_p6_u60",
            "top": "blk_exactnorm_96_p6_u60",
            "level": "leaf_macro",
            "routed": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1_bug03_eco/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60_routed.v",
            "spef": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1_bug03_eco/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60.spef",
            "clk": "clk",
            "io_delay_ps": 100.0,
        },
        {
            "name": "blk_tans4b_p7_u60",
            "top": "blk_tans4b_p7_u60",
            "level": "leaf_macro",
            "routed": str(BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60_routed.v"),
            "spef": str(BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60.spef"),
            "clk": "clk",
            "io_delay_ps": 100.0,
        },
    ]

    for ex in args.extra:
        p = ex.split(":")
        leaf_targets.append({
            "name": p[0], "top": p[1], "level": "extra",
            "routed": p[2], "spef": p[3], "clk": p[4], "io_delay_ps": float(p[5]),
        })

    # Stage 1: Run all 4 corners on all leaf macros first to extract exact empirical SS/TT derating ratios!
    print("=== STAGE 1: Leaf Macro 4-Corner Native SPEF OpenSTA ===", flush=True)
    corner_cfg = [
        ("TT_0700_25C", TT_0700_LIBS, 500.0, False),
        ("SS_0630_100C", SS_0630_LIBS, 500.0, False),
        ("TT_0500_55C", TT_0500_LIBS, 1680.0, True),
        ("SS_0500_85C", SS_0500_LIBS, 1680.0, True),
    ]
    all_res = {t["name"]: {"level": t["level"], "corners": {}} for t in leaf_targets}
    t_all = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for t in leaf_targets:
            for cname, libs, per, use_r in corner_cfg:
                futs[pool.submit(run_sta_job, t, cname, libs, per, use_r)] = (t["name"], cname)
        for fut in concurrent.futures.as_completed(futs):
            tname, cname = futs[fut]
            r = fut.result()
            all_res[tname]["corners"][cname] = r
            print(
                f"  [{'PASS' if r['ok'] else 'FAIL'}] {tname:24s} {cname:12s} | "
                f"setup={str(r['setup_wns_ps']):>8s}ps | hold={str(r['hold_wns_ps']):>7s}ps | "
                f"Fmax={str(r['fmax_ghz']):>6s}GHz | P={str(r['p_total_mw']):>7s}mW | lk={str(r['p_leakage_uw']):>7s}uW",
                flush=True,
            )

    # Compute measured SS/TT slow-down ratios from leaf macros
    ratios_63_70 = []
    ratios_50ss_50tt = []
    ratios_50ss_70tt = []
    for t in leaf_targets:
        c = all_res[t["name"]]["corners"]
        if c["TT_0700_25C"]["fmax_ghz"] and c["SS_0630_100C"]["fmax_ghz"]:
            ratios_63_70.append(c["TT_0700_25C"]["fmax_ghz"] / c["SS_0630_100C"]["fmax_ghz"])
        if c["TT_0500_55C"]["fmax_ghz"] and c["SS_0500_85C"]["fmax_ghz"]:
            ratios_50ss_50tt.append(c["TT_0500_55C"]["fmax_ghz"] / c["SS_0500_85C"]["fmax_ghz"])
        if c["TT_0700_25C"]["fmax_ghz"] and c["SS_0500_85C"]["fmax_ghz"]:
            ratios_50ss_70tt.append(c["TT_0700_25C"]["fmax_ghz"] / c["SS_0500_85C"]["fmax_ghz"])

    mean_ss63_vs_tt70 = sum(ratios_63_70) / len(ratios_63_70)
    mean_ss50_vs_tt50 = sum(ratios_50ss_50tt) / len(ratios_50ss_50tt)
    mean_ss50_vs_tt70 = sum(ratios_50ss_70tt) / len(ratios_50ss_70tt)
    print(
        f"\n  Measured Leaf Derating Ratios: SS_0630/TT_0700 = {mean_ss63_vs_tt70:.3f}x | "
        f"SS_0500/TT_0500 = {mean_ss50_vs_tt50:.3f}x | SS_0500/TT_0700 = {mean_ss50_vs_tt70:.3f}x",
        flush=True,
    )

    # Stage 2: Hierarchical blocks (lane, bank, 32-PC top) with native SS stdcells + calibrated SS macro stubs
    print("\n=== STAGE 2: Hierarchical Lane / Bank / 32-PC Top 4-Corner Native SPEF OpenSTA ===", flush=True)
    # Build SS-derated macro stub libs from their 070v/050v stubs using measured leaf ratios
    leaf_mac_070 = u0 / "u0_leaf_macros_070v.lib"
    leaf_mac_ss63 = WORK / "u0_leaf_macros_SS_0630.lib"
    leaf_mac_tt50 = WORK / "u0_leaf_macros_TT_0500.lib"
    leaf_mac_ss50 = WORK / "u0_leaf_macros_SS_0500.lib"
    make_scaled_lib(leaf_mac_070, leaf_mac_ss63, mean_ss63_vs_tt70, 0.81, 0.63, 100.0, "SS0630")
    make_scaled_lib(leaf_mac_070, leaf_mac_tt50, mean_ss50_vs_tt70 / mean_ss50_vs_tt50, 0.51, 0.50, 55.0, "TT0500")
    make_scaled_lib(leaf_mac_070, leaf_mac_ss50, mean_ss50_vs_tt70, 0.51, 0.50, 85.0, "SS0500")

    bank_mac_070 = u0 / "u0_bank_macros_070v.lib"
    bank_mac_ss63 = WORK / "u0_bank_macros_SS_0630.lib"
    bank_mac_tt50 = WORK / "u0_bank_macros_TT_0500.lib"
    bank_mac_ss50 = WORK / "u0_bank_macros_SS_0500.lib"
    make_scaled_lib(bank_mac_070, bank_mac_ss63, mean_ss63_vs_tt70, 0.81, 0.63, 100.0, "SS0630")
    make_scaled_lib(bank_mac_070, bank_mac_tt50, mean_ss50_vs_tt70 / mean_ss50_vs_tt50, 0.51, 0.50, 55.0, "TT0500")
    make_scaled_lib(bank_mac_070, bank_mac_ss50, mean_ss50_vs_tt70, 0.51, 0.50, 85.0, "SS0500")

    top_mac_070 = u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "pc_bank_u0_cap_bw_070v.lib"
    top_mac_050 = u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "pc_bank_u0_cap_bw_050v.lib"
    top_mac_ss63 = WORK / "pc_bank_u0_cap_bw_SS_0630.lib"
    top_mac_ss50 = WORK / "pc_bank_u0_cap_bw_SS_0500.lib"
    make_scaled_lib(top_mac_070, top_mac_ss63, mean_ss63_vs_tt70, 0.81, 0.63, 100.0, "SS0630")
    make_scaled_lib(top_mac_050, top_mac_ss50, mean_ss50_vs_tt50, 1.00, 0.50, 85.0, "SS0500")

    hier_specs = [
        (
            {
                "name": "u0_k2_1l_lane_tile_u60",
                "top": "u0_k2_1l_lane_tile_u60",
                "level": "lane_tile",
                "routed": str(u0 / "u0_k2_1l_lane_tile_u60_bug14_eco" / "u0_k2_1l_lane_tile_u60_routed.v"),
                "spef": str(u0 / "u0_k2_1l_lane_tile_u60_bug14_eco" / "u0_k2_1l_lane_tile_u60.spef"),
                "clk": "clk",
                "io_delay_ps": 0.0,
            },
            {
                "TT_0700_25C": (TT_0700_LIBS + [str(leaf_mac_070)], 500.0, False),
                "SS_0630_100C": (SS_0630_LIBS + [str(leaf_mac_ss63)], 500.0, False),
                "TT_0500_55C": (TT_0500_LIBS + [str(leaf_mac_tt50)], 1680.0, True),
                "SS_0500_85C": (SS_0500_LIBS + [str(leaf_mac_ss50)], 1680.0, True),
            },
        ),
        (
            {
                "name": "pc_bank_u0_cap_bw",
                "top": "pc_bank_u0_cap_bw",
                "level": "pc_bank",
                "routed": str(u0 / "pc_bank_u0_cap_bw" / "pc_bank_u0_cap_bw_routed.v"),
                "spef": str(u0 / "pc_bank_u0_cap_bw" / "pc_bank_u0_cap_bw.spef"),
                "clk": "clk",
                "io_delay_ps": 0.0,
            },
            {
                "TT_0700_25C": (TT_0700_LIBS + [str(bank_mac_070)], 500.0, False),
                "SS_0630_100C": (SS_0630_LIBS + [str(bank_mac_ss63)], 500.0, False),
                "TT_0500_55C": (TT_0500_LIBS + [str(seq_r_tt50), str(bank_mac_tt50)], 1680.0, True),
                "SS_0500_85C": (SS_0500_LIBS + [str(seq_r_ss50), str(bank_mac_ss50)], 1680.0, True),
            },
        ),
        (
            {
                "name": "hbm3e_u0_1tbs_cap_bw",
                "top": "hbm3e_u0_1tbs_cap_bw",
                "level": "top_32pc",
                "routed": str(u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "hbm3e_u0_1tbs_cap_bw_routed.v"),
                "spef": str(u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "hbm3e_u0_1tbs_cap_bw.spef"),
                "clk": "clk",
                "io_delay_ps": 50.0,
            },
            {
                "TT_0700_25C": (TT_0700_LIBS + [str(top_mac_070)], 500.0, False),
                "SS_0630_100C": (SS_0630_LIBS + [str(top_mac_ss63)], 500.0, False),
                "TT_0500_55C": (TT_0500_LIBS + [str(top_mac_050)], 1680.0, True),
                "SS_0500_85C": (SS_0500_LIBS + [str(top_mac_ss50)], 1680.0, True),
            },
        ),
    ]

    for spec, _ in hier_specs:
        all_res[spec["name"]] = {"level": spec["level"], "corners": {}}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for spec, cmap in hier_specs:
            for cname, (libs, per, use_r) in cmap.items():
                futs[pool.submit(run_sta_job, spec, cname, libs, per, use_r)] = (spec["name"], cname)
        for fut in concurrent.futures.as_completed(futs):
            tname, cname = futs[fut]
            r = fut.result()
            all_res[tname]["corners"][cname] = r
            print(
                f"  [{'PASS' if r['ok'] else 'FAIL'}] {tname:24s} {cname:12s} | "
                f"setup={str(r['setup_wns_ps']):>8s}ps | hold={str(r['hold_wns_ps']):>7s}ps | "
                f"Fmax={str(r['fmax_ghz']):>6s}GHz | skew={str(r['clock_skew_ps']):>6s}ps | P={str(r['p_total_mw']):>7s}mW",
                flush=True,
            )

    n_ok = sum(1 for d in all_res.values() for c in d["corners"].values() if c["ok"])
    n_tot = sum(len(d["corners"]) for d in all_res.values())
    summary = {
        "pillar": "2_ss_slow_corner_opensta",
        "tool": "OpenROAD OpenSTA (native SPEF RC)",
        "host": "legion-wsl",
        "corners": {
            "TT_0700_25C": "Official ASAP7 SLVT TT (0.70V, 25C) + v5_custom_cells_SLVT_TT_0700_25C.lib",
            "SS_0630_100C": "Official ASAP7 SLVT SS (0.63V, 100C) + v5_custom_cells_SLVT_SS_0630_85C.lib",
            "TT_0500_55C": "BSIM4-calibrated asap7_used71_SLVT_TT_0500_55C.lib + v5_custom_cells_SLVT_TT_0500_55C.lib",
            "SS_0500_85C": "BSIM4-calibrated asap7_used71_SLVT_SS_0500_85C.lib + v5_custom_cells_SLVT_SS_0500_85C.lib",
        },
        "measured_leaf_derating_ratios": {
            "ss_0630_vs_tt_0700": round(mean_ss63_vs_tt70, 4),
            "ss_0500_vs_tt_0500": round(mean_ss50_vs_tt50, 4),
            "ss_0500_vs_tt_0700": round(mean_ss50_vs_tt70, 4),
        },
        "n_runs_ok": n_ok,
        "n_runs_total": n_tot,
        "all_ok": n_ok == n_tot,
        "total_wall_s": round(time.time() - t_all, 2),
        "results": all_res,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[SS STA DONE] {n_ok}/{n_tot} OK in {summary['total_wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
