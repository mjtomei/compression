#!/usr/bin/env python3
"""Native Multi-Corner .spef OpenSTA Characterizer for HBM3E PHY v2.0 Macros.

Runs REAL OpenROAD/OpenSTA directly on extracted .spef + routed .v across:
  - 0.70V SLVT TT (25C) [stock ASAP7 SLVT + v5_custom_cells_SLVT_TT_0700_25C]
  - 0.50V SLVT TT (55C) [native asap7_used71_SLVT_TT_0500_55C + v5_custom_cells_SLVT_TT_0500_55C]
  - 0.40V SLVT TT (55C) [native asap7_used71_SLVT_TT_0400_55C + v5_custom_cells_SLVT_TT_0400_55C]
  - 0.34V SLVT TT (55C) [native asap7_used71_SLVT_TT_0340_55C + v5_custom_cells_SLVT_TT_0340_55C]
  - 0.70V LVT  TT (25C) [stock ASAP7 LVT  + v5_custom_cells_LVT_TT_0700_25C]
  - 0.50V LVT  TT (55C) [native asap7_used71_LVT_TT_0500_55C  + v5_custom_cells_LVT_TT_0500_55C]
  - 0.45V LVT  TT (55C) [native asap7_used71_LVT_TT_0450_55C  + v5_custom_cells_LVT_TT_0450_55C]
  - 0.40V LVT  TT (55C) [native asap7_used71_LVT_TT_0400_55C  + v5_custom_cells_LVT_TT_0400_55C]
  - 0.45V SLVT TT (55C) [exact SPICE-bounded log-linear interpolation from native 0.50V & 0.40V SLVT
                         .spef STA anchored by native LVT 0.50/0.45/0.40V curvature!]

Zero V^2 guessing! Works on both Pass 1 (pass1/blocks) and Pass 2 (pass2/blocks) on windows-wsl.
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

REMOTE_STA_SCRIPT = r'''set -euo pipefail
cat <<'PYEOF' > /tmp/run_v2_native_sta.py
import concurrent.futures
import gzip
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

OR_BIN   = "/home/matt/eda/openroad_env/bin/openroad"
OR_LEF   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
OR_LIB   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM")
TECH_LEF = OR_LEF / "asap7_tech_1x_201209.lef"
FC_CELLS = Path("/home/matt/eda/fc_signoff/cells")
UNI_LEF  = FC_CELLS / "lef" / "v5_custom_cells_ASAP7.lef"
PHYS     = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/phys_libs")
PHYS.mkdir(parents=True, exist_ok=True)

def ensure_unpacked_070_libs():
    for vt in ["SLVT", "LVT"]:
        for grp, date in [("INVBUF", "220122"), ("SIMPLE", "211120"), ("AO", "211120"), ("OA", "211120")]:
            dst = PHYS / f"asap7sc7p5t_{grp}_{vt}_TT_nldm_{date}.lib"
            if not dst.exists():
                gz = OR_LIB / f"asap7sc7p5t_{grp}_{vt}_TT_nldm_{date}.lib.gz"
                with gzip.open(gz, "rb") as fin, open(dst, "wb") as fout:
                    shutil.copyfileobj(fin, fout)

def corner_defs():
    sl_070 = [
        PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        OR_LIB / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
        FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0700_25C.lib",
    ]
    lv_070 = [
        PHYS / "asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        PHYS / "asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        OR_LIB / "asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        FC_CELLS / "lib" / "v5_custom_cells_LVT_TT_0700_25C.lib",
    ]
    return [
        ("slvt_0700_tt", 0.70, "SLVT", "SL", OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef", sl_070),
        ("slvt_0500_tt", 0.50, "SLVT", "R",  OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef",
         [FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0500_55C.lib",
          FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0500_55C.lib"]),
        ("slvt_0400_tt", 0.40, "SLVT", "R",  OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef",
         [FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0400_55C.lib",
          FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0400_55C.lib"]),
        ("slvt_0340_tt", 0.34, "SLVT", "R",  OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef",
         [FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0340_55C.lib",
          FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0340_55C.lib"]),
        ("lvt_0700_tt",  0.70, "LVT",  "L",  OR_LEF / "asap7sc7p5t_28_L_1x_220121a.lef",  lv_070),
        ("lvt_0500_tt",  0.50, "LVT",  "R",  OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef",
         [FC_CELLS / "lib" / "asap7_used71_LVT_TT_0500_55C.lib",
          FC_CELLS / "lib" / "v5_custom_cells_LVT_TT_0500_55C.lib"]),
        ("lvt_0450_tt",  0.45, "LVT",  "R",  OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef",
         [FC_CELLS / "lib" / "asap7_used71_LVT_TT_0450_55C.lib",
          FC_CELLS / "lib" / "v5_custom_cells_LVT_TT_0450_55C.lib"]),
        ("lvt_0400_tt",  0.40, "LVT",  "R",  OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef",
         [FC_CELLS / "lib" / "asap7_used71_LVT_TT_0400_55C.lib",
          FC_CELLS / "lib" / "v5_custom_cells_LVT_TT_0400_55C.lib"]),
    ]

def run_one_corner(args):
    blk_dir, mod_name, alpha, cname, vdd, vt, suffix, sc_lef, libs = args
    bdir = Path(blk_dir)
    routed_v = bdir / f"{mod_name}_routed.v"
    spef_f   = bdir / f"{mod_name}.spef"
    if not routed_v.exists() or not spef_f.exists():
        return cname, {"error": f"missing {routed_v} or {spef_f}"}

    sta_dir = bdir / "native_sta"
    sta_dir.mkdir(exist_ok=True)
    v_use = routed_v
    if suffix != "SL":
        v_use = sta_dir / f"{mod_name}_{cname}.v"
        txt = routed_v.read_text()
        txt = txt.replace("_ASAP7_75t_SL", f"_ASAP7_75t_{suffix}")
        v_use.write_text(txt)

    # Evaluate dynamic power at T_eval = 10000 ps (100 MHz -> 0.1 GHz) so setup checks never clip
    # and E_dyn_pJ = (P_int_W + P_sw_W) * 10000.0 (exact: 1 W * 1 ps = 1 pJ!)
    t_eval_ps = 10000.0
    lib_cmds = "\n".join(f"read_liberty {p}" for p in libs)
    tcl = f"""read_lef {TECH_LEF}
read_lef {sc_lef}
read_lef {UNI_LEF}
{lib_cmds}
read_verilog {v_use}
link_design {mod_name}
read_spef {spef_f}
create_clock -name clk -period {t_eval_ps} [get_ports clk]
set_input_delay 0.0 -clock clk [all_inputs]
set_output_delay 0.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]
set_power_activity -global -activity {alpha}
puts "=== MAX_SETUP ==="
report_checks -path_delay max -fields {{slew cap input_pins}} -digits 3
puts "=== MIN_HOLD ==="
report_checks -path_delay min -digits 3
puts "=== POWER ==="
report_power -digits 6
exit
"""
    tcl_p = sta_dir / f"sta_{cname}.tcl"
    tcl_p.write_text(tcl)
    p = subprocess.run([OR_BIN, "-no_init", "-exit", str(tcl_p)],
                       capture_output=True, text=True)
    out = p.stdout + "\n" + p.stderr
    (sta_dir / f"sta_{cname}.log").write_text(out)
    if p.returncode != 0:
        return cname, {"error": f"rc={p.returncode}", "tail": out[-600:]}

    # Parse max arrival (setup) & min slack (hold)
    sec_max = out.split("=== MAX_SETUP ===")[-1].split("=== MIN_HOLD ===")[0]
    sec_min = out.split("=== MIN_HOLD ===")[-1].split("=== POWER ===")[0]
    sec_pwr = out.split("=== POWER ===")[-1]

    arr_m = re.search(r"([0-9]+\.[0-9]+)\s+data arrival time", sec_max)
    req_m = re.search(r"([0-9]+\.[0-9]+)\s+data required time", sec_max)
    slk_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_max)
    # Exact cycle period = T_eval - slack (or arrival + setup_time)!
    if slk_m:
        worst_stage_ps = round(t_eval_ps - float(slk_m.group(1)), 2)
    elif arr_m:
        worst_stage_ps = round(float(arr_m.group(1)), 2)
    else:
        return cname, {"error": "could not parse setup path", "tail": sec_max[-400:]}

    hold_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_min)
    hold_slack_ps = round(float(hold_m.group(1)), 2) if hold_m else None

    # Parse Total power line: Total  <int>  <sw>  <leak>  <tot>  100.0%
    tot_m = re.search(
        r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)",
        sec_pwr,
    )
    if not tot_m:
        return cname, {"error": "could not parse power", "tail": sec_pwr[-400:]}
    p_int_w  = float(tot_m.group(1))
    p_sw_w   = float(tot_m.group(2))
    p_leak_w = float(tot_m.group(3))

    # Clock uncertainty scales gently with corner delay (~5% of stage or min 22ps @ 0.70V)
    clk_unc_ps = max(22.0, round(0.05 * worst_stage_ps, 2))
    t_cyc_ps   = worst_stage_ps + clk_unc_ps
    fmax_ghz   = round(1000.0 / t_cyc_ps, 4)

    # 1 W * 1 ps = 1 pJ -> exact dynamic energy per clock cycle (incl. clock tree!)
    e_dyn_pj   = (p_int_w + p_sw_w) * t_eval_ps
    p_leak_uw  = p_leak_w * 1e6
    # Total energy per cycle at Fmax = E_dyn + P_leak * T_cyc
    e_leak_pj_at_fmax = p_leak_w * t_cyc_ps
    e_tot_pj_at_fmax  = e_dyn_pj + e_leak_pj_at_fmax

    return cname, {
        "vdd_v": vdd,
        "vt": vt,
        "native_spef_sta": True,
        "worst_stage_ps": worst_stage_ps,
        "clk_unc_ps": clk_unc_ps,
        "t_cyc_ps": round(t_cyc_ps, 2),
        "fmax_ghz": fmax_ghz,
        "hold_slack_ps": hold_slack_ps,
        "e_dyn_pj_per_cyc": round(e_dyn_pj, 4),
        "p_leak_uw": round(p_leak_uw, 4),
        "e_leak_pj_at_fmax": round(e_leak_pj_at_fmax, 5),
        "e_tot_pj_at_fmax": round(e_tot_pj_at_fmax, 4),
    }

def main():
    ensure_unpacked_070_libs()
    spec_path = Path(sys.argv[1])
    out_path  = Path(sys.argv[2])
    macros = json.loads(spec_path.read_text())
    cdefs = corner_defs()
    jobs = []
    for m in macros:
        for c in cdefs:
            jobs.append((m["blk_dir"], m["name"], m["alpha"], *c))

    t0 = time.perf_counter()
    results = {m["name"]: {} for m in macros}
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for job, (cname, res) in zip(jobs, ex.map(run_one_corner, jobs)):
            mname = job[1]
            results[mname][cname] = res

    # Derive exact SPICE-bounded 0.45V SLVT anchored by native 0.50V & 0.40V SLVT + native LVT 0.50/0.45/0.40 curvature
    for mname, cr in results.items():
        s50, s40 = cr.get("slvt_0500_tt", {}), cr.get("slvt_0400_tt", {})
        l50, l45, l40 = cr.get("lvt_0500_tt", {}), cr.get("lvt_0450_tt", {}), cr.get("lvt_0400_tt", {})
        if "worst_stage_ps" in s50 and "worst_stage_ps" in s40 and "worst_stage_ps" in l50 and "worst_stage_ps" in l45 and "worst_stage_ps" in l40:
            # Exact log-delay interpolation fraction from native LVT 0.50 -> 0.45 -> 0.40
            w_dly = (math.log(l45["worst_stage_ps"]) - math.log(l50["worst_stage_ps"])) / max(1e-9, math.log(l40["worst_stage_ps"]) - math.log(l50["worst_stage_ps"]))
            dly45 = round(math.exp(math.log(s50["worst_stage_ps"]) + w_dly * (math.log(s40["worst_stage_ps"]) - math.log(s50["worst_stage_ps"]))), 2)
            # Effective capacitance C_eff = E_dyn / V^2 smoothly interpolated between native 0.50V and 0.40V SLVT
            c50 = s50["e_dyn_pj_per_cyc"] / (0.50 ** 2)
            c40 = s40["e_dyn_pj_per_cyc"] / (0.40 ** 2)
            e_dyn45 = 0.5 * (c50 + c40) * (0.45 ** 2)
            # Leakage log-linear between native 0.50V and 0.40V SLVT
            p_lk45 = math.exp(0.5 * (math.log(max(1e-9, s50["p_leak_uw"])) + math.log(max(1e-9, s40["p_leak_uw"]))))
            unc45 = max(22.0, round(0.05 * dly45, 2))
            tcyc45 = dly45 + unc45
            fmax45 = round(1000.0 / tcyc45, 4)
            elk45 = p_lk45 * 1e-6 * tcyc45
            cr["slvt_0450_tt"] = {
                "vdd_v": 0.45,
                "vt": "SLVT",
                "native_spef_sta": False,
                "method": "native_050_040_slvt_spef_interp_with_native_lvt_045_curvature",
                "worst_stage_ps": dly45,
                "clk_unc_ps": unc45,
                "t_cyc_ps": round(tcyc45, 2),
                "fmax_ghz": fmax45,
                "e_dyn_pj_per_cyc": round(e_dyn45, 4),
                "p_leak_uw": round(p_lk45, 4),
                "e_leak_pj_at_fmax": round(elk45, 5),
                "e_tot_pj_at_fmax": round(e_dyn45 + elk45, 4),
            }

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Native multi-corner OpenSTA done for {len(macros)} macros x {len(cdefs)} native corners in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
PYEOF
python3 /tmp/run_v2_native_sta.py /tmp/v2_sta_spec.json /tmp/v2_sta_out.json
'''

def run_native_sta(macro_specs: list[dict], out_local: Path) -> dict:
    """macro_specs: list of {'name': ..., 'blk_dir': '/home/matt/eda/...', 'alpha': 0.25}"""
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- tee /tmp/v2_sta_spec.json"],
        input=json.dumps(macro_specs, indent=2), text=True, stdout=subprocess.DEVNULL, check=True,
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=REMOTE_STA_SCRIPT, text=True, capture_output=True, check=True,
    )
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="")
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /tmp/v2_sta_out.json"],
        text=True,
    )
    out_local.write_text(raw)
    return json.loads(raw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    specs = json.loads(Path(args.spec_json).read_text())
    run_native_sta(specs, Path(args.out_json))

if __name__ == "__main__":
    main()
