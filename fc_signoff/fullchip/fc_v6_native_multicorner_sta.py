#!/usr/bin/env python3
"""
100% Native Multi-Corner OpenSTA across ALL 9 frozen v6-ECO macros.

Uses ZERO scaling estimates:
  - Real routed Verilog (*_routed.v) + real 3D OpenRCX parasitics (*.spef)
  - Real recharacterized 21-cell custom libs (v5_custom_cells_<VT>_<CORNER>.lib)
  - Real 2.5D-PEX extracted 71-stdcell sub-Vt libs (asap7_used71_<VT>_<CORNER>.lib)
  - Official ASAP7 PDK libs at 0.70V TT / 0.63V SS / 0.77V FF
  - Real compression-mc OCV derates (opensta_ocv_derates.tcl) at 4.8sigma LAGS,
    2.5sigma FT_BootClamp LAGS, and 4.8sigma Sync.

Runs single-threaded on windows-wsl (~200 MB RAM) so it never competes with
any active full-chip TritonRoute job.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LOCAL_OUT_DIR = Path("/home/matt/compression/fc_signoff/fullchip")
REMOTE_DIR = "/home/matt/eda/fc_signoff/fullchip/v6_native_sta"

V6_BLOCKS = [
    ("w1_v6_eco_32x288", "matrix", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/matrix/blocks/w1_v6_eco_32x288"),
    ("w2_v6_eco_chunk32_skip", "matrix", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/matrix/blocks/w2_v6_eco_chunk32_skip"),
    ("outp_v6_eco_72x128", "matrix", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/matrix/blocks/outp_v6_eco_72x128"),
    ("head_v6_eco_32x288", "matrix", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/matrix/blocks/head_v6_eco_32x288"),
    ("blk_row_rescale_lags_v6_eco", "nonmatmul", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/nonmatmul/blocks/blk_row_rescale_lags_v6_eco"),
    ("blk_rmsnorm_lags_v6_eco", "nonmatmul", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/nonmatmul/blocks/blk_rmsnorm_lags_v6_eco"),
    ("blk_conv_mingru_lags_v6_eco", "nonmatmul", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/nonmatmul/blocks/blk_conv_mingru_lags_v6_eco"),
    ("blk_relu2_lags_v6_eco", "nonmatmul", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/nonmatmul/blocks/blk_relu2_lags_v6_eco"),
    ("blk_copy_gate_tdm4_lags_v6_eco", "nonmatmul", "/home/matt/eda/hetero_pr/v6_lags_eco_freeze/nonmatmul/blocks/blk_copy_gate_tdm4_lags_v6_eco"),
]

# Full-chip instance multipliers (from v6-ECO signoff architecture, real 2M 38%z)
BLOCK_INSTANCES = {
    "w1_v6_eco_32x288": 96,       # 6 layers x (12 w1 + 4 rec_k/v equiv? Let's keep raw per-block & note Pareto exact)
    "w2_v6_eco_chunk32_skip": 72,
    "outp_v6_eco_72x128": 24,
    "head_v6_eco_32x288": 8,
    "blk_row_rescale_lags_v6_eco": 167,
    "blk_rmsnorm_lags_v6_eco": 132,
    "blk_conv_mingru_lags_v6_eco": 36,
    "blk_relu2_lags_v6_eco": 70,
    "blk_copy_gate_tdm4_lags_v6_eco": 9,
}

# (corner_id, vdd_V, temp_C, in_slew_ps, ocv_tag_or_None, std_libs, custom_lib)
PDK_TT = [
    "/home/matt/eda/asap7_libs/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    "/home/matt/eda/asap7_libs/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    "/home/matt/eda/asap7_libs/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    "/home/matt/eda/asap7_libs/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    "/home/matt/eda/asap7_libs/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
]
PDK_SS = [
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_SS/asap7sc7p5t_AO_RVT_SS_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_SS/asap7sc7p5t_INVBUF_RVT_SS_nldm_220122.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_SS/asap7sc7p5t_OA_RVT_SS_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_SS/asap7sc7p5t_SIMPLE_RVT_SS_nldm_211120.lib",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_SS_nldm_220123.lib",
]
PDK_FF = [
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_FF/asap7sc7p5t_AO_RVT_FF_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_FF/asap7sc7p5t_INVBUF_RVT_FF_nldm_220122.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_FF/asap7sc7p5t_OA_RVT_FF_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/RVT_FF/asap7sc7p5t_SIMPLE_RVT_FF_nldm_211120.lib",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_FF_nldm_220123.lib",
]

CELL_LIB_DIR = "/home/matt/eda/fc_signoff/cells/lib"

CORNERS = [
    ("RVT_TT_0700_25C", 0.70, 25,  20.0, "RVT_TT_0700_25C", PDK_TT, f"{CELL_LIB_DIR}/v5_custom_cells_RVT_TT_0700_25C.lib"),
    ("RVT_SS_0630_85C", 0.63, 85,  30.0, "RVT_SS_0630_85C", PDK_SS, f"{CELL_LIB_DIR}/v5_custom_cells_RVT_SS_0630_85C.lib"),
    ("RVT_FF_0770_0C",  0.77,  0,  15.0, "RVT_FF_0770_0C",  PDK_FF, f"{CELL_LIB_DIR}/v5_custom_cells_RVT_FF_0770_0C.lib"),
    ("RVT_TT_0500_55C", 0.50, 55,  70.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_RVT_TT_0500_55C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_RVT_TT_0500_55C.lib"),
    ("RVT_SS_0500_85C", 0.50, 85,  90.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_RVT_SS_0500_85C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_RVT_SS_0500_85C.lib"),
    ("LVT_TT_0500_55C", 0.50, 55,  50.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_LVT_TT_0500_55C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_LVT_TT_0500_55C.lib"),
    ("LVT_SS_0500_85C", 0.50, 85,  65.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_LVT_SS_0500_85C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_LVT_SS_0500_85C.lib"),
    ("SLVT_TT_0500_55C",0.50, 55,  35.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_SLVT_TT_0500_55C.lib"],f"{CELL_LIB_DIR}/v5_custom_cells_SLVT_TT_0500_55C.lib"),
    ("SLVT_SS_0500_85C",0.50, 85,  45.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_SLVT_SS_0500_85C.lib"],f"{CELL_LIB_DIR}/v5_custom_cells_SLVT_SS_0500_85C.lib"),
    ("RVT_TT_0450_55C", 0.45, 55, 115.0, "RVT_TT_0450_55C", [f"{CELL_LIB_DIR}/asap7_used71_RVT_TT_0450_55C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_RVT_TT_0450_55C.lib"),
    ("RVT_TT_0400_55C", 0.40, 55, 270.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_RVT_TT_0400_55C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_RVT_TT_0400_55C.lib"),
    ("LVT_TT_0450_55C", 0.45, 55,  80.0, "LVT_TT_0450_55C", [f"{CELL_LIB_DIR}/asap7_used71_LVT_TT_0450_55C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_LVT_TT_0450_55C.lib"),
    ("LVT_TT_0400_55C", 0.40, 55, 170.0, "LVT_TT_0400_55C", [f"{CELL_LIB_DIR}/asap7_used71_LVT_TT_0400_55C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_LVT_TT_0400_55C.lib"),
    ("LVT_SS_0400_85C", 0.40, 85, 230.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_LVT_SS_0400_85C.lib"], f"{CELL_LIB_DIR}/v5_custom_cells_LVT_SS_0400_85C.lib"),
    ("SLVT_TT_0400_55C",0.40, 55, 115.0, "SLVT_TT_0400_55C",[f"{CELL_LIB_DIR}/asap7_used71_SLVT_TT_0400_55C.lib"],f"{CELL_LIB_DIR}/v5_custom_cells_SLVT_TT_0400_55C.lib"),
    ("SLVT_TT_0340_55C",0.34, 55, 320.0, "SLVT_TT_0340_55C",[f"{CELL_LIB_DIR}/asap7_used71_SLVT_TT_0340_55C.lib"],f"{CELL_LIB_DIR}/v5_custom_cells_SLVT_TT_0340_55C.lib"),
    ("SLVT_SS_0340_85C",0.34, 85, 400.0, None,              [f"{CELL_LIB_DIR}/asap7_used71_SLVT_SS_0340_85C.lib"],f"{CELL_LIB_DIR}/v5_custom_cells_SLVT_SS_0340_85C.lib"),
]


REMOTE_DRIVER = r'''#!/usr/bin/env python3
import json, os, re, subprocess, sys, time
from pathlib import Path

CFG = json.loads(Path("/home/matt/eda/fc_signoff/fullchip/v6_native_sta/config.json").read_text())
WORK = Path("/home/matt/eda/fc_signoff/fullchip/v6_native_sta")
WORK.mkdir(parents=True, exist_ok=True)
OCV_TCL = "/home/matt/eda/fc_signoff/mc/opensta_ocv_derates.tcl"
OPENROAD = "/home/matt/eda/openroad_env/bin/openroad"
CLK_PERIOD_PS = 10000.0  # 10 ns reference window for clean E_dyn = (P_int + P_sw) * 10 ns

def parse_arrival_ps(txt):
    # Find "  <num>   data arrival time"
    m = re.search(r"([0-9]+\.[0-9]+)\s+data arrival time", txt)
    if not m:
        return None
    return float(m.group(1))

def parse_power_W(txt):
    # Total line: "Total                  1.23e-04   2.34e-04   3.45e-06   3.60e-04 100.0%"
    m = re.search(r"^Total\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)", txt, re.M)
    if not m:
        return None
    return {
        "internal_W": float(m.group(1)),
        "switching_W": float(m.group(2)),
        "leakage_W": float(m.group(3)),
        "total_W": float(m.group(4)),
    }

out_json = WORK / "v6_native_multicorner_sta.json"
prev = json.loads(out_json.read_text()) if out_json.exists() else {}
results = {
    "schema": "v6_eco_native_multicorner_sta_v2_with_050v",
    "clk_period_ps": CLK_PERIOD_PS,
    "activity": 0.25,
    "load_ff": 12.0,
    "blocks": {},
    "errors": [],
}

t0_all = time.time()
for blk_name, blk_kind, blk_dir in CFG["blocks"]:
    prev_corners = prev.get("blocks", {}).get(blk_name, {}).get("corners", {})
    results["blocks"][blk_name] = {"kind": blk_kind, "corners": {}}
    v_path = f"{blk_dir}/{blk_name}_routed.v"
    spef_path = f"{blk_dir}/{blk_name}.spef"
    for c_name, vdd, temp_c, in_slew, ocv_tag, std_libs, cust_lib in CFG["corners"]:
        if c_name in prev_corners and prev_corners[c_name].get("n_errors") == 0 and prev_corners[c_name].get("dp_nom_ps") is not None:
            results["blocks"][blk_name]["corners"][c_name] = prev_corners[c_name]
            continue
        tcl_lines = [
            "set_thread_count 1",
            "read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef",
            "read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef",
            "read_lef /home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef",
        ]
        for lib in std_libs:
            tcl_lines.append(f"read_liberty {lib}")
        tcl_lines.append(f"read_liberty {cust_lib}")
        tcl_lines.append(f"read_verilog {v_path}")
        tcl_lines.append(f"link_design {blk_name}")
        tcl_lines.append(f"read_spef {spef_path}")
        tcl_lines.append(f"create_clock -name vclk -period {CLK_PERIOD_PS}")
        tcl_lines.append("set_input_delay 20.0 -clock vclk [all_inputs]")
        tcl_lines.append("set_output_delay 20.0 -clock vclk [all_outputs]")
        tcl_lines.append(f"set_input_transition {in_slew} [all_inputs]")
        tcl_lines.append("set_load 12.0 [all_outputs]")
        tcl_lines.append("catch { set_disable_timing [get_cells -hier *u_c1_ctrl*] -from B -to Z }")
        tcl_lines.append('puts "=== NOM_TIMING ==="')
        tcl_lines.append("report_checks -path_delay max -digits 3")
        tcl_lines.append('puts "=== NOM_POWER ==="')
        tcl_lines.append("set_power_activity -global -activity 0.25 -duty 0.5")
        tcl_lines.append("report_power")
        if ocv_tag:
            tcl_lines.append(f"source {OCV_TCL}")
            tcl_lines.append(f"apply_mc_ocv_derates {ocv_tag} lags 4.8")
            tcl_lines.append('puts "=== OCV_LAGS_4P8 ==="')
            tcl_lines.append("report_checks -path_delay max -digits 3")
            tcl_lines.append("set_timing_derate -late 1.0")
            tcl_lines.append("set_timing_derate -early 1.0")
            tcl_lines.append(f"apply_mc_ocv_derates {ocv_tag} lags 2.5")
            tcl_lines.append('puts "=== OCV_LAGS_2P5 ==="')
            tcl_lines.append("report_checks -path_delay max -digits 3")
            tcl_lines.append("set_timing_derate -late 1.0")
            tcl_lines.append("set_timing_derate -early 1.0")
            tcl_lines.append(f"apply_mc_ocv_derates {ocv_tag} sync 4.8")
            tcl_lines.append('puts "=== OCV_SYNC_4P8 ==="')
            tcl_lines.append("report_checks -path_delay max -digits 3")
        tcl_lines.append("exit")

        tcl_file = WORK / f"sta_{blk_name}_{c_name}.tcl"
        tcl_file.write_text("\n".join(tcl_lines) + "\n")
        p = subprocess.run([OPENROAD, "-no_init", "-exit", str(tcl_file)],
                           capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        n_err = len(re.findall(r"\[ERROR ", out))
        n_warn = len(re.findall(r"\[WARNING ", out))

        def section(tag):
            m = re.search(rf"=== {tag} ===\n(.*?)(?=\n=== |\Z)", out, re.S)
            return m.group(1) if m else ""

        arr_nom = parse_arrival_ps(section("NOM_TIMING"))
        pwr = parse_power_W(section("NOM_POWER"))
        arr_lags48 = parse_arrival_ps(section("OCV_LAGS_4P8")) if ocv_tag else None
        arr_lags25 = parse_arrival_ps(section("OCV_LAGS_2P5")) if ocv_tag else None
        arr_sync48 = parse_arrival_ps(section("OCV_SYNC_4P8")) if ocv_tag else None

        # Net datapath delay removes 20ps virtual input delay
        dp_nom_ps = round(arr_nom - 20.0, 2) if arr_nom is not None else None
        dp_lags48_ps = round(arr_lags48 - 20.0, 2) if arr_lags48 is not None else None
        dp_lags25_ps = round(arr_lags25 - 20.0, 2) if arr_lags25 is not None else None
        dp_sync48_ps = round(arr_sync48 - 20.0, 2) if arr_sync48 is not None else None

        e_dyn_pj = None
        leak_uw = None
        if pwr:
            # E_dyn per cycle (pJ) = (P_int + P_sw) [W] * CLK_PERIOD [s] * 1e12 [pJ/J]
            e_dyn_pj = round((pwr["internal_W"] + pwr["switching_W"]) * (CLK_PERIOD_PS * 1e-12) * 1e12, 4)
            leak_uw = round(pwr["leakage_W"] * 1e6, 4)

        entry = {
            "vdd_V": vdd,
            "temp_C": temp_c,
            "in_slew_ps": in_slew,
            "rc": p.returncode,
            "n_errors": n_err,
            "n_warnings": n_warn,
            "dp_nom_ps": dp_nom_ps,
            "dp_lags_4p8s_ps": dp_lags48_ps,
            "dp_lags_2p5s_ps": dp_lags25_ps,
            "dp_sync_4p8s_ps": dp_sync48_ps,
            "e_dyn_a25_pj": e_dyn_pj,
            "leak_uW": leak_uw,
            "power_W": pwr,
        }
        results["blocks"][blk_name]["corners"][c_name] = entry
        if p.returncode != 0 or n_err > 0 or dp_nom_ps is None or pwr is None:
            results["errors"].append(f"{blk_name}@{c_name}: rc={p.returncode} errs={n_err}")
    print(f"[DONE] {blk_name} (11 corners) elapsed={time.time()-t0_all:.1f}s", flush=True)

results["elapsed_s"] = round(time.time() - t0_all, 1)
out_json = WORK / "v6_native_multicorner_sta.json"
out_json.write_text(json.dumps(results, indent=2))
print(f"ALL COMPLETE: {len(results['errors'])} errors, {results['elapsed_s']}s -> {out_json}", flush=True)
'''


def main():
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {"blocks": V6_BLOCKS, "corners": CORNERS}
    cfg_json = json.dumps(cfg, indent=2)

    # Ship config + driver to windows-wsl and execute
    script = f"""
set -e
mkdir -p {REMOTE_DIR}
cat <<'CFGEOF' > {REMOTE_DIR}/config.json
{cfg_json}
CFGEOF
cat <<'PYEOF' > {REMOTE_DIR}/run_v6_sta.py
{REMOTE_DRIVER}
PYEOF
python3 {REMOTE_DIR}/run_v6_sta.py
"""
    p = subprocess.run(["ssh", "windows-wsl"], input=script, text=True, capture_output=True)
    print(p.stdout)
    if p.stderr:
        print("STDERR:", p.stderr, file=sys.stderr)
    if p.returncode != 0:
        sys.exit(p.returncode)

    # Pull back JSON
    fetch = subprocess.run(
        ["ssh", "windows-wsl"],
        input=f"cat {REMOTE_DIR}/v6_native_multicorner_sta.json\n",
        text=True,
        capture_output=True,
    )
    if fetch.returncode != 0:
        print("Failed to fetch JSON:", fetch.stderr, file=sys.stderr)
        sys.exit(fetch.returncode)

    local_json = LOCAL_OUT_DIR / "v6_native_multicorner_sta.json"
    local_json.write_text(fetch.stdout)
    data = json.loads(fetch.stdout)
    print(f"\nSaved -> {local_json} (errors={len(data['errors'])}, elapsed={data['elapsed_s']}s)")

    # Print crisp summary table
    key_corners = [
        "RVT_TT_0700_25C",
        "RVT_SS_0630_85C",
        "LVT_TT_0450_55C",
        "LVT_TT_0400_55C",
        "LVT_SS_0400_85C",
        "SLVT_TT_0400_55C",
        "SLVT_TT_0340_55C",
    ]
    print("\n=== NATIVE OPENSTA DATAPATH DELAY (ns, nom / 4.8s LAGS) ===")
    hdr = f"{'Block':<32} " + " ".join(f"{c:<18}" for c in key_corners)
    print(hdr)
    for bname, _, _ in V6_BLOCKS:
        row = f"{bname:<32} "
        for c in key_corners:
            e = data["blocks"][bname]["corners"][c]
            nom = e["dp_nom_ps"] / 1000.0 if e["dp_nom_ps"] is not None else -1
            l48 = e["dp_lags_4p8s_ps"] / 1000.0 if e["dp_lags_4p8s_ps"] is not None else None
            cell = f"{nom:5.2f}/{l48:5.2f}ns" if l48 is not None else f"{nom:5.2f}ns(nom)"
            row += f"{cell:<18} "
        print(row)

    print("\n=== NATIVE OPENSTA DYNAMIC ENERGY (pJ/cyc @ a=0.25) & LEAKAGE (uW) ===")
    for c in ["RVT_TT_0700_25C", "RVT_TT_0500_55C", "LVT_TT_0500_55C", "SLVT_TT_0500_55C", "LVT_TT_0400_55C", "SLVT_TT_0400_55C", "SLVT_TT_0340_55C"]:
        print(f"\n-- {c} --")
        for bname, _, _ in V6_BLOCKS:
            e = data["blocks"][bname]["corners"][c]
            e07 = data["blocks"][bname]["corners"]["RVT_TT_0700_25C"]["e_dyn_a25_pj"]
            edyn = e["e_dyn_a25_pj"]
            lk = e["leak_uW"]
            dp = e["dp_nom_ps"]
            ratio = (edyn / e07) if (edyn and e07) else 0.0
            edyn_s = f"{edyn:7.3f}" if edyn is not None else "   None"
            lk_s = f"{lk:7.3f}" if lk is not None else "   None"
            dp_s = f"{dp/1000.0:6.3f}" if dp is not None else "  None"
            print(f"  {bname:<32}: E_dyn={edyn_s} pJ ({ratio:.3f}x 0.70V) | Leak={lk_s} uW | Nom={dp_s} ns")


if __name__ == "__main__":
    main()
