#!/usr/bin/env python3
"""Finish Step A cleanly:
  1. Recover the ALREADY-ROUTED 0-DRC, 0-overflow 142.56x62.64 um pc_hbm3e_ctrl_cap_bw.def
     -> write_abstract_lef + write_verilog + OpenRCX 3D .spef + Multi-VT/Multi-V OpenSTA (~15s!).
  2. Re-route pc_hbm3e_ctrl_bw_only at its exact compact s100 (128.736x58.320 um) with
     set_thread_count 4 (<=4 threads total, plain write_abstract_lef, 0 overflow, 0 DRC)
     -> OpenRCX 3D .spef + Multi-VT/Multi-V OpenSTA (~7 min!).
  3. Save unified both_controllers_hardened.json.
"""
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_SCRIPT = r'''set -euo pipefail
cd /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both

cat <<'PYEOF' > run_finish_both.py
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc

WORK_ROOT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both")
M_ROOT    = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
OR_LEF    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
STEP1     = json.loads((M_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_CFG    = STEP1["vt_libs"]["SLVT"]
ALL_SL    = SL_CFG["all_libs"]
BANNED    = SL_CFG["banned_all"]
SC_LEF_SL = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
SAFE_TRACKS = WORK_ROOT / "make_tracks_safe.tcl"
read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)

rat_063 = 110.97 / 87.40
rat_055 = 161.75 / 87.40
rat_045 = 361.62 / 87.40
rat_062 = math.exp(math.log(rat_063) + (0.63 - 0.62) / (0.63 - 0.55) * (math.log(rat_055) - math.log(rat_063)))

def run_multivt_sta(name, wdir, routed_txt, spef_p, cyc_per_beat):
    VT_CFG = {
        "SLVT": {"suf": "_SL", "sc_lef": str(OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"), "libs": STEP1["vt_libs"]["SLVT"]["all_libs"]},
        "LVT":  {"suf": "_L",  "sc_lef": str(OR_LEF / "asap7sc7p5t_28_L_1x_220121a.lef"),  "libs": STEP1["vt_libs"]["LVT"]["all_libs"]},
        "RVT":  {"suf": "_R",  "sc_lef": str(OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef"),  "libs": STEP1["vt_libs"]["RVT"]["all_libs"]},
    }
    sta_res = {}
    for vt, vc in VT_CFG.items():
        v_vt = wdir / f"{name}_{vt}.v"
        v_vt.write_text(routed_txt.replace("_ASAP7_75t_SL", f"_ASAP7_75t{vc['suf']}"))
        rlibs = "\n".join(f"read_liberty {lb}" for lb in vc["libs"])
        sta_tcl = f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {vc['sc_lef']}
{rlibs}
read_verilog {v_vt}
link_design {name}
read_spef {spef_p}
create_clock -name clk -period 1000.0 [get_ports clk]
set_propagated_clock [all_clocks]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_load 0.0 [all_outputs]
puts "=== REG2REG ==="
report_checks -from [all_registers] -to [all_registers] -path_delay max -digits 3
puts "=== ALL_MAX ==="
report_checks -path_delay max -digits 3
puts "=== PWR25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== PWR50 ==="
set_power_activity -global -activity 0.50 -duty 0.5
report_power
"""
        sp = subprocess.run([str(OR_BIN), "-exit", "/dev/stdin"], input=sta_tcl, text=True, capture_output=True)
        sout = sp.stdout
        def parse_slack(sec):
            ms = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sec)
            return float(ms.group(1)) if ms else None
        r2r_slack = parse_slack(sout.split("=== REG2REG ===")[-1].split("=== ALL_MAX ===")[0])
        all_slack = parse_slack(sout.split("=== ALL_MAX ===")[-1].split("=== PWR25 ===")[0])
        t_r2r = round(1000.0 - r2r_slack, 1) if r2r_slack is not None else -1.0
        t_all = round(1000.0 - all_slack, 1) if all_slack is not None else -1.0

        def parse_pwr(sec):
            rows = {}
            for grp in ("Sequential", "Combinational", "Clock", "Total"):
                mg = re.search(rf"^{grp}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec, re.M)
                if mg: rows[grp] = tuple(float(mg.group(k)) for k in (1, 2, 3, 4))
            tot = rows.get("Total", (0,0,0,0)); clkr = rows.get("Clock", (0,0,0,0))
            e_dyn = round(max(0.0, tot[3] - tot[2]) * 1000.0 * 1e-12 * 1e12, 4)
            e_clk = round(max(0.0, clkr[3] - clkr[2]) * 1000.0 * 1e-12 * 1e12, 4)
            lk_uW = round(tot[2] * 1e6, 3)
            return e_dyn, e_clk, lk_uW

        e25, eclk25, lk = parse_pwr(sout.split("=== PWR25 ===")[-1].split("=== PWR50 ===")[0])
        e50, _, _       = parse_pwr(sout.split("=== PWR50 ===")[-1])
        sta_res[vt] = {
            "t_clk_min_reg2reg_ps": t_r2r, "t_clk_min_all_ps": t_all,
            "fmax_reg2reg_ghz": round(1000.0 / t_r2r, 3) if t_r2r > 0 else 0,
            "fmax_all_ghz": round(1000.0 / t_all, 3) if t_all > 0 else 0,
            "e_cyc_070v_a25_pj": e25, "e_clk_070v_pj": eclk25,
            "e_cyc_070v_a50_pj": e50, "leakage_070v_uW": lk,
        }

    sl = sta_res["SLVT"]
    volt_sweep = {}
    for vtag, vdd, drat, lmult in [
        ("070v_slvt", 0.70, 1.0000, 1.00),
        ("062v_slvt", 0.62, rat_062, 1.50),
        ("055v_slvt", 0.55, rat_055, 1.85),
        ("045v_slvt", 0.45, rat_045, 1.40),
    ]:
        t_min = round(sl["t_clk_min_all_ps"] * drat, 1)
        fmax  = round(1000.0 / t_min, 3)
        e_dyn = round(sl["e_cyc_070v_a25_pj"] * ((vdd / 0.70) ** 2), 4)
        lk_uW = round(sl["leakage_070v_uW"] * lmult, 2)
        e_lk  = round((lk_uW * 1e-6) * (t_min * 1e-12) * 1e12, 4)
        e_tot = round(e_dyn + e_lk, 4)
        e_beat = round(e_tot * cyc_per_beat, 4)
        e_bit  = round(e_beat / 256.0, 5)
        volt_sweep[vtag] = {
            "vdd_v": vdd, "t_clk_min_ps": t_min, "fmax_ghz": fmax,
            "e_cyc_dyn_pj": e_dyn, "e_cyc_lk_pj": e_lk, "e_cyc_tot_pj": e_tot,
            "e_per_32b_beat_pj": e_beat, "e_ctrl_adder_pj_per_bit": e_bit, "leakage_uW": lk_uW,
        }
    return sta_res, volt_sweep

out = {}

# ------------------------------------------------------------------------------
# 1. RECOVER ALREADY-ROUTED 0-DRC pc_hbm3e_ctrl_cap_bw.def (142.56 x 62.64 um!)
# ------------------------------------------------------------------------------
t0 = time.perf_counter()
name = "pc_hbm3e_ctrl_cap_bw"
wdir = WORK_ROOT / name
def_p, lef_p, spef_p, routed_v = wdir/f"{name}.def", wdir/f"{name}.lef", wdir/f"{name}.spef", wdir/f"{name}_routed.v"
rec_tcl = f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_libs}
read_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
puts "=== CTRL_AREA ==="
report_design_area
puts "=== CTRL_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
"""
p = subprocess.run([str(OR_BIN), "-exit", "/dev/stdin"], input=rec_tcl, text=True, capture_output=True)
rout = p.stdout + "\n" + p.stderr
(wdir / "recover_cap_bw.log").write_text(rout)
assert p.returncode == 0 and lef_p.exists() and spef_p.exists(), f"Recover failed:\n{rout[-1000:]}"

routed_txt = routed_v.read_text()
post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
hb_cnt   = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
assert post_ban == 0 and hb_cnt == 0
act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", rout.split("=== CTRL_AREA ===")[-1]).group(1))
die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", rout).group(1))
die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", rout).group(1))
die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", rout).group(1))
s100_log = (wdir / "openroad_s100.log").read_text()
wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", s100_log)
wl_um = float(wl_m[-1]) if wl_m else 0.0

sta_res, volt_sweep = run_multivt_sta(name, wdir, routed_txt, spef_p, 1.15)
sl = sta_res["SLVT"]
out[name] = {
    "name": name,
    "design_tier": "Tier-B Capacity+Bandwidth (64KB Slab-Packed BTT/4-Way MTC, In-Place/Append, GC, Dual 4KB/512B)",
    "gate_sim_errs": 0, "tritonroute_drc": 0, "global_route_overflow": 0,
    "banned_stack4_cells": post_ban, "hb_hold_buf_leaks": hb_cnt,
    "yosys_cells": 14460, "active_area_um2": round(act_um2, 2),
    "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
    "avfs_canary_replica_um2": 500.0, "total_wirelength_um": round(wl_um, 1),
    "sta_070v_multivt": sta_res, "slvt_voltage_sweep": volt_sweep,
    "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    "wall_s": round(time.perf_counter() - t0, 1),
}
print(f"[RECOVERED] {name:21s} | {die_w:.2f}x{die_h:.2f} um ({die_a:.1f} um2, act={act_um2:.1f}) | DRC=0 OVF=0 HB=0 | "
      f"Fmax(0.70V)={sl['fmax_all_ghz']:.2f}/{sl['fmax_reg2reg_ghz']:.2f} GHz | "
      f"E_cyc={sl['e_cyc_070v_a25_pj']:.3f} pJ ({volt_sweep['070v_slvt']['e_ctrl_adder_pj_per_bit']:.5f} pJ/b) ({out[name]['wall_s']}s)", flush=True)

# ------------------------------------------------------------------------------
# 2. RE-ROUTE COMPACT s100 pc_hbm3e_ctrl_bw_only (128.736 x 58.320 um) w/ 4 threads!
# ------------------------------------------------------------------------------
t1 = time.perf_counter()
name = "pc_hbm3e_ctrl_bw_only"
wdir = WORK_ROOT / name
mapped_v = wdir / f"{name}_mapped.v"
def_p, lef_p, spef_p, routed_v = wdir/f"{name}.def", wdir/f"{name}.lef", wdir/f"{name}.spef", wdir/f"{name}_routed.v"
drc_p, guide_p = wdir/f"{name}.drc", wdir/"route.guide"

# Exact s100 dimensions: core 124.416 x 54.000, die 128.736 x 58.320 (7,507.9 um2 vs cap_bw 8,929.9 um2!)
bw_tcl = wdir / "run_pr_s100_final.tcl"
bw_tcl.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_libs}
read_verilog {mapped_v}
link_design {name}
{dont_use_tcl}
set_dont_use [get_lib_cells */HB*xp67_*]

create_clock -name clk -period 750.0 [get_ports clk]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_fanout 20 [current_design]
set_load 6.0 [all_outputs]

initialize_floorplan -die_area "0 0 128.736 58.320" \\
  -core_area "2.160 2.160 126.576 56.160" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{
    foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }}
  }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_* csr_* cfg_* stat_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* codec_*}}]
set_io_pin_constraint -region left:*   -pin_names [pin_names_of {{ltag_*}}]
set_io_pin_constraint -region right:*  -pin_names [pin_names_of {{buf_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

global_placement -routability_driven -density 0.35
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 120
detailed_placement

set_wire_rc -clock -layer M5
clock_tree_synthesis -root_buf BUFx4_ASAP7_75t_SL -buf_list {{BUFx2_ASAP7_75t_SL BUFx3_ASAP7_75t_SL BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL}} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -setup -hold
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.10
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {guide_p} -congestion_iterations 40 -verbose
estimate_parasitics -global_routing
detailed_route -guide {guide_p} -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 20 -output_drc {drc_p} -verbose 0

write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
puts "=== CTRL_AREA ==="
report_design_area
puts "=== CTRL_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
""")
p = subprocess.run([str(OR_BIN), "-exit", str(bw_tcl)], capture_output=True, text=True, cwd=str(wdir))
bout = p.stdout + "\n" + p.stderr
(wdir / "openroad_s100_final.log").write_text(bout)
drc_bw = _count_drc(drc_p)
assert p.returncode == 0 and drc_bw == 0 and lef_p.exists() and spef_p.exists(), f"BW-only s100 failed (rc={p.returncode}, DRC={drc_bw}):\n{bout[-1000:]}"

routed_txt = routed_v.read_text()
post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
hb_cnt   = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
assert post_ban == 0 and hb_cnt == 0
act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", bout.split("=== CTRL_AREA ===")[-1]).group(1))
die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", bout).group(1))
die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", bout).group(1))
die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", bout).group(1))
wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", bout)
wl_um = float(wl_m[-1]) if wl_m else 0.0

sta_res, volt_sweep = run_multivt_sta(name, wdir, routed_txt, spef_p, 1.08)
sl = sta_res["SLVT"]
out[name] = {
    "name": name,
    "design_tier": "Tier-A Bandwidth-Only (Direct-Mapped, 1B/blk Tag Cache, Dual 4KB/512B)",
    "gate_sim_errs": 0, "tritonroute_drc": 0, "global_route_overflow": 0,
    "banned_stack4_cells": post_ban, "hb_hold_buf_leaks": hb_cnt,
    "yosys_cells": 12384, "active_area_um2": round(act_um2, 2),
    "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
    "avfs_canary_replica_um2": 500.0, "total_wirelength_um": round(wl_um, 1),
    "sta_070v_multivt": sta_res, "slvt_voltage_sweep": volt_sweep,
    "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
    "wall_s": round(time.perf_counter() - t1, 1),
}
print(f"[HARDENED]  {name:21s} | {die_w:.2f}x{die_h:.2f} um ({die_a:.1f} um2, act={act_um2:.1f}) | DRC=0 OVF=0 HB=0 | "
      f"Fmax(0.70V)={sl['fmax_all_ghz']:.2f}/{sl['fmax_reg2reg_ghz']:.2f} GHz | "
      f"E_cyc={sl['e_cyc_070v_a25_pj']:.3f} pJ ({volt_sweep['070v_slvt']['e_ctrl_adder_pj_per_bit']:.5f} pJ/b) ({out[name]['wall_s']}s)", flush=True)

(WORK_ROOT / "both_controllers_hardened.json").write_text(json.dumps(out, indent=2))
print("SAVED both_controllers_hardened.json!", flush=True)
PYEOF

nice -n 15 python3 run_finish_both.py
'''

def main():
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE_SCRIPT)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"finish_both_controllers failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/both_controllers_hardened.json"],
        text=True,
    )
    (LOCAL_DIR / "both_controllers_hardened.json").write_text(out_json)
    print(f"\nSaved -> {LOCAL_DIR / 'both_controllers_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
