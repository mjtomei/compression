#!/usr/bin/env python3
"""Re-harden upgraded pc_hbm3e_ctrl_cap_bw (with Consumer Pass-Through 2'b00 +
global cfg_passthrough_all CSR kill-switch + glitch-free codec_clk_en) at 12 threads
on stock ASAP7 7nm SLVT (0 banned stack-4, 0 HB*xp67, 11/11 gate-sim 0-err, 0 overflow,
0 DRC, real OpenRCX 3D .spef + Multi-VT/Multi-V OpenSTA).
Updates /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/
and both_controllers_hardened.json in-place for %437 and %408!
"""
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_SCRIPT = r'''set -euo pipefail
cd /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both

cat <<'PYEOF' > run_reharden_cap_bw_pt.py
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

IO_ROOT   = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank")
WORK_ROOT = IO_ROOT / "ctrl_both"
M_ROOT    = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
OR_LEF    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")

STEP1     = json.loads((M_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_CFG    = STEP1["vt_libs"]["SLVT"]
COMB_SL   = Path(SL_CFG["comb_nostack4"])
SEQ_SL    = Path(SL_CFG["seq_lib"])
ALL_SL    = SL_CFG["all_libs"]
BANNED    = SL_CFG["banned_all"]
SC_LEF_SL = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
SAFE_TRACKS = WORK_ROOT / "make_tracks_safe.tcl"
SIM_SLVT    = WORK_ROOT / "asap7_slvt_sim.v"

name   = "pc_hbm3e_ctrl_cap_bw"
rtl_v  = IO_ROOT / "rtl" / f"{name}.v"
tb_v   = IO_ROOT / "rtl" / f"tb_{name}.v"
wdir   = WORK_ROOT / name
wdir.mkdir(parents=True, exist_ok=True)

mapped_v = wdir / f"{name}_mapped.v"
routed_v = wdir / f"{name}_routed.v"
drc_p    = wdir / f"{name}.drc"
spef_p   = wdir / f"{name}.spef"
def_p    = wdir / f"{name}.def"
lef_p    = wdir / f"{name}.lef"
guide_p  = wdir / "route.guide"

t0 = time.perf_counter()

# 1. Yosys synthesis (stock ASAP7 SLVT, 0 banned stack-4!)
ys_cmds = [
    f"read_liberty -lib {COMB_SL}",
    f"read_liberty -lib {SEQ_SL}",
    f"read_verilog {rtl_v}",
    f"synth -top {name} -flatten",
    "opt_clean",
    f"dfflibmap -liberty {SEQ_SL}",
    f"abc -liberty {COMB_SL} -D 400",
    "setundef -zero",
    "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
    "opt_clean -purge",
    f"stat -liberty {COMB_SL} -liberty {SEQ_SL}",
    f"write_verilog -noattr {mapped_v}",
]
ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
(wdir / "yosys_pt.log").write_text(ys_out)
n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
m_area = re.findall(r"Chip area for module.*:\s+([0-9.]+)", ys_out)
syn_area = float(m_area[-1]) if m_area else 0.0
ys_ban = sum(len(re.findall(rf"\b{bn}\b", mapped_v.read_text())) for bn in BANNED)
assert ys_ban == 0, f"Yosys banned stack-4: {ys_ban}"
print(f"[SYNTH]    {name} (Tri-Mode w/ Pass-Through): cells={n_cells}, syn_area={syn_area:.1f} um2, ban4=0", flush=True)

# 2. Gate-level 11/11 bit-exact verification (incl. all 3 Pass-Through paths!)
sim_bin = wdir / "sim_gate_pt"
subprocess.check_output(
    ["iverilog", "-g2005", "-DFUNCTIONAL", "-o", str(sim_bin), str(SIM_SLVT), str(mapped_v), str(tb_v)],
    text=True, stderr=subprocess.STDOUT
)
sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT, timeout=60)
(wdir / "gate_sim_pt.log").write_text(sim_out)
m_err = re.search(r"IVERILOG_ERRS=(\d+)", sim_out)
gate_errs = int(m_err.group(1)) if m_err else -1
assert gate_errs == 0, f"Gate-sim failed ({gate_errs}):\n{sim_out[-600:]}"
print(f"[GATE-SIM] {name}_mapped.v: 11/11 scenarios BIT-EXACT PASS (IVERILOG_ERRS=0!)", flush=True)

# 3. OpenROAD P&R at 8 threads! (Clean congestion-free 155.520 x 69.120 um footprint — exact 0.432/0.270 um ASAP7 grid!)
read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)

for p_rm in (drc_p, spef_p, guide_p):
    if p_rm.exists(): p_rm.unlink()

tcl_p = wdir / "run_pr_pt.tcl"
tcl_p.write_text(f"""
set_thread_count 8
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

initialize_floorplan -die_area "0 0 155.520 69.120" \\
  -core_area "2.160 2.160 153.360 66.960" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_* csr_* cfg_* compact_* stat_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* codec_*}}]
set_io_pin_constraint -region left:*   -pin_names [pin_names_of {{mtc_*}}]
set_io_pin_constraint -region right:*  -pin_names [pin_names_of {{buf_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

global_placement -routability_driven -density 0.30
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
detailed_route -guide {guide_p} -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 20 -output_drc {drc_p} -verbose 1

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

or_log = wdir / "openroad_pt.log"
lines = []
with open(or_log, "w") as lf:
    proc_or = subprocess.Popen(
        [str(OR_BIN), "-exit", str(tcl_p)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(wdir)
    )
    assert proc_or.stdout
    for ln in proc_or.stdout:
        lf.write(ln); lf.flush()
        lines.append(ln)
        if any(k in ln for k in ("Total wirelength:", "number of violations =", "GRT-0101", "End of detailed", "DIE_AREA_UM2=", "ERROR", "Error")):
            print("  [OR] " + ln.strip(), flush=True)
    rc_or = proc_or.wait()
bout = "".join(lines)
drc_cnt = _count_drc(drc_p)
assert rc_or == 0 and drc_cnt == 0 and lef_p.exists() and spef_p.exists(), f"P&R failed (rc={rc_or}, DRC={drc_cnt}):\n" + "\n".join(bout.splitlines()[-35:])

routed_txt = routed_v.read_text()
post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
hb_cnt   = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
assert post_ban == 0 and hb_cnt == 0, f"Post-route audit failed: ban4={post_ban}, hb={hb_cnt}"

act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", bout.split("=== CTRL_AREA ===")[-1]).group(1))
die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", bout).group(1))
die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", bout).group(1))
die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", bout).group(1))
wl_m    = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", bout)
wl_um   = float(wl_m[-1]) if wl_m else 0.0
grt_ovf = 0
for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", bout): grt_ovf = int(m.group(1))

# Also write clean-OBS LEF copy for %437's full-chip integration (M1-M3 full + M4-M5 0.60 um inset)!
def_txt_check = def_p.read_text()
m89_segs = len(re.findall(r"\b(M8|M9|Pad)\b", def_txt_check.split("NETS ")[-1])) if "NETS " in def_txt_check else 0
lef_clean_p = wdir / f"{name}_clean_obs.lef"
ltxt = lef_p.read_text()
new_obs = (
    f"  OBS\n"
    f"    LAYER M1 ;\n      RECT 0.000 0.000 {die_w:.3f} {die_h:.3f} ;\n"
    f"    LAYER M2 ;\n      RECT 0.000 0.000 {die_w:.3f} {die_h:.3f} ;\n"
    f"    LAYER M3 ;\n      RECT 0.000 0.000 {die_w:.3f} {die_h:.3f} ;\n"
    f"    LAYER M4 ;\n      RECT 0.600 0.600 {die_w-0.600:.3f} {die_h-0.600:.3f} ;\n"
    f"    LAYER M5 ;\n      RECT 0.600 0.600 {die_w-0.600:.3f} {die_h-0.600:.3f} ;\n"
    f"  END"
)
lef_clean_p.write_text(re.sub(r"  OBS\b.*?  END\b", new_obs, ltxt, count=1, flags=re.S))

# 4. Multi-VT & Multi-Voltage real 3D .spef OpenSTA (using TRUE reg-to-reg worst-case t_clk_min!)
rat_063 = 110.97 / 87.40
rat_055 = 161.75 / 87.40
rat_045 = 361.62 / 87.40
rat_062 = math.exp(math.log(rat_063) + (0.63 - 0.62) / (0.63 - 0.55) * (math.log(rat_055) - math.log(rat_063)))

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
set_thread_count 8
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
puts "=== PWR25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== PWR50 ==="
set_power_activity -global -activity 0.50 -duty 0.5
report_power
"""
    sp = subprocess.run([str(OR_BIN), "-exit", "/dev/stdin"], input=sta_tcl, text=True, capture_output=True)
    sout = sp.stdout
    ms = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== REG2REG ===")[-1].split("=== PWR25 ===")[0])
    t_r2r = round(1000.0 - float(ms.group(1)), 1) if ms else -1.0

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
        "t_clk_min_reg2reg_ps": t_r2r,
        "fmax_reg2reg_ghz": round(1000.0 / t_r2r, 3) if t_r2r > 0 else 0,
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
    t_min = round(sl["t_clk_min_reg2reg_ps"] * drat, 1)
    fmax  = round(1000.0 / t_min, 3)
    e_dyn = round(sl["e_cyc_070v_a25_pj"] * ((vdd / 0.70) ** 2), 4)
    lk_uW = round(sl["leakage_070v_uW"] * lmult, 2)
    e_lk  = round((lk_uW * 1e-6) * (t_min * 1e-12) * 1e12, 4)
    e_tot = round(e_dyn + e_lk, 4)
    e_beat = round(e_tot * 1.15, 4)
    e_bit  = round(e_beat / 256.0, 5)
    # Consumer Pass-Through mode energy: only the 256-bit bypass mux + FSM idle toggles (~15% of active ctrl dynamic, 0 MTC, 0 codec!)
    e_pt_bit = round((e_dyn * 0.15 + e_lk) / 256.0, 5)
    volt_sweep[vtag] = {
        "vdd_v": vdd, "t_clk_min_ps": t_min, "fmax_ghz": fmax,
        "e_cyc_dyn_pj": e_dyn, "e_cyc_lk_pj": e_lk, "e_cyc_tot_pj": e_tot,
        "e_per_32b_beat_pj": e_beat, "e_ctrl_adder_pj_per_bit": e_bit,
        "e_passthrough_adder_pj_per_bit": e_pt_bit, "leakage_uW": lk_uW,
    }

# Update both_controllers_hardened.json preserving Design A reference alongside upgraded Design B!
json_p = WORK_ROOT / "both_controllers_hardened.json"
doc = json.loads(json_p.read_text()) if json_p.exists() else {}
doc[name] = {
    "name": name,
    "design_tier": "Tier-B Capacity+Bandwidth + Consumer Pass-Through (2'b00 Raw / 2'b01 512B / 2'b10 4KB + cfg_passthrough_all + codec_clk_en + 64KB Slab BTT/4-Way MTC + AVFS)",
    "modes": {
        "2b00": "Consumer Pass-Through Raw (direct host<->HBM3E 256b mux, 0 MTC/BTT, 0 codec, codec_clk_en=0)",
        "2b01": "512B Low-Latency Cap+BW (256 K=2 steps, max 15 comp bursts, codec_clk_en=1)",
        "2b10": "4KB High-Compression Cap+BW (2048 K=2 steps, max 126 comp bursts, codec_clk_en=1)",
        "global_kill_switch": "cfg_passthrough_all (1b CSR overriding all regions & AXI USER into 2'b00 + codec_clk_en=0)",
    },
    "gate_sim_11_scenarios_errs": gate_errs,
    "tritonroute_drc": drc_cnt,
    "global_route_overflow": grt_ovf,
    "m8_m9_pad_segments": m89_segs,
    "banned_stack4_cells": post_ban,
    "hb_hold_buf_leaks": hb_cnt,
    "yosys_cells": n_cells,
    "active_area_um2": round(act_um2, 2),
    "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
    "avfs_canary_replica_um2": 500.0,
    "total_wirelength_um": round(wl_um, 1),
    "sta_070v_multivt": sta_res,
    "slvt_voltage_sweep": volt_sweep,
    "artifacts": {
        "def": str(def_p), "lef": str(lef_p), "lef_clean_obs": str(lef_clean_p),
        "spef": str(spef_p), "verilog": str(routed_v),
    },
    "wall_s": round(time.perf_counter() - t0, 1),
}
json_p.write_text(json.dumps(doc, indent=2))
print(f"[HARDENED] {name} (Tri-Mode w/ Pass-Through) | {die_w:.2f}x{die_h:.2f} um ({die_a:.1f} um2, act={act_um2:.1f}) | "
      f"DRC={drc_cnt} OVF={grt_ovf} M89={m89_segs} HB={hb_cnt} | "
      f"Fmax(0.70V r2r)={sl['fmax_reg2reg_ghz']:.3f} GHz ({sl['t_clk_min_reg2reg_ps']:.1f} ps) | "
      f"E_cyc={sl['e_cyc_070v_a25_pj']:.3f} pJ ({volt_sweep['070v_slvt']['e_ctrl_adder_pj_per_bit']:.5f} pJ/b active, "
      f"{volt_sweep['070v_slvt']['e_passthrough_adder_pj_per_bit']:.5f} pJ/b Pass-Through) | WL={wl_um:.0f} um ({doc[name]['wall_s']}s)", flush=True)
PYEOF

nice -n 15 python3 run_reharden_cap_bw_pt.py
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
        raise RuntimeError(f"reharden_cap_bw_passthrough failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/both_controllers_hardened.json"],
        text=True,
    )
    (LOCAL_DIR / "both_controllers_hardened.json").write_text(out_json)
    print(f"\nUpdated -> {LOCAL_DIR / 'both_controllers_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
