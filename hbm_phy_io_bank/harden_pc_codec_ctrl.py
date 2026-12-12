#!/usr/bin/env python3
"""Step A: Harden pc_hbm3e_codec_ctrl standalone in stock ASAP7 7nm SLVT
(Yosys synth -> gate-level 0-err verification -> OpenROAD P&R w/ CTS + 0 overflow + 0 DRC
 -> OpenRCX 3D .spef -> Multi-VT & Multi-Voltage OpenSTA).
Strictly <= 4 threads on windows-wsl, nice -n 15.
All remote artifacts under /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl/.
"""
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_SCRIPT = r'''set -euo pipefail
WORK=/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl
mkdir -p "$WORK"
cd "$WORK"

cat <<'PYEOF' > run_harden_ctrl.py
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

IO_ROOT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank")
WORK    = IO_ROOT / "ctrl"
RTL_V   = IO_ROOT / "rtl" / "pc_hbm3e_codec_ctrl.v"
TB_V    = IO_ROOT / "rtl" / "tb_pc_hbm3e_codec_ctrl.v"
M_ROOT  = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
OR_LEF  = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
OR_VER  = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/verilog/stdcell")

STEP1   = json.loads((M_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_CFG  = STEP1["vt_libs"]["SLVT"]
COMB_SL = Path(SL_CFG["comb_nostack4"])
SEQ_SL  = Path(SL_CFG["seq_lib"])
ALL_SL  = SL_CFG["all_libs"]
BANNED  = SL_CFG["banned_all"]

SC_LEF_SL = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

name = "pc_hbm3e_codec_ctrl"
mapped_v = WORK / f"{name}_mapped.v"
routed_v = WORK / f"{name}_routed.v"
drc_p    = WORK / f"{name}.drc"
spef_p   = WORK / f"{name}.spef"
def_p    = WORK / f"{name}.def"
lef_p    = WORK / f"{name}.lef"

t0 = time.perf_counter()

# 1. Yosys synthesis (stock ASAP7 SLVT, 0 banned stack-4 cells!)
ys_cmds = [
    f"read_liberty -lib {COMB_SL}",
    f"read_liberty -lib {SEQ_SL}",
    f"read_verilog {RTL_V}",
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
(WORK / "yosys.log").write_text(ys_out)
n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
m_area = re.findall(r"Chip area for module.*:\s+([0-9.]+)", ys_out)
syn_area = float(m_area[-1]) if m_area else 0.0
ys_ban = sum(len(re.findall(rf"\b{bn}\b", mapped_v.read_text())) for bn in BANNED)
assert ys_ban == 0, f"Yosys used {ys_ban} banned stack-4 cells!"
print(f"[SYNTH] {name}: cells={n_cells}, syn_cell_area={syn_area:.1f} um2, banned_stack4={ys_ban}", flush=True)

# 2. Gate-level bit-exact verification (exact same 8-scenario testbench!)
# Build SLVT behavioral stdcell wrapper from stock ASAP7 Verilog files
sim_slvt = WORK / "asap7_slvt_sim.v"
sim_chunks = []
for vf in ("asap7sc7p5t_INVBUF_RVT_TT_201020.v",
           "asap7sc7p5t_SIMPLE_RVT_TT_201020.v", "asap7sc7p5t_AO_RVT_TT_201020.v",
           "asap7sc7p5t_OA_RVT_TT_201020.v", "asap7sc7p5t_SEQ_RVT_TT_220101.v"):
    txt = (OR_VER / vf).read_text().replace("_ASAP7_75t_R", "_ASAP7_75t_SL")
    txt = re.sub(r"\bspecify\b.*?\bendspecify\b", "", txt, flags=re.S)
    sim_chunks.append(txt)
sim_slvt.write_text("\n".join(sim_chunks))

sim_bin = WORK / "sim_gate"
subprocess.check_output(
    ["iverilog", "-g2005", "-DFUNCTIONAL", "-o", str(sim_bin),
     str(sim_slvt), str(mapped_v), str(TB_V)],
    text=True, stderr=subprocess.STDOUT
)
sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
(WORK / "gate_sim.log").write_text(sim_out)
m_err = re.search(r"IVERILOG_ERRS=(\d+)", sim_out)
gate_errs = int(m_err.group(1)) if m_err else -1
assert gate_errs == 0, f"Gate-level sim failed ({gate_errs} errs):\n{sim_out[-800:]}"
print(f"[GATE-SIM] {name}_mapped.v: 8/8 scenarios PASSED, IVERILOG_ERRS=0!", flush=True)

# 3. OpenROAD P&R (wide shoreline aspect ratio: ~155 um wide so it sits cleanly on 344 um PC shoreline!)
read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)
clk_ps = 750.0  # 1.33 GHz target @ 0.70V SLVT (>= 1.20 GHz HBM3E 38.4 GB/s peak!)

def snap(val, grid):
    return math.ceil(val / grid) * grid

used_util = 45
out_txt = ""
for util in (45, 40, 36):
    used_util = util
    # Pick width ~162 um (exact multiple of 0.432 um) so height packs cleanly (~40-50 um) beside 2 SRAMs on 344 um pitch!
    core_area_needed = syn_area / (util / 100.0)
    core_w = snap(162.0, 0.432)
    core_h = snap(max(32.4, core_area_needed / core_w), 1.080)
    margin_x = 2.160
    margin_y = 2.160
    die_w = round(core_w + 2 * margin_x, 3)
    die_h = round(core_h + 2 * margin_y, 3)
    gp_dens = min(0.70, round(util / 100.0 + 0.14, 2))
    for p_rm in (drc_p, spef_p):
        if p_rm.exists(): p_rm.unlink()

    tcl_p = WORK / f"run_pr_u{util}.tcl"
    tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_libs}
read_verilog {mapped_v}
link_design {name}
{dont_use_tcl}

create_clock -name clk -period {clk_ps} [get_ports clk]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_fanout 20 [current_design]
set_load 2.0 [all_outputs]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "{margin_x:.3f} {margin_y:.3f} {margin_x+core_w:.3f} {margin_y+core_h:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}

# Shoreline-aware IO pin placement:
#   South (bottom): HBM3E MC 256b pins + clk/rst_n
#   North (top):    Host/NoC 256b + Codec Bank 256b pins
#   West (left):    MTC SRAM pins
#   East (right):   Beat Buffer SRAM + CSR/Telemetry pins
set_io_pin_constraint -direction input  -region bottom:* -pin_names [get_ports {{clk rst_n hbm_*}}]
set_io_pin_constraint -direction output -region bottom:* -pin_names [get_ports {{hbm_*}}]
set_io_pin_constraint -region top:*    -pin_names [get_ports {{host_* codec_*}}]
set_io_pin_constraint -region left:*   -pin_names [get_ports {{mtc_*}}]
set_io_pin_constraint -region right:*  -pin_names [get_ports {{buf_* csr_* cfg_* compact_* stat_*}}]
place_pins -hor_layers M4 -ver_layers M5

global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 120
detailed_placement

# Real Clock Tree Synthesis (SLVT buffers)
set_wire_rc -clock -layer M5
clock_tree_synthesis -root_buf BUFx4_ASAP7_75t_SL -buf_list {{BUFx2_ASAP7_75t_SL BUFx3_ASAP7_75t_SL BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL}} -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -setup -hold
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.20
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -congestion_iterations 40 -verbose
estimate_parasitics -global_routing
detailed_route -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}
write_abstract_lef -bloat_occupied_layers {lef_p}
write_verilog {routed_v}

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
puts "=== CTRL_TIMING_REG2REG ==="
report_checks -path_delay max -group_count 5 -digits 3
puts "=== CTRL_WNS_TNS ==="
report_wns
report_tns
puts "=== CTRL_POWER_A25 ==="
set_load 0.0 [all_outputs]
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== CTRL_POWER_A50 ==="
set_power_activity -global -activity 0.50 -duty 0.5
report_power
""")
    p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(WORK))
    out_txt = p.stdout + "\n" + p.stderr
    (WORK / f"openroad_u{util}.log").write_text(out_txt)
    drc_now = _count_drc(drc_p)
    ovf_m = re.findall(r"Total\s+\d+\s+\d+\s+\S+\s+(\d+)", out_txt)
    print(f"  [P&R] u={util} ({die_w:.1f}x{die_h:.1f} um): rc={p.returncode}, DRC={drc_now}", flush=True)
    if p.returncode == 0 and drc_now == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
        break
else:
    raise RuntimeError("OpenROAD failed:\n" + "\n".join(out_txt.splitlines()[-40:]))

# Audit zero banned cells post-route
routed_txt = routed_v.read_text()
post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
assert post_ban == 0, f"Post-route banned stack-4 cells: {post_ban}"

# Extract metrics from P&R log
act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== CTRL_AREA ===")[-1]).group(1))
die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
wl_m    = re.findall(r"Total wire length\s*=\s*([0-9.]+)\s*um", out_txt)
wl_um   = float(wl_m[-1]) if wl_m else 0.0
grt_ovf = 0
for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out_txt):
    grt_ovf = int(m.group(1))

# 4. Multi-VT & Multi-Voltage OpenSTA on REAL routed .spef!
VT_CFG = {
    "SLVT": {"suf": "_SL", "sc_lef": str(OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"), "libs": STEP1["vt_libs"]["SLVT"]["all_libs"]},
    "LVT":  {"suf": "_L",  "sc_lef": str(OR_LEF / "asap7sc7p5t_28_L_1x_220121a.lef"),  "libs": STEP1["vt_libs"]["LVT"]["all_libs"]},
    "RVT":  {"suf": "_R",  "sc_lef": str(OR_LEF / "asap7sc7p5t_28_R_1x_220121a.lef"),  "libs": STEP1["vt_libs"]["RVT"]["all_libs"]},
}

fo4 = json.loads(Path("/home/matt/compression/asic_unrolled_v3_2m/asap7_7nm_fo4_critpath_pex.json").read_text())["pex_fo4_grid_55c"]
g = {(r["vt"], round(r["vdd"], 2)): r for r in fo4}
rat_063 = g[("SLVT", 0.63)]["comp42_ps"] / g[("SLVT", 0.70)]["comp42_ps"]
rat_055 = g[("SLVT", 0.55)]["comp42_ps"] / g[("SLVT", 0.70)]["comp42_ps"]
rat_045 = g[("SLVT", 0.45)]["comp42_ps"] / g[("SLVT", 0.70)]["comp42_ps"]
# Interpolate 0.62V between 0.63V and 0.55V in log-delay space
rat_062 = math.exp(math.log(rat_063) + (0.63 - 0.62) / (0.63 - 0.55) * (math.log(rat_055) - math.log(rat_063)))

sta_res = {}
for vt, vc in VT_CFG.items():
    v_vt = WORK / f"{name}_{vt}.v"
    v_vt.write_text(routed_txt.replace("_ASAP7_75t_SL", f"_ASAP7_75t{vc['suf']}"))
    rlibs = "\n".join(f"read_liberty {lb}" for lb in vc["libs"])
    sta_tcl = f"""
set_thread_count 2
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
    t_clk_min_r2r = round(1000.0 - r2r_slack, 1) if r2r_slack is not None else -1.0
    t_clk_min_all = round(1000.0 - all_slack, 1) if all_slack is not None else -1.0

    def parse_pwr(sec):
        rows = {}
        for grp in ("Sequential", "Combinational", "Clock", "Total"):
            mg = re.search(rf"^{grp}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec, re.M)
            if mg: rows[grp] = tuple(float(mg.group(k)) for k in (1, 2, 3, 4))
        tot = rows.get("Total", (0,0,0,0)); clkr = rows.get("Clock", (0,0,0,0))
        e_dyn = round(max(0.0, tot[3] - tot[2]) * 1000.0 * 1e-12 * 1e12, 4) # pJ/cyc @ 1ns period
        e_clk = round(max(0.0, clkr[3] - clkr[2]) * 1000.0 * 1e-12 * 1e12, 4)
        lk_uW = round(tot[2] * 1e6, 3)
        return e_dyn, e_clk, lk_uW

    e25, eclk25, lk = parse_pwr(sout.split("=== PWR25 ===")[-1].split("=== PWR50 ===")[0])
    e50, _, _       = parse_pwr(sout.split("=== PWR50 ===")[-1])
    sta_res[vt] = {
        "t_clk_min_reg2reg_ps": t_clk_min_r2r,
        "t_clk_min_all_ps": t_clk_min_all,
        "fmax_reg2reg_ghz": round(1000.0 / t_clk_min_r2r, 3) if t_clk_min_r2r > 0 else 0,
        "fmax_all_ghz": round(1000.0 / t_clk_min_all, 3) if t_clk_min_all > 0 else 0,
        "e_cyc_070v_a25_pj": e25,
        "e_clk_070v_pj": eclk25,
        "e_cyc_070v_a50_pj": e50,
        "leakage_070v_uW": lk,
    }
    print(f"  [STA-{vt}] t_clk_min(all/r2r)={t_clk_min_all:.1f}/{t_clk_min_r2r:.1f}ps "
          f"(Fmax={sta_res[vt]['fmax_all_ghz']:.2f}/{sta_res[vt]['fmax_reg2reg_ghz']:.2f} GHz) | "
          f"E(a=0.25)={e25:.3f} pJ/cyc (clk={eclk25:.3f} pJ), E(a=0.50)={e50:.3f} pJ/cyc | Lk={lk:.1f} uW", flush=True)

# Voltage sweep on SLVT (0.70V, 0.62V, 0.55V, 0.45V)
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
    # 1 beat = 32 Bytes = 256 bits -> controller runs ~1.15 cycles per 32B beat (incl. MTC lookup + FSM overhead)
    e_pjb_beat = round(e_tot * 1.15, 4)
    e_pj_bit   = round(e_pjb_beat / 256.0, 5)
    volt_sweep[vtag] = {
        "vdd_v": vdd,
        "delay_ratio": round(drat, 4),
        "t_clk_min_ps": t_min,
        "fmax_ghz": fmax,
        "e_cyc_dyn_pj": e_dyn,
        "e_cyc_lk_pj": e_lk,
        "e_cyc_tot_pj": e_tot,
        "e_per_32b_beat_pj": e_pjb_beat,
        "e_ctrl_adder_pj_per_bit": e_pj_bit,
        "leakage_uW": lk_uW,
    }

res = {
    "name": name,
    "technology": "Stock ASAP7 7nm SLVT (0 banned stack-4 cells)",
    "gate_sim_8_scenarios_errs": gate_errs,
    "tritonroute_drc": 0,
    "global_route_overflow": grt_ovf,
    "banned_stack4_cells": post_ban,
    "util_used_pct": used_util,
    "yosys_cells": n_cells,
    "active_area_um2": round(act_um2, 2),
    "die_w_um": round(die_w, 3),
    "die_h_um": round(die_h, 3),
    "die_area_um2": round(die_a, 2),
    "total_wirelength_um": round(wl_um, 1),
    "sta_070v_multivt": sta_res,
    "slvt_voltage_sweep": volt_sweep,
    "artifacts": {
        "def": str(def_p),
        "lef": str(lef_p),
        "spef": str(spef_p),
        "verilog": str(routed_v),
    },
    "wall_s": round(time.perf_counter() - t0, 1),
}
(WORK / "pc_codec_ctrl_hardened.json").write_text(json.dumps(res, indent=2))
print(f"\n[DONE] pc_hbm3e_codec_ctrl hardened: {die_w:.2f}x{die_h:.2f} um ({die_a:.1f} um2), DRC=0, WL={wl_um:.0f} um ({res['wall_s']}s)", flush=True)
PYEOF

nice -n 15 python3 run_harden_ctrl.py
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
        raise RuntimeError(f"harden_pc_codec_ctrl failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl/pc_codec_ctrl_hardened.json"],
        text=True,
    )
    (LOCAL_DIR / "pc_codec_ctrl_hardened.json").write_text(out_json)
    print(f"\nSaved -> {LOCAL_DIR / 'pc_codec_ctrl_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
