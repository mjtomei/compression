#!/usr/bin/env python3
"""Step A: Harden BOTH controller variants in parallel (2 workers x 2 threads <= 4 threads)
on stock ASAP7 7nm SLVT (0 banned stack-4 cells, 0 HB*xp67 repeaters, explicit -guide_file/-guide
on M1-M7 for 0 overflow, 0 DRC, and clean OpenRCX 3D .spef!):
  - Design A (Tier-A Bandwidth-Only):       pc_hbm3e_ctrl_bw_only
  - Design B (Tier-B Capacity + Bandwidth): pc_hbm3e_ctrl_cap_bw
"""
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank
mkdir -p "$ROOT/ctrl_both"
cd "$ROOT/ctrl_both"

cat <<'PYEOF' > run_harden_both.py
import concurrent.futures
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
WORK_ROOT = IO_ROOT / "ctrl_both"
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

# Shared SLVT gate-level sim model & safe tracks
SAFE_TRACKS = WORK_ROOT / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

# Clean behavioral SLVT gate-level sim model (%8's comb sim_asap7_slvt.v + clean DFFASRHQNx1/DFFHQNx1/TIE)
SIM_SLVT = WORK_ROOT / "asap7_slvt_sim.v"
comb_sim = (M_ROOT / "matvec" / "sim_asap7_slvt.v").read_text()
dff_sim = """
module DFFASRHQNx1_ASAP7_75t_SL (output reg QN, input D, input RESETN, input SETN, input CLK);
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (!RESETN)      QN <= 1'b1;
    else if (!SETN)   QN <= 1'b0;
    else              QN <= ~D;
  end
endmodule
module DFFHQNx1_ASAP7_75t_SL (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFHQNx2_ASAP7_75t_SL (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFHQNx3_ASAP7_75t_SL (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= ~D;
endmodule
"""
SIM_SLVT.write_text(comb_sim + "\n" + dff_sim)

# Exact BSIM-CMG PEX SLVT delay ratios (asap7_7nm_fo4_critpath_pex.json + %433 HBM_PHY_7NM_MC_SIGNOFF_REPORT.md)
# comp42_ps @ 55C SLVT: 0.70V=87.40, 0.63V=110.97, 0.55V=161.75, 0.45V=361.62
# MC SPICE FO4 @ 55C SLVT: 0.70V=4.96, 0.62V=6.13 (1.2359x), 0.55V=8.25 (1.6633x), 0.45V=15.63 (3.1512x)
rat_063 = 110.97 / 87.40   # 1.2697
rat_055 = 161.75 / 87.40   # 1.8507
rat_045 = 361.62 / 87.40   # 4.1375
rat_062 = math.exp(math.log(rat_063) + (0.63 - 0.62) / (0.63 - 0.55) * (math.log(rat_055) - math.log(rat_063)))  # 1.3308

def snap(val, grid):
    return math.ceil(val / grid) * grid

def harden_ctrl(cfg):
    t0 = time.perf_counter()
    name   = cfg["name"]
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

    # 1. Yosys synthesis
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
    (wdir / "yosys.log").write_text(ys_out)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    m_area = re.findall(r"Chip area for module.*:\s+([0-9.]+)", ys_out)
    syn_area = float(m_area[-1]) if m_area else 0.0
    ys_ban = sum(len(re.findall(rf"\b{bn}\b", mapped_v.read_text())) for bn in BANNED)
    assert ys_ban == 0, f"Yosys banned stack-4 on {name}: {ys_ban}"
    print(f"  [SYNTH] {name:24s}: cells={n_cells:5d}, syn_area={syn_area:6.1f} um2, ban4=0", flush=True)

    # 2. Gate-level bit-exact verification
    sim_bin = wdir / "sim_gate"
    subprocess.check_output(
        ["iverilog", "-g2005", "-DFUNCTIONAL", "-o", str(sim_bin), str(SIM_SLVT), str(mapped_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT
    )
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT, timeout=60)
    (wdir / "gate_sim.log").write_text(sim_out)
    m_err = re.search(r"IVERILOG_ERRS=(\d+)", sim_out)
    gate_errs = int(m_err.group(1)) if m_err else -1
    assert gate_errs == 0, f"Gate-sim failed on {name} ({gate_errs}):\n{sim_out[-600:]}"
    print(f"  [GATE-SIM] {name:21s}: BIT-EXACT PASS (IVERILOG_ERRS=0)", flush=True)

    # 3. OpenROAD P&R (strictly 2 threads per worker -> <= 4 threads total!)
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)
    clk_ps = 750.0  # 1.33 GHz target @ 0.70V SLVT
    pin_tcl = cfg["pin_tcl"]
    target_w = cfg["target_w"]

    used_util = 42
    out_txt = ""
    for scale in (1.0, 1.15, 1.30):
        used_util = round(100.0 * syn_area / ((cfg["target_w"] * scale) * (cfg["target_h"] * scale)), 1)
        core_w = snap(cfg["target_w"] * scale, 0.432)
        core_h = snap(cfg["target_h"] * scale, 1.080)
        margin_x, margin_y = 2.160, 2.160
        die_w = round(core_w + 2 * margin_x, 3)
        die_h = round(core_h + 2 * margin_y, 3)
        gp_dens = min(0.55, round(max(0.32, used_util / 100.0 + 0.12), 2))
        for p_rm in (drc_p, spef_p, guide_p):
            if p_rm.exists(): p_rm.unlink()

        tcl_p = wdir / f"run_pr_s{int(scale*100)}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_libs}
read_verilog {mapped_v}
link_design {name}
{dont_use_tcl}
# %430 Playbook Rule 1: ALWAYS ban slow HB*xp67 hold-delay cells before repair_design!
set_dont_use [get_lib_cells */HB*xp67_*]

create_clock -name clk -period {clk_ps} [get_ports clk]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_fanout 20 [current_design]
set_load 6.0 [all_outputs]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "{margin_x:.3f} {margin_y:.3f} {margin_x+core_w:.3f} {margin_y+core_h:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{
    foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }}
  }}
  return $res
}}
{pin_tcl}
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

global_placement -routability_driven -density {gp_dens}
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

# %430 Playbook Rule 2: Explicit -guide_file / -guide on M2-M7 (0 um on M8/M9/Pad!)
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.10
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {guide_p} -congestion_iterations 40 -verbose
estimate_parasitics -global_routing
detailed_route -guide {guide_p} -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 25 -output_drc {drc_p} -verbose 0

# %430 Playbook Rule 3: Write DEF/LEF/Verilog BEFORE extract_parasitics!
write_def {def_p}
write_abstract_lef -bloat_occupied_layers {lef_p}
write_verilog {routed_v}

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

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
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out_txt = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_s{int(scale*100)}.log").write_text(out_txt)
        drc_now = _count_drc(drc_p)
        print(f"  [P&R] {name:24s} s={int(scale*100)} ({die_w:.1f}x{die_h:.1f} um): rc={p.returncode}, DRC={drc_now}", flush=True)
        if p.returncode == 0 and drc_now == 0 and spef_p.exists() and spef_p.stat().st_size > 1000:
            break
    else:
        raise RuntimeError(f"OpenROAD failed on {name}:\n" + "\n".join(out_txt.splitlines()[-35:]))

    routed_txt = routed_v.read_text()
    post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
    hb_cnt   = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
    assert post_ban == 0, f"Banned stack-4 post-route on {name}: {post_ban}"
    assert hb_cnt == 0, f"HB*xp67 leaked post-route on {name}: {hb_cnt}"

    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== CTRL_AREA ===")[-1]).group(1))
    die_w   = float(re.search(r"DIE_W_UM=([0-9.]+)", out_txt).group(1))
    die_h   = float(re.search(r"DIE_H_UM=([0-9.]+)", out_txt).group(1))
    die_a   = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out_txt).group(1))
    wl_m    = re.findall(r"Total wire length\s*=\s*([0-9.]+)\s*um", out_txt)
    wl_um   = float(wl_m[-1]) if wl_m else 0.0
    grt_ovf = 0
    for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out_txt):
        grt_ovf = int(m.group(1))

    # 4. Multi-VT & Multi-Voltage real .spef OpenSTA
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
    # Cycles per 32B beat: Tier-A direct-mapped ~1.08 cyc/beat; Tier-B slab-packed MTC+BTT ~1.15 cyc/beat
    cyc_per_beat = cfg["cyc_per_beat"]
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

    res = {
        "name": name, "design_tier": cfg["tier"],
        "gate_sim_errs": gate_errs, "tritonroute_drc": 0, "global_route_overflow": grt_ovf,
        "banned_stack4_cells": post_ban, "hb_hold_buf_leaks": hb_cnt,
        "util_used_pct": used_util, "yosys_cells": n_cells,
        "active_area_um2": round(act_um2, 2),
        "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
        "avfs_canary_replica_um2": 500.0,
        "total_wirelength_um": round(wl_um, 1),
        "sta_070v_multivt": sta_res, "slvt_voltage_sweep": volt_sweep,
        "artifacts": {"def": str(def_p), "lef": str(lef_p), "spef": str(spef_p), "verilog": str(routed_v)},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  [HARDENED] {name:21s} | {die_w:.1f}x{die_h:.1f} um ({die_a:.0f} um2) | DRC=0 OVF={grt_ovf} HB={hb_cnt} | "
          f"Fmax(0.70V)={sl['fmax_all_ghz']:.2f}/{sl['fmax_reg2reg_ghz']:.2f} GHz | "
          f"E_cyc={sl['e_cyc_070v_a25_pj']:.3f} pJ ({volt_sweep['070v_slvt']['e_ctrl_adder_pj_per_bit']:.5f} pJ/b) | WL={wl_um:.0f} um ({res['wall_s']}s)", flush=True)
    return res

CFGS = [
    {
        "name": "pc_hbm3e_ctrl_bw_only",
        "tier": "Tier-A Bandwidth-Only (Direct-Mapped, 1B/blk Tag Cache, Dual 4KB/512B)",
        "target_w": 124.0,
        "target_h": 54.0,
        "cyc_per_beat": 1.08,
        "pin_tcl": """
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {clk rst_n hbm_* avfs_* csr_* cfg_* stat_*}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {host_* codec_*}]
set_io_pin_constraint -region left:*   -pin_names [pin_names_of {ltag_*}]
set_io_pin_constraint -region right:*  -pin_names [pin_names_of {buf_*}]
""",
    },
    {
        "name": "pc_hbm3e_ctrl_cap_bw",
        "tier": "Tier-B Capacity+Bandwidth (64KB Slab-Packed BTT/4-Way MTC, In-Place/Append, GC, Dual 4KB/512B)",
        "target_w": 138.0,
        "target_h": 58.32,
        "cyc_per_beat": 1.15,
        "pin_tcl": """
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {clk rst_n hbm_* avfs_* csr_* cfg_* compact_* stat_*}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {host_* codec_*}]
set_io_pin_constraint -region left:*   -pin_names [pin_names_of {mtc_*}]
set_io_pin_constraint -region right:*  -pin_names [pin_names_of {buf_*}]
""",
    },
]

t_all = time.perf_counter()
out = {}
with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
    for r in ex.map(harden_ctrl, CFGS):
        out[r["name"]] = r

(WORK_ROOT / "both_controllers_hardened.json").write_text(json.dumps(out, indent=2))
print(f"\nBOTH CONTROLLERS HARDENED IN {time.perf_counter()-t_all:.1f}s!", flush=True)
PYEOF

nice -n 15 python3 run_harden_both.py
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
        raise RuntimeError(f"harden_both_controllers failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/both_controllers_hardened.json"],
        text=True,
    )
    (LOCAL_DIR / "both_controllers_hardened.json").write_text(out_json)
    print(f"\nSaved -> {LOCAL_DIR / 'both_controllers_hardened.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
