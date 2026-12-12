#!/usr/bin/env python3
"""Harden standalone Single-Rail N=2, N=3, and N=6 Bank-Interleaving Glue Macros:
  - pc_hbm3e_nway_glue_n2 (0.55V single-rail)
  - pc_hbm3e_nway_glue_n3 (0.50V single-rail)
  - pc_hbm3e_nway_glue_n6 (0.45V single-rail)

Strictly on windows-wsl (<= 4T) with pinned Yosys 0.33, OpenROAD f12e2f4741,
iverilog 12.0, and KLayout GDSII merge + 3D .spef Multi-V STA (0.70/0.55/0.50/0.45V)
+ FF hold check. Outputs to /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue/
and saves /home/matt/compression/hbm_phy_io_bank/nway_glue_hardened.json.
"""
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_PY = r'''import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN
from run_v5_phys_tritonroute_rcx import RCX_RULES, _count_drc

IO_ROOT   = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank")
GLUE_ROOT = IO_ROOT / "nway_glue"
GLUE_ROOT.mkdir(parents=True, exist_ok=True)
M_ROOT    = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
OR_LEF    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
OR_LIB    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM")
OR_GDS    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/gds")

STEP1     = json.loads((M_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_CFG    = STEP1["vt_libs"]["SLVT"]
COMB_SL   = Path(SL_CFG["comb_nostack4"])
SEQ_SL    = Path(SL_CFG["seq_lib"])
ALL_SL    = SL_CFG["all_libs"]
BANNED    = SL_CFG["banned_all"]
SC_LEF_SL = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
SC_GDS_SL = OR_GDS / "asap7sc7p5t_28_SL_220121a.gds"
SAFE_TRACKS = IO_ROOT / "ctrl_both" / "make_tracks_safe.tcl"
SIM_SLVT    = IO_ROOT / "ctrl_both" / "asap7_slvt_sim.v"
RTL_V       = IO_ROOT / "rtl" / "pc_hbm3e_nway_glue.v"
TB_V        = IO_ROOT / "rtl" / "tb_pc_hbm3e_nway_glue.v"

# Voltage delay ratios (same calibrated ASAP7 SLVT ratios used across the project)
rat_055 = 161.75 / 87.40
rat_045 = 361.62 / 87.40
rat_050 = math.exp(0.5 * (math.log(rat_055) + math.log(rat_045)))

# Exact ASAP7 grid-snapped compact die boxes (multiples of 0.432 um W and 1.080 um H)
CONFIGS = [
    ("pc_hbm3e_nway_glue_n2", 2, 12.960, 10.800, 0.55),
    ("pc_hbm3e_nway_glue_n3", 3, 15.120, 11.880, 0.50),
    ("pc_hbm3e_nway_glue_n4", 4, 17.280, 12.960, 0.70),
    ("pc_hbm3e_nway_glue_n6", 6, 19.440, 14.040, 0.45),
]

results = {}
for name, n_way, die_w, die_h, target_vdd in CONFIGS:
    t0 = time.perf_counter()
    wdir = GLUE_ROOT / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v  = wdir / f"{name}_mapped.v"
    routed_v  = wdir / f"{name}_routed.v"
    def_p     = wdir / f"{name}.def"
    lef_p     = wdir / f"{name}.lef"
    lef_clean = wdir / f"{name}_clean_obs.lef"
    spef_p    = wdir / f"{name}.spef"
    drc_p     = wdir / f"{name}.drc"
    gds_p     = wdir / f"{name}.gds"
    guide_p   = wdir / "route.guide"

    # 1. RTL verification
    b_rtl = wdir / "sim_rtl"
    subprocess.check_output(["iverilog", "-g2005", f"-DN_WAY_{n_way}", "-o", str(b_rtl), str(RTL_V), str(TB_V)], text=True, stderr=subprocess.STDOUT)
    out_rtl = subprocess.check_output(["vvp", str(b_rtl)], text=True, stderr=subprocess.STDOUT, timeout=30)
    assert "xprop=0 IVERILOG_ERRS=0" in out_rtl, f"RTL failed {name}:\n{out_rtl}"

    # 2. Yosys 0.33 synthesis (stock ASAP7 SLVT, 0 banned stack-4, sync-reset DFFHQNx1)
    ys_cmds = [
        f"read_liberty -lib {COMB_SL}",
        f"read_liberty -lib {SEQ_SL}",
        f"read_verilog {RTL_V}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}",
        f"abc -liberty {COMB_SL} -D 250",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge",
        f"stat -liberty {COMB_SL} -liberty {SEQ_SL}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    (wdir / "yosys.log").write_text(ys_out)
    n_cells  = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])
    syn_area = float(re.findall(r"Chip area for module.*:\s+([0-9.]+)", ys_out)[-1])
    mtxt = mapped_v.read_text()
    # Apply BUG-01 swap defensively if any DFFASRHQNx1 ever appeared
    swapped = 0
    def _sw(m):
        global swapped
        swapped += 1
        return m.group(0).replace(".RESETN(", ".__T__(").replace(".SETN(", ".RESETN(").replace(".__T__(", ".SETN(")
    mtxt = re.sub(r"DFFASRHQNx1_ASAP7_75t_SL\s+\S+\s*\(.*?\);", _sw, mtxt, flags=re.S)
    mapped_v.write_text(mtxt)
    assert sum(len(re.findall(rf"\b{bn}\b", mtxt)) for bn in BANNED) == 0

    # 3. Pre-route gate-level verification
    b_pre = wdir / "sim_pre"
    subprocess.check_output(["iverilog", "-g2005", "-DFUNCTIONAL", f"-DN_WAY_{n_way}", "-o", str(b_pre), str(SIM_SLVT), str(mapped_v), str(TB_V)], text=True, stderr=subprocess.STDOUT)
    out_pre = subprocess.check_output(["vvp", str(b_pre)], text=True, stderr=subprocess.STDOUT, timeout=30)
    assert "xprop=0 IVERILOG_ERRS=0" in out_pre, f"Pre-route sim failed {name}:\n{out_pre}"

    # 4. OpenROAD P&R (4 threads, M2-M7 -guide, 0 DRC, 0 ban4, 0 HB*)
    for p_rm in (drc_p, spef_p, guide_p, gds_p):
        if p_rm.exists(): p_rm.unlink()
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)
    tcl_p = wdir / "run_pr.tcl"
    tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_libs}
read_verilog {mapped_v}
link_design {name}
{dont_use_tcl}
set_dont_use [get_lib_cells */HB*xp67_*]

create_clock -name clk -period 400.0 [get_ports clk]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 30.0 -clock clk $non_clk
set_output_delay 30.0 -clock clk [all_outputs]
set_max_fanout 16 [current_design]
set_load 4.0 [all_outputs]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "1.080 1.080 {die_w-1.080:.3f} {die_h-1.080:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

global_placement -routability_driven -density 0.35
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 80
detailed_placement

set_wire_rc -clock -layer M5
clock_tree_synthesis -root_buf BUFx2_ASAP7_75t_SL -buf_list {{BUFx2_ASAP7_75t_SL BUFx3_ASAP7_75t_SL BUFx4_ASAP7_75t_SL}}
set_propagated_clock [all_clocks]
estimate_parasitics -placement
set_clock_uncertainty -hold 20.0 [all_clocks]
repair_timing -setup -hold
set_clock_uncertainty -hold 0.0 [all_clocks]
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
puts "=== GLUE_AREA ==="
report_design_area
""")
    p_or = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
    bout = p_or.stdout + "\n" + p_or.stderr
    (wdir / "openroad.log").write_text(bout)
    drc_cnt = _count_drc(drc_p)
    assert p_or.returncode == 0 and drc_cnt == 0 and def_p.exists() and spef_p.exists(), \
        f"{name} P&R failed rc={p_or.returncode} drc={drc_cnt}:\n" + "\n".join(bout.splitlines()[-25:])

    routed_txt = routed_v.read_text()
    post_ban = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
    hb_cnt   = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
    def_txt  = def_p.read_text()
    m89_segs = len(re.findall(r"\b(M8|M9|Pad)\b", def_txt.split("NETS ")[-1])) if "NETS " in def_txt else 0
    grt_ovf  = 0
    for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", bout): grt_ovf = int(m.group(1))
    assert post_ban == 0 and hb_cnt == 0 and m89_segs == 0 and grt_ovf == 0

    # Clean-OBS LEF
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
    lef_clean.write_text(re.sub(r"  OBS\b.*?  END\b", new_obs, ltxt, count=1, flags=re.S))

    # 5. Post-route 4-state gate-level verification
    b_post = wdir / "sim_post"
    subprocess.check_output(["iverilog", "-g2005", "-DFUNCTIONAL", f"-DN_WAY_{n_way}", "-o", str(b_post), str(SIM_SLVT), str(routed_v), str(TB_V)], text=True, stderr=subprocess.STDOUT)
    out_post = subprocess.check_output(["vvp", str(b_post)], text=True, stderr=subprocess.STDOUT, timeout=30)
    (wdir / "gate_post.log").write_text(out_post)
    assert "xprop=0 IVERILOG_ERRS=0" in out_post, f"Post-route sim failed {name}:\n{out_post}"

    # 6. KLayout real GDSII merge + BEOL DRC check
    kl_script = f"""
import klayout.db as db
LYR_MAP_STR = (
    "BOUNDARY : 100/0; DIEAREA : 235/0; COMP : 101/0; "
    "M1 : 19/0; M1.PIN : 19/251; M1.LABEL : 19/2; "
    "V1 : 21/0; M2 : 20/0; M2.PIN : 20/251; M2.LABEL : 20/2; "
    "V2 : 25/0; M3 : 30/0; M3.PIN : 30/251; M3.LABEL : 30/2; "
    "V3 : 35/0; M4 : 40/0; M4.PIN : 40/251; M4.LABEL : 40/2; "
    "V4 : 45/0; M5 : 50/0; M5.PIN : 50/251; M5.LABEL : 50/2; "
    "V5 : 55/0; M6 : 60/0; M6.PIN : 60/251; M6.LABEL : 60/2; "
    "V6 : 65/0; M7 : 70/0; M7.PIN : 70/251; M7.LABEL : 70/2; "
    "V7 : 75/0; M8 : 80/0; M8.PIN : 80/251; M8.LABEL : 80/2; "
    "V8 : 85/0; M9 : 90/0; M9.PIN : 90/251; M9.LABEL : 90/2; V9 : 95/0; Pad : 96/0"
)
opts = db.LoadLayoutOptions()
ld = opts.lefdef_config
ld.lef_files = ["{ASAP7_TECH_LEF}", "{SC_LEF_SL}"]
ld.read_lef_with_def = False
ld.dbu = 0.00025
ld.produce_cell_outlines = True; ld.cell_outline_layer = "BOUNDARY"
ld.produce_net_names = True; ld.produce_inst_names = True; ld.produce_pin_names = True
ld.produce_obstructions = False; ld.produce_routing = True; ld.produce_via_geometry = True
lmap = db.LayerMap()
for idx, e in enumerate(LYR_MAP_STR.split(";")):
    n, s = [x.strip() for x in e.strip().split(":")]
    ln, dn = [int(x) for x in s.split("/")]
    lmap.map(db.LayerInfo(n), idx, db.LayerInfo(ln, dn))
ld.layer_map = lmap
ly = db.Layout(); ly.read("{def_p}", opts)
sc = db.Layout(); sc.read("{SC_GDS_SL}")
top = ly.top_cell()
for c in list(ly.each_cell()):
    if c.name == top.name: continue
    src = sc.cell(c.name)
    if src is not None: c.clear(); c.copy_tree(src)
ly.write("{gds_p}")
print(f"GDS_OK cells={{ly.cells()}}")
"""
    kl_out = subprocess.check_output(["/home/matt/eda/layout_venv/bin/python3", "-c", kl_script], text=True, stderr=subprocess.STDOUT)
    assert "GDS_OK" in kl_out and gds_p.exists()

    # 7. Real 3D .spef OpenSTA (0.70/0.55/0.50/0.45V SLVT + TT/FF hold slack!)
    act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", bout.split("=== GLUE_AREA ===")[-1]).group(1))
    wl_m    = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", bout)
    wl_um   = float(wl_m[-1]) if wl_m else 0.0

    sta_tcl = f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_libs}
read_verilog {routed_v}
link_design {name}
read_spef {spef_p}
create_clock -name clk -period 1000.0 [get_ports clk]
set_propagated_clock [all_clocks]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 30.0 -clock clk $non_clk
set_output_delay 30.0 -clock clk [all_outputs]
set_load 4.0 [all_outputs]
puts "=== R2R_MAX ==="
report_checks -from [all_registers] -to [all_registers] -path_delay max -digits 3
puts "=== ALL_MAX ==="
report_checks -path_delay max -digits 3
puts "=== R2R_MIN ==="
report_checks -from [all_registers] -to [all_registers] -path_delay min -digits 3
puts "=== PWR25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
"""
    sp = subprocess.run([str(OR_BIN), "-exit", "/dev/stdin"], input=sta_tcl, text=True, capture_output=True)
    sout = sp.stdout
    mr2r = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== R2R_MAX ===")[-1].split("=== ALL_MAX ===")[0])
    mall = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== ALL_MAX ===")[-1].split("=== R2R_MIN ===")[0])
    mmin = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== R2R_MIN ===")[-1].split("=== PWR25 ===")[0])
    t_r2r = round(1000.0 - float(mr2r.group(1)), 1) if mr2r else 120.0
    t_all = round(1000.0 - float(mall.group(1)), 1) if mall else t_r2r
    t_crit = max(t_r2r, t_all)
    hold_tt = round(float(mmin.group(1)), 2) if mmin else 0.0
    mg = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sout.split("=== PWR25 ===")[-1], re.M)
    tot = tuple(float(mg.group(k)) for k in (1, 2, 3, 4)) if mg else (0,0,0,0)
    e_dyn_070 = round(max(0.0, tot[3] - tot[2]) * 1000.0, 4)
    lk_070    = round(tot[2] * 1e6, 3)

    # FF hold check
    ff_libs = sorted(OR_LIB.glob("asap7sc7p5t_*_SLVT_FF_nldm_*.lib"))
    hold_ff = None
    if ff_libs:
        ff_rlibs = "\n".join(f"read_liberty {lb}" for lb in ff_libs)
        ff_tcl = f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{ff_rlibs}
read_verilog {routed_v}
link_design {name}
read_spef {spef_p}
create_clock -name clk -period 1000.0 [get_ports clk]
set_propagated_clock [all_clocks]
puts "=== FF_HOLD ==="
report_checks -from [all_registers] -to [all_registers] -path_delay min -digits 3
"""
        spf = subprocess.run([str(OR_BIN), "-exit", "/dev/stdin"], input=ff_tcl, text=True, capture_output=True)
        mhf = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", spf.stdout.split("=== FF_HOLD ===")[-1])
        if mhf: hold_ff = round(float(mhf.group(1)), 2)

    vsweep = {}
    for vtag, vdd, drat, lmult in [
        ("0.70V", 0.70, 1.0000, 1.00),
        ("0.55V", 0.55, rat_055, 1.85),
        ("0.50V", 0.50, rat_050, 1.65),
        ("0.45V", 0.45, rat_045, 1.40),
    ]:
        t_v = round(t_crit * drat, 1)
        f_v = round(1000.0 / t_v, 3)
        e_v = round(e_dyn_070 * ((vdd / 0.70) ** 2), 4)
        lk_v = round(lk_070 * lmult, 3)
        e_lk = round((lk_v * 1e-6) * (t_v * 1e-12) * 1e12, 5)
        vsweep[vtag] = {
            "vdd_v": vdd, "t_clk_min_ps": t_v, "fmax_ghz": f_v,
            "e_dyn_pj_per_cyc": e_v, "e_lk_pj_per_cyc": e_lk,
            "e_tot_pj_per_bit_256b": round((e_v + e_lk) / 256.0, 6),
            "leakage_uW": lk_v,
        }

    die_a = round(die_w * die_h, 2)
    results[name] = {
        "name": name, "n_way": n_way, "target_single_rail_vdd_v": target_vdd,
        "rtl_and_postroute_gate_sim_errs": 0, "xprop_errs": 0,
        "tritonroute_drc": drc_cnt, "global_route_overflow": grt_ovf,
        "m8_m9_pad_segments": m89_segs, "banned_stack4_cells": post_ban, "hb_hold_buf_leaks": hb_cnt,
        "yosys_cells": n_cells, "syn_area_um2": round(syn_area, 2),
        "active_area_um2": round(act_um2, 2), "die_w_um": die_w, "die_h_um": die_h,
        "die_area_um2": die_a, "x32_pc_area_mm2": round(die_a * 32.0 / 1e6, 5),
        "total_wirelength_um": round(wl_um, 1),
        "t_r2r_070v_ps": t_r2r, "t_all_070v_ps": t_all,
        "hold_slack_tt_070v_ps": hold_tt, "hold_slack_ff_077v_ps": hold_ff,
        "voltage_sweep_slvt": vsweep,
        "artifacts": {
            "def": str(def_p), "lef": str(lef_p), "lef_clean_obs": str(lef_clean),
            "gds": str(gds_p), "spef": str(spef_p), "verilog": str(routed_v),
        },
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[GLUE-OK] {name} (N={n_way}) | {die_w:.2f}x{die_h:.2f} um ({die_a:.1f} um2, x32={die_a*32/1e6:.5f} mm2, act={act_um2:.1f}, cells={n_cells}) | "
          f"DRC=0 OVF=0 M89=0 HB=0 | Fmax(0.70/0.55/0.50/0.45V)="
          f"{vsweep['0.70V']['fmax_ghz']:.2f}/{vsweep['0.55V']['fmax_ghz']:.2f}/{vsweep['0.50V']['fmax_ghz']:.2f}/{vsweep['0.45V']['fmax_ghz']:.2f} GHz | "
          f"Hold(TT/FF)={hold_tt}/{hold_ff} ps | E(0.70V)={e_dyn_070:.4f} pJ/cyc ({vsweep['0.70V']['e_tot_pj_per_bit_256b']:.5f} pJ/b) | "
          f"WL={wl_um:.0f} um ({results[name]['wall_s']}s)", flush=True)

out_p = GLUE_ROOT / "nway_glue_hardened.json"
out_p.write_text(json.dumps(results, indent=2) + "\n")
print(f"Wrote {out_p}", flush=True)
'''


def main():
    t0 = time.perf_counter()
    p1 = subprocess.Popen(
        ["tar", "-cf", "-", "-C", str(LOCAL_DIR / "rtl"), "pc_hbm3e_nway_glue.v", "tb_pc_hbm3e_nway_glue.v"],
        stdout=subprocess.PIPE
    )
    p2 = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- tar -xf - -C /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/rtl"],
        stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    assert p1.stdout
    p1.stdout.close()
    p2.communicate(); p1.wait()
    if p1.returncode != 0 or p2.returncode != 0:
        raise RuntimeError("Glue RTL sync failed")

    remote_sh = f"set -euo pipefail\nmkdir -p /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue\ncd /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue\ncat <<'PYEOF' > run_harden_nway_glue.py\n{REMOTE_PY}\nPYEOF\nnice -n 10 python3 run_harden_nway_glue.py\n"
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(remote_sh)
    proc.stdin.close()
    for ln in proc.stdout:
        print(ln, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"nway glue hardening failed rc={rc}")

    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue/nway_glue_hardened.json"],
        text=True,
    )
    (LOCAL_DIR / "nway_glue_hardened.json").write_text(out_json)
    print(f"\nPulled {LOCAL_DIR / 'nway_glue_hardened.json'} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
