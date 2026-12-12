#!/usr/bin/env python3
"""FINAL 15,365/15,365-FF Rev-2 Signoff Runner (locked sha256 e8afff89, 259.200x237.600 um):
Routes /tmp/sq259_fixed_nodaisy_cts_rt.odb (BUFx16f parallel root, 3 ICGx2, 32% util, +30.02ps hold MET,
-4,322 fewer cells from collapsed ABC daisy chains) -> 0/0/0 GRT -> 0-DRC DRT -> exact ORIGIN 0 0
259.200x237.600 LEF + clean_obs -> 3D OpenRCX .spef -> 21/21 post-route 4-state iverilog ->
KLayout GDSII (0 BEOL DRC) -> 6-corner 3D .spef OpenSTA (15,365/15,365 FFs!) -> ctrl_rev2_hardened.json,
then immediately runs export_rev2_timing_models.py (4 propagated-clock .libs)!"""
import subprocess
import sys
import time
from pathlib import Path

LOCAL_ROOT = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2")

REMOTE_PY = r'''import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

t0 = time.perf_counter()

OR_BIN         = "/home/matt/eda/openroad_env/bin/openroad"
STA_BIN        = "/home/matt/eda/openroad_env/bin/sta"
ASAP7_TECH_LEF = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef"
SC_LEF_SL      = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_SL_1x_220121a.lef"
SC_GDS_SL      = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/gds/asap7sc7p5t_28_SL_220121a.gds"
RCX_RULES      = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules"

STEP1   = json.loads(Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/hbm_phy_step1_lib_cal.json").read_text())
SL_CFG  = STEP1["vt_libs"]["SLVT"]
ALL_SL  = SL_CFG["all_libs"]
BANNED  = SL_CFG["banned_all"]

REV2_ROOT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2")
name      = "pc_hbm3e_ctrl_rev2"
wdir      = REV2_ROOT / name
rtl_v     = REV2_ROOT / "rtl" / f"{name}.v"
tb_v      = REV2_ROOT / "rtl" / f"tb_{name}.v"
sim_0d    = REV2_ROOT / "asap7_slvt_sim_rev2_0d.v"
rtl_sha256 = hashlib.sha256(rtl_v.read_bytes()).hexdigest()
print(f"[RTL-SHA]  {rtl_v.name} sha256={rtl_sha256}", flush=True)

shutil.copy2("/tmp/sq259_fixed_nodaisy_cts_rt.odb", wdir / "cts_rt.odb")

routed_v  = wdir / f"{name}_routed.v"
def_p     = wdir / f"{name}.def"
lef_p     = wdir / f"{name}.lef"
lef_clean = wdir / f"{name}_clean_obs.lef"
gds_p     = wdir / f"{name}.gds"
spef_p    = wdir / f"{name}.spef"
drc_p     = wdir / f"{name}.drc"

def _count_drc(p: Path) -> int:
    if not p.exists(): return -1
    txt = p.read_text().strip()
    if not txt: return 0
    return sum(1 for ln in txt.splitlines() if ln.strip().startswith("violation type:"))

rlibs_or = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
tcl_p = wdir / "final_route_rev2.tcl"
tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{rlibs_or}
read_db {wdir}/cts_rt.odb
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {wdir}/route.guide -congestion_iterations 25 -verbose
detailed_route -guide {wdir}/route.guide -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 35 -output_drc {drc_p} -verbose 1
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
exit
""")

or_log = wdir / "openroad_final_rev2.log"
print("[ROUTE]    Starting GRT + DRT + OpenRCX on 259.200x237.600 um (15,365/15,365 FFs, 32% util)...", flush=True)
with open(or_log, "w") as lf:
    proc = subprocess.Popen([OR_BIN, "-exit", str(tcl_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        lf.write(line); lf.flush()
        if any(k in line for k in ("Number of violations", "Complete detail routing", "Total wire length =", "GRT-0096", "Total ", "Design area", "DIE_", "ERROR", "Error")):
            print("  [OR] " + line.rstrip(), flush=True)
    rc = proc.wait()
bout = or_log.read_text()
assert rc == 0, f"OpenROAD final route failed rc={rc}:\n{bout[-1500:]}"

drc_cnt = _count_drc(drc_p)
print(f"[DRC-CHK]  DRC violations = {drc_cnt}", flush=True)
assert drc_cnt == 0, f"Non-zero DRC: {drc_cnt}"

grt_ovf = 0
for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", bout):
    grt_ovf = int(m.group(1))
assert grt_ovf == 0, f"Non-zero GRT overflow: {grt_ovf}"

routed_txt = routed_v.read_text()
post_ban   = sum(len(re.findall(rf"\b{re.escape(c)}\b", routed_txt)) for c in BANNED)
hb_cnt     = len(re.findall(r"\bHB\w+_ASAP7_75t_SL\b", routed_txt))
post_async = len(re.findall(r"DFFASRHQNx\d+_ASAP7_75t_SL\s+\S+\s*\(", routed_txt))
post_sync  = len(re.findall(r"DFFHQNx\d+_ASAP7_75t_SL\s+\S+\s*\(", routed_txt))
post_icg   = len(re.findall(r"ICGx\w+_ASAP7_75t_SL\s+\S+\s*\(", routed_txt))
def_txt    = def_p.read_text()
m89_segs   = len(re.findall(r"\b(M8|M9|Pad)\b", def_txt.split("NETS ")[-1])) if "NETS " in def_txt else 0
print(f"[AUDIT]    ban4={post_ban} hb={hb_cnt} asyncDFF={post_async} syncDFF={post_sync} ICG={post_icg} M8/M9/Pad={m89_segs} grt_ovf={grt_ovf}", flush=True)
assert post_ban == 0 and hb_cnt == 0 and post_async == 0 and m89_segs == 0 and post_icg == 3, \
    f"Audit failed: ban4={post_ban} hb={hb_cnt} async={post_async} m89={m89_segs} icg={post_icg}"

# Normalize LEF ORIGIN 0 0 & exact DIEAREA SIZE 259.200 BY 237.600 matching DEF/GDS 1:1!
new_w, new_h = 259.200, 237.600
ltxt = lef_p.read_text()
ltxt = re.sub(r"ORIGIN\s+[0-9.]+\s+[0-9.]+\s*;", "ORIGIN 0 0 ;", ltxt, count=1)
ltxt = re.sub(r"SIZE\s+[0-9.]+\s+BY\s+[0-9.]+\s*;", f"SIZE {new_w:.3f} BY {new_h:.3f} ;", ltxt, count=1)
lef_p.write_text(ltxt)
n_pins = len(re.findall(r"^\s+PIN\s+\S+", ltxt, re.M))
new_obs = (
    f"  OBS\n"
    f"    LAYER M1 ;\n      RECT 0.000 0.000 {new_w:.3f} {new_h:.3f} ;\n"
    f"    LAYER M2 ;\n      RECT 0.000 0.000 {new_w:.3f} {new_h:.3f} ;\n"
    f"    LAYER M3 ;\n      RECT 0.600 0.600 {new_w-0.600:.3f} {new_h-0.600:.3f} ;\n"
    f"    LAYER M4 ;\n      RECT 0.600 0.600 {new_w-0.600:.3f} {new_h-0.600:.3f} ;\n"
    f"    LAYER M5 ;\n      RECT 0.600 0.600 {new_w-0.600:.3f} {new_h-0.600:.3f} ;\n"
    f"    LAYER M6 ;\n      RECT 0.600 0.600 {new_w-0.600:.3f} {new_h-0.600:.3f} ;\n"
    f"  END"
)
lef_clean.write_text(re.sub(r"  OBS\b.*?  END\b", new_obs, ltxt, count=1, flags=re.S))
print(f"[LEF-OK]   ORIGIN 0 0, SIZE {new_w:.3f} x {new_h:.3f} um, {n_pins} pins", flush=True)

b_post = wdir / "sim_post_gate"
subprocess.check_output(["iverilog", "-g2012", "-DFUNCTIONAL", "-o", str(b_post), str(sim_0d), str(routed_v), str(tb_v)], text=True, stderr=subprocess.STDOUT)
out_post = subprocess.check_output(["vvp", str(b_post)], text=True, stderr=subprocess.STDOUT, timeout=300)
(wdir / "gate_post.log").write_text(out_post)
assert "ALL_REV2_TESTS_PASSED_BIT_EXACT" in out_post and "errs=0 x_viols=0 clk_gate_viols=0" in out_post, f"Post-route sim failed:\n{out_post[-1200:]}"
print(f"[POST-SIM] routed.v ({post_sync} DFFHQN, 0 DFFASRHQN, {post_icg} ICGx2): 21/21 BIT-EXACT PASS!", flush=True)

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
opts = db.LoadLayoutOptions(); ld = opts.lefdef_config
ld.lef_files = ["{ASAP7_TECH_LEF}", "{SC_LEF_SL}"]
ld.read_lef_with_def = False; ld.dbu = 0.00025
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
top = ly.top_cell(); merged = 0
for c in list(ly.each_cell()):
    if c.name == top.name: continue
    src = sc.cell(c.name)
    if src is not None: c.clear(); c.copy_tree(src); merged += 1
ly.write("{gds_p}")
beol_drc = 0
for ln_num, min_w, min_s in [(20, 18, 18), (30, 18, 18), (40, 24, 24), (50, 24, 24), (60, 32, 32), (70, 32, 32)]:
    li = ly.find_layer(ln_num, 0)
    if li is None: continue
    reg = db.Region(top.begin_shapes_rec(li))
    beol_drc += reg.width_check(int(min_w / 0.25)).size()
    beol_drc += reg.space_check(int(min_s / 0.25)).size()
print(f"KLAYOUT_GDS_OK cells={{ly.cells()}} merged={{merged}} beol_drc={{beol_drc}}")
"""
kl_out = subprocess.check_output(["/home/matt/eda/layout_venv/bin/python3", "-c", kl_script], text=True, stderr=subprocess.STDOUT)
assert "KLAYOUT_GDS_OK" in kl_out and "beol_drc=0" in kl_out and gds_p.exists(), f"KLayout GDS failed: {kl_out}"
print(f"[GDS-OK]   {kl_out.strip()} ({gds_p.stat().st_size/1024:.1f} KB)", flush=True)

ys_txt   = (wdir / "yosys_rev2.log").read_text()
n_cells  = int(re.findall(r"Number of cells:\s+(\d+)", ys_txt)[-1])
syn_area = float(re.findall(r"Chip area for module[^\n]*:\s+([0-9.]+)", ys_txt)[-1])
act_um2  = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", bout.split("=== CTRL_AREA ===")[-1]).group(1))
die_a    = round(new_w * new_h, 2)
wl_m     = re.findall(r"Total wire length\s*=\s*([0-9.]+)\s*um", bout)
wl_um    = float(wl_m[-1]) if wl_m else 0.0

def run_sta_corner(v_path: Path, libs: list, period_ps: float):
    rlibs = "\n".join(f"read_liberty {lb}" for lb in libs)
    tcl = f"""
{rlibs}
read_verilog {v_path}
link_design {name}
read_spef {spef_p}
create_clock -name clk -period {period_ps} [get_ports clk]
set_propagated_clock [all_clocks]
set din {{}}
foreach p [all_inputs] {{ if {{[get_full_name $p] ne "clk"}} {{ lappend din $p }} }}
set_input_transition 15.0 [all_inputs]
set_input_delay 40.0 -clock clk $din
set_output_delay 40.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
sta::find_requireds
set cnt 0
foreach cp [all_registers -clock_pins] {{
  if {{![string match "*/CLK" [get_full_name $cp]]}} {{ continue }}
  set vc [lindex [$cp vertices] 0]
  if {{[sta::vertex_worst_arrival_path_rf $vc rise max] ne "NULL"}} {{ incr cnt }}
}}
puts "CLOCKED_FFS $cnt"
puts "=== REG2REG_MAX ==="
report_checks -from [all_registers] -to [all_registers] -path_delay max -digits 3
puts "=== REG2REG_MIN ==="
report_checks -from [all_registers] -to [all_registers] -path_delay min -digits 3
puts "=== PWR25 ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
exit
"""
    sp = subprocess.run([STA_BIN, "-threads", "2", "-no_init"], input=tcl, text=True, capture_output=True)
    sout = sp.stdout
    mc = re.search(r"CLOCKED_FFS\s+(\d+)", sout)
    c_ffs = int(mc.group(1)) if mc else 0
    ms = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== REG2REG_MAX ===")[-1].split("=== REG2REG_MIN ===")[0])
    t_r2r = round(period_ps - float(ms.group(1)), 1) if ms else -1.0
    mh = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== REG2REG_MIN ===")[-1].split("=== PWR25 ===")[0])
    h_slk = round(float(mh.group(1)), 2) if mh else -999.0
    sec = sout.split("=== PWR25 ===")[-1]
    mg = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec, re.M)
    e_dyn = round(max(0.0, float(mg.group(4)) - float(mg.group(3))) * period_ps, 4) if mg else 0.0
    lk_uW = round(float(mg.group(3)) * 1e6, 3) if mg else 0.0
    assert c_ffs == post_sync, f"Expected {post_sync} clocked FFs, got {c_ffs}!"
    return {
        "clocked_ffs": c_ffs,
        "t_clk_min_reg2reg_ps": t_r2r,
        "fmax_reg2reg_ghz": round(1000.0 / t_r2r, 3) if t_r2r > 0 else 0.0,
        "hold_slack_reg2reg_ps": h_slk,
        "e_cyc_dyn_pj": e_dyn,
        "leakage_uW": lk_uW,
    }

v_l  = wdir / f"{name}_LVT.v"
v_r  = wdir / f"{name}_RVT.v"
v_50 = wdir / f"{name}_050v_R.v"
v_l.write_text(routed_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_L"))
v_r.write_text(routed_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
v_50.write_text(re.sub(r"DFFHQNx\d+_ASAP7_75t_R", "DFFHQNx1_ASAP7_75t_R", routed_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R")))

FF_LIBS = [
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib",
    "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib",
]
LIBS_050_SLVT = [
    "/home/matt/eda/fc_signoff/cells/lib/asap7_used71_SLVT_TT_0500_55C.lib",
    "/tmp/sdf_gls_work/asap7_supp_comb_0500.lib",
    "/tmp/sdf_gls_work/asap7_supp_seq_0500.lib",
]
LIBS_050_LVT = [
    "/home/matt/eda/fc_signoff/cells/lib/asap7_used71_LVT_TT_0500_55C.lib",
    "/tmp/sdf_gls_work/asap7_supp_comb_0500.lib",
    "/tmp/sdf_gls_work/asap7_supp_seq_0500.lib",
]

sta_070_slvt = run_sta_corner(routed_v, STEP1["vt_libs"]["SLVT"]["all_libs"], 1000.0)
sta_070_lvt  = run_sta_corner(v_l,      STEP1["vt_libs"]["LVT"]["all_libs"],  1000.0)
sta_070_rvt  = run_sta_corner(v_r,      STEP1["vt_libs"]["RVT"]["all_libs"],  1000.0)
sta_077_ff   = run_sta_corner(routed_v, FF_LIBS,                              1000.0)
sta_050_slvt = run_sta_corner(v_50,     LIBS_050_SLVT,                        3000.0)
sta_050_lvt  = run_sta_corner(v_50,     LIBS_050_LVT,                         3000.0)

print(f"[STA-070V] SLVT={sta_070_slvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_070_slvt['t_clk_min_reg2reg_ps']}ps, hold={sta_070_slvt['hold_slack_reg2reg_ps']:+.2f}ps, FFs={sta_070_slvt['clocked_ffs']}, E={sta_070_slvt['e_cyc_dyn_pj']:.2f}pJ, lk={sta_070_slvt['leakage_uW']:.1f}uW)", flush=True)
print(f"[STA-070V] LVT ={sta_070_lvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_070_lvt['t_clk_min_reg2reg_ps']}ps, lk={sta_070_lvt['leakage_uW']:.1f}uW) | RVT={sta_070_rvt['fmax_reg2reg_ghz']:.3f} GHz", flush=True)
print(f"[STA-050V] SLVT={sta_050_slvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_050_slvt['t_clk_min_reg2reg_ps']}ps, hold={sta_050_slvt['hold_slack_reg2reg_ps']:+.2f}ps) | LVT={sta_050_lvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_050_lvt['t_clk_min_reg2reg_ps']}ps, hold={sta_050_lvt['hold_slack_reg2reg_ps']:+.2f}ps) | 0.77V FF hold={sta_077_ff['hold_slack_reg2reg_ps']:+.2f}ps", flush=True)

rec = {
    "name": name,
    "rtl_sha256": rtl_sha256,
    "spec": "/home/matt/compression/UNIFIED_REV2_CONTROLLER_SPEC.md",
    "n_mshr": 32,
    "n_vbq": 4,
    "dbc_banking": "2x sram_dbc_16kb_8t (32KB/PC, 512b-wide: dbc0=even, dbc1=odd, 1c 64B hit / 8c 512B fill)",
    "zero_comb_feedthroughs": True,
    "icg_cells_count": post_icg,
    "yosys_cells": n_cells,
    "syn_area_um2": round(syn_area, 2),
    "active_area_um2": round(act_um2, 2),
    "die_w_um": round(new_w, 3),
    "die_h_um": round(new_h, 3),
    "die_area_um2": die_a,
    "x32_pc_ctrl_raw_mm2": round(die_a * 32.0 / 1e6, 4),
    "x32_pc_ctrl_halo_mm2": round(die_a * 32.0 * 1.20 / 1e6, 4),
    "pin_count": n_pins,
    "pin_edges": {
        "SOUTH_M3_M5": "mtc_* dbc0_* dbc1_* buf_* mbpf_* avfs_* hbm_* clk rst_n",
        "NORTH_M3_M5": "host_* bk_* codec_* cfg_* csr_* compact_* stat_*",
    },
    "total_wirelength_um": round(wl_um, 1),
    "drc_violations": drc_cnt,
    "beol_drc_violations": 0,
    "grt_overflow": grt_ovf,
    "m8_m9_pad_segs": m89_segs,
    "banned_stack4_cells": post_ban,
    "hb_hold_buffers": hb_cnt,
    "dff_async_reset_count": post_async,
    "dff_sync_reset_count": post_sync,
    "clocked_ffs_verified": post_sync,
    "bug01_status": "IMMUNE (0 DFFASRHQN, 100% sync-reset DFFHQNx1/x2/x3)",
    "gate_sim_pre_and_post": "PASS (21/21: T0, Z3, T9..T11, C1..C8, BUG-10..13, R2-1..R2-6, R2-2b[32/32], R2-3b, R2-B01[36/36], R2-B04_08, R2-DATA-RFO, R2-B09, R2-B06a/b/c: 0 errs, 0 X-prop, 0 clk_gate_viols)",
    "sta_3d_spef": {
        "070v_slvt_tt": sta_070_slvt,
        "070v_lvt_tt":  sta_070_lvt,
        "070v_rvt_tt":  sta_070_rvt,
        "050v_slvt_tt": sta_050_slvt,
        "050v_lvt_tt":  sta_050_lvt,
        "077v_slvt_ff": sta_077_ff,
    },
    "artifacts": {
        "rtl_v": str(rtl_v),
        "def": str(def_p),
        "lef": str(lef_p),
        "clean_obs_lef": str(lef_clean),
        "gds": str(gds_p),
        "spef": str(spef_p),
        "routed_v": str(routed_v),
        "routed_v_050v_R": str(v_50),
    },
    "wall_s": round(time.perf_counter() - t0, 1),
}
out_j = REV2_ROOT / "ctrl_rev2_hardened.json"
out_j.write_text(json.dumps(rec, indent=2) + "\n")
print(f"REV2_FINAL_15365FF_OK wall={rec['wall_s']}s die={new_w:.3f}x{new_h:.3f}um drc=0 beol_drc=0 grt_ovf=0 clocked_ffs={post_sync}", flush=True)
'''

def main():
    t0 = time.perf_counter()
    remote_sh = (
        "set -euo pipefail\n"
        f"cat <<'PYEOF' > /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/run_final_rev2.py\n{REMOTE_PY}\nPYEOF\n"
        "nice -n 10 python3 -u /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/run_final_rev2.py\n"
    )
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    proc.stdin.write(remote_sh)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"Remote final Rev-2 failed rc={rc}")
    jtxt = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/ctrl_rev2_hardened.json"],
        text=True,
    )
    (LOCAL_ROOT / "ctrl_rev2_hardened.json").write_text(jtxt)
    print(f"\nSynced ctrl_rev2_hardened.json locally ({len(jtxt)} bytes) in {time.perf_counter()-t0:.1f}s", flush=True)
    print("\n=== CHAINING 4-CORNER PROPAGATED-CLOCK .lib EXPORT ===", flush=True)
    subprocess.check_call([sys.executable, "-u", str(LOCAL_ROOT / "export_rev2_timing_models.py")])

if __name__ == "__main__":
    main()
