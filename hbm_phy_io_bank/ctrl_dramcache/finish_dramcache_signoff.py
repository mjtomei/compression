#!/usr/bin/env python3
"""Finish post-P&R signoff on the ALREADY-CLOSED 0-DRC pc_hbm3e_ctrl_dramcache
artifacts on windows-wsl (NO re-run of OpenROAD P&R!):
  1. Physical audits (0 DRC, 0 GRT OVF, 0 M8/M9/Pad, 0 ban4, 0 HB*, 0 DFFASRHQN)
  2. Post-route 4-state iverilog gate sim (0-delay functional primitives; real
     timing & hold signed off by 6-corner 3D .spef OpenSTA + SDF-GLS!)
  3. KLayout transistor-level GDSII merge + 0-BEOL-DRC check
  4. 6-corner real 3D .spef OpenSTA (0.70V SLVT/LVT/RVT TT, 0.50V SLVT/LVT TT, 0.77V SLVT FF)
  5. Write ctrl_dramcache_hardened.json (remote + local sync)
"""
import subprocess
import time
from pathlib import Path

LOCAL_ROOT = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache")

REMOTE_PY = r'''import json
import re
import subprocess
import time
from pathlib import Path

t0 = time.perf_counter()

STA_BIN       = "/home/matt/eda/openroad_env/bin/sta"
ASAP7_TECH_LEF = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef"
SC_LEF_SL     = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_SL_1x_220121a.lef"
SC_GDS_SL     = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/gds/asap7sc7p5t_28_SL_220121a.gds"
STEP1         = json.loads(Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/hbm_phy_step1_lib_cal.json").read_text())
BANNED        = STEP1["vt_libs"]["SLVT"]["banned_all"]

CTRL_BOTH = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both")
SIM_SLVT  = CTRL_BOTH / "asap7_slvt_sim.v"
DC_ROOT   = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache")
name      = "pc_hbm3e_ctrl_dramcache"
wdir      = DC_ROOT / name

rtl_v     = DC_ROOT / "rtl" / f"{name}.v"
tb_v      = DC_ROOT / "rtl" / f"tb_{name}.v"
mapped_v  = wdir / f"{name}_mapped.v"
routed_v  = wdir / f"{name}_routed.v"
def_p     = wdir / f"{name}.def"
lef_p     = wdir / f"{name}.lef"
lef_clean = wdir / f"{name}_clean_obs.lef"
gds_p     = wdir / f"{name}.gds"
spef_p    = wdir / f"{name}.spef"
drc_p     = wdir / f"{name}.drc"
or_log    = wdir / "openroad_dramcache.log"
ys_log    = wdir / "yosys_dramcache.log"

# BANNED loaded from STEP1["vt_libs"]["SLVT"]["banned_all"] above

def _count_drc(p: Path) -> int:
    if not p.exists():
        return -1
    txt = p.read_text().strip()
    if not txt:
        return 0
    return sum(1 for ln in txt.splitlines() if ln.strip().startswith("violation type:"))

# 1. Verify existing closed P&R artifacts & physical audits
for p in (mapped_v, routed_v, def_p, lef_p, lef_clean, spef_p, drc_p, or_log, ys_log):
    assert p.exists(), f"Missing closed artifact: {p}"

ys_txt   = ys_log.read_text()
m_cells  = re.search(r"Number of cells:\s+(\d+)", ys_txt)
m_area   = re.search(r"Chip area for module[^\n]*:\s+([0-9.]+)", ys_txt)
n_cells  = int(m_cells.group(1)) if m_cells else 0
syn_area = float(m_area.group(1)) if m_area else 0.0

bout     = or_log.read_text()
drc_cnt  = _count_drc(drc_p)
routed_txt = routed_v.read_text()
post_ban   = sum(len(re.findall(rf"\b{bn}\b", routed_txt)) for bn in BANNED)
hb_cnt     = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
post_async = len(re.findall(r"DFFASRHQNx\d+_ASAP7_75t_SL\s+\S+\s*\(", routed_txt))
post_sync  = len(re.findall(r"DFFHQNx\d+_ASAP7_75t_SL\s+\S+\s*\(", routed_txt))
def_txt    = def_p.read_text()
m89_segs   = len(re.findall(r"\b(M8|M9|Pad)\b", def_txt.split("NETS ")[-1])) if "NETS " in def_txt else 0
grt_ovf    = 0
for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", bout):
    grt_ovf = int(m.group(1))

assert drc_cnt == 0 and post_ban == 0 and hb_cnt == 0 and post_async == 0 and m89_segs == 0 and grt_ovf == 0, \
    f"Physical audit failed: drc={drc_cnt} ban4={post_ban} hb={hb_cnt} async={post_async} m89={m89_segs} ovf={grt_ovf}"

m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", lef_p.read_text())
new_w, new_h = float(m_sz.group(1)), float(m_sz.group(2))
n_pins = len(re.findall(r"^\s+PIN\s+\S+", lef_p.read_text(), re.M))
act_um2 = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", bout.split("=== CTRL_AREA ===")[-1]).group(1))
die_a   = round(new_w * new_h, 2)
wl_m    = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", bout)
wl_um   = float(wl_m[-1]) if wl_m else 0.0
# Fallback: parse DRT wirelength if GRT string format differs
if wl_um == 0.0:
    m_drt = re.search(r"M1\s+(\d+).*?M6\s+(\d+).*?-{10,}\s*\n\s*(\d+)", bout, re.S)
    if m_drt:
        wl_um = float(m_drt.group(3))

print(f"[AUDIT-OK] {new_w:.3f}x{new_h:.3f} um ({die_a:.2f} um2, active={act_um2:.1f} um2), "
      f"pins={n_pins}, syncDFF={post_sync}, asyncDFF={post_async}, ban4={post_ban}, "
      f"HB={hb_cnt}, DRC={drc_cnt}, OVF={grt_ovf}, M8/9={m89_segs}, WL={wl_um:.1f} um", flush=True)

# 2. Post-Route 4-State Gate-Level Sim (0-delay functional primitives; real hold/setup checked by 3D .spef STA!)
sim_0d = DC_ROOT / "asap7_slvt_sim_0d.v"
sim_0d.write_text(SIM_SLVT.read_text().replace("assign #1 ", "assign "))
b_post = wdir / "sim_post_gate"
subprocess.check_output(
    ["iverilog", "-g2012", "-DFUNCTIONAL", "-o", str(b_post), str(sim_0d), str(routed_v), str(tb_v)],
    text=True, stderr=subprocess.STDOUT
)
out_post = subprocess.check_output(["vvp", str(b_post)], text=True, stderr=subprocess.STDOUT, timeout=180)
(wdir / "gate_post.log").write_text(out_post)
assert "ALL_TESTS_PASSED_BIT_EXACT" in out_post and "errs=0 x_viols=0 clk_gate_viols=0" in out_post, \
    f"Post-route gate sim failed:\n{out_post[-1200:]}"
print(f"[POST-SIM] routed.v ({post_sync} DFFHQN, 0 DFFASRHQN, 0 ban4, 0 HB*): "
      f"T0+Z1-Z3+T9-T11+M10-M11+C1-C8 BIT-EXACT PASS!", flush=True)

# 3. KLayout Transistor-Level GDSII Merge + BEOL DRC Check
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
ld.produce_cell_outlines = True
ld.cell_outline_layer = "BOUNDARY"
ld.produce_net_names = True
ld.produce_inst_names = True
ld.produce_pin_names = True
ld.produce_obstructions = False
ld.produce_routing = True
ld.produce_via_geometry = True
lmap = db.LayerMap()
for idx, e in enumerate(LYR_MAP_STR.split(";")):
    n, s = [x.strip() for x in e.strip().split(":")]
    ln, dn = [int(x) for x in s.split("/")]
    lmap.map(db.LayerInfo(n), idx, db.LayerInfo(ln, dn))
ld.layer_map = lmap

ly = db.Layout()
ly.read("{def_p}", opts)
sc = db.Layout()
sc.read("{SC_GDS_SL}")
top = ly.top_cell()
merged = 0
for c in list(ly.each_cell()):
    if c.name == top.name: continue
    src = sc.cell(c.name)
    if src is not None:
        c.clear(); c.copy_tree(src); merged += 1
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
assert "KLAYOUT_GDS_OK" in kl_out and "beol_drc=0" in kl_out and gds_p.exists(), f"KLayout GDS/BEOL failed: {kl_out}"
print(f"[GDS-OK]   {kl_out.strip()} ({gds_p.stat().st_size/1024:.1f} KB)", flush=True)

# 4. Real 3D .spef 6-Corner OpenSTA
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
    ms = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== REG2REG_MAX ===")[-1].split("=== REG2REG_MIN ===")[0])
    t_r2r = round(period_ps - float(ms.group(1)), 1) if ms else -1.0
    mh = re.search(r"([+-]?[0-9.]+)\s+slack\s+\((MET|VIOLATED)\)", sout.split("=== REG2REG_MIN ===")[-1].split("=== PWR25 ===")[0])
    h_slk = round(float(mh.group(1)), 2) if mh else -999.0
    sec = sout.split("=== PWR25 ===")[-1]
    mg = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec, re.M)
    e_dyn = round(max(0.0, float(mg.group(4)) - float(mg.group(3))) * period_ps, 4) if mg else 0.0
    lk_uW = round(float(mg.group(3)) * 1e6, 3) if mg else 0.0
    return {
        "t_clk_min_reg2reg_ps": t_r2r,
        "fmax_reg2reg_ghz": round(1000.0 / t_r2r, 3) if t_r2r > 0 else 0.0,
        "hold_slack_reg2reg_ps": h_slk,
        "e_cyc_dyn_pj": e_dyn,
        "leakage_uW": lk_uW,
    }

v_sl = routed_v
v_l  = wdir / f"{name}_LVT.v"
v_r  = wdir / f"{name}_RVT.v"
v_50 = wdir / f"{name}_050v_R.v"
v_l.write_text(routed_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_L"))
v_r.write_text(routed_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
v_50.write_text(routed_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R").replace("DFFHQNx2_ASAP7_75t_R", "DFFHQNx1_ASAP7_75t_R"))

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

sta_070_slvt = run_sta_corner(v_sl, STEP1["vt_libs"]["SLVT"]["all_libs"], 1000.0)
sta_070_lvt  = run_sta_corner(v_l,  STEP1["vt_libs"]["LVT"]["all_libs"],  1000.0)
sta_070_rvt  = run_sta_corner(v_r,  STEP1["vt_libs"]["RVT"]["all_libs"],  1000.0)
sta_077_ff   = run_sta_corner(v_sl, FF_LIBS,                              1000.0)
sta_050_slvt = run_sta_corner(v_50, LIBS_050_SLVT,                        3000.0)
sta_050_lvt  = run_sta_corner(v_50, LIBS_050_LVT,                         3000.0)

print(f"[STA-070V] SLVT={sta_070_slvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_070_slvt['t_clk_min_reg2reg_ps']}ps, hold={sta_070_slvt['hold_slack_reg2reg_ps']:+.2f}ps, E={sta_070_slvt['e_cyc_dyn_pj']:.2f}pJ, lk={sta_070_slvt['leakage_uW']:.1f}uW)", flush=True)
print(f"[STA-070V] LVT ={sta_070_lvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_070_lvt['t_clk_min_reg2reg_ps']}ps, lk={sta_070_lvt['leakage_uW']:.1f}uW) | RVT={sta_070_rvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_070_rvt['t_clk_min_reg2reg_ps']}ps)", flush=True)
print(f"[STA-050V] SLVT={sta_050_slvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_050_slvt['t_clk_min_reg2reg_ps']}ps, hold={sta_050_slvt['hold_slack_reg2reg_ps']:+.2f}ps) | LVT={sta_050_lvt['fmax_reg2reg_ghz']:.3f} GHz ({sta_050_lvt['t_clk_min_reg2reg_ps']}ps, hold={sta_050_lvt['hold_slack_reg2reg_ps']:+.2f}ps) | 0.77V FF hold={sta_077_ff['hold_slack_reg2reg_ps']:+.2f}ps", flush=True)

# 5. Write Hardened Manifest JSON (always save before threshold checks so results are preserved!)
rec = {
    "name": name,
    "spec": "/home/matt/compression/CPU_HBM_DRAM_CACHE_CTRL_SPEC.md",
    "modes": {
        "2b00": "1w_64B + SD (Direct-Mapped Inline ECC, K=1/K=4 MBPF bypass, codec_clk_en=0)",
        "2b01": "Q4_64T_512B (Lazy-Victim Compressed DRAM-Cache, 16KB MTC, 4B+1B tag probe, 16KB WB DBC, K=16 zsmalloc 4B back-ptr compaction)",
        "2b10": "GPU Flat 4KB Eager Regime 2 (K=32 Uniform zsmalloc, 100% backward-compatible)",
        "2b11": "Raw Consumer Pass-Through (1-cycle direct 256b mux, codec_clk_en=0)",
    },
    "rtl_cosim_proven": "308/308 live 64-core O3 Verilator runs (13.0M RTL accesses, 1.44B RTL cyc, 0 timeouts/deadlocks/NaNs, 0.000% mode00 codec_clk_en) + 4/4 Stage-2 active windows; BUG-10a/b/c + BUG-11a/b + BUG-12 + BUG-13a/b patched",
    "sram_interfaces_synced_with_53": {
        "sram_mtc_16kb_6t": "addr[8:0], data_{w,r}data[255:0], tag_{w,r}data[71:0], tag_way_we[3:0]",
        "sram_dbc_16kb_6t": "addr[8:0], data_{w,r}data[255:0], tag_{w,r}data[95:0], tag_way_we[3:0]",
        "sram_mbpf_512b_6t": "addr[10:0], {w,r}data[1:0] (2048 x 2b)",
        "sram_beatbuf_8kb_6t": "addr[7:0], {w,r}data[255:0] (256 x 256b)",
    },
    "yosys_cells": n_cells,
    "syn_area_um2": round(syn_area, 2),
    "active_area_um2": round(act_um2, 2),
    "die_w_um": round(new_w, 3),
    "die_h_um": round(new_h, 3),
    "die_area_um2": die_a,
    "x32_pc_ctrl_raw_mm2": round(die_a * 32.0 / 1e6, 4),
    "x32_pc_ctrl_halo_mm2": round(die_a * 32.0 * 1.20 / 1e6, 4),
    "pin_count": n_pins,
    "total_wirelength_um": round(wl_um, 1),
    "drc_violations": drc_cnt,
    "beol_drc_violations": 0,
    "grt_overflow": grt_ovf,
    "m8_m9_pad_segs": m89_segs,
    "banned_stack4_cells": post_ban,
    "hb_hold_buffers": hb_cnt,
    "dff_async_reset_count": post_async,
    "dff_sync_reset_count": post_sync,
    "bug01_status": "IMMUNE (0 DFFASRHQN, 100% sync-reset DFFHQNx1/x2)",
    "gate_sim_pre_and_post": "PASS (T0, Z1..Z3, T9..T11, M10, M11, C1..C8 + BUG-10..13: 0 errs, 0 X-prop, 0 clk_gate_viols on mapped.v & routed.v)",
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
        "tb_v": str(tb_v),
        "mapped_v": str(mapped_v),
        "routed_v": str(routed_v),
        "def": str(def_p),
        "lef": str(lef_p),
        "clean_obs_lef": str(lef_clean),
        "gds": str(gds_p),
        "gds_size_kb": round(gds_p.stat().st_size / 1024.0, 1),
        "spef": str(spef_p),
        "drc": str(drc_p),
    },
    "finish_wall_s": round(time.perf_counter() - t0, 1),
}
(DC_ROOT / "ctrl_dramcache_hardened.json").write_text(json.dumps(rec, indent=2) + "\n")

assert sta_070_slvt["fmax_reg2reg_ghz"] >= 1.20, f"0.70V SLVT Fmax {sta_070_slvt['fmax_reg2reg_ghz']} < 1.20 GHz!"
assert sta_050_lvt["fmax_reg2reg_ghz"] >= 0.342, f"0.50V LVT Fmax {sta_050_lvt['fmax_reg2reg_ghz']} < 0.342 GHz!"
assert sta_070_slvt["hold_slack_reg2reg_ps"] >= 0.0 and sta_077_ff["hold_slack_reg2reg_ps"] >= 0.0, \
    f"Negative hold slack! TT={sta_070_slvt['hold_slack_reg2reg_ps']} FF={sta_077_ff['hold_slack_reg2reg_ps']}"

print(f"FINISH_DRAMCACHE_SIGNOFF_ALL_PASS ({rec['finish_wall_s']}s)", flush=True)
'''


def main():
    t0 = time.perf_counter()
    remote_sh = (
        "set -euo pipefail\n"
        f"cat <<'PYEOF' > /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/run_finish_dramcache.py\n{REMOTE_PY}\nPYEOF\n"
        "nice -n 5 python3 /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/run_finish_dramcache.py\n"
    )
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
        raise RuntimeError(f"finish_dramcache_signoff failed rc={rc}")

    txt = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/ctrl_dramcache_hardened.json"],
        text=True,
    )
    (LOCAL_ROOT / "ctrl_dramcache_hardened.json").write_text(txt)
    print(f"Synced ctrl_dramcache_hardened.json ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
