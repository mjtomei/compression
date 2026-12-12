#!/usr/bin/env python3
"""Build BUG-05 + BUG-05c-clean d5_dual_2lane_tile (2x d5_dense_1l_bitpar_lane_tile side-by-side)
with balanced BUFx24 clock H-tree + BUFx16f mid-span signal repeaters on windows-wsl.
"""
import argparse
import base64
import subprocess
import time
from pathlib import Path

REMOTE_D5_DUAL_PY = r'''#!/usr/bin/env python3
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng

def get_sz(lp: Path):
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    return float(m.group(1)), float(m.group(2))

def build_d5_dual(threads: int):
    t0 = time.perf_counter()
    wroot = eng.FC_WORK_ROOT / "d5_dense_1l_bp"
    clefs = wroot / "clean_lefs"
    lane_name = "d5_dense_1l_bitpar_lane_tile"
    dual_name = "d5_dual_2lane_tile"
    l_lef = clefs / f"{lane_name}.lef"
    if not l_lef.exists():
        l_lef = eng.sanitize_lef(wroot / lane_name / f"{lane_name}.lef", l_lef, pg_pitch=32.0)
    lw, lh = get_sz(l_lef)

    # Side-by-side 2x d5_lane with wide bottom horizontal channel (25.92 um) for balanced BUFx24 clk H-tree & BUFx16f repeaters!
    x0 = 10.368
    x1 = eng.snap(x0 + lw + 10.800, 1.728)
    y_bot = 25.920
    die_w = eng.snap(x1 + lw + 10.368, 1.728)
    die_h = eng.snap(y_bot + lh + 17.280, 8.640)

    ddir = wroot / dual_name
    ddir.mkdir(parents=True, exist_ok=True)
    rtl_v = ddir / f"{dual_name}_rtl.v"
    net_v = ddir / f"{dual_name}.v"
    odb_p = ddir / f"{dual_name}.odb"
    def_p = ddir / f"{dual_name}.def"
    lef_p = ddir / f"{dual_name}.lef"
    rv_p  = ddir / f"{dual_name}_routed.v"
    spef_p = ddir / f"{dual_name}.spef"
    drc_p = ddir / f"{dual_name}.drc"
    gd_p  = ddir / "route.guide"

    # Explicit balanced even-count INVx13_ASAP7_75t_SL pair H-tree (4 stages = 2 pairs/branch -> <20ps skew & ~0ps DCD!)
    rtl_v.write_text(f"""module {dual_name} (
  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,
  input wire [3:0] stream_id, input wire [31:0] lane_in, output wire [31:0] lane_out
);
  wire clk_r0, clk_r1, clk_m0, clk_m1, clk_l0, clk_l1;
  INVx13_ASAP7_75t_SL u_clk_r0 (.A(clk),    .Y(clk_r0));
  INVx13_ASAP7_75t_SL u_clk_r1 (.A(clk_r0), .Y(clk_r1));
  INVx13_ASAP7_75t_SL u_clk_m0 (.A(clk_r1), .Y(clk_m0));
  INVx13_ASAP7_75t_SL u_clk_m1 (.A(clk_r1), .Y(clk_m1));
  INVx13_ASAP7_75t_SL u_clk_l0 (.A(clk_m0), .Y(clk_l0));
  INVx13_ASAP7_75t_SL u_clk_l1 (.A(clk_m1), .Y(clk_l1));
  {lane_name} u_l0 (.clk(clk_l0), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in[15:0]),  .lane_out(lane_out[15:0]));
  {lane_name} u_l1 (.clk(clk_l1), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in[31:16]), .lane_out(lane_out[31:16]));
endmodule
""")

    l_pins = eng.parse_lef_signal_pins(l_lef)
    d_lib = ddir / f"{dual_name}_macros.lib"
    eng.write_macro_lib(d_lib, f"{dual_name}_macros", [(lane_name, lw * lh, l_pins, 500.0, 5000.0)], vdd_v=0.70, temp_c=25.0)
    net_v.write_text(rtl_v.read_text())

    # Find exact u_l0/clk pin Y offset inside d5_lane LEF
    m_clk = re.search(r"PIN clk\b.*?RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", l_lef.read_text(), re.S)
    clk_pin_y = round(y_bot + 0.5 * (float(m_clk.group(2)) + float(m_clk.group(4))), 3) if m_clk else round(y_bot + 100.0, 3)

    tracks = wroot / "make_tracks_safe.tcl"
    if not tracks.exists():
        tracks.write_text(eng.SAFE_TRACKS_TCL)
    read_libs = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"

    tcl_p = ddir / f"run_{dual_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {l_lef}
{read_libs}
read_liberty {d_lib}
read_verilog {net_v}
link_design {dual_name}
{dont_use}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 320.0 [current_design]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "2.160 2.160 {die_w-2.160:.3f} {die_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {tracks}

set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set i0 [$blk findInst "u_l0"]; $i0 setOrient R0; $i0 setLocation [expr {{int(round({x0:.3f}*$dbu))}}] [expr {{int(round({y_bot:.3f}*$dbu))}}]; $i0 setPlacementStatus FIRM
set i1 [$blk findInst "u_l1"]; $i1 setOrient R0; $i1 setLocation [expr {{int(round({x1:.3f}*$dbu))}}] [expr {{int(round({y_bot:.3f}*$dbu))}}]; $i1 setPlacementStatus FIRM

# Place balanced BUFx24 clock tree in bottom horizontal channel (y = 8.64..15.12 um, equal X distances to u_l0 & u_l1!)
set _rr [lsort -integer -index 0 [lmap r [$blk getRows] {{list [lindex [$r getOrigin] 1] [$r getOrient]}}]]
proc place_firm_cell {{name x_um y_um}} {{
  upvar blk blk dbu dbu cx0 cx0 _rr _rr
  set io [$blk findInst $name]
  if {{$io == "NULL"}} {{ return }}
  set ri [expr {{min([llength $_rr]-1, max(0, int(round(($y_um - 2.160) / 0.270))))}}]
  set rinfo [lindex $_rr $ri]
  set rx [expr {{$cx0 + int(round(($x_um - 2.160) / 0.054)) * 54}}]
  $io setOrient [lindex $rinfo 1]; $io setLocation $rx [lindex $rinfo 0]; $io setPlacementStatus FIRM
}}
set x_mid [expr {{0.5 * ({x0:.3f} + {x1:.3f})}}]
place_firm_cell u_clk_r0 [expr {{0.5 * $x_mid}}] 8.640
place_firm_cell u_clk_r1 $x_mid 8.640
place_firm_cell u_clk_m0 [expr {{0.5 * ($x_mid + {x0:.3f})}}] 10.800
place_firm_cell u_clk_m1 [expr {{0.5 * ($x_mid + {x1:.3f})}}] 10.800
place_firm_cell u_clk_l0 [expr {{{x0:.3f} + 2.160}}] 12.960
place_firm_cell u_clk_l1 [expr {{{x1:.3f} - 3.240}}] 12.960

set all_p {{}}
foreach p [get_ports *] {{ lappend all_p [get_name $p] }}
set_io_pin_constraint -region left:* -pin_names $all_p
place_pins -hor_layers {{M4}} -ver_layers {{M5}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name d_grid -voltage_domains CORE
add_pdn_ring -grid d_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid d_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid d_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {die_w-8.0:.3f} -offset 1.5
add_pdn_stripe -grid d_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 64.0 -offset 4.0
add_pdn_stripe -grid d_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 64.0 -offset 4.0
add_pdn_connect -grid d_grid -layers {{M1 M7}}
add_pdn_connect -grid d_grid -layers {{M7 M8}}
add_pdn_connect -grid d_grid -layers {{M8 M9}}
define_pdn_grid -macro -name d_mgrid -grid_over_pg_pins -voltage_domains CORE -cells {{{lane_name}}} -orient {{R0}} -halo {{1.500 1.500}}
add_pdn_connect -grid d_mgrid -layers {{M7 M8}}
pdngen

source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_design -max_wire_length 450

# Snap any inserted BUFx16f repeaters cleanly into the bottom horizontal channel (y = 15.12..23.76 um, stride=2)
set bot_rows {{}}
for {{set _i 0}} {{$_i < [llength $_rr]}} {{incr _i 2}} {{
  set rinfo [lindex $_rr $_i]; set ry_um [expr {{double([lindex $rinfo 0]) / $dbu}}]
  if {{$ry_um >= 15.120 && $ry_um <= 23.760}} {{ lappend bot_rows $rinfo }}
}}
set nr [llength $bot_rows]
set cur_x [lrepeat $nr [expr {{$cx0 + int(round(10.0 / 0.054)) * 54}}]]
set idx 0
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] ne "FIRM"}} {{
    set loc [$inst getLocation]; set ix_w [lindex $loc 0]; set cw [[$inst getMaster] getWidth]
    set r [expr {{$idx % $nr}}]; set rinfo [lindex $bot_rows $r]
    set rx [expr {{max([lindex $cur_x $r], min(int(round(({die_w}-12.0)*$dbu))-$cw, $ix_w))}}]
    set rx [expr {{$cx0 + (int(($rx - $cx0 + 53) / 54) * 54)}}]
    $inst setOrient [lindex $rinfo 1]; $inst setLocation $rx [lindex $rinfo 0]; $inst setPlacementStatus PLACED
    lset cur_x $r [expr {{$rx + $cw + 810}}]; incr idx
  }}
}}
puts "D5_DUAL_SNAPPED_REPEATERS=$idx"

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M3 0.35
set_global_routing_layer_adjustment M4-M7 0.10
pin_access -bottom_routing_layer M1 -top_routing_layer M7
set_thread_count 4
global_route -guide_file {gd_p} -congestion_iterations 25 -verbose
set_thread_count {threads}
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
puts "=== D5_DUAL_POST_ROUTE_SKEW ==="
report_clock_skew
puts "=== D5_DUAL_COMPLETE ==="
""")
    print(f"=== [D5-DUAL {threads}T] Hardening {dual_name} ({die_w:.2f}x{die_h:.2f} um, 2x {lane_name}) ===", flush=True)
    rc, txt, dt = eng.run_openroad(tcl_p, ddir / "openroad_dual.log", ddir)
    m = eng.parse_or_metrics(txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and m["tritonroute_drc"] == 0 and lef_p.exists() and spef_p.exists(), (
        f"d5_dual failed rc={rc} DRC={m['tritonroute_drc']}:\n" + "\n".join(txt.splitlines()[-30:])
    )
    eng.sanitize_lef(lef_p, clefs / f"{dual_name}.lef", pg_pitch=32.0)
    (wroot / f"{dual_name}_cached_metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"=== [D5-DUAL DONE] {dual_name}: {die_w:.1f}x{die_h:.1f} um | DRC={m['tritonroute_drc']} WL={m['wirelength_um']/1e3:.1f} mm ({round(time.perf_counter()-t0,1)}s) ===", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    build_d5_dual(args.threads)
'''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_D5_DUAL_PY.encode()).decode()
    cmd = f"""set -euo pipefail
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_d5_dual.py
{b64}
B64EOF
chmod +x /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_d5_dual.py
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_d5_dual.py --threads {args.threads}
"""
    proc = subprocess.Popen(["ssh", "-T", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd); proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError("d5_dual_2lane_tile failed!")

if __name__ == "__main__":
    main()
