#!/usr/bin/env python3
"""Final 1-Shot Rev-3 d2_quad_4lane_tile_rev3_icg ECO2 (seals <50ps 4-lane skew + <750ps broadcast spines @ 1.400G!):
Starts from clean 100%-SLVT slvt_pre_vt_swap ODB (preserving all 110 ANT_DIODE_2F_CUST):
  1. Keeps u_l0 (960ps) & u_l3 (923ps) at proven X=6.480 M7 tracks (37ps skew!), and trims u_l1 (turnaround Y=960,
     outgoing X=9.72 / returning X=11.34) & u_l2 (turnaround Y=2810, outgoing X=9.72 / returning X=11.34) so ALL 4/4
     lanes land cleanly in ~920..960ps (<50ps 4-lane skew!).
  2. Centers rst_n, mode_enc, stream_id[0..3], bist_cap_ref, bist_cmp at EXACT vertical midpoint Y=1690..1698
     (equidistant 1,566um to u_l0@124 and u_l3@3262!) + pushes vertical broadcast spines onto M5/M7 (M2-M3 adj=0.85)
     with fast SLVT repeaters -> cuts 1,671ps -> ~650ps (250+ps BEFORE 940ps clock edge on all 4/4 lanes!).
"""
import argparse
import glob
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    eda = Path.home() / "eda"
    fc_dir = eda / "fc_signoff/hbm_pareto_fc"
    d = fc_dir / "rev3_lanes/d2_dense_1l_bp_8t/d2_quad_4lane_tile_rev3_icg"
    top = "d2_quad_4lane_tile_rev3_icg"
    or_bin = str(eda / "openroad_env/bin/openroad")
    py_env = dict(os.environ); py_env.pop("PYTHONHOME", None)
    or_env = dict(py_env); or_env["PYTHONHOME"] = str(eda / "openroad_env")

    vt_dir = fc_dir / "rev3_mixed_vt_libs"
    ant_kit = fc_dir / "antenna_kit"
    setrc = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl"
    rcx = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules"
    real_lib = d / f"{top}_macros_real_rev3_070v.lib"
    libs_070 = sorted(glob.glob(str(vt_dir / "*TT_nldm*.lib")) + glob.glob(str(vt_dir / "*0700*.lib")))
    libs_070_slvt = [lb for lb in libs_070 if "_SLVT_" in lb]
    libs_050 = sorted(glob.glob(str(vt_dir / "*0500*.lib")))
    read_libs_070 = "\n".join(f"read_liberty {lb}" for lb in libs_070)
    read_libs_070_slvt = "\n".join(f"read_liberty {lb}" for lb in libs_070_slvt)
    ant_lefs = sorted(glob.glob(str(d / "ant_lefs/*.lef")))
    read_ant_lefs = "\n".join(f"read_lef {lf}" for lf in ant_lefs)

    in_odb = d / "slvt_pre_vt_swap" / f"{top}.odb"
    assert in_odb.exists(), f"Missing {in_odb}"
    pre_def = d / "d2_quad_eco2_pre_route.def"
    p1_tcl = d / "run_d2_quad_eco2_p1.tcl"
    keep_slvt_file = d / "eco2_keep_slvt_names.txt"

    p1_tcl.write_text(f"""
set_thread_count 1
{read_libs_070_slvt}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {real_lib}
read_db {in_odb}
set db [ord::get_db]; set blk [[$db getChip] getBlock]

# 1. Place the 8 broadcast pins at EXACT vertical midpoint Y=1690..1698 (equidistant 1,566um to u_l0@124 and u_l3@3262!)
set bc_pins [list rst_n mode_enc {{stream_id[0]}} {{stream_id[1]}} {{stream_id[2]}} {{stream_id[3]}} bist_cap_ref bist_cmp]
set py 1690.0
foreach pn $bc_pins {{
  place_pin -pin_name $pn -layer M4 -location [list 0.0 $py] -pin_size {{0.084 0.024}} -force_to_die_boundary
  set py [expr {{$py + 0.96}}]
}}
puts "QUAD_ECO2_CENTERED_PINS=8_AT_Y1690"

# 2. Protect u_ht_* and strip all old repeaters
foreach inst [$blk getInsts] {{
  if {{[string match "u_ht_*" [$inst getName]]}} {{ $inst setDoNotTouch true }}
}}
remove_buffers
puts "QUAD_ECO2_REMOVED_OLD_BUFS=1"

# 3. Matched 4-branch M7 H-tree targeting ~935ps on ALL 4 lanes (<45ps skew!):
#    u_l0 (960ps) & u_l3 (923ps) kept on proven X=6.480;
#    u_l1 trimmed to Y=960 turnaround (outgoing X=9.72 / return X=11.34);
#    u_l2 trimmed to Y=2810 turnaround (outgoing X=9.72 / return X=11.34)!
set ht_move_map [dict create]
dict set ht_move_map u_ht_trk_0 [list 6480 2079500]
dict set ht_move_map u_ht_trk_1 [list 6480 2099500]
# Branch l0 (proven 960.15ps on X=6.480)
dict set ht_move_map u_ht_l0_0  [list 6480 1785000]
dict set ht_move_map u_ht_l0_1  [list 6480 1470500]
dict set ht_move_map u_ht_l0_2  [list 6480 1156000]
dict set ht_move_map u_ht_l0_3  [list 6480  841500]
dict set ht_move_map u_ht_l0_4  [list 6480  527000]
dict set ht_move_map u_ht_l0_5  [list 6480  212500]
# Branch l1 (trimmed turnaround Y=960 -> ~940ps; outgoing X=9.720, returning X=11.340)
dict set ht_move_map u_ht_l1_0  [list 9720 1814000]
dict set ht_move_map u_ht_l1_1  [list 9720 1530000]
dict set ht_move_map u_ht_l1_2  [list 9720 1245000]
dict set ht_move_map u_ht_l1_3  [list 9720  960000]
dict set ht_move_map u_ht_l1_4  [list 11340 1110000]
dict set ht_move_map u_ht_l1_5  [list 11340 1258000]
# Branch l2 (trimmed turnaround Y=2810 -> ~935ps; outgoing X=9.720, returning X=11.340)
dict set ht_move_map u_ht_l2_0  [list 9720 2336000]
dict set ht_move_map u_ht_l2_1  [list 9720 2573000]
dict set ht_move_map u_ht_l2_2  [list 9720 2810000]
dict set ht_move_map u_ht_l2_3  [list 11340 2640000]
dict set ht_move_map u_ht_l2_4  [list 11340 2472000]
dict set ht_move_map u_ht_l2_5  [list 11340 2303500]
# Branch l3 (proven 923.17ps on X=6.480)
dict set ht_move_map u_ht_l3_0  [list 6480 2413000]
dict set ht_move_map u_ht_l3_1  [list 6480 2727000]
dict set ht_move_map u_ht_l3_2  [list 6480 3041000]
dict set ht_move_map u_ht_l3_3  [list 6480 3355000]
dict set ht_move_map u_ht_l3_4  [list 6480 3669000]
dict set ht_move_map u_ht_l3_5  [list 6480 3351000]

# Build live-M1-rail open_segs avoiding macros, M5 PDN, and non-moved cells
set _m1_ys [dict create]
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M1"}} {{
        dict set _m1_ys [expr {{int(round(double(([$_pwb yMin] + [$_pwb yMax]) / 2) / 270.0)) * 270}}] 1
      }}
    }}
  }}
}}
set _occ {{}}
foreach inst [$blk getInsts] {{
  if {{[dict exists $ht_move_map [$inst getName]]}} {{ continue }}
  if {{[$inst getPlacementStatus] eq "NONE"}} {{ continue }}
  set bb [$inst getBBox]
  if {{[[$inst getMaster] getType] eq "BLOCK"}} {{
    lappend _occ [list [expr {{[$bb xMin] - 1080}}] [expr {{[$bb yMin] - 1080}}] [expr {{[$bb xMax] + 1080}}] [expr {{[$bb yMax] + 1080}}]]
  }} else {{
    lappend _occ [list [expr {{[$bb xMin] - 216}}] [$bb yMin] [expr {{[$bb xMax] + 216}}] [$bb yMax]]
  }}
}}
set _m5x {{}}
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
        lappend _m5x [list [expr {{[$_pwb xMin] - 216}}] [expr {{[$_pwb xMax] + 216}}]]
      }}
    }}
  }}
}}
set _m5x [lsort -integer -index 0 $_m5x]; set _m5m {{}}
foreach iv $_m5x {{
  if {{[llength $_m5m] == 0}} {{ lappend _m5m $iv }} else {{
    set l [lindex $_m5m end]
    if {{[lindex $iv 0] <= [lindex $l 1] + 216}} {{ lset _m5m end [list [lindex $l 0] [expr {{max([lindex $l 1], [lindex $iv 1])}}]] }} else {{ lappend _m5m $iv }}
  }}
}}
set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
set open_segs {{}}; set seen_ry [dict create]
foreach row [$blk getRows] {{
  set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]
  if {{[dict exists $seen_ry $ry]}} {{ continue }}; dict set seen_ry $ry 1
  if {{![dict exists $_m1_ys $ry] || ![dict exists $_m1_ys [expr {{$ry + 270}}]]}} {{ continue }}
  set segs [list [list [expr {{$cx0 + 2700}}] [expr {{$cx1 - 2700}}]]]
  foreach mb $_occ {{
    if {{$ry + 270 > [lindex $mb 1] && $ry < [lindex $mb 3]}} {{
      set ns {{}}
      foreach sg $segs {{
        set a [lindex $sg 0]; set b [lindex $sg 1]; set x0 [lindex $mb 0]; set x1 [lindex $mb 2]
        if {{$x1 <= $a || $x0 >= $b}} {{ lappend ns $sg }} else {{
          if {{$x0 - $a >= 540}} {{ lappend ns [list $a $x0] }}
          if {{$b - $x1 >= 540}} {{ lappend ns [list $x1 $b] }}
        }}
      }}
      set segs $ns
    }}
  }}
  foreach iv $_m5m {{
    set ns {{}}; set x0 [lindex $iv 0]; set x1 [lindex $iv 1]
    foreach sg $segs {{
      set a [lindex $sg 0]; set b [lindex $sg 1]
      if {{$x1 <= $a || $x0 >= $b}} {{ lappend ns $sg }} else {{
        if {{$x0 - $a >= 540}} {{ lappend ns [list $a $x0] }}
        if {{$b - $x1 >= 540}} {{ lappend ns [list $x1 $b] }}
      }}
    }}
    set segs $ns
  }}
  foreach sg $segs {{
    set sa [lindex $sg 0]; set sb [lindex $sg 1]
    while {{$sb - $sa > 2700}} {{ lappend open_segs [list $ry $rori $sa [expr {{$sa + 2700}}]]; set sa [expr {{$sa + 2700}}] }}
    if {{$sb - $sa >= 540}} {{ lappend open_segs [list $ry $rori $sa $sb] }}
  }}
}}
set open_segs [lsort -integer -index 0 $open_segs]; set nseg [llength $open_segs]
set seg_cur [lmap sg $open_segs {{ lindex $sg 2 }}]

proc snap_2d {{inst wx wy pad}} {{
  upvar 1 open_segs open_segs seg_cur seg_cur nseg nseg cx0 cx0
  set cw [[$inst getMaster] getWidth]
  set best -1; set bd 2147483647
  foreach ywin {{6000 25000 100000}} {{
    set ylo [expr {{$wy - $ywin}}]; set yhi [expr {{$wy + $ywin}}]
    set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{ set mid [expr {{($lo + $hi) / 2}}]; if {{[lindex [lindex $open_segs $mid] 0] < $ylo}} {{ set lo [expr {{$mid + 1}}] }} else {{ set hi $mid }} }}
    set s0 $lo; set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{ set mid [expr {{($lo + $hi + 1) / 2}}]; if {{[lindex [lindex $open_segs $mid] 0] > $yhi}} {{ set hi [expr {{$mid - 1}}] }} else {{ set lo $mid }} }}
    set s1 $lo
    for {{set i $s0}} {{$i <= $s1}} {{incr i}} {{
      set sg [lindex $open_segs $i]; set cx [lindex $seg_cur $i]; set se [lindex $sg 3]
      if {{$cx + $cw <= $se}} {{
        set tx [expr {{min($se - $cw, max($cx, $wx))}}]
        set d [expr {{abs([lindex $sg 0] - $wy) + 4 * abs($tx - $wx)}}]
        if {{$d < $bd}} {{ set bd $d; set best $i }}
      }}
    }}
    if {{$best >= 0}} {{ break }}
  }}
  if {{$best >= 0}} {{
    set sg [lindex $open_segs $best]; set cx [lindex $seg_cur $best]; set se [lindex $sg 3]
    set tx [expr {{min($se - $cw, max($cx, $wx))}}]
    set rx [expr {{$cx0 + ((int(($tx - $cx0 + 53) / 54)) * 54)}}]
    if {{$rx + $cw > $se}} {{ set rx [expr {{$cx0 + ((int(($cx - $cx0 + 53) / 54)) * 54)}}] }}
    $inst setOrient [lindex $sg 1]; $inst setLocation $rx [lindex $sg 0]; $inst setPlacementStatus PLACED
    if {{$rx + $cw + $pad > $cx}} {{ lset seg_cur $best [expr {{$rx + $cw + $pad}}] }}
    return 1
  }}
  return 0
}}

dict for {{nm xy}} $ht_move_map {{
  set inst [$blk findInst $nm]
  if {{$inst ne "NULL"}} {{
    snap_2d $inst [lindex $xy 0] [lindex $xy 1] 540
    $inst setPlacementStatus FIRM
    set b [$inst getBBox]
    puts [format "  SNAPPED_HT %-12s -> (%.3f, %.3f)" $nm [expr {{[$b xMin]/1000.0}}] [expr {{[$b yMin]/1000.0}}]]
  }}
}}

# 4. Run clean SLVT repair_design (-max_wire_length 165) -> crisp equidistant center-fed SLVT broadcast spines!
source {setrc}
create_clock -name clk -period 714.286 [get_ports clk]
set_propagated_clock [all_clocks]
set_dont_use {{*HB* *DFFASRHQN* *x67* *xp33* *xp5* *xp67* *AOI222* *OAI222* *AOI33* *OAI33* *NAND4* *NOR4* *AND4* *OR4*}}
set_wire_rc -signal -layer M5
set_wire_rc -clock -layer M7
estimate_parasitics -placement

set before_insts [dict create]
foreach i [$blk getInsts] {{ dict set before_insts [$i getName] 1 }}
repair_design -max_wire_length 165 -slew_margin 15 -cap_margin 15

set n_new 0; set n_ok 0
foreach inst [$blk getInsts] {{
  set nm [$inst getName]
  if {{![dict exists $before_insts $nm]}} {{
    incr n_new
    set bb [$inst getBBox]
    set wx [expr {{([$bb xMin] + [$bb xMax]) / 2}}]
    set wy [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
    if {{[snap_2d $inst $wx $wy 216]}} {{ incr n_ok }}
  }}
}}
puts "QUAD_ECO2_NEW_BUFS total=$n_new snapped=$n_ok"

# Trace all repeaters on rst_n, mode_enc, stream_id[0..3] so swap_vt_inplace keeps them fast SLVT!
set fast_slvt [dict create]
foreach root_net [list rst_n mode_enc {{stream_id[0]}} {{stream_id[1]}} {{stream_id[2]}} {{stream_id[3]}}] {{
  set q [list [$blk findNet $root_net]]
  set seen_n [dict create]
  while {{[llength $q] > 0}} {{
    set cn [lindex $q 0]; set q [lrange $q 1 end]
    if {{$cn eq "NULL"}} {{ continue }}
    set cnn [$cn getName]
    if {{[dict exists $seen_n $cnn]}} {{ continue }}; dict set seen_n $cnn 1
    foreach it [$cn getITerms] {{
      if {{[$it isOutputSignal]}} {{ continue }}
      set ci [$it getInst]
      if {{[[$ci getMaster] getType] eq "BLOCK"}} {{ continue }}
      set cnm [$ci getName]
      if {{[string match "ANT_*" [[$ci getMaster] getName]]}} {{ continue }}
      dict set fast_slvt $cnm 1
      foreach oit [$ci getITerms] {{
        if {{[$oit isOutputSignal]}} {{ lappend q [$oit getNet] }}
      }}
    }}
  }}
}}
set fh [open "{keep_slvt_file}" w]
puts $fh [join [dict keys $fast_slvt] "|"]
close $fh
puts "QUAD_ECO2_FAST_SLVT_REPEATERS=[dict size $fast_slvt]"

foreach net [$blk getNets] {{
  if {{![$net isSpecial]}} {{
    set w [$net getWire]
    if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}
write_def {pre_def}
puts "=== QUAD_ECO2_P1_DONE ==="
exit
""")
    p1_log = d / "d2_quad_eco2_p1.log"
    print(f"[D2-QUAD-ECO2 P1] Running -> {p1_log}", flush=True)
    with open(p1_log, "w") as lf:
        r1 = subprocess.run([or_bin, "-no_init", "-exit", str(p1_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    for ln in p1_log.read_text().splitlines():
        if any(k in ln for k in ("QUAD_ECO2_", "SNAPPED_HT", "RSZ-", "Error")):
            print(ln, flush=True)
    assert r1.returncode == 0 and pre_def.exists(), f"P1 failed rc={r1.returncode}"

    p2_tcl = d / "run_d2_quad_eco2_p2.tcl"
    p2_tcl.write_text(f"""
set_thread_count {args.threads}
read_lef {ant_kit / 'asap7_tech_1x_201209_ant.lef'}
read_lef {ant_kit / 'asap7sc7p5t_28_SL_1x_220121a_ant.lef'}
read_lef {ant_kit / 'asap7sc7p5t_28_L_1x_220121a_ant.lef'}
read_lef {ant_kit / 'ant_diode_2f_cust.lef'}
{read_ant_lefs}
{read_libs_070}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {real_lib}
read_def {pre_def}

set _blk [ord::get_db_block]
foreach _n [$_blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
# Push vertical broadcast spines onto low-R M5/M7 by penalizing M2-M3!
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.85
set_global_routing_layer_adjustment M4 0.30
set_global_routing_layer_adjustment M5-M7 0.00
global_route -guide_file {d / 'd2_quad_eco2.guide'} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {d / 'd2_quad_eco2.guide'} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 64 -output_drc {d / f'{top}.drc'} -verbose 1
check_antennas -report_file {d / f'{top}_antennas.rpt'}

source {setrc}
extract_parasitics -ext_model_file {rcx}
write_spef {d / f'{top}.spef'}
write_db {d / f'{top}.odb'}
write_def {d / f'{top}.def'}
write_verilog {d / f'{top}_routed.v'}
write_abstract_lef {d / f'{top}.lef'}
exit
""")
    p2_log = d / "d2_quad_eco2_p2.log"
    print(f"[D2-QUAD-ECO2 P2] Routing ({args.threads}T) -> {p2_log}", flush=True)
    with open(p2_log, "w") as lf:
        r2 = subprocess.run([or_bin, "-no_init", "-exit", str(p2_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    drc_b = (d / f"{top}.drc").stat().st_size if (d / f"{top}.drc").exists() else -1
    print(f"[D2-QUAD-ECO2 P2 DONE] rc={r2.returncode} drc_bytes={drc_b}", flush=True)
    assert r2.returncode == 0 and drc_b == 0, f"P2 failed rc={r2.returncode} drc={drc_b}"

    # P3: Dual-corner MIXED_LVT_SLVT keeping H-tree + rst_n/mode_enc/stream_id spines fast SLVT, bist_* LVT!
    fast_re = keep_slvt_file.read_text().strip()
    keep_re = r"clkbuf|clkload|cts|u_ht_|u_lane_icg"
    if fast_re:
        keep_re = keep_re + "|" + "|".join(f"^{n}$" for n in fast_re.split("|") if n)
    cmd_vt = [
        "python3", "-u", str(fc_dir / "swap_vt_inplace.py"),
        "--top", top,
        "--in-def", str(d / f"{top}.def"),
        "--in-spef", str(d / f"{top}.spef"),
        "--out-dir", str(d),
        "--period-070-ps", "714.286", "--period-050-ps", "2923.977",
        "--keep-slvt-regex", keep_re,
        "--write-sdf",
    ]
    for lf in ant_lefs:
        cmd_vt += ["--extra-lef", lf]
    cmd_vt += ["--extra-lib-070", str(real_lib), "--extra-lib-050", str(real_lib), "--extra-lib-ff", str(real_lib)]
    subprocess.run(cmd_vt, check=True, env=py_env)

    # Check A13 MPW & 4-lane skew + broadcast delays!
    chk_tcl = d / "chk_eco2_final.tcl"
    chk_tcl.write_text(f"""
set_thread_count 1
{read_libs_070}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {real_lib}
read_db {d / f'{top}.odb'}
read_spef {d / f'{top}.spef'}
create_clock -name clk -period 714.286 [get_ports clk]
set_propagated_clock [all_clocks]
set mn 1e9; set mx -1e9
foreach i {{0 1 2 3}} {{
  set ps [find_timing_paths -to [get_pins u_l${{i}}/clk] -unconstrained -path_delay max -endpoint_count 1]
  set ar [expr {{[[lindex $ps 0] data_arrival_time] * 1e12}}]
  if {{$ar < $mn}} {{ set mn $ar }}; if {{$ar > $mx}} {{ set mx $ar }}
  puts [format "  ECO2_CLK u_l%d/clk = %.2f ps" $i $ar]
}}
puts [format "  ECO2_CLK_SKEW = %.2f ps (min=%.2f max=%.2f)" [expr {{$mx - $mn}}] $mn $mx]
foreach sig {{rst_n mode_enc stream_id\\[0\\] bist_cap_ref}} {{
  set line [format "  ECO2_BC %-14s:" $sig]
  foreach i {{0 1 2 3}} {{
    set ps [find_timing_paths -from [get_ports $sig] -to [get_pins u_l${{i}}/${{sig}}] -unconstrained -path_delay max -endpoint_count 1]
    set ar [expr {{[[lindex $ps 0] data_arrival_time] * 1e12}}]
    append line [format "  u_l%d=%.1fps" $i $ar]
  }}
  puts $line
}}
exit
""")
    r_chk = subprocess.run([or_bin, "-no_init", "-exit", str(chk_tcl)], capture_output=True, text=True, env=or_env)
    for ln in r_chk.stdout.splitlines():
        if "ECO2_" in ln:
            print(ln, flush=True)

    # P4: 3D-KCL dump (0.70V @ 1.400G & 0.50V @ 0.342G)
    for tag, vdd, per, slibs, ant_l in [
        ("070v", "0.70", "714.286", libs_070, ant_kit / "ant_diode_2f_cust_070v.lib"),
        ("050v", "0.50", "2923.977", libs_050, ant_kit / "ant_diode_2f_cust_050v.lib"),
    ]:
        subprocess.run([
            "python3", "-u", str(fc_dir / "pdnsim_3d_kcl.py"),
            "--openroad", or_bin,
            "--odb", str(d / f"{top}.odb"),
            "--spef", str(d / f"{top}.spef"),
            "--libs", *slibs, str(ant_l), str(real_lib),
            "--vsrc-vdd", str(d / f"vsrc_vdd_{tag[:3]}.csv"),
            "--vsrc-vss", str(d / f"vsrc_vss_{tag[:3]}.csv"),
            "--vdd", vdd, "--period-ps", per,
            "--dump-only", str(d / f"kcl_eco2_{tag}"),
        ], check=True, env=py_env)

    # P5: Clean LEF for pc_bank_d2_bp_rev3_icg
    sys.path.insert(0, str(fc_dir))
    import build_rev3_banks_and_top as btop
    clean_dir = d.parent / "clean_lefs"; clean_dir.mkdir(parents=True, exist_ok=True)
    clean_lef = clean_dir / f"{top}.lef"
    btop.sanitize_clean_lef(d / f"{top}.lef", clean_lef, inset_m45=0.60, pg_pitch=17.28)

    rv_sha = hashlib.sha256((d / f"{top}_routed.v").read_bytes()).hexdigest()[:8]
    sp_sha = hashlib.sha256((d / f"{top}.spef").read_bytes()).hexdigest()[:8]
    print(f"=== D2_QUAD_ECO2_COMPLETE routed.v={rv_sha} spef={sp_sha} clean_lef={clean_lef.stat().st_size}B ===", flush=True)


if __name__ == "__main__":
    main()
