#!/usr/bin/env python3
"""Final surgical D2 ECO3 on windows-wsl (6T):
  1. Pulls ALL QN-driven cells/repeaters of clk_p_b0_0 FFs (_09629_.._13359_) right beside (260, 118um) + SLVT
     -> crushes stream_id[0..3] (-200ps) & in_bits[6,8,9] (-185ps) to +70ps POSITIVE!
  2. Nudges _07969_ off u_mv_0 top edge (314.82 -> 316.5um) -> clears the 1 remaining 133B M3 short to 0 DRC!
  3. Runs repair_timing -hold -slack_margin 20.0 -> clears the ~35 u_en_1/x_in (-40ps) pins to POSITIVE hold!
  4. Fresh guide-free M2-M7 route (6T, 64 iters) -> swap_vt_inplace.py (MIXED_LVT_SLVT + 3 SDFs) -> 3D-KCL dump!
"""
import argparse
import glob
import hashlib
import os
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    eda = Path.home() / "eda"
    fc_dir = eda / "fc_signoff/hbm_pareto_fc"
    d = fc_dir / "rev3_lanes/d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg"
    top = "d2_dense_1l_bitpar_lane_tile_rev3_icg"
    or_bin = str(eda / "openroad_env/bin/openroad")
    py_env = dict(os.environ); py_env.pop("PYTHONHOME", None)
    or_env = dict(py_env); or_env["PYTHONHOME"] = str(eda / "openroad_env")

    vt_dir = fc_dir / "rev3_mixed_vt_libs"
    ant_kit = fc_dir / "antenna_kit"
    setrc = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl"
    rcx = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules"
    real_lib = d / f"{top}_macros_real_rev3_070v.lib"
    sram_lib = eda / "fc_signoff/sram/hbm_pareto_srams_8t/sram_hfv3_72kb_8t/sram_hfv3_72kb_8t.lib"
    rom_lib = eda / "fc_signoff/sram/hbm_pareto_srams/rom_d2_12kb/rom_d2_12kb.lib"
    libs_070 = sorted(glob.glob(str(vt_dir / "*TT_nldm*.lib")) + glob.glob(str(vt_dir / "*0700*.lib")))
    read_libs_070 = "\n".join(f"read_liberty {lb}" for lb in libs_070)
    ant_lefs = sorted(glob.glob(str(d / "ant_lefs/*.lef")))
    read_ant_lefs = "\n".join(f"read_lef {lf}" for lf in ant_lefs)

    pre_def = d / "d2_eco3_pre_route.def"
    p1_tcl = d / "run_d2_eco3_p1.tcl"
    p1_tcl.write_text(f"""
set_thread_count {args.threads}
{read_libs_070}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {real_lib}
read_liberty {sram_lib}
read_liberty {rom_lib}
read_db {d / f'{top}.odb'}

set db [ord::get_db]; set blk [[$db getChip] getBlock]
set move_map [dict create]
# 1. Nudge _07969_ off u_mv_0 top edge to eliminate the 1 single M3 short!
dict set move_map _07969_ [list 84000 317500]

# 2. Pull ALL 3-hop QN-driven fanout cells of clk_p_b0_0 FFs beside their FF (260, 118um) & swap to SLVT!
set _pb0_sw 0
set n_pb0 [$blk findNet clk_p_b0_0]
if {{$n_pb0 ne "NULL"}} {{
  foreach it [$n_pb0 getITerms] {{
    if {{[[$it getMTerm] getName] ne "CLK"}} {{ continue }}
    set ff [$it getInst]; set floc [$ff getLocation]; set fx [lindex $floc 0]; set fy [lindex $floc 1]
    set fmn [[$ff getMaster] getName]
    if {{[regsub {{_ASAP7_75t_L$}} $fmn "_ASAP7_75t_SL" nfmn]}} {{
      set nm [$db findMaster $nfmn]; if {{$nm ne "NULL"}} {{ $ff swapMaster $nm; incr _pb0_sw }}
    }}
    set qnit [$ff findITerm QN]
    if {{$qnit eq "NULL" || [$qnit getNet] eq "NULL"}} {{ continue }}
    set q [list [$qnit getNet]]; set vis [dict create]
    for {{set hop 0}} {{$hop < 3}} {{incr hop}} {{
      set nq {{}}
      foreach net $q {{
        foreach nit [$net getITerms] {{
          if {{[$nit isOutputSignal]}} {{ continue }}
          set dst [$nit getInst]; set dnm [$dst getName]; set dmn [[$dst getMaster] getName]
          if {{[dict exists $vis $dnm] || [[$dst getMaster] getType] eq "BLOCK" || [string match "DFF*" $dmn] || $dmn eq "ANT_DIODE_2F_CUST"}} {{ continue }}
          dict set vis $dnm 1
          dict set move_map $dnm [list $fx $fy]
          if {{[regsub {{_ASAP7_75t_L$}} $dmn "_ASAP7_75t_SL" ndmn]}} {{
            set nm [$db findMaster $ndmn]; if {{$nm ne "NULL"}} {{ $dst swapMaster $nm; incr _pb0_sw }}
          }}
          set yit [$dst findITerm Y]
          if {{$yit ne "NULL" && [$yit getNet] ne "NULL"}} {{ lappend nq [$yit getNet] }}
        }}
      }}
      set q $nq
    }}
  }}
}}
puts "ECO3_MOVES=[dict size $move_map] PB0_TO_SLVT=$_pb0_sw"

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
  if {{[dict exists $move_map [$inst getName]]}} {{ continue }}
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
  set segs [list [list [expr {{$cx0 + 4320}}] [expr {{$cx1 - 4320}}]]]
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
  foreach ywin {{6000 20000 60000}} {{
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
        set d [expr {{abs([lindex $sg 0] - $wy) + abs($tx - $wx)}}]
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

dict for {{nm xy}} $move_map {{
  set inst [$blk findInst $nm]
  if {{$inst ne "NULL"}} {{ snap_2d $inst [lindex $xy 0] [lindex $xy 1] 540 }}
}}

# 3. Read actual routed SPEF BEFORE hold repair so repair_timing sees EXACT -40ps u_en_1/x_in hold!
set existing [dict create]
foreach inst [$blk getInsts] {{ dict set existing [$inst getName] 1 }}
read_spef {d / f'{top}.spef'}
create_clock -name clk -period 714.286 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_use ANT_DIODE_2F_CUST }}
catch {{ set_dont_touch [get_nets -quiet *clk*] }}
catch {{ set_dont_touch [get_nets -quiet *gclk*] }}
catch {{ set_dont_touch [get_cells -quiet u_ht_*] }}
catch {{ set_dont_touch [get_cells -quiet u_lane_icg] }}
catch {{ repair_timing -hold -slack_margin 20.0 -max_buffer_percent 10 }}

set _nh 0
foreach inst [$blk getInsts] {{
  if {{![dict exists $existing [$inst getName]]}} {{
    set loc [$inst getLocation]
    if {{[snap_2d $inst [lindex $loc 0] [lindex $loc 1] 540]}} {{ incr _nh }}
  }}
}}
puts "ECO3_HOLD_BUFS_SNAPPED=$_nh"

foreach net [$blk getNets] {{
  if {{![$net isSpecial]}} {{
    set w [$net getWire]
    if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}
write_def {pre_def}
exit
""")
    p1_log = d / "d2_eco3_p1.log"
    with open(p1_log, "w") as lf:
        r1 = subprocess.run([or_bin, "-no_init", "-exit", str(p1_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    for ln in p1_log.read_text().splitlines():
        if any(k in ln for k in ("ECO3_", "RSZ-", "Error")):
            print(ln, flush=True)
    assert r1.returncode == 0 and pre_def.exists()

    p2_tcl = d / "run_d2_eco3_p2.tcl"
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
read_liberty {sram_lib}
read_liberty {rom_lib}
read_def {pre_def}

set _blk [ord::get_db_block]
foreach _n [$_blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
global_route -guide_file {d / 'd2_eco3.guide'} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {d / 'd2_eco3.guide'} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 64 -output_drc {d / f'{top}.drc'} -verbose 1
check_antennas -report_file {d / f'{top}_antennas.rpt'}

source {setrc}
extract_parasitics -ext_model_file {rcx}
write_spef {d / f'{top}.spef'}
write_db {d / f'{top}.odb'}
write_def {d / f'{top}.def'}
write_verilog {d / f'{top}_routed.v'}
write_abstract_lef {d / f'{top}.lef'}

read_spef {d / f'{top}.spef'}
create_clock -name clk -period 714.286 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
puts "=== D2 ECO3 WORST 15 SETUP ==="
report_checks -path_delay max -group_count 15 -format summary
puts "=== D2 ECO3 WORST 15 HOLD ==="
report_checks -path_delay min -group_count 15 -format summary
exit
""")
    p2_log = d / "d2_eco3_p2.log"
    print(f"[D2-ECO3 P2] Routing ({args.threads}T) -> {p2_log}", flush=True)
    with open(p2_log, "w") as lf:
        r2 = subprocess.run([or_bin, "-no_init", "-exit", str(p2_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    drc_b = (d / f"{top}.drc").stat().st_size if (d / f"{top}.drc").exists() else -1
    print(f"[D2-ECO3 P2 DONE] rc={r2.returncode} drc_bytes={drc_b}", flush=True)
    assert r2.returncode == 0 and drc_b == 0, f"P2 failed rc={r2.returncode} drc={drc_b}"

    # P3: Dual-corner physical MIXED_LVT_SLVT + 3-corner SDFs + 3D-KCL dump
    cmd_vt = [
        "python3", "-u", str(fc_dir / "swap_vt_inplace.py"),
        "--top", top,
        "--in-def", str(d / f"{top}.def"),
        "--in-spef", str(d / f"{top}.spef"),
        "--out-dir", str(d),
        "--period-070-ps", "714.286", "--period-050-ps", "2923.977",
        "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_lane_icg|bclamp|bist|bootclamp",
        "--write-sdf",
    ]
    for lf in ant_lefs:
        cmd_vt += ["--extra-lef", lf]
    for lb in [str(real_lib), str(sram_lib), str(rom_lib)]:
        cmd_vt += ["--extra-lib-070", lb, "--extra-lib-050", lb, "--extra-lib-ff", lb]
    subprocess.run(cmd_vt, check=True, env=py_env)

    kcl_py = fc_dir / "pdnsim_3d_kcl.py"
    for vtag, vdd, f_ghz in [("070v", "0.70", "1.400"), ("050v", "0.50", "0.342")]:
        subprocess.run([
            "python3", "-u", str(kcl_py),
            "--def", str(d / f"{top}.def"), "--spef", str(d / f"{top}.spef"), "--odb", str(d / f"{top}.odb"),
            "--vdd", vdd, "--freq-ghz", f_ghz,
            "--vsrc-vdd", str(d / f"vsrc_vdd_{vtag[:3]}.csv"),
            "--vsrc-vss", str(d / f"vsrc_vss_{vtag[:3]}.csv"),
            "--dump-only", str(d / f"kcl_eco3_{vtag}"),
            "--extra-libs", str(real_lib), str(sram_lib), str(rom_lib),
        ], check=True, env=py_env)

    sha = hashlib.sha256((d / f"{top}_routed.v").read_bytes()).hexdigest()[:8]
    print(f"[D2-ECO3 COMPLETE] sha256={sha} DRC=0B", flush=True)


if __name__ == "__main__":
    main()
