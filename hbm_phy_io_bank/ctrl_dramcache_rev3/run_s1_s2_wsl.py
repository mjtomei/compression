#!/usr/bin/env python3
"""Step 6a: Placement + Unified Co-Located Zero-Skew CTS + 0.70V Setup Repair on windows-wsl
for pc_hbm3e_ctrl_rev3 (Stage-K3, sha256=609239574e17, 259.200 x 237.600 um, S/N pin split).
Uses antenna-annotated LEFs (SLVT + LVT + ANT_DIODE_2F_CUST) so downstream PDN/Antenna/MIXED_LVT_SLVT
run cleanly in-place on the exact same OpenROAD DB!
"""
from __future__ import annotations

import subprocess
import sys

WDIR = "/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev3/pc_hbm3e_ctrl_rev3"
ANT_KIT = "/home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit"
MVT_LIBS = "/home/matt/eda/fc_signoff/hbm_pareto_fc/rev3_mixed_vt_libs"
ASAP = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7"

DONT_USE_PATS = (
    "*/*xp25_* */*xp33_* */*xp5_* */HB*_* */DFFASRHQN* "
    "*/NAND4* */NAND5* */NOR4* */NOR5* "
    "*/AND4* */AND5* */OR4* */OR5* "
    "*/AOI222* */OAI222* */AOI32* */OAI32* */AOI33* */OAI33* "
    "*/AOI211* */OAI211* */AOI311* */OAI311* "
    "*/AO3* */OA3* */FA* */HA* */MAJ* */A2O1* */O2A1*"
)

SL_TT_LIBS = f"""
read_liberty {MVT_LIBS}/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib
"""

S1_TCL = f"""
read_lef {ANT_KIT}/asap7_tech_1x_201209_ant.lef
read_lef {ANT_KIT}/asap7sc7p5t_28_SL_1x_220121a_ant.lef
read_lef {ANT_KIT}/asap7sc7p5t_28_L_1x_220121a_ant.lef
read_lef {ANT_KIT}/ant_diode_2f_cust.lef
{SL_TT_LIBS}
read_verilog {WDIR}/pc_hbm3e_ctrl_rev3_dbt.v
link_design pc_hbm3e_ctrl_rev3
foreach pat {{{DONT_USE_PATS}}} {{ catch {{ set_dont_use [get_lib_cells $pat] }} }}
catch {{ set_dont_use ANT_DIODE_2F_CUST }}

create_clock -name clk -period 725.0 [get_ports clk]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_transition 250.0 [current_design]
set_load 2.0 [all_outputs]

initialize_floorplan -die_area "0 0 259.200 237.600" -core_area "4.320 4.320 254.880 233.280" -site asap7sc7p5t
source {ASAP}/openRoad/make_tracks.tcl
proc port_names {{pats}} {{
  set res {{}}
  foreach p [get_ports -quiet $pats] {{ lappend res [get_full_name $p] }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [port_names {{mtc_* dbc0_* dbc1_* buf_* mbpf_* hbm_* clk rst_n}}]
set_io_pin_constraint -region top:*    -pin_names [port_names {{host_* bk_* codec_* cfg_* csr_* compact_* stat_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M3 M5}} -min_distance 2 -min_distance_in_tracks

source {ASAP}/setRC.tcl
# Use calibrated 1x OpenRCX 3D-SPEF wire RC RIGHT IN S1 so timing-driven GPL sees real coupled wire delay!
set_wire_rc -signal -resistance 2.5e-2 -capacitance 2.5e-1
set_wire_rc -clock  -layer M4
set_false_path -from [get_ports rst_n]
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02

# FULL Timing-Driven + Routability-Driven GPL on PAR-INV-DBT netlist (rst_n buffered + false-pathed -> fast, zero hang!)
global_placement -routability_driven -timing_driven -density 0.46
set_placement_padding -global -left 2 -right 2
detailed_placement

# Find exact placed clk port coordinate and co-locate ALL 7 clock roots right next to it (<2ps port skew!)
set db_s [ord::get_db]
set blk_s [[$db_s getChip] getBlock]
set clk_bt [$blk_s findBTerm "clk"]
set clk_bb [[lindex [$clk_bt getBPins] 0] getBBox]
set clk_x [expr {{([$clk_bb xMin] + [$clk_bb xMax]) / 2}}]
set clk_y 12000
if {{$clk_x < 25000}} {{ set clk_x 25000 }}
if {{$clk_x > 230000}} {{ set clk_x 230000 }}
puts "CLK_PORT_LOC x=$clk_x y=$clk_y" ; flush stdout

set clk_net [$blk_s findNet "clk"]
set m_icg [$db_s findMaster "ICGx4_ASAP7_75t_SL"]
set m_hi  [$db_s findMaster "TIEHIx1_ASAP7_75t_SL"]
set m_lo  [$db_s findMaster "TIELOx1_ASAP7_75t_SL"]
set m_rb  [$db_s findMaster "BUFx16f_ASAP7_75t_SL"]
set hi_net [odb::dbNet_create $blk_s "cts_tiehi_net"]
set lo_net [odb::dbNet_create $blk_s "cts_tielo_net"]
set i_hi [odb::dbInst_create $blk_s $m_hi "u_cts_tiehi"]
set i_lo [odb::dbInst_create $blk_s $m_lo "u_cts_tielo"]
$i_hi setLocation [expr {{$clk_x - 5000}}] $clk_y; $i_hi setPlacementStatus PLACED
$i_lo setLocation [expr {{$clk_x - 4000}}] $clk_y; $i_lo setPlacementStatus PLACED
[$i_hi findITerm "H"] connect $hi_net
[$i_lo findITerm "L"] connect $lo_net

# 4 Spatial-Quadrant ungated roots (~3,660 sinks each = matches u_icg_q4/mshr!) ALL CO-LOCATED at clk_x!
set ung_its {{}}
set sum_x 0.0; set sum_y 0.0
foreach it [$clk_net getITerms] {{
  set inst [$it getInst]
  if {{![string match "ICG*" [[$inst getMaster] getName]]}} {{
    lappend ung_its $it
    set loc [$inst getLocation]
    set sum_x [expr {{$sum_x + [lindex $loc 0]}}]
    set sum_y [expr {{$sum_y + [lindex $loc 1]}}]
  }}
}}
set n_ung [llength $ung_its]
set mid_x [expr {{int($sum_x / $n_ung)}}]
set mid_y [expr {{int($sum_y / $n_ung)}}]
set n_roots 4
set r_nets {{}}
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set rn [odb::dbNet_create $blk_s "clk_ungated_r$r"]
  lappend r_nets $rn
  set rb [odb::dbInst_create $blk_s $m_icg "u_cts_ungated_r$r"]
  $rb setLocation [expr {{$clk_x - 3000 + $r * 1500}}] $clk_y
  $rb setPlacementStatus PLACED
  [$rb findITerm "CLK"]  connect $clk_net
  [$rb findITerm "ENA"]  connect $hi_net
  [$rb findITerm "SE"]   connect $lo_net
  [$rb findITerm "GCLK"] connect $rn
}}
foreach it $ung_its {{
  set loc [[$it getInst] getLocation]
  set qx [expr {{[lindex $loc 0] >= $mid_x ? 1 : 0}}]
  set qy [expr {{[lindex $loc 1] >= $mid_y ? 2 : 0}}]
  set rn [lindex $r_nets [expr {{$qx + $qy}}]]
  $it disconnect
  $it connect $rn
}}

# Co-locate the 3 real ICGx2 gates right next to clk port too (<2ps port skew!)
set ox 3500
foreach icgn {{u_icg_mshr.u_icg u_icg_q4.u_icg u_icg_vbq.u_icg}} {{
  set ci [$blk_s findInst $icgn]
  if {{$ci ne "NULL"}} {{
    $ci setLocation [expr {{$clk_x + $ox}}] $clk_y
    $ci setPlacementStatus PLACED
    incr ox 1500
  }}
}}

# Pre-balance u_icg_vbq (340 sinks -> 1 fewer CTS level) with 1x BUFx16f (~+28ps) right at clk_x
set vbq_icg [$blk_s findInst "u_icg_vbq.u_icg"]
if {{$vbq_icg ne "NULL"}} {{
  set vit [$vbq_icg findITerm "CLK"]
  $vit disconnect
  set bnet [odb::dbNet_create $blk_s "clk_vbq_bal_0"]
  set bi [odb::dbInst_create $blk_s $m_rb "u_cts_vbq_bal_0"]
  $bi setLocation [expr {{$clk_x + 8000}}] $clk_y
  $bi setPlacementStatus PLACED
  [$bi findITerm "A"] connect $clk_net
  [$bi findITerm "Y"] connect $bnet
  $vit connect $bnet
}}

detailed_placement
clock_tree_synthesis \\
  -root_buf BUFx16f_ASAP7_75t_SL \\
  -buf_list "BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL" \\
  -balance_levels \\
  -sink_clustering_enable \\
  -sink_clustering_size 32 \\
  -sink_clustering_max_diameter 60 \\
  -distance_between_buffers 500

# Immediately replace all 4 temporary ICGx4 ungated roots -> 1x BUFx16f, then AUTOMATICALLY measure all 7 clock domains
# and insert exact spine-interpolated BUFx16f deskew stages so ALL 7 domains converge within ~15ps!
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set old_icg [$blk_s findInst "u_cts_ungated_r$r"]
  set r_in  [[$old_icg findITerm "CLK"] getNet]
  set r_out [[$old_icg findITerm "GCLK"] getNet]
  set r_loc [$old_icg getLocation]
  odb::dbInst_destroy $old_icg
  set ub [odb::dbInst_create $blk_s $m_rb "u_cts_ungated_r${{r}}_buf"]
  $ub setLocation [lindex $r_loc 0] [lindex $r_loc 1]
  $ub setPlacementStatus PLACED
  [$ub findITerm "A"] connect $r_in
  [$ub findITerm "Y"] connect $r_out
}}
foreach nm {{u_cts_tiehi u_cts_tielo}} {{ set ti [$blk_s findInst $nm]; if {{$ti ne "NULL"}} {{ odb::dbInst_destroy $ti }} }}
foreach nn {{cts_tiehi_net cts_tielo_net}} {{ set tn [$blk_s findNet $nn]; if {{$tn ne "NULL"}} {{ odb::dbNet_destroy $tn }} }}

detailed_placement
set_propagated_clock [all_clocks]
estimate_parasitics -placement
sta::find_requireds

proc measure_7dom {{blk label}} {{
  array set dmin {{}}; array set dmax {{}}; array set dsum {{}}; array set dcnt {{}}
  foreach cp [all_registers -clock_pins] {{
    set fn [get_full_name $cp]
    if {{![string match "*/CLK" $fn]}} {{ continue }}
    set v [lindex [$cp vertices] 0]
    set pth [sta::vertex_worst_arrival_path_rf $v rise max]
    if {{$pth eq "NULL"}} {{ continue }}
    set a [expr {{[$pth arrival] * 1e12}}]
    set inst [$blk findInst [string range $fn 0 end-4]]
    set nn [[[$inst findITerm CLK] getNet] getName]
    set dom "other"
    foreach k {{ungated_r0 ungated_r1 ungated_r2 ungated_r3 mshr q4 vbq}} {{
      if {{[string first $k $nn] >= 0}} {{ set dom $k; break }}
    }}
    if {{![info exists dcnt($dom)]}} {{ set dmin($dom) $a; set dmax($dom) $a; set dsum($dom) 0.0; set dcnt($dom) 0 }}
    if {{$a < $dmin($dom)}} {{ set dmin($dom) $a }}
    if {{$a > $dmax($dom)}} {{ set dmax($dom) $a }}
    set dsum($dom) [expr {{$dsum($dom) + $a}}]
    incr dcnt($dom)
  }}
  set res {{}}
  foreach dom [lsort [array names dcnt]] {{
    set avg [expr {{$dsum($dom) / $dcnt($dom)}}]
    puts [format "%s DOM %-12s cnt=%5d min=%6.2f avg=%6.2f max=%6.2f ps" $label $dom $dcnt($dom) $dmin($dom) $avg $dmax($dom)]
    dict set res $dom $avg
  }}
  flush stdout
  return $res
}}

proc add_spine_bufs {{blk m_buf prefix n_extra src_inst src_pin dst_inst}} {{
  if {{$n_extra <= 0}} {{ return }}
  set out_it [$src_inst findITerm $src_pin]
  set out_net [$out_it getNet]
  set p0 [$src_inst getLocation]
  set p1 [$dst_inst getLocation]
  set x0 [lindex $p0 0]; set y0 [lindex $p0 1]
  set x1 [lindex $p1 0]; set y1 [lindex $p1 1]
  $out_it disconnect
  set cur_it $out_it
  for {{set k 0}} {{$k < $n_extra}} {{incr k}} {{
    set frac [expr {{double($k + 1) / double($n_extra + 1)}}]
    set nx [expr {{int($x0 + $frac * ($x1 - $x0))}}]
    set ny [expr {{int($y0 + $frac * ($y1 - $y0))}}]
    set mn [odb::dbNet_create $blk "${{prefix}}_dn_${{k}}"]
    $cur_it connect $mn
    set nb [odb::dbInst_create $blk $m_buf "${{prefix}}_d${{k}}"]
    $nb setLocation $nx $ny
    $nb setPlacementStatus PLACED
    [$nb findITerm "A"] connect $mn
    set cur_it [$nb findITerm "Y"]
  }}
  $cur_it connect $out_net
}}

set avgs [measure_7dom $blk_s "PRE_EQ"]
# Target = max avg across all 7 domains (usually q4 or mshr), ~13.5ps per BUFx16f!
set tgt 0.0
dict for {{d v}} $avgs {{ if {{$v > $tgt}} {{ set tgt $v }} }}
puts [format "AUTO_DESKEW_TARGET=%.2f ps" $tgt] ; flush stdout
for {{set r 0}} {{$r < 4}} {{incr r}} {{
  set dom "ungated_r$r"
  if {{[dict exists $avgs $dom]}} {{
    set gap [expr {{$tgt - [dict get $avgs $dom]}}]
    # Also ensure top quadrants r2/r3 get >=2 spine repeaters to cut long vertical wire RC!
    set nb [expr {{int(round($gap / 14.0))}}]
    if {{$r >= 2 && $nb < 2}} {{ set nb 2 }}
    if {{$nb > 0}} {{
      puts "AUTO_DESKEW $dom: +$nb BUFx16f (gap=[format %.1f $gap] ps)" ; flush stdout
      add_spine_bufs $blk_s $m_rb "u_cts_r${{r}}_eq" $nb [$blk_s findInst "u_cts_ungated_r${{r}}_buf"] "Y" [$blk_s findInst "clkbuf_0_clk_ungated_r$r"]
    }}
  }}
}}
foreach {{dom icgn pref}} {{mshr u_icg_mshr.u_icg u_cts_mshr_eq q4 u_icg_q4.u_icg u_cts_q4_eq vbq u_icg_vbq.u_icg u_cts_vbq_eq}} {{
  if {{[dict exists $avgs $dom]}} {{
    set gap [expr {{$tgt - [dict get $avgs $dom]}}]
    set nb [expr {{int(round($gap / 14.0))}}]
    if {{$nb > 0}} {{
      puts "AUTO_DESKEW $dom: +$nb BUFx16f ahead of $icgn (gap=[format %.1f $gap] ps)" ; flush stdout
      set ci [$blk_s findInst $icgn]
      set cit [$ci findITerm "CLK"]
      set cnet [$cit getNet]
      set cloc [$ci getLocation]
      $cit disconnect
      set cur_net $cnet
      for {{set k 0}} {{$k < $nb}} {{incr k}} {{
        set mn [odb::dbNet_create $blk_s "${{pref}}_dn_${{k}}"]
        set b [odb::dbInst_create $blk_s $m_rb "${{pref}}_d${{k}}"]
        $b setLocation [expr {{[lindex $cloc 0] + ($k + 1) * 540}}] [expr {{[lindex $cloc 1] + 540}}]
        $b setPlacementStatus PLACED
        [$b findITerm "A"] connect $cur_net
        [$b findITerm "Y"] connect $mn
        set cur_net $mn
      }}
      $cit connect $cur_net
    }}
  }}
}}

detailed_placement
estimate_parasitics -placement
sta::find_requireds
measure_7dom $blk_s "POST_EQ"
write_db {WDIR}/s1_post_cts.odb
puts "=== S1_POST_CTS_DONE ===" ; flush stdout
exit
"""

S2_TCL = f"""
{SL_TT_LIBS}
read_db {WDIR}/s1_post_cts.odb
foreach pat {{{DONT_USE_PATS}}} {{ catch {{ set_dont_use [get_lib_cells $pat] }} }}

create_clock -name clk -period 725.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_transition 160.0 [current_design]
set_load 2.0 [all_outputs]
source {ASAP}/setRC.tcl
# Calibrated 1x OpenRCX 3D-SPEF wire RC (matched backup_0drc_1p04g actual 3D-SPEF within ~5ps!)
set_wire_rc -signal -resistance 2.5e-2 -capacitance 2.5e-1
set_wire_rc -clock  -layer M4
set_false_path -from [get_ports rst_n]
set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]

# NEVER call set_placement_padding -left 0 or set_routing_layers before repair_design/repair_timing (OpenROAD f12e2f47 RSZ hang)!
detailed_placement
estimate_parasitics -placement
puts "=== S2_PRE_REPAIR @ R25_C25 (725ps) ===" ; flush stdout
report_wns
report_tns

puts "=== S2_REPAIR_DESIGN (R25_C25, max_tr=160, max_wl=160) ===" ; flush stdout
repair_design -max_wire_length 160 -slew_margin 10 -cap_margin 10
detailed_placement
estimate_parasitics -placement
report_wns
report_tns
report_design_area
write_db {WDIR}/s2_post_rd.odb

puts "=== S2_REPAIR_TIMING_725PS @ R25_C25 (post-DPL legalized coords!) ===" ; flush stdout
repair_timing -setup -max_buffer_percent 20
detailed_placement
estimate_parasitics -placement
puts "=== S2_POST_REPAIR_SUMMARY @ R25_C25 (725ps target!) ===" ; flush stdout
report_wns
report_tns
report_design_area
report_checks -from [all_registers] -to [all_registers] -path_delay max -fields {{capacitance slew input_pins}} -group_count 5 -digits 2
report_checks -from [all_registers] -to [all_registers] -path_delay min -group_count 3 -digits 2
write_db {WDIR}/s2_post_rsz.odb

puts "=== S2_FINAL_PADDED_DPL ===" ; flush stdout
set_placement_padding -global -left 1 -right 1
detailed_placement
estimate_parasitics -placement
puts "=== S2_FINAL @ R25_C25 (725ps) ===" ; flush stdout
report_wns
report_tns
write_db {WDIR}/s2_post_grt.odb

create_clock -name clk -period 755.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
set_wire_rc -signal -resistance 2.6e-2 -capacitance 2.6e-1
estimate_parasitics -placement
puts "=== S2_FINAL @ R26_C26 (755ps conservative bound) ===" ; flush stdout
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 3 -digits 2
puts "=== S2_DONE ===" ; flush stdout
exit
"""

def run_wsl(cmd: str) -> int:
    full = f'"C:\\Program Files\\WSL\\wsl.exe" -d Ubuntu-24.04 -- bash -lc {subprocess.list2cmdline([cmd])}'
    p = subprocess.run(["ssh", "windows-home", full])
    return p.returncode

def push_text(remote_path: str, text: str) -> None:
    cmd = f'"C:\\Program Files\\WSL\\wsl.exe" -d Ubuntu-24.04 -- bash -lc "cat > {remote_path}"'
    p = subprocess.run(["ssh", "windows-home", cmd], input=text, text=True)
    assert p.returncode == 0, f"push failed for {remote_path}"

if __name__ == "__main__":
    with open("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev3/spatial_tree_buf.tcl") as f:
        push_text(f"{WDIR}/spatial_tree_buf.tcl", f.read())
    push_text(f"{WDIR}/s1_place_cts.tcl", S1_TCL)
    push_text(f"{WDIR}/s2_setup_repair.tcl", S2_TCL)
    sh = f"""#!/usr/bin/env bash
set -o pipefail
export PYTHONHOME=/home/matt/eda/openroad_env
export PATH="/home/matt/eda/openroad_env/bin:$PATH"
openroad -exit -threads 4 {WDIR}/s1_place_cts.tcl > {WDIR}/s1_place_cts.log 2>&1
rc1=$?
echo "[WSL S1] rc=$rc1"
if [ $rc1 -ne 0 ]; then
  tail -n 60 {WDIR}/s1_place_cts.log
  exit $rc1
fi
openroad -exit -threads 4 {WDIR}/s2_setup_repair.tcl > {WDIR}/s2_setup_repair.log 2>&1
rc2=$?
echo "[WSL S2] rc=$rc2"
grep -E "===|SPATIAL_BUF|CLK_PORT|POST_EQ|CTS-009|CTS-010|wns |tns |Design area|Startpoint:|Endpoint:|clock network delay|data arrival time|slack \\(|Latency|Skew|Total |GRT-01|overflow|RSZ-|ERROR|Error" {WDIR}/s1_place_cts.log {WDIR}/s2_setup_repair.log | tail -n 160
exit $rc2
"""
    push_text(f"{WDIR}/run_s1_s2.sh", sh)
    sys.exit(run_wsl(f"bash {WDIR}/run_s1_s2.sh"))
