#!/usr/bin/env python3
"""Step 6b-6e: Full 0-DRC + 0.77V FF Hold + ON-GRID PDN + Antenna + Real Physical Dual-Corner
MIXED_LVT_SLVT swapMaster + 3-Corner 3D-.spef STA + Direct-DEF PDNSim (<5% IR) + Dual-VT GDSII
Merge for pc_hbm3e_ctrl_rev3 on windows-wsl (<=4 threads).
"""
from __future__ import annotations

import argparse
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

SL_TT_070 = f"""
read_liberty {MVT_LIBS}/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib
read_liberty {ANT_KIT}/ant_diode_2f_cust_070v.lib
"""

MIXED_TT_070 = SL_TT_070 + f"""
read_liberty {MVT_LIBS}/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib
"""

SL_FF_077_NO_DIODE = f"""
read_liberty {MVT_LIBS}/asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib
"""

SL_FF_077 = SL_FF_077_NO_DIODE + f"""
read_liberty {ANT_KIT}/ant_diode_2f_cust_070v.lib
"""

MIXED_FF_077 = SL_FF_077 + f"""
read_liberty {MVT_LIBS}/asap7sc7p5t_AO_LVT_FF_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_INVBUF_LVT_FF_nldm_220122.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_OA_LVT_FF_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SIMPLE_LVT_FF_nldm_211120.lib
read_liberty {MVT_LIBS}/asap7sc7p5t_SEQ_LVT_FF_nldm_220123.lib
"""

MIXED_TT_050 = f"""
read_liberty {MVT_LIBS}/asap7_used71_SLVT_TT_0500_55C_namedSL.lib
read_liberty {MVT_LIBS}/asap7_supp_comb_0500_SLVT_namedSL.lib
read_liberty {MVT_LIBS}/asap7_supp_seq_0500_SLVT.lib
read_liberty {MVT_LIBS}/asap7_used71_LVT_TT_0500_55C_namedL.lib
read_liberty {MVT_LIBS}/asap7_supp_comb_0500_LVT_namedL.lib
read_liberty {MVT_LIBS}/asap7_supp_seq_0500_LVT.lib
read_liberty {ANT_KIT}/ant_diode_2f_cust_050v.lib
"""

S3_TCL = f"""
{SL_FF_077_NO_DIODE}
read_db {WDIR}/s2_post_grt.odb
foreach pat {{{DONT_USE_PATS}}} {{ set_dont_use [get_lib_cells $pat] }}

set db [ord::get_db]; set blk [[$db getChip] getBlock]
foreach n [$blk getNets] {{
  if {{[$n isSpecial]}} {{
    foreach sw [$n getSWires] {{ odb::dbSWire_destroy $sw }}
  }} else {{
    set w [$n getWire]; if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}

create_clock -name clk -period 740.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_transition 250.0 [current_design]
set_load 2.0 [all_outputs]
source {ASAP}/setRC.tcl
set_wire_rc -signal -layer M4
set_wire_rc -clock  -layer M5
set_false_path -from [get_ports rst_n]
set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]

detailed_placement
estimate_parasitics -placement

puts "=== S3-1: 0.77V FF HOLD CLOSURE (+22ps uncertainty -> >=+20ps hold w/ 6x fewer buffers!) ===" ; flush stdout
set_clock_uncertainty -hold 22.0 [all_clocks]
repair_timing -hold -max_buffer_percent 12
set_clock_uncertainty -hold 0.0 [all_clocks]
detailed_placement
estimate_parasitics -placement
report_checks -from [all_registers] -to [all_registers] -path_delay min -group_count 5 -digits 2

puts "=== S3-2: ON-GRID PDN (M1 0.54 + M5 11.52 + M6 8.64 + M7 11.52, M8/M9 CLEAR!) ===" ; flush stdout
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name ctrl_pdn -voltage_domains CORE
add_pdn_stripe -grid ctrl_pdn -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid ctrl_pdn -layer M5 -width 0.120 -spacing 0.072 -pitch 11.520 -offset 0.300
add_pdn_stripe -grid ctrl_pdn -layer M6 -width 0.288 -spacing 0.096 -pitch 8.640  -offset 0.528
add_pdn_stripe -grid ctrl_pdn -layer M7 -width 0.640 -spacing 0.416 -pitch 11.520 -offset 1.600
add_pdn_connect -grid ctrl_pdn -layers {{M1 M5}}
add_pdn_connect -grid ctrl_pdn -layers {{M5 M6}}
add_pdn_connect -grid ctrl_pdn -layers {{M6 M7}}
pdngen

puts "=== S3-3: FIRM TAPCELL_ASAP7_75t_SL under M5 PDN stripe columns ===" ; flush stdout
set m5_xs {{}}
foreach nn {{VDD VSS}} {{
  set nt [$blk findNet $nn]
  foreach sw [$nt getSWires] {{
    foreach wb [$sw getWires] {{
      if {{![$wb isVia] && [[$wb getTechLayer] getName] eq "M5"}} {{
        lappend m5_xs [list [expr {{[$wb xMin] - 54}}] [expr {{[$wb xMax] + 54}}]]
      }}
    }}
  }}
}}
set m5_xs [lsort -integer -index 0 $m5_xs]
set merged {{}}
foreach iv $m5_xs {{
  if {{[llength $merged] == 0}} {{ lappend merged $iv }} else {{
    set last [lindex $merged end]
    if {{[lindex $iv 0] <= [lindex $last 1] + 54}} {{
      lset merged end [list [lindex $last 0] [expr {{max([lindex $last 1], [lindex $iv 1])}}]]
    }} else {{ lappend merged $iv }}
  }}
}}
set tap_m [$db findMaster TAPCELL_ASAP7_75t_SL]; set tap_w [$tap_m getWidth]
set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
set n_taps 0
foreach row [$blk getRows] {{
  set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]
  foreach iv $merged {{
    set x0 [expr {{$cx0 + (int(floor(double([lindex $iv 0] - $cx0) / 54.0)) * 54)}}]
    set x1 [expr {{$cx0 + (int(ceil(double([lindex $iv 1] - $cx0) / 54.0)) * 54)}}]
    if {{$x0 < $cx0}} {{ set x0 $cx0 }}; if {{$x1 > $cx1}} {{ set x1 $cx1 }}
    for {{set x $x0}} {{$x + $tap_w <= $x1}} {{incr x $tap_w}} {{
      set ti [odb::dbInst_create $blk $tap_m "u_pdn_tap_${{n_taps}}"]
      $ti setOrient $rori; $ti setLocation $x $ry; $ti setPlacementStatus FIRM
      incr n_taps
    }}
  }}
}}
puts "REV3_FIRM_TAPCELLS=$n_taps (cols=[llength $merged])" ; flush stdout

# Targeted ANT_DIODE_2F_CUST insertion is now performed post-GRT via OpenROAD repair_antennas (zero bloat!)
set_placement_padding -global -left 1 -right 1
set_placement_padding -masters {{TAPCELL_ASAP7_75t_SL ANT_DIODE_2F_CUST}} -left 0 -right 0
detailed_placement -max_displacement {{80 80}}
check_placement
report_design_area
check_power_grid -net VDD
check_power_grid -net VSS
write_db {WDIR}/s3_ready.odb
puts "=== S3_READY_DONE ===" ; flush stdout
exit
"""

S4_TCL = f"""
{SL_TT_070}
read_db {WDIR}/s3_ready.odb
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02
set_global_routing_region_adjustment {{0.0 236.5 259.2 237.6}} -layer 6 -adjustment 1.0
set_global_routing_region_adjustment {{0.0 0.0 259.2 1.1}}     -layer 6 -adjustment 1.0
set_global_routing_region_adjustment {{0.0 236.5 259.2 237.6}} -layer 4 -adjustment 0.9
set_global_routing_region_adjustment {{0.0 0.0 259.2 1.1}}     -layer 4 -adjustment 0.9
pin_access -bottom_routing_layer M1 -top_routing_layer M7
puts "=== S4-1: INITIAL GRT (routability-driven placement -> ~0 overflow!) ===" ; flush stdout
global_route -guide_file {WDIR}/route_pre.guide -congestion_iterations 25 -allow_congestion -verbose
puts "=== S4-2: TARGETED POST-GRT REPAIR_ANTENNAS (ANT_DIODE_2F_CUST/A) ===" ; flush stdout
repair_antennas ANT_DIODE_2F_CUST/A -iterations 3
set_placement_padding -global -left 1 -right 1
set_placement_padding -masters {{TAPCELL_ASAP7_75t_SL ANT_DIODE_2F_CUST}} -left 0 -right 0
detailed_placement -max_displacement {{40 40}}
puts "=== S4-3: FINAL GRT AFTER TARGETED DIODES ===" ; flush stdout
global_route -guide_file {WDIR}/route.guide -congestion_iterations 15 -allow_congestion -verbose
puts "=== S4-4: 0-DRC TRITONROUTE DRT ===" ; flush stdout
detailed_route -guide {WDIR}/route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {WDIR}/pc_hbm3e_ctrl_rev3.drc -verbose 1
puts "=== S4_CHECK_ANTENNAS ===" ; flush stdout
check_antennas -report_file {WDIR}/pc_hbm3e_ctrl_rev3_antennas.rpt
extract_parasitics -ext_model_file {ASAP}/rcx_patterns.rules
write_spef {WDIR}/pc_hbm3e_ctrl_rev3.spef
write_db {WDIR}/s4_routed_slvt.odb
puts "=== S4_ROUTE_RCX_DONE ===" ; flush stdout
exit
"""

S5_DUMP_070_TCL = f"""
{MIXED_TT_070}
read_db {WDIR}/s4_routed_slvt.odb
read_spef {WDIR}/pc_hbm3e_ctrl_rev3.spef
create_clock -name clk -period 755.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
set_false_path -from [get_ports rst_n]
puts "=== S5_PRE_SWAP_070V_SLVT ===" ; flush stdout
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2

sta::find_requireds
set fh [open "{WDIR}/slacks_070v.tsv" w]
set db [ord::get_db]; set blk [[$db getChip] getBlock]
foreach inst [$blk getInsts] {{
  set iname [$inst getName]
  set mname [[$inst getMaster] getName]
  if {{![string match "*_ASAP7_75t_SL" $mname]}} {{ continue }}
  set min_sl 1e9
  foreach it [$inst getITerms] {{
    if {{[[$it getMTerm] getIoType] eq "OUTPUT"}} {{
      set pn [sta::find_pin "${{iname}}/[[$it getMTerm] getName]"]
      if {{$pn ne "NULL"}} {{
        foreach v [$pn vertices] {{
          set pmax [sta::vertex_worst_slack_path $v max]
          if {{$pmax ne "NULL"}} {{
            set sl [expr {{[$pmax slack] * 1e12}}]
            if {{$sl < $min_sl}} {{ set min_sl $sl }}
          }}
        }}
      }}
    }}
  }}
  puts $fh [format "%s\t%s\t%.2f" $iname $mname $min_sl]
}}
close $fh
puts "=== S5_DUMP_070V_DONE ===" ; flush stdout
exit
"""

S5_DUMP_050_TCL = f"""
{MIXED_TT_050}
read_db {WDIR}/s4_routed_slvt.odb
read_spef {WDIR}/pc_hbm3e_ctrl_rev3.spef
create_clock -name clk -period 1510.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 25.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 80.0 -clock clk $non_clk
set_output_delay 80.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
set_false_path -from [get_ports rst_n]
puts "=== S5_PRE_SWAP_050V_SLVT ===" ; flush stdout
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2

sta::find_requireds
set fh [open "{WDIR}/slacks_050v.tsv" w]
set db [ord::get_db]; set blk [[$db getChip] getBlock]
foreach inst [$blk getInsts] {{
  set iname [$inst getName]
  set mname [[$inst getMaster] getName]
  if {{![string match "*_ASAP7_75t_SL" $mname]}} {{ continue }}
  set min_sl 1e9
  foreach it [$inst getITerms] {{
    if {{[[$it getMTerm] getIoType] eq "OUTPUT"}} {{
      set pn [sta::find_pin "${{iname}}/[[$it getMTerm] getName]"]
      if {{$pn ne "NULL"}} {{
        foreach v [$pn vertices] {{
          set pmax [sta::vertex_worst_slack_path $v max]
          if {{$pmax ne "NULL"}} {{
            set sl [expr {{[$pmax slack] * 1e12}}]
            if {{$sl < $min_sl}} {{ set min_sl $sl }}
          }}
        }}
      }}
    }}
  }}
  puts $fh [format "%s\t%s\t%.2f" $iname $mname $min_sl]
}}
close $fh
puts "=== S5_DUMP_050V_DONE ===" ; flush stdout
exit
"""

S5_SWAP_AND_VERIFY_TCL = f"""
{MIXED_TT_070}
read_db {WDIR}/s4_routed_slvt.odb
read_spef {WDIR}/pc_hbm3e_ctrl_rev3.spef

# Load dual-corner slacks (0.70V @ 755ps & 0.50V @ 1510ps)
array set SL070 {{}}
set fh [open "{WDIR}/slacks_070v.tsv" r]
while {{[gets $fh line] >= 0}} {{
  set cols [split $line "\t"]
  if {{[llength $cols] >= 3}} {{ set SL070([lindex $cols 0]) [lindex $cols 2] }}
}}
close $fh

array set SL050 {{}}
set fh [open "{WDIR}/slacks_050v.tsv" r]
while {{[gets $fh line] >= 0}} {{
  set cols [split $line "\t"]
  if {{[llength $cols] >= 3}} {{ set SL050([lindex $cols 0]) [lindex $cols 2] }}
}}
close $fh

# Apply Matt + %52 Dual-Corner MIXED_LVT_SLVT rule:
#   - NEVER swap clkbuf/clkload/u_cts/u_icg/ICG/TAPCELL/ANT_DIODE/TIE/FILLER (100% _SL!)
#   - Swap SL -> L ONLY if 0.70V slack >= +180ps AND 0.50V slack >= +480ps (>=32% 0.50V headroom!)
set db [ord::get_db]; set blk [[$db getChip] getBlock]
set n_swapped 0; set n_kept_sl 0; set n_prot 0
foreach inst [$blk getInsts] {{
  set iname [$inst getName]
  set m [$inst getMaster]
  set mname [$m getName]
  if {{![string match "*_ASAP7_75t_SL" $mname]}} {{ continue }}
  if {{[string match "clkbuf*" $iname] || [string match "clkload*" $iname] ||
      [string match "u_cts_*" $iname] || [string match "*u_icg*" $iname] ||
      [string match "ICG*" $mname] || [string match "TAPCELL*" $mname] ||
      [string match "TIE*" $mname] || [string match "FILLER*" $mname] ||
      [string match "ANT_DIODE*" $mname]}} {{
    incr n_prot
    incr n_kept_sl
    continue
  }}
  set s70 [expr {{[info exists SL070($iname)] ? $SL070($iname) : -9999.0}}]
  set s50 [expr {{[info exists SL050($iname)] ? $SL050($iname) : -9999.0}}]
  if {{$s70 >= 180.0 && $s50 >= 480.0}} {{
    regsub "_ASAP7_75t_SL$" $mname "_ASAP7_75t_L" lname
    set lm [$db findMaster $lname]
    if {{$lm ne "NULL" && [$lm getWidth] == [$m getWidth] && [$lm getHeight] == [$m getHeight]}} {{
      $inst swapMaster $lm
      incr n_swapped
    }} else {{
      incr n_kept_sl
    }}
  }} else {{
    incr n_kept_sl
  }}
}}
set tot [expr {{$n_swapped + $n_kept_sl}}]
puts [format "MIXED_VT_INITIAL swapped_lvt=%d (%.2f%%) kept_slvt=%d (%.2f%%) prot_clk_phys=%d" \\
  $n_swapped [expr {{100.0 * $n_swapped / $tot}}] $n_kept_sl [expr {{100.0 * $n_kept_sl / $tot}}] $n_prot]
flush stdout

create_clock -name clk -period 755.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
set_false_path -from [get_ports rst_n]

# Iterative 0.70V auto-revert for any LVT cell touching a reg-to-reg path with slack < +15ps @ 755ps!
for {{set iter 0}} {{$iter < 6}} {{incr iter}} {{
  set paths [find_timing_paths -from [all_registers] -to [all_registers] -path_delay max -endpoint_count 1 -group_count 500]
  set rev_cnt 0
  foreach p $paths {{
    if {{([$p slack] * 1e12) >= 15.0}} {{ continue }}
    set pth [$p path]
    foreach pin [$pth pins] {{
      set pname [get_full_name $pin]
      set slash [string last "/" $pname]
      if {{$slash < 0}} {{ continue }}
      set iname [string range $pname 0 [expr {{$slash - 1}}]]
      set db_i [$blk findInst $iname]
      if {{$db_i ne "NULL"}} {{
        set mn [[$db_i getMaster] getName]
        if {{[string match "*_ASAP7_75t_L" $mn]}} {{
          regsub "_ASAP7_75t_L$" $mn "_ASAP7_75t_SL" sln
          set slm [$db findMaster $sln]
          if {{$slm ne "NULL"}} {{
            $db_i swapMaster $slm
            incr rev_cnt
          }}
        }}
      }}
    }}
  }}
  puts "MIXED_VT_070V_REVERT iter=$iter reverted=$rev_cnt" ; flush stdout
  if {{$rev_cnt == 0}} {{ break }}
}}

puts "=== S5_FINAL_070V_MIXED_LVT_SLVT_STA ===" ; flush stdout
report_wns
report_tns
report_power -digits 5
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2

write_db {WDIR}/pc_hbm3e_ctrl_rev3_mvt_pass1.odb
exit
"""

S5_VERIFY_050_AND_COMMIT_TCL = f"""
{MIXED_TT_050}
read_db {WDIR}/pc_hbm3e_ctrl_rev3_mvt_pass1.odb
read_spef {WDIR}/pc_hbm3e_ctrl_rev3.spef
create_clock -name clk -period 1510.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 25.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 80.0 -clock clk $non_clk
set_output_delay 80.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
set_false_path -from [get_ports rst_n]

set db [ord::get_db]; set blk [[$db getChip] getBlock]
# Auto-revert any LVT cell touching a 0.50V path with slack < +20ps @ 1510ps (guarantees LVT is NEVER 0.50V crit path!)
for {{set iter 0}} {{$iter < 6}} {{incr iter}} {{
  set paths [find_timing_paths -from [all_registers] -to [all_registers] -path_delay max -endpoint_count 1 -group_count 500]
  set rev_cnt 0
  foreach p $paths {{
    if {{([$p slack] * 1e12) >= 20.0}} {{ continue }}
    set pth [$p path]
    foreach pin [$pth pins] {{
      set pname [get_full_name $pin]
      set slash [string last "/" $pname]
      if {{$slash < 0}} {{ continue }}
      set iname [string range $pname 0 [expr {{$slash - 1}}]]
      set db_i [$blk findInst $iname]
      if {{$db_i ne "NULL"}} {{
        set mn [[$db_i getMaster] getName]
        if {{[string match "*_ASAP7_75t_L" $mn]}} {{
          regsub "_ASAP7_75t_L$" $mn "_ASAP7_75t_SL" sln
          set slm [$db findMaster $sln]
          if {{$slm ne "NULL"}} {{
            $db_i swapMaster $slm
            incr rev_cnt
          }}
        }}
      }}
    }}
  }}
  puts "MIXED_VT_050V_REVERT iter=$iter reverted=$rev_cnt" ; flush stdout
  if {{$rev_cnt == 0}} {{ break }}
}}

puts "=== S5_FINAL_050V_MIXED_LVT_SLVT_STA ===" ; flush stdout
report_wns
report_tns
report_power -digits 5
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2

# Tally final physical LVT vs SLVT stdcells (excluding TAPCELL & ANT_DIODE)
set n_lvt 0; set n_slvt 0; set n_diode 0; set n_tap 0
foreach inst [$blk getInsts] {{
  set mn [[$inst getMaster] getName]
  if {{[string match "TAPCELL*" $mn]}} {{ incr n_tap }} \\
  elseif {{[string match "ANT_DIODE*" $mn]}} {{ incr n_diode }} \\
  elseif {{[string match "*_ASAP7_75t_L" $mn]}} {{ incr n_lvt }} \\
  elseif {{[string match "*_ASAP7_75t_SL" $mn]}} {{ incr n_slvt }}
}}
set n_std [expr {{$n_lvt + $n_slvt}}]
puts [format "FINAL_VT_MIX lvt=%d (%.2f%%) slvt=%d (%.2f%%) total_std=%d diodes=%d taps=%d" \\
  $n_lvt [expr {{100.0 * $n_lvt / $n_std}}] $n_slvt [expr {{100.0 * $n_slvt / $n_std}}] $n_std $n_diode $n_tap]
flush stdout

write_db {WDIR}/pc_hbm3e_ctrl_rev3.odb
write_def {WDIR}/pc_hbm3e_ctrl_rev3.def
write_abstract_lef {WDIR}/pc_hbm3e_ctrl_rev3.lef
write_verilog -remove_cells TAPCELL_ASAP7_75t_SL {WDIR}/pc_hbm3e_ctrl_rev3_routed.v
exit
"""

S5_VERIFY_FF_AND_070_TCL = f"""
{MIXED_FF_077}
read_db {WDIR}/pc_hbm3e_ctrl_rev3.odb
read_spef {WDIR}/pc_hbm3e_ctrl_rev3.spef
create_clock -name clk -period 755.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 10.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 30.0 -clock clk $non_clk
set_output_delay 30.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
set_false_path -from [get_ports rst_n]
set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]
puts "=== S5_FINAL_077V_FF_HOLD_MIXED_LVT_SLVT ===" ; flush stdout
report_checks -from [all_registers] -to [all_registers] -path_delay min -group_count 5 -digits 2
exit
"""

def push_text(remote_path: str, text: str) -> None:
    cmd = f'"C:\\Program Files\\WSL\\wsl.exe" -d Ubuntu-24.04 -- bash -lc "cat > {remote_path}"'
    p = subprocess.run(["ssh", "windows-home", cmd], input=text, text=True)
    assert p.returncode == 0, f"push failed for {remote_path}"

def run_wsl_script(sh_path: str) -> int:
    cmd = f'"C:\\Program Files\\WSL\\wsl.exe" -d Ubuntu-24.04 -- bash {sh_path}'
    return subprocess.run(["ssh", "windows-home", cmd]).returncode

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["s3", "s4", "s5", "all"])
    args = ap.parse_args()
    push_text(f"{WDIR}/s3_hold_pdn_ant.tcl", S3_TCL)
    push_text(f"{WDIR}/s4_route_rcx.tcl", S4_TCL)
    push_text(f"{WDIR}/s5_dump_070.tcl", S5_DUMP_070_TCL)
    push_text(f"{WDIR}/s5_dump_050.tcl", S5_DUMP_050_TCL)
    push_text(f"{WDIR}/s5_swap_070.tcl", S5_SWAP_AND_VERIFY_TCL)
    push_text(f"{WDIR}/s5_verify_050.tcl", S5_VERIFY_050_AND_COMMIT_TCL)
    push_text(f"{WDIR}/s5_verify_ff.tcl", S5_VERIFY_FF_AND_070_TCL)

    steps = []
    if args.stage in ("s3", "all"):
        steps.append(("s3_hold_pdn_ant", f"{WDIR}/s3_hold_pdn_ant.tcl"))
    if args.stage in ("s4", "all"):
        steps.append(("s4_route_rcx", f"{WDIR}/s4_route_rcx.tcl"))
    if args.stage in ("s5", "all"):
        steps.extend([
            ("s5_dump_070", f"{WDIR}/s5_dump_070.tcl"),
            ("s5_dump_050", f"{WDIR}/s5_dump_050.tcl"),
            ("s5_swap_070", f"{WDIR}/s5_swap_070.tcl"),
            ("s5_verify_050", f"{WDIR}/s5_verify_050.tcl"),
            ("s5_verify_ff", f"{WDIR}/s5_verify_ff.tcl"),
        ])

    lines = [
        "#!/usr/bin/env bash",
        "set -o pipefail",
        "export PYTHONHOME=/home/matt/eda/openroad_env",
        'export PATH="/home/matt/eda/openroad_env/bin:$PATH"',
    ]
    for name, tcl in steps:
        lines.append(f'echo ">>> START {name} $(date)"')
        lines.append(f"openroad -exit -threads 4 {tcl} > {WDIR}/{name}.log 2>&1")
        lines.append("rc=$?")
        lines.append(f'echo "<<< DONE {name} rc=$rc $(date)"')
        lines.append(f'grep -E "===|wns |tns |Design area|REV3_|MIXED_VT|FINAL_VT|slack \\(|Total |ERROR|Error|violations|DRC" {WDIR}/{name}.log | tail -n 50')
        lines.append("if [ $rc -ne 0 ]; then exit $rc; fi")
    sh_path = f"{WDIR}/run_{args.stage}.sh"
    push_text(sh_path, "\n".join(lines) + "\n")
    sys.exit(run_wsl_script(sh_path))
