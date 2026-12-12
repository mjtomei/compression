
set_thread_count 4
read_lef /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/asap7_tech_1x_201209_ant.lef
read_lef /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/asap7sc7p5t_28_SL_1x_220121a_ant.lef
read_lef /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust.lef
read_liberty /home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib
read_liberty /home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib
read_liberty /home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib
read_liberty /home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib
read_liberty /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib
read_liberty /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust_070v.lib
read_def /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2_pre_pdn_eco/pc_hbm3e_ctrl_rev2.def
catch { set_dont_use A2O1A1O1Ixp25_ASAP7_75t_SL }
catch { set_dont_use AND4x1_ASAP7_75t_SL }
catch { set_dont_use AND4x2_ASAP7_75t_SL }
catch { set_dont_use AND5x1_ASAP7_75t_SL }
catch { set_dont_use AND5x2_ASAP7_75t_SL }
catch { set_dont_use AO31x2_ASAP7_75t_SL }
catch { set_dont_use AO322x2_ASAP7_75t_SL }
catch { set_dont_use AO32x1_ASAP7_75t_SL }
catch { set_dont_use AO32x2_ASAP7_75t_SL }
catch { set_dont_use AO331x1_ASAP7_75t_SL }
catch { set_dont_use AO331x2_ASAP7_75t_SL }
catch { set_dont_use AO332x1_ASAP7_75t_SL }
catch { set_dont_use AO332x2_ASAP7_75t_SL }
catch { set_dont_use AO333x1_ASAP7_75t_SL }
catch { set_dont_use AO333x2_ASAP7_75t_SL }
catch { set_dont_use AO33x2_ASAP7_75t_SL }
catch { set_dont_use AOI211x1_ASAP7_75t_SL }
catch { set_dont_use AOI211xp5_ASAP7_75t_SL }
catch { set_dont_use AOI222xp33_ASAP7_75t_SL }
catch { set_dont_use AOI311xp33_ASAP7_75t_SL }
catch { set_dont_use AOI31xp33_ASAP7_75t_SL }
catch { set_dont_use AOI31xp67_ASAP7_75t_SL }
catch { set_dont_use AOI321xp33_ASAP7_75t_SL }
catch { set_dont_use AOI322xp5_ASAP7_75t_SL }
catch { set_dont_use AOI32xp33_ASAP7_75t_SL }
catch { set_dont_use AOI331xp33_ASAP7_75t_SL }
catch { set_dont_use AOI332xp33_ASAP7_75t_SL }
catch { set_dont_use AOI333xp33_ASAP7_75t_SL }
catch { set_dont_use AOI33xp33_ASAP7_75t_SL }
catch { set_dont_use FAx1_ASAP7_75t_SL }
catch { set_dont_use HAxp5_ASAP7_75t_SL }
catch { set_dont_use MAJIxp5_ASAP7_75t_SL }
catch { set_dont_use MAJx2_ASAP7_75t_SL }
catch { set_dont_use MAJx3_ASAP7_75t_SL }
catch { set_dont_use NAND4xp25_ASAP7_75t_SL }
catch { set_dont_use NAND4xp75_ASAP7_75t_SL }
catch { set_dont_use NAND5xp2_ASAP7_75t_SL }
catch { set_dont_use NOR4xp25_ASAP7_75t_SL }
catch { set_dont_use NOR4xp75_ASAP7_75t_SL }
catch { set_dont_use NOR5xp2_ASAP7_75t_SL }
catch { set_dont_use O2A1O1Ixp33_ASAP7_75t_SL }
catch { set_dont_use O2A1O1Ixp5_ASAP7_75t_SL }
catch { set_dont_use OA31x2_ASAP7_75t_SL }
catch { set_dont_use OA331x1_ASAP7_75t_SL }
catch { set_dont_use OA331x2_ASAP7_75t_SL }
catch { set_dont_use OA332x1_ASAP7_75t_SL }
catch { set_dont_use OA332x2_ASAP7_75t_SL }
catch { set_dont_use OA333x1_ASAP7_75t_SL }
catch { set_dont_use OA333x2_ASAP7_75t_SL }
catch { set_dont_use OA33x2_ASAP7_75t_SL }
catch { set_dont_use OAI211xp5_ASAP7_75t_SL }
catch { set_dont_use OAI222xp33_ASAP7_75t_SL }
catch { set_dont_use OAI311xp33_ASAP7_75t_SL }
catch { set_dont_use OAI31xp33_ASAP7_75t_SL }
catch { set_dont_use OAI31xp67_ASAP7_75t_SL }
catch { set_dont_use OAI321xp33_ASAP7_75t_SL }
catch { set_dont_use OAI322xp33_ASAP7_75t_SL }
catch { set_dont_use OAI32xp33_ASAP7_75t_SL }
catch { set_dont_use OAI331xp33_ASAP7_75t_SL }
catch { set_dont_use OAI332xp33_ASAP7_75t_SL }
catch { set_dont_use OAI333xp33_ASAP7_75t_SL }
catch { set_dont_use OAI33xp33_ASAP7_75t_SL }
catch { set_dont_use OR4x1_ASAP7_75t_SL }
catch { set_dont_use OR4x2_ASAP7_75t_SL }
catch { set_dont_use OR5x1_ASAP7_75t_SL }
catch { set_dont_use OR5x2_ASAP7_75t_SL }
set_dont_use [get_lib_cells */HB*xp67_*]
set_dont_use [get_lib_cells */*xp25_*]
set_dont_use [get_lib_cells */*xp33_*]
catch { set_dont_use ANT_DIODE_2F_CUST }

set db [ord::get_db]; set blk [[$db getChip] getBlock]
foreach n [$blk getNets] {
  if {[$n isSpecial]} {
    foreach sw [$n getSWires] { odb::dbSWire_destroy $sw }
  } else {
    set w [$n getWire]; if {$w ne "NULL"} { odb::dbWire_destroy $w }
  }
}

create_clock -name clk -period 1200.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_transition 250.0 [current_design]
set_load 2.0 [all_outputs]
source /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl
set_wire_rc -signal -layer M3
set_wire_rc -clock  -layer M5
estimate_parasitics -placement
set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]

puts "V6-S1: repair_timing -hold (+44ps FF uncertainty)" ; flush stdout
set_clock_uncertainty -hold 48.0 [all_clocks]
repair_timing -hold -max_buffer_percent 12
set_clock_uncertainty -hold 0.0 [all_clocks]

puts "V6-S2: ON-GRID w1_pdn_v6-aligned PDN: M1(0.54) + M5(11.52um) + M6(8.64um) + M7(11.52um), M8/M9 CLEAR!" ; flush stdout
add_global_connection -net VDD -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net VSS -inst_pattern {.*} -pin_pattern {^VSS$} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name ctrl_pdn -voltage_domains CORE
add_pdn_stripe -grid ctrl_pdn -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid ctrl_pdn -layer M5 -width 0.120 -spacing 0.072 -pitch 11.520 -offset 0.300
add_pdn_stripe -grid ctrl_pdn -layer M6 -width 0.288 -spacing 0.096 -pitch 8.640  -offset 0.528
add_pdn_stripe -grid ctrl_pdn -layer M7 -width 0.640 -spacing 0.416 -pitch 11.520 -offset 1.600
add_pdn_connect -grid ctrl_pdn -layers {M1 M5}
add_pdn_connect -grid ctrl_pdn -layers {M5 M6}
add_pdn_connect -grid ctrl_pdn -layers {M6 M7}
pdngen

puts "V6-S3: Place FIRM TAPCELL_ASAP7_75t_SL under the 22 M5 PDN stripe pairs" ; flush stdout
set m5_xs {}
foreach nn {VDD VSS} {
  set nt [$blk findNet $nn]
  foreach sw [$nt getSWires] {
    foreach wb [$sw getWires] {
      if {![$wb isVia] && [[$wb getTechLayer] getName] eq "M5"} {
        lappend m5_xs [list [expr {[$wb xMin] - 108}] [expr {[$wb xMax] + 108}]]
      }
    }
  }
}
set m5_xs [lsort -integer -index 0 $m5_xs]
set merged {}
foreach iv $m5_xs {
  if {[llength $merged] == 0} { lappend merged $iv } else {
    set last [lindex $merged end]
    if {[lindex $iv 0] <= [lindex $last 1] + 54} {
      lset merged end [list [lindex $last 0] [expr {max([lindex $last 1], [lindex $iv 1])}]]
    } else { lappend merged $iv }
  }
}
set tap_m [$db findMaster TAPCELL_ASAP7_75t_SL]; set tap_w [$tap_m getWidth]
set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
set n_taps 0
foreach row [$blk getRows] {
  set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]
  foreach iv $merged {
    set x0 [expr {$cx0 + (int(floor(double([lindex $iv 0] - $cx0) / 54.0)) * 54)}]
    set x1 [expr {$cx0 + (int(ceil(double([lindex $iv 1] - $cx0) / 54.0)) * 54)}]
    if {$x0 < $cx0} { set x0 $cx0 }; if {$x1 > $cx1} { set x1 $cx1 }
    for {set x $x0} {$x + $tap_w <= $x1} {incr x $tap_w} {
      set ti [odb::dbInst_create $blk $tap_m "u_pdn_tap_${n_taps}"]
      $ti setOrient $rori; $ti setLocation $x $ry; $ti setPlacementStatus FIRM
      incr n_taps
    }
  }
}
puts "CTRL_V6_FIRM_TAPCELLS=$n_taps (cols=[llength $merged])" ; flush stdout

puts "V6-S4: 1-Pass Proactive ANT_DIODE_2F_CUST insertion on INPUT nets with HPWL >= 24 um (exact MAR=400 threshold!)" ; flush stdout
set _dm [$db findMaster ANT_DIODE_2F_CUST]
set _pre_di 0
foreach _net [$blk getNets] {
  if {[$_net isSpecial]} { continue }
  set _xmin 2147483647; set _ymin 2147483647; set _xmax -2147483647; set _ymax -2147483647
  set _in_its {}
  foreach _bt [$_net getBTerms] {
    foreach _bp [$_bt getBPins] {
      set _bb [$_bp getBBox]
      if {[$_bb xMin] < $_xmin} { set _xmin [$_bb xMin] }; if {[$_bb yMin] < $_ymin} { set _ymin [$_bb yMin] }
      if {[$_bb xMax] > $_xmax} { set _xmax [$_bb xMax] }; if {[$_bb yMax] > $_ymax} { set _ymax [$_bb yMax] }
    }
  }
  foreach _it [$_net getITerms] {
    set _bb [$_it getBBox]
    if {[$_bb xMin] < $_xmin} { set _xmin [$_bb xMin] }; if {[$_bb yMin] < $_ymin} { set _ymin [$_bb yMin] }
    if {[$_bb xMax] > $_xmax} { set _xmax [$_bb xMax] }; if {[$_bb yMax] > $_ymax} { set _ymax [$_bb yMax] }
    if {[[$_it getMTerm] getIoType] eq "INPUT" && [[[$_it getInst] getMaster] getName] ne "ANT_DIODE_2F_CUST"} {
      lappend _in_its $_it
    }
  }
  if {[llength $_in_its] == 0 || $_xmax < $_xmin} { continue }
  if {($_xmax - $_xmin) + ($_ymax - $_ymin) >= 24000} {
    set _ibb [[lindex $_in_its 0] getBBox]
    set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${_pre_di}"]
    $_di setLocation [$_ibb xMin] [$_ibb yMin]
    $_di setPlacementStatus PLACED
    [$_di findITerm A] connect $_net
    incr _pre_di
  }
}
puts "CTRL_V6_PRE_ROUTE_ANT_DIODES=$_pre_di" ; flush stdout

# Spread ONLY logic cells slightly; ZERO padding on TAPCELL & ANT_DIODE!
set_placement_padding -global -left 1 -right 1
set_placement_padding -masters {TAPCELL_ASAP7_75t_SL ANT_DIODE_2F_CUST} -left 0 -right 0
detailed_placement -max_displacement {80 80}
check_placement
report_design_area

estimate_parasitics -placement
puts "V6-S5: Post-legalization 0.77V FF hold check" ; flush stdout
report_checks -from [all_registers] -to [all_registers] -path_delay min -digits 2
check_power_grid -net VDD
check_power_grid -net VSS
write_db /tmp/rev2_eco_v6/ready_v6.odb
exit
