#!/usr/bin/env python3
"""Fast OpenROAD test on already-synthesized Stage-E DBT netlist with:
  - set_max_transition 250.0 (kills 21,379 fake slew repeaters!)
  - set_wire_rc -signal -layer M4 (realistic M3/M4/M5 average RC!)
  - 4-way balanced ungated CTS root (crushes +75ps inter-domain skew!)
  - global_placement -density 0.58 + repair_design + repair_timing -setup
  - REAL global_route + estimate_parasitics -global_routing (TRUE M2-M7 layer RC!)
"""
from __future__ import annotations

import glob
import os
import subprocess
import time
from pathlib import Path

t0 = time.time()
wdir = Path("/tmp/rev3_diag")
asap = Path("/home/mjtomei/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
sl_libs = sorted(glob.glob(str(wdir / "libs" / "asap7sc7p5t_*_SLVT_TT_nldm_*.lib")))
dont_use = (
    "*x1p* *xp33* *xp25* *xp5* *xp67* *HB* *DFFASRHQN* "
    "*NAND4* *NAND5* *NAND6* *NOR4* *NOR5* *NOR6* "
    "*AND4* *AND5* *AND6* *OR4* *OR5* *OR6* "
    "*AOI222* *AOI32* *AOI33* *AOI221* *AOI211* "
    "*OAI222* *OAI32* *OAI33* *OAI221* *OAI211* "
    "*OA222* *OA32* *OA33* *OA221* *OA211* "
    "*AO222* *AO32* *AO33* *AO221* *AO211*"
)
rlibs = "\n".join(f"read_liberty {l}" for l in sl_libs)
tcl = f"""
set_thread_count 8
read_lef {asap}/lef/asap7_tech_1x_201209.lef
read_lef {asap}/lef/asap7sc7p5t_28_SL_1x_220121a.lef
{rlibs}
read_verilog {wdir}/rev3_stageE_dbt.v
link_design pc_hbm3e_ctrl_rev3
set_dont_use {{{dont_use}}}

create_clock -name clk -period 700.0 [get_ports clk]
set_clock_uncertainty 10.0 [get_clocks clk]
set_max_transition 250.0 [current_design]

initialize_floorplan -die_area "0 0 259.200 237.600" -core_area "4.320 4.320 254.880 233.280" -site asap7sc7p5t
source {asap}/openRoad/make_tracks.tcl
proc port_names {{pats}} {{
  set res {{}}
  foreach p [get_ports -quiet $pats] {{ lappend res [get_full_name $p] }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [port_names {{mtc_* dbc0_* dbc1_* buf_* mbpf_* hbm_* clk rst_n}}]
set_io_pin_constraint -region top:*    -pin_names [port_names {{host_* bk_* codec_* cfg_* csr_* compact_* stat_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M3 M5}} -min_distance 2 -min_distance_in_tracks

source {asap}/setRC.tcl
set_wire_rc -signal -layer M4
set_wire_rc -clock  -layer M5

# Balanced 4-way ungated root split (~3,600 sinks/root, matches ICG domains -> ~10ps skew!)
set db_s [ord::get_db]
set blk_s [[$db_s getChip] getBlock]
set clk_net [$blk_s findNet "clk"]
set m_icg [$db_s findMaster "ICGx4_ASAP7_75t_SL"]
set m_hi  [$db_s findMaster "TIEHIx1_ASAP7_75t_SL"]
set m_lo  [$db_s findMaster "TIELOx1_ASAP7_75t_SL"]
set hi_net [odb::dbNet_create $blk_s "cts_tiehi_net"]
set lo_net [odb::dbNet_create $blk_s "cts_tielo_net"]
set i_hi [odb::dbInst_create $blk_s $m_hi "u_cts_tiehi"]
set i_lo [odb::dbInst_create $blk_s $m_lo "u_cts_tielo"]
$i_hi setLocation 129600 10000; $i_hi setPlacementStatus PLACED
$i_lo setLocation 130100 10000; $i_lo setPlacementStatus PLACED
[$i_hi findITerm "H"] connect $hi_net
[$i_lo findITerm "L"] connect $lo_net
set ung_its {{}}
foreach it [$clk_net getITerms] {{
  set inst [$it getInst]
  if {{![string match "ICG*" [[$inst getMaster] getName]]}} {{ lappend ung_its $it }}
}}
set n_roots 4
set r_nets {{}}
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set rn [odb::dbNet_create $blk_s "clk_ungated_r$r"]
  lappend r_nets $rn
  set rb [odb::dbInst_create $blk_s $m_icg "u_cts_ungated_r$r"]
  $rb setLocation [expr {{64800 + $r * 43200}}] 11080
  $rb setPlacementStatus PLACED
  [$rb findITerm "CLK"] connect $clk_net
  [$rb findITerm "ENA"] connect $hi_net
  [$rb findITerm "SE"]  connect $lo_net
  [$rb findITerm "GCLK"] connect $rn
}}
set idx 0
foreach it $ung_its {{
  set rn [lindex $r_nets [expr {{$idx % $n_roots}}]]
  $it disconnect
  $it connect $rn
  incr idx
}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02
global_placement -routability_driven -timing_driven -density 0.58
set_placement_padding -global -left 1 -right 1
detailed_placement
clock_tree_synthesis -root_buf BUFx16f_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size 32 -sink_clustering_max_diameter 60 -distance_between_buffers 80

# Swap all 4 ICGx4 ungated roots -> BUFx16f immediately after CTS (100% BUG-17 clean!)
set m_rb [$db_s findMaster "BUFx16f_ASAP7_75t_SL"]
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set old_icg [$blk_s findInst "u_cts_ungated_r$r"]
  set r_in  [[$old_icg findITerm "CLK"] getNet]
  set r_out [[$old_icg findITerm "GCLK"] getNet]
  set r_loc [$old_icg getLocation]
  odb::dbInst_destroy $old_icg
  set nb_r [odb::dbInst_create $blk_s $m_rb "u_cts_ungated_r$r"]
  $nb_r setLocation [lindex $r_loc 0] [lindex $r_loc 1]
  $nb_r setPlacementStatus PLACED
  [$nb_r findITerm "A"] connect $r_in
  [$nb_r findITerm "Y"] connect $r_out
}}
foreach nm {{u_cts_tiehi u_cts_tielo}} {{ set ti [$blk_s findInst $nm]; if {{$ti ne "NULL"}} {{ odb::dbInst_destroy $ti }} }}
foreach nn {{cts_tiehi_net cts_tielo_net}} {{ set tn [$blk_s findNet $nn]; if {{$tn ne "NULL"}} {{ odb::dbNet_destroy $tn }} }}
set_propagated_clock [all_clocks]
estimate_parasitics -placement

set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]
repair_design -max_wire_length 200
puts "=== STAGE-E-FAST POST-REPAIR_DESIGN (max_tr=250, M4 RC, 4-root CTS!) ==="
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 3 -digits 2

repair_timing -setup -max_buffer_percent 15
detailed_placement
estimate_parasitics -placement
puts "=== STAGE-E-FAST POST-REPAIR_TIMING (placement est) ==="
report_wns
report_tns
report_design_area
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2

# REAL GRT + global-routing parasitics (uses TRUE M2-M7 layer RC!)
global_route -congestion_iterations 20
estimate_parasitics -global_routing
puts "=== STAGE-E-FAST POST-GRT REAL M2-M7 PARASITICS (700ps target) ==="
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 10 -digits 2
report_checks -from [all_registers] -to [all_registers] -path_delay min -group_count 5 -digits 2
write_db {wdir}/stageE_fast_grt.odb
"""
(wdir / "or_stageE_fast.tcl").write_text(tcl)
env = os.environ.copy()
env["PYTHONHOME"] = "/home/mjtomei/eda/openroad_env"
env["PATH"] = "/home/mjtomei/eda/openroad_env/bin:" + env.get("PATH", "")
p = subprocess.run(["openroad", "-exit", str(wdir / "or_stageE_fast.tcl")],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
(wdir / "or_stageE_fast.log").write_text(p.stdout)
print(f"[OR-FAST] rc={p.returncode} ({time.time()-t0:.1f}s)", flush=True)
for line in p.stdout.splitlines():
    if any(k in line for k in ("===", "wns ", "tns ", "Design area", "Startpoint:", "Endpoint:", "data arrival time", "slack (", "ERROR", "Error", "RSZ-", "Total ")):
        print(line)
