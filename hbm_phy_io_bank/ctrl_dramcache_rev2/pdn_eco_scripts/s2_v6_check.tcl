
set_thread_count 4
read_lef /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/asap7_tech_1x_201209_ant.lef
read_lef /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/asap7sc7p5t_28_SL_1x_220121a_ant.lef
read_lef /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust.lef
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib
read_liberty /home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust_070v.lib
read_db /tmp/rev2_eco_v6/ready_v6.odb
source /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl
set_wire_rc -signal -layer M3
set_wire_rc -clock  -layer M5
create_clock -name clk -period 1700.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
estimate_parasitics -placement
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== PDNSIM 070V @ 1700ps (v6: M5=11.52/M6=8.64/M7=11.52 + HPWL>=24um diodes) ===" ; flush stdout
report_power -digits 4
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
analyze_power_grid -net VDD -vsrc /tmp/rev2_eco_probe/vsrc_070_vdd.csv -outfile /tmp/rev2_eco_v6/ir_070_vdd.csv
analyze_power_grid -net VSS -vsrc /tmp/rev2_eco_probe/vsrc_070_vss.csv -outfile /tmp/rev2_eco_v6/ir_070_vss.csv

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02
set_global_routing_region_adjustment {0.0 236.5 259.2 237.6} -layer 6 -adjustment 1.0
set_global_routing_region_adjustment {0.0 0.0 259.2 1.1}     -layer 6 -adjustment 1.0
set_global_routing_region_adjustment {0.0 236.5 259.2 237.6} -layer 4 -adjustment 0.9
set_global_routing_region_adjustment {0.0 0.0 259.2 1.1}     -layer 4 -adjustment 0.9
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file /tmp/rev2_eco_v6/grt.guide -congestion_iterations 25 -verbose
exit
