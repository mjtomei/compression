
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
read_def /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2/pc_hbm3e_ctrl_rev2.def
read_spef /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2/pc_hbm3e_ctrl_rev2.spef
source /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl
create_clock -name clk -period 1750.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_load 2.0 [all_outputs]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== STA_PWR ==="
report_power -digits 5
puts "=== PSM_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
analyze_power_grid -net VDD -vsrc /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2/vsrc_55um_070v.csv -outfile /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2/pdnsim_070v_fmax_vdd.csv
puts "=== PSM_VSS ==="
analyze_power_grid -net VSS -vsrc /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2/vsrc_55um_vss.csv -outfile /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2/pdnsim_070v_fmax_vss.csv
exit
