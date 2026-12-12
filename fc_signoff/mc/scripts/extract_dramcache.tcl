set_thread_count 1
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_SL_1x_220121a.lef
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib
read_verilog /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/pc_hbm3e_ctrl_dramcache/pc_hbm3e_ctrl_dramcache_routed.v
link_design pc_hbm3e_ctrl_dramcache
read_spef /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/pc_hbm3e_ctrl_dramcache/pc_hbm3e_ctrl_dramcache.spef
create_clock -name clk -period 740.0 [get_ports clk]
set_propagated_clock [all_clocks]
puts "=== MAX_INTERNAL ==="
report_checks -path_delay max -from [all_registers] -to [all_registers] -format full_clock_expanded -fields {slew cap input_pins nets fanout} -digits 4 -group_count 1
puts "=== MIN_INTERNAL ==="
report_checks -path_delay min -from [all_registers] -to [all_registers] -format full_clock_expanded -fields {slew cap input_pins nets fanout} -digits 4 -group_count 1
exit
