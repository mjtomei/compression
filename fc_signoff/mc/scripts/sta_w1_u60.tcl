
set_thread_count 1
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef
read_lef /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_SL_1x_220121a.lef
read_lef /home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef
read_lef /home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/v6_pipe_cells_ASAP7.lef
read_lef /home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.lef
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib
read_liberty /home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib
read_liberty /home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0700_25C.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/v6_pipe_cells_SLVT_TT_0700.lib
read_liberty /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/v6_tcff_quad_SLVT_TT_0700.lib
read_verilog /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks/wg_w1_bitpar_p4_48x96_u60/wg_w1_bitpar_p4_48x96_u60_routed.v
link_design wg_w1_bitpar_p4_48x96_u60
create_clock -name clk -period 1000.0 [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
read_spef /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks/wg_w1_bitpar_p4_48x96_u60/wg_w1_bitpar_p4_48x96_u60.spef
puts "=== SEC_MAX_INTERNAL ==="
catch { report_checks -path_delay max -from [all_registers] -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {slew cap input_pins nets fanout} -digits 4 }
puts "=== SEC_MIN_INTERNAL ==="
catch { report_checks -path_delay min -from [all_registers] -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {slew cap input_pins nets fanout} -digits 4 }
exit
