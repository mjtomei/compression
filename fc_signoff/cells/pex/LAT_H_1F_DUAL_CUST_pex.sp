* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL LAT_H_1F_DUAL_CUST
* Extracted FinFETs: 11 NMOS + 11 PMOS = 22 total (fins={1: 16, 2: 6})
.subckt lat_h_1f_dual_cust_pex net_clk net_d0 net_d1 net_q0 net_q1 vdd vss
M0 net_n_13 net_d1 vss vss nfet l=0.021u w=0.0710u
M1 net_n_14 net_clk net_n_13 vss nfet l=0.021u w=0.0710u
M2 net_n_25 net_n_2 net_n_14 vss nfet l=0.021u w=0.0710u
M3 vss net_q1 net_n_25 vss nfet l=0.021u w=0.0710u
M4 net_q1 net_n_14 vss vss nfet l=0.021u w=0.1420u
M5 net_n_2 net_clk vss vss nfet l=0.021u w=0.1420u
M6 net_n_6 net_d0 vss vss nfet l=0.021u w=0.0710u
M7 net_n_4 net_clk net_n_6 vss nfet l=0.021u w=0.0710u
M8 net_n_5 net_n_2 net_n_4 vss nfet l=0.021u w=0.0710u
M9 vss net_q0 net_n_5 vss nfet l=0.021u w=0.0710u
M10 net_q0 net_n_4 vss vss nfet l=0.021u w=0.1420u
M11 net_q1 net_n_14 vdd vdd pfet l=0.021u w=0.1420u
M12 net_n_13 net_d1 vdd vdd pfet l=0.021u w=0.0710u
M13 net_n_14 net_n_2 net_n_13 vdd pfet l=0.021u w=0.0710u
M14 net_n_15 net_clk net_n_14 vdd pfet l=0.021u w=0.0710u
M15 vdd net_q1 net_n_15 vdd pfet l=0.021u w=0.0710u
M16 net_q0 net_n_4 vdd vdd pfet l=0.021u w=0.1420u
M17 net_n_6 net_d0 vdd vdd pfet l=0.021u w=0.0710u
M18 net_n_4 net_n_2 net_n_6 vdd pfet l=0.021u w=0.0710u
M19 net_n_11 net_clk net_n_4 vdd pfet l=0.021u w=0.0710u
M20 vdd net_q0 net_n_11 vdd pfet l=0.021u w=0.0710u
M21 net_n_2 net_clk vdd vdd pfet l=0.021u w=0.1420u
Cpex_0 net_n_11 vss 0.0457f
Cpex_1 net_n_13 vss 0.1370f
Cpex_2 net_n_14 vss 0.2700f
Cpex_3 net_n_15 vss 0.0457f
Cpex_4 net_n_2 vss 0.6212f
Cpex_5 net_n_25 vss 0.0445f
Cpex_6 net_n_4 vss 0.2705f
Cpex_7 net_n_5 vss 0.0445f
Cpex_8 net_n_6 vss 0.1370f
Cpex_9 net_clk vss 0.5823f
Cpex_10 net_d0 vss 0.0749f
Cpex_11 net_d1 vss 0.0749f
Cpex_12 net_q0 vss 0.2403f
Cpex_13 net_q1 vss 0.2403f
.ends
