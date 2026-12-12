* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL TCFF_1F_DUAL_CUST
* Extracted FinFETs: 17 NMOS + 17 PMOS = 34 total (fins={2: 6, 1: 28})
.subckt tcff_1f_dual_cust_pex net_clk net_d0 net_d1 net_q0 net_q1 vdd vss
M0 net_q1 net_n_20 vss vss nfet l=0.021u w=0.1420u
M1 net_n_4 net_n_2 net_d0 vss nfet l=0.021u w=0.0710u
M2 net_n_5 net_clk net_n_4 vss nfet l=0.021u w=0.0710u
M3 vss net_n_9 net_n_5 vss nfet l=0.021u w=0.0710u
M4 net_n_9 net_n_4 vss vss nfet l=0.021u w=0.0710u
M5 net_n_6 net_clk net_n_9 vss nfet l=0.021u w=0.0710u
M6 net_n_7 net_n_2 net_n_6 vss nfet l=0.021u w=0.0710u
M7 vss net_q0 net_n_7 vss nfet l=0.021u w=0.0710u
M8 net_n_17 net_n_2 net_d1 vss nfet l=0.021u w=0.0710u
M9 net_n_30 net_clk net_n_17 vss nfet l=0.021u w=0.0710u
M10 vss net_n_19 net_n_30 vss nfet l=0.021u w=0.0710u
M11 net_n_19 net_n_17 vss vss nfet l=0.021u w=0.0710u
M12 net_n_20 net_clk net_n_19 vss nfet l=0.021u w=0.0710u
M13 net_n_31 net_n_2 net_n_20 vss nfet l=0.021u w=0.0710u
M14 vss net_q1 net_n_31 vss nfet l=0.021u w=0.0710u
M15 net_n_2 net_clk vss vss nfet l=0.021u w=0.1420u
M16 net_q0 net_n_6 vss vss nfet l=0.021u w=0.1420u
M17 net_n_17 net_clk net_d1 vdd pfet l=0.021u w=0.0710u
M18 net_n_18 net_n_2 net_n_17 vdd pfet l=0.021u w=0.0710u
M19 vdd net_n_19 net_n_18 vdd pfet l=0.021u w=0.0710u
M20 net_n_19 net_n_17 vdd vdd pfet l=0.021u w=0.0710u
M21 net_n_20 net_n_2 net_n_19 vdd pfet l=0.021u w=0.0710u
M22 net_n_21 net_clk net_n_20 vdd pfet l=0.021u w=0.0710u
M23 vdd net_q1 net_n_21 vdd pfet l=0.021u w=0.0710u
M24 net_q1 net_n_20 vdd vdd pfet l=0.021u w=0.1420u
M25 net_n_2 net_clk vdd vdd pfet l=0.021u w=0.1420u
M26 net_n_4 net_clk net_d0 vdd pfet l=0.021u w=0.0710u
M27 net_n_13 net_n_2 net_n_4 vdd pfet l=0.021u w=0.0710u
M28 vdd net_n_9 net_n_13 vdd pfet l=0.021u w=0.0710u
M29 net_n_9 net_n_4 vdd vdd pfet l=0.021u w=0.0710u
M30 net_n_6 net_n_2 net_n_9 vdd pfet l=0.021u w=0.0710u
M31 net_n_14 net_clk net_n_6 vdd pfet l=0.021u w=0.0710u
M32 vdd net_q0 net_n_14 vdd pfet l=0.021u w=0.0710u
M33 net_q0 net_n_6 vdd vdd pfet l=0.021u w=0.1420u
Cpex_0 net_n_13 vss 0.0457f
Cpex_1 net_n_14 vss 0.0457f
Cpex_2 net_n_17 vss 0.2808f
Cpex_3 net_n_18 vss 0.0457f
Cpex_4 net_n_19 vss 0.2418f
Cpex_5 net_n_2 vss 1.0068f
Cpex_6 net_n_20 vss 0.2768f
Cpex_7 net_n_21 vss 0.0457f
Cpex_8 net_n_30 vss 0.0456f
Cpex_9 net_n_31 vss 0.0445f
Cpex_10 net_n_4 vss 0.2820f
Cpex_11 net_n_5 vss 0.0456f
Cpex_12 net_n_6 vss 0.2768f
Cpex_13 net_n_7 vss 0.0445f
Cpex_14 net_n_9 vss 0.2418f
Cpex_15 net_clk vss 1.0325f
Cpex_16 net_d0 vss 0.1508f
Cpex_17 net_d1 vss 0.1348f
Cpex_18 net_q0 vss 0.2403f
Cpex_19 net_q1 vss 0.2403f
.ends
