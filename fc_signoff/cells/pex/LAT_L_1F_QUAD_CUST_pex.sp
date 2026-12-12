* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL LAT_L_1F_QUAD_CUST
* Extracted FinFETs: 21 NMOS + 21 PMOS = 42 total (fins={1: 42})
.subckt lat_l_1f_quad_cust_pex net_clk net_d0 net_d1 net_d2 net_d3 net_q0 net_q1 net_q2 net_q3 vdd vss
M0 net_n_20 net_d2 vss vss nfet l=0.021u w=0.0710u
M1 net_n_21 net_n_2 net_n_20 vss nfet l=0.021u w=0.0710u
M2 net_n_36 net_clk net_n_21 vss nfet l=0.021u w=0.0710u
M3 vss net_q2 net_n_36 vss nfet l=0.021u w=0.0710u
M4 net_q2 net_n_21 vss vss nfet l=0.021u w=0.0710u
M5 net_n_24 net_d3 vss vss nfet l=0.021u w=0.0710u
M6 net_n_25 net_n_2 net_n_24 vss nfet l=0.021u w=0.0710u
M7 net_n_37 net_clk net_n_25 vss nfet l=0.021u w=0.0710u
M8 vss net_q3 net_n_37 vss nfet l=0.021u w=0.0710u
M9 net_q3 net_n_25 vss vss nfet l=0.021u w=0.0710u
M10 net_n_2 net_clk vss vss nfet l=0.021u w=0.0710u
M11 net_n_3 net_d0 vss vss nfet l=0.021u w=0.0710u
M12 net_n_7 net_n_2 net_n_3 vss nfet l=0.021u w=0.0710u
M13 net_n_4 net_clk net_n_7 vss nfet l=0.021u w=0.0710u
M14 vss net_q0 net_n_4 vss nfet l=0.021u w=0.0710u
M15 net_q0 net_n_7 vss vss nfet l=0.021u w=0.0710u
M16 net_n_5 net_d1 vss vss nfet l=0.021u w=0.0710u
M17 net_n_14 net_n_2 net_n_5 vss nfet l=0.021u w=0.0710u
M18 net_n_6 net_clk net_n_14 vss nfet l=0.021u w=0.0710u
M19 vss net_q1 net_n_6 vss nfet l=0.021u w=0.0710u
M20 net_q1 net_n_14 vss vss nfet l=0.021u w=0.0710u
M21 net_n_24 net_d3 vdd vdd pfet l=0.021u w=0.0710u
M22 net_n_25 net_clk net_n_24 vdd pfet l=0.021u w=0.0710u
M23 net_n_26 net_n_2 net_n_25 vdd pfet l=0.021u w=0.0710u
M24 vdd net_q3 net_n_26 vdd pfet l=0.021u w=0.0710u
M25 net_q3 net_n_25 vdd vdd pfet l=0.021u w=0.0710u
M26 net_n_20 net_d2 vdd vdd pfet l=0.021u w=0.0710u
M27 net_n_21 net_clk net_n_20 vdd pfet l=0.021u w=0.0710u
M28 net_n_22 net_n_2 net_n_21 vdd pfet l=0.021u w=0.0710u
M29 vdd net_q2 net_n_22 vdd pfet l=0.021u w=0.0710u
M30 net_q2 net_n_21 vdd vdd pfet l=0.021u w=0.0710u
M31 net_n_2 net_clk vdd vdd pfet l=0.021u w=0.0710u
M32 net_n_3 net_d0 vdd vdd pfet l=0.021u w=0.0710u
M33 net_n_7 net_clk net_n_3 vdd pfet l=0.021u w=0.0710u
M34 net_n_13 net_n_2 net_n_7 vdd pfet l=0.021u w=0.0710u
M35 vdd net_q0 net_n_13 vdd pfet l=0.021u w=0.0710u
M36 net_q0 net_n_7 vdd vdd pfet l=0.021u w=0.0710u
M37 net_n_5 net_d1 vdd vdd pfet l=0.021u w=0.0710u
M38 net_n_14 net_clk net_n_5 vdd pfet l=0.021u w=0.0710u
M39 net_n_15 net_n_2 net_n_14 vdd pfet l=0.021u w=0.0710u
M40 vdd net_q1 net_n_15 vdd pfet l=0.021u w=0.0710u
M41 net_q1 net_n_14 vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_13 vss 0.0457f
Cpex_1 net_n_14 vss 0.2641f
Cpex_2 net_n_15 vss 0.0457f
Cpex_3 net_n_2 vss 1.1153f
Cpex_4 net_n_20 vss 0.1332f
Cpex_5 net_n_21 vss 0.2658f
Cpex_6 net_n_22 vss 0.0457f
Cpex_7 net_n_24 vss 0.1332f
Cpex_8 net_n_25 vss 0.2641f
Cpex_9 net_n_26 vss 0.0457f
Cpex_10 net_n_3 vss 0.1337f
Cpex_11 net_n_36 vss 0.0456f
Cpex_12 net_n_37 vss 0.0456f
Cpex_13 net_n_4 vss 0.0456f
Cpex_14 net_n_5 vss 0.1337f
Cpex_15 net_n_6 vss 0.0456f
Cpex_16 net_n_7 vss 0.2658f
Cpex_17 net_clk vss 1.0554f
Cpex_18 net_d0 vss 0.0749f
Cpex_19 net_d1 vss 0.0749f
Cpex_20 net_d2 vss 0.0749f
Cpex_21 net_d3 vss 0.0749f
Cpex_22 net_q0 vss 0.2321f
Cpex_23 net_q1 vss 0.2278f
Cpex_24 net_q2 vss 0.2321f
Cpex_25 net_q3 vss 0.2278f
.ends
