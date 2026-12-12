* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL TCFF_1F_QUAD_CUST
* Extracted FinFETs: 33 NMOS + 33 PMOS = 66 total (fins={1: 64, 2: 2})
.subckt tcff_1f_quad_cust_pex net_clk net_d0 net_d1 net_d2 net_d3 net_q0 net_q1 net_q2 net_q3 vdd vss
M0 net_n_33 net_n_11 net_d3 vss nfet l=0.021u w=0.0710u
M1 net_n_48 net_clk net_n_33 vss nfet l=0.021u w=0.0710u
M2 vss net_n_35 net_n_48 vss nfet l=0.021u w=0.0710u
M3 net_n_35 net_n_33 vss vss nfet l=0.021u w=0.0710u
M4 net_n_36 net_clk net_n_35 vss nfet l=0.021u w=0.0710u
M5 net_n_49 net_n_11 net_n_36 vss nfet l=0.021u w=0.0710u
M6 vss net_q3 net_n_49 vss nfet l=0.021u w=0.0710u
M7 net_q3 net_n_36 vss vss nfet l=0.021u w=0.0710u
M8 net_n_7 net_n_11 net_d1 vss nfet l=0.021u w=0.0710u
M9 net_n_8 net_clk net_n_7 vss nfet l=0.021u w=0.0710u
M10 vss net_n_9 net_n_8 vss nfet l=0.021u w=0.0710u
M11 net_n_9 net_n_7 vss vss nfet l=0.021u w=0.0710u
M12 net_n_16 net_clk net_n_9 vss nfet l=0.021u w=0.0710u
M13 net_n_10 net_n_11 net_n_16 vss nfet l=0.021u w=0.0710u
M14 vss net_q1 net_n_10 vss nfet l=0.021u w=0.0710u
M15 net_q1 net_n_16 vss vss nfet l=0.021u w=0.0710u
M16 net_n_12 net_n_11 net_d0 vss nfet l=0.021u w=0.0710u
M17 net_n_3 net_clk net_n_12 vss nfet l=0.021u w=0.0710u
M18 vss net_n_4 net_n_3 vss nfet l=0.021u w=0.0710u
M19 net_n_4 net_n_12 vss vss nfet l=0.021u w=0.0710u
M20 net_n_5 net_clk net_n_4 vss nfet l=0.021u w=0.0710u
M21 net_n_6 net_n_11 net_n_5 vss nfet l=0.021u w=0.0710u
M22 vss net_q0 net_n_6 vss nfet l=0.021u w=0.0710u
M23 net_q0 net_n_5 vss vss nfet l=0.021u w=0.0710u
M24 net_n_26 net_n_11 net_d2 vss nfet l=0.021u w=0.0710u
M25 net_n_46 net_clk net_n_26 vss nfet l=0.021u w=0.0710u
M26 vss net_n_28 net_n_46 vss nfet l=0.021u w=0.0710u
M27 net_n_28 net_n_26 vss vss nfet l=0.021u w=0.0710u
M28 net_n_29 net_clk net_n_28 vss nfet l=0.021u w=0.0710u
M29 net_n_47 net_n_11 net_n_29 vss nfet l=0.021u w=0.0710u
M30 vss net_q2 net_n_47 vss nfet l=0.021u w=0.0710u
M31 net_q2 net_n_29 vss vss nfet l=0.021u w=0.0710u
M32 net_n_11 net_clk vss vss nfet l=0.021u w=0.1420u
M33 net_n_7 net_clk net_d1 vdd pfet l=0.021u w=0.0710u
M34 net_n_20 net_n_11 net_n_7 vdd pfet l=0.021u w=0.0710u
M35 vdd net_n_9 net_n_20 vdd pfet l=0.021u w=0.0710u
M36 net_n_9 net_n_7 vdd vdd pfet l=0.021u w=0.0710u
M37 net_n_16 net_n_11 net_n_9 vdd pfet l=0.021u w=0.0710u
M38 net_n_21 net_clk net_n_16 vdd pfet l=0.021u w=0.0710u
M39 vdd net_q1 net_n_21 vdd pfet l=0.021u w=0.0710u
M40 net_q1 net_n_16 vdd vdd pfet l=0.021u w=0.0710u
M41 net_n_12 net_clk net_d0 vdd pfet l=0.021u w=0.0710u
M42 net_n_18 net_n_11 net_n_12 vdd pfet l=0.021u w=0.0710u
M43 vdd net_n_4 net_n_18 vdd pfet l=0.021u w=0.0710u
M44 net_n_4 net_n_12 vdd vdd pfet l=0.021u w=0.0710u
M45 net_n_5 net_n_11 net_n_4 vdd pfet l=0.021u w=0.0710u
M46 net_n_19 net_clk net_n_5 vdd pfet l=0.021u w=0.0710u
M47 vdd net_q0 net_n_19 vdd pfet l=0.021u w=0.0710u
M48 net_q0 net_n_5 vdd vdd pfet l=0.021u w=0.0710u
M49 net_n_33 net_clk net_d3 vdd pfet l=0.021u w=0.0710u
M50 net_n_34 net_n_11 net_n_33 vdd pfet l=0.021u w=0.0710u
M51 vdd net_n_35 net_n_34 vdd pfet l=0.021u w=0.0710u
M52 net_n_35 net_n_33 vdd vdd pfet l=0.021u w=0.0710u
M53 net_n_36 net_n_11 net_n_35 vdd pfet l=0.021u w=0.0710u
M54 net_n_37 net_clk net_n_36 vdd pfet l=0.021u w=0.0710u
M55 vdd net_q3 net_n_37 vdd pfet l=0.021u w=0.0710u
M56 net_q3 net_n_36 vdd vdd pfet l=0.021u w=0.0710u
M57 net_n_26 net_clk net_d2 vdd pfet l=0.021u w=0.0710u
M58 net_n_27 net_n_11 net_n_26 vdd pfet l=0.021u w=0.0710u
M59 vdd net_n_28 net_n_27 vdd pfet l=0.021u w=0.0710u
M60 net_n_28 net_n_26 vdd vdd pfet l=0.021u w=0.0710u
M61 net_n_29 net_n_11 net_n_28 vdd pfet l=0.021u w=0.0710u
M62 net_n_30 net_clk net_n_29 vdd pfet l=0.021u w=0.0710u
M63 vdd net_q2 net_n_30 vdd pfet l=0.021u w=0.0710u
M64 net_q2 net_n_29 vdd vdd pfet l=0.021u w=0.0710u
M65 net_n_11 net_clk vdd vdd pfet l=0.021u w=0.1420u
Cpex_0 net_n_10 vss 0.0456f
Cpex_1 net_n_11 vss 1.8404f
Cpex_2 net_n_12 vss 0.2753f
Cpex_3 net_n_16 vss 0.2729f
Cpex_4 net_n_18 vss 0.0457f
Cpex_5 net_n_19 vss 0.0457f
Cpex_6 net_n_20 vss 0.0457f
Cpex_7 net_n_21 vss 0.0457f
Cpex_8 net_n_26 vss 0.2737f
Cpex_9 net_n_27 vss 0.0457f
Cpex_10 net_n_28 vss 0.2418f
Cpex_11 net_n_29 vss 0.2815f
Cpex_12 net_n_3 vss 0.0456f
Cpex_13 net_n_30 vss 0.0457f
Cpex_14 net_n_33 vss 0.2737f
Cpex_15 net_n_34 vss 0.0457f
Cpex_16 net_n_35 vss 0.2418f
Cpex_17 net_n_36 vss 0.2729f
Cpex_18 net_n_37 vss 0.0457f
Cpex_19 net_n_4 vss 0.2418f
Cpex_20 net_n_46 vss 0.0456f
Cpex_21 net_n_47 vss 0.0456f
Cpex_22 net_n_48 vss 0.0456f
Cpex_23 net_n_49 vss 0.0456f
Cpex_24 net_n_5 vss 0.2798f
Cpex_25 net_n_6 vss 0.0456f
Cpex_26 net_n_7 vss 0.2753f
Cpex_27 net_n_8 vss 0.0456f
Cpex_28 net_n_9 vss 0.2418f
Cpex_29 net_clk vss 1.8539f
Cpex_30 net_d0 vss 0.1508f
Cpex_31 net_d1 vss 0.1554f
Cpex_32 net_d2 vss 0.1348f
Cpex_33 net_d3 vss 0.1575f
Cpex_34 net_q0 vss 0.2411f
Cpex_35 net_q1 vss 0.2336f
Cpex_36 net_q2 vss 0.2411f
Cpex_37 net_q3 vss 0.2336f
.ends
