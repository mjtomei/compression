* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL CSA_ACC_1F_TCFF_GDS
* Extracted FinFETs: 38 NMOS + 38 PMOS = 76 total (fins={2: 6, 1: 70})
.subckt csa_acc_1f_tcff_gds_pex net_clk net_clr net_in_b net_s_sh net_c_sh net_s_q net_c_q vdd vss
M0 net_s_q net_n_42 vss vss nfet l=0.021u w=0.1420u
M1 net_n_38 net_n_16 vss vss nfet l=0.021u w=0.0710u
M2 net_n_39 net_n_32 net_n_38 vss nfet l=0.021u w=0.0710u
M3 net_n_58 net_clk net_n_39 vss nfet l=0.021u w=0.0710u
M4 vss net_n_41 net_n_58 vss nfet l=0.021u w=0.0710u
M5 net_n_41 net_n_39 vss vss nfet l=0.021u w=0.0710u
M6 net_n_42 net_clk net_n_41 vss nfet l=0.021u w=0.0710u
M7 net_n_59 net_n_32 net_n_42 vss nfet l=0.021u w=0.0710u
M8 vss net_s_q net_n_59 vss nfet l=0.021u w=0.0710u
M9 net_c_q net_n_35 vss vss nfet l=0.021u w=0.1420u
M10 net_n_14 net_n_11 vss vss nfet l=0.021u w=0.0710u
M11 vss net_n_12 net_n_2 vss nfet l=0.021u w=0.0710u
M12 net_n_2 net_in_b vss vss nfet l=0.021u w=0.0710u
M13 net_n_15 net_n_14 net_n_2 vss nfet l=0.021u w=0.0710u
M14 net_n_3 net_n_12 net_n_15 vss nfet l=0.021u w=0.0710u
M15 vss net_in_b net_n_3 vss nfet l=0.021u w=0.0710u
M16 net_n_4 net_in_b vss vss nfet l=0.021u w=0.0710u
M17 vss net_n_12 net_n_4 vss nfet l=0.021u w=0.0710u
M18 net_n_4 net_n_14 vss vss nfet l=0.021u w=0.0710u
M19 net_n_16 net_n_15 net_n_4 vss nfet l=0.021u w=0.0710u
M20 net_n_5 net_n_14 net_n_16 vss nfet l=0.021u w=0.0710u
M21 net_n_6 net_n_12 net_n_5 vss nfet l=0.021u w=0.0710u
M22 vss net_in_b net_n_6 vss nfet l=0.021u w=0.0710u
M23 net_n_7 net_clr vss vss nfet l=0.021u w=0.0710u
M24 net_n_8 net_n_7 vss vss nfet l=0.021u w=0.0710u
M25 net_n_9 net_s_sh net_n_8 vss nfet l=0.021u w=0.0710u
M26 net_n_30 net_n_15 vss vss nfet l=0.021u w=0.0710u
M27 net_n_31 net_n_32 net_n_30 vss nfet l=0.021u w=0.0710u
M28 net_n_56 net_clk net_n_31 vss nfet l=0.021u w=0.0710u
M29 vss net_n_34 net_n_56 vss nfet l=0.021u w=0.0710u
M30 net_n_34 net_n_31 vss vss nfet l=0.021u w=0.0710u
M31 net_n_35 net_clk net_n_34 vss nfet l=0.021u w=0.0710u
M32 net_n_57 net_n_32 net_n_35 vss nfet l=0.021u w=0.0710u
M33 vss net_c_q net_n_57 vss nfet l=0.021u w=0.0710u
M34 net_n_10 net_n_7 vss vss nfet l=0.021u w=0.0710u
M35 net_n_11 net_c_sh net_n_10 vss nfet l=0.021u w=0.0710u
M36 net_n_12 net_n_9 vss vss nfet l=0.021u w=0.0710u
M37 net_n_32 net_clk vss vss nfet l=0.021u w=0.1420u
M38 net_s_q net_n_42 vdd vdd pfet l=0.021u w=0.1420u
M39 net_n_32 net_clk vdd vdd pfet l=0.021u w=0.1420u
M40 net_c_q net_n_35 vdd vdd pfet l=0.021u w=0.1420u
M41 vdd net_n_12 net_n_20 vdd pfet l=0.021u w=0.0710u
M42 net_n_20 net_in_b vdd vdd pfet l=0.021u w=0.0710u
M43 net_n_15 net_n_14 net_n_20 vdd pfet l=0.021u w=0.0710u
M44 net_n_21 net_n_12 net_n_15 vdd pfet l=0.021u w=0.0710u
M45 vdd net_in_b net_n_21 vdd pfet l=0.021u w=0.0710u
M46 net_n_22 net_in_b vdd vdd pfet l=0.021u w=0.0710u
M47 vdd net_n_12 net_n_22 vdd pfet l=0.021u w=0.0710u
M48 net_n_22 net_n_14 vdd vdd pfet l=0.021u w=0.0710u
M49 net_n_16 net_n_15 net_n_22 vdd pfet l=0.021u w=0.0710u
M50 net_n_23 net_n_14 net_n_16 vdd pfet l=0.021u w=0.0710u
M51 net_n_24 net_n_12 net_n_23 vdd pfet l=0.021u w=0.0710u
M52 vdd net_in_b net_n_24 vdd pfet l=0.021u w=0.0710u
M53 net_n_7 net_clr vdd vdd pfet l=0.021u w=0.0710u
M54 net_n_11 net_n_7 vdd vdd pfet l=0.021u w=0.0710u
M55 vdd net_c_sh net_n_11 vdd pfet l=0.021u w=0.0710u
M56 net_n_30 net_n_15 vdd vdd pfet l=0.021u w=0.0710u
M57 net_n_31 net_clk net_n_30 vdd pfet l=0.021u w=0.0710u
M58 net_n_33 net_n_32 net_n_31 vdd pfet l=0.021u w=0.0710u
M59 vdd net_n_34 net_n_33 vdd pfet l=0.021u w=0.0710u
M60 net_n_34 net_n_31 vdd vdd pfet l=0.021u w=0.0710u
M61 net_n_35 net_n_32 net_n_34 vdd pfet l=0.021u w=0.0710u
M62 net_n_36 net_clk net_n_35 vdd pfet l=0.021u w=0.0710u
M63 vdd net_c_q net_n_36 vdd pfet l=0.021u w=0.0710u
M64 net_n_38 net_n_16 vdd vdd pfet l=0.021u w=0.0710u
M65 net_n_39 net_clk net_n_38 vdd pfet l=0.021u w=0.0710u
M66 net_n_40 net_n_32 net_n_39 vdd pfet l=0.021u w=0.0710u
M67 vdd net_n_41 net_n_40 vdd pfet l=0.021u w=0.0710u
M68 net_n_41 net_n_39 vdd vdd pfet l=0.021u w=0.0710u
M69 net_n_42 net_n_32 net_n_41 vdd pfet l=0.021u w=0.0710u
M70 net_n_43 net_clk net_n_42 vdd pfet l=0.021u w=0.0710u
M71 vdd net_s_q net_n_43 vdd pfet l=0.021u w=0.0710u
M72 net_n_9 net_n_7 vdd vdd pfet l=0.021u w=0.0710u
M73 vdd net_s_sh net_n_9 vdd pfet l=0.021u w=0.0710u
M74 net_n_14 net_n_11 vdd vdd pfet l=0.021u w=0.0710u
M75 net_n_12 net_n_9 vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_10 vss 0.0427f
Cpex_1 net_n_11 vss 0.2214f
Cpex_2 net_n_12 vss 0.7014f
Cpex_3 net_n_14 vss 0.5841f
Cpex_4 net_n_15 vss 0.5018f
Cpex_5 net_n_16 vss 0.3588f
Cpex_6 net_n_2 vss 0.0949f
Cpex_7 net_n_20 vss 0.0985f
Cpex_8 net_n_21 vss 0.0457f
Cpex_9 net_n_22 vss 0.1011f
Cpex_10 net_n_23 vss 0.0457f
Cpex_11 net_n_24 vss 0.0457f
Cpex_12 net_n_3 vss 0.0456f
Cpex_13 net_n_30 vss 0.1344f
Cpex_14 net_n_31 vss 0.2778f
Cpex_15 net_n_32 vss 1.0464f
Cpex_16 net_n_33 vss 0.0456f
Cpex_17 net_n_34 vss 0.2418f
Cpex_18 net_n_35 vss 0.2893f
Cpex_19 net_n_36 vss 0.0457f
Cpex_20 net_n_38 vss 0.1337f
Cpex_21 net_n_39 vss 0.2787f
Cpex_22 net_n_4 vss 0.1011f
Cpex_23 net_n_40 vss 0.0457f
Cpex_24 net_n_41 vss 0.2418f
Cpex_25 net_n_42 vss 0.2761f
Cpex_26 net_n_43 vss 0.0446f
Cpex_27 net_n_5 vss 0.0441f
Cpex_28 net_n_56 vss 0.0456f
Cpex_29 net_n_57 vss 0.0456f
Cpex_30 net_n_58 vss 0.0456f
Cpex_31 net_n_59 vss 0.0445f
Cpex_32 net_n_6 vss 0.0456f
Cpex_33 net_n_7 vss 0.3858f
Cpex_34 net_n_8 vss 0.0456f
Cpex_35 net_n_9 vss 0.2340f
Cpex_36 net_clk vss 1.0025f
Cpex_37 net_clr vss 0.0753f
Cpex_38 net_c_q vss 0.2603f
Cpex_39 net_c_sh vss 0.0922f
Cpex_40 net_in_b vss 0.4379f
Cpex_41 net_s_q vss 0.2403f
Cpex_42 net_s_sh vss 0.1010f
.ends
