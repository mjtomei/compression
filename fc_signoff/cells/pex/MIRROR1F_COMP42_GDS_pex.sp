* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL MIRROR1F_COMP42_GDS
* Extracted FinFETs: 27 NMOS + 27 PMOS = 54 total (fins={2: 26, 1: 28})
.subckt mirror1f_comp42_gds_pex net_x0 net_x1 net_x2 net_x3 net_ci net_s net_c net_co vdd vss
M0 vss net_n_12 net_n_36 vss nfet l=0.021u w=0.1420u
M1 net_n_36 net_n_11 vss vss nfet l=0.021u w=0.1420u
M2 net_c net_n_23 net_n_36 vss nfet l=0.021u w=0.1420u
M3 net_n_37 net_n_12 net_c vss nfet l=0.021u w=0.1420u
M4 vss net_n_11 net_n_37 vss nfet l=0.021u w=0.1420u
M5 net_n_38 net_n_11 vss vss nfet l=0.021u w=0.1420u
M6 vss net_n_12 net_n_38 vss nfet l=0.021u w=0.1420u
M7 net_n_38 net_n_23 vss vss nfet l=0.021u w=0.1420u
M8 net_s net_c net_n_38 vss nfet l=0.021u w=0.1420u
M9 net_n_39 net_n_23 net_s vss nfet l=0.021u w=0.1420u
M10 net_n_40 net_n_12 net_n_39 vss nfet l=0.021u w=0.1420u
M11 vss net_n_11 net_n_40 vss nfet l=0.021u w=0.1420u
M12 net_co net_n_3 vss vss nfet l=0.021u w=0.1420u
M13 net_n_23 net_ci vss vss nfet l=0.021u w=0.0710u
M14 vss net_x1 net_n_2 vss nfet l=0.021u w=0.0710u
M15 net_n_2 net_x0 vss vss nfet l=0.021u w=0.0710u
M16 net_n_3 net_x2 net_n_2 vss nfet l=0.021u w=0.0710u
M17 net_n_4 net_x1 net_n_3 vss nfet l=0.021u w=0.0710u
M18 vss net_x0 net_n_4 vss nfet l=0.021u w=0.0710u
M19 net_n_5 net_x0 vss vss nfet l=0.021u w=0.0710u
M20 vss net_x1 net_n_5 vss nfet l=0.021u w=0.0710u
M21 net_n_5 net_x2 vss vss nfet l=0.021u w=0.0710u
M22 net_n_11 net_n_3 net_n_5 vss nfet l=0.021u w=0.0710u
M23 net_n_6 net_x2 net_n_11 vss nfet l=0.021u w=0.0710u
M24 net_n_7 net_x1 net_n_6 vss nfet l=0.021u w=0.0710u
M25 vss net_x0 net_n_7 vss nfet l=0.021u w=0.0710u
M26 net_n_12 net_x3 vss vss nfet l=0.021u w=0.0710u
M27 vdd net_n_12 net_n_24 vdd pfet l=0.021u w=0.1420u
M28 net_n_24 net_n_11 vdd vdd pfet l=0.021u w=0.1420u
M29 net_c net_n_23 net_n_24 vdd pfet l=0.021u w=0.1420u
M30 net_n_26 net_n_12 net_c vdd pfet l=0.021u w=0.1420u
M31 vdd net_n_11 net_n_26 vdd pfet l=0.021u w=0.1420u
M32 net_n_27 net_n_11 vdd vdd pfet l=0.021u w=0.1420u
M33 vdd net_n_12 net_n_27 vdd pfet l=0.021u w=0.1420u
M34 net_n_27 net_n_23 vdd vdd pfet l=0.021u w=0.1420u
M35 net_s net_c net_n_27 vdd pfet l=0.021u w=0.1420u
M36 net_n_29 net_n_23 net_s vdd pfet l=0.021u w=0.1420u
M37 net_n_30 net_n_12 net_n_29 vdd pfet l=0.021u w=0.1420u
M38 vdd net_n_11 net_n_30 vdd pfet l=0.021u w=0.1420u
M39 net_n_23 net_ci vdd vdd pfet l=0.021u w=0.0710u
M40 net_co net_n_3 vdd vdd pfet l=0.021u w=0.1420u
M41 vdd net_x1 net_n_15 vdd pfet l=0.021u w=0.0710u
M42 net_n_15 net_x0 vdd vdd pfet l=0.021u w=0.0710u
M43 net_n_3 net_x2 net_n_15 vdd pfet l=0.021u w=0.0710u
M44 net_n_16 net_x1 net_n_3 vdd pfet l=0.021u w=0.0710u
M45 vdd net_x0 net_n_16 vdd pfet l=0.021u w=0.0710u
M46 net_n_17 net_x0 vdd vdd pfet l=0.021u w=0.0710u
M47 vdd net_x1 net_n_17 vdd pfet l=0.021u w=0.0710u
M48 net_n_17 net_x2 vdd vdd pfet l=0.021u w=0.0710u
M49 net_n_11 net_n_3 net_n_17 vdd pfet l=0.021u w=0.0710u
M50 net_n_18 net_x2 net_n_11 vdd pfet l=0.021u w=0.0710u
M51 net_n_19 net_x1 net_n_18 vdd pfet l=0.021u w=0.0710u
M52 vdd net_x0 net_n_19 vdd pfet l=0.021u w=0.0710u
M53 net_n_12 net_x3 vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_11 vss 0.6207f
Cpex_1 net_n_12 vss 0.7103f
Cpex_2 net_n_15 vss 0.0964f
Cpex_3 net_n_16 vss 0.0457f
Cpex_4 net_n_17 vss 0.1011f
Cpex_5 net_n_18 vss 0.0451f
Cpex_6 net_n_19 vss 0.0456f
Cpex_7 net_n_2 vss 0.0927f
Cpex_8 net_n_23 vss 0.5627f
Cpex_9 net_n_24 vss 0.1124f
Cpex_10 net_n_26 vss 0.0513f
Cpex_11 net_n_27 vss 0.1124f
Cpex_12 net_n_29 vss 0.0506f
Cpex_13 net_n_3 vss 0.4547f
Cpex_14 net_n_30 vss 0.0485f
Cpex_15 net_n_36 vss 0.1086f
Cpex_16 net_n_37 vss 0.0513f
Cpex_17 net_n_38 vss 0.1124f
Cpex_18 net_n_39 vss 0.0498f
Cpex_19 net_n_4 vss 0.0456f
Cpex_20 net_n_40 vss 0.0502f
Cpex_21 net_n_5 vss 0.1011f
Cpex_22 net_n_6 vss 0.0434f
Cpex_23 net_n_7 vss 0.0427f
Cpex_24 net_c vss 0.3245f
Cpex_25 net_ci vss 0.0711f
Cpex_26 net_co vss 0.1367f
Cpex_27 net_s vss 0.1817f
Cpex_28 net_x0 vss 0.4544f
Cpex_29 net_x1 vss 0.4690f
Cpex_30 net_x2 vss 0.3759f
Cpex_31 net_x3 vss 0.0778f
.ends
