* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL CCA_BIT_1F_CUST
* Extracted FinFETs: 17 NMOS + 17 PMOS = 34 total (fins={2: 6, 1: 28})
.subckt cca_bit_1f_cust_pex net_a net_b net_ci net_cib net_co net_cob net_done vdd vss
M0 net_cob net_n_32 vss vss nfet l=0.021u w=0.1420u
M1 net_n_31 net_n_6 vss vss nfet l=0.021u w=0.0710u
M2 net_n_32 net_n_20 net_n_31 vss nfet l=0.021u w=0.0710u
M3 net_n_33 net_cib net_n_32 vss nfet l=0.021u w=0.0710u
M4 vss net_n_6 net_n_33 vss nfet l=0.021u w=0.0710u
M5 net_n_33 net_n_20 vss vss nfet l=0.021u w=0.0710u
M6 net_n_2 net_a vss vss nfet l=0.021u w=0.0710u
M7 net_n_12 net_b net_n_2 vss nfet l=0.021u w=0.0710u
M8 net_n_3 net_ci net_n_12 vss nfet l=0.021u w=0.0710u
M9 vss net_a net_n_3 vss nfet l=0.021u w=0.0710u
M10 net_n_3 net_b vss vss nfet l=0.021u w=0.0710u
M11 net_co net_n_12 vss vss nfet l=0.021u w=0.1420u
M12 net_n_9 net_co vss vss nfet l=0.021u w=0.0710u
M13 vss net_cob net_n_9 vss nfet l=0.021u w=0.0710u
M14 net_done net_n_9 vss vss nfet l=0.021u w=0.1420u
M15 net_n_6 net_a vss vss nfet l=0.021u w=0.0710u
M16 net_n_20 net_b vss vss nfet l=0.021u w=0.0710u
M17 net_cob net_n_32 vdd vdd pfet l=0.021u w=0.1420u
M18 net_n_21 net_n_6 vdd vdd pfet l=0.021u w=0.0710u
M19 net_n_32 net_n_20 net_n_21 vdd pfet l=0.021u w=0.0710u
M20 net_n_23 net_cib net_n_32 vdd pfet l=0.021u w=0.0710u
M21 vdd net_n_6 net_n_23 vdd pfet l=0.021u w=0.0710u
M22 net_n_23 net_n_20 vdd vdd pfet l=0.021u w=0.0710u
M23 net_done net_n_9 vdd vdd pfet l=0.021u w=0.1420u
M24 net_n_6 net_a vdd vdd pfet l=0.021u w=0.0710u
M25 net_n_11 net_a vdd vdd pfet l=0.021u w=0.0710u
M26 net_n_12 net_b net_n_11 vdd pfet l=0.021u w=0.0710u
M27 net_n_13 net_ci net_n_12 vdd pfet l=0.021u w=0.0710u
M28 vdd net_a net_n_13 vdd pfet l=0.021u w=0.0710u
M29 net_n_13 net_b vdd vdd pfet l=0.021u w=0.0710u
M30 net_co net_n_12 vdd vdd pfet l=0.021u w=0.1420u
M31 net_n_14 net_co vdd vdd pfet l=0.021u w=0.0710u
M32 net_n_9 net_cob net_n_14 vdd pfet l=0.021u w=0.0710u
M33 net_n_20 net_b vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_11 vss 0.0457f
Cpex_1 net_n_12 vss 0.2862f
Cpex_2 net_n_13 vss 0.0975f
Cpex_3 net_n_14 vss 0.0443f
Cpex_4 net_n_2 vss 0.0445f
Cpex_5 net_n_20 vss 0.3940f
Cpex_6 net_n_21 vss 0.0428f
Cpex_7 net_n_23 vss 0.1011f
Cpex_8 net_n_3 vss 0.0996f
Cpex_9 net_n_31 vss 0.0456f
Cpex_10 net_n_32 vss 0.2893f
Cpex_11 net_n_33 vss 0.0985f
Cpex_12 net_n_6 vss 0.4469f
Cpex_13 net_n_9 vss 0.3112f
Cpex_14 net_a vss 0.3153f
Cpex_15 net_b vss 0.4308f
Cpex_16 net_ci vss 0.0787f
Cpex_17 net_cib vss 0.0787f
Cpex_18 net_co vss 0.2255f
Cpex_19 net_cob vss 0.3207f
Cpex_20 net_done vss 0.1405f
.ends
