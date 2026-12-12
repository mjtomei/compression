* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL CCA_BIT_RTZ_1F_CUST
* Extracted FinFETs: 19 NMOS + 19 PMOS = 38 total (fins={2: 10, 1: 28})
.subckt cca_bit_rtz_1f_cust_pex net_evalb net_a net_b net_ci net_cib net_co net_cob net_done vdd vss
M0 net_cob net_n_24 vss vss nfet l=0.021u w=0.1420u
M1 vss net_evalb net_cob vss nfet l=0.021u w=0.1420u
M2 net_n_35 net_n_7 vss vss nfet l=0.021u w=0.0710u
M3 net_n_24 net_n_22 net_n_35 vss nfet l=0.021u w=0.0710u
M4 net_n_36 net_cib net_n_24 vss nfet l=0.021u w=0.0710u
M5 vss net_n_7 net_n_36 vss nfet l=0.021u w=0.0710u
M6 net_n_36 net_n_22 vss vss nfet l=0.021u w=0.0710u
M7 net_n_2 net_a vss vss nfet l=0.021u w=0.0710u
M8 net_n_13 net_b net_n_2 vss nfet l=0.021u w=0.0710u
M9 net_n_3 net_ci net_n_13 vss nfet l=0.021u w=0.0710u
M10 vss net_a net_n_3 vss nfet l=0.021u w=0.0710u
M11 net_n_3 net_b vss vss nfet l=0.021u w=0.0710u
M12 net_co net_n_13 vss vss nfet l=0.021u w=0.1420u
M13 vss net_evalb net_co vss nfet l=0.021u w=0.1420u
M14 net_n_5 net_co vss vss nfet l=0.021u w=0.0710u
M15 vss net_cob net_n_5 vss nfet l=0.021u w=0.0710u
M16 net_done net_n_5 vss vss nfet l=0.021u w=0.1420u
M17 net_n_7 net_a vss vss nfet l=0.021u w=0.0710u
M18 net_n_22 net_b vss vss nfet l=0.021u w=0.0710u
M19 net_n_27 net_n_24 vdd vdd pfet l=0.021u w=0.1420u
M20 net_cob net_evalb net_n_27 vdd pfet l=0.021u w=0.1420u
M21 net_n_23 net_n_7 vdd vdd pfet l=0.021u w=0.0710u
M22 net_n_24 net_n_22 net_n_23 vdd pfet l=0.021u w=0.0710u
M23 net_n_26 net_cib net_n_24 vdd pfet l=0.021u w=0.0710u
M24 vdd net_n_7 net_n_26 vdd pfet l=0.021u w=0.0710u
M25 net_n_26 net_n_22 vdd vdd pfet l=0.021u w=0.0710u
M26 net_n_7 net_a vdd vdd pfet l=0.021u w=0.0710u
M27 net_n_12 net_a vdd vdd pfet l=0.021u w=0.0710u
M28 net_n_13 net_b net_n_12 vdd pfet l=0.021u w=0.0710u
M29 net_n_14 net_ci net_n_13 vdd pfet l=0.021u w=0.0710u
M30 vdd net_a net_n_14 vdd pfet l=0.021u w=0.0710u
M31 net_n_14 net_b vdd vdd pfet l=0.021u w=0.0710u
M32 net_n_15 net_n_13 vdd vdd pfet l=0.021u w=0.1420u
M33 net_co net_evalb net_n_15 vdd pfet l=0.021u w=0.1420u
M34 net_done net_n_5 vdd vdd pfet l=0.021u w=0.1420u
M35 net_n_16 net_co vdd vdd pfet l=0.021u w=0.0710u
M36 net_n_5 net_cob net_n_16 vdd pfet l=0.021u w=0.0710u
M37 net_n_22 net_b vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_12 vss 0.0457f
Cpex_1 net_n_13 vss 0.2878f
Cpex_2 net_n_14 vss 0.0975f
Cpex_3 net_n_15 vss 0.0485f
Cpex_4 net_n_16 vss 0.0443f
Cpex_5 net_n_2 vss 0.0445f
Cpex_6 net_n_22 vss 0.3940f
Cpex_7 net_n_23 vss 0.0428f
Cpex_8 net_n_24 vss 0.2883f
Cpex_9 net_n_26 vss 0.1011f
Cpex_10 net_n_27 vss 0.0513f
Cpex_11 net_n_3 vss 0.0996f
Cpex_12 net_n_35 vss 0.0456f
Cpex_13 net_n_36 vss 0.0996f
Cpex_14 net_n_5 vss 0.3112f
Cpex_15 net_n_7 vss 0.4469f
Cpex_16 net_a vss 0.3153f
Cpex_17 net_b vss 0.4308f
Cpex_18 net_ci vss 0.0787f
Cpex_19 net_cib vss 0.0787f
Cpex_20 net_co vss 0.2381f
Cpex_21 net_cob vss 0.3583f
Cpex_22 net_done vss 0.1405f
Cpex_23 net_evalb vss 0.2454f
.ends
