* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL B4_PPGEN_16T_CUST
* Extracted FinFETs: 8 NMOS + 8 PMOS = 16 total (fins={2: 2, 1: 14})
.subckt b4_ppgen_16t_cust_pex net_xi net_xm1 net_one net_two net_neg net_negb net_pp vdd vss
M0 net_pp net_n_8 vss vss nfet l=0.021u w=0.1420u
M1 net_n_7 net_n_9 vss vss nfet l=0.021u w=0.0710u
M2 net_n_8 net_neg net_n_7 vss nfet l=0.021u w=0.0710u
M3 net_n_9 net_negb net_n_8 vss nfet l=0.021u w=0.0710u
M4 net_n_3 net_xi vss vss nfet l=0.021u w=0.0710u
M5 net_n_9 net_one net_n_3 vss nfet l=0.021u w=0.0710u
M6 net_n_5 net_two net_n_9 vss nfet l=0.021u w=0.0710u
M7 vss net_xm1 net_n_5 vss nfet l=0.021u w=0.0710u
M8 net_n_7 net_n_9 vdd vdd pfet l=0.021u w=0.0710u
M9 net_n_8 net_negb net_n_7 vdd pfet l=0.021u w=0.0710u
M10 net_n_9 net_neg net_n_8 vdd pfet l=0.021u w=0.0710u
M11 vdd net_xi net_n_13 vdd pfet l=0.021u w=0.0710u
M12 net_n_13 net_one vdd vdd pfet l=0.021u w=0.0710u
M13 net_n_9 net_two net_n_13 vdd pfet l=0.021u w=0.0710u
M14 net_n_13 net_xm1 net_n_9 vdd pfet l=0.021u w=0.0710u
M15 net_pp net_n_8 vdd vdd pfet l=0.021u w=0.1420u
Cpex_0 net_n_13 vss 0.2231f
Cpex_1 net_n_3 vss 0.0456f
Cpex_2 net_n_5 vss 0.0456f
Cpex_3 net_n_7 vss 0.1457f
Cpex_4 net_n_8 vss 0.2438f
Cpex_5 net_n_9 vss 0.4604f
Cpex_6 net_neg vss 0.2297f
Cpex_7 net_negb vss 0.2206f
Cpex_8 net_one vss 0.1006f
Cpex_9 net_pp vss 0.1405f
Cpex_10 net_two vss 0.1027f
Cpex_11 net_xi vss 0.0751f
Cpex_12 net_xm1 vss 0.0781f
.ends
