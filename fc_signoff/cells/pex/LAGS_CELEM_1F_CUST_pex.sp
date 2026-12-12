* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL LAGS_CELEM_1F_CUST
* Extracted FinFETs: 6 NMOS + 6 PMOS = 12 total (fins={2: 2, 1: 10})
.subckt lags_celem_1f_cust_pex net_a net_b net_z vdd vss
M0 net_z net_n_6 vss vss nfet l=0.021u w=0.1420u
M1 net_n_2 net_a vss vss nfet l=0.021u w=0.0710u
M2 net_n_6 net_b net_n_2 vss nfet l=0.021u w=0.0710u
M3 net_n_3 net_z net_n_6 vss nfet l=0.021u w=0.0710u
M4 vss net_a net_n_3 vss nfet l=0.021u w=0.0710u
M5 net_n_3 net_b vss vss nfet l=0.021u w=0.0710u
M6 net_z net_n_6 vdd vdd pfet l=0.021u w=0.1420u
M7 net_n_8 net_a vdd vdd pfet l=0.021u w=0.0710u
M8 net_n_6 net_b net_n_8 vdd pfet l=0.021u w=0.0710u
M9 net_n_9 net_z net_n_6 vdd pfet l=0.021u w=0.0710u
M10 vdd net_a net_n_9 vdd pfet l=0.021u w=0.0710u
M11 net_n_9 net_b vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_2 vss 0.0456f
Cpex_1 net_n_3 vss 0.0964f
Cpex_2 net_n_6 vss 0.2941f
Cpex_3 net_n_8 vss 0.0449f
Cpex_4 net_n_9 vss 0.1011f
Cpex_5 net_a vss 0.2260f
Cpex_6 net_b vss 0.2339f
Cpex_7 net_z vss 0.2952f
.ends
