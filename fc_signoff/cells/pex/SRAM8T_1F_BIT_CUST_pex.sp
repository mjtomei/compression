* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL SRAM8T_1F_BIT_CUST
* Extracted FinFETs: 6 NMOS + 2 PMOS = 8 total (fins={2: 4, 1: 4})
.subckt sram8t_1f_bit_cust_pex net_wwl net_bl net_blb net_rwl net_rbl vdd vss
M0 net_n_5 net_qb vss vss nfet l=0.021u w=0.1420u
M1 net_rbl net_rwl net_n_5 vss nfet l=0.021u w=0.1420u
M2 net_qb net_wwl net_blb vss nfet l=0.021u w=0.1420u
M3 vss net_q net_qb vss nfet l=0.021u w=0.0710u
M4 net_q net_qb vss vss nfet l=0.021u w=0.0710u
M5 net_q net_wwl net_bl vss nfet l=0.021u w=0.1420u
M6 vdd net_q net_qb vdd pfet l=0.021u w=0.0710u
M7 net_q net_qb vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_bl vss 0.1089f
Cpex_1 net_blb vss 0.1100f
Cpex_2 net_q vss 0.3603f
Cpex_3 net_qb vss 0.4763f
Cpex_4 net_rbl vss 0.1049f
Cpex_5 net_rwl vss 0.1445f
Cpex_6 net_wwl vss 0.1869f
.ends
