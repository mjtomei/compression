* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL INV_2F_CUST
* Extracted FinFETs: 1 NMOS + 1 PMOS = 2 total (fins={2: 2})
.subckt inv_2f_cust_pex net_a net_y vdd vss
M0 net_y net_a vss vss nfet l=0.021u w=0.1420u
M1 net_y net_a vdd vdd pfet l=0.021u w=0.1420u
Cpex_0 net_a vss 0.0720f
Cpex_1 net_y vss 0.1341f
.ends
