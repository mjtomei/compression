* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL INV_1F_CUST
* Extracted FinFETs: 1 NMOS + 1 PMOS = 2 total (fins={1: 2})
.subckt inv_1f_cust_pex net_a net_y vdd vss
M0 net_y net_a vss vss nfet l=0.021u w=0.0710u
M1 net_y net_a vdd vdd pfet l=0.021u w=0.0710u
Cpex_0 net_a vss 0.0720f
Cpex_1 net_y vss 0.1250f
.ends
