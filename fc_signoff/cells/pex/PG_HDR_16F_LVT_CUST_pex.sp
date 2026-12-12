* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL PG_HDR_16F_LVT_CUST
* Extracted FinFETs: 0 NMOS + 8 PMOS = 8 total (fins={2: 8})
.subckt pg_hdr_16f_lvt_cust_pex net_sleep net_vvdd vdd vss
M0 net_vvdd net_sleep vdd vdd pfet l=0.021u w=0.1420u
M1 vdd net_sleep net_vvdd vdd pfet l=0.021u w=0.1420u
M2 net_vvdd net_sleep vdd vdd pfet l=0.021u w=0.1420u
M3 vdd net_sleep net_vvdd vdd pfet l=0.021u w=0.1420u
M4 net_vvdd net_sleep vdd vdd pfet l=0.021u w=0.1420u
M5 vdd net_sleep net_vvdd vdd pfet l=0.021u w=0.1420u
M6 net_vvdd net_sleep vdd vdd pfet l=0.021u w=0.1420u
M7 vdd net_sleep net_vvdd vdd pfet l=0.021u w=0.1420u
Cpex_0 net_sleep vss 0.4077f
Cpex_1 net_vvdd vss 0.2309f
.ends
