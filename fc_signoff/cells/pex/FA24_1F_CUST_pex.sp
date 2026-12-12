* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL FA24_1F_CUST
* Extracted FinFETs: 12 NMOS + 12 PMOS = 24 total (fins={1: 24})
.subckt fa24_1f_cust_pex net_a net_b net_ci net_sn net_con vdd vss
M0 vss net_b net_n_2 vss nfet l=0.021u w=0.0710u
M1 net_n_2 net_a vss vss nfet l=0.021u w=0.0710u
M2 net_con net_ci net_n_2 vss nfet l=0.021u w=0.0710u
M3 net_n_4 net_b net_con vss nfet l=0.021u w=0.0710u
M4 vss net_a net_n_4 vss nfet l=0.021u w=0.0710u
M5 net_n_5 net_a vss vss nfet l=0.021u w=0.0710u
M6 vss net_b net_n_5 vss nfet l=0.021u w=0.0710u
M7 net_n_5 net_ci vss vss nfet l=0.021u w=0.0710u
M8 net_sn net_con net_n_5 vss nfet l=0.021u w=0.0710u
M9 net_n_6 net_ci net_sn vss nfet l=0.021u w=0.0710u
M10 net_n_7 net_b net_n_6 vss nfet l=0.021u w=0.0710u
M11 vss net_a net_n_7 vss nfet l=0.021u w=0.0710u
M12 vdd net_b net_n_12 vdd pfet l=0.021u w=0.0710u
M13 net_n_12 net_a vdd vdd pfet l=0.021u w=0.0710u
M14 net_con net_ci net_n_12 vdd pfet l=0.021u w=0.0710u
M15 net_n_13 net_b net_con vdd pfet l=0.021u w=0.0710u
M16 vdd net_a net_n_13 vdd pfet l=0.021u w=0.0710u
M17 net_n_14 net_a vdd vdd pfet l=0.021u w=0.0710u
M18 vdd net_b net_n_14 vdd pfet l=0.021u w=0.0710u
M19 net_n_14 net_ci vdd vdd pfet l=0.021u w=0.0710u
M20 net_sn net_con net_n_14 vdd pfet l=0.021u w=0.0710u
M21 net_n_15 net_ci net_sn vdd pfet l=0.021u w=0.0710u
M22 net_n_16 net_b net_n_15 vdd pfet l=0.021u w=0.0710u
M23 vdd net_a net_n_16 vdd pfet l=0.021u w=0.0710u
Cpex_0 net_n_12 vss 0.0949f
Cpex_1 net_n_13 vss 0.0456f
Cpex_2 net_n_14 vss 0.1011f
Cpex_3 net_n_15 vss 0.0441f
Cpex_4 net_n_16 vss 0.0456f
Cpex_5 net_n_2 vss 0.0931f
Cpex_6 net_n_4 vss 0.0456f
Cpex_7 net_n_5 vss 0.1011f
Cpex_8 net_n_6 vss 0.0434f
Cpex_9 net_n_7 vss 0.0427f
Cpex_10 net_a vss 0.4522f
Cpex_11 net_b vss 0.4671f
Cpex_12 net_ci vss 0.3801f
Cpex_13 net_con vss 0.3078f
Cpex_14 net_sn vss 0.1681f
.ends
