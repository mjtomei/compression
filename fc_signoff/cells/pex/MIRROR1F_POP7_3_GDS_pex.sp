* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL MIRROR1F_POP7_3_GDS
* Extracted FinFETs: 50 NMOS + 50 PMOS = 100 total (fins={1: 50, 2: 50})
.subckt mirror1f_pop7_3_gds_pex net_x0 net_x1 net_x2 net_x3 net_x4 net_x5 net_x6 net_c0 net_c1 net_c2 vdd vss
M0 vss net_x1 net_n_2 vss nfet l=0.021u w=0.0710u
M1 net_n_2 net_x0 vss vss nfet l=0.021u w=0.0710u
M2 net_n_16 net_x2 net_n_2 vss nfet l=0.021u w=0.0710u
M3 net_n_3 net_x1 net_n_16 vss nfet l=0.021u w=0.0710u
M4 vss net_x0 net_n_3 vss nfet l=0.021u w=0.0710u
M5 net_n_4 net_x0 vss vss nfet l=0.021u w=0.0710u
M6 vss net_x1 net_n_4 vss nfet l=0.021u w=0.0710u
M7 net_n_4 net_x2 vss vss nfet l=0.021u w=0.0710u
M8 net_n_53 net_n_16 net_n_4 vss nfet l=0.021u w=0.0710u
M9 net_n_5 net_x2 net_n_53 vss nfet l=0.021u w=0.0710u
M10 net_n_6 net_x1 net_n_5 vss nfet l=0.021u w=0.0710u
M11 vss net_x0 net_n_6 vss nfet l=0.021u w=0.0710u
M12 net_n_7 net_x6 vss vss nfet l=0.021u w=0.0710u
M13 vss net_x4 net_n_8 vss nfet l=0.021u w=0.0710u
M14 net_n_8 net_x3 vss vss nfet l=0.021u w=0.0710u
M15 net_n_9 net_x5 net_n_8 vss nfet l=0.021u w=0.0710u
M16 net_n_10 net_x4 net_n_9 vss nfet l=0.021u w=0.0710u
M17 vss net_x3 net_n_10 vss nfet l=0.021u w=0.0710u
M18 net_n_11 net_x3 vss vss nfet l=0.021u w=0.0710u
M19 vss net_x4 net_n_11 vss nfet l=0.021u w=0.0710u
M20 net_n_11 net_x5 vss vss nfet l=0.021u w=0.0710u
M21 net_n_19 net_n_9 net_n_11 vss nfet l=0.021u w=0.0710u
M22 net_n_12 net_x5 net_n_19 vss nfet l=0.021u w=0.0710u
M23 net_n_13 net_x4 net_n_12 vss nfet l=0.021u w=0.0710u
M24 vss net_x3 net_n_13 vss nfet l=0.021u w=0.0710u
M25 vss net_n_19 net_n_65 vss nfet l=0.021u w=0.1420u
M26 net_n_65 net_n_53 vss vss nfet l=0.021u w=0.1420u
M27 net_n_36 net_n_7 net_n_65 vss nfet l=0.021u w=0.1420u
M28 net_n_55 net_n_19 net_n_36 vss nfet l=0.021u w=0.1420u
M29 vss net_n_53 net_n_55 vss nfet l=0.021u w=0.1420u
M30 net_n_56 net_n_53 vss vss nfet l=0.021u w=0.1420u
M31 vss net_n_19 net_n_56 vss nfet l=0.021u w=0.1420u
M32 net_n_56 net_n_7 vss vss nfet l=0.021u w=0.1420u
M33 net_c0 net_n_36 net_n_56 vss nfet l=0.021u w=0.1420u
M34 net_n_57 net_n_7 net_c0 vss nfet l=0.021u w=0.1420u
M35 net_n_58 net_n_19 net_n_57 vss nfet l=0.021u w=0.1420u
M36 vss net_n_53 net_n_58 vss nfet l=0.021u w=0.1420u
M37 net_n_42 net_n_36 vss vss nfet l=0.021u w=0.1420u
M38 vss net_n_9 net_n_59 vss nfet l=0.021u w=0.1420u
M39 net_n_59 net_n_16 vss vss nfet l=0.021u w=0.1420u
M40 net_c2 net_n_42 net_n_59 vss nfet l=0.021u w=0.1420u
M41 net_n_60 net_n_9 net_c2 vss nfet l=0.021u w=0.1420u
M42 vss net_n_16 net_n_60 vss nfet l=0.021u w=0.1420u
M43 net_n_61 net_n_16 vss vss nfet l=0.021u w=0.1420u
M44 vss net_n_9 net_n_61 vss nfet l=0.021u w=0.1420u
M45 net_n_61 net_n_42 vss vss nfet l=0.021u w=0.1420u
M46 net_c1 net_c2 net_n_61 vss nfet l=0.021u w=0.1420u
M47 net_n_62 net_n_42 net_c1 vss nfet l=0.021u w=0.1420u
M48 net_n_63 net_n_9 net_n_62 vss nfet l=0.021u w=0.1420u
M49 vss net_n_16 net_n_63 vss nfet l=0.021u w=0.1420u
M50 vdd net_x1 net_n_23 vdd pfet l=0.021u w=0.0710u
M51 net_n_23 net_x0 vdd vdd pfet l=0.021u w=0.0710u
M52 net_n_16 net_x2 net_n_23 vdd pfet l=0.021u w=0.0710u
M53 net_n_24 net_x1 net_n_16 vdd pfet l=0.021u w=0.0710u
M54 vdd net_x0 net_n_24 vdd pfet l=0.021u w=0.0710u
M55 net_n_25 net_x0 vdd vdd pfet l=0.021u w=0.0710u
M56 vdd net_x1 net_n_25 vdd pfet l=0.021u w=0.0710u
M57 net_n_25 net_x2 vdd vdd pfet l=0.021u w=0.0710u
M58 net_n_53 net_n_16 net_n_25 vdd pfet l=0.021u w=0.0710u
M59 net_n_26 net_x2 net_n_53 vdd pfet l=0.021u w=0.0710u
M60 net_n_27 net_x1 net_n_26 vdd pfet l=0.021u w=0.0710u
M61 vdd net_x0 net_n_27 vdd pfet l=0.021u w=0.0710u
M62 net_n_7 net_x6 vdd vdd pfet l=0.021u w=0.0710u
M63 vdd net_x4 net_n_28 vdd pfet l=0.021u w=0.0710u
M64 net_n_28 net_x3 vdd vdd pfet l=0.021u w=0.0710u
M65 net_n_9 net_x5 net_n_28 vdd pfet l=0.021u w=0.0710u
M66 net_n_29 net_x4 net_n_9 vdd pfet l=0.021u w=0.0710u
M67 vdd net_x3 net_n_29 vdd pfet l=0.021u w=0.0710u
M68 net_n_30 net_x3 vdd vdd pfet l=0.021u w=0.0710u
M69 vdd net_x4 net_n_30 vdd pfet l=0.021u w=0.0710u
M70 net_n_30 net_x5 vdd vdd pfet l=0.021u w=0.0710u
M71 net_n_19 net_n_9 net_n_30 vdd pfet l=0.021u w=0.0710u
M72 net_n_31 net_x5 net_n_19 vdd pfet l=0.021u w=0.0710u
M73 net_n_32 net_x4 net_n_31 vdd pfet l=0.021u w=0.0710u
M74 vdd net_x3 net_n_32 vdd pfet l=0.021u w=0.0710u
M75 vdd net_n_19 net_n_35 vdd pfet l=0.021u w=0.1420u
M76 net_n_35 net_n_53 vdd vdd pfet l=0.021u w=0.1420u
M77 net_n_36 net_n_7 net_n_35 vdd pfet l=0.021u w=0.1420u
M78 net_n_37 net_n_19 net_n_36 vdd pfet l=0.021u w=0.1420u
M79 vdd net_n_53 net_n_37 vdd pfet l=0.021u w=0.1420u
M80 net_n_38 net_n_53 vdd vdd pfet l=0.021u w=0.1420u
M81 vdd net_n_19 net_n_38 vdd pfet l=0.021u w=0.1420u
M82 net_n_38 net_n_7 vdd vdd pfet l=0.021u w=0.1420u
M83 net_c0 net_n_36 net_n_38 vdd pfet l=0.021u w=0.1420u
M84 net_n_40 net_n_7 net_c0 vdd pfet l=0.021u w=0.1420u
M85 net_n_41 net_n_19 net_n_40 vdd pfet l=0.021u w=0.1420u
M86 vdd net_n_53 net_n_41 vdd pfet l=0.021u w=0.1420u
M87 net_n_42 net_n_36 vdd vdd pfet l=0.021u w=0.1420u
M88 vdd net_n_9 net_n_43 vdd pfet l=0.021u w=0.1420u
M89 net_n_43 net_n_16 vdd vdd pfet l=0.021u w=0.1420u
M90 net_c2 net_n_42 net_n_43 vdd pfet l=0.021u w=0.1420u
M91 net_n_45 net_n_9 net_c2 vdd pfet l=0.021u w=0.1420u
M92 vdd net_n_16 net_n_45 vdd pfet l=0.021u w=0.1420u
M93 net_n_46 net_n_16 vdd vdd pfet l=0.021u w=0.1420u
M94 vdd net_n_9 net_n_46 vdd pfet l=0.021u w=0.1420u
M95 net_n_46 net_n_42 vdd vdd pfet l=0.021u w=0.1420u
M96 net_c1 net_c2 net_n_46 vdd pfet l=0.021u w=0.1420u
M97 net_n_48 net_n_42 net_c1 vdd pfet l=0.021u w=0.1420u
M98 net_n_49 net_n_9 net_n_48 vdd pfet l=0.021u w=0.1420u
M99 vdd net_n_16 net_n_49 vdd pfet l=0.021u w=0.1420u
Cpex_0 net_n_10 vss 0.0456f
Cpex_1 net_n_11 vss 0.1011f
Cpex_2 net_n_12 vss 0.0434f
Cpex_3 net_n_13 vss 0.0427f
Cpex_4 net_n_16 vss 0.9515f
Cpex_5 net_n_19 vss 0.8130f
Cpex_6 net_n_2 vss 0.0931f
Cpex_7 net_n_23 vss 0.0950f
Cpex_8 net_n_24 vss 0.0457f
Cpex_9 net_n_25 vss 0.1011f
Cpex_10 net_n_26 vss 0.0441f
Cpex_11 net_n_27 vss 0.0457f
Cpex_12 net_n_28 vss 0.0964f
Cpex_13 net_n_29 vss 0.0457f
Cpex_14 net_n_3 vss 0.0456f
Cpex_15 net_n_30 vss 0.1011f
Cpex_16 net_n_31 vss 0.0441f
Cpex_17 net_n_32 vss 0.0457f
Cpex_18 net_n_35 vss 0.1052f
Cpex_19 net_n_36 vss 0.4485f
Cpex_20 net_n_37 vss 0.0514f
Cpex_21 net_n_38 vss 0.1124f
Cpex_22 net_n_4 vss 0.1011f
Cpex_23 net_n_40 vss 0.0498f
Cpex_24 net_n_41 vss 0.0513f
Cpex_25 net_n_42 vss 0.5421f
Cpex_26 net_n_43 vss 0.1088f
Cpex_27 net_n_45 vss 0.0513f
Cpex_28 net_n_46 vss 0.1124f
Cpex_29 net_n_48 vss 0.0498f
Cpex_30 net_n_49 vss 0.0513f
Cpex_31 net_n_5 vss 0.0434f
Cpex_32 net_n_53 vss 0.6849f
Cpex_33 net_n_55 vss 0.0513f
Cpex_34 net_n_56 vss 0.1124f
Cpex_35 net_n_57 vss 0.0498f
Cpex_36 net_n_58 vss 0.0513f
Cpex_37 net_n_59 vss 0.1109f
Cpex_38 net_n_6 vss 0.0427f
Cpex_39 net_n_60 vss 0.0513f
Cpex_40 net_n_61 vss 0.1124f
Cpex_41 net_n_62 vss 0.0498f
Cpex_42 net_n_63 vss 0.0502f
Cpex_43 net_n_65 vss 0.1011f
Cpex_44 net_n_7 vss 0.6402f
Cpex_45 net_n_8 vss 0.0945f
Cpex_46 net_n_9 vss 0.8458f
Cpex_47 net_c0 vss 0.1431f
Cpex_48 net_c1 vss 0.1791f
Cpex_49 net_c2 vss 0.3195f
Cpex_50 net_x0 vss 0.4575f
Cpex_51 net_x1 vss 0.4856f
Cpex_52 net_x2 vss 0.3756f
Cpex_53 net_x3 vss 0.4492f
Cpex_54 net_x4 vss 0.5085f
Cpex_55 net_x5 vss 0.3756f
Cpex_56 net_x6 vss 0.0738f
.ends
