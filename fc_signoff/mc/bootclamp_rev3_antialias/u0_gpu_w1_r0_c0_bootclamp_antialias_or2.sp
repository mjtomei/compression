* Rev-3 S9 Hardened BootClamp Row + OR2x2_ASAP7_75t_SL Anti-Aliasing BSIM4 Netlist (0.50V)
* Hardened BSIM4 FT_BootClamp (0.50V, 55C, T=1.050n, gb=80ps, droop=5mV, stuckfix=True)
.temp 55.0
.options method=gear maxord=2 reltol=1e-3 abstol=1e-12 vntol=1e-5 gmin=1e-12 cshunt=5e-17 trtol=5
.model nfet nmos (level=54 version=4.8.2 vth0=0.09840 k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.1067)
.model pfet pmos (level=54 version=4.8.2 vth0=-0.10840 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.1067)
Vdd vdd 0 PWL(0 0.5000 8.1375n 0.5000 8.1775n 0.4950)
Vss vss 0 DC 0
Vhi hi 0 PWL(0 0.5000 8.1375n 0.5000 8.1775n 0.4950)
Vlo lo 0 DC 0
Vclk clk 0 PWL(0 0.0000 0.5250n 0.0000 0.5400n 0.5000 0.8610n 0.5000 0.8760n 0.0000 1.0500n 0.0000 1.0650n 0.5000 1.3860n 0.5000 1.4010n 0.0000 3.1500n 0.0000 3.1650n 0.5000 3.4860n 0.5000 3.5010n 0.0000 5.2500n 0.0000 5.2650n 0.5000 5.5860n 0.5000 5.6010n 0.0000 6.2200n 0.0000 6.2350n 0.5000 6.5560n 0.5000 6.5710n 0.0000 7.3500n 0.0000 7.3650n 0.5000 7.6860n 0.5000 7.7010n 0.0000 8.4000n 0.0000 8.4150n 0.5000 8.7360n 0.5000 8.7510n 0.0000 9.4500n 0.0000 9.4650n 0.5000 9.7860n 0.5000 9.8010n 0.0000)
Vclk_ref clk_ref 0 PWL(0 0.0000 0.5250n 0.0000 0.5400n 0.5000 0.8610n 0.5000 0.8760n 0.0000 3.0975n 0.0000 3.1125n 0.5000 3.4335n 0.5000 3.4485n 0.0000)
Vrst_n rst_n 0 PWL(0 0.0000 0.7875n 0.0000 0.8025n 0.5000)
Vdin d_in 0 PWL(0 0.0000 0.8400n 0.0000 0.8550n 0.5000 2.9400n 0.5000 2.9550n 0.0000 5.0400n 0.0000 5.0550n 0.5000 7.1400n 0.5000 7.1550n 0.0000 8.1900n 0.0000 8.2050n 0.5000 9.2400n 0.5000 9.2550n 0.0000)
Vbist_en bist_cmp_en 0 PWL(0 0.0000 6.3775n 0.0000 6.3925n 0.5000 7.6650n 0.5000 7.6800n 0.0000)
m0 u_c3_net_n_33 u_c3_net_n_11 lo vss nfet l=0.021u w=0.0710u delvto=0
m1 u_c3_net_n_48 clk u_c3_net_n_33 vss nfet l=0.021u w=0.0710u delvto=0
m2 vss u_c3_net_n_35 u_c3_net_n_48 vss nfet l=0.021u w=0.0710u delvto=0
m3 u_c3_net_n_35 u_c3_net_n_33 vss vss nfet l=0.021u w=0.0710u delvto=0
m4 u_c3_net_n_36 clk u_c3_net_n_35 vss nfet l=0.021u w=0.0710u delvto=0
m5 u_c3_net_n_49 u_c3_net_n_11 u_c3_net_n_36 vss nfet l=0.021u w=0.0710u delvto=0
m6 vss u_c3_q3 u_c3_net_n_49 vss nfet l=0.021u w=0.0710u delvto=0
m7 u_c3_q3 u_c3_net_n_36 vss vss nfet l=0.021u w=0.0710u delvto=0
m8 u_c3_net_n_7 u_c3_net_n_11 lo vss nfet l=0.021u w=0.0710u delvto=0
m9 u_c3_net_n_8 clk u_c3_net_n_7 vss nfet l=0.021u w=0.0710u delvto=0
m10 vss u_c3_net_n_9 u_c3_net_n_8 vss nfet l=0.021u w=0.0710u delvto=0
m11 u_c3_net_n_9 u_c3_net_n_7 vss vss nfet l=0.021u w=0.0710u delvto=0
m12 u_c3_net_n_16 clk u_c3_net_n_9 vss nfet l=0.021u w=0.0710u delvto=0
m13 u_c3_net_n_10 u_c3_net_n_11 u_c3_net_n_16 vss nfet l=0.021u w=0.0710u delvto=0
m14 vss u_c3_q1 u_c3_net_n_10 vss nfet l=0.021u w=0.0710u delvto=0
m15 u_c3_q1 u_c3_net_n_16 vss vss nfet l=0.021u w=0.0710u delvto=0
m16 u_c3_net_n_12 u_c3_net_n_11 d_in vss nfet l=0.021u w=0.0710u delvto=0
m17 u_c3_net_n_3 clk u_c3_net_n_12 vss nfet l=0.021u w=0.0710u delvto=0
m18 vss u_c3_net_n_4 u_c3_net_n_3 vss nfet l=0.021u w=0.0710u delvto=0
m19 u_c3_net_n_4 u_c3_net_n_12 vss vss nfet l=0.021u w=0.0710u delvto=0
m20 u_c3_net_n_5 clk u_c3_net_n_4 vss nfet l=0.021u w=0.0710u delvto=0
m21 u_c3_net_n_6 u_c3_net_n_11 u_c3_net_n_5 vss nfet l=0.021u w=0.0710u delvto=0
m22 vss n_c3 u_c3_net_n_6 vss nfet l=0.021u w=0.0710u delvto=0
m23 n_c3 u_c3_net_n_5 vss vss nfet l=0.021u w=0.0710u delvto=0
m24 u_c3_net_n_26 u_c3_net_n_11 lo vss nfet l=0.021u w=0.0710u delvto=0
m25 u_c3_net_n_46 clk u_c3_net_n_26 vss nfet l=0.021u w=0.0710u delvto=0
m26 vss u_c3_net_n_28 u_c3_net_n_46 vss nfet l=0.021u w=0.0710u delvto=0
m27 u_c3_net_n_28 u_c3_net_n_26 vss vss nfet l=0.021u w=0.0710u delvto=0
m28 u_c3_net_n_29 clk u_c3_net_n_28 vss nfet l=0.021u w=0.0710u delvto=0
m29 u_c3_net_n_47 u_c3_net_n_11 u_c3_net_n_29 vss nfet l=0.021u w=0.0710u delvto=0
m30 vss u_c3_q2 u_c3_net_n_47 vss nfet l=0.021u w=0.0710u delvto=0
m31 u_c3_q2 u_c3_net_n_29 vss vss nfet l=0.021u w=0.0710u delvto=0
m32 u_c3_net_n_11 clk vss vss nfet l=0.021u w=0.1420u delvto=0
m33 u_c3_net_n_7 clk lo vdd pfet l=0.021u w=0.0710u delvto=0
m34 u_c3_net_n_20 u_c3_net_n_11 u_c3_net_n_7 vdd pfet l=0.021u w=0.0710u delvto=0
m35 vdd u_c3_net_n_9 u_c3_net_n_20 vdd pfet l=0.021u w=0.0710u delvto=0
m36 u_c3_net_n_9 u_c3_net_n_7 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m37 u_c3_net_n_16 u_c3_net_n_11 u_c3_net_n_9 vdd pfet l=0.021u w=0.0710u delvto=0
m38 u_c3_net_n_21 clk u_c3_net_n_16 vdd pfet l=0.021u w=0.0710u delvto=0
m39 vdd u_c3_q1 u_c3_net_n_21 vdd pfet l=0.021u w=0.0710u delvto=0
m40 u_c3_q1 u_c3_net_n_16 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m41 u_c3_net_n_12 clk d_in vdd pfet l=0.021u w=0.0710u delvto=0
m42 u_c3_net_n_18 u_c3_net_n_11 u_c3_net_n_12 vdd pfet l=0.021u w=0.0710u delvto=0
m43 vdd u_c3_net_n_4 u_c3_net_n_18 vdd pfet l=0.021u w=0.0710u delvto=0
m44 u_c3_net_n_4 u_c3_net_n_12 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m45 u_c3_net_n_5 u_c3_net_n_11 u_c3_net_n_4 vdd pfet l=0.021u w=0.0710u delvto=0
m46 u_c3_net_n_19 clk u_c3_net_n_5 vdd pfet l=0.021u w=0.0710u delvto=0
m47 vdd n_c3 u_c3_net_n_19 vdd pfet l=0.021u w=0.0710u delvto=0
m48 n_c3 u_c3_net_n_5 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m49 u_c3_net_n_33 clk lo vdd pfet l=0.021u w=0.0710u delvto=0
m50 u_c3_net_n_34 u_c3_net_n_11 u_c3_net_n_33 vdd pfet l=0.021u w=0.0710u delvto=0
m51 vdd u_c3_net_n_35 u_c3_net_n_34 vdd pfet l=0.021u w=0.0710u delvto=0
m52 u_c3_net_n_35 u_c3_net_n_33 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m53 u_c3_net_n_36 u_c3_net_n_11 u_c3_net_n_35 vdd pfet l=0.021u w=0.0710u delvto=0
m54 u_c3_net_n_37 clk u_c3_net_n_36 vdd pfet l=0.021u w=0.0710u delvto=0
m55 vdd u_c3_q3 u_c3_net_n_37 vdd pfet l=0.021u w=0.0710u delvto=0
m56 u_c3_q3 u_c3_net_n_36 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m57 u_c3_net_n_26 clk lo vdd pfet l=0.021u w=0.0710u delvto=0
m58 u_c3_net_n_27 u_c3_net_n_11 u_c3_net_n_26 vdd pfet l=0.021u w=0.0710u delvto=0
m59 vdd u_c3_net_n_28 u_c3_net_n_27 vdd pfet l=0.021u w=0.0710u delvto=0
m60 u_c3_net_n_28 u_c3_net_n_26 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m61 u_c3_net_n_29 u_c3_net_n_11 u_c3_net_n_28 vdd pfet l=0.021u w=0.0710u delvto=0
m62 u_c3_net_n_30 clk u_c3_net_n_29 vdd pfet l=0.021u w=0.0710u delvto=0
m63 vdd u_c3_q2 u_c3_net_n_30 vdd pfet l=0.021u w=0.0710u delvto=0
m64 u_c3_q2 u_c3_net_n_29 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m65 u_c3_net_n_11 clk vdd vdd pfet l=0.021u w=0.1420u delvto=0
c_u_c3_0 u_c3_net_n_10 vss 0.0456f
c_u_c3_1 u_c3_net_n_11 vss 1.8404f
c_u_c3_2 u_c3_net_n_12 vss 0.2753f
c_u_c3_3 u_c3_net_n_16 vss 0.2729f
c_u_c3_4 u_c3_net_n_18 vss 0.0457f
c_u_c3_5 u_c3_net_n_19 vss 0.0457f
c_u_c3_6 u_c3_net_n_20 vss 0.0457f
c_u_c3_7 u_c3_net_n_21 vss 0.0457f
c_u_c3_8 u_c3_net_n_26 vss 0.2737f
c_u_c3_9 u_c3_net_n_27 vss 0.0457f
c_u_c3_10 u_c3_net_n_28 vss 0.2418f
c_u_c3_11 u_c3_net_n_29 vss 0.2815f
c_u_c3_12 u_c3_net_n_3 vss 0.0456f
c_u_c3_13 u_c3_net_n_30 vss 0.0457f
c_u_c3_14 u_c3_net_n_33 vss 0.2737f
c_u_c3_15 u_c3_net_n_34 vss 0.0457f
c_u_c3_16 u_c3_net_n_35 vss 0.2418f
c_u_c3_17 u_c3_net_n_36 vss 0.2729f
c_u_c3_18 u_c3_net_n_37 vss 0.0457f
c_u_c3_19 u_c3_net_n_4 vss 0.2418f
c_u_c3_20 u_c3_net_n_46 vss 0.0456f
c_u_c3_21 u_c3_net_n_47 vss 0.0456f
c_u_c3_22 u_c3_net_n_48 vss 0.0456f
c_u_c3_23 u_c3_net_n_49 vss 0.0456f
c_u_c3_24 u_c3_net_n_5 vss 0.2798f
c_u_c3_25 u_c3_net_n_6 vss 0.0456f
c_u_c3_26 u_c3_net_n_7 vss 0.2753f
c_u_c3_27 u_c3_net_n_8 vss 0.0456f
c_u_c3_28 u_c3_net_n_9 vss 0.2418f
c_u_c3_29 clk vss 1.8539f
c_u_c3_30 d_in vss 0.1508f
c_u_c3_31 lo vss 0.1554f
c_u_c3_32 lo vss 0.1348f
c_u_c3_33 lo vss 0.1575f
c_u_c3_34 n_c3 vss 0.2411f
c_u_c3_35 u_c3_q1 vss 0.2336f
c_u_c3_36 u_c3_q2 vss 0.2411f
c_u_c3_37 u_c3_q3 vss 0.2336f
Cc3q1 u_c3_q1 vss 0.5f
Cc3q2 u_c3_q2 vss 0.5f
Cc3q3 u_c3_q3 vss 0.5f
Cw0a n_c3 vss 0.2180f
Rw0 n_c3 n_c3w 122.20
Cw0b n_c3w vss 0.2180f
m66 vss n_c3w u_fa0_net_n_2 vss nfet l=0.021u w=0.1420u delvto=0
m67 u_fa0_net_n_2 hi vss vss nfet l=0.021u w=0.1420u delvto=0
m68 u_fa0_uc lo u_fa0_net_n_2 vss nfet l=0.021u w=0.1420u delvto=0
m69 u_fa0_net_n_4 n_c3w u_fa0_uc vss nfet l=0.021u w=0.1420u delvto=0
m70 vss hi u_fa0_net_n_4 vss nfet l=0.021u w=0.1420u delvto=0
m71 u_fa0_net_n_5 hi vss vss nfet l=0.021u w=0.1420u delvto=0
m72 vss n_c3w u_fa0_net_n_5 vss nfet l=0.021u w=0.1420u delvto=0
m73 u_fa0_net_n_5 lo vss vss nfet l=0.021u w=0.1420u delvto=0
m74 n_fa0_y u_fa0_uc u_fa0_net_n_5 vss nfet l=0.021u w=0.1420u delvto=0
m75 u_fa0_net_n_6 lo n_fa0_y vss nfet l=0.021u w=0.1420u delvto=0
m76 u_fa0_net_n_7 n_c3w u_fa0_net_n_6 vss nfet l=0.021u w=0.1420u delvto=0
m77 vss hi u_fa0_net_n_7 vss nfet l=0.021u w=0.1420u delvto=0
m78 vdd n_c3w u_fa0_net_n_12 vdd pfet l=0.021u w=0.1420u delvto=0
m79 u_fa0_net_n_12 hi vdd vdd pfet l=0.021u w=0.1420u delvto=0
m80 u_fa0_uc lo u_fa0_net_n_12 vdd pfet l=0.021u w=0.1420u delvto=0
m81 u_fa0_net_n_13 n_c3w u_fa0_uc vdd pfet l=0.021u w=0.1420u delvto=0
m82 vdd hi u_fa0_net_n_13 vdd pfet l=0.021u w=0.1420u delvto=0
m83 u_fa0_net_n_14 hi vdd vdd pfet l=0.021u w=0.1420u delvto=0
m84 vdd n_c3w u_fa0_net_n_14 vdd pfet l=0.021u w=0.1420u delvto=0
m85 u_fa0_net_n_14 lo vdd vdd pfet l=0.021u w=0.1420u delvto=0
m86 n_fa0_y u_fa0_uc u_fa0_net_n_14 vdd pfet l=0.021u w=0.1420u delvto=0
m87 u_fa0_net_n_15 lo n_fa0_y vdd pfet l=0.021u w=0.1420u delvto=0
m88 u_fa0_net_n_16 n_c3w u_fa0_net_n_15 vdd pfet l=0.021u w=0.1420u delvto=0
m89 vdd hi u_fa0_net_n_16 vdd pfet l=0.021u w=0.1420u delvto=0
c_u_fa0_0 u_fa0_net_n_12 vss 0.1051f
c_u_fa0_1 u_fa0_net_n_13 vss 0.0513f
c_u_fa0_2 u_fa0_net_n_14 vss 0.1124f
c_u_fa0_3 u_fa0_net_n_15 vss 0.0498f
c_u_fa0_4 u_fa0_net_n_16 vss 0.0513f
c_u_fa0_5 u_fa0_net_n_2 vss 0.1033f
c_u_fa0_6 u_fa0_net_n_4 vss 0.0513f
c_u_fa0_7 u_fa0_net_n_5 vss 0.1124f
c_u_fa0_8 u_fa0_net_n_6 vss 0.0491f
c_u_fa0_9 u_fa0_net_n_7 vss 0.0484f
c_u_fa0_10 hi vss 0.4522f
c_u_fa0_11 n_c3w vss 0.4671f
c_u_fa0_12 lo vss 0.3801f
c_u_fa0_13 u_fa0_uc vss 0.3192f
c_u_fa0_14 n_fa0_y vss 0.1794f
Cfa0u u_fa0_uc vss 0.6f
Cwfa0a n_fa0_y vss 2.1851f
Rwfa0 n_fa0_y n_fa0_w 865.25
Cwfa0b n_fa0_w vss 2.1851f
m90 vss n_fa0_w u_fa1_net_n_2 vss nfet l=0.021u w=0.1420u delvto=0
m91 u_fa1_net_n_2 hi vss vss nfet l=0.021u w=0.1420u delvto=0
m92 u_fa1_uc lo u_fa1_net_n_2 vss nfet l=0.021u w=0.1420u delvto=0
m93 u_fa1_net_n_4 n_fa0_w u_fa1_uc vss nfet l=0.021u w=0.1420u delvto=0
m94 vss hi u_fa1_net_n_4 vss nfet l=0.021u w=0.1420u delvto=0
m95 u_fa1_net_n_5 hi vss vss nfet l=0.021u w=0.1420u delvto=0
m96 vss n_fa0_w u_fa1_net_n_5 vss nfet l=0.021u w=0.1420u delvto=0
m97 u_fa1_net_n_5 lo vss vss nfet l=0.021u w=0.1420u delvto=0
m98 n_fa1_y u_fa1_uc u_fa1_net_n_5 vss nfet l=0.021u w=0.1420u delvto=0
m99 u_fa1_net_n_6 lo n_fa1_y vss nfet l=0.021u w=0.1420u delvto=0
m100 u_fa1_net_n_7 n_fa0_w u_fa1_net_n_6 vss nfet l=0.021u w=0.1420u delvto=0
m101 vss hi u_fa1_net_n_7 vss nfet l=0.021u w=0.1420u delvto=0
m102 vdd n_fa0_w u_fa1_net_n_12 vdd pfet l=0.021u w=0.1420u delvto=0
m103 u_fa1_net_n_12 hi vdd vdd pfet l=0.021u w=0.1420u delvto=0
m104 u_fa1_uc lo u_fa1_net_n_12 vdd pfet l=0.021u w=0.1420u delvto=0
m105 u_fa1_net_n_13 n_fa0_w u_fa1_uc vdd pfet l=0.021u w=0.1420u delvto=0
m106 vdd hi u_fa1_net_n_13 vdd pfet l=0.021u w=0.1420u delvto=0
m107 u_fa1_net_n_14 hi vdd vdd pfet l=0.021u w=0.1420u delvto=0
m108 vdd n_fa0_w u_fa1_net_n_14 vdd pfet l=0.021u w=0.1420u delvto=0
m109 u_fa1_net_n_14 lo vdd vdd pfet l=0.021u w=0.1420u delvto=0
m110 n_fa1_y u_fa1_uc u_fa1_net_n_14 vdd pfet l=0.021u w=0.1420u delvto=0
m111 u_fa1_net_n_15 lo n_fa1_y vdd pfet l=0.021u w=0.1420u delvto=0
m112 u_fa1_net_n_16 n_fa0_w u_fa1_net_n_15 vdd pfet l=0.021u w=0.1420u delvto=0
m113 vdd hi u_fa1_net_n_16 vdd pfet l=0.021u w=0.1420u delvto=0
c_u_fa1_0 u_fa1_net_n_12 vss 0.1051f
c_u_fa1_1 u_fa1_net_n_13 vss 0.0513f
c_u_fa1_2 u_fa1_net_n_14 vss 0.1124f
c_u_fa1_3 u_fa1_net_n_15 vss 0.0498f
c_u_fa1_4 u_fa1_net_n_16 vss 0.0513f
c_u_fa1_5 u_fa1_net_n_2 vss 0.1033f
c_u_fa1_6 u_fa1_net_n_4 vss 0.0513f
c_u_fa1_7 u_fa1_net_n_5 vss 0.1124f
c_u_fa1_8 u_fa1_net_n_6 vss 0.0491f
c_u_fa1_9 u_fa1_net_n_7 vss 0.0484f
c_u_fa1_10 hi vss 0.4522f
c_u_fa1_11 n_fa0_w vss 0.4671f
c_u_fa1_12 lo vss 0.3801f
c_u_fa1_13 u_fa1_uc vss 0.3192f
c_u_fa1_14 n_fa1_y vss 0.1794f
Cfa1u u_fa1_uc vss 0.6f
Cwfa1a n_fa1_y vss 0.4442f
Rwfa1 n_fa1_y n_fa1_w 225.78
Cwfa1b n_fa1_w vss 0.4442f
Rrowalias n_fa1_w row_data 1.0
m114 u_bclamp_gate_yb row_data vdd vdd pfet l=0.021u w=0.4260u delvto=0
m115 u_bclamp_gate_yb clamp_n vdd vdd pfet l=0.021u w=0.4260u delvto=0
m116 u_bclamp_gate_yb row_data u_bclamp_gate_n1 vss nfet l=0.021u w=0.4260u delvto=0
m117 u_bclamp_gate_n1 clamp_n vss vss nfet l=0.021u w=0.4260u delvto=0
c_u_bclamp_gate_0 u_bclamp_gate_yb vss 0.30f
m118 row_clamped u_bclamp_gate_yb vdd vdd pfet l=0.021u w=0.4260u delvto=0
m119 row_clamped u_bclamp_gate_yb vss vss nfet l=0.021u w=0.4260u delvto=0
c_u_bclamp_gate_1 row_clamped vss 0.30f
Cwcl1 row_clamped vss 0.35f
Rwcl row_clamped row_clamped_w 40.0
Cwcl2 row_clamped_w vss 0.35f
m120 u_c4_net_n_33 u_c4_net_n_11 lo vss nfet l=0.021u w=0.0710u delvto=0
m121 u_c4_net_n_48 clk u_c4_net_n_33 vss nfet l=0.021u w=0.0710u delvto=0
m122 vss u_c4_net_n_35 u_c4_net_n_48 vss nfet l=0.021u w=0.0710u delvto=0
m123 u_c4_net_n_35 u_c4_net_n_33 vss vss nfet l=0.021u w=0.0710u delvto=0
m124 u_c4_net_n_36 clk u_c4_net_n_35 vss nfet l=0.021u w=0.0710u delvto=0
m125 u_c4_net_n_49 u_c4_net_n_11 u_c4_net_n_36 vss nfet l=0.021u w=0.0710u delvto=0
m126 vss u_c4_q3 u_c4_net_n_49 vss nfet l=0.021u w=0.0710u delvto=0
m127 u_c4_q3 u_c4_net_n_36 vss vss nfet l=0.021u w=0.0710u delvto=0
m128 u_c4_net_n_7 u_c4_net_n_11 lo vss nfet l=0.021u w=0.0710u delvto=0
m129 u_c4_net_n_8 clk u_c4_net_n_7 vss nfet l=0.021u w=0.0710u delvto=0
m130 vss u_c4_net_n_9 u_c4_net_n_8 vss nfet l=0.021u w=0.0710u delvto=0
m131 u_c4_net_n_9 u_c4_net_n_7 vss vss nfet l=0.021u w=0.0710u delvto=0
m132 u_c4_net_n_16 clk u_c4_net_n_9 vss nfet l=0.021u w=0.0710u delvto=0
m133 u_c4_net_n_10 u_c4_net_n_11 u_c4_net_n_16 vss nfet l=0.021u w=0.0710u delvto=0
m134 vss u_c4_q1 u_c4_net_n_10 vss nfet l=0.021u w=0.0710u delvto=0
m135 u_c4_q1 u_c4_net_n_16 vss vss nfet l=0.021u w=0.0710u delvto=0
m136 u_c4_net_n_12 u_c4_net_n_11 row_clamped_w vss nfet l=0.021u w=0.0710u delvto=0
m137 u_c4_net_n_3 clk u_c4_net_n_12 vss nfet l=0.021u w=0.0710u delvto=0
m138 vss u_c4_net_n_4 u_c4_net_n_3 vss nfet l=0.021u w=0.0710u delvto=0
m139 u_c4_net_n_4 u_c4_net_n_12 vss vss nfet l=0.021u w=0.0710u delvto=0
m140 u_c4_net_n_5 clk u_c4_net_n_4 vss nfet l=0.021u w=0.0710u delvto=0
m141 u_c4_net_n_6 u_c4_net_n_11 u_c4_net_n_5 vss nfet l=0.021u w=0.0710u delvto=0
m142 vss y_out u_c4_net_n_6 vss nfet l=0.021u w=0.0710u delvto=0
m143 y_out u_c4_net_n_5 vss vss nfet l=0.021u w=0.0710u delvto=0
m144 u_c4_net_n_26 u_c4_net_n_11 lo vss nfet l=0.021u w=0.0710u delvto=0
m145 u_c4_net_n_46 clk u_c4_net_n_26 vss nfet l=0.021u w=0.0710u delvto=0
m146 vss u_c4_net_n_28 u_c4_net_n_46 vss nfet l=0.021u w=0.0710u delvto=0
m147 u_c4_net_n_28 u_c4_net_n_26 vss vss nfet l=0.021u w=0.0710u delvto=0
m148 u_c4_net_n_29 clk u_c4_net_n_28 vss nfet l=0.021u w=0.0710u delvto=0
m149 u_c4_net_n_47 u_c4_net_n_11 u_c4_net_n_29 vss nfet l=0.021u w=0.0710u delvto=0
m150 vss u_c4_q2 u_c4_net_n_47 vss nfet l=0.021u w=0.0710u delvto=0
m151 u_c4_q2 u_c4_net_n_29 vss vss nfet l=0.021u w=0.0710u delvto=0
m152 u_c4_net_n_11 clk vss vss nfet l=0.021u w=0.1420u delvto=0
m153 u_c4_net_n_7 clk lo vdd pfet l=0.021u w=0.0710u delvto=0
m154 u_c4_net_n_20 u_c4_net_n_11 u_c4_net_n_7 vdd pfet l=0.021u w=0.0710u delvto=0
m155 vdd u_c4_net_n_9 u_c4_net_n_20 vdd pfet l=0.021u w=0.0710u delvto=0
m156 u_c4_net_n_9 u_c4_net_n_7 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m157 u_c4_net_n_16 u_c4_net_n_11 u_c4_net_n_9 vdd pfet l=0.021u w=0.0710u delvto=0
m158 u_c4_net_n_21 clk u_c4_net_n_16 vdd pfet l=0.021u w=0.0710u delvto=0
m159 vdd u_c4_q1 u_c4_net_n_21 vdd pfet l=0.021u w=0.0710u delvto=0
m160 u_c4_q1 u_c4_net_n_16 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m161 u_c4_net_n_12 clk row_clamped_w vdd pfet l=0.021u w=0.0710u delvto=0
m162 u_c4_net_n_18 u_c4_net_n_11 u_c4_net_n_12 vdd pfet l=0.021u w=0.0710u delvto=0
m163 vdd u_c4_net_n_4 u_c4_net_n_18 vdd pfet l=0.021u w=0.0710u delvto=0
m164 u_c4_net_n_4 u_c4_net_n_12 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m165 u_c4_net_n_5 u_c4_net_n_11 u_c4_net_n_4 vdd pfet l=0.021u w=0.0710u delvto=0
m166 u_c4_net_n_19 clk u_c4_net_n_5 vdd pfet l=0.021u w=0.0710u delvto=0
m167 vdd y_out u_c4_net_n_19 vdd pfet l=0.021u w=0.0710u delvto=0
m168 y_out u_c4_net_n_5 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m169 u_c4_net_n_33 clk lo vdd pfet l=0.021u w=0.0710u delvto=0
m170 u_c4_net_n_34 u_c4_net_n_11 u_c4_net_n_33 vdd pfet l=0.021u w=0.0710u delvto=0
m171 vdd u_c4_net_n_35 u_c4_net_n_34 vdd pfet l=0.021u w=0.0710u delvto=0
m172 u_c4_net_n_35 u_c4_net_n_33 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m173 u_c4_net_n_36 u_c4_net_n_11 u_c4_net_n_35 vdd pfet l=0.021u w=0.0710u delvto=0
m174 u_c4_net_n_37 clk u_c4_net_n_36 vdd pfet l=0.021u w=0.0710u delvto=0
m175 vdd u_c4_q3 u_c4_net_n_37 vdd pfet l=0.021u w=0.0710u delvto=0
m176 u_c4_q3 u_c4_net_n_36 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m177 u_c4_net_n_26 clk lo vdd pfet l=0.021u w=0.0710u delvto=0
m178 u_c4_net_n_27 u_c4_net_n_11 u_c4_net_n_26 vdd pfet l=0.021u w=0.0710u delvto=0
m179 vdd u_c4_net_n_28 u_c4_net_n_27 vdd pfet l=0.021u w=0.0710u delvto=0
m180 u_c4_net_n_28 u_c4_net_n_26 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m181 u_c4_net_n_29 u_c4_net_n_11 u_c4_net_n_28 vdd pfet l=0.021u w=0.0710u delvto=0
m182 u_c4_net_n_30 clk u_c4_net_n_29 vdd pfet l=0.021u w=0.0710u delvto=0
m183 vdd u_c4_q2 u_c4_net_n_30 vdd pfet l=0.021u w=0.0710u delvto=0
m184 u_c4_q2 u_c4_net_n_29 vdd vdd pfet l=0.021u w=0.0710u delvto=0
m185 u_c4_net_n_11 clk vdd vdd pfet l=0.021u w=0.1420u delvto=0
c_u_c4_0 u_c4_net_n_10 vss 0.0456f
c_u_c4_1 u_c4_net_n_11 vss 1.8404f
c_u_c4_2 u_c4_net_n_12 vss 0.2753f
c_u_c4_3 u_c4_net_n_16 vss 0.2729f
c_u_c4_4 u_c4_net_n_18 vss 0.0457f
c_u_c4_5 u_c4_net_n_19 vss 0.0457f
c_u_c4_6 u_c4_net_n_20 vss 0.0457f
c_u_c4_7 u_c4_net_n_21 vss 0.0457f
c_u_c4_8 u_c4_net_n_26 vss 0.2737f
c_u_c4_9 u_c4_net_n_27 vss 0.0457f
c_u_c4_10 u_c4_net_n_28 vss 0.2418f
c_u_c4_11 u_c4_net_n_29 vss 0.2815f
c_u_c4_12 u_c4_net_n_3 vss 0.0456f
c_u_c4_13 u_c4_net_n_30 vss 0.0457f
c_u_c4_14 u_c4_net_n_33 vss 0.2737f
c_u_c4_15 u_c4_net_n_34 vss 0.0457f
c_u_c4_16 u_c4_net_n_35 vss 0.2418f
c_u_c4_17 u_c4_net_n_36 vss 0.2729f
c_u_c4_18 u_c4_net_n_37 vss 0.0457f
c_u_c4_19 u_c4_net_n_4 vss 0.2418f
c_u_c4_20 u_c4_net_n_46 vss 0.0456f
c_u_c4_21 u_c4_net_n_47 vss 0.0456f
c_u_c4_22 u_c4_net_n_48 vss 0.0456f
c_u_c4_23 u_c4_net_n_49 vss 0.0456f
c_u_c4_24 u_c4_net_n_5 vss 0.2798f
c_u_c4_25 u_c4_net_n_6 vss 0.0456f
c_u_c4_26 u_c4_net_n_7 vss 0.2753f
c_u_c4_27 u_c4_net_n_8 vss 0.0456f
c_u_c4_28 u_c4_net_n_9 vss 0.2418f
c_u_c4_29 clk vss 1.8539f
c_u_c4_30 row_clamped_w vss 0.1508f
c_u_c4_31 lo vss 0.1554f
c_u_c4_32 lo vss 0.1348f
c_u_c4_33 lo vss 0.1575f
c_u_c4_34 y_out vss 0.2411f
c_u_c4_35 u_c4_q1 vss 0.2336f
c_u_c4_36 u_c4_q2 vss 0.2411f
c_u_c4_37 u_c4_q3 vss 0.2336f
Cc4q1 u_c4_q1 vss 0.5f
Cc4q2 u_c4_q2 vss 0.5f
Cc4q3 u_c4_q3 vss 0.5f
Cyout y_out vss 1.0f
m186 u_ref_ff_clkb clk_ref vdd vdd pfet l=0.021u w=0.1420u delvto=0
m187 u_ref_ff_clkb clk_ref vss vss nfet l=0.021u w=0.1420u delvto=0
m188 u_ref_ff_clki u_ref_ff_clkb vdd vdd pfet l=0.021u w=0.1420u delvto=0
m189 u_ref_ff_clki u_ref_ff_clkb vss vss nfet l=0.021u w=0.1420u delvto=0
m190 u_ref_ff_d_b row_clamped_w vdd vdd pfet l=0.021u w=0.0710u delvto=0
m191 u_ref_ff_d_b row_clamped_w vss vss nfet l=0.021u w=0.0710u delvto=0
m192 u_ref_ff_m1 u_ref_ff_clkb u_ref_ff_d_b vss nfet l=0.021u w=0.0710u delvto=0
m193 u_ref_ff_m1 u_ref_ff_clki u_ref_ff_d_b vdd pfet l=0.021u w=0.0710u delvto=0
m194 u_ref_ff_m2 u_ref_ff_m1 vdd vdd pfet l=0.021u w=0.1420u delvto=0
m195 u_ref_ff_m2 u_ref_ff_m1 vss vss nfet l=0.021u w=0.1420u delvto=0
m196 u_ref_ff_m1 u_ref_ff_m2 u_ref_ff_mkp vdd pfet l=0.021u w=0.0710u delvto=0
m197 u_ref_ff_mkp u_ref_ff_clkb vdd vdd pfet l=0.021u w=0.0710u delvto=0
m198 u_ref_ff_m1 u_ref_ff_m2 u_ref_ff_mkn vss nfet l=0.021u w=0.0710u delvto=0
m199 u_ref_ff_mkn u_ref_ff_clki vss vss nfet l=0.021u w=0.0710u delvto=0
m200 u_ref_ff_s1 u_ref_ff_clki u_ref_ff_m2 vss nfet l=0.021u w=0.1420u delvto=0
m201 u_ref_ff_s1 u_ref_ff_clkb u_ref_ff_m2 vdd pfet l=0.021u w=0.1420u delvto=0
m202 q_ref_n u_ref_ff_s1 vdd vdd pfet l=0.021u w=0.2130u delvto=0
m203 q_ref_n u_ref_ff_s1 vss vss nfet l=0.021u w=0.2130u delvto=0
m204 u_ref_ff_s1 q_ref_n u_ref_ff_skp vdd pfet l=0.021u w=0.0710u delvto=0
m205 u_ref_ff_skp u_ref_ff_clki vdd vdd pfet l=0.021u w=0.0710u delvto=0
m206 u_ref_ff_s1 q_ref_n u_ref_ff_skn vss nfet l=0.021u w=0.0710u delvto=0
m207 u_ref_ff_skn u_ref_ff_clkb vss vss nfet l=0.021u w=0.0710u delvto=0
c_u_ref_ff_0 u_ref_ff_m1 vss 0.25f
c_u_ref_ff_1 u_ref_ff_m2 vss 0.30f
c_u_ref_ff_2 u_ref_ff_s1 vss 0.30f
c_u_ref_ff_3 q_ref_n vss 0.25f
m208 q_ref q_ref_n vdd vdd pfet l=0.021u w=0.2130u delvto=0
m209 q_ref q_ref_n vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_ref_inv_0 q_ref vss 0.18f
Cqref q_ref vss 0.4f
m210 u_bist_xor_ab q_ref vdd vdd pfet l=0.021u w=0.2130u delvto=0
m211 u_bist_xor_ab q_ref vss vss nfet l=0.021u w=0.2130u delvto=0
m212 u_bist_xor_bb y_out vdd vdd pfet l=0.021u w=0.2130u delvto=0
m213 u_bist_xor_bb y_out vss vss nfet l=0.021u w=0.2130u delvto=0
m214 u_bist_xor_p1 q_ref vdd vdd pfet l=0.021u w=0.2130u delvto=0
m215 u_bist_xor_yn y_out u_bist_xor_p1 vdd pfet l=0.021u w=0.2130u delvto=0
m216 u_bist_xor_p2 u_bist_xor_ab vdd vdd pfet l=0.021u w=0.2130u delvto=0
m217 u_bist_xor_yn u_bist_xor_bb u_bist_xor_p2 vdd pfet l=0.021u w=0.2130u delvto=0
m218 u_bist_xor_yn q_ref u_bist_xor_n1 vss nfet l=0.021u w=0.2130u delvto=0
m219 u_bist_xor_n1 u_bist_xor_bb vss vss nfet l=0.021u w=0.2130u delvto=0
m220 u_bist_xor_yn u_bist_xor_ab u_bist_xor_n2 vss nfet l=0.021u w=0.2130u delvto=0
m221 u_bist_xor_n2 y_out vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_bist_xor_0 u_bist_xor_yn vss 0.30f
m222 err_xor u_bist_xor_yn vdd vdd pfet l=0.021u w=0.2130u delvto=0
m223 err_xor u_bist_xor_yn vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_bist_xor_1 err_xor vss 0.25f
m224 u_bist_sa_or_p1 err_xor vdd vdd pfet l=0.021u w=0.2130u delvto=0
m225 u_bist_sa_or_yb q_ref_n u_bist_sa_or_p1 vdd pfet l=0.021u w=0.2130u delvto=0
m226 u_bist_sa_or_yb err_xor vss vss nfet l=0.021u w=0.2130u delvto=0
m227 u_bist_sa_or_yb q_ref_n vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_bist_sa_or_0 u_bist_sa_or_yb vss 0.22f
m228 err_cmp u_bist_sa_or_yb vdd vdd pfet l=0.021u w=0.2130u delvto=0
m229 err_cmp u_bist_sa_or_yb vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_bist_sa_or_1 err_cmp vss 0.22f
m230 u_bist_arm_yb bist_cmp_en vdd vdd pfet l=0.021u w=0.4260u delvto=0
m231 u_bist_arm_yb err_cmp vdd vdd pfet l=0.021u w=0.4260u delvto=0
m232 u_bist_arm_yb bist_cmp_en u_bist_arm_n1 vss nfet l=0.021u w=0.4260u delvto=0
m233 u_bist_arm_n1 err_cmp vss vss nfet l=0.021u w=0.4260u delvto=0
c_u_bist_arm_0 u_bist_arm_yb vss 0.30f
m234 bist_fire u_bist_arm_yb vdd vdd pfet l=0.021u w=0.4260u delvto=0
m235 bist_fire u_bist_arm_yb vss vss nfet l=0.021u w=0.4260u delvto=0
c_u_bist_arm_1 bist_fire vss 0.30f
m236 clamp_en clamp_n vdd vdd pfet l=0.021u w=0.2130u delvto=0
m237 clamp_en clamp_n vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_clamp_inv_0 clamp_en vss 0.18f
m238 u_clamp_or_p1 clamp_en vdd vdd pfet l=0.021u w=0.2130u delvto=0
m239 u_clamp_or_yb bist_fire u_clamp_or_p1 vdd pfet l=0.021u w=0.2130u delvto=0
m240 u_clamp_or_yb clamp_en vss vss nfet l=0.021u w=0.2130u delvto=0
m241 u_clamp_or_yb bist_fire vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_clamp_or_0 u_clamp_or_yb vss 0.22f
m242 clamp_nxt u_clamp_or_yb vdd vdd pfet l=0.021u w=0.2130u delvto=0
m243 clamp_nxt u_clamp_or_yb vss vss nfet l=0.021u w=0.2130u delvto=0
c_u_clamp_or_1 clamp_nxt vss 0.22f
m244 u_bclamp_rst_yb rst_n vdd vdd pfet l=0.021u w=0.4260u delvto=0
m245 u_bclamp_rst_yb clamp_nxt vdd vdd pfet l=0.021u w=0.4260u delvto=0
m246 u_bclamp_rst_yb rst_n u_bclamp_rst_n1 vss nfet l=0.021u w=0.4260u delvto=0
m247 u_bclamp_rst_n1 clamp_nxt vss vss nfet l=0.021u w=0.4260u delvto=0
c_u_bclamp_rst_0 u_bclamp_rst_yb vss 0.30f
m248 clamp_d u_bclamp_rst_yb vdd vdd pfet l=0.021u w=0.4260u delvto=0
m249 clamp_d u_bclamp_rst_yb vss vss nfet l=0.021u w=0.4260u delvto=0
c_u_bclamp_rst_1 clamp_d vss 0.30f
m250 u_bclamp_ff_clkb clk vdd vdd pfet l=0.021u w=0.1420u delvto=0
m251 u_bclamp_ff_clkb clk vss vss nfet l=0.021u w=0.1420u delvto=0
m252 u_bclamp_ff_clki u_bclamp_ff_clkb vdd vdd pfet l=0.021u w=0.1420u delvto=0
m253 u_bclamp_ff_clki u_bclamp_ff_clkb vss vss nfet l=0.021u w=0.1420u delvto=0
m254 u_bclamp_ff_d_b clamp_d vdd vdd pfet l=0.021u w=0.0710u delvto=0
m255 u_bclamp_ff_d_b clamp_d vss vss nfet l=0.021u w=0.0710u delvto=0
m256 u_bclamp_ff_m1 u_bclamp_ff_clkb u_bclamp_ff_d_b vss nfet l=0.021u w=0.0710u delvto=0
m257 u_bclamp_ff_m1 u_bclamp_ff_clki u_bclamp_ff_d_b vdd pfet l=0.021u w=0.0710u delvto=0
m258 u_bclamp_ff_m2 u_bclamp_ff_m1 vdd vdd pfet l=0.021u w=0.1420u delvto=0
m259 u_bclamp_ff_m2 u_bclamp_ff_m1 vss vss nfet l=0.021u w=0.1420u delvto=0
m260 u_bclamp_ff_m1 u_bclamp_ff_m2 u_bclamp_ff_mkp vdd pfet l=0.021u w=0.0710u delvto=0
m261 u_bclamp_ff_mkp u_bclamp_ff_clkb vdd vdd pfet l=0.021u w=0.0710u delvto=0
m262 u_bclamp_ff_m1 u_bclamp_ff_m2 u_bclamp_ff_mkn vss nfet l=0.021u w=0.0710u delvto=0
m263 u_bclamp_ff_mkn u_bclamp_ff_clki vss vss nfet l=0.021u w=0.0710u delvto=0
m264 u_bclamp_ff_s1 u_bclamp_ff_clki u_bclamp_ff_m2 vss nfet l=0.021u w=0.1420u delvto=0
m265 u_bclamp_ff_s1 u_bclamp_ff_clkb u_bclamp_ff_m2 vdd pfet l=0.021u w=0.1420u delvto=0
m266 clamp_n u_bclamp_ff_s1 vdd vdd pfet l=0.021u w=0.2130u delvto=0
m267 clamp_n u_bclamp_ff_s1 vss vss nfet l=0.021u w=0.2130u delvto=0
m268 u_bclamp_ff_s1 clamp_n u_bclamp_ff_skp vdd pfet l=0.021u w=0.0710u delvto=0
m269 u_bclamp_ff_skp u_bclamp_ff_clki vdd vdd pfet l=0.021u w=0.0710u delvto=0
m270 u_bclamp_ff_s1 clamp_n u_bclamp_ff_skn vss nfet l=0.021u w=0.0710u delvto=0
m271 u_bclamp_ff_skn u_bclamp_ff_clkb vss vss nfet l=0.021u w=0.0710u delvto=0
c_u_bclamp_ff_0 u_bclamp_ff_m1 vss 0.25f
c_u_bclamp_ff_1 u_bclamp_ff_m2 vss 0.30f
c_u_bclamp_ff_2 u_bclamp_ff_s1 vss 0.30f
c_u_bclamp_ff_3 clamp_n vss 0.25f
Cclampn clamp_n vss 0.8f
Cclampen clamp_en vss 0.5f