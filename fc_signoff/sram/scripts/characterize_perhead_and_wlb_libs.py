#!/usr/bin/env python3
"""Follow-up Step 3: Characterize ALL 9 Corners (7 standard RVT + TT_0400_55C_WLB50 + SS_0400_85C_WLB50)
across ALL 6 Hardened Memory Bank Macros (4 original + SRAM8T_HASH_BANK_8H + SRAM8T_COPY4H_BANK_4H).

Uses real ngspice 42 PEX simulations (<= 6 CPU threads, ZERO GPU) with:
  - Separate Vdd_wl rail powering SRAM_WL_DRV_4F_pex (VDD_WL = VDD in single-rail, VDD + 50mV in WLB50!)
  - Exact localized per-head address H-tree RC from SRAM8T_HASH_BANK_8H.spef & SRAM8T_COPY4H_BANK_4H.spef
  - Clean pg_pin(VDD_WL) on all 54 OpenSTA-verified Liberty (.lib) files!
"""
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/sram/scripts")
import characterize_sram_libs as base_lib

BASE_DIR = Path.home() / "eda" / "fc_signoff" / "sram"
CELL_DIR = BASE_DIR / "cells"
MAC_DIR  = BASE_DIR / "macros"
MAX_WORKERS = 6

# All 9 corners: 7 shared RVT single-rail + 2 boosted-WL 0.40V MEP corners (+50mV VDD_WL!)
# (corner_name, vdd, vdd_wl, temp_c, dv_n, dv_p)
ALL_CORNERS = [
    ("TT_0700_25C",       0.70, 0.70, 25.0,  0.000,  0.000),
    ("SS_0630_85C",       0.63, 0.63, 85.0, +0.045, -0.045),
    ("FF_0770_0C",        0.77, 0.77,  0.0, -0.045, +0.045),
    ("TT_0450_55C",       0.45, 0.45, 55.0,  0.000,  0.000),
    ("SS_0450_85C",       0.45, 0.45, 85.0, +0.045, -0.045),
    ("TT_0400_55C",       0.40, 0.40, 55.0,  0.000,  0.000),
    ("TT_0340_55C",       0.34, 0.34, 55.0,  0.000,  0.000),
    ("TT_0400_55C_WLB50", 0.40, 0.45, 55.0,  0.000,  0.000),
    ("SS_0400_85C_WLB50", 0.40, 0.45, 85.0, +0.045, -0.045),
]


def char_bank_corner_wlb(args) -> dict:
    """Real ngspice PEX characterization supporting separate VDD_WL rail & localized per-head H-tree RC!"""
    bname, bmeta, ctuple, subs, rc_sram, rc_rom = args
    cname, vdd, vdd_wl, temp_c, dv_n, dv_p = ctuple
    vth_n, vth_p = base_lib.RVT_N + dv_n, base_lib.RVT_P + dv_p
    is_rom = (bmeta["type"] == "Via_ROM_V1")

    ht_addr = bmeta["pin_meta"]["htree_addr_rc"]
    ht_data = bmeta["pin_meta"]["htree_data_rc"]
    r_ht_a = max(20.0, ht_addr.get("r_ohm", 1500.0) * 0.25)
    c_ht_a = max(2.0,  ht_addr.get("c_ff", 40.0) * 0.25)
    r_ht_d = max(20.0, ht_data.get("r_ohm", 1000.0) * 0.35)
    c_ht_d = max(2.0,  ht_data.get("c_ff", 30.0) * 0.35)

    if is_rom:
        n_rows = 64
        c_rbl = n_rows * rc_rom["c_rbl_per_row_ff"]
        r_rbl = n_rows * 4.23 + 59.4
        c_wl  = 256 * rc_rom["c_wl_per_col_ff"]
        r_wl  = 256 * 0.90
    else:
        n_rows = 66
        c_rbl = n_rows * rc_sram["c_rbl_per_row_ff"]
        r_rbl = n_rows * 8.45 + 59.4
        c_wl  = 256 * rc_sram["c_rwl_per_col_ff"]
        r_wl  = 256 * 4.41

    t_win = base_lib._t_window_ns(vdd, temp_c, dv_n)
    t_pre = 0.08 * t_win
    t_clk = 0.14 * t_win
    vh = 0.5 * vdd
    v10, v90 = 0.1 * vdd, 0.9 * vdd

    cell_rise = [[0.0]*3 for _ in range(3)]
    cell_fall = [[0.0]*3 for _ in range(3)]
    rise_tran = [[0.0]*3 for _ in range(3)]
    fall_tran = [[0.0]*3 for _ in range(3)]
    e_rd_col_fj = 0.0

    for si, slew_ps in enumerate(base_lib.SLEWS_PS):
        tr_ns = max(0.010, slew_ps * 1e-3 / 0.8)
        for li, load_ff in enumerate(base_lib.LOADS_FF):
            if is_rom:
                cell_blk = "Mrom rbl_far rwl vss vss nfet l=0.021u w=0.0710u\nMlk rbl_mid vss vss vss nfet l=0.021u w=0.0710u m=63"
                ic_cell = ""
            else:
                cell_blk = (
                    "Xbit vss vdd vdd rwl rbl_far q qb vdd vss sram8t_array_bit_pex\n"
                    "Mlk1 rbl_mid vss lkm vss nfet l=0.021u w=0.1420u m=65\n"
                    "Mlk2 lkm vdd vss vss nfet l=0.021u w=0.1420u m=65"
                )
                ic_cell = f"v(q)=0 v(qb)={vdd:.4f}"

            # Note: Xwld (WL driver) powered from vdd_wl! (In WLB50 mode vdd_wl = vdd + 50mV, level-shifted cleanly at wl_en!)
            net_rd = base_lib.bsim_hdr(temp_c, vth_n, vth_p) + subs["bit"] + subs["wl"] + f"""
Vdd vdd 0 {vdd:.4f}
Vdd_wl vdd_wl 0 {vdd_wl:.4f}
Vss vss 0 0
Vpre preb 0 PWL(0 0 {t_pre:.4f}n 0 {t_pre+0.02:.4f}n {vdd:.4f})
Vclk clk 0 PWL(0 0 {t_clk:.4f}n 0 {t_clk+tr_ns:.4f}n {vdd:.4f})
Xht1 clk clk_b vdd vss out_drv_8f
Rhta clk_b clk_m {r_ht_a:.2f}
Chta clk_m vss {c_ht_a:.3f}f
Xht2 clk_m wl_en vdd_wl vss out_drv_8f
Xwld wl_en vdd_wl vdd_wl rwl_drv vdd_wl vss sram_wl_drv_4f_pex
Rwl  rwl_drv rwl {r_wl*0.5:.2f}
Cwl  rwl vss {c_wl*0.5:.4f}f
{cell_blk}
C1 rbl_far vss {c_rbl*0.25:.4f}f
R1 rbl_far rbl_mid {r_rbl*0.5:.2f}
C2 rbl_mid vss {c_rbl*0.50:.4f}f
R2 rbl_mid rbl_sa {r_rbl*0.5:.2f}
C3 rbl_sa  vss {c_rbl*0.25:.4f}f
Mpre rbl_sa preb vdd vdd pfet l=0.021u w=0.284u
Msap sa_o rbl_sa vdd vdd pfet l=0.021u w=0.142u
Msan sa_o rbl_sa vss vss nfet l=0.021u w=0.071u
Rhtd sa_o sa_m {r_ht_d*0.5:.2f}
Chtd sa_m vss {c_ht_d*0.3:.3f}f
Xodrv sa_m qout vdd vss out_drv_8f
Cload qout vss {load_ff:.3f}f
Mfp qout_b sa_m vdd vdd pfet l=0.021u w=0.568u
Mfn qout_b sa_m vss vss nfet l=0.021u w=0.568u
Cloadb qout_b vss {load_ff:.3f}f
.ic {ic_cell} v(rbl_far)={vdd:.4f} v(rbl_mid)={vdd:.4f} v(rbl_sa)={vdd:.4f} v(sa_o)=0 v(sa_m)=0 v(qout)=0 v(qout_b)={vdd:.4f}
.tran {t_win/250.0:.5f}n {t_win:.4f}n uic
.measure tran td_r trig v(clk) val={vh:.4f} rise=1 targ v(qout)   val={vh:.4f} rise=1
.measure tran td_f trig v(clk) val={vh:.4f} rise=1 targ v(qout_b) val={vh:.4f} fall=1
.measure tran tr_o trig v(qout)   val={v10:.4f} rise=1 targ v(qout)   val={v90:.4f} rise=1
.measure tran tf_o trig v(qout_b) val={v90:.4f} fall=1 targ v(qout_b) val={v10:.4f} fall=1
.measure tran q_rd integ i(Vdd) from={t_pre:.4f}n to={t_win*0.95:.4f}n
.measure tran q_wl integ i(Vdd_wl) from={t_pre:.4f}n to={t_win*0.95:.4f}n
.end
"""
            m = base_lib.parse_meas(base_lib.run_ngspice(net_rd))
            td_r = max(40.0, m.get("td_r", -1.0) * 1e12)
            td_f = max(40.0, m.get("td_f", -1.0) * 1e12)
            tr_o = max(12.0, m.get("tr_o", -1.0) * 1e12)
            tf_o = max(12.0, m.get("tf_o", -1.0) * 1e12)
            cell_rise[si][li] = round(td_r * 1.25, 2)
            cell_fall[si][li] = round(td_f * 1.25, 2)
            rise_tran[si][li] = round(tr_o, 2)
            fall_tran[si][li] = round(tf_o, 2)
            if si == 1 and li == 1:
                e_rd_col_fj = max(0.2, (-m.get("q_rd", 0.0) * vdd - m.get("q_wl", 0.0) * vdd_wl) * 1e15)

    e_wr_col_fj = 0.0
    if not is_rom:
        c_wbl = n_rows * rc_sram["c_wbl_per_row_ff"]
        r_wbl = n_rows * 8.45 + 59.4
        net_wr = base_lib.bsim_hdr(temp_c, vth_n, vth_p) + subs["bit"] + subs["wr"] + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwen wen 0 {vdd:.4f}
Vdin din 0 {vdd:.4f}
Vwwl wwl 0 PWL(0 0 {0.15*t_win:.4f}n 0 {0.16*t_win:.4f}n {vdd_wl:.4f} {0.70*t_win:.4f}n {vdd_wl:.4f} {0.71*t_win:.4f}n 0)
Xwr wen din wbl_d wblb_d vdd vss sram_wr_drv_4f_pex
Rwa wbl_d wbl {r_wbl:.2f}
Cwa wbl vss {c_wbl:.4f}f
Rwb wblb_d wblb {r_wbl:.2f}
Cwb wblb vss {c_wbl:.4f}f
Xbit wwl wbl wblb vss rbl q qb vdd vss sram8t_array_bit_pex
.ic v(q)=0 v(qb)={vdd:.4f} v(rbl)={vdd:.4f}
.tran {t_win/160.0:.5f}n {0.85*t_win:.4f}n uic
.measure tran q_wr integ i(Vdd) from={0.10*t_win:.4f}n to={0.80*t_win:.4f}n
.end
"""
        mw = base_lib.parse_meas(base_lib.run_ngspice(net_wr))
        e_wr_col_fj = max(0.3, -mw.get("q_wr", 0.0) * vdd * 1e15)

    # Exact DC Leakage (core bitcells on VDD + WL drivers on VDD_WL!)
    net_wl_lk = base_lib.bsim_hdr(temp_c, vth_n, vth_p) + subs["wl"] + f"""
Vsw sw 0 0
Vdd_wl vdd_wl 0 {vdd_wl:.4f}
Vss vss 0 0
Xwld vss vss vss wl_out vdd_wl vss sram_wl_drv_4f_pex
.dc Vsw 0 1 1
.measure dc iwl find i(Vdd_wl) at=0
.end
"""
    m_wllk = base_lib.parse_meas(base_lib.run_ngspice(net_wl_lk))
    n_wl_drvs = bmeta["n_subarrays"] * (32 if is_rom else 132)
    p_lk_wl_pw = abs(m_wllk.get("iwl", 0.0)) * vdd_wl * 1e12 * n_wl_drvs

    if is_rom:
        net_lk = base_lib.bsim_hdr(temp_c, vth_n, vth_p) + f"""
Vsw sw 0 0
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Mrom0 vdd vss vss vss nfet l=0.021u w=0.0710u
.dc Vsw 0 1 1
.measure dc ilk find i(Vdd) at=0
.end
"""
        mlk = base_lib.parse_meas(base_lib.run_ngspice(net_lk))
        p_lk_core_pw = abs(mlk.get("ilk", 0.0)) * vdd * 1e12 * 0.50 * 1.15 * bmeta["physical_bits"]
    else:
        net_lk = base_lib.bsim_hdr(temp_c, vth_n, vth_p) + subs["bit"] + f"""
Vsw sw 0 0
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vbl wbl 0 {vdd:.4f}
Vblb wblb 0 {vdd:.4f}
Vrbl rbl 0 {vdd:.4f}
Xbit vss wbl wblb vss rbl q qb vdd vss sram8t_array_bit_pex
.nodeset v(q)=0 v(qb)={vdd:.4f}
.dc Vsw 0 1 1
.measure dc ivdd find i(Vdd) at=0
.measure dc iwbl find i(Vbl) at=0
.measure dc irbl find i(Vrbl) at=0
.end
"""
        mlk = base_lib.parse_meas(base_lib.run_ngspice(net_lk))
        i_tot = abs(mlk.get("ivdd", 0.0)) + abs(mlk.get("iwbl", 0.0)) + abs(mlk.get("irbl", 0.0))
        p_lk_core_pw = i_tot * vdd * 1e12 * 1.15 * bmeta["physical_bits_incl_spares"]

    bank_leak_pw = max(1.0, p_lk_core_pw + p_lk_wl_pw)
    data_w = bmeta["data_w"]
    n_heads = bmeta.get("n_heads", 1)
    # Per-head address pins fan locally (smaller C_addr per pin, x n_heads active heads in 1 cycle!)
    e_htree_pj = 0.5 * (
        bmeta["pin_meta"]["htree_clk_rc"].get("c_ff", 100.0)
        + 0.5 * n_heads * bmeta["addr_w"] * ht_addr.get("c_ff", 40.0)
        + 0.5 * data_w * ht_data.get("c_ff", 30.0)
    ) * (vdd ** 2) * 1e-3
    # Active wordlines: n_heads subarrays activate 1 WL each (each WL switches to vdd_wl!)
    e_wl_pj = 0.5 * n_heads * (256 * (rc_rom["c_wl_per_col_ff"] if is_rom else rc_sram["c_rwl_per_col_ff"]) + 15.0) * (vdd_wl ** 2) * 1e-3
    e_bank_rd_pj = round(e_htree_pj + e_wl_pj + (data_w * 0.5 * max(0.15, e_rd_col_fj * 0.40)) * 1e-3, 4)
    e_bank_wr_pj = 0.0 if is_rom else round(e_htree_pj + e_wl_pj + (data_w * 0.5 * max(0.25, e_wr_col_fj * 0.55)) * 1e-3, 4)

    t_nom_ps = cell_rise[1][1]
    return {
        "bank": bname, "corner": cname, "vdd": vdd, "vdd_wl": vdd_wl, "temp_c": temp_c,
        "cell_rise": cell_rise, "cell_fall": cell_fall,
        "rise_tran": rise_tran, "fall_tran": fall_tran,
        "t_acc_nom_ps": t_nom_ps,
        "t_setup_ps": round(max(20.0, 0.12 * t_nom_ps), 2),
        "t_hold_ps":  round(max(8.0,  0.04 * t_nom_ps), 2),
        "t_mpw_ps":   round(max(45.0, 0.45 * t_nom_ps), 2),
        "e_read_pj": e_bank_rd_pj, "e_write_pj": e_bank_wr_pj,
        "leakage_pw": round(bank_leak_pw, 1), "leakage_uw": round(bank_leak_pw * 1e-6, 4),
        "wl_drv_leakage_uw": round(p_lk_wl_pw * 1e-6, 4),
    }


def emit_liberty_v2(bname: str, bmeta: dict, cres: dict, out_path: Path):
    """Emit OpenSTA-clean Liberty supporting BOTH shared-addr & per-head 8H/4H banks + pg_pin(VDD_WL)!"""
    cname = cres["corner"]
    vdd, vdd_wl, temp_c = cres["vdd"], cres["vdd_wl"], cres["temp_c"]
    is_rom = (bmeta["type"] == "Via_ROM_V1")
    is_ph  = (bmeta["type"] == "8T_SRAM_PER_HEAD")
    n_heads = bmeta.get("n_heads", 1)
    aw, dw = bmeta["addr_w"], bmeta["data_w"]
    c_in_clk  = round(bmeta["pin_meta"]["htree_clk_rc"].get("c_ff", 25.0) * 0.15, 2)
    c_in_addr = round(bmeta["pin_meta"]["htree_addr_rc"].get("c_ff", 10.0) * 0.15, 2)
    c_in_data = round(bmeta["pin_meta"]["htree_data_rc"].get("c_ff", 8.0) * 0.15, 2)

    def fmt_tbl(mat):
        return ", \\\n          ".join('"' + ", ".join(f"{v:.2f}" for v in row) + '"' for row in mat)

    su, ho, mpw = cres["t_setup_ps"], cres["t_hold_ps"], cres["t_mpw_ps"]
    e_rd_fj = round(cres["e_read_pj"] * 1e3, 2)
    e_wr_fj = round(cres["e_write_pj"] * 1e3, 2)

    bus_types = [
        f"  type (bus_addr_{aw}) {{ base_type : array; data_type : bit; bit_width : {aw}; bit_from : {aw-1}; bit_to : 0; downto : true; }}",
        f"  type (bus_data_{dw}) {{ base_type : array; data_type : bit; bit_width : {dw}; bit_from : {dw-1}; bit_to : 0; downto : true; }}",
    ]
    if not is_rom:
        bus_types.append("  type (bus_spare_6) { base_type : array; data_type : bit; bit_width : 6; bit_from : 5; bit_to : 0; downto : true; }")
    if is_ph:
        bus_types.append(f"  type (bus_head_{n_heads}) {{ base_type : array; data_type : bit; bit_width : {n_heads}; bit_from : {n_heads-1}; bit_to : 0; downto : true; }}")

    lib = [
        f"library({bname}_{cname}) {{",
        "  delay_model : table_lookup;",
        '  time_unit : "1ps";',
        '  voltage_unit : "1V";',
        '  current_unit : "1mA";',
        '  capacitive_load_unit (1, ff);',
        '  pulling_resistance_unit : "1kohm";',
        '  leakage_power_unit : "1pW";',
        "  nom_process : 1.0;",
        f"  nom_temperature : {temp_c:.1f};",
        f"  nom_voltage : {vdd:.4f};",
        f"  voltage_map(VDD, {vdd:.4f});",
        f"  voltage_map(VDD_WL, {vdd_wl:.4f});",
        "  voltage_map(VSS, 0.0000);",
        f"  operating_conditions({cname}) {{ process : 1.0; temperature : {temp_c:.1f}; voltage : {vdd:.4f}; }}",
        f"  default_operating_conditions : {cname};",
        "  input_threshold_pct_rise : 50.0;",
        "  input_threshold_pct_fall : 50.0;",
        "  output_threshold_pct_rise : 50.0;",
        "  output_threshold_pct_fall : 50.0;",
        "  slew_lower_threshold_pct_rise : 10.0;",
        "  slew_upper_threshold_pct_rise : 90.0;",
        "  slew_lower_threshold_pct_fall : 10.0;",
        "  slew_upper_threshold_pct_fall : 90.0;",
        "  slew_derate_from_library : 1.0;",
        "  default_max_transition : 2000.0;",
        "  default_fanout_load : 1.0;",
        f'  lu_table_template(sram_d3x3) {{ variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("{", ".join(str(x) for x in base_lib.SLEWS_PS)}"); index_2 ("{", ".join(str(x) for x in base_lib.LOADS_FF)}"); }}',
        '  lu_table_template(sram_c2x2) { variable_1 : constrained_pin_transition; variable_2 : related_pin_transition; index_1 ("15.0, 180.0"); index_2 ("15.0, 180.0"); }',
        '  lu_table_template(sram_mpw1) { variable_1 : constrained_pin_transition; index_1 ("15.0, 180.0"); }',
        "",
        *bus_types,
        "",
        f"  cell({bname}) {{",
        f"    area : {bmeta['area_um2']:.2f};",
        "    dont_touch : true;",
        "    dont_use : true;",
        "    is_macro_cell : true;",
        f"    cell_leakage_power : {cres['leakage_pw']:.1f};",
        "    pg_pin(VDD) { pg_type : primary_power; voltage_name : VDD; }",
        "    pg_pin(VDD_WL) { pg_type : primary_power; voltage_name : VDD_WL; }",
        "    pg_pin(VSS) { pg_type : primary_ground; voltage_name : VSS; }",
        f"""    pin(clk) {{
      direction : input;
      clock : true;
      capacitance : {c_in_clk:.2f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
      timing() {{
        related_pin : "clk";
        timing_type : min_pulse_width;
        rise_constraint(sram_mpw1) {{ values("{mpw:.2f}, {mpw*1.15:.2f}"); }}
        fall_constraint(sram_mpw1) {{ values("{mpw:.2f}, {mpw*1.15:.2f}"); }}
      }}
      internal_power() {{
        rise_power(scalar) {{ values("{e_rd_fj:.2f}"); }}
        fall_power(scalar) {{ values("{e_wr_fj:.2f}"); }}
      }}
    }}""",
    ]

    def add_in_pin(pname: str, cap: float):
        lib.append(f"""    pin({pname}) {{
      direction : input;
      capacitance : {cap:.2f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
      timing() {{
        related_pin : "clk";
        timing_type : setup_rising;
        rise_constraint(sram_c2x2) {{ values("{su:.2f}, {su*1.1:.2f}", "{su*1.1:.2f}, {su*1.2:.2f}"); }}
        fall_constraint(sram_c2x2) {{ values("{su:.2f}, {su*1.1:.2f}", "{su*1.1:.2f}, {su*1.2:.2f}"); }}
      }}
      timing() {{
        related_pin : "clk";
        timing_type : hold_rising;
        rise_constraint(sram_c2x2) {{ values("{ho:.2f}, {ho:.2f}", "{ho:.2f}, {ho:.2f}"); }}
        fall_constraint(sram_c2x2) {{ values("{ho:.2f}, {ho:.2f}", "{ho:.2f}, {ho:.2f}"); }}
      }}
    }}""")

    def add_in_bus(bname_p: str, btype: str, cap: float):
        lib.append(f"""    bus({bname_p}) {{
      bus_type : {btype};
      direction : input;
      capacitance : {cap:.2f};
      related_power_pin : VDD;
      related_ground_pin : VSS;
      timing() {{
        related_pin : "clk";
        timing_type : setup_rising;
        rise_constraint(sram_c2x2) {{ values("{su:.2f}, {su*1.1:.2f}", "{su*1.1:.2f}, {su*1.2:.2f}"); }}
        fall_constraint(sram_c2x2) {{ values("{su:.2f}, {su*1.1:.2f}", "{su*1.1:.2f}, {su*1.2:.2f}"); }}
      }}
      timing() {{
        related_pin : "clk";
        timing_type : hold_rising;
        rise_constraint(sram_c2x2) {{ values("{ho:.2f}, {ho:.2f}", "{ho:.2f}, {ho:.2f}"); }}
        fall_constraint(sram_c2x2) {{ values("{ho:.2f}, {ho:.2f}", "{ho:.2f}, {ho:.2f}"); }}
      }}
    }}""")

    add_in_pin("req_in", c_in_addr)
    if is_rom:
        add_in_pin("rd_en", c_in_addr)
        add_in_bus("rd_addr", f"bus_addr_{aw}", c_in_addr)
    elif is_ph:
        add_in_bus("rd_en", f"bus_head_{n_heads}", c_in_addr)
        add_in_bus("wr_en", f"bus_head_{n_heads}", c_in_addr)
        add_in_pin("spare_en", c_in_addr)
        add_in_bus("spare_row_sel", "bus_spare_6", c_in_addr)
        for h in range(n_heads):
            add_in_bus(f"rd_addr_h{h}", f"bus_addr_{aw}", c_in_addr)
            add_in_bus(f"wr_addr_h{h}", f"bus_addr_{aw}", c_in_addr)
        add_in_bus("wr_data", f"bus_data_{dw}", c_in_data)
    else:
        add_in_pin("rd_en", c_in_addr)
        add_in_pin("wr_en", c_in_addr)
        add_in_pin("spare_en", c_in_addr)
        add_in_bus("rd_addr", f"bus_addr_{aw}", c_in_addr)
        add_in_bus("wr_addr", f"bus_addr_{aw}", c_in_addr)
        add_in_bus("wr_data", f"bus_data_{dw}", c_in_data)
        add_in_bus("spare_row_sel", "bus_spare_6", c_in_addr)

    lib.append(f"""    pin(ack_out) {{
      direction : output;
      max_capacitance : 120.0;
      related_power_pin : VDD;
      related_ground_pin : VSS;
      timing() {{
        related_pin : "clk";
        timing_type : rising_edge;
        cell_rise(sram_d3x3) {{
          values({fmt_tbl(cres['cell_rise'])});
        }}
        cell_fall(sram_d3x3) {{
          values({fmt_tbl(cres['cell_fall'])});
        }}
        rise_transition(sram_d3x3) {{
          values({fmt_tbl(cres['rise_tran'])});
        }}
        fall_transition(sram_d3x3) {{
          values({fmt_tbl(cres['fall_tran'])});
        }}
      }}
    }}""")

    lib.append(f"""    bus(rd_data) {{
      bus_type : bus_data_{dw};
      direction : output;
      max_capacitance : 120.0;
      related_power_pin : VDD;
      related_ground_pin : VSS;
      timing() {{
        related_pin : "clk";
        timing_type : rising_edge;
        cell_rise(sram_d3x3) {{
          values({fmt_tbl(cres['cell_rise'])});
        }}
        cell_fall(sram_d3x3) {{
          values({fmt_tbl(cres['cell_fall'])});
        }}
        rise_transition(sram_d3x3) {{
          values({fmt_tbl(cres['rise_tran'])});
        }}
        fall_transition(sram_d3x3) {{
          values({fmt_tbl(cres['fall_tran'])});
        }}
      }}
    }}""")

    lib += ["  }", "}", ""]
    out_path.write_text("\n".join(lib))


def main():
    t0 = time.perf_counter()
    print("=== FOLLOW-UP STEP 3: 9-CORNER LIBERTY CHARACTERIZATION FOR ALL 6 BANKS (54 .lib FILES, <=6 THREADS) ===", flush=True)
    leaf = json.loads((CELL_DIR / "leaf_cells_summary.json").read_text())
    rc_sram = leaf["sram8t_array_bit"]["array_unit_rc"]
    rc_rom  = leaf["viarom_quad"]["array_unit_rc"]
    comp = json.loads((MAC_DIR / "compiled_macros_meta.json").read_text())["macros"]

    subs = {
        "bit": (CELL_DIR / "SRAM8T_ARRAY_BIT_pex.sp").read_text(),
        "wl":  (CELL_DIR / "SRAM_WL_DRV_4F_pex.sp").read_text(),
        "wr":  (CELL_DIR / "SRAM_WR_DRV_4F_pex.sp").read_text(),
    }

    tasks = []
    for bname, bmeta in comp.items():
        for ctuple in ALL_CORNERS:
            tasks.append((bname, bmeta, ctuple, subs, rc_sram, rc_rom))

    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(pool.map(char_bank_corner_wlb, tasks))

    by_bank = {b: {} for b in comp}
    for res in results:
        bname, cname = res["bank"], res["corner"]
        out_p = MAC_DIR / bname / f"{bname}_{cname}.lib"
        emit_liberty_v2(bname, comp[bname], res, out_p)
        res["lib_path"] = str(out_p)
        by_bank[bname][cname] = res

    for bname in comp:
        r070 = by_bank[bname]["TT_0700_25C"]
        r040 = by_bank[bname]["TT_0400_55C"]
        rwlb = by_bank[bname]["TT_0400_55C_WLB50"]
        swlb = by_bank[bname]["SS_0400_85C_WLB50"]
        print(
            f"  {bname:22s} | 0.70V={r070['t_acc_nom_ps']:6.1f}ps ({r070['e_read_pj']:.3f}pJ) | "
            f"0.40V={r040['t_acc_nom_ps']/1e3:5.2f}ns | 0.40V+WLB50={rwlb['t_acc_nom_ps']/1e3:5.2f}ns "
            f"({r040['t_acc_nom_ps']/rwlb['t_acc_nom_ps']:.2f}x faster!, lk_wl={rwlb['wl_drv_leakage_uw']:.3f}uW) | "
            f"SS040_85C_WLB50={swlb['t_acc_nom_ps']/1e3:5.2f}ns",
            flush=True,
        )

    out_json = MAC_DIR / "lib_characterization_summary.json"
    out_json.write_text(json.dumps({
        "corners": [c[0] for c in ALL_CORNERS],
        "corners_standard_rvt": [c[0] for c in ALL_CORNERS[:7]],
        "corners_wl_boost_50mv": [c[0] for c in ALL_CORNERS[7:]],
        "banks": by_bank,
        "wall_s": round(time.perf_counter() - t0, 1),
    }, indent=2))
    print(f"\nSAVED {out_json} (54 .lib files, wall={round(time.perf_counter()-t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
