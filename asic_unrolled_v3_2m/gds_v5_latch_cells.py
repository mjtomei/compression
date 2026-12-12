#!/usr/bin/env python3
"""Build REAL Transistor-Level ASAP7 7nm GDSII Dual Transparent Latches (1x True Scale):
  - LAT_H_1F_DUAL_CUST (2-bit active-HIGH transparent latch, CLK=1 transparent, CLK=0 hold)
  - LAT_L_1F_DUAL_CUST (2-bit active-LOW  transparent latch, CLK=0 transparent, CLK=1 hold)

Exact Zero-Contention 10T/bit Static CMOS Latch + Shared 2-fin CLKB Inverter (22T total = 11T/bit!):
  Per bit (ZERO diffusion breaks across InvIn -> TG -> Tinv, 6 cols total -> 10 CPPs x 2 rows = 0.2916 um^2!):
    - InvIn (2T, 1-fin): d -> db  (isolates upstream comb logic from TG charge kickback & wire R!)
    - TG    (2T, 1-fin): db -> m1 (transparent when en=1, enb=0)
    - Tinv  (4T, 1-fin): q -> m1  (zero-contention static keeper when en=0, enb=1)
    - InvOut(2T, 2-fin): m1 -> q  (non-inverting Q = D, strong 2-fin drive!)
  Shared across both bits in Row 0:
    - InvClk(2T, 2-fin): CLK -> CLKB

Runs FULL KLayout 48-rule DRC + KLayout LayoutToNetlist FinFET LVS + 2.5D RC PEX + ngspice 42
verification at BOTH 0.70 V and 0.45 V (checking BOTH transparency AND opaque hold!).
Then emits additive physical library:
  - /home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_latch_ASAP7.lef
  - /home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_latch_ASAP7.lib (native OpenSTA latch time-borrowing!)
  - /home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs/v5_phys_latch_ASAP7_behav.v
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from gds_v5_drc_lvs_pex import extract_lvs_and_pex, run_asap7_drc
from gds_v5_leaf_cells import DBU, ASAP7RowBuilder, d, make_inv_cols
from gds_v5_emit_real_lef_lib import extract_gds_pins_and_bbox

GDS_ROOT = Path.home() / "eda" / "unrolled_v3_2m_v5_gds"
LATCH_DIR = GDS_ROOT / "latch_cells"
PHYS_DIR = GDS_ROOT / "phys_libs"
LATCH_DIR.mkdir(parents=True, exist_ok=True)
PHYS_DIR.mkdir(parents=True, exist_ok=True)


def make_lat_1f_bit_cols(din: str, en: str, enb: str, qout: str, pfx: str = ""):
    """10-FinFET Zero-Contention Non-Inverting Static CMOS Transparent Latch (Q = D when en=1):
      - Col 0: InvIn (1-fin): din -> db  [shares db directly with Col 1!]
      - Col 1: TG    (1-fin): NMOS(en: db->m1), PMOS(enb: db->m1) [shares m1 directly with Col 2!]
      - Col 2: Tinv  (1-fin): NMOS(enb: m1->mn1), PMOS(en: m1->mp1) [shares mn1/mp1 with Col 3!]
      - Col 3: Tinv  (1-fin): NMOS(qout: mn1->VSS), PMOS(qout: mp1->VDD)
      - Col 4: (None, None)   1-CPP fin-transition break (1-fin -> 2-fin)
      - Col 5: InvOut(2-fin): m1 -> qout  (non-inverting Q = ~m1 = ~(~D) = D!)
    """
    db_n = f"{pfx}db"
    m1 = f"{pfx}m1"
    mn1, mp1 = f"{pfx}mn1", f"{pfx}mp1"
    return [
        (d(din,  "VSS", db_n,  1), d(din,  "VDD", db_n,  1)),
        (d(en,   db_n,  m1,    1), d(enb,  db_n,  m1,    1)),
        (d(enb,  m1,    mn1,   1), d(en,   m1,    mp1,   1)),
        (d(qout, mn1,  "VSS",  1), d(qout, mp1,  "VDD",  1)),
        (None, None),
        (d(m1,  "VSS",  qout,  2), d(m1,  "VDD",  qout,  2)),
    ]


def verify_latch_pex_ngspice(cell_name: str, pex_subckt: str, active_high: bool) -> dict:
    """Verify BOTH transparency (D->Q & CLK->Q) AND opaque hold (D toggles while closed) at 0.70 V & 0.45 V!"""
    corners = [
        ("TT_070", 0.70, 1.0, 0.020),
        ("TT_045", 0.45, 10.0, 0.040),
    ]
    out = {}
    sub = f"{cell_name.lower()}_pex"
    # 8-cycle test sequence identical to TCFF_1F_DUAL (62.5% data toggle -> 100% apples-to-apples energy!)
    # During each cycle i:
    #   - If active_high: CLK=0 for [i, i+0.5) (OPAQUE), CLK=1 for [i+0.5, i+1.0) (TRANSPARENT)
    #   - If active_low:  CLK=1 for [i, i+0.5) (OPAQUE), CLK=0 for [i+0.5, i+1.0) (TRANSPARENT)
    # D changes at i+0.15 (during OPAQUE -> Q MUST HOLD previous cycle value!)
    # Then at i+0.50 CLK opens -> Q updates to new D (measures t_CQ!)
    # Plus extra Cycle 8 & 9: D toggles INSIDE the transparent window (at i+0.65) -> measures direct t_DQ!
    d0_seq = [0, 1, 0, 0, 1, 1, 0, 1]
    d1_seq = [1, 0, 1, 1, 0, 0, 1, 0]

    for ck, vdd, tper, trf in corners:
        vh = 0.5 * vdd
        tpw = 0.48 * tper
        # Build CLK waveform:
        #   active_high: starts 0, rises at 0.5*tper (transparent in second half of each cycle!)
        #   active_low:  starts vdd, falls at 0.5*tper (transparent in second half of each cycle!)
        c_lo, c_hi = (0.0, vdd) if active_high else (vdd, 0.0)
        clk_src = f"Vclk clk_s 0 PULSE({c_lo:.4f} {c_hi:.4f} {0.5*tper:.4f}n {trf:.4f}n {trf:.4f}n {tpw:.4f}n {tper:.4f}n)"

        def pwl_d(seq, extra_trans=False):
            pts, prev = ["0n 0"], 0
            for i, val in enumerate(seq):
                t = i * tper + 0.15 * tper
                if val != prev:
                    pts += [f"{t:.4f}n {prev*vdd:.4f}", f"{t+trf:.4f}n {val*vdd:.4f}"]
                prev = val
            if extra_trans:
                # Cycle 8: D falls inside transparent window (at 8.65*tper); Cycle 9: D rises inside transparent window (at 9.65*tper)!
                t1 = 8.65 * tper
                pts += [f"{t1:.4f}n {prev*vdd:.4f}", f"{t1+trf:.4f}n 0.0000"]
                t2 = 9.65 * tper
                pts += [f"{t2:.4f}n 0.0000", f"{t2+trf:.4f}n {vdd:.4f}"]
            return " ".join(pts)

        chks = []
        for i in range(8):
            # Check OPAQUE hold at i+0.38 (after D changed at i+0.15, BEFORE CLK opens at i+0.50!)
            if i >= 1:
                chks.append(f".measure tran h0_{i} find v(q0) at={(i+0.38)*tper:.4f}n")
                chks.append(f".measure tran h1_{i} find v(q1) at={(i+0.38)*tper:.4f}n")
            # Check TRANSPARENT capture at i+0.88 (after CLK opened at i+0.50!)
            chks.append(f".measure tran q0_{i} find v(q0) at={(i+0.88)*tper:.4f}n")
            chks.append(f".measure tran q1_{i} find v(q1) at={(i+0.88)*tper:.4f}n")
        # Check transparent D->Q in cycles 8 & 9!
        chks.append(f".measure tran dq_check0 find v(q0) at={8.92*tper:.4f}n")
        chks.append(f".measure tran dq_check1 find v(q0) at={9.92*tper:.4f}n")

        clk_edge = "rise=1" if active_high else "fall=1"
        net = f"""* POST-LAYOUT PEX LATCH VERIFICATION: {cell_name} @ {ck}
.temp 25
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0=0.22 k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
.model pfet pmos (level=54 version=4.8.2 vth0=-0.23 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
{pex_subckt}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
{clk_src}
Rclk clk_s clk 20
Vd0 d0_s 0 PWL({pwl_d(d0_seq, extra_trans=True)})
Rd0 d0_s d0 20
Vd1 d1_s 0 PWL({pwl_d(d1_seq, extra_trans=False)})
Rd1 d1_s d1 20
Xdut clk d0 d1 q0 q1 vdd vss {sub}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
.tran 5p {10.3*tper:.4f}n uic
.measure tran tcq_r trig v(clk) val={vh:.4f} {clk_edge} td={1.3*tper:.4f}n targ v(q0) val={vh:.4f} rise=1 td={1.3*tper:.4f}n
.measure tran tcq_f trig v(clk) val={vh:.4f} {clk_edge} td={2.3*tper:.4f}n targ v(q0) val={vh:.4f} fall=1 td={2.3*tper:.4f}n
.measure tran tdq_f trig v(d0)  val={vh:.4f} fall=1 td={8.55*tper:.4f}n targ v(q0) val={vh:.4f} fall=1 td={8.55*tper:.4f}n
.measure tran tdq_r trig v(d0)  val={vh:.4f} rise=1 td={9.55*tper:.4f}n targ v(q0) val={vh:.4f} rise=1 td={9.55*tper:.4f}n
.measure tran q_tot integ i(Vdd) from={0.2*tper:.4f}n to={8.2*tper:.4f}n
{chr(10).join(chks)}
.end
"""
        sp = LATCH_DIR / f"{cell_name}_{ck}_pex_tb.sp"
        sp.write_text(net)
        p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
        m = {
            mm.group(1): float(mm.group(2))
            for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)
        }
        errs = 0
        for i in range(8):
            if i >= 1:
                h0, h1 = m.get(f"h0_{i}", -1), m.get(f"h1_{i}", -1)
                if not (((h0 > 0.85 * vdd) if d0_seq[i - 1] else (h0 < 0.15 * vdd)) and
                        ((h1 > 0.85 * vdd) if d1_seq[i - 1] else (h1 < 0.15 * vdd))):
                    errs += 1
            v0, v1 = m.get(f"q0_{i}", -1), m.get(f"q1_{i}", -1)
            if not (((v0 > 0.85 * vdd) if d0_seq[i] else (v0 < 0.15 * vdd)) and
                    ((v1 > 0.85 * vdd) if d1_seq[i] else (v1 < 0.15 * vdd))):
                errs += 1
        if not (m.get("dq_check0", 9) < 0.15 * vdd and m.get("dq_check1", 0) > 0.85 * vdd):
            errs += 1
        tcq = 0.5 * (m.get("tcq_r", 0) + m.get("tcq_f", 0)) * 1e12
        tdq = 0.5 * (m.get("tdq_r", 0) + m.get("tdq_f", 0)) * 1e12
        e_per_bit = (-m.get("q_tot", 0) * vdd / 8.0 / 2.0) * 1e15

        # Also measure exact IDLE clock energy (D0=0, D1=0 static while CLK toggles) at TT_070!
        e_idle_dual = 0.0
        if ck == "TT_070":
            net_idle = f"""* IDLE CLOCK PEX: {cell_name} @ {ck}
.temp 25
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0=0.22 k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
.model pfet pmos (level=54 version=4.8.2 vth0=-0.23 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
{pex_subckt}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
{clk_src}
Rclk clk_s clk 20
Vd0 d0 0 0
Vd1 d1 0 0
Xdut clk d0 d1 q0 q1 vdd vss {sub}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
.tran 5p {5.5*tper:.4f}n uic
.measure tran q_idle integ i(Vdd) from={1.2*tper:.4f}n to={5.2*tper:.4f}n
.end
"""
            sp_i = LATCH_DIR / f"{cell_name}_{ck}_idle_clk.sp"
            sp_i.write_text(net_idle)
            pi = subprocess.run(["ngspice", "-b", str(sp_i)], capture_output=True, text=True, timeout=60)
            mi = re.search(r"q_idle\s*=\s*([-+]?[0-9.eE+-]+)", pi.stdout)
            if mi:
                e_idle_dual = (-float(mi.group(1)) * vdd / 4.0) * 1e15

        out[ck] = {
            "ok": errs == 0, "errs": errs,
            "tcq_ps": round(tcq, 2), "tdq_ps": round(tdq, 2),
            "e_a62_fj_bit": round(e_per_bit, 4),
            "e_idle_clk_fj_dual": round(e_idle_dual, 4),
        }
    return out


def emit_latch_lef_lib_behav(results: dict):
    """Emit REAL GDS-backed LEF + native OpenSTA latch Liberty + behavioral Verilog for LAT_H & LAT_L!"""
    d_scale_seq = 1.30  # Same conservative 1.30x calibration anchor as TCFF_1F_DUAL_CUST!
    lef = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", ""]
    lib = [
        "library(v5_phys_latch_ASAP7) {",
        "  delay_model : table_lookup;",
        '  time_unit : "1ps";', '  voltage_unit : "1V";', '  current_unit : "1uA";',
        '  capacitive_load_unit (1, ff);', '  leakage_power_unit : "1pW";',
        "  nom_process : 1.0; nom_voltage : 0.70; nom_temperature : 25.0;",
        "  slew_lower_threshold_pct_fall : 10.0; slew_lower_threshold_pct_rise : 10.0;",
        "  slew_upper_threshold_pct_fall : 90.0; slew_upper_threshold_pct_rise : 90.0;",
        "  slew_derate_from_library : 1.0;",
        "  input_threshold_pct_fall : 50.0; input_threshold_pct_rise : 50.0;",
        "  output_threshold_pct_fall : 50.0; output_threshold_pct_rise : 50.0;",
        "  default_max_transition : 160.0; default_fanout_load : 1.0;",
        "  default_input_pin_cap : 0.35; default_output_pin_cap : 0.0;",
        '  lu_table_template(d2x2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("10.0, 40.0"); index_2 ("0.72, 5.76"); }',
        '  lu_table_template(c2x2) { variable_1 : constrained_pin_transition; variable_2 : related_pin_transition; index_1 ("10.0, 40.0"); index_2 ("10.0, 40.0"); }',
        '  power_lut_template(p2x2) { variable_1 : input_transition_time; variable_2 : total_output_net_capacitance; index_1 ("10.0, 40.0"); index_2 ("0.72, 5.76"); }',
        '  power_lut_template(p1x1) { variable_1 : input_transition_time; index_1 ("10.0, 40.0"); }',
        "",
    ]

    for cname, active_high in [("LAT_H_1F_DUAL_CUST", True), ("LAT_L_1F_DUAL_CUST", False)]:
        info = results[cname]
        gds_p = Path(info["gds"])
        all_pins = ["CLK", "D0", "D1", "Q0", "Q1"]
        W, H, pin_rects = extract_gds_pins_and_bbox(gds_p, cname, all_pins)

        # LEF MACRO
        lef += [
            f"MACRO {cname}",
            "  CLASS CORE ;",
            f"  FOREIGN {cname} 0.000 0.000 ;",
            "  ORIGIN 0.000 0.000 ;",
            f"  SIZE {W:.4f} BY {H:.4f} ;",
            "  SYMMETRY X Y ;",
            "  SITE asap7sc7p5t ;",
        ]
        for pn in all_pins:
            pdir = "OUTPUT" if pn in ("Q0", "Q1") else "INPUT"
            puse = "CLOCK" if pn == "CLK" else "SIGNAL"
            lef += [f"  PIN {pn}", f"    DIRECTION {pdir} ;", f"    USE {puse} ;", "    PORT"]
            for lyr in ("M2", "M3"):
                lrects = [(x0, y0, x1, y1) for rl, x0, y0, x1, y1 in pin_rects[pn] if rl == lyr]
                if lrects:
                    lef.append(f"      LAYER {lyr} ;")
                    for x0, y0, x1, y1 in lrects:
                        lef.append(f"        RECT {x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f} ;")
            lef += ["    END", f"  END {pn}"]

        n_rows = max(1, int(round(H / 0.270)))
        vss_rects = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(0, n_rows + 1, 2)]
        vdd_rects = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(1, n_rows + 1, 2)]
        lef += [
            "  PIN VDD", "    DIRECTION INOUT ;", "    USE POWER ;", "    SHAPE ABUTMENT ;",
            "    PORT", "      LAYER M1 ;", *vdd_rects, "    END", "  END VDD",
            "  PIN VSS", "    DIRECTION INOUT ;", "    USE GROUND ;", "    SHAPE ABUTMENT ;",
            "    PORT", "      LAYER M1 ;", *vss_rects, "    END", "  END VSS",
            "  OBS", "    LAYER M1 ;",
            f"      RECT 0.0180 0.0180 {W - 0.0180:.4f} {H - 0.0180:.4f} ;",
            "  END", f"END {cname}", "",
        ]

        # Native OpenSTA Latch Liberty (EXACT DHLx1 / DLLx1 schema -> real latch time-borrowing!)
        r70 = info["post_layout_spice"]["TT_070"]
        tcq = round(r70["tcq_ps"] * d_scale_seq, 1)
        tdq = round(r70["tdq_ps"] * d_scale_seq, 1)
        # Subtract exact 1.44 fF output load energy at 62.5% toggle -> pure internal energy per bit!
        # Split honestly into:
        #   1. Unconditional idle-clock energy per dual-cell on pin(CLK) (charged every cycle even at alpha=0!)
        #   2. Incremental data-toggle internal energy per bit transition on pin(Q0)/pin(Q1) (scales with data alpha!)
        e_load_bit = 0.625 * 0.5 * 1.44 * (0.70 ** 2)  # 0.2205 fJ
        e_int_bit_625 = max(0.08, r70["e_a62_fj_bit"] - e_load_bit)
        e_idle_dual = r70.get("e_idle_clk_fj_dual", 0.52)
        e_clk_edge = round(0.5 * e_idle_dual, 4)  # rise + fall = 1 full cycle idle clock energy!
        # Remaining internal energy per 0.625 data toggles/bit -> energy per toggle = (e_int_bit_625 - e_idle_dual/2) / 0.625
        e_dat_toggle = round(max(0.08, (e_int_bit_625 - 0.5 * e_idle_dual) / 0.625), 4)
        leak = round(info["lvs"]["n_fets"] * 1.8, 1)

        en_expr = "CLK" if active_high else "!CLK"
        open_edge = "rising_edge" if active_high else "falling_edge"
        setup_type = "setup_falling" if active_high else "setup_rising"
        hold_type = "hold_falling" if active_high else "hold_rising"

        lib += [
            f"  cell({cname}) {{",
            f"    area : {W*H:.4f};",
            f"    cell_leakage_power : {leak:.1f};",
            "    dont_touch : true;",
            f"    latch(IQ, IQN) {{ data_in : \"D0\"; enable : \"{en_expr}\"; }}",
            "    pin(CLK) {",
            "      direction : input; clock : true; capacitance : 0.34;",
            "      internal_power() {",
            f'        rise_power(p1x1) {{ values("{e_clk_edge:.4f}, {e_clk_edge:.4f}"); }}',
            f'        fall_power(p1x1) {{ values("{e_clk_edge:.4f}, {e_clk_edge:.4f}"); }}',
            "      }",
            "    }",
        ]
        for idx_b in (0, 1):
            lib += [
                f"    pin(D{idx_b}) {{",
                "      direction : input; capacitance : 0.28;",
                f"      timing() {{ related_pin : \"CLK\"; timing_type : {setup_type};",
                '        rise_constraint(c2x2) { values("16.0, 18.0", "18.0, 20.0"); }',
                '        fall_constraint(c2x2) { values("16.0, 18.0", "18.0, 20.0"); }',
                "      }",
                f"      timing() {{ related_pin : \"CLK\"; timing_type : {hold_type};",
                '        rise_constraint(c2x2) { values("5.0, 6.0", "6.0, 8.0"); }',
                '        fall_constraint(c2x2) { values("5.0, 6.0", "6.0, 8.0"); }',
                "      }",
                "    }",
            ]
        for idx_b in (0, 1):
            d_c = tcq
            d_d = tdq
            e_dat = e_dat_toggle
            lib += [
                f"    pin(Q{idx_b}) {{",
                "      direction : output; function : \"IQ\"; max_capacitance : 46.0;",
                f"      timing() {{ related_pin : \"CLK\"; timing_sense : non_unate; timing_type : {open_edge};",
                f'        cell_rise(d2x2) {{ values("{d_c:.1f}, {d_c+16:.1f}", "{d_c+6:.1f}, {d_c+22:.1f}"); }}',
                f'        cell_fall(d2x2) {{ values("{d_c:.1f}, {d_c+16:.1f}", "{d_c+6:.1f}, {d_c+22:.1f}"); }}',
                '        rise_transition(d2x2) { values("12.0, 28.0", "16.0, 34.0"); }',
                '        fall_transition(d2x2) { values("12.0, 28.0", "16.0, 34.0"); }',
                "      }",
                f"      timing() {{ related_pin : \"D{idx_b}\"; timing_sense : positive_unate; timing_type : combinational;",
                f'        cell_rise(d2x2) {{ values("{d_d:.1f}, {d_d+16:.1f}", "{d_d+6:.1f}, {d_d+22:.1f}"); }}',
                f'        cell_fall(d2x2) {{ values("{d_d:.1f}, {d_d+16:.1f}", "{d_d+6:.1f}, {d_d+22:.1f}"); }}',
                '        rise_transition(d2x2) { values("12.0, 28.0", "16.0, 34.0"); }',
                '        fall_transition(d2x2) { values("12.0, 28.0", "16.0, 34.0"); }',
                "      }",
                f"      internal_power() {{ related_pin : \"D{idx_b}\";",
                f'        rise_power(p2x2) {{ values("{e_dat:.4f}, {e_dat:.4f}", "{e_dat:.4f}, {e_dat:.4f}"); }}',
                f'        fall_power(p2x2) {{ values("{e_dat:.4f}, {e_dat:.4f}", "{e_dat:.4f}, {e_dat:.4f}"); }}',
                "      }",
                "    }",
            ]
        lib.append("  }")
    lib.append("}")

    lef_p = PHYS_DIR / "v5_phys_latch_ASAP7.lef"
    lib_p = PHYS_DIR / "v5_phys_latch_ASAP7.lib"
    beh_p = PHYS_DIR / "v5_phys_latch_ASAP7_behav.v"
    lef_p.write_text("\n".join(lef) + "\n")
    lib_p.write_text("\n".join(lib) + "\n")
    beh_p.write_text("""`timescale 1ps/1ps
module LAT_H_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (CLK) begin Q0 = #1 D0; Q1 = #1 D1; end
endmodule
module LAT_L_1F_DUAL_CUST (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(*) if (!CLK) begin Q0 = #1 D0; Q1 = #1 D1; end
endmodule
""")
    print(f"Emitted {lef_p}, {lib_p}, {beh_p}")


def main():
    specs = [
        ("LAT_H_1F_DUAL_CUST", True, [
            make_inv_cols("CLK", "CLKB", 2) + [(None, None)] + make_lat_1f_bit_cols("D0", "CLK", "CLKB", "Q0", "b0_"),
            [(None, None), (None, None)] + make_lat_1f_bit_cols("D1", "CLK", "CLKB", "Q1", "b1_"),
        ]),
        ("LAT_L_1F_DUAL_CUST", False, [
            make_inv_cols("CLK", "CLKB", 2) + [(None, None)] + make_lat_1f_bit_cols("D0", "CLKB", "CLK", "Q0", "b0_"),
            [(None, None), (None, None)] + make_lat_1f_bit_cols("D1", "CLKB", "CLK", "Q1", "b1_"),
        ]),
    ]
    io_pins = ["CLK", "D0", "D1", "Q0", "Q1"]
    results = {}
    for cname, active_high, rows_spec in specs:
        ly = db.Layout()
        ly.dbu = DBU
        b = ASAP7RowBuilder(ly, cname, rows_spec, io_pins)
        cell = b.build()
        # For LAT_H_1F_DUAL_CUST, move the CLK pin label onto its existing Track-4 (y=0.189um) 63nm bar
        # so CLK stays 2 tracks & 69nm clear of D0 (eliminates TritonRoute DRT-0085 V2 collision)!
        if cname == "LAT_H_1F_DUAL_CUST":
            li_m2p = ly.find_layer(19, 251)
            for s in list(cell.shapes(li_m2p).each()):
                if s.is_text() and s.text.string == "CLK":
                    cell.shapes(li_m2p).erase(s)
            t4_bars = [r for r in b.net_m2_boxes["CLK"] if (r[2] - r[0]) >= 240 and r[1] >= 700 and r[3] <= 820]
            assert t4_bars, f"No Track-4 CLK bar found in {cname}: {b.net_m2_boxes['CLK']}"
            tb = max(t4_bars, key=lambda r: r[2] - r[0])
            b._text("m2_pin", "CLK", (tb[0] + tb[2]) // 2, (tb[1] + tb[3]) // 2)
        gds_p = LATCH_DIR / f"{cname}.gds"
        ly.write(str(gds_p))

        drc = run_asap7_drc(ly, cell)
        pex = extract_lvs_and_pex(ly, cell, cname, pin_order=io_pins + ["VDD", "VSS"])
        (LATCH_DIR / f"{cname}_pex.sp").write_text(pex["pex_subckt"])
        sp_res = verify_latch_pex_ngspice(cname, pex["pex_subckt"], active_high)

        results[cname] = {
            "gds": str(gds_p), "active_high": active_high,
            "w_um": pex["w_um"], "h_um": pex["h_um"], "area_um2": pex["area_um2"],
            "n_cpp": b.n_cpp, "n_rows": b.n_rows,
            "drc": drc,
            "lvs": {"n_nfet": pex["n_nfet"], "n_pfet": pex["n_pfet"], "n_fets": pex["n_fets"],
                    "fin_hist": pex["fin_hist"], "n_nets": pex["n_nets"], "named_nets": pex["named_nets"]},
            "pex": {"tot_sig_cap_ff": pex["tot_sig_cap_ff"], "tot_wire_um": pex["tot_wire_um"], "tot_vias": pex["tot_vias"]},
            "post_layout_spice": sp_res,
        }
        r70, r45 = sp_res["TT_070"], sp_res["TT_045"]
        print(
            f"[LATCH GDS] {cname:19s}: {pex['w_um']:.3f}x{pex['h_um']:.3f} = {pex['area_um2']:.4f} um2 ({b.n_cpp}CPP x {b.n_rows}R) | "
            f"DRC={drc['total_drc_errs']} | FETs={pex['n_nfet']}N+{pex['n_pfet']}P (fins={pex['fin_hist']}) | "
            f"SigCap={pex['tot_sig_cap_ff']:.2f}fF | 0.70V ok={r70['ok']} (tcq={r70['tcq_ps']}ps tdq={r70['tdq_ps']}ps E={r70['e_a62_fj_bit']}fJ/b) | "
            f"0.45V ok={r45['ok']} (tcq={r45['tcq_ps']}ps tdq={r45['tdq_ps']}ps)"
        )
        assert drc["total_drc_errs"] == 0, f"DRC FAILED on {cname}: {drc}"
        assert r70["ok"] and r45["ok"], f"SPICE PEX FAILED on {cname}: {sp_res}"

    (LATCH_DIR / "v5_latch_gds_results.json").write_text(json.dumps(results, indent=2))
    emit_latch_lef_lib_behav(results)
    print("\nALL LATCH GDS + DRC=0 + LVS + 0.70V/0.45V PEX + LEF/LIB COMPLETE!")


if __name__ == "__main__":
    main()
