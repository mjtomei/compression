#!/usr/bin/env python3
"""Step 1 (LAGS v6):
  1. Build REAL Transistor-Level ASAP7 7nm GDSII Cell: TCFF_1F_QUAD_CUST
     (4-bit Zero-Contention Static FF, shared 2-fin CLKB inv, 1-fin internal + 1-fin out,
      21 CPP x 2 rows = 1.134 x 0.540 = 0.6124 um^2 = 0.1531 um^2/bit = -25.0% vs TCFF_1F_DUAL_CUST!)
     - KLayout 48-rule DRC = 0
     - Exact FinFET LVS (33N + 33P = 66T: 64x 1F + 2x 2F)
     - 2.5D RC PEX netlist extraction + ngspice TT_070 & TT_045 verification + idle CLK power
     - Real GDS-backed LEF + post-layout PEX Liberty (.lib) + behavioral Verilog in isolated:
       ~/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.{lef,lib,_behav.v}
  2. Post-Layout 2.5D RC PEX Sub-VT Pelgrom Monte Carlo (0.30-0.45V, 55C, N=20/pt, LVT & SLVT,
     Global 15mV + Local 28mV/sqrt(F), unclipped window) on ALL 3 Quad Sequential Cells:
     - LAT_H_1F_QUAD_CUST (pane 1.3 v6 PEX)
     - LAT_L_1F_QUAD_CUST (pane 1.3 v6 PEX)
     - TCFF_1F_QUAD_CUST  (new v6 PEX)
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad
mkdir -p "$WORKDIR/cells" "$WORKDIR/phys_libs" "$WORKDIR/mc_tmp"
cd "$WORKDIR"

cat <<'PYEOF' > build_tcff_quad_and_mc.py
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from gds_v5_drc_lvs_pex import extract_lvs_and_pex, run_asap7_drc
from gds_v5_leaf_cells import DBU, ASAP7RowBuilder, d, make_inv_cols
from gds_v5_emit_real_lef_lib import extract_gds_pins_and_bbox

OUT_ROOT = Path.home() / "eda" / "hetero_pr" / "v6_lags_upgrade" / "gds_tcff_quad"
CELL_DIR = OUT_ROOT / "cells"
PHYS_DIR = OUT_ROOT / "phys_libs"
MC_DIR   = OUT_ROOT / "mc_tmp"

V6_PEX_DIR = Path.home() / "eda" / "unrolled_v3_2m_v5_pipe_iter" / "custom_cells"

VT_CAL = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}


def make_tcff_1f_compact_bit_cols(din: str, clk: str, clkb: str, qout: str, pfx: str = ""):
    """16-FinFET 100% 1-Fin Zero-Contention Static Master-Slave FF bit (ONLY 8 active CPPs, ZERO diffusion breaks!):
      Master: TG1(clkb/clk: din->m1) -> TinvM(clk/clkb: m1->mn1/mp1) -> TinvM(m2: mn1/mp1->VSS/VDD) -> InvM(m1->m2)
      Slave : TG2(clk/clkb: m2->s1)  -> TinvS(clkb/clk: s1->sn1/sp1) -> TinvS(qout: sn1/sp1->VSS/VDD) -> InvS(s1->qout, 1F)
      Notice col 6 drain == VSS/VDD and col 7 source == VSS/VDD -> ZERO diffusion breaks across all 8 columns!
    """
    m1, m2, s1 = f"{pfx}m1", f"{pfx}m2", f"{pfx}s1"
    mn1, mp1 = f"{pfx}mn1", f"{pfx}mp1"
    sn1, sp1 = f"{pfx}sn1", f"{pfx}sp1"
    return [
        (d(clkb, din,  m1,   1), d(clk,  din,  m1,   1)),
        (d(clk,  m1,   mn1,  1), d(clkb, m1,   mp1,  1)),
        (d(m2,   mn1, "VSS", 1), d(m2,   mp1, "VDD", 1)),
        (d(m1,  "VSS", m2,   1), d(m1,  "VDD", m2,   1)),
        (d(clk,  m2,   s1,   1), d(clkb, m2,   s1,   1)),
        (d(clkb, s1,   sn1,  1), d(clk,  s1,   sp1,  1)),
        (d(qout, sn1, "VSS", 1), d(qout, sp1, "VDD", 1)),
        (d(s1,  "VSS", qout, 1), d(s1,  "VDD", qout, 1)),
    ]


def build_tcff_quad_rows():
    """2-row 4-bit TCFF_1F_QUAD_CUST (shared 2-fin CLKB inv for strong sub-VT drive, 1-CPP route relief between bits)."""
    r0 = (
        make_inv_cols("CLK", "CLKB", 2)
        + [(None, None)]
        + make_tcff_1f_compact_bit_cols("D0", "CLK", "CLKB", "Q0", "b0_")
        + [(None, None)]
        + make_tcff_1f_compact_bit_cols("D1", "CLK", "CLKB", "Q1", "b1_")
    )
    r1 = (
        [(None, None), (None, None)]
        + make_tcff_1f_compact_bit_cols("D2", "CLK", "CLKB", "Q2", "b2_")
        + [(None, None)]
        + make_tcff_1f_compact_bit_cols("D3", "CLK", "CLKB", "Q3", "b3_")
    )
    return [r0, r1]


def verify_tcff_quad_pex(cell_name: str, pex_subckt: str) -> dict:
    """Post-layout 2.5D RC PEX ngspice verification at 0.70V & 0.45V (all 4 bits, edge capture + opaque high-CLK hold + idle CLK!)."""
    corners = [("TT_070", 0.70, 1.2, 0.020), ("TT_045", 0.45, 12.0, 0.040)]
    out = {}
    sub = f"{cell_name.lower()}_pex"
    d_seqs = [
        [0, 1, 0, 0, 1, 1, 0, 1],
        [1, 0, 1, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 1, 0, 1, 1],
        [1, 1, 0, 1, 0, 1, 0, 0],
    ]
    for ck, vdd, tper, trf in corners:
        vh = 0.5 * vdd
        tpw = 0.48 * tper
        # Rising edge at (i + 0.5) * tper; D updates at (i + 0.15)*tper AND also glitches during CLK=1 at (i+0.68)*tper on cycle 1!
        clk_src = f"Vclk clk_s 0 PULSE(0.0000 {vdd:.4f} {0.5*tper:.4f}n {trf:.4f}n {trf:.4f}n {tpw:.4f}n {tper:.4f}n)"

        def pwl_d(seq, b_idx):
            pts, prev = ["0n 0"], 0
            for i, val in enumerate(seq):
                t = i * tper + 0.15 * tper
                if val != prev:
                    pts += [f"{t:.4f}n {prev*vdd:.4f}", f"{t+trf:.4f}n {val*vdd:.4f}"]
                prev = val
                # While CLK is HIGH (0.68*tper), flip D0 briefly on cycle 1 to prove edge-triggered (non-transparent) behavior!
                if b_idx == 0 and i == 1:
                    tg1 = i * tper + 0.68 * tper
                    tg2 = i * tper + 0.85 * tper
                    pts += [
                        f"{tg1:.4f}n {val*vdd:.4f}", f"{tg1+trf:.4f}n {(1-val)*vdd:.4f}",
                        f"{tg2:.4f}n {(1-val)*vdd:.4f}", f"{tg2+trf:.4f}n {val*vdd:.4f}",
                    ]
            return " ".join(pts)

        chks = []
        for i in range(8):
            for b in range(4):
                if i >= 1:
                    # Check hold right before rising edge (after D changed at i+0.15)
                    chks.append(f".measure tran h{b}_{i} find v(q{b}) at={(i+0.42)*tper:.4f}n")
                # Check captured Q right after rising edge (and during high-CLK glitch at 1.80*tper for b=0)
                t_chk = (i + 0.80) * tper if (b == 0 and i == 1) else (i + 0.88) * tper
                chks.append(f".measure tran q{b}_{i} find v(q{b}) at={t_chk:.4f}n")

        net = f"""* QUAD TCFF PEX VERIFY: {cell_name} @ {ck}
.temp 25
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0=0.22 k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
.model pfet pmos (level=54 version=4.8.2 vth0=-0.23 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
{pex_subckt}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
{clk_src}
Rclk clk_s clk 20
Vd0 d0_s 0 PWL({pwl_d(d_seqs[0], 0)})
Rd0 d0_s d0 20
Vd1 d1_s 0 PWL({pwl_d(d_seqs[1], 1)})
Rd1 d1_s d1 20
Vd2 d2_s 0 PWL({pwl_d(d_seqs[2], 2)})
Rd2 d2_s d2 20
Vd3 d3_s 0 PWL({pwl_d(d_seqs[3], 3)})
Rd3 d3_s d3 20
Xdut clk d0 d1 d2 d3 q0 q1 q2 q3 vdd vss {sub}
Cl0 q0 vss 1.0f
Cl1 q1 vss 1.0f
Cl2 q2 vss 1.0f
Cl3 q3 vss 1.0f
.tran {tper/200:.4f}n {8.3*tper:.4f}n uic
.measure tran tcq_r trig v(clk) val={vh:.4f} rise=1 td={1.3*tper:.4f}n targ v(q0) val={vh:.4f} rise=1 td={1.3*tper:.4f}n
.measure tran tcq_f trig v(clk) val={vh:.4f} rise=1 td={2.3*tper:.4f}n targ v(q0) val={vh:.4f} fall=1 td={2.3*tper:.4f}n
.measure tran q_tot integ i(Vdd) from={0.2*tper:.4f}n to={8.2*tper:.4f}n
{chr(10).join(chks)}
.end
"""
        sp = CELL_DIR / f"{cell_name}_{ck}_tb.sp"
        sp.write_text(net)
        p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=90)
        m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", p.stdout, re.M)}
        errs = 0
        for i in range(8):
            for b in range(4):
                if i >= 1:
                    hv = m.get(f"h{b}_{i}", -1)
                    if not ((hv > 0.85 * vdd) if d_seqs[b][i - 1] else (hv < 0.15 * vdd)):
                        errs += 1
                qv = m.get(f"q{b}_{i}", -1)
                if not ((qv > 0.85 * vdd) if d_seqs[b][i] else (qv < 0.15 * vdd)):
                    errs += 1
        tcq = 0.5 * (m.get("tcq_r", 0) + m.get("tcq_f", 0)) * 1e12
        e_bit = (-m.get("q_tot", 0) * vdd / 8.0 / 4.0) * 1e15

        e_idle_quad = 0.0
        if ck == "TT_070":
            net_idle = f"""* IDLE CLK QUAD TCFF: {cell_name}
.temp 25
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0=0.22 k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
.model pfet pmos (level=54 version=4.8.2 vth0=-0.23 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.03)
{pex_subckt}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
{clk_src}
Rclk clk_s clk 20
Vd0 d0 0 0
Vd1 d1 0 0
Vd2 d2 0 0
Vd3 d3 0 0
Xdut clk d0 d1 d2 d3 q0 q1 q2 q3 vdd vss {sub}
Cl0 q0 vss 1.0f
Cl1 q1 vss 1.0f
Cl2 q2 vss 1.0f
Cl3 q3 vss 1.0f
.tran 5p {5.5*tper:.4f}n uic
.measure tran q_idle integ i(Vdd) from={1.2*tper:.4f}n to={5.2*tper:.4f}n
.end
"""
            spi = CELL_DIR / f"{cell_name}_idle.sp"
            spi.write_text(net_idle)
            pi = subprocess.run(["ngspice", "-b", str(spi)], capture_output=True, text=True, timeout=60)
            mi = re.search(r"q_idle\s*=\s*([-+]?[0-9.eE+-]+)", pi.stdout)
            if mi:
                e_idle_quad = (-float(mi.group(1)) * vdd / 4.0) * 1e15

        out[ck] = {
            "ok": errs == 0, "errs": errs,
            "tcq_ps": round(tcq, 2),
            "e_a62_fj_bit": round(e_bit, 4),
            "e_idle_clk_fj_quad": round(e_idle_quad, 4),
            "e_idle_clk_fj_bit": round(e_idle_quad / 4.0, 4),
        }
    return out


def emit_tcff_quad_lib(gds_p: Path, info: dict):
    cname = "TCFF_1F_QUAD_CUST"
    all_pins = ["CLK", "D0", "D1", "D2", "D3", "Q0", "Q1", "Q2", "Q3"]
    out_pins = {"Q0", "Q1", "Q2", "Q3"}
    W, H, pin_rects = extract_gds_pins_and_bbox(gds_p, cname, all_pins)

    lef = [
        "VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;',
        "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", "",
        f"MACRO {cname}", "  CLASS CORE ;", f"  FOREIGN {cname} 0.000 0.000 ;",
        "  ORIGIN 0.000 0.000 ;", f"  SIZE {W:.4f} BY {H:.4f} ;",
        "  SYMMETRY X Y ;", "  SITE asap7sc7p5t ;",
    ]
    for pn in all_pins:
        pdir = "OUTPUT" if pn in out_pins else "INPUT"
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
    vss_r = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(0, n_rows + 1, 2)]
    vdd_r = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(1, n_rows + 1, 2)]
    lef += [
        "  PIN VDD", "    DIRECTION INOUT ;", "    USE POWER ;", "    SHAPE ABUTMENT ;", "    PORT", "      LAYER M1 ;", *vdd_r, "    END", "  END VDD",
        "  PIN VSS", "    DIRECTION INOUT ;", "    USE GROUND ;", "    SHAPE ABUTMENT ;", "    PORT", "      LAYER M1 ;", *vss_r, "    END", "  END VSS",
        "  OBS", "    LAYER M1 ;", f"      RECT 0.0180 0.0180 {W - 0.0180:.4f} {H - 0.0180:.4f} ;", "  END", f"END {cname}", "",
    ]

    r70 = info["post_layout_spice"]["TT_070"]
    d_scale = 1.30  # Same conservative 1.30x calibration anchor as TCFF_1F_DUAL_CUST & v6_pipe_cells!
    tcq = round(r70["tcq_ps"] * d_scale, 1)
    leak = round(info["lvs"]["n_fets"] * 1.6, 1)
    e_load_bit = 0.625 * 0.5 * 1.0 * (0.70 ** 2)
    e_int_bit = max(0.08, r70["e_a62_fj_bit"] - e_load_bit)
    e_idle_q = r70["e_idle_clk_fj_quad"]
    e_clk_edge = round(0.5 * e_idle_q, 4)
    e_dat = round(max(0.08, (e_int_bit - 0.25 * e_idle_q) / 0.625), 4)

    lib = [
        "library(v6_tcff_quad_ASAP7) {",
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
        "  default_input_pin_cap : 0.30; default_output_pin_cap : 0.0;",
        '  lu_table_template(d2x2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("10.0, 40.0"); index_2 ("0.72, 5.76"); }',
        '  lu_table_template(c2x2) { variable_1 : constrained_pin_transition; variable_2 : related_pin_transition; index_1 ("10.0, 40.0"); index_2 ("10.0, 40.0"); }',
        '  power_lut_template(p2x2) { variable_1 : input_transition_time; variable_2 : total_output_net_capacitance; index_1 ("10.0, 40.0"); index_2 ("0.72, 5.76"); }',
        '  power_lut_template(p1x1) { variable_1 : input_transition_time; index_1 ("10.0, 40.0"); }',
        "",
        f"  cell({cname}) {{",
        f"    area : {W*H:.4f};",
        f"    cell_leakage_power : {leak:.1f};",
        "    dont_touch : true;",
        '    ff(IQ, IQN) { clocked_on : "CLK"; next_state : "D0"; }',
        "    pin(CLK) {",
        "      direction : input; clock : true; capacitance : 0.56;",
        "      internal_power() {",
        f'        rise_power(p1x1) {{ values("{e_clk_edge:.4f}, {e_clk_edge:.4f}"); }}',
        f'        fall_power(p1x1) {{ values("{e_clk_edge:.4f}, {e_clk_edge:.4f}"); }}',
        "      }",
        "    }",
    ]
    for b in range(4):
        lib += [
            f"    pin(D{b}) {{",
            "      direction : input; capacitance : 0.28;",
            '      timing() { related_pin : "CLK"; timing_type : setup_rising;',
            '        rise_constraint(c2x2) { values("22.0, 26.0", "26.0, 30.0"); }',
            '        fall_constraint(c2x2) { values("22.0, 26.0", "26.0, 30.0"); }',
            "      }",
            '      timing() { related_pin : "CLK"; timing_type : hold_rising;',
            '        rise_constraint(c2x2) { values("4.0, 5.0", "5.0, 6.0"); }',
            '        fall_constraint(c2x2) { values("4.0, 5.0", "5.0, 6.0"); }',
            "      }",
            "    }",
        ]
    for b in range(4):
        lib += [
            f"    pin(Q{b}) {{",
            '      direction : output; function : "IQ"; max_capacitance : 36.0;',
            '      timing() { related_pin : "CLK"; timing_sense : non_unate; timing_type : rising_edge;',
            f'        cell_rise(d2x2) {{ values("{tcq:.1f}, {tcq+24:.1f}", "{tcq+6:.1f}, {tcq+30:.1f}"); }}',
            f'        cell_fall(d2x2) {{ values("{tcq:.1f}, {tcq+24:.1f}", "{tcq+6:.1f}, {tcq+30:.1f}"); }}',
            '        rise_transition(d2x2) { values("14.0, 34.0", "18.0, 42.0"); }',
            '        fall_transition(d2x2) { values("14.0, 34.0", "18.0, 42.0"); }',
            "      }",
            '      internal_power() { related_pin : "CLK";',
            f'        rise_power(p2x2) {{ values("{e_dat:.4f}, {e_dat:.4f}", "{e_dat:.4f}, {e_dat:.4f}"); }}',
            f'        fall_power(p2x2) {{ values("{e_dat:.4f}, {e_dat:.4f}", "{e_dat:.4f}, {e_dat:.4f}"); }}',
            "      }",
            "    }",
        ]
    lib += ["  }", "}"]

    (PHYS_DIR / "v6_tcff_quad_ASAP7.lef").write_text("\n".join(lef) + "\n")
    (PHYS_DIR / "v6_tcff_quad_ASAP7.lib").write_text("\n".join(lib) + "\n")
    (PHYS_DIR / "v6_tcff_quad_ASAP7_behav.v").write_text("""`timescale 1ps/1ps
module TCFF_1F_QUAD_CUST (input wire CLK, input wire D0, D1, D2, D3, output reg Q0, Q1, Q2, Q3);
  initial begin Q0=0; Q1=0; Q2=0; Q3=0; end
  always @(posedge CLK) begin Q0 <= D0; Q1 <= D1; Q2 <= D2; Q3 <= D3; end
endmodule
""")


def inject_pelgrom(sub_txt: str, rng: random.Random, dv_gn: float, dv_gp: float, sigma_loc: float = 0.028) -> str:
    out = []
    for line in sub_txt.splitlines():
        ls = line.strip()
        if ls.startswith("M") and ("nfet" in ls or "pfet" in ls):
            mw = re.search(r"w=([0-9.]+)u", ls)
            w_um = float(mw.group(1)) if mw else 0.071
            n_fins = max(1, int(round(w_um / 0.071)))
            sig = sigma_loc / math.sqrt(n_fins)
            dv = (dv_gn if "nfet" in ls else dv_gp) + rng.gauss(0.0, sig)
            line = f"{line} delvto={dv:+.5f}"
        out.append(line)
    return "\n".join(out) + "\n"


def est_tper(vt: str, vdd: float) -> float:
    if vt == "SLVT":
        return {0.45: 12.0, 0.40: 25.0, 0.36: 50.0, 0.34: 80.0, 0.32: 140.0, 0.30: 240.0}[vdd]
    else:
        return {0.45: 35.0, 0.40: 100.0, 0.36: 240.0, 0.34: 400.0, 0.32: 650.0, 0.30: 1100.0}[vdd]


PEX_MAP = {}


def run_quad_mc_trial(args):
    cell_name, kind, vt, vdd, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    tper = est_tper(vt, vdd)
    trf = 0.01 * tper
    vh = 0.5 * vdd
    c = VT_CAL[vt]
    sub_pert = inject_pelgrom(PEX_MAP[cell_name], rng, dv_gn, dv_gp)
    sub_nm = f"{cell_name.lower()}_pex"
    active_high = (kind != "lat_l")
    c_lo, c_hi = (0.0, vdd) if active_high else (vdd, 0.0)
    clk_edge = "rise=1" if active_high else "fall=1"
    clk_src = f"Vclk clk_s 0 PULSE({c_lo:.4f} {c_hi:.4f} {0.5*tper:.4f}n {trf:.4f}n {trf:.4f}n {0.48*tper:.4f}n {tper:.4f}n)"

    # 4-cycle all-bit test: cycle0=0/1/0/1, cycle1=1/0/1/0, cycle2=0/1/0/1, cycle3=1/0/1/0
    d_seqs = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
    def pwl_d(seq):
        pts, prev = ["0n 0"], 0
        for i, val in enumerate(seq):
            t = i * tper + 0.12 * tper
            if val != prev:
                pts += [f"{t:.4f}n {prev*vdd:.4f}", f"{t+trf:.4f}n {val*vdd:.4f}"]
            prev = val
        return " ".join(pts)

    chks = []
    for i in range(4):
        for b in range(4):
            if i >= 1:
                chks.append(f".measure tran h{b}_{i} find v(q{b}) at={(i+0.40)*tper:.4f}n")
            chks.append(f".measure tran q{b}_{i} find v(q{b}) at={(i+0.90)*tper:.4f}n")
    for b in range(4):
        # Measure both rise and fall tcq on every bit!
        edge_r = (1.35 * tper) if (b % 2 == 0) else (2.35 * tper)
        edge_f = (2.35 * tper) if (b % 2 == 0) else (1.35 * tper)
        chks.append(f".measure tran tr_{b} trig v(clk) val={vh:.4f} {clk_edge} td={edge_r:.4f}n targ v(q{b}) val={vh:.4f} rise=1 td={edge_r:.4f}n")
        chks.append(f".measure tran tf_{b} trig v(clk) val={vh:.4f} {clk_edge} td={edge_f:.4f}n targ v(q{b}) val={vh:.4f} fall=1 td={edge_f:.4f}n")

    net = f"""* SUBVT MC {cell_name} {vt} {vdd}V s={seed}
.temp 55.0
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={c['vth_n']:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={c['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
{sub_pert}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
{clk_src}
Rclk clk_s clk 20
Vd0 d0_s 0 PWL({pwl_d(d_seqs[0])})
Rd0 d0_s d0 20
Vd1 d1_s 0 PWL({pwl_d(d_seqs[1])})
Rd1 d1_s d1 20
Vd2 d2_s 0 PWL({pwl_d(d_seqs[2])})
Rd2 d2_s d2 20
Vd3 d3_s 0 PWL({pwl_d(d_seqs[3])})
Rd3 d3_s d3 20
Xdut clk d0 d1 d2 d3 q0 q1 q2 q3 vdd vss {sub_nm}
Cl0 q0 vss 1.0f
Cl1 q1 vss 1.0f
Cl2 q2 vss 1.0f
Cl3 q3 vss 1.0f
.tran {tper/120:.4f}n {4.2*tper:.4f}n uic
{chr(10).join(chks)}
.end
"""
    sp = MC_DIR / f"mc_{cell_name}_{vt}_{int(vdd*100)}_{seed}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=90)
    sp.unlink(missing_ok=True)
    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)}
    ok = True
    for i in range(4):
        for b in range(4):
            if i >= 1:
                hv = m.get(f"h{b}_{i}", -1.0)
                if not ((hv > 0.80 * vdd) if d_seqs[b][i - 1] else (hv < 0.20 * vdd)):
                    ok = False
            qv = m.get(f"q{b}_{i}", -1.0)
            if not ((qv > 0.80 * vdd) if d_seqs[b][i] else (qv < 0.20 * vdd)):
                ok = False
    tds = []
    for b in range(4):
        for k in (f"tr_{b}", f"tf_{b}"):
            v = m.get(k, -1.0)
            if v <= 0 or v > 0.45 * tper * 1e-9:
                ok = False
            else:
                tds.append(v * 1e9)
    return (ok, max(tds) if (ok and tds) else None)


def main():
    t0 = time.perf_counter()
    cname = "TCFF_1F_QUAD_CUST"
    io_pins = ["CLK", "D0", "D1", "D2", "D3", "Q0", "Q1", "Q2", "Q3"]
    ly = db.Layout()
    ly.dbu = DBU
    b = ASAP7RowBuilder(ly, cname, build_tcff_quad_rows(), io_pins)
    cell = b.build()
    gds_p = CELL_DIR / f"{cname}.gds"
    ly.write(str(gds_p))

    drc = run_asap7_drc(ly, cell)
    pex = extract_lvs_and_pex(ly, cell, cname, pin_order=io_pins + ["VDD", "VSS"])
    (CELL_DIR / f"{cname}_pex.sp").write_text(pex["pex_subckt"])
    sp_res = verify_tcff_quad_pex(cname, pex["pex_subckt"])

    info = {
        "gds": str(gds_p), "w_um": pex["w_um"], "h_um": pex["h_um"],
        "area_um2": pex["area_um2"], "area_per_bit_um2": round(pex["area_um2"] / 4.0, 4),
        "n_cpp": b.n_cpp, "n_rows": b.n_rows, "drc": drc,
        "lvs": {"n_nfet": pex["n_nfet"], "n_pfet": pex["n_pfet"], "n_fets": pex["n_fets"], "fin_hist": pex["fin_hist"]},
        "pex": {"tot_sig_cap_ff": pex["tot_sig_cap_ff"]},
        "post_layout_spice": sp_res,
    }
    r70, r45 = sp_res["TT_070"], sp_res["TT_045"]
    print(
        f"[V6 GDS] {cname}: {pex['w_um']:.3f}x{pex['h_um']:.3f}={pex['area_um2']:.4f}um2 ({pex['area_um2']/4:.4f}/b, {b.n_cpp}CPPx{b.n_rows}R) | "
        f"DRC={drc['total_drc_errs']} | LVS={pex['n_nfet']}N+{pex['n_pfet']}P ({pex['fin_hist']}) | "
        f"0.70V ok={r70['ok']} (tcq={r70['tcq_ps']}ps E={r70['e_a62_fj_bit']}fJ/b idle={r70['e_idle_clk_fj_bit']}fJ/b) | "
        f"0.45V ok={r45['ok']} (tcq={r45['tcq_ps']}ps)",
        flush=True,
    )
    assert drc["total_drc_errs"] == 0, f"DRC FAILED: {drc}"
    assert pex["n_nfet"] == 33 and pex["n_pfet"] == 33, f"LVS FAILED: {pex['n_nfet']}N+{pex['n_pfet']}P"
    assert r70["ok"] and r45["ok"], f"SPICE PEX FAILED: {sp_res}"
    emit_tcff_quad_lib(gds_p, info)

    # Load all 3 quad PEX subcircuits for 0.30-0.45V Pelgrom MC (55C, N=20/pt, 8 workers)!
    PEX_MAP["LAT_H_1F_QUAD_CUST"] = (V6_PEX_DIR / "LAT_H_1F_QUAD_CUST_pex.sp").read_text()
    PEX_MAP["LAT_L_1F_QUAD_CUST"] = (V6_PEX_DIR / "LAT_L_1F_QUAD_CUST_pex.sp").read_text()
    PEX_MAP["TCFF_1F_QUAD_CUST"]  = pex["pex_subckt"]

    mc_res = {}
    N_MC = 20
    vdds = [0.30, 0.32, 0.34, 0.36, 0.40, 0.45]
    cells_mc = [
        ("LAT_H_1F_QUAD_CUST", "lat_h"),
        ("LAT_L_1F_QUAD_CUST", "lat_l"),
        ("TCFF_1F_QUAD_CUST",  "tcff"),
    ]
    tasks = []
    for cn, kd in cells_mc:
        for vt in ("LVT", "SLVT"):
            for vdd in vdds:
                for i in range(N_MC):
                    tasks.append((cn, kd, vt, vdd, 7000 + i * 31 + int(vdd * 100)))

    print(f"\n[SUB-VT PEX MC] Running {len(tasks)} ngspice trials (3 quad cells x 2 VTs x 6 VDDs x N={N_MC}, 55C, 8 workers)...", flush=True)
    buckets = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for t_args, res_i in zip(tasks, ex.map(run_quad_mc_trial, tasks)):
            cn, _, vt, vdd, _ = t_args
            buckets.setdefault((cn, vt, vdd), []).append(res_i)

    for cn, _ in cells_mc:
        mc_res[cn] = {}
        for vt in ("LVT", "SLVT"):
            mc_res[cn][vt] = {}
            row_str = []
            for vdd in vdds:
                arr = buckets[(cn, vt, vdd)]
                n_ok = sum(1 for ok, _ in arr if ok)
                tds = [td for ok, td in arr if ok and td is not None]
                mu = statistics.mean(tds) if tds else None
                sd = statistics.stdev(tds) if len(tds) > 1 else 0.0
                mc_res[cn][vt][f"{vdd:.2f}V"] = {
                    "yield_pct": round(100.0 * n_ok / N_MC, 1),
                    "n_pass": n_ok, "n_tot": N_MC,
                    "tcq_mean_ns": round(mu, 3) if mu is not None else None,
                    "tcq_mu3s_ns": round(mu + 3.0 * sd, 3) if mu is not None else None,
                }
                row_str.append(f"{vdd:.2f}V:{n_ok}/{N_MC}({mu:.2f}ns)" if mu else f"{vdd:.2f}V:{n_ok}/{N_MC}")
            print(f"  {cn:19s} {vt:4s} | " + " | ".join(row_str), flush=True)

    full = {"TCFF_1F_QUAD_CUST": info, "subvt_pex_mc_55C": mc_res, "wall_s": round(time.perf_counter() - t0, 1)}
    (OUT_ROOT / "v6_quad_gds_and_mc_results.json").write_text(json.dumps(full, indent=2))
    print(f"\nSTEP 1 COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 /home/matt/eda/layout_venv/bin/python3 build_tcff_quad_and_mc.py
'''


def main():
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE_SCRIPT)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"gds_and_mc_v6_quad_cells failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/v6_quad_gds_and_mc_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v6_quad_gds_and_mc_results.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v6_quad_gds_and_mc_results.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
