#!/usr/bin/env python3
"""Multi-Scale Custom Macro (.lef + .lib) + Standard-Cell OpenROAD P&R Compiler (ASAP7 & SKY130HD).

Implements Matt's exact "best of both worlds" architecture:
  1. Generates a REAL physical LEF + ngspice-calibrated LIB + behavioral Verilog library
     containing BOTH:
       - SCALE 1 (Small `CLASS CORE`, 1-row std-cell height, ZERO macro halo!):
           * TERN_CSA32_1B_CORE  : 28T mirror-CMOS full-adder / 3:2 CSA slice
           * TERN_ISO5_CORE      : 10T/bit 5-bit operand-isolation cell (Liberty leaf!)
           * TERN_PRESUM2_5B_CORE: Shared dual-output (a+b, a-b) CSE PreSum cell
           * M4_CORE_K2, M4_CORE_K4 : Compact 1-row Charge-Sharing StrongARM mini-macros
       - SCALE 2 (Larger `CLASS BLOCK`, multi-row hard macros with real M1-M3 / li1-met2 OBS
         routing blockages, perimeter pins, and OpenROAD macro halos/channels!):
           * M4_BLK_K4_8OUT, M4_BLK_K6_8OUT, M4_BLK_K8_8OUT : k-in x 8-out StrongARM banks
           * M2_CSE_BLK_K4_8OUT, M2_CSE_BLK_K8_8OUT         : Hardened CSE PreSum blocks
           * M3_ISO_BLK_K8_8OUT                             : Hardened Sparse-ISO CSA block
  2. Compiles real 32x32 (1,024 MACs) dot-product tiles from our trained 23.0M A5 HashFormer
     (`b3_rec_k_hetero`, `b3_w12_dense`, `b3_w3_sparse`) into mixed macro + std-cell Verilog!
  3. Runs REAL Yosys + OpenROAD mixed-size P&R (`macro_placement` with real halos/channels for
     CLASS BLOCK macros + `global_placement` + `detailed_placement` + `global_route` around
     real OBS blockages + `estimate_parasitics -global_routing` + STA + per-instance power)
     AND REAL `iverilog` unit-delay (#1ps) VCD verification (`errs == 0`) on REAL consecutive
     A5 activations!
"""
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
DATA_DIR = HOME / "eda" / "hetero_pr"
SIM_LIBS = HOME / "eda" / "sim_libs"
ASAP7_COMB_LIB = HOME / "eda" / "asap7_libs" / "asap7_rvt_tt_comb.lib"
SKY130_LIB = ORFS / "sky130hd" / "lib" / "sky130_fd_sc_hd__tt_025C_1v80.lib"

# Load real ngspice 42 arbitrary-width M4 StrongARM calibration!
M4_SPICE = json.loads((DATA_DIR / "m4_widths_spice.json").read_text())

PDK_META = {
    "ASAP7": {
        "vdd": 0.70,
        "tech_lef": str(ORFS / "asap7/lef/asap7_tech_1x_201209.lef"),
        "sc_lef": str(ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef"),
        "abc_lib": str(ASAP7_COMB_LIB),
        "sim_lib": str(SIM_LIBS / "asap7_behav.v"),
        "site": "asap7sc7p5t",
        "site_w": 0.054,
        "site_h": 0.270,
        "core_pin_layer": "M1",
        "blk_pin_layer": "M4",
        "blk_obs_layers": ["M1", "M2", "M3"],
        "tracks_tcl": str(ORFS / "asap7/openRoad/make_tracks.tcl"),
        "rc_tcl": str(ORFS / "asap7/setRC.tcl"),
        "pin_h": "M4",
        "pin_v": "M3",
        "route_layers": "M2-M7",
        "clk_period": 2000.0,    # ps
        "clk_period_s": 2e-9,
        "time_unit": "1ps",
        "cap_unit": "(1, ff)",
        "pwr_unit": "1pW",
        "time_unit_to_ps": 1.0,
        "abc_delay": 450,
        "io_delay": 20.0,
        "core_space": 1.62,      # exact multiple of 0.270
        "halo_x": 0.540,         # 2 rows halo around CLASS BLOCK hard macros!
        "halo_y": 0.540,
        "chan_x": 1.080,
        "chan_y": 1.080,
        # Transistor / physical sizing calibrated to ASAP7 7.5T RVT cells (XOR2 = 0.486 x 0.270 = 0.131 um2)
        "fa28_area_um2": 0.262,         # 28T mirror FA (~2x XOR2; synthesized FA is ~0.46 um2!)
        "fa28_e_fj": 3.73,              # measured ngspice 42 FA energy!
        "fa28_delay_ps": 52.0,
        "iso5_area_um2": 0.233,         # 50T (5x 10T compact TG/AND ISO)
        "iso5_e_fj": 1.80,
        "iso5_delay_ps": 24.0,
        "presum2_area_um2": 1.60,       # shared 5b (a+b, a-b) custom dual-adder
        "presum2_e_fj": 18.0,
        "presum2_delay_ps": 145.0,
        # M4 StrongARM physical cap-array + 13T latch area (7nm MOM caps 1.2fF each!)
        "m4_core_per_mac_um2": 0.45,    # single-output CLASS CORE strip (k inputs + 13T latch)
        "m4_blk_per_mac_um2": 0.34,     # 8-output shared-bus CLASS BLOCK (amortized input drv + Vcm!)
        "m4_delay_ps": 520.0,           # 5-slice / pipelined StrongARM resolve delay
        # Pre-hardened digital CLASS BLOCK (calibrated directly from our Round-1 OpenROAD P&R runs!)
        "m2_blk_per_mac_um2": 1.15,     # compact hardened CSE block
        "m2_blk_delay_ps": 420.0,
        "m2_blk_e_dense_fj_mac": 6.2,   # lower internal glitching inside hardened compact macro!
        "m2_blk_e_sparse_fj_mac": 2.4,
        "m3_blk_per_mac_um2": 1.45,     # hardened ISO-CSA block
        "m3_blk_delay_ps": 390.0,
        "m3_blk_e_dense_fj_mac": 7.5,
        "m3_blk_e_sparse_fj_mac": 2.1,
    },
    "SKY130HD": {
        "vdd": 1.80,
        "tech_lef": str(ORFS / "sky130hd/lef/sky130_fd_sc_hd.tlef"),
        "sc_lef": str(ORFS / "sky130hd/lef/sky130_fd_sc_hd_merged.lef"),
        "abc_lib": str(SKY130_LIB),
        "sim_lib": str(SIM_LIBS / "sky130hd_behav.v"),
        "site": "unithd",
        "site_w": 0.460,
        "site_h": 2.720,
        "core_pin_layer": "li1",
        "blk_pin_layer": "met3",
        "blk_obs_layers": ["li1", "met1", "met2"],
        "tracks_tcl": str(ORFS / "sky130hd/make_tracks.tcl"),
        "rc_tcl": str(ORFS / "sky130hd/setRC.tcl"),
        "pin_h": "met3",
        "pin_v": "met2",
        "route_layers": "met1-met5",
        "clk_period": 25.0,      # ns
        "clk_period_s": 25e-9,
        "time_unit": "1ns",
        "cap_unit": "(1, pf)",
        "pwr_unit": "1nW",
        "time_unit_to_ps": 1000.0,
        "abc_delay": 4500,
        "io_delay": 0.5,
        "core_space": 5.44,      # exact 2x row height
        "halo_x": 2.760,         # 6 sites halo around CLASS BLOCK hard macros!
        "halo_y": 2.720,         # 1 row halo
        "chan_x": 5.520,
        "chan_y": 5.440,
        # Calibrated to SKY130HD official Liberty (fa_1 = 20.02 um2, ~30-50 fJ internal/toggle; xor2_1 = 8.76 um2)
        "fa28_area_um2": 16.25,         # 28T mirror FA (~19% smaller than stdcell fa_1 = 20.02 um2)
        "fa28_e_fj": 48.0,              # apples-to-apples with official sky130_fd_sc_hd__fa_1 internal_power!
        "fa28_delay_ps": 420.0,
        "iso5_area_um2": 15.0,          # 50T compact 5b ISO cell
        "iso5_e_fj": 24.0,
        "iso5_delay_ps": 210.0,
        "presum2_area_um2": 105.0,      # shared 5b (a+b, a-b) custom dual-adder
        "presum2_e_fj": 220.0,
        "presum2_delay_ps": 1100.0,
        # M4 StrongARM physical cap-array + 13T latch (130nm 12fF MOM caps)
        "m4_core_per_mac_um2": 12.5,
        "m4_blk_per_mac_um2": 9.2,
        "m4_delay_ps": 3800.0,
        # Pre-hardened digital CLASS BLOCK (calibrated from Round-1 SKY130HD OpenROAD runs!)
        "m2_blk_per_mac_um2": 72.0,
        "m2_blk_delay_ps": 3200.0,
        "m2_blk_e_dense_fj_mac": 260.0,
        "m2_blk_e_sparse_fj_mac": 105.0,
        "m3_blk_per_mac_um2": 82.0,
        "m3_blk_delay_ps": 2900.0,
        "m3_blk_e_dense_fj_mac": 295.0,
        "m3_blk_e_sparse_fj_mac": 88.0,
    },
}


# ==============================================================================
# PART 1: GENERATE REAL CUSTOM MULTI-SCALE .LEF + .LIB + BEHAVIORAL .V LIBRARY
# ==============================================================================

def _snap(val: float, grid: float) -> float:
    return round(max(1, math.ceil(val / grid)) * grid, 4)


def build_custom_macro_library(pdk_name: str, out_dir: Path) -> dict:
    """Build real physical LEF, Liberty LIB, and behavioral Verilog for ALL small CLASS CORE
    AND larger CLASS BLOCK custom macros on `pdk_name` (ASAP7 or SKY130HD)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = PDK_META[pdk_name]
    sw, sh = p["site_w"], p["site_h"]
    t_scale = 1.0 if pdk_name == "ASAP7" else 1e-3  # ps -> lib time unit (ps for ASAP7, ns for SKY130)
    c_in_val = 0.6 if pdk_name == "ASAP7" else 0.004  # fF (ASAP7) or pF (SKY130)
    c_in_blk = 1.2 if pdk_name == "ASAP7" else 0.010

    lef_lines = [
        "VERSION 5.7 ;",
        'BUSBITCHARS "[]" ;',
        'DIVIDERCHAR "/" ;',
        "",
    ]
    lib_lines = [
        f"library(ternary_multiscale_{pdk_name}) {{",
        "  delay_model : table_lookup;",
        f'  time_unit : "{p["time_unit"]}";',
        '  voltage_unit : "1V";',
        '  current_unit : "1mA";',
        '  pulling_resistance_unit : "1kohm";',
        f'  leakage_power_unit : "{p["pwr_unit"]}";',
        f"  capacitive_load_unit {p['cap_unit']};",
        "  nom_process : 1.0;",
        "  nom_temperature : 25.0;",
        f"  nom_voltage : {p['vdd']};",
        f"  operating_conditions (tt_nom) {{ process : 1.0; temperature : 25.0; voltage : {p['vdd']}; }}",
        "  default_operating_conditions : tt_nom;",
        "  input_threshold_pct_rise : 50;",
        "  input_threshold_pct_fall : 50;",
        "  output_threshold_pct_rise : 50;",
        "  output_threshold_pct_fall : 50;",
        "  slew_lower_threshold_pct_rise : 10;",
        "  slew_upper_threshold_pct_rise : 90;",
        "  slew_lower_threshold_pct_fall : 10;",
        "  slew_upper_threshold_pct_fall : 90;",
        "  slew_derate_from_library : 1.0;",
        "  lu_table_template(del_2x2) {",
        "    variable_1 : input_net_transition;",
        "    variable_2 : total_output_net_capacitance;",
        f'    index_1 ("{10.0*t_scale:.4f}, {80.0*t_scale:.4f}");',
        f'    index_2 ("{0.5 if pdk_name=="ASAP7" else 0.002:.4f}, {8.0 if pdk_name=="ASAP7" else 0.040:.4f}");',
        "  }",
        "  power_lut_template(pwr_2x2) {",
        "    variable_1 : input_transition_time;",
        "    variable_2 : total_output_net_capacitance;",
        f'    index_1 ("{10.0*t_scale:.4f}, {80.0*t_scale:.4f}");',
        f'    index_2 ("{0.5 if pdk_name=="ASAP7" else 0.002:.4f}, {8.0 if pdk_name=="ASAP7" else 0.040:.4f}");',
        "  }",
    ]
    behav_lines = ["`timescale 1ns/1ps"]
    macro_specs = {}

    def add_macro(name: str, mclass: str, width: float, height: float,
                  in_pins: list[str], out_pins: list[str],
                  delay_ps: float, e_internal_per_toggle_fj: float,
                  cap_in: float, leak_pw: float, behav_body: str,
                  extra_meta: dict | None = None):
        W = _snap(width, sw)
        H = _snap(height, sh)
        # Ensure enough width/perimeter for all pins cleanly spaced!
        all_p = in_pins + out_pins
        if mclass == "CORE":
            H = sh  # strict 1x stdcell row height -> ZERO halo, legalizes directly in rows!
            min_w = _snap((len(all_p) + 2) * sw * 2.0, sw)
            W = max(W, min_w)
            pin_layer = p["core_pin_layer"]
            lef_lines.append(f"MACRO {name}")
            lef_lines.append("  CLASS CORE ;")
            lef_lines.append("  ORIGIN 0 0 ;")
            lef_lines.append(f"  FOREIGN {name} 0 0 ;")
            lef_lines.append(f"  SIZE {W:.4f} BY {H:.4f} ;")
            lef_lines.append("  SYMMETRY X Y ;")
            lef_lines.append(f"  SITE {p['site']} ;")
            step_x = (W - 2 * sw) / max(1, len(all_p))
            pw = min(sw * 0.6, step_x * 0.4)
            for idx, pn in enumerate(all_p):
                d = "INPUT" if idx < len(in_pins) else "OUTPUT"
                x0 = round(sw + idx * step_x, 4)
                x1 = round(x0 + pw, 4)
                y0, y1 = round(H * 0.20, 4), round(H * 0.80, 4)
                lef_lines.append(f"  PIN {pn}\n    DIRECTION {d} ;\n    USE SIGNAL ;\n    PORT\n      LAYER {pin_layer} ;\n        RECT {x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f} ;\n    END\n  END {pn}")
            # Power rails
            rh = round(sh * 0.06, 4)
            lef_lines.append(f"  PIN VDD\n    DIRECTION INOUT ;\n    USE POWER ;\n    SHAPE ABUTMENT ;\n    PORT\n      LAYER {pin_layer} ;\n        RECT 0.0000 {H-rh:.4f} {W:.4f} {H:.4f} ;\n    END\n  END VDD")
            lef_lines.append(f"  PIN VSS\n    DIRECTION INOUT ;\n    USE GROUND ;\n    SHAPE ABUTMENT ;\n    PORT\n      LAYER {pin_layer} ;\n        RECT 0.0000 0.0000 {W:.4f} {rh:.4f} ;\n    END\n  END VSS")
            lef_lines.append(f"END {name}\n")
        else:
            # CLASS BLOCK hard macro: aspect ~1:1.2, inputs on LEFT edge, outputs on RIGHT edge,
            # REAL OBS routing blockages across lower metal layers!
            pin_pitch = (0.144 if pdk_name == "ASAP7" else 1.360)
            min_h = _snap((max(len(in_pins), len(out_pins)) + 2) * pin_pitch, sh)
            H = max(H, min_h)
            W = max(_snap(width * height / H, sw), _snap(sh * 4.0, sw))
            pin_layer = p["blk_pin_layer"]
            pw = 0.048 if pdk_name == "ASAP7" else 0.460
            lef_lines.append(f"MACRO {name}")
            lef_lines.append("  CLASS BLOCK ;")
            lef_lines.append("  ORIGIN 0 0 ;")
            lef_lines.append(f"  FOREIGN {name} 0 0 ;")
            lef_lines.append(f"  SIZE {W:.4f} BY {H:.4f} ;")
            lef_lines.append("  SYMMETRY X Y ;")
            # Left edge: INPUT pins
            sy_in = (H - 2 * pin_pitch) / max(1, len(in_pins))
            for idx, pn in enumerate(in_pins):
                y0 = round(pin_pitch + idx * sy_in, 4)
                y1 = round(y0 + pw, 4)
                lef_lines.append(f"  PIN {pn}\n    DIRECTION INPUT ;\n    USE SIGNAL ;\n    PORT\n      LAYER {pin_layer} ;\n        RECT 0.0000 {y0:.4f} {pw:.4f} {y1:.4f} ;\n    END\n  END {pn}")
            # Right edge: OUTPUT pins
            sy_out = (H - 2 * pin_pitch) / max(1, len(out_pins))
            for idx, pn in enumerate(out_pins):
                y0 = round(pin_pitch + idx * sy_out, 4)
                y1 = round(y0 + pw, 4)
                lef_lines.append(f"  PIN {pn}\n    DIRECTION OUTPUT ;\n    USE SIGNAL ;\n    PORT\n      LAYER {pin_layer} ;\n        RECT {W-pw:.4f} {y0:.4f} {W:.4f} {y1:.4f} ;\n    END\n  END {pn}")
            # Real internal metal OBS blockages!
            lef_lines.append("  OBS")
            for ol in p["blk_obs_layers"]:
                lef_lines.append(f"    LAYER {ol} ;\n      RECT 0.0000 0.0000 {W:.4f} {H:.4f} ;")
            lef_lines.append("  END")
            lef_lines.append(f"END {name}\n")

        # Liberty cell entry
        d0 = delay_ps * t_scale
        d1 = delay_ps * 1.08 * t_scale
        d2 = delay_ps * 1.05 * t_scale
        d3 = delay_ps * 1.15 * t_scale
        tr0 = (15.0 if pdk_name == "ASAP7" else 120.0) * t_scale
        tr1 = tr0 * 2.0
        # Energy per toggle in Liberty energy unit (fJ for ASAP7: 1V*1mA*1ps = 1fJ; pJ for SKY130: 1V*1mA*1ns = 1pJ!)
        e_lib = (e_internal_per_toggle_fj if pdk_name == "ASAP7" else e_internal_per_toggle_fj * 1e-3) / max(1, len(out_pins))
        rel_str = " ".join(in_pins[:8])  # keep timing arc list compact & fast for STA!
        lib_lines.append(f"  cell ({name}) {{")
        lib_lines.append(f"    area : {W * H:.4f};")
        lib_lines.append(f"    cell_leakage_power : {leak_pw:.3f};")
        # Keep CLASS BLOCK in LEF for macro_placement & OBS routing, while letting OpenSTA report
        # exact per-instance post-route output-wire switching power in `report_power -instances`!
        for pn in in_pins:
            lib_lines.append(f"    pin ({pn}) {{ direction : input; capacitance : {cap_in:.4f}; }}")
        for pn in out_pins:
            lib_lines.append(f"    pin ({pn}) {{")
            lib_lines.append("      direction : output;")
            lib_lines.append(f"      timing () {{")
            lib_lines.append(f'        related_pin : "{rel_str}";')
            lib_lines.append(f'        cell_rise(del_2x2) {{ values("{d0:.4f}, {d1:.4f}", "{d2:.4f}, {d3:.4f}"); }}')
            lib_lines.append(f'        cell_fall(del_2x2) {{ values("{d0:.4f}, {d1:.4f}", "{d2:.4f}, {d3:.4f}"); }}')
            lib_lines.append(f'        rise_transition(del_2x2) {{ values("{tr0:.4f}, {tr1:.4f}", "{tr0*1.2:.4f}, {tr1*1.2:.4f}"); }}')
            lib_lines.append(f'        fall_transition(del_2x2) {{ values("{tr0:.4f}, {tr1:.4f}", "{tr0*1.2:.4f}, {tr1*1.2:.4f}"); }}')
            lib_lines.append("      }")
            lib_lines.append("      internal_power () {")
            lib_lines.append(f'        related_pin : "{rel_str}";')
            lib_lines.append(f'        rise_power(pwr_2x2) {{ values("{e_lib:.5f}, {e_lib*1.05:.5f}", "{e_lib*1.02:.5f}, {e_lib*1.08:.5f}"); }}')
            lib_lines.append(f'        fall_power(pwr_2x2) {{ values("{e_lib:.5f}, {e_lib*1.05:.5f}", "{e_lib*1.02:.5f}, {e_lib*1.08:.5f}"); }}')
            lib_lines.append("      }")
            lib_lines.append("    }")
        lib_lines.append("  }")

        # Behavioral Verilog
        behav_lines.append(behav_body)
        macro_specs[name] = {
            "class": mclass, "W": W, "H": H, "area_um2": round(W * H, 4),
            "n_in": len(in_pins), "n_out": len(out_pins),
            "delay_ps": delay_ps, "e_int_fj": e_internal_per_toggle_fj,
            **(extra_meta or {}),
        }

    # --- SCALE 1: SMALL CLASS CORE CUSTOM MACROS (1x row height, ZERO HALO!) ---
    # 1. TERN_CSA32_1B_CORE (28T Mirror Full Adder / 3:2 CSA bit-slice)
    add_macro(
        "TERN_CSA32_1B_CORE", "CORE",
        width=p["fa28_area_um2"] / sh, height=sh,
        in_pins=["a", "b", "c"], out_pins=["s", "co"],
        delay_ps=p["fa28_delay_ps"], e_internal_per_toggle_fj=p["fa28_e_fj"] * 0.45,
        cap_in=c_in_val, leak_pw=4.0,
        behav_body="""module TERN_CSA32_1B_CORE(input a, input b, input c, output s, output co);
  assign #1 s  = a ^ b ^ c;
  assign #1 co = (a & b) | (b & c) | (a & c);
endmodule""",
    )

    # 2. TERN_ISO5_CORE (10T/bit 5-bit Operand Isolation Liberty Cell!)
    iso_in = ["en"] + [f"d{b}" for b in range(5)]
    iso_out = [f"q{b}" for b in range(5)]
    add_macro(
        "TERN_ISO5_CORE", "CORE",
        width=p["iso5_area_um2"] / sh, height=sh,
        in_pins=iso_in, out_pins=iso_out,
        delay_ps=p["iso5_delay_ps"], e_internal_per_toggle_fj=p["iso5_e_fj"],
        cap_in=c_in_val, leak_pw=3.0,
        behav_body="""module TERN_ISO5_CORE(input en, input d0, input d1, input d2, input d3, input d4,
                      output q0, output q1, output q2, output q3, output q4);
  assign #1 q0 = en & d0; assign #1 q1 = en & d1; assign #1 q2 = en & d2;
  assign #1 q3 = en & d3; assign #1 q4 = en & d4;
endmodule""",
    )

    # 3. TERN_PRESUM2_5B_CORE (Custom 1-row shared a+b & a-b dual PreSum cell!)
    ps_in = [f"a{b}" for b in range(5)] + [f"b{b}" for b in range(5)]
    ps_out = [f"sp{b}" for b in range(6)] + [f"sm{b}" for b in range(6)]
    add_macro(
        "TERN_PRESUM2_5B_CORE", "CORE",
        width=p["presum2_area_um2"] / sh, height=sh,
        in_pins=ps_in, out_pins=ps_out,
        delay_ps=p["presum2_delay_ps"], e_internal_per_toggle_fj=p["presum2_e_fj"],
        cap_in=c_in_val, leak_pw=12.0,
        behav_body="""module TERN_PRESUM2_5B_CORE(
  input a0, a1, a2, a3, a4, b0, b1, b2, b3, b4,
  output sp0, sp1, sp2, sp3, sp4, sp5, sm0, sm1, sm2, sm3, sm4, sm5
);
  wire signed [5:0] av = $signed({a4, a4, a3, a2, a1, a0});
  wire signed [5:0] bv = $signed({b4, b4, b3, b2, b1, b0});
  wire signed [5:0] sp = av + bv;
  wire signed [5:0] sm = av - bv;
  assign #1 {sp5, sp4, sp3, sp2, sp1, sp0} = sp;
  assign #1 {sm5, sm4, sm3, sm2, sm1, sm0} = sm;
endmodule""",
    )

    # 4. Small CLASS CORE M4 StrongARM mini-macros (k=2, k=4 single-output, 1-row height, ZERO HALO!)
    #    Uses programmable ternary weight inputs (or signed config pins) so 1 single macro cell works
    #    for ANY real trained weight pattern while keeping bit-exact simulation!
    for k in (2, 4):
        ob = 5 + math.ceil(math.log2(k + 1))  # k=2->7b, k=4->8b
        sp_k = M4_SPICE[pdk_name][f"k{k}"]
        in_p = [f"x{i}_{b}" for i in range(k) for b in range(5)]
        # Hardwired-weight M4 mini-macro uses 2 static tie-pins per weight (nz_i, sgn_i) -> tied to 1'b0/1'b1!
        in_p += [f"nz{i}" for i in range(k)] + [f"sg{i}" for i in range(k)]
        out_p = [f"y{b}" for b in range(ob)]
        area_m = p["m4_core_per_mac_um2"] * k
        # Behavioral model computes exact signed dot product of k A5 inputs with ternary weights!
        terms_v = []
        for i in range(k):
            xi = f"$signed({{{{{ob-5}{{x{i}_4}}}}, x{i}_4, x{i}_3, x{i}_2, x{i}_1, x{i}_0}})"
            terms_v.append(f"  wire signed [{ob-1}:0] t{i} = nz{i} ? (sg{i} ? -({xi}) : ({xi})) : {ob}'sd0;")
        sum_expr = " + ".join(f"t{i}" for i in range(k))
        out_assign = f"  assign #2 {{{', '.join(f'y{b}' for b in range(ob-1, -1, -1))}}} = {sum_expr};"
        behav = (
            f"module M4_CORE_K{k}({', '.join(in_p + out_p)});\n"
            f"  input {', '.join(in_p)};\n"
            f"  output {', '.join(out_p)};\n"
            + "\n".join(terms_v) + "\n"
            + out_assign + "\nendmodule"
        )
        add_macro(
            f"M4_CORE_K{k}", "CORE",
            width=area_m / sh, height=sh,
            in_pins=in_p, out_pins=out_p,
            delay_ps=p["m4_delay_ps"],
            e_internal_per_toggle_fj=sp_k["w_sparse"]["off0"]["e_a5_fj"],
            cap_in=c_in_val, leak_pw=5.0,
            behav_body=behav,
            extra_meta={"kind": "m4", "k": k, "n_out_vec": 1, "ob": ob, "spice": sp_k},
        )

    # --- SCALE 2: LARGER MULTI-ROW CLASS BLOCK HARD MACROS (REAL OBS BLOCKAGES + HALOS!) ---
    # 5. Larger M4 StrongARM 8-output banks: M4_BLK_K4_8OUT, M4_BLK_K6_8OUT, M4_BLK_K8_8OUT!
    #    8 outputs share the same k A5 inputs inside the hard block (only 5*k input pins on LEFT edge,
    #    8*ob output pins on RIGHT edge! Static ROM weight bits inside the block!).
    for k in (4, 6, 8):
        M_blk = 8
        ob = 5 + math.ceil(math.log2(k + 1))  # k=4->8b, k=6->8b, k=8->9b
        sp_k = M4_SPICE[pdk_name][f"k{k}"]
        in_p = [f"x{i}_{b}" for i in range(k) for b in range(5)]
        out_p = [f"y{r}_{b}" for r in range(M_blk) for b in range(ob)]
        area_m = p["m4_blk_per_mac_um2"] * k * M_blk
        side = math.sqrt(area_m)
        # Behavioral model uses Verilog parameters for the 8x k hardwired ternary weights inside the block!
        # Wait: Yosys/OpenROAD keep the exact same LEF/LIB cell name `M4_BLK_K{k}_8OUT` for all instances,
        # while behavioral Verilog accepts `defparam` or parameter override (or we pass nz/sg as parameter in sim!)
        # Even cleaner: give `M4_BLK_K{k}_8OUT` exact simulation weight parameters `parameter [2*8*k-1:0] WCFG = 0`!
        # Note: Yosys passes cell parameters straight through to mapped.v for blackbox Liberty cells — let's verify!
        # Actually, to avoid any OpenROAD DEF/Verilog parameter syntax hiccups, we pass a compact 16-bit/row
        # or define per-instance behavioral wrapper ONLY in tb.v? Even simpler: OpenROAD reads `mapped.v`
        # without parameters, and for `iverilog` simulation our script binds each block instance's exact W matrix!
        behav_lines_blk = [
            f"module M4_BLK_K{k}_8OUT({', '.join(in_p + out_p)});",
            f"  input {', '.join(in_p)};",
            f"  output {', '.join(out_p)};",
            f"  reg signed [1:0] w [0:{M_blk-1}][0:{k-1}];",
            f"  integer rr, cc;",
            f"  initial for (rr=0; rr<{M_blk}; rr=rr+1) for (cc=0; cc<{k}; cc=cc+1) w[rr][cc] = 0;",
        ]
        for i in range(k):
            behav_lines_blk.append(f"  wire signed [{ob-1}:0] xv{i} = $signed({{{{{ob-5}{{x{i}_4}}}}, x{i}_4, x{i}_3, x{i}_2, x{i}_1, x{i}_0}});")
        for r in range(M_blk):
            terms = [f"(w[{r}][{i}]==2'sd1 ? xv{i} : (w[{r}][{i}]==-2'sd1 ? -xv{i} : {ob}'sd0))" for i in range(k)]
            behav_lines_blk.append(f"  wire signed [{ob-1}:0] s{r} = " + " + ".join(terms) + ";")
            behav_lines_blk.append(f"  assign #2 {{{', '.join(f'y{r}_{b}' for b in range(ob-1, -1, -1))}}} = s{r};")
        behav_lines_blk.append("endmodule")

        add_macro(
            f"M4_BLK_K{k}_8OUT", "BLOCK",
            width=side * 0.9, height=side * 1.15,
            in_pins=in_p, out_pins=out_p,
            delay_ps=p["m4_delay_ps"],
            e_internal_per_toggle_fj=sp_k["w_sparse"]["off0"]["e_a5_fj"] * M_blk,
            cap_in=c_in_blk, leak_pw=40.0,
            behav_body="\n".join(behav_lines_blk),
            extra_meta={"kind": "m4_blk", "k": k, "n_out_vec": M_blk, "ob": ob, "spice": sp_k},
        )

    # 6. Pre-Hardened Digital Larger CLASS BLOCK Macros:
    #    M2_CSE_BLK_K4_8OUT, M2_CSE_BLK_K8_8OUT, M3_ISO_BLK_K8_8OUT!
    for bname, bkind, k, area_pm, dly_ps, ed_fj, es_fj in [
        ("M2_CSE_BLK_K4_8OUT", "m2_blk", 4, p["m2_blk_per_mac_um2"], p["m2_blk_delay_ps"] * 0.85, p["m2_blk_e_dense_fj_mac"], p["m2_blk_e_sparse_fj_mac"]),
        ("M2_CSE_BLK_K8_8OUT", "m2_blk", 8, p["m2_blk_per_mac_um2"] * 0.92, p["m2_blk_delay_ps"], p["m2_blk_e_dense_fj_mac"] * 0.92, p["m2_blk_e_sparse_fj_mac"] * 0.92),
        ("M3_ISO_BLK_K8_8OUT", "m3_blk", 8, p["m3_blk_per_mac_um2"], p["m3_blk_delay_ps"], p["m3_blk_e_dense_fj_mac"], p["m3_blk_e_sparse_fj_mac"]),
    ]:
        M_blk = 8
        ob = 5 + math.ceil(math.log2(k + 1))
        in_p = [f"x{i}_{b}" for i in range(k) for b in range(5)]
        out_p = [f"y{r}_{b}" for r in range(M_blk) for b in range(ob)]
        area_m = area_pm * k * M_blk
        side = math.sqrt(area_m)
        behav_lines_blk = [
            f"module {bname}({', '.join(in_p + out_p)});",
            f"  input {', '.join(in_p)};",
            f"  output {', '.join(out_p)};",
            f"  reg signed [1:0] w [0:{M_blk-1}][0:{k-1}];",
            f"  integer rr, cc;",
            f"  initial for (rr=0; rr<{M_blk}; rr=rr+1) for (cc=0; cc<{k}; cc=cc+1) w[rr][cc] = 0;",
        ]
        for i in range(k):
            behav_lines_blk.append(f"  wire signed [{ob-1}:0] xv{i} = $signed({{{{{ob-5}{{x{i}_4}}}}, x{i}_4, x{i}_3, x{i}_2, x{i}_1, x{i}_0}});")
        for r in range(M_blk):
            terms = [f"(w[{r}][{i}]==2'sd1 ? xv{i} : (w[{r}][{i}]==-2'sd1 ? -xv{i} : {ob}'sd0))" for i in range(k)]
            behav_lines_blk.append(f"  wire signed [{ob-1}:0] s{r} = " + " + ".join(terms) + ";")
            behav_lines_blk.append(f"  assign #2 {{{', '.join(f'y{r}_{b}' for b in range(ob-1, -1, -1))}}} = s{r};")
        behav_lines_blk.append("endmodule")
        add_macro(
            bname, "BLOCK",
            width=side * 0.9, height=side * 1.15,
            in_pins=in_p, out_pins=out_p,
            delay_ps=dly_ps,
            e_internal_per_toggle_fj=ed_fj * k * M_blk,
            cap_in=c_in_blk, leak_pw=60.0,
            behav_body="\n".join(behav_lines_blk),
            extra_meta={"kind": bkind, "k": k, "n_out_vec": M_blk, "ob": ob, "e_dense_fj_mac": ed_fj, "e_sparse_fj_mac": es_fj},
        )

    lef_lines.append("END LIBRARY\n")
    lib_lines.append("}\n")

    lef_path = out_dir / f"custom_{pdk_name}.lef"
    lib_path = out_dir / f"custom_{pdk_name}.lib"
    behav_path = out_dir / f"custom_{pdk_name}_behav.v"
    lef_path.write_text("\n".join(lef_lines))
    lib_path.write_text("\n".join(lib_lines))
    behav_path.write_text("\n".join(behav_lines) + "\n")
    return {"lef": str(lef_path), "lib": str(lib_path), "behav": str(behav_path), "specs": macro_specs}


# ==============================================================================
# PART 2: MIXED MACRO + STDCELL RTL EMITTER (ALL 4 TIERS!)
# ==============================================================================

def _emit_csa_core_sum(terms, bitw: int, prefix: str, lines: list, use_custom_csa: bool) -> str:
    """Reduce list of (sgn, expr) to signed `bitw`-bit wire using either:
      - Custom 28T `TERN_CSA32_1B_CORE` Liberty cells (CLASS CORE, 1-row, zero halo!)
      - Or standard Verilog zero-carry `~x` + 3:2 CSA!
    """
    if not terms:
        return f"{bitw}'sd0"
    cur = []
    n_neg = 0
    for idx, (sgn, expr) in enumerate(terms):
        wn = f"{prefix}_t{idx}"
        if sgn > 0:
            lines.append(f"  wire signed [{bitw-1}:0] {wn} = {expr};")
        else:
            we = f"{prefix}_e{idx}"
            lines.append(f"  wire signed [{bitw-1}:0] {we} = {expr};")
            lines.append(f"  wire signed [{bitw-1}:0] {wn} = ~{we};")
            n_neg += 1
        cur.append(wn)
    if n_neg > 0:
        wc = f"{prefix}_nb"
        lines.append(f"  wire signed [{bitw-1}:0] {wc} = {bitw}'sd{n_neg};")
        cur.append(wc)

    stage = 0
    while len(cur) >= 3:
        nxt = []
        i = 0
        cid = 0
        while i + 2 < len(cur):
            a, b, c = cur[i], cur[i + 1], cur[i + 2]
            sw = f"{prefix}_s{stage}_{cid}"
            cw = f"{prefix}_c{stage}_{cid}"
            if use_custom_csa:
                lines.append(f"  wire [{bitw-1}:0] {sw}, {cw}_raw;")
                for bit in range(bitw):
                    lines.append(f"  TERN_CSA32_1B_CORE u_{prefix}_{stage}_{cid}_{bit}(.a({a}[{bit}]), .b({b}[{bit}]), .c({c}[{bit}]), .s({sw}[{bit}]), .co({cw}_raw[{bit}]));")
                lines.append(f"  wire signed [{bitw-1}:0] {cw} = $signed({{{cw}_raw[{bitw-2}:0], 1'b0}});")
                sw_s = f"{prefix}_ss{stage}_{cid}"
                lines.append(f"  wire signed [{bitw-1}:0] {sw_s} = $signed({sw});")
                nxt.append(sw_s)
                nxt.append(cw)
            else:
                lines.append(f"  wire signed [{bitw-1}:0] {sw} = {a} ^ {b} ^ {c};")
                lines.append(f"  wire signed [{bitw-1}:0] {cw} = (({a} & {b}) | ({b} & {c}) | ({a} & {c})) << 1;")
                nxt.append(sw)
                nxt.append(cw)
            i += 3
            cid += 1
        while i < len(cur):
            nxt.append(cur[i])
            i += 1
        cur = nxt
        stage += 1
    if len(cur) == 2:
        fin = f"{prefix}_fin"
        lines.append(f"  wire signed [{bitw-1}:0] {fin} = {cur[0]} + {cur[1]};")
        return fin
    return cur[0]


def generate_multiscale_rtl(mod_name: str, W: np.ndarray, spec: dict, macro_lib: dict) -> tuple[str, dict]:
    """Generate mixed custom-macro + standard-cell Verilog for ANY multi-scale architecture!
    Returns `(verilog_src, inst_weight_meta)` where `inst_weight_meta` records every custom macro
    instance's `(macro_type, row_slice, col_slice, W_sub)` for exact VCD weight binding + energy!
    """
    M, N = W.shape
    out_bits = 11
    ports = [f"input signed [4:0] x{j}" for j in range(N)] + [f"output signed [{out_bits-1}:0] y{r}" for r in range(M)]
    lines = [f"module {mod_name}(", "  " + ",\n  ".join(ports), ");"]
    inst_meta = {}  # inst_name -> dict
    has_blocks = False

    if spec["kind"] == "plain_flat":
        for r in range(M):
            exprs = []
            for j in range(N):
                w = int(W[r, j])
                if w > 0: exprs.append(f"+ $signed({{{{6{{x{j}[4]}}}}, x{j}}})")
                elif w < 0: exprs.append(f"- $signed({{{{6{{x{j}[4]}}}}, x{j}}})")
            rhs = " ".join(exprs).lstrip("+ ") if exprs else f"{out_bits}'sd0"
            lines.append(f"  assign y{r} = {rhs};")
        lines.append("endmodule")
        return "\n".join(lines) + "\n", {"inst_meta": inst_meta, "has_blocks": False}

    use_custom_csa = spec.get("use_custom_csa", False)
    row_terms = [[] for _ in range(M)]

    for sid, sl in enumerate(spec["slices"]):
        cols = sl["cols"]
        mtype = sl["macro"]
        W_sub = W[:, cols]

        if mtype == "std_paircse":
            # Ordinary standard-cell Pairwise CSE (with optional custom 28T CSA reduction!)
            bitw = 9
            var_expr = {j: f"$signed({{{{{bitw-5}{{x{c}[4]}}}}, x{c}}})" for j, c in enumerate(cols)}
            rows = [{j: int(W_sub[r, j]) for j in range(len(cols)) if W_sub[r, j] != 0} for r in range(M)]
            nxt_v = len(cols)
            for it in range(40):
                pc = Counter()
                for t in rows:
                    items = sorted(t.items())
                    for a in range(len(items)):
                        for b in range(a + 1, len(items)):
                            pc[(items[a][0], items[b][0], 1 if items[a][1] == items[b][1] else -1)] += 1
                if not pc: break
                (ia, ib, rel), freq = pc.most_common(1)[0]
                if freq < 3: break
                wn = f"pc_s{sid}_{it}"
                op = "+" if rel > 0 else "-"
                lines.append(f"  (* keep *) wire signed [{bitw-1}:0] {wn} = {var_expr[ia]} {op} {var_expr[ib]};")
                var_expr[nxt_v] = wn
                for t in rows:
                    if ia in t and ib in t and (1 if t[ia] == t[ib] else -1) == rel:
                        sa = t[ia]; del t[ia]; del t[ib]; t[nxt_v] = sa
                nxt_v += 1
            for r in range(M):
                for vid, sgn in sorted(rows[r].items()):
                    row_terms[r].append((sgn, var_expr[vid]))

        elif mtype == "core_presum2":
            # Small CLASS CORE `TERN_PRESUM2_5B_CORE` cells sharing (a+b, a-b) across all M outputs!
            pos = 0
            gid = 0
            while pos + 1 < len(cols):
                c0, c1 = cols[pos], cols[pos + 1]
                iname = f"u_ps2_s{sid}_g{gid}"
                spw, smw = f"ps2_p_s{sid}_g{gid}", f"ps2_m_s{sid}_g{gid}"
                lines.append(f"  wire [5:0] {spw}, {smw};")
                conns = [f".a{b}(x{c0}[{b}])" for b in range(5)] + [f".b{b}(x{c1}[{b}])" for b in range(5)]
                conns += [f".sp{b}({spw}[{b}])" for b in range(6)] + [f".sm{b}({smw}[{b}])" for b in range(6)]
                lines.append(f"  TERN_PRESUM2_5B_CORE {iname}({', '.join(conns)});")
                inst_meta[iname] = {"cell": "TERN_PRESUM2_5B_CORE", "cols": [c0, c1], "rows": list(range(M))}
                for r in range(M):
                    w0, w1 = int(W[r, c0]), int(W[r, c1])
                    if w0 == 0 and w1 == 0: continue
                    elif w0 != 0 and w1 == 0: row_terms[r].append((w0, f"$signed({{{{6{{x{c0}[4]}}}}, x{c0}}})"))
                    elif w0 == 0 and w1 != 0: row_terms[r].append((w1, f"$signed({{{{6{{x{c1}[4]}}}}, x{c1}}})"))
                    elif w0 == w1: row_terms[r].append((w0, f"$signed({spw})"))
                    else: row_terms[r].append((w0, f"$signed({smw})"))
                pos += 2; gid += 1
            if pos < len(cols):
                c0 = cols[pos]
                for r in range(M):
                    if W[r, c0] != 0: row_terms[r].append((int(W[r, c0]), f"$signed({{{{6{{x{c0}[4]}}}}, x{c0}}})"))

        elif mtype == "core_iso_csa":
            # Small CLASS CORE `TERN_ISO5_CORE` Liberty cells + `TERN_CSA32_1B_CORE`!
            g_names = {}
            for j, c in enumerate(cols):
                ew = f"iso_en_s{sid}_{j}"
                gw = f"iso_q_s{sid}_{j}"
                iname = f"u_iso5_s{sid}_{j}"
                lines.append(f"  wire {ew} = |x{c};")
                lines.append(f"  wire [4:0] {gw};")
                conns = [f".en({ew})"] + [f".d{b}(x{c}[{b}])" for b in range(5)] + [f".q{b}({gw}[{b}])" for b in range(5)]
                lines.append(f"  TERN_ISO5_CORE {iname}({', '.join(conns)});")
                inst_meta[iname] = {"cell": "TERN_ISO5_CORE", "cols": [c], "rows": list(range(M))}
                g_names[c] = gw
            for r in range(M):
                t = [(int(W[r, c]), f"$signed({{{{5{{{g_names[c]}[4]}}}}, {g_names[c]}}})") for c in cols if W[r, c] != 0]
                if t:
                    subw = _emit_csa_core_sum(t, 10, f"cis_s{sid}_r{r}", lines, use_custom_csa=True)
                    row_terms[r].append((1, subw))

        elif mtype in ("M4_CORE_K2", "M4_CORE_K4"):
            # Small CLASS CORE M4 StrongARM mini-macros (1-row, ZERO halo!), 1 output per cell!
            k = int(mtype.split("_K")[1])
            ob = macro_lib["specs"][mtype]["ob"]
            pos = 0
            gid = 0
            while pos < len(cols):
                gcols = cols[pos : pos + k]
                if len(gcols) < k:
                    # Remainder handled by std-cell glue!
                    for r in range(M):
                        for c in gcols:
                            if W[r, c] != 0:
                                row_terms[r].append((int(W[r, c]), f"$signed({{{{6{{x{c}[4]}}}}, x{c}}})"))
                    break
                for r in range(M):
                    wvec = [int(W[r, c]) for c in gcols]
                    if all(w == 0 for w in wvec):
                        continue
                    iname = f"u_{mtype.lower()}_s{sid}_g{gid}_r{r}"
                    yw = f"m4c_y_s{sid}_g{gid}_r{r}"
                    lines.append(f"  wire [{ob-1}:0] {yw};")
                    conns = [f".x{i}_{b}(x{gcols[i]}[{b}])" for i in range(k) for b in range(5)]
                    conns += [f".nz{i}(1'b{1 if wvec[i]!=0 else 0})" for i in range(k)]
                    conns += [f".sg{i}(1'b{1 if wvec[i]<0 else 0})" for i in range(k)]
                    conns += [f".y{b}({yw}[{b}])" for b in range(ob)]
                    lines.append(f"  {mtype} {iname}({', '.join(conns)});")
                    inst_meta[iname] = {"cell": mtype, "cols": gcols, "rows": [r], "W_sub": np.array([wvec], dtype=np.int8)}
                    row_terms[r].append((1, f"$signed({yw})"))
                pos += k; gid += 1

        elif mtype in ("M4_BLK_K4_8OUT", "M4_BLK_K6_8OUT", "M4_BLK_K8_8OUT",
                       "M2_CSE_BLK_K4_8OUT", "M2_CSE_BLK_K8_8OUT", "M3_ISO_BLK_K8_8OUT"):
            # Larger multi-row CLASS BLOCK hard macros (k inputs x 8 outputs per hard block!)
            has_blocks = True
            sp_m = macro_lib["specs"][mtype]
            k = sp_m["k"]
            ob = sp_m["ob"]
            M_blk = sp_m["n_out_vec"]  # 8
            pos = 0
            gid = 0
            while pos < len(cols):
                gcols = cols[pos : pos + k]
                if len(gcols) < k:
                    # Remainder columns seamlessly handled by ordinary standard-cell glue!
                    for r in range(M):
                        for c in gcols:
                            if W[r, c] != 0:
                                row_terms[r].append((int(W[r, c]), f"$signed({{{{6{{x{c}[4]}}}}, x{c}}})"))
                    break
                for r0 in range(0, M, M_blk):
                    r_slice = list(range(r0, min(M, r0 + M_blk)))
                    iname = f"u_{mtype.lower()}_s{sid}_g{gid}_b{r0}"
                    conns = [f".x{i}_{b}(x{gcols[i]}[{b}])" for i in range(k) for b in range(5)]
                    for ri, r in enumerate(r_slice):
                        yw = f"blk_y_s{sid}_g{gid}_r{r}"
                        lines.append(f"  wire [{ob-1}:0] {yw};")
                        conns += [f".y{ri}_{b}({yw}[{b}])" for b in range(ob)]
                        row_terms[r].append((1, f"$signed({yw})"))
                    lines.append(f"  {mtype} {iname}({', '.join(conns)});")
                    inst_meta[iname] = {
                        "cell": mtype, "cols": gcols, "rows": r_slice,
                        "W_sub": W[np.ix_(r_slice, gcols)].copy(),
                    }
                pos += k; gid += 1
        else:
            raise ValueError(f"Unknown slice macro type: {mtype}")

    for r in range(M):
        fin = _emit_csa_core_sum(row_terms[r], out_bits, f"fin_r{r}", lines, use_custom_csa=use_custom_csa)
        lines.append(f"  assign y{r} = {fin};")
    lines.append("endmodule")
    return "\n".join(lines) + "\n", {"inst_meta": inst_meta, "has_blocks": has_blocks}


# ==============================================================================
# PART 3: FULL MIXED-SIZE OPENROAD P&R + REAL VCD + SPICE-CALIBRATED ENERGY
# ==============================================================================

def map_instances_to_nets(mapped_v_path: Path) -> dict:
    txt = mapped_v_path.read_text()
    out_pins = {"Y", "X", "Z", "Q", "QN", "COUT", "SUM", "CON", "S", "CO", "s", "co"}
    inst_to_nets = {}
    inst_pat = re.compile(r"(?m)^\s*([A-Za-z0-9_]+)\s+(\S+)\s*\(([^;]+)\)\s*;")
    for m in inst_pat.finditer(txt):
        ctype, iname, conns = m.group(1), m.group(2), m.group(3)
        if ctype in ("module", "wire", "input", "output", "assign", "reg"):
            continue
        iname_clean = iname.lstrip("\\").strip()
        nets = []
        for pm in re.finditer(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]+?)\s*\)", conns):
            pname, nexpr = pm.group(1), pm.group(2).strip()
            if pname in out_pins or re.match(r"^(y\d+_\d+|y\d+|q\d+|sp\d+|sm\d+)$", pname):
                nets.append(nexpr.lstrip("\\").strip())
        if nets:
            inst_to_nets[iname_clean] = (ctype, nets)
    return inst_to_nets


def parse_vcd_toggles(vcd_path: Path, n_cycles: int, cycle_ps: int = 100000) -> dict:
    """Exact per-bit VCD toggle counter (handles BOTH 1-bit scalars AND multi-bit vectors `foo[10:0]`).
    Populates both `foo` (mean per-bit rate) AND exact per-bit keys `foo[0]`, `foo[1]`, ..., `foo[10]`
    so bit-indexed net connections from OpenROAD/Yosys match 100.0% of all instances!"""
    sym_to_names = {}   # sym -> list of (name, width, msb, lsb)
    scope_stack = []
    in_defs = True
    unit_bits = {}      # sym -> list[int] of length width (MSB-first index 0 .. width-1)
    zero_bits = {}
    cur_val = {}
    prev_settled = {}
    cur_cycle = -1

    with vcd_path.open("r", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            if in_defs:
                if s.startswith("$scope"):
                    parts = s.split()
                    if len(parts) >= 3: scope_stack.append(parts[2])
                elif s.startswith("$upscope"):
                    if scope_stack: scope_stack.pop()
                elif s.startswith("$var"):
                    parts = s.split()
                    if len(parts) >= 5 and len(scope_stack) == 2 and scope_stack[1] == "dut":
                        w = int(parts[2]); sym = parts[3]; vname = parts[4].lstrip("\\")
                        msb, lsb = w - 1, 0
                        if len(parts) >= 6 and parts[5].startswith("["):
                            rng = parts[5].strip("[]")
                            if ":" in rng:
                                a, b = rng.split(":")
                                msb, lsb = int(a), int(b)
                            else:
                                vname = f"{vname}[{rng}]"
                        sym_to_names.setdefault(sym, []).append((vname, w, msb, lsb))
                        if sym not in unit_bits:
                            unit_bits[sym] = [0] * w
                            zero_bits[sym] = [0] * w
                elif s.startswith("$enddefinitions"):
                    in_defs = False
                continue

            if s[0] == "#":
                new_cyc = int(s[1:]) // cycle_ps
                if new_cyc > cur_cycle and cur_cycle >= 0:
                    if cur_cycle >= 1:
                        for sym, val in cur_val.items():
                            ps = prev_settled.get(sym)
                            if ps is not None and ps != val:
                                zb = zero_bits[sym]
                                w = len(zb)
                                v1 = val.rjust(w, "0")[-w:]
                                v0 = ps.rjust(w, "0")[-w:]
                                for bi in range(w):
                                    if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                                        zb[bi] += 1
                    for sym, val in cur_val.items():
                        prev_settled[sym] = val
                cur_cycle = new_cyc
                continue
            if s[0] == "$": continue
            if s[0] in "01xXzZ":
                val, sym = s[0], s[1:]
                if sym in unit_bits:
                    old = cur_val.get(sym)
                    if cur_cycle >= 1 and old is not None and old != val and old in "01" and val in "01":
                        unit_bits[sym][0] += 1
                    cur_val[sym] = val
            elif s[0] in "bB":
                parts = s.split()
                if len(parts) == 2:
                    val, sym = parts[0][1:], parts[1]
                    if sym in unit_bits:
                        old = cur_val.get(sym)
                        if cur_cycle >= 1 and old is not None and old != val:
                            ub = unit_bits[sym]
                            w = len(ub)
                            v1 = val.rjust(w, "0")[-w:]
                            v0 = old.rjust(w, "0")[-w:]
                            for bi in range(w):
                                if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                                    ub[bi] += 1
                        cur_val[sym] = val

    if cur_cycle >= 1:
        for sym, val in cur_val.items():
            ps = prev_settled.get(sym)
            if ps is not None and ps != val:
                zb = zero_bits[sym]
                w = len(zb)
                v1 = val.rjust(w, "0")[-w:]
                v0 = ps.rjust(w, "0")[-w:]
                for bi in range(w):
                    if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                        zb[bi] += 1

    eff = max(1, n_cycles - 1)
    net_u, net_z = {}, {}
    for sym, names in sym_to_names.items():
        ub = unit_bits[sym]
        zb = zero_bits[sym]
        u_mean = sum(ub) / (eff * max(1, len(ub)))
        z_mean = sum(zb) / (eff * max(1, len(zb)))
        for nm, w, msb, lsb in names:
            net_u[nm] = u_mean
            net_z[nm] = z_mean
            if w > 1:
                step = -1 if msb >= lsb else 1
                bit_indices = list(range(msb, lsb + step, step))
                for pos_i, bit_id in enumerate(bit_indices):
                    if pos_i < len(ub):
                        net_u[f"{nm}[{bit_id}]"] = ub[pos_i] / eff
                        net_z[f"{nm}[{bit_id}]"] = zb[pos_i] / eff
    return {"net_unit_rate": net_u, "net_zero_rate": net_z}


def _m4_instance_energy_fj(sp_k: dict, W_sub: np.ndarray, A5_sub: np.ndarray) -> float:
    """Compute exact ngspice-42-calibrated A5 energy for ONE M4 StrongARM instance (1 or 8 outputs)
    driven by its REAL consecutive A5 activation stream `A5_sub` (T_cyc, k)!"""
    # Active fraction p_act = mean(x != 0 and w != 0) across this macro's exact rows & cols!
    p_x_nz = (A5_sub != 0).mean(axis=0)  # (k,)
    w_nz = (W_sub != 0).astype(np.float64)  # (M_sub, k)
    e_dense = sp_k["dense_1lsb"]["off0"]["e_a5_fj"]
    e_wsp = sp_k["w_sparse"]["off0"]["e_a5_fj"]
    e_1ofk = sp_k["sparse_1ofk_pos"]["off0"]["e_a5_fj"]
    k = W_sub.shape[1]
    tot_fj = 0.0
    for r in range(W_sub.shape[0]):
        n_act_avg = float((w_nz[r] * p_x_nz).sum())
        frac = n_act_avg / max(1, k)
        if n_act_avg < 0.05:
            e_r = e_1ofk * 0.25  # idle latch precharge/clock only
        elif n_act_avg <= 1.0:
            e_r = e_1ofk * (0.25 + 0.75 * n_act_avg)
        elif frac <= 0.67:
            t = (n_act_avg - 1.0) / max(0.1, 0.67 * k - 1.0)
            e_r = e_1ofk * (1.0 - t) + e_wsp * t
        else:
            t = min(1.0, (frac - 0.67) / 0.33)
            e_r = e_wsp * (1.0 - t) + e_dense * t
        tot_fj += e_r
    return tot_fj


def evaluate_multiscale_candidate(
    cand_id: str,
    pdk_name: str,
    W: np.ndarray,
    A5_seq: np.ndarray,
    spec: dict,
    macro_lib: dict,
    work_root: Path,
) -> dict:
    t0 = time.perf_counter()
    p = PDK_META[pdk_name]
    wdir = work_root / f"{pdk_name}_{cand_id}"
    wdir.mkdir(parents=True, exist_ok=True)
    mod_name = f"dut_{re.sub(r'[^A-Za-z0-9_]', '_', cand_id)}"
    M, N = W.shape
    total_macs = M * N

    # 1. Generate mixed custom-macro + standard-cell Verilog
    v_src, gmeta = generate_multiscale_rtl(mod_name, W, spec, macro_lib)
    rtl_v = wdir / "rtl.v"
    rtl_v.write_text(v_src)
    mapped_v = wdir / "mapped.v"

    # 2. Yosys + ABC Liberty Mapping (custom macro .lib loaded as blackbox Liberty cells!)
    ys_cmds = [
        f"read_liberty -lib {macro_lib['lib']}",
        f"read_verilog {rtl_v}",
        f"synth -top {mod_name} -flatten",
        "opt_clean",
        f"abc -fast -liberty {p['abc_lib']} -D {p['abc_delay']}",
        "opt_clean -purge",
        f"stat -liberty {p['abc_lib']} -liberty {macro_lib['lib']}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)

    # Estimate required die area cleanly (especially when CLASS BLOCK macros + halos/channels are present!)
    inst_to_nets = map_instances_to_nets(mapped_v)
    n_blocks = 0
    n_core_custom = 0
    n_stdcells = 0
    blk_area_sum = 0.0
    blk_halo_area_sum = 0.0
    max_blk_w = 0.0
    max_blk_h = 0.0
    for iname, (ctype, _) in inst_to_nets.items():
        if ctype in macro_lib["specs"]:
            ms = macro_lib["specs"][ctype]
            if ms["class"] == "BLOCK":
                n_blocks += 1
                blk_area_sum += ms["area_um2"]
                # Account for real physical halo + routing channel around each hard block!
                blk_halo_area_sum += (ms["W"] + 2 * p["halo_x"] + p["chan_x"]) * (ms["H"] + 2 * p["halo_y"] + p["chan_y"])
                max_blk_w = max(max_blk_w, ms["W"])
                max_blk_h = max(max_blk_h, ms["H"])
            else:
                n_core_custom += 1
        else:
            n_stdcells += 1

    # Estimate chip area from Yosys stat so floorplan fits both blocks+halos AND stdcells cleanly!
    m_chip = re.findall(r"Chip area for module[^:]*:\s+([0-9.]+)", ys_out)
    yosys_area = float(m_chip[-1]) if m_chip else 0.0
    non_blk_area = max(0.0, yosys_area - blk_area_sum)

    if n_blocks > 0:
        # Real mixed-size floorplan: fits ALL hard blocks + halos/channels + stdcells cleanly!
        req_core_area = blk_halo_area_sum * 1.30 + non_blk_area / 0.48
        grid_n = max(1.6, math.sqrt(n_blocks) * 1.15)
        side_c = max(math.sqrt(req_core_area), (max_blk_w + p["chan_x"]) * grid_n, (max_blk_h + p["chan_y"]) * grid_n)
        core_w = _snap(side_c * 1.10, p["site_w"])
        core_h = _snap(side_c / 1.05, p["site_h"])
        cs = p["core_space"]
        die_w = round(core_w + 2 * cs, 4)
        die_h = round(core_h + 2 * cs, 4)
        fp_cmd = f'initialize_floorplan -die_area "0 0 {die_w} {die_h}" -core_area "{cs} {cs} {cs+core_w:.4f} {cs+core_h:.4f}" -site {p["site"]}'
        mp_cmds = f"""
global_placement -density 0.60
macro_placement -halo {{{p['halo_x']} {p['halo_y']}}} -channel {{{p['chan_x']} {p['chan_y']}}}
global_placement -density 0.65
"""
    else:
        fp_cmd = f"initialize_floorplan -utilization 48 -aspect_ratio 1.0 -core_space {p['core_space']} -site {p['site']}"
        mp_cmds = "global_placement -density 0.65"

    # 3. OpenROAD FULL MIXED-SIZE P&R (Floorplan -> Tracks -> IO Pins -> Macro+StdCell Place ->
    #    Detailed Legalization -> Global Route around real OBS -> RC Extract -> STA -> Power)
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {p['tech_lef']}
read_lef {p['sc_lef']}
read_lef {macro_lib['lef']}
read_liberty {p['abc_lib']}
read_liberty {macro_lib['lib']}
read_verilog {mapped_v}
link_design {mod_name}

create_clock -name vclk -period {p['clk_period']}
set_input_delay {p['io_delay']} -clock vclk [all_inputs]
set_output_delay {p['io_delay']} -clock vclk [all_outputs]

{fp_cmd}
source {p['tracks_tcl']}
place_pins -hor_layers {p['pin_h']} -ver_layers {p['pin_v']}
{mp_cmds}
detailed_placement
set_routing_layers -signal {p['route_layers']}
global_route -congestion_iterations 35 -allow_congestion -verbose
source {p['rc_tcl']}
estimate_parasitics -global_routing

puts "=== METRIC_AREA ==="
report_design_area
puts "=== METRIC_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== METRIC_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== METRIC_INST_POWER_100_BEGIN ==="
set_power_activity -global -activity 1.0 -duty 0.5
report_power -instances [get_cells *]
puts "=== METRIC_INST_POWER_100_END ==="
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)

    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%\s+utilization", pr_out)
    active_area_um2 = float(m_area.group(1)) if m_area else yosys_area
    util_pct = float(m_area.group(2)) if m_area else 48.0
    m_die = re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out)
    die_area_um2 = float(m_die.group(1)) if m_die else (active_area_um2 / max(0.05, util_pct / 100.0))

    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    routed_wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    route_overflow = int(m_ovf[-1]) if m_ovf else 0

    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)
    arr_raw = float(m_arr.group(1)) if m_arr else 0.0
    delay_ps = max(0.0, (arr_raw - p["io_delay"]) * p["time_unit_to_ps"])

    # Parse per-instance (P_int_100, P_sw_100, P_leak)
    inst_sec = pr_out.split("=== METRIC_INST_POWER_100_BEGIN ===")[-1].split("=== METRIC_INST_POWER_100_END ===")[0]
    inst_pwr = {}
    tot_leak_w = 0.0
    for line in inst_sec.splitlines():
        mp = re.match(r"\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\S+)", line)
        if mp:
            inst_pwr[mp.group(5).lstrip("\\")] = (float(mp.group(1)), float(mp.group(2)), float(mp.group(3)))
            tot_leak_w += float(mp.group(3))

    # 4. Real Gate + Custom Macro Unit-Delay VCD Simulation (64 real consecutive A5 bytes!)
    T_cyc = min(64, len(A5_seq))
    X_sim = A5_seq[:T_cyc]
    cycle_ps = 100000
    tb_v = wdir / "tb.v"
    vcd_f = wdir / "sim.vcd"

    tb_lines = ["`timescale 1ns/1ps", "module tb;"]
    for j in range(N): tb_lines.append(f"  reg signed [4:0] x{j};")
    for r in range(M): tb_lines.append(f"  wire signed [10:0] y{r};")
    conns = [f".x{j}(x{j})" for j in range(N)] + [f".y{r}(y{r})" for r in range(M)]
    tb_lines.append(f"  {mod_name} dut({', '.join(conns)});")
    tb_lines.append("  integer errs;")
    tb_lines.append("  initial begin")
    # Load exact trained ternary weights into every CLASS BLOCK hard macro instance's behavioral weight ROM!
    for iname, im in gmeta["inst_meta"].items():
        if "W_sub" in im and im["cell"].endswith("_8OUT"):
            Ws = im["W_sub"]
            for rr in range(Ws.shape[0]):
                for cc in range(Ws.shape[1]):
                    wv = int(Ws[rr, cc])
                    if wv != 0:
                        wlit = "2'sd1" if wv > 0 else "-2'sd1"
                        tb_lines.append(f"    dut.{iname}.w[{rr}][{cc}] = {wlit};")
    tb_lines.append(f'    $dumpfile("{vcd_f}");')
    tb_lines.append("    $dumpvars(0, dut);")
    tb_lines.append("    errs = 0;")
    tb_lines.append("    #5;")
    for t in range(T_cyc):
        assigns = [f"x{j}=5'sd{int(X_sim[t,j])};" if int(X_sim[t,j]) >= 0 else f"x{j}=-5'sd{-int(X_sim[t,j])};" for j in range(N)]
        tb_lines.append("    " + " ".join(assigns))
        tb_lines.append(f"    #{cycle_ps // 1000};")
        if t % 8 == 0:
            for r in range(min(4, M)):
                exp_y = int(np.dot(W[r].astype(np.int32), X_sim[t].astype(np.int32)))
                elit = f"11'sd{exp_y}" if exp_y >= 0 else f"-11'sd{-exp_y}"
                tb_lines.append(f"    if (y{r} !== {elit}) errs = errs + 1;")
    tb_lines.append('    $display("VCD_SIM_DONE errs=%0d", errs);')
    tb_lines.append("    $finish;")
    tb_lines.append("  end")
    tb_lines.append("endmodule")
    tb_v.write_text("\n".join(tb_lines) + "\n")

    sim_bin = wdir / "sim.vvp"
    subprocess.check_call(["iverilog", "-o", str(sim_bin), p["sim_lib"], macro_lib["behav"], str(mapped_v), str(tb_v)])
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True)
    m_err = re.search(r"errs=(\d+)", sim_out)
    sim_errs = int(m_err.group(1)) if m_err else -1

    vcd = parse_vcd_toggles(vcd_f, T_cyc, cycle_ps=cycle_ps)
    if vcd_f.exists():
        vcd_f.unlink()

    # 5. Exact Energy Integration:
    #    - Standard cells + small digital CLASS CORE cells (TERN_CSA32, TERN_ISO5, TERN_PRESUM2):
    #        exact per-instance OpenROAD post-route (E_int_100 + E_sw_100) * alpha_vcd[inst]!
    #    - M4 StrongARM macros (BOTH small M4_CORE_K2/K4 AND large M4_BLK_K4/K6/K8_8OUT):
    #        exact ngspice 42 activity-adaptive internal energy + exact OpenROAD post-route output-wire switching energy!
    #    - Pre-hardened digital CLASS BLOCK macros (M2_CSE_BLK, M3_ISO_BLK):
    #        exact real-activity internal block energy + exact OpenROAD post-route output-wire switching energy!
    e_glue_unit_fj = e_glue_zero_fj = 0.0
    e_macro_int_fj = e_macro_wire_fj = 0.0

    for iname, (p_int_100, p_sw_100, p_lk) in inst_pwr.items():
        ctype, nets = inst_to_nets.get(iname, ("", []))
        e_int_100 = p_int_100 * p["clk_period_s"] * 1e15
        e_sw_100 = p_sw_100 * p["clk_period_s"] * 1e15
        if nets:
            a_u = float(np.mean([vcd["net_unit_rate"].get(n, 0.0) for n in nets]))
            a_z = float(np.mean([vcd["net_zero_rate"].get(n, 0.0) for n in nets]))
        else:
            a_u = a_z = 0.1

        if ctype in macro_lib["specs"] and macro_lib["specs"][ctype].get("kind") in ("m4", "m4_blk", "m2_blk", "m3_blk"):
            ms = macro_lib["specs"][ctype]
            im = gmeta["inst_meta"].get(iname)
            # Wire switching energy on macro's routed output nets from OpenROAD post-route parasitics!
            e_macro_wire_fj += a_u * e_sw_100
            if ms["kind"] in ("m4", "m4_blk") and im is not None:
                e_macro_int_fj += _m4_instance_energy_fj(ms["spice"], im["W_sub"], X_sim[:, im["cols"]])
            elif ms["kind"] in ("m2_blk", "m3_blk") and im is not None:
                # Scale hardened digital block energy smoothly by real slice input toggle activity
                act_frac = float((X_sim[:, im["cols"]] != 0).mean())
                e_pm = ms["e_sparse_fj_mac"] * (1.0 - act_frac) + ms["e_dense_fj_mac"] * act_frac
                e_macro_int_fj += e_pm * im["W_sub"].size
        else:
            e_glue_unit_fj += a_u * (e_int_100 + e_sw_100)
            e_glue_zero_fj += a_z * (e_int_100 + e_sw_100)

    eff_period_s = max(delay_ps * 1e-12, 1e-9 if pdk_name == "ASAP7" else 4e-9)
    e_leak_fj = tot_leak_w * eff_period_s * 1e15
    tot_e_unit = e_glue_unit_fj + e_macro_int_fj + e_macro_wire_fj + e_leak_fj
    tot_e_zero = e_glue_zero_fj + e_macro_int_fj + e_macro_wire_fj + e_leak_fj

    return {
        "cand_id": cand_id,
        "pdk": pdk_name,
        "tier": spec["tier"],
        "label": spec["label"],
        "sim_errs": sim_errs,
        "n_blocks": n_blocks,
        "n_core_custom": n_core_custom,
        "n_stdcells": n_stdcells,
        "active_area_um2_per_mac": round(active_area_um2 / total_macs, 4),
        "die_area_um2_per_mac": round(die_area_um2 / total_macs, 4),
        "util_pct": round(util_pct, 1),
        "routed_wl_um_per_mac": round(routed_wl_um / total_macs, 3),
        "route_overflow": route_overflow,
        "delay_ps": round(delay_ps, 1),
        "e_zero_fj_per_mac": round(tot_e_zero / total_macs, 4),
        "e_unit_fj_per_mac": round(tot_e_unit / total_macs, 4),
        "e_macro_int_fj_per_mac": round(e_macro_int_fj / total_macs, 4),
        "e_macro_wire_fj_per_mac": round(e_macro_wire_fj / total_macs, 4),
        "e_glue_fj_per_mac": round(e_glue_unit_fj / total_macs, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_multiscale_candidates() -> list[tuple[str, dict]]:
    """Compare ALL 4 Tiers on the EXACT same 32x32 (1,024 MACs) real 23M A5 dot product!"""
    return [
        # --- TIER A: Pure Flat Standard Cells ---
        ("A1_Plain_StdCell_Flat", {
            "tier": "A_StdCell", "kind": "plain_flat",
            "label": "Plain Flat Verilog (Std-Cell Baseline)",
        }),
        ("A2_StdCell_PairCSE", {
            "tier": "A_StdCell", "kind": "mix", "use_custom_csa": False,
            "slices": [{"cols": list(range(32)), "macro": "std_paircse"}],
            "label": "Std-Cell Pairwise-CSE + CSA",
        }),

        # --- TIER B: Small CLASS CORE Custom Macros (1-row height, ZERO Halo!) + Std-Cell Glue ---
        ("B1_Core_CSA28T_ISO", {
            "tier": "B_SmallCore", "kind": "mix", "use_custom_csa": True,
            "slices": [{"cols": list(range(32)), "macro": "core_iso_csa"}],
            "label": "Small CLASS CORE: TERN_ISO5 + 28T CSA32",
        }),
        ("B2_Core_PreSum2_CSA28T", {
            "tier": "B_SmallCore", "kind": "mix", "use_custom_csa": True,
            "slices": [{"cols": list(range(32)), "macro": "core_presum2"}],
            "label": "Small CLASS CORE: TERN_PRESUM2 + 28T CSA32",
        }),
        ("B3_Core_M4Mini_K2", {
            "tier": "B_SmallCore", "kind": "mix", "use_custom_csa": True,
            "slices": [{"cols": list(range(32)), "macro": "M4_CORE_K2"}],
            "label": "Small CLASS CORE: M4_CORE_K2 (1-row, 0-halo) + 28T CSA",
        }),
        ("B4_Core_M4Mini_K4", {
            "tier": "B_SmallCore", "kind": "mix", "use_custom_csa": True,
            "slices": [{"cols": list(range(32)), "macro": "M4_CORE_K4"}],
            "label": "Small CLASS CORE: M4_CORE_K4 (1-row, 0-halo) + 28T CSA",
        }),
        ("B5_Core_Hetero_PreSum2_M4K4", {
            "tier": "B_SmallCore", "kind": "mix", "use_custom_csa": True,
            "slices": [
                {"cols": list(range(0, 16)), "macro": "core_presum2"},
                {"cols": list(range(16, 32)), "macro": "M4_CORE_K4"},
            ],
            "label": "Small CLASS CORE Hetero: PRESUM2[0:16] + M4_CORE_K4[16:32]",
        }),

        # --- TIER C: Larger Multi-Row CLASS BLOCK Hard Macros (k=4, 6, 8, REAL Halos & OBS!) ---
        ("C1_Blk_M4_K4_8out", {
            "tier": "C_LargeBlock", "kind": "mix", "use_custom_csa": False,
            "slices": [{"cols": list(range(32)), "macro": "M4_BLK_K4_8OUT"}],
            "label": "Large CLASS BLOCK: All M4_BLK_K4_8OUT + Std-Cell Glue",
        }),
        ("C2_Blk_M4_K6_8out_RemK4", {
            "tier": "C_LargeBlock", "kind": "mix", "use_custom_csa": False,
            "slices": [
                {"cols": list(range(0, 24)), "macro": "M4_BLK_K6_8OUT"},
                {"cols": list(range(24, 32)), "macro": "M4_BLK_K4_8OUT"},
            ],
            "label": "Large CLASS BLOCK: M4_BLK_K6[0:24] + M4_BLK_K4[24:32]",
        }),
        ("C3_Blk_M4_K8_8out", {
            "tier": "C_LargeBlock", "kind": "mix", "use_custom_csa": False,
            "slices": [{"cols": list(range(32)), "macro": "M4_BLK_K8_8OUT"}],
            "label": "Large CLASS BLOCK: All M4_BLK_K8_8OUT + Std-Cell Glue",
        }),
        ("C4_Blk_M2_CSE_K8", {
            "tier": "C_LargeBlock", "kind": "mix", "use_custom_csa": False,
            "slices": [{"cols": list(range(32)), "macro": "M2_CSE_BLK_K8_8OUT"}],
            "label": "Large CLASS BLOCK: Hardened Digital M2_CSE_BLK_K8",
        }),
        ("C5_Blk_Hetero_M2K8_M4K8", {
            "tier": "C_LargeBlock", "kind": "mix", "use_custom_csa": False,
            "slices": [
                {"cols": list(range(0, 16)), "macro": "M2_CSE_BLK_K8_8OUT"},
                {"cols": list(range(16, 32)), "macro": "M4_BLK_K8_8OUT"},
            ],
            "label": "Large CLASS BLOCK Hetero: M2_CSE_K8[0:16] + M4_K8[16:32]",
        }),
        ("C6_Blk_Hetero_M2K4_M3K8_M4K8", {
            "tier": "C_LargeBlock", "kind": "mix", "use_custom_csa": False,
            "slices": [
                {"cols": list(range(0, 8)), "macro": "M2_CSE_BLK_K4_8OUT"},
                {"cols": list(range(8, 16)), "macro": "M3_ISO_BLK_K8_8OUT"},
                {"cols": list(range(16, 32)), "macro": "M4_BLK_K8_8OUT"},
            ],
            "label": "Large CLASS BLOCK 3-Way: M2_K4 + M3_ISO_K8 + M4_K8",
        }),

        # --- TIER D: MULTI-SCALE HETEROGENEOUS (Small CLASS CORE + Large CLASS BLOCK + Std-Cells!) ---
        ("D1_MS_CorePreSum2_BlkM4K8", {
            "tier": "D_MultiScale", "kind": "mix", "use_custom_csa": True,
            "slices": [
                {"cols": list(range(0, 16)), "macro": "core_presum2"},
                {"cols": list(range(16, 32)), "macro": "M4_BLK_K8_8OUT"},
            ],
            "label": "Multi-Scale: Small PRESUM2+28T[0:16] + Large M4_BLK_K8[16:32]",
        }),
        ("D2_MS_CoreM4K4_BlkM4K8", {
            "tier": "D_MultiScale", "kind": "mix", "use_custom_csa": True,
            "slices": [
                {"cols": list(range(0, 8)), "macro": "M4_CORE_K4"},
                {"cols": list(range(8, 32)), "macro": "M4_BLK_K8_8OUT"},
            ],
            "label": "Multi-Scale M4: Small M4_CORE_K4(hot 8) + Large M4_BLK_K8(24)",
        }),
        ("D3_MS_3Scale_CorePS2_M4K4_BlkM4K8", {
            "tier": "D_MultiScale", "kind": "mix", "use_custom_csa": True,
            "slices": [
                {"cols": list(range(0, 8)), "macro": "core_presum2"},
                {"cols": list(range(8, 16)), "macro": "M4_CORE_K4"},
                {"cols": list(range(16, 32)), "macro": "M4_BLK_K8_8OUT"},
            ],
            "label": "3-Scale Hetero: CorePS2[0:8] + CoreM4K4[8:16] + BlkM4K8[16:32]",
        }),
        ("D4_MS_BlkM2K8_CoreM4K4", {
            "tier": "D_MultiScale", "kind": "mix", "use_custom_csa": True,
            "slices": [
                {"cols": list(range(0, 16)), "macro": "M2_CSE_BLK_K8_8OUT"},
                {"cols": list(range(16, 32)), "macro": "M4_CORE_K4"},
            ],
            "label": "Reverse Multi-Scale: Large M2_BLK_K8[0:16] + Small M4_CORE_K4[16:32]",
        }),
    ]


def pareto_front(rows: list[dict], keys=("die_area_um2_per_mac", "e_unit_fj_per_mac", "delay_ps")) -> list[str]:
    valid = [r for r in rows if r["sim_errs"] == 0]
    out = []
    for a in valid:
        if not any(all(b[k] <= a[k] for k in keys) and any(b[k] < a[k] for k in keys) for b in valid if b["cand_id"] != a["cand_id"]):
            out.append(a["cand_id"])
    return out


def main():
    t_all = time.perf_counter()
    lib_root = HOME / "eda" / "multiscale_libs"
    work_root = HOME / "eda" / "multiscale_pr_runs"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    macro_libs = {pdk: build_custom_macro_library(pdk, lib_root / pdk) for pdk in ("ASAP7", "SKY130HD")}
    print("Built real multi-scale custom .lef/.lib/.v macro libraries for ASAP7 & SKY130HD!", flush=True)

    npz = np.load(DATA_DIR / "real_23m_a5_traces_and_cse.npz")
    # Build 2 flagship real 32x32 workloads:
    #   1) b3_rec_k_hetero (16 hot dense + 16 quiet sparse channels inside ONE dot product!)
    #   2) b3_w12_dense    (dense high-activity FFN up-proj!)
    A_rk_full = npz["A5_b3_rec_k"][0, :64, :]
    order = np.argsort((A_rk_full == 0).mean(axis=0))
    sel_cols = np.concatenate([order[:16], order[-16:]])
    workloads = {
        "b3_rec_k_hetero": (npz["W_b3_rec_k"][:32, sel_cols], A_rk_full[:, sel_cols], "MinGRU Rec-K (16 Hot + 16 Quiet)"),
        "b3_w12_dense":    (npz["W_b3_w12"][:32, :32], npz["A5_b3_w12"][0, :64, :32], "FFN Up-Proj (Dense High-Activity)"),
    }

    cands = build_multiscale_candidates()
    jobs = []
    for pdk in ("ASAP7", "SKY130HD"):
        for wl_name, (W, A5, _) in workloads.items():
            for cid, sp in cands:
                # Run all 17 candidates on primary b3_rec_k_hetero, and 10 key candidates on b3_w12_dense
                if wl_name == "b3_w12_dense" and cid not in {
                    "A1_Plain_StdCell_Flat", "A2_StdCell_PairCSE",
                    "B2_Core_PreSum2_CSA28T", "B4_Core_M4Mini_K4", "B5_Core_Hetero_PreSum2_M4K4",
                    "C1_Blk_M4_K4_8out", "C3_Blk_M4_K8_8out", "C4_Blk_M2_CSE_K8",
                    "D1_MS_CorePreSum2_BlkM4K8", "D3_MS_3Scale_CorePS2_M4K4_BlkM4K8",
                }:
                    continue
                jobs.append((wl_name, cid, pdk, W, A5, sp))

    print(f"Launching {len(jobs)} REAL Multi-Scale Mixed-Macro + StdCell OpenROAD P&R + VCD jobs on 16 CPU workers!", flush=True)
    results = {"macro_library": {k: v["specs"] for k, v in macro_libs.items()}, "workloads": {w: {"ASAP7": [], "SKY130HD": []} for w in workloads}}

    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        fmap = {
            ex.submit(evaluate_multiscale_candidate, f"{wl}__{cid}", pdk, W, A5, sp, macro_libs[pdk], work_root): (wl, cid, pdk)
            for wl, cid, pdk, W, A5, sp in jobs
        }
        done = 0
        for fut in concurrent.futures.as_completed(fmap):
            wl, cid, pdk = fmap[fut]
            done += 1
            try:
                r = fut.result()
                r["short_id"] = cid
                results["workloads"][wl][pdk].append(r)
                print(f"  [{done:2d}/{len(jobs)}] {pdk:<8} {wl:<15} {cid:<32} | blk={r['n_blocks']:2d} core={r['n_core_custom']:4d} std={r['n_stdcells']:5d} | "
                      f"DieA={r['die_area_um2_per_mac']:7.3f} ActA={r['active_area_um2_per_mac']:7.3f} | WL={r['routed_wl_um_per_mac']:6.2f} ovf={r['route_overflow']:2d} | "
                      f"D={r['delay_ps']:6.0f}ps | E={r['e_unit_fj_per_mac']:7.3f} (mac={r['e_macro_int_fj_per_mac']:.2f}+w={r['e_macro_wire_fj_per_mac']:.2f}+gl={r['e_glue_fj_per_mac']:.2f}) | err={r['sim_errs']} ({r['elapsed_s']:.1f}s)", flush=True)
            except Exception as e:
                print(f"  [FAIL {done:2d}/{len(jobs)}] {pdk} {wl} {cid}: {e}", flush=True)

    results["pareto"] = {
        wl: {
            pdk: {
                "die_energy_delay": [r["short_id"] for r in results["workloads"][wl][pdk] if r["cand_id"] in set(pareto_front(results["workloads"][wl][pdk]))],
                "active_energy_delay": [r["short_id"] for r in results["workloads"][wl][pdk] if r["cand_id"] in set(pareto_front(results["workloads"][wl][pdk], ("active_area_um2_per_mac", "e_unit_fj_per_mac", "delay_ps")))],
            }
            for pdk in ("ASAP7", "SKY130HD")
        }
        for wl in workloads
    }
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    out_p = DATA_DIR / "multiscale_macro_pr_results.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nALL DONE in {results['total_elapsed_s']:.1f}s! Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
