#!/usr/bin/env python3
"""Light-RAM OpenROAD Offload Worker for legion-wsl (14 threads, ~2-4 GB RAM, leaves 6 cores + RTX 3080 free!).

Runs controller-independent Level-1 lane tiles (d2_dense_1l_lane_tile) AND Level-2 1-PC banks
(pc_bank_u0_cap_bw, pc_bank_d1_cap_bw, pc_bank_d2_cap_bw) on legion-wsl, then syncs the
hardened .lef / .def / .spef / _routed.v straight back to windows-wsl for Level-3 32-PC full-chip
assembly & KLayout GDSII merge!
"""
import argparse
import base64
import json
import math
import re
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")
LEF_CACHE = LOCAL_DIR / "lef_cache"
YOSYS_LOCAL = "/home/matt/.local/oss-cad-suite/bin/yosys"

REMOTE_LEGION_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

OR_BIN    = Path("/home/matt/eda/openroad_env/bin/openroad")
ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
TECH_LEF  = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
SC_LEF_SL = ASAP7_DIR / "lef/asap7sc7p5t_28_SL_1x_220121a.lef"
ASAP7_RC  = ASAP7_DIR / "setRC.tcl"
RCX_RULES = ASAP7_DIR / "rcx_patterns.rules"
FC_ROOT   = Path("/home/matt/eda/fc_signoff/hbm_pareto_fc")
LEF_CACHE = FC_ROOT / "lef_cache"
SL_DIR    = FC_ROOT / "slvt_libs"

SL_LIBS = [
    SL_DIR / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
    SL_DIR / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
    SL_DIR / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
    SL_DIR / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
    SL_DIR / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
]
STEP1_CAL = json.loads((LEF_CACHE / "hbm_phy_step1_lib_cal.json").read_text())
SL_BANNED = STEP1_CAL["vt_libs"]["SLVT"]["banned_all"]

SAFE_TRACKS_TCL = """
make_tracks Pad -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M9 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M8 -x_offset 0.116 -x_pitch 0.080 -y_offset 0.116 -y_pitch 0.080
make_tracks M7 -x_offset 0.080 -x_pitch 0.064 -y_offset 0.080 -y_pitch 0.064
make_tracks M6 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.080 -y_pitch 0.064
make_tracks M5 -x_offset 0.060 -x_pitch 0.048 -y_offset 0.060 -y_pitch 0.048
make_tracks M4 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.060 -y_pitch 0.048
make_tracks M3 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.081 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.117 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.153 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.189 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.225 -y_pitch 0.270
make_tracks M2 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.270 -y_pitch 0.270
make_tracks M1 -x_offset 0.045 -x_pitch 0.036 -y_offset 0.045 -y_pitch 0.036
"""


def snap(v, g):
    return round(math.ceil(v / g - 1e-9) * g, 3)


def make_m7_pg_pins_lef(x0, y0, x1, y1, pitch_pair=32.0):
    w, h = x1 - x0, y1 - y0
    pw = 0.416
    my = min(3.0, h * 0.10)
    mx = min(2.0, w * 0.12)
    span_x = max(1.5, w - 2.0 * mx)
    n_pairs = max(1, int(round(span_x / pitch_pair)))
    if n_pairs == 1:
        vdd_xs, vss_xs = [round(x0 + mx, 3)], [round(x1 - mx - pw, 3)]
    else:
        vdd_xs, vss_xs = [], []
        for k in range(2 * n_pairs):
            xc = round(x0 + mx + k * (span_x - pw) / (2 * n_pairs - 1), 3)
            (vdd_xs if k % 2 == 0 else vss_xs).append(xc)
    ylo, yhi = round(y0 + my, 3), round(y1 - my, 3)
    lines = ["  PIN VDD", "    DIRECTION INOUT ;", "    USE POWER ;", "    SHAPE ABUTMENT ;", "    PORT", "      LAYER M7 ;"]
    for xv in vdd_xs:
        lines.append(f"        RECT {xv:.3f} {ylo:.3f} {xv+pw:.3f} {yhi:.3f} ;")
    lines += ["    END", "  END VDD", "  PIN VSS", "    DIRECTION INOUT ;", "    USE GROUND ;", "    SHAPE ABUTMENT ;", "    PORT", "      LAYER M7 ;"]
    for xv in vss_xs:
        lines.append(f"        RECT {xv:.3f} {ylo:.3f} {xv+pw:.3f} {yhi:.3f} ;")
    lines += ["    END", "  END VSS"]
    return "\n".join(lines)


def sanitize_lef(src_path: Path, dst_path: Path, pg_pitch=32.0) -> Path:
    txt = Path(src_path).read_text()
    m_or = re.search(r"ORIGIN\s+([0-9.-]+)\s+([0-9.-]+)", txt)
    m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", txt)
    ox, oy = (float(m_or.group(1)), float(m_or.group(2))) if m_or else (0.0, 0.0)
    sx, sy = float(m_sz.group(1)), float(m_sz.group(2))
    dx = -math.floor(ox / 0.048) * 0.048 if ox != 0.0 else 0.0
    dy = -math.floor(oy / 0.048) * 0.048 if oy != 0.0 else 0.0
    nsx = round(math.ceil((ox + sx + dx) / 0.048 - 1e-9) * 0.048, 3)
    nsy = round(math.ceil((oy + sy + dy) / 0.048 - 1e-9) * 0.048, 3)

    if "  OBS" in txt:
        head_txt, tail_txt = txt.split("  OBS", 1)
        tail_txt = "  OBS" + tail_txt
    else:
        head_txt, tail_txt = txt, ""
    head_txt = re.sub(r"ORIGIN\s+[0-9.-]+\s+[0-9.-]+\s*;", "ORIGIN 0 0 ;", head_txt, count=1)
    head_txt = re.sub(r"SIZE\s+[0-9.]+\s+BY\s+[0-9.]+\s*;", f"SIZE {nsx:.3f} BY {nsy:.3f} ;", head_txt, count=1)
    ox0, oy0, ox1, oy1 = ox, oy, ox + sx, oy + sy

    def fix_r(m):
        rx0, ry0, rx1, ry1 = map(float, m.groups())
        w, h = rx1 - rx0, ry1 - ry0
        sx0, sy0, sx1, sy1 = rx0 + dx, ry0 + dy, rx1 + dx, ry1 + dy
        if h < 0.06 and w < 0.25:
            if abs(rx0 - ox0) < 0.08: sx0, sx1 = 0.048, 0.528
            elif abs(rx1 - ox1) < 0.08: sx0, sx1 = round(nsx - 0.528, 3), round(nsx - 0.048, 3)
        elif w < 0.06 and h < 0.25:
            if abs(ry0 - oy0) < 0.08: sy0, sy1 = 0.048, 0.528
            elif abs(ry1 - oy1) < 0.08: sy0, sy1 = round(nsy - 0.528, 3), round(nsy - 0.048, 3)
        return f"RECT {sx0:.3f} {sy0:.3f} {sx1:.3f} {sy1:.3f} ;"

    head_txt = re.sub(r"RECT\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s*;", fix_r, head_txt)
    txt = head_txt + tail_txt
    pg_block = (make_m7_pg_pins_lef(0.0, 0.0, nsx, nsy, pitch_pair=pg_pitch) + "\n") if "PIN VDD" not in txt else ""
    obs_lines = [
        "  OBS",
        "    LAYER M1 ;", f"      RECT 0.000 0.000 {nsx:.3f} {nsy:.3f} ;",
        "    LAYER M2 ;", f"      RECT 0.000 0.000 {nsx:.3f} {nsy:.3f} ;",
        "    LAYER M3 ;", f"      RECT 0.000 0.000 {nsx:.3f} {nsy:.3f} ;",
        "  END",
    ]
    repl = pg_block + "\n".join(obs_lines)
    if re.search(r"  OBS\b.*?  END\b", txt, flags=re.S):
        txt = re.sub(r"  OBS\b.*?  END\b", repl, txt, count=1, flags=re.S)
    else:
        txt = re.sub(r"(\nEND \S+\s*\nEND LIBRARY)", "\n" + repl + r"\1", txt, count=1)
    dst_path.write_text(txt)
    return dst_path


def expand_pins(spec):
    out = []
    for nm, w, dr in spec:
        if w == 1: out.append((nm, dr))
        else:
            for b in range(w): out.append((f"{nm}[{b}]", dr))
    return out


def make_aux_lef(name, w_um, h_um, pins_by_edge):
    lines = [f"MACRO {name}", "  CLASS BLOCK ;", f"  FOREIGN {name} 0 0 ;", "  ORIGIN 0 0 ;", f"  SIZE {w_um:.3f} BY {h_um:.3f} ;", "  SYMMETRY X Y ;"]
    for edge, plist in pins_by_edge.items():
        if not plist: continue
        if edge in ("S", "N"):
            cap = max(1, int((w_um - 1.6) / 0.096))
            y0, y1 = (0.048, 0.528) if edge == "S" else (round(h_um - 0.528, 3), round(h_um - 0.048, 3))
            for lyr, sub, off, pitch, hw in [("M5", plist[:cap], 0.060, 0.048, 0.012), ("M7", plist[cap:], 0.080, 0.064, 0.016)]:
                if not sub: continue
                st = max(2, int(((w_um - 1.6) / max(1, len(sub))) / pitch))
                sk = max(12, int((w_um - (len(sub) - 1) * st * pitch) / 2.0 / pitch))
                for idx, (pn, pd) in enumerate(sub):
                    xc = round(off + (sk + idx * st) * pitch, 3)
                    lines += [f"  PIN {pn}", f"    DIRECTION {pd} ;", "    USE SIGNAL ;", "    PORT", f"      LAYER {lyr} ;", f"        RECT {xc-hw:.3f} {y0:.3f} {xc+hw:.3f} {y1:.3f} ;", "    END", f"  END {pn}"]
        else:
            cap = max(1, int((h_um - 1.6) / 0.096))
            x0, x1 = (0.048, 0.528) if edge == "W" else (round(w_um - 0.528, 3), round(w_um - 0.048, 3))
            for lyr, sub, off, pitch, hw in [("M4", plist[:cap], 0.060, 0.048, 0.012), ("M6", plist[cap:], 0.080, 0.064, 0.016)]:
                if not sub: continue
                st = max(2, int(((h_um - 1.6) / max(1, len(sub))) / pitch))
                sk = max(12, int((h_um - (len(sub) - 1) * st * pitch) / 2.0 / pitch))
                for idx, (pn, pd) in enumerate(sub):
                    yc = round(off + (sk + idx * st) * pitch, 3)
                    lines += [f"  PIN {pn}", f"    DIRECTION {pd} ;", "    USE SIGNAL ;", "    PORT", f"      LAYER {lyr} ;", f"        RECT {x0:.3f} {yc-hw:.3f} {x1:.3f} {yc+hw:.3f} ;", "    END", f"  END {pn}"]
    lines.append(make_m7_pg_pins_lef(0.0, 0.0, w_um, h_um, pitch_pair=28.0))
    lines += ["  OBS", "    LAYER M1 ;", f"      RECT 0.000 0.000 {w_um:.3f} {h_um:.3f} ;",
              "    LAYER M2 ;", f"      RECT 0.000 0.000 {w_um:.3f} {h_um:.3f} ;",
              "    LAYER M3 ;", f"      RECT 0.000 0.000 {w_um:.3f} {h_um:.3f} ;", "  END", f"END {name}\n"]
    return "\n".join(lines)


def parse_lef_pins(lef_path: Path):
    txt = Path(lef_path).read_text()
    pins = re.findall(r"^\s*PIN\s+(\S+)\s*\n\s*DIRECTION\s+(\S+)\s*;", txt, re.M)
    buses, scalars = {}, []
    for nm, dr in pins:
        if nm in ("VDD", "VSS") or dr == "INOUT": continue
        m = re.match(r"^([^\[]+)\[(\d+)\]$", nm)
        if m: buses.setdefault((m.group(1), dr), []).append(int(m.group(2)))
        else: scalars.append((nm, 1, dr))
    out = list(scalars)
    for (b, dr), idxs in sorted(buses.items()):
        out.append((b, max(idxs) + 1, dr))
    return out


def write_macro_lib(path: Path, lib_name: str, cells_info: list):
    bws = set()
    cstrs = []
    for mname, area, ps, edyn, lk in cells_info:
        e_edge = max(0.01, edyn * 500.0)
        out_t = (
            " max_capacitance : 800.0 ; max_transition : 380.0 ; related_power_pin : VDD ; related_ground_pin : VSS ; "
            "timing () { related_pin : \"clk\" ; timing_type : rising_edge ; "
            "cell_rise (t_2x2) { values (\"22.0, 38.0\", \"28.0, 46.0\") ; } "
            "cell_fall (t_2x2) { values (\"22.0, 38.0\", \"28.0, 46.0\") ; } "
            "rise_transition (t_2x2) { values (\"12.0, 28.0\", \"15.0, 34.0\") ; } "
            "fall_transition (t_2x2) { values (\"12.0, 28.0\", \"15.0, 34.0\") ; } } "
        )
        in_t = (
            " related_power_pin : VDD ; related_ground_pin : VSS ; "
            "timing () { related_pin : \"clk\" ; timing_type : setup_rising ; "
            "rise_constraint (c_2x2) { values (\"18.0, 18.0\", \"18.0, 18.0\") ; } "
            "fall_constraint (c_2x2) { values (\"18.0, 18.0\", \"18.0, 18.0\") ; } } "
            "timing () { related_pin : \"clk\" ; timing_type : hold_rising ; "
            "rise_constraint (c_2x2) { values (\"8.0, 8.0\", \"8.0, 8.0\") ; } "
            "fall_constraint (c_2x2) { values (\"8.0, 8.0\", \"8.0, 8.0\") ; } } "
        )
        ck_t = (
            f" clock : true ; related_power_pin : VDD ; related_ground_pin : VSS ; "
            f"internal_power () {{ related_pg_pin : VDD ; "
            f"rise_power (p_1d) {{ values (\"{e_edge:.2f}, {e_edge:.2f}\") ; }} "
            f"fall_power (p_1d) {{ values (\"{e_edge:.2f}, {e_edge:.2f}\") ; }} }} "
        )
        lines = [
            f"  cell ({mname}) {{", f"    area : {area:.2f} ;", f"    cell_leakage_power : {max(1.0, lk*1e6):.1f} ;",
            "    dont_touch : true ;", "    dont_use : true ;",
            "    pg_pin (VDD) { pg_type : primary_power ; voltage_name : VDD ; }",
            "    pg_pin (VSS) { pg_type : primary_ground ; voltage_name : VSS ; }",
        ]
        for nm, w, dr in ps:
            dstr = "input" if dr == "INPUT" else "output"
            ex = ck_t if nm == "clk" else (out_t if dr == "OUTPUT" else in_t)
            if w == 1: lines.append(f"    pin ({nm}) {{ direction : {dstr} ; capacitance : 2.0 ; {ex}}}")
            else:
                bws.add(w)
                lines.append(f"    bus ({nm}) {{ bus_type : bus_{w} ; direction : {dstr} ; capacitance : 2.0 ; {ex}}}")
        lines.append("  }")
        cstrs.append("\n".join(lines))
    bt = "\n".join(f"  type (bus_{w}) {{ base_type : array ; data_type : bit ; bit_width : {w} ; bit_from : {w-1} ; bit_to : 0 ; downto : true ; }}" for w in sorted(bws))
    path.write_text(
        f"library ({lib_name}) {{\n"
        "  delay_model : table_lookup ; time_unit : \"1ps\" ; voltage_unit : \"1V\" ; current_unit : \"1mA\" ;\n"
        "  leakage_power_unit : \"1pW\" ; pulling_resistance_unit : \"1kohm\" ; capacitive_load_unit (1, ff) ;\n"
        "  voltage_map (VDD, 0.70) ; voltage_map (VSS, 0.0) ; nom_process : 1.0 ; nom_voltage : 0.70 ; nom_temperature : 25.0 ;\n"
        "  slew_derate_from_library : 1.0 ; input_threshold_pct_rise : 50.0 ; input_threshold_pct_fall : 50.0 ;\n"
        "  output_threshold_pct_rise : 50.0 ; output_threshold_pct_fall : 50.0 ;\n"
        "  slew_lower_threshold_pct_rise : 10.0 ; slew_upper_threshold_pct_rise : 90.0 ;\n"
        "  slew_lower_threshold_pct_fall : 10.0 ; slew_upper_threshold_pct_fall : 90.0 ; default_max_transition : 380.0 ;\n"
        "  lu_table_template (t_2x2) { variable_1 : input_net_transition ; variable_2 : total_output_net_capacitance ; index_1 (\"10.0, 120.0\") ; index_2 (\"1.0, 500.0\") ; }\n"
        "  lu_table_template (c_2x2) { variable_1 : constrained_pin_transition ; variable_2 : related_pin_transition ; index_1 (\"10.0, 120.0\") ; index_2 (\"10.0, 120.0\") ; }\n"
        "  power_lut_template (p_1d) { variable_1 : input_transition_time ; index_1 (\"10.0, 120.0\") ; }\n"
        + bt + "\n" + "\n".join(cstrs) + "\n}\n"
    )


def parse_spef_cap_pf(spef_p: Path):
    txt = spef_p.read_text()
    cu = 1.0
    m = re.search(r"\*C_UNIT\s+([0-9.]+)\s+(\S+)", txt)
    if m:
        if m.group(2).upper() == "FF": cu = float(m.group(1)) * 1e-3
        elif m.group(2).upper() == "PF": cu = float(m.group(1))
    tot, n = 0.0, 0
    for m2 in re.finditer(r"^\*D_NET\s+\S+\s+([0-9.eE+-]+)", txt, re.M):
        tot += float(m2.group(1)) * cu; n += 1
    return round(tot, 3), n


def run_d2_lane(threads: int):
    t0 = time.perf_counter()
    lane_name = "d2_dense_1l_lane_tile"
    wdir = FC_ROOT / "d2_dense_1l" / lane_name
    wdir.mkdir(parents=True, exist_ok=True)
    clefs = FC_ROOT / "d2_dense_1l" / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    tracks = FC_ROOT / "d2_dense_1l" / "make_tracks_safe.tcl"
    tracks.write_text(SAFE_TRACKS_TCL)

    # Sanitize d2_w1 & d2_w2 + reuse clean Pass-1 LEFs
    clean = {
        "d2_w1_bitser_cse_80x256_p4":     sanitize_lef(LEF_CACHE / "d2_w1_bitser_cse_80x256_p4.lef", clefs / "d2_w1_bitser_cse_80x256_p4.lef", pg_pitch=28.0),
        "d2_w2_c32_bitser_cse_256x80_p4": sanitize_lef(LEF_CACHE / "d2_w2_c32_bitser_cse_256x80_p4.lef", clefs / "d2_w2_c32_bitser_cse_256x80_p4.lef", pg_pitch=28.0),
        "blk_exactnorm_96_p6_u60":        LEF_CACHE / "blk_exactnorm_96_p6_u60.lef",
        "wg_head_bitpar_p4_96x52_u60":    LEF_CACHE / "wg_head_bitpar_p4_96x52_u60.lef",
        "blk_nibble_softmax_p10_u60":     LEF_CACHE / "blk_nibble_softmax_p10_u60.lef",
        "blk_tans4b_p7_u60":              LEF_CACHE / "blk_tans4b_p7_u60.lef",
    }
    aux_specs = {
        "sram_hfv3_72kb_6t": {
            "w": 216.000, "h": 108.000, "e070": 11.5, "lk070": 240.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 12, "INPUT"),
                  ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
        },
        "rom_d2_12kb": {
            "w": 32.400, "h": 45.360, "e070": 1.4, "lk070": 20.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 11, "INPUT")],
            "E": [("rdata", 48, "OUTPUT")],
        },
    }
    aux_lef = clefs / "d2_aux.lef"
    chunks = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS\n"]
    lib_cells = []
    for mn, cfg in aux_specs.items():
        pbe, all_ps = {}, []
        for ed in ("S", "N", "W", "E"):
            if ed in cfg: pbe[ed] = expand_pins(cfg[ed]); all_ps.extend(cfg[ed])
        chunks.append(make_aux_lef(mn, cfg["w"], cfg["h"], pbe))
        lib_cells.append((mn, cfg["w"] * cfg["h"], all_ps, cfg["e070"], cfg["lk070"]))
    chunks.append("END LIBRARY\n")
    aux_lef.write_text("\n".join(chunks))

    for mn, lp in clean.items():
        m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
        lib_cells.append((mn, float(m_sz.group(1)) * float(m_sz.group(2)), parse_lef_pins(lp), 11.0, 210.0))
    leaf_lib = FC_ROOT / "d2_dense_1l" / "d2_leaf_070v.lib"
    write_macro_lib(leaf_lib, "d2_leaf_070v", lib_cells)

    LANE_W, LANE_H = 324.000, 345.600
    net_v  = wdir / f"{lane_name}.v"
    odb_p  = wdir / f"{lane_name}.odb"
    def_p  = wdir / f"{lane_name}.def"
    lef_p  = wdir / f"{lane_name}.lef"
    rv_p   = wdir / f"{lane_name}_routed.v"
    spef_p = wdir / f"{lane_name}.spef"
    drc_p  = wdir / f"{lane_name}.drc"
    gd_p   = wdir / "route.guide"

    # Pure structural Verilog (zero Yosys needed on legion-wsl!)
    net_v.write_text(f"""module {lane_name} (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        lane_en,
  input  wire        mode_enc,
  input  wire [3:0]  stream_id,
  input  wire [31:0] lane_in,
  output wire [31:0] lane_out
);
  wire [63:0]  cp_rd;
  wire [47:0]  rm_rd;
  wire [767:0] w1_y;
  wire [239:0] w2_y;
  wire [1:0]   w1_sel, w2_sel;
  wire [383:0] en_y;
  wire [311:0] h0_y;
  wire [95:0]  f0, c0, f1, c1;
  wire [3:0]   sym0, sym1;
  wire [5:0]   ob0, ob1;
  wire [11:0]  st0, st1;
  wire ov0, ni0, ov1, ni1;

  assign lane_out = {{sym1, sym0, ob1, ob0, st0[9:0], w2_sel}};

  sram_hfv3_72kb_6t u_sram_hfv3 (.clk(clk), .ce(lane_en), .we(mode_enc), .addr({{lane_in[7:0], stream_id}}), .wdata({{lane_in, lane_in}}), .rdata(cp_rd));
  rom_d2_12kb       u_rom_d2    (.clk(clk), .ce(lane_en), .addr({{lane_in[6:0], stream_id}}), .rdata(rm_rd));

  d2_w1_bitser_cse_80x256_p4     u_w1 (.clk(clk), .ph(stream_id[1:0]), .x_ser({{cp_rd[47:0], lane_in}}), .y_piso_out(w1_y), .y_slice_sel(w1_sel));
  d2_w2_c32_bitser_cse_256x80_p4 u_w2 (.clk(clk), .ph(stream_id[1:0]), .chunk_en({{stream_id, lane_in[3:0]}}), .x_ser(w1_y[255:0]), .y_piso_out(w2_y), .y_slice_sel(w2_sel));

  blk_exactnorm_96_p6_u60     u_exactnorm (.clk(clk), .x_in({{w2_y, rm_rd, cp_rd[63:0], lane_in}}), .y_out(en_y));
  wg_head_bitpar_p4_96x52_u60 u_head0     (.clk(clk), .x_in(en_y[287:0]), .y_out(h0_y));

  blk_nibble_softmax_p10_u60 u_sm0 (.clk(clk), .logits_in(h0_y[95:0]),   .freq_out(f0), .cdf_out(c0));
  blk_nibble_softmax_p10_u60 u_sm1 (.clk(clk), .logits_in(h0_y[191:96]), .freq_out(f1), .cdf_out(c1));

  blk_tans4b_p7_u60 u_tans0 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[3:0]), .in_bits(lane_in[9:4]), .freq_in(f0), .cdf_in(c0),
    .sym_out(sym0), .out_bits(ob0), .out_valid(ov0), .need_in(ni0), .state_out(st0));
  blk_tans4b_p7_u60 u_tans1 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[13:10]), .in_bits(lane_in[19:14]), .freq_in(f1), .cdf_in(c1),
    .sym_out(sym1), .out_bits(ob1), .out_valid(ov1), .need_in(ni1), .state_out(st1));
endmodule
""")

    # Airy 3-row non-overlapping floorplan inside 324.000 x 345.600 um (M7 straps strictly at x=3.16 & 317.16!)
    places = [
        ("u_sram_hfv3",  10.800,   6.480, "R0"),
        ("u_rom_d2",    237.600,   6.480, "R0"),
        ("u_tans0",     280.800,   6.480, "R0"),
        ("u_tans1",     280.800,  43.200, "R0"),
        ("u_exactnorm",  12.960, 129.600, "R0"),
        ("u_head0",     103.680, 129.600, "R0"),
        ("u_sm0",       194.400, 129.600, "R0"),
        ("u_sm1",       259.200, 129.600, "R0"),
        ("u_w1",         19.440, 211.680, "R0"),
        ("u_w2",        179.280, 224.640, "R0"),
    ]
    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for inst, xm, ym, ori in places:
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )
    read_lefs = "\n".join(f"read_lef {lp}" for lp in clean.values())
    read_libs = "\n".join(f"read_liberty {lb}" for lb in SL_LIBS)
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    m_cells   = " ".join(list(clean.keys()) + list(aux_specs.keys()))

    tcl_p = wdir / f"run_{lane_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {TECH_LEF}
read_lef {SC_LEF_SL}
{read_lefs}
read_lef {aux_lef}
{read_libs}
read_liberty {leaf_lib}
read_verilog {net_v}
link_design {lane_name}
{dont_use}

create_clock -name clk -period 1050.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]

initialize_floorplan -die_area "0 0 {LANE_W:.3f} {LANE_H:.3f}" \\
  -core_area "2.160 2.160 {LANE_W-2.160:.3f} {LANE_H-2.160:.3f}" \\
  -site asap7sc7p5t
source {tracks}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region left:* -pin_names [pin_names_of {{clk rst_n lane_en mode_enc stream_id* lane_in* lane_out*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name d2_grid -voltage_domains CORE
add_pdn_stripe -grid d2_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid d2_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 314.0 -offset 1.0
add_pdn_stripe -grid d2_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid d2_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid d2_grid -layers {{M1 M7}}
add_pdn_connect -grid d2_grid -layers {{M7 M8}}
add_pdn_connect -grid d2_grid -layers {{M8 M9}}
define_pdn_grid -macro -name d2_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid d2_macro_grid -layers {{M7 M8}}
pdngen

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.12
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
puts "=== D2_LANE_COMPLETE ==="
""")
    print(f"=== [LEGION-WSL 14T] Hardening {lane_name} ({LANE_W:.1f}x{LANE_H:.1f} um, 10 macros) ===", flush=True)
    log_p = wdir / "openroad_lane.log"
    with open(log_p, "w") as lf:
        p = subprocess.run([str(OR_BIN), "-no_init", "-exit", str(tcl_p)], stdout=lf, stderr=subprocess.STDOUT, text=True, cwd=str(wdir))
    txt = log_p.read_text()
    drc_c = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    assert p.returncode == 0 and drc_c == 0 and lef_p.exists() and spef_p.exists(), (
        f"D2 lane failed rc={p.returncode} DRC={drc_c}:\n" + "\n".join(txt.splitlines()[-30:])
    )
    cap_pf, n_nets = parse_spef_cap_pf(spef_p)
    wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", txt)
    wl_um = float(wl_m[-1]) if wl_m else 0.0
    sanitize_lef(lef_p, clefs / f"{lane_name}.lef", pg_pitch=32.0)
    res = {
        "name": lane_name, "host": "legion-wsl", "w_um": LANE_W, "h_um": LANE_H,
        "area_um2": round(LANE_W * LANE_H, 2), "n_macros": 10, "tritonroute_drc": drc_c,
        "wirelength_um": round(wl_um, 1), "spef_nets": n_nets, "spef_cap_pf": cap_pf,
        "wall_s": round(time.perf_counter() - t0, 2),
        "artifacts": {"odb": str(odb_p), "def": str(def_p), "lef": str(clefs / f"{lane_name}.lef"), "spef": str(spef_p), "routed_v": str(rv_p)},
    }
    (FC_ROOT / "d2_dense_1l" / "d2_lane_tile_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[LEGION D2 LANE DONE] {lane_name}: {LANE_W:.1f}x{LANE_H:.1f} um | DRC={drc_c} | WL={wl_um/1e3:.1f} mm C_spef={cap_pf:.2f} pF ({res['wall_s']}s)", flush=True)


def run_pc_bank(design_id: str, threads: int):
    """Build & route pitch-matched 343.872 um 1-PC Unified Design B + 2b Pass-Through Bank on legion-wsl."""
    t0 = time.perf_counter()
    cfg_map = {
        "u0_k2_1l":    {"lane_name": "u0_k2_1l_lane_tile_u60", "lane_lef": LEF_CACHE / "u0_k2_1l_lane_tile_u60.lef", "n_lanes": 8, "e_lane": 65.4, "lk_lane": 1381.0},
        "d1_k2_2l":    {"lane_name": "d1_k2_2l_lane_tile",     "lane_lef": LEF_CACHE / "d1_k2_2l_lane_tile.lef",     "n_lanes": 8, "e_lane": 82.0, "lk_lane": 1950.0},
        "d2_dense_1l": {"lane_name": "d2_dense_1l_lane_tile",  "lane_lef": FC_ROOT / "d2_dense_1l/clean_lefs/d2_dense_1l_lane_tile.lef", "n_lanes": 8, "e_lane": 76.0, "lk_lane": 1700.0},
    }
    dc = cfg_map[design_id]
    lane_name = dc["lane_name"]
    lane_lef  = dc["lane_lef"]
    n_lanes   = dc["n_lanes"]

    tag_short = design_id.split("_")[0]
    bank_name = f"pc_bank_{tag_short}_cap_bw"
    ctrl_name = "pc_hbm3e_ctrl_cap_bw"
    wroot = FC_ROOT / design_id
    wroot.mkdir(parents=True, exist_ok=True)
    clefs = wroot / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    tracks = wroot / "make_tracks_safe.tcl"
    tracks.write_text(SAFE_TRACKS_TCL)

    # Sanitize latest Pass-Through controller LEF from LEF_CACHE
    ctrl_lef_clean = sanitize_lef(LEF_CACHE / "pc_hbm3e_ctrl_cap_bw.lef", clefs / "pc_hbm3e_ctrl_cap_bw.lef", pg_pitch=32.0)
    aux_lef = LEF_CACHE / "hbm_u0_aux.lef"

    def get_sz(lp: Path):
        m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
        return float(m.group(1)), float(m.group(2))

    lane_w, lane_h = get_sz(lane_lef)
    ctrl_w, ctrl_h = get_sz(ctrl_lef_clean)
    meta_w, meta_h = 75.600, 45.360
    buf_w,  buf_h  = 69.120, 43.200
    avfs_w, avfs_h = 21.600, 23.760

    PC_W = 343.872  # Exact multiple of 0.432, 0.048 (M4/M5), AND 0.064 (M6/M7)!
    LANE_PITCH_Y = snap(lane_h + 2.160, 8.640)  # Exact lcm(0.270, 0.048, 0.064) = 8.640 um!

    # Align ALL South macros (esp. u_ctrl w/ M6/M7 pins!) to lcm(0.432,0.064)=1.728 X & lcm(0.270,0.064)=8.640 Y!
    y_south = 8.640
    x_meta = 6.912
    x_ctrl = snap(x_meta + meta_w + 10.800, 1.728)
    x_buf  = snap(x_ctrl + ctrl_w + 8.640, 1.728)
    if x_buf + buf_w + 4.320 + avfs_w <= PC_W - 3.456:
        x_avfs = snap(x_buf + buf_w + 4.320, 1.728); y_avfs = y_south
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_south + buf_h, y_avfs + avfs_h)
    else:
        x_avfs = x_buf; y_avfs = snap(y_south + buf_h + 4.320, 8.640)
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_avfs + avfs_h)

    y_lane_start = snap(south_top + 21.600, 8.640)
    bank_h = snap(y_lane_start + n_lanes * LANE_PITCH_Y + 8.640, 8.640)

    # Parse aux pins from hbm_u0_aux.lef for Liberty generation
    aux_txt = aux_lef.read_text()
    lib_cells = []
    for mn, ed, lk in [("sram_mtc_9kb_6t", 4.2, 45.0), ("sram_beatbuf_8kb_6t", 3.5, 35.0), ("blk_avfs_canary_500", 0.4, 15.0)]:
        m_blk = re.search(rf"MACRO {mn}\b.*?END {mn}", aux_txt, re.S)
        assert m_blk
        tmp_p = clefs / f"_tmp_{mn}.lef"
        tmp_p.write_text(m_blk.group(0))
        mw, mh = get_sz(tmp_p)
        lib_cells.append((mn, mw * mh, parse_lef_pins(tmp_p), ed, lk))
        tmp_p.unlink()
    lib_cells.append((ctrl_name, ctrl_w * ctrl_h, parse_lef_pins(ctrl_lef_clean), 15.0, 520.0))
    lib_cells.append((lane_name, lane_w * lane_h, parse_lef_pins(lane_lef), dc["e_lane"], dc["lk_lane"]))

    bank_lib = wroot / f"{bank_name}_macros_070v.lib"
    write_macro_lib(bank_lib, f"{bank_name}_macros_070v", lib_cells)

    bdir = wroot / bank_name
    bdir.mkdir(parents=True, exist_ok=True)
    net_v  = bdir / f"{bank_name}.v"
    odb_p  = bdir / f"{bank_name}.odb"
    def_p  = bdir / f"{bank_name}.def"
    lef_p  = bdir / f"{bank_name}.lef"
    rv_p   = bdir / f"{bank_name}_routed.v"
    spef_p = bdir / f"{bank_name}.spef"
    drc_p  = bdir / f"{bank_name}.drc"
    gd_p   = bdir / "route.guide"

    # Structural Verilog wiring ALL updated Tri-Mode Pass-Through ports!
    v = [
        f"module {bank_name} (",
        "  input wire clk, input wire rst_n,",
        "  output wire hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,",
        "  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  output wire hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input wire hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,",
        "  input wire host_req_valid, output wire host_req_ready, input wire host_req_wr,",
        "  input wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,",
        "  input wire host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,",
        "  output wire host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,",
        "  output wire host_resp_valid, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_mode4k, output wire host_resp_passthrough,",
        "  output wire host_resp_bypass, output wire [7:0] host_resp_bursts,",
        "  input wire csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,",
        "  output wire avfs_alert,",
        "  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id, output wire host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace, output wire compact_req, output wire [13:0] compact_slab_id",
        ");",
        "  wire tie_hi, tie_lo;",
        "  TIEHIx1_ASAP7_75t_SL u_tiehi (.H(tie_hi));",
        "  TIELOx1_ASAP7_75t_SL u_tielo (.L(tie_lo));",
        "  wire [7:0] comp_bursts_c = {tie_lo, tie_hi, tie_lo, tie_lo, tie_lo, tie_lo, tie_hi, tie_hi};",
        "  wire [7:0] avfs_canary_code, avfs_vdd_trim;",
        "  wire buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
        "  wire codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k; wire [2:0] codec_lane_id; wire [3:0] codec_stream_id;",
        "  wire [7:0] codec_in_bursts; wire codec_in_valid, codec_out_ready; wire [255:0] codec_in_data, lane_out_bus;",
        "  wire [15:0] stat_hits, stat_misses, stat_pt_ops;",
        "  wire mtc_sram_ce, mtc_sram_we; wire [7:0] mtc_sram_addr; wire [255:0] mtc_data_wdata, mtc_data_rdata;",
        "  wire [71:0] mtc_tag_wdata, mtc_tag_rdata; wire [3:0] mtc_tag_way_we;",
        "  wire [13:0] stat_active_slab; wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;",
        "  blk_avfs_canary_500 u_avfs (.clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));",
        "  sram_beatbuf_8kb_6t u_buf_sram (.clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr), .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));",
        "  sram_mtc_9kb_6t u_meta_sram (.clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr), .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata), .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));",
        """  pc_hbm3e_ctrl_cap_bw u_ctrl (
    .clk(clk), .rst_n(rst_n),
    .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
    .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
    .cfg_passthrough_all(cfg_passthrough_all),
    .cfg_btt_base_burst(cfg_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
    .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
    .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_wr(host_req_wr),
    .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr),
    .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
    .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
    .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
    .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
    .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k), .host_resp_passthrough(host_resp_passthrough),
    .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
    .host_resp_bypass(host_resp_bypass), .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
    .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
    .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
    .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
    .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
    .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
    .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
    .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
    .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
    .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
    .codec_clk_en(codec_clk_en),
    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(tie_hi), .codec_cmd_enc(codec_cmd_enc),
    .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
    .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(tie_hi), .codec_in_data(codec_in_data),
    .codec_out_valid(tie_hi), .codec_out_ready(codec_out_ready), .codec_out_data(lane_out_bus),
    .codec_done(codec_in_valid), .codec_bypass_flag(tie_lo), .codec_out_bursts(comp_bursts_c),
    .compact_req(compact_req), .compact_slab_id(compact_slab_id),
    .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
    .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_hits), .stat_mtc_misses(stat_misses),
    .stat_pt_ops(stat_pt_ops)
  );""",
    ]
    for ln in range(n_lanes):
        lo, hi = ln * 32, ln * 32 + 31
        v.append(f"  {lane_name} u_lane_{ln} (.clk(clk), .rst_n(rst_n), .lane_en(codec_clk_en), .mode_enc(codec_cmd_enc), .stream_id(codec_stream_id), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]));")
    v.append("endmodule\n")
    net_v.write_text("\n".join(v))

    placements = [("u_meta_sram", x_meta, y_south, "R0"), ("u_ctrl", x_ctrl, y_south, "R0"),
                  ("u_buf_sram", x_buf, y_south, "R0"), ("u_avfs", x_avfs, y_avfs, "R0")]
    for ln in range(n_lanes):
        placements.append((f"u_lane_{ln}", 17.280, round(y_lane_start + ln * LANE_PITCH_Y, 3), "R0"))

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for inst, xm, ym, ori in placements:
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )

    read_libs = "\n".join(f"read_liberty {lb}" for lb in SL_LIBS)
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    m_cells   = f"{lane_name} {ctrl_name} sram_mtc_9kb_6t sram_beatbuf_8kb_6t blk_avfs_canary_500"
    max_rows_sp = max(200, int((bank_h - y_lane_start - 24.0) / 2.70))

    tcl_p = bdir / f"run_{bank_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {lane_lef}
read_lef {ctrl_lef_clean}
read_lef {aux_lef}
{read_libs}
read_liberty {bank_lib}
read_verilog {net_v}
link_design {bank_name}
{dont_use}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 600.0 [current_design]

initialize_floorplan -die_area "0 0 {PC_W:.3f} {bank_h:.3f}" \\
  -core_area "2.160 2.160 {PC_W-2.160:.3f} {bank_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {tracks}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* csr_* cfg_* compact_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name pc_grid -voltage_domains CORE
add_pdn_ring -grid pc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid pc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid pc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 335.0 -offset 1.5
add_pdn_stripe -grid pc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid pc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid pc_grid -layers {{M1 M7}}
add_pdn_connect -grid pc_grid -layers {{M7 M8}}
add_pdn_connect -grid pc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name pc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid pc_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
set_placement_padding -global -left 2 -right 2
detailed_placement
source {ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
estimate_parasitics -placement
repair_design -max_wire_length 1200

# Zero-overlap 2D West-spine repeater spread (y >= y_lane_start + 8.64, x = 7.02 .. 15.12 -> < 2s DPL, 0 DRT-0255!)
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set y_lo_sp [expr {{int(round(({y_lane_start} + 8.640) * $dbu))}}]
set moved_sp 0
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] != "BLOCK"}} {{
    set col [expr {{$moved_sp % 6}}]
    set row [expr {{$moved_sp / 6}}]
    set ix_j [expr {{int(round((7.020 + $col * 1.404) * $dbu))}}]
    set iy_j [expr {{$y_lo_sp + ($row % {max_rows_sp}) * int(round(2.700 * $dbu))}}]
    $inst setLocation $ix_j $iy_j
    $inst setPlacementStatus PLACED
    incr moved_sp
  }}
}}
puts "SNAPPED_TO_WEST_SPINE_ZERO_OVERLAP=$moved_sp"
detailed_placement -max_displacement {{40 40}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M7 0.10
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
puts "=== LEGION_BANK_COMPLETE ==="
""")
    print(f"=== [LEGION-WSL {threads}T] Hardening {bank_name} ({PC_W:.2f}x{bank_h:.2f} um, {n_lanes}x {lane_name} + Pass-Through {ctrl_name}) ===", flush=True)
    log_p = bdir / "openroad_bank.log"
    with open(log_p, "w") as lf:
        p = subprocess.run([str(OR_BIN), "-no_init", "-exit", str(tcl_p)], stdout=lf, stderr=subprocess.STDOUT, text=True, cwd=str(bdir))
    txt = log_p.read_text()
    drc_c = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    assert p.returncode == 0 and drc_c == 0 and lef_p.exists() and spef_p.exists(), (
        f"Bank {bank_name} failed rc={p.returncode} DRC={drc_c}:\n" + "\n".join(txt.splitlines()[-35:])
    )
    cap_pf, n_nets = parse_spef_cap_pf(spef_p)
    wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", txt)
    wl_um = float(wl_m[-1]) if wl_m else 0.0
    m89 = len(re.findall(r"\b(M8|M9|Pad)\b", def_p.read_text().split("\nNETS ", 1)[1].split("\nEND NETS", 1)[0])) if "\nNETS " in def_p.read_text() else 0
    rv_txt = rv_p.read_text()
    reps = len(re.findall(r"\b(BUF|INV)x[0-9p]+_ASAP7_75t_SL\b", rv_txt))
    hbs  = len(re.findall(r"\bHB[1-4]xp67_ASAP7", rv_txt))
    clean_bank_lef = sanitize_lef(lef_p, clefs / f"{bank_name}.lef", pg_pitch=32.0)
    res = {
        "bank_name": bank_name, "design_id": design_id, "host": "legion-wsl",
        "w_um": PC_W, "h_um": bank_h, "area_mm2": round(PC_W * bank_h / 1e6, 5),
        "n_lanes": n_lanes, "tritonroute_drc": drc_c, "m8_m9_pad_segments": m89,
        "hb_hold_buf_leaks": hbs, "repeaters_count": reps,
        "wirelength_um": round(wl_um, 1), "spef_nets": n_nets, "spef_cap_pf": cap_pf,
        "wall_s": round(time.perf_counter() - t0, 2),
        "artifacts": {"odb": str(odb_p), "def": str(def_p), "lef": str(clean_bank_lef), "spef": str(spef_p), "routed_v": str(rv_p), "drc": str(drc_p)},
    }
    (wroot / f"{bank_name}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[LEGION BANK DONE] {bank_name}: {PC_W:.1f}x{bank_h:.1f} um ({res['area_mm2']:.4f} mm2/PC) | DRC={drc_c} M89={m89} HB={hbs} | WL={wl_um/1e3:.1f} mm C={cap_pf:.2f} pF reps={reps} ({res['wall_s']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["d2_lane", "pc_bank"])
    ap.add_argument("--design", default="u0_k2_1l", choices=["u0_k2_1l", "d1_k2_2l", "d2_dense_1l"])
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    if args.job == "d2_lane":
        run_d2_lane(args.threads)
    elif args.job == "pc_bank":
        run_pc_bank(args.design, args.threads)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["d2_lane", "pc_bank"])
    ap.add_argument("--design", default="u0_k2_1l", choices=["u0_k2_1l", "d1_k2_2l", "d2_dense_1l"])
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()

    b64 = base64.b64encode(REMOTE_LEGION_PY.encode()).decode()
    cmd = f"""set -euo pipefail
mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_legion_worker.py
{b64}
B64EOF
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_legion_worker.py --job {args.job} --design {args.design} --threads {args.threads}
"""
    proc = subprocess.Popen(["ssh", "legion-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Legion worker {args.job} failed rc={rc}")


if __name__ == "__main__":
    main()
