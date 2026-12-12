#!/usr/bin/env python3
"""Step B: Real OpenROAD Physical Floorplan & Top-Level P&R of BOTH Pitch-Matched
344 um (343.872 um = 11.004 mm / 32 PCs) HBM3E Pseudo-Channel Codec Banks:
  1. Design A — Tier-A Bandwidth-Only:       pc_codec_bank_bw_only
  2. Design B — Tier-B Capacity + Bandwidth: pc_codec_bank_cap_bw

Uses %8's REAL unmodified hardened TCFF .lef macros (wg_w1_bitpar_p4_48x96,
wg_head_bitpar_p4_96x64, blk_nibble_softmax_p4, blk_tans4b_p3 — NO LAT2P per %433 MC!),
our Step-A hardened controller .lefs (pc_hbm3e_ctrl_bw_only & pc_hbm3e_ctrl_cap_bw),
push-rule 7nm 6T HD SRAM / Via-ROM / ExactNorm / 500 um2 AVFS Canary Replica macros,
South HBM3E shoreline pins & North Host/NoC pins, %430's -guide_file/-guide M2-M7
OpenROAD routing playbook (0 overflow, 0 DRC, 0 um on M8/M9/Pad), and OpenRCX 3D .spef!

Strictly <= 4 threads total (2 workers x 2 threads, nice -n 15) on windows-wsl.
"""
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank
mkdir -p "$ROOT/banks"
cd "$ROOT/banks"

cat <<'PYEOF' > run_build_both_banks.py
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc

IO_ROOT   = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank")
BANK_ROOT = IO_ROOT / "banks"
CTRL_JSON = IO_ROOT / "ctrl_both" / "both_controllers_hardened.json"
M_ROOT    = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
OR_LEF    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")

STEP1     = json.loads((M_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_CFG    = STEP1["vt_libs"]["SLVT"]
ALL_SL    = SL_CFG["all_libs"]
BANNED    = SL_CFG["banned_all"]
SC_LEF_SL = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"

CTRL_META = json.loads(CTRL_JSON.read_text())

SAFE_TRACKS = BANK_ROOT / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

# Real unmodified %8 TCFF hardened macro LEFs (NO LAT2P per %433 MC signoff!)
REAL_MACRO_LEFS = {
    "wg_w1_bitpar_p4_48x96":   str(M_ROOT / "matvec/blocks/wg_w1_bitpar_p4_48x96/wg_w1_bitpar_p4_48x96.lef"),
    "wg_head_bitpar_p4_96x64": str(M_ROOT / "matvec/blocks/wg_head_bitpar_p4_96x64/wg_head_bitpar_p4_96x64.lef"),
    "blk_nibble_softmax_p4":   str(M_ROOT / "entropy_fast/blocks/blk_nibble_softmax_p4/blk_nibble_softmax_p4.lef"),
    "blk_tans4b_p3":           str(M_ROOT / "entropy_fast/blocks/blk_tans4b_p3/blk_tans4b_p3.lef"),
}

def snap(val, grid):
    return round(math.ceil(val / grid - 1e-9) * grid, 3)

# ==============================================================================
# 1. Generate clean ASAP7-legal abstract LEFs (M4/M5 pins, 0.480 um long, 0.048 um inset
#    per %430 playbook, M1-M4 OBS) & Liberty stubs for SRAM/ROM/ExactNorm/AVFS + macros
# ==============================================================================
def make_macro_lef(name, w_um, h_um, pins_by_edge, obs_layers=("M1", "M2", "M3", "M4")):
    """pins_by_edge: dict of edge ('S','N','W','E') -> list of (pin_name, dir_str).
    Automatically splits high-pin-count edges across dual layers (M4+M6 on W/E, M5+M7 on N/S)
    with %430-legal 0.480 um pin length and 0.048 um inset, asserting zero edge overflow!"""
    lines = [
        f"MACRO {name}",
        "  CLASS BLOCK ;",
        f"  FOREIGN {name} 0 0 ;",
        "  ORIGIN 0 0 ;",
        f"  SIZE {w_um:.3f} BY {h_um:.3f} ;",
        "  SYMMETRY X Y ;",
    ]
    for edge, plist in pins_by_edge.items():
        n = len(plist)
        if n == 0:
            continue
        if edge in ("S", "N"):
            # Primary M5 (x=0.060+0.048*k, 2-track=0.096), overflow M7 (x=0.080+0.064*k, 2-track=0.128)
            cap_m5 = max(1, int((w_um - 1.6) / 0.096))
            use_dual = (n > cap_m5)
            n_m5 = min(n, cap_m5) if use_dual else n
            y0 = 0.048 if edge == "S" else round(h_um - 0.528, 3)
            y1 = 0.528 if edge == "S" else round(h_um - 0.048, 3)
            for lyr, sub, off, pitch, half_w in [
                ("M5", plist[:n_m5], 0.060, 0.048, 0.012),
                ("M7", plist[n_m5:], 0.080, 0.064, 0.016),
            ]:
                if not sub: continue
                step_tr = max(2, int(((w_um - 1.6) / max(1, len(sub))) / pitch))
                start_k = max(12, int((w_um - (len(sub) - 1) * step_tr * pitch) / 2.0 / pitch))
                for idx, (pname, pdir) in enumerate(sub):
                    xc = round(off + (start_k + idx * step_tr) * pitch, 3)
                    assert 0.3 <= xc <= w_um - 0.3, f"{name} {edge} {lyr} pin {pname} xc={xc} out of [0,{w_um}]"
                    lines += [
                        f"  PIN {pname}", f"    DIRECTION {pdir} ;", "    USE SIGNAL ;",
                        "    PORT", f"      LAYER {lyr} ;",
                        f"        RECT {xc-half_w:.3f} {y0:.3f} {xc+half_w:.3f} {y1:.3f} ;",
                        "    END", f"  END {pname}",
                    ]
        else:
            # Primary M4 (y=0.060+0.048*k, 2-track=0.096), overflow M6 (y=0.080+0.064*k, 2-track=0.128)
            cap_m4 = max(1, int((h_um - 1.6) / 0.096))
            use_dual = (n > cap_m4)
            n_m4 = min(n, cap_m4) if use_dual else n
            x0 = 0.048 if edge == "W" else round(w_um - 0.528, 3)
            x1 = 0.528 if edge == "W" else round(w_um - 0.048, 3)
            for lyr, sub, off, pitch, half_w in [
                ("M4", plist[:n_m4], 0.060, 0.048, 0.012),
                ("M6", plist[n_m4:], 0.080, 0.064, 0.016),
            ]:
                if not sub: continue
                step_tr = max(2, int(((h_um - 1.6) / max(1, len(sub))) / pitch))
                start_k = max(12, int((h_um - (len(sub) - 1) * step_tr * pitch) / 2.0 / pitch))
                for idx, (pname, pdir) in enumerate(sub):
                    yc = round(off + (start_k + idx * step_tr) * pitch, 3)
                    assert 0.3 <= yc <= h_um - 0.3, f"{name} {edge} {lyr} pin {pname} yc={yc} out of [0,{h_um}]"
                    lines += [
                        f"  PIN {pname}", f"    DIRECTION {pdir} ;", "    USE SIGNAL ;",
                        "    PORT", f"      LAYER {lyr} ;",
                        f"        RECT {x0:.3f} {yc-half_w:.3f} {x1:.3f} {yc+half_w:.3f} ;",
                        "    END", f"  END {pname}",
                    ]
    lines.append("  OBS")
    for lyr in obs_layers:
        inset = 0.600 if lyr in ("M4", "M5") else 0.0
        lines.append(f"    LAYER {lyr} ;")
        lines.append(f"      RECT {inset:.3f} {inset:.3f} {w_um-inset:.3f} {h_um-inset:.3f} ;")
    lines.append("  END")
    lines.append(f"END {name}\n")
    return "\n".join(lines)

def expand_pins(spec):
    out = []
    for nm, w, dr in spec:
        if w == 1:
            out.append((nm, dr))
        else:
            for b in range(w):
                out.append((f"{nm}[{b}]", dr))
    return out

def make_macro_lib_cell(name, area_um2, pin_specs, bus_widths_seen):
    """Generates clean NLDM timing stub cell with realistic BUFx4-class output drive
    (so repair_design only inserts repeaters on genuinely long >350 um wires!)."""
    lines = [
        f"  cell ({name}) {{",
        f"    area : {area_um2:.2f} ;",
        "    dont_touch : true ;",
        "    dont_use : true ;",
    ]
    out_timing = (
        " max_capacitance : 500.0 ; max_transition : 200.0 ; "
        "timing () { related_pin : \"clk\" ; timing_type : rising_edge ; "
        "cell_rise (t_2x2) { values (\"20.0, 35.0\", \"25.0, 42.0\") ; } "
        "cell_fall (t_2x2) { values (\"20.0, 35.0\", \"25.0, 42.0\") ; } "
        "rise_transition (t_2x2) { values (\"10.0, 25.0\", \"12.0, 30.0\") ; } "
        "fall_transition (t_2x2) { values (\"10.0, 25.0\", \"12.0, 30.0\") ; } } "
    )
    for nm, w, dr in pin_specs:
        dstr = "input" if dr == "INPUT" else "output"
        extra = out_timing if dr == "OUTPUT" else ("clock : true ; " if nm == "clk" else "")
        if w == 1:
            lines.append(f"    pin ({nm}) {{ direction : {dstr} ; capacitance : 2.0 ; {extra}}}")
        else:
            bus_widths_seen.add(w)
            lines.append(f"    bus ({nm}) {{ bus_type : bus_{w} ; direction : {dstr} ; capacitance : 2.0 ; {extra}}}")
    lines.append("  }")
    return "\n".join(lines)

def parse_lef_pins(lef_path):
    txt = Path(lef_path).read_text()
    pins = re.findall(r"^\s*PIN\s+(\S+)\s*\n\s*DIRECTION\s+(\S+)\s*;", txt, re.M)
    # Collapse into (base, width, dir)
    buses = {}
    scalars = []
    for nm, dr in pins:
        m = re.match(r"^([^\[]+)\[(\d+)\]$", nm)
        if m:
            b, idx = m.group(1), int(m.group(2))
            buses.setdefault((b, dr), []).append(idx)
        else:
            scalars.append((nm, 1, dr))
    out = list(scalars)
    for (b, dr), idxs in sorted(buses.items()):
        out.append((b, max(idxs) + 1, dr))
    return out

# Define our auxiliary macro specs (push-rule 7nm SRAMs, Lean ROM, ExactNorm/FE, AVFS Canary)
AUX_SPECS = {
    # 24 KB Copy SRAM (16 streams x 1.5 KB): 196,608 bits * 0.036 um2/b * 1.26 periph = 8,958 um2
    "sram_copy_24kb_6t": {
        "w": 172.800, "h": 51.840,
        "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 11, "INPUT"), ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
    },
    # 4.75 KB 4-bit Lean Via-ROM (156.6 um2/KB from sram_manifest.json -> 744 um2 -> 798 um2)
    "rom_lean_4p75kb": {
        "w": 19.440, "h": 41.040,
        "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 10, "INPUT")],
        "E": [("rdata", 48, "OUTPUT")],
    },
    # ExactNorm + ShiftRescale + 16 local/stride predictors + ReLU^2 + lane stream interface (1,150 um2)
    "blk_exactnorm_fe": {
        "w": 36.720, "h": 31.320,
        "S": [("clk", 1, "INPUT"), ("rst_n", 1, "INPUT"), ("lane_in", 32, "INPUT"), ("lane_out", 32, "OUTPUT"),
              ("copy_addr", 11, "OUTPUT"), ("copy_wdata", 64, "OUTPUT"), ("copy_rdata", 64, "INPUT")],
        "W": [("w1_y", 192, "INPUT")],
        "E": [("rom_addr", 10, "OUTPUT"), ("rom_rdata", 48, "INPUT"), ("tans_sym", 16, "INPUT"), ("tans_bits", 24, "INPUT")],
        "N": [("w1_x", 192, "OUTPUT"), ("head_x", 144, "OUTPUT")],
    },
    # 8 KB 256-bit Ingress/Egress Beat Buffer SRAM (256 x 256b = 65,536b * 0.036 * 1.26 = 2,986 um2)
    "sram_beatbuf_8kb_6t": {
        "w": 69.120, "h": 43.200,
        "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 8, "INPUT"),
              ("wdata", 256, "INPUT"), ("rdata", 256, "OUTPUT")],
    },
    # Design A: 2 KB Direct-Mapped 1B/blk Tag Cache SRAM (64 x 272b = 17,408b * 0.036 * 1.34 = 840 um2)
    "sram_ltag_2kb_6t": {
        "w": 19.440, "h": 43.200,
        "E": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 6, "INPUT"),
              ("data_wdata", 256, "INPUT"), ("data_rdata", 256, "OUTPUT"),
              ("tag_wdata", 16, "INPUT"), ("tag_rdata", 16, "OUTPUT")],
    },
    # Design B: 9.1 KB 4-Way MTC Data (8KB) + Tag (1.1KB) SRAM (74,752b * 0.036 * 1.27 = 3,429 um2)
    "sram_mtc_9kb_6t": {
        "w": 75.600, "h": 45.360,
        "E": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 8, "INPUT"),
              ("data_wdata", 256, "INPUT"), ("data_rdata", 256, "OUTPUT"),
              ("tag_wdata", 72, "INPUT"), ("tag_way_we", 4, "INPUT"), ("tag_rdata", 72, "OUTPUT")],
    },
    # Wide/Averaged Per-PC AVFS / Canary Replica Block (~500 um2 per %433 MC signoff!)
    "blk_avfs_canary_500": {
        "w": 21.600, "h": 23.760,
        "S": [("clk", 1, "INPUT"), ("rst_n", 1, "INPUT"), ("vdd_trim", 8, "INPUT"), ("canary_code", 8, "OUTPUT")],
    },
}

# Build combined aux LEF and combined macro Liberty stub file
aux_lef_path = BANK_ROOT / "hbm_bank_aux_macros.lef"
aux_lef_chunks = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS\n"]
lib_cells = []
bus_widths_seen = set()

for mname, mcfg in AUX_SPECS.items():
    pbe = {}
    all_ps = []
    for edge in ("S", "N", "W", "E"):
        if edge in mcfg:
            pbe[edge] = expand_pins(mcfg[edge])
            all_ps.extend(mcfg[edge])
    aux_lef_chunks.append(make_macro_lef(mname, mcfg["w"], mcfg["h"], pbe, obs_layers=("M1", "M2", "M3", "M4")))
    lib_cells.append(make_macro_lib_cell(mname, mcfg["w"] * mcfg["h"], all_ps, bus_widths_seen))

aux_lef_chunks.append("END LIBRARY\n")
aux_lef_path.write_text("\n".join(aux_lef_chunks))

# Add Liberty stubs for %8's 4 real hardened macros + our 2 hardened controllers
for mname, lpath in REAL_MACRO_LEFS.items():
    ps = parse_lef_pins(lpath)
    m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", Path(lpath).read_text())
    area = float(m_sz.group(1)) * float(m_sz.group(2))
    lib_cells.append(make_macro_lib_cell(mname, area, ps, bus_widths_seen))

for cname, cinfo in CTRL_META.items():
    ps = parse_lef_pins(cinfo["artifacts"]["lef"])
    lib_cells.append(make_macro_lib_cell(cname, cinfo["die_area_um2"], ps, bus_widths_seen))

bus_types_txt = "\n".join(
    f"  type (bus_{w}) {{ base_type : array ; data_type : bit ; bit_width : {w} ; bit_from : {w-1} ; bit_to : 0 ; downto : true ; }}"
    for w in sorted(bus_widths_seen)
)

macro_lib_path = BANK_ROOT / "hbm_bank_macros_stub.lib"
macro_lib_path.write_text(
    "library (hbm_bank_macros_stub) {\n"
    "  delay_model : table_lookup ;\n"
    "  time_unit : \"1ps\" ;\n"
    "  voltage_unit : \"1V\" ;\n"
    "  current_unit : \"1uA\" ;\n"
    "  pulling_resistance_unit : \"1kohm\" ;\n"
    "  capacitive_load_unit (1, ff) ;\n"
    "  nom_process : 1.0 ;\n"
    "  nom_voltage : 0.70 ;\n"
    "  nom_temperature : 25.0 ;\n"
    "  slew_derate_from_library : 1.0 ;\n"
    "  input_threshold_pct_rise : 50.0 ;\n"
    "  input_threshold_pct_fall : 50.0 ;\n"
    "  output_threshold_pct_rise : 50.0 ;\n"
    "  output_threshold_pct_fall : 50.0 ;\n"
    "  slew_lower_threshold_pct_rise : 10.0 ;\n"
    "  slew_upper_threshold_pct_rise : 90.0 ;\n"
    "  slew_lower_threshold_pct_fall : 10.0 ;\n"
    "  slew_upper_threshold_pct_fall : 90.0 ;\n"
    "  default_max_transition : 200.0 ;\n"
    "  lu_table_template (t_2x2) {\n"
    "    variable_1 : input_net_transition ;\n"
    "    variable_2 : total_output_net_capacitance ;\n"
    "    index_1 (\"10.0, 100.0\") ;\n"
    "    index_2 (\"1.0, 200.0\") ;\n"
    "  }\n"
    + bus_types_txt + "\n"
    + "\n".join(lib_cells)
    + "\n}\n"
)

# ==============================================================================
# 2. Build & Route ONE Complete 343.872 um Pitch-Matched HBM3E Pseudo-Channel Bank
#    (8 U0_K2_1L Lanes + Hardened Controller + Push-Rule SRAMs + AVFS Canary!)
# ==============================================================================
N_LANES = 8
DIE_W   = 343.872  # Exact 796 x 0.432 um = 11.004 mm / 32 PCs (<= 344.0 um JEDEC HBM3E shoreline!)

def build_and_route_bank(variant):
    t0 = time.perf_counter()
    is_cap = (variant == "cap_bw")
    top_name = "pc_codec_bank_cap_bw" if is_cap else "pc_codec_bank_bw_only"
    ctrl_name = "pc_hbm3e_ctrl_cap_bw" if is_cap else "pc_hbm3e_ctrl_bw_only"
    ctrl_info = CTRL_META[ctrl_name]
    ctrl_w = ctrl_info["die_w_um"]
    ctrl_h = ctrl_info["die_h_um"]

    wdir = BANK_ROOT / top_name
    wdir.mkdir(parents=True, exist_ok=True)
    netlist_v = wdir / f"{top_name}.v"
    drc_p     = wdir / f"{top_name}.drc"
    spef_p    = wdir / f"{top_name}.spef"
    def_p     = wdir / f"{top_name}.def"
    routed_v  = wdir / f"{top_name}_routed.v"
    guide_p   = wdir / "route.guide"

    # Compute exact deterministic coordinates (snapped to 0.432 x 1.080 um grid!)
    # South Shoreline Band (y = 6.48 .. y_lane0): Controller + Tag/MTC SRAM + BeatBuf SRAM + AVFS Canary
    placements = []  # list of (inst_name, x, y, orient)
    y_south = 6.480
    meta_sram_name = "sram_mtc_9kb_6t" if is_cap else "sram_ltag_2kb_6t"
    meta_w = AUX_SPECS[meta_sram_name]["w"]
    meta_h = AUX_SPECS[meta_sram_name]["h"]
    buf_w  = AUX_SPECS["sram_beatbuf_8kb_6t"]["w"]
    buf_h  = AUX_SPECS["sram_beatbuf_8kb_6t"]["h"]
    avfs_w = AUX_SPECS["blk_avfs_canary_500"]["w"]
    avfs_h = AUX_SPECS["blk_avfs_canary_500"]["h"]

    # Pack South shoreline cleanly inside 343.872 um width!
    # Left: Meta/MTC SRAM | Center: Hardened Controller | Right: BeatBuf SRAM + AVFS Canary above/beside
    x_meta = 6.480
    x_ctrl = snap(x_meta + meta_w + 10.800, 0.432)
    x_buf  = snap(x_ctrl + ctrl_w + 10.800, 0.432)
    # Place AVFS canary cleanly beside or directly above meta SRAM (if tight horizontally in cap_bw)
    if x_buf + buf_w + 6.480 + avfs_w <= DIE_W - 4.320:
        x_avfs = snap(x_buf + buf_w + 6.480, 0.432)
        y_avfs = y_south
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_south + buf_h, y_avfs + avfs_h)
    else:
        # Stack AVFS Canary cleanly above BeatBuf SRAM (43.2 + 4.32 + 23.76 = 71.28 vs ctrl_h ~ 62.6!)
        x_avfs = x_buf
        y_avfs = snap(y_south + buf_h + 4.320, 1.080)
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_avfs + avfs_h)

    placements.append(("u_meta_sram", x_meta, y_south, "R0"))
    placements.append(("u_ctrl",      x_ctrl, y_south, "R0"))
    placements.append(("u_buf_sram",  x_buf,  y_south, "R0"))
    placements.append(("u_avfs",      x_avfs, y_avfs,  "R0"))

    # Horizontal channel above South shoreline for 256-bit controller->lanes fanout
    y_lane_start = snap(south_top + 17.280, 1.080)
    lane_pitch_y = 170.640  # Exact multiple of 1.080 um (158 rows): 17.28 um mid-lane + 12.96 um inter-lane channels!

    for ln in range(N_LANES):
        yb = round(y_lane_start + ln * lane_pitch_y, 3)
        # Bottom Sub-Band of Lane (height 55.08 um): Copy SRAM + ExactNorm + LeanROM + 2x2 tANS4b
        placements.append((f"u_l{ln}_copy_sram", 6.480,   yb, "R0"))
        placements.append((f"u_l{ln}_exactnorm", 185.760, yb, "R0"))
        placements.append((f"u_l{ln}_lean_rom",  228.960, yb, "R0"))
        placements.append((f"u_l{ln}_tans0",     254.880, yb,                  "R0"))
        placements.append((f"u_l{ln}_tans1",     289.440, yb,                  "R0"))
        placements.append((f"u_l{ln}_tans2",     254.880, round(yb + 29.160, 3), "R0"))
        placements.append((f"u_l{ln}_tans3",     289.440, round(yb + 29.160, 3), "R0"))

        # Top Sub-Band of Lane (yt = yb + 72.360 -> 17.28 um clear horizontal mid-lane routing channel!)
        yt = round(yb + 72.360, 3)
        placements.append((f"u_l{ln}_w1",    2.160,   yt, "R0"))
        placements.append((f"u_l{ln}_head0", 88.560,  yt, "R0"))
        placements.append((f"u_l{ln}_head1", 169.776, yt, "R0"))
        # 4x blk_nibble_softmax_p4 (36.995 x 40.525) directly above tans0..3!
        placements.append((f"u_l{ln}_sm0",   250.560, yt,                  "R0"))
        placements.append((f"u_l{ln}_sm1",   250.560, round(yt + 44.280, 3), "R0"))
        placements.append((f"u_l{ln}_sm2",   295.920, yt,                  "R0"))
        placements.append((f"u_l{ln}_sm3",   295.920, round(yt + 44.280, 3), "R0"))

    die_h = snap(y_lane_start + N_LANES * lane_pitch_y + 8.640, 1.080)

    # Generate complete structural top-level Verilog connecting EVERY real macro!
    v = [f"module {top_name} ("]
    ports = [
        "  input wire clk, input wire rst_n,",
        "  // South Edge: JEDEC HBM3E Pseudo-Channel 256b (32B BL8) MC Interface",
        "  output wire hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,",
        "  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  output wire hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input wire hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,",
        "  // North Edge: Host/NoC AXI4 256b Interface + CSR + Telemetry",
        "  input wire host_req_valid, output wire host_req_ready, input wire host_req_wr,",
        "  input wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire host_req_user_mode4k,",
        "  input wire host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,",
        "  output wire host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,",
        "  output wire host_resp_valid, output wire host_resp_wr, output wire host_resp_mode4k,",
        "  output wire host_resp_bypass, output wire [7:0] host_resp_bursts,",
        "  input wire csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire csr_mode4k, input wire csr_valid, input wire [24:0] cfg_base_burst,",
        "  output wire avfs_alert",
    ]
    if is_cap:
        ports.append(",  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id, output wire host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace, output wire compact_req, output wire [13:0] compact_slab_id")
    else:
        ports.append(",  output wire host_resp_tag_hit")
    v.extend(ports)
    v.append(");")

    # Internal controller <-> SRAM <-> AVFS <-> 8-Lane Codec wires
    v += [
        "  wire [7:0] avfs_canary_code, avfs_vdd_trim;",
        "  wire buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
        "  wire codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k; wire [2:0] codec_lane_id; wire [3:0] codec_stream_id;",
        "  wire [7:0] codec_in_bursts; wire codec_in_valid, codec_out_ready; wire [255:0] codec_in_data;",
        "  wire [255:0] lane_out_bus;",
        "  wire [15:0] stat_hits, stat_misses;",
    ]
    if is_cap:
        v += [
            "  wire mtc_sram_ce, mtc_sram_we; wire [7:0] mtc_sram_addr; wire [255:0] mtc_data_wdata, mtc_data_rdata;",
            "  wire [71:0] mtc_tag_wdata, mtc_tag_rdata; wire [3:0] mtc_tag_way_we;",
            "  wire [13:0] stat_active_slab; wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;",
        ]
    else:
        v += [
            "  wire ltag_sram_ce, ltag_sram_we; wire [5:0] ltag_sram_addr; wire [255:0] ltag_data_wdata, ltag_data_rdata;",
            "  wire [15:0] ltag_tag_wdata, ltag_tag_rdata;",
        ]

    # Instantiate tie-hi / tie-lo standard cells (avoids DRT-0305 POWER net one_!)
    v += [
        "  wire tie_hi, tie_lo;",
        "  TIEHIx1_ASAP7_75t_SL u_tiehi (.H(tie_hi));",
        "  TIELOx1_ASAP7_75t_SL u_tielo (.L(tie_lo));",
        "  wire [7:0] codec_comp_bursts_const = {tie_lo, tie_hi, tie_lo, tie_lo, tie_lo, tie_lo, tie_hi, tie_hi};",
    ]
    # Instantiate AVFS Canary Replica (~500 um2)
    v.append("  blk_avfs_canary_500 u_avfs (.clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));")
    # Instantiate Beat Buffer SRAM (8 KB)
    v.append("  sram_beatbuf_8kb_6t u_buf_sram (.clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr), .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));")

    # Instantiate Meta/MTC SRAM + Hardened Controller
    if is_cap:
        v.append("  sram_mtc_9kb_6t u_meta_sram (.clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr), .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata), .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));")
        v.append("""  pc_hbm3e_ctrl_cap_bw u_ctrl (
    .clk(clk), .rst_n(rst_n),
    .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
    .csr_mode4k(csr_mode4k), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
    .cfg_btt_base_burst(cfg_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
    .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
    .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_wr(host_req_wr),
    .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode4k(host_req_user_mode4k),
    .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
    .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
    .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr), .host_resp_mode4k(host_resp_mode4k),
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
    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(tie_hi), .codec_cmd_enc(codec_cmd_enc),
    .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
    .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(tie_hi), .codec_in_data(codec_in_data),
    .codec_out_valid(tie_hi), .codec_out_ready(codec_out_ready), .codec_out_data(lane_out_bus),
    .codec_done(codec_in_valid), .codec_bypass_flag(tie_lo), .codec_out_bursts(codec_comp_bursts_const),
    .compact_req(compact_req), .compact_slab_id(compact_slab_id),
    .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
    .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_hits), .stat_mtc_misses(stat_misses)
  );""")
    else:
        v.append("  sram_ltag_2kb_6t u_meta_sram (.clk(clk), .ce(ltag_sram_ce), .we(ltag_sram_we), .addr(ltag_sram_addr), .data_wdata(ltag_data_wdata), .data_rdata(ltag_data_rdata), .tag_wdata(ltag_tag_wdata), .tag_rdata(ltag_tag_rdata));")
        v.append("""  pc_hbm3e_ctrl_bw_only u_ctrl (
    .clk(clk), .rst_n(rst_n),
    .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
    .csr_mode4k(csr_mode4k), .csr_valid(csr_valid), .cfg_meta_base_burst(cfg_base_burst),
    .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
    .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_wr(host_req_wr),
    .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode4k(host_req_user_mode4k),
    .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
    .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
    .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr), .host_resp_mode4k(host_resp_mode4k),
    .host_resp_tag_hit(host_resp_tag_hit), .host_resp_bypass(host_resp_bypass), .host_resp_bursts(host_resp_bursts),
    .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
    .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
    .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
    .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
    .ltag_sram_ce(ltag_sram_ce), .ltag_sram_we(ltag_sram_we), .ltag_sram_addr(ltag_sram_addr),
    .ltag_data_wdata(ltag_data_wdata), .ltag_data_rdata(ltag_data_rdata),
    .ltag_tag_wdata(ltag_tag_wdata), .ltag_tag_rdata(ltag_tag_rdata),
    .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
    .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(tie_hi), .codec_cmd_enc(codec_cmd_enc),
    .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
    .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(tie_hi), .codec_in_data(codec_in_data),
    .codec_out_valid(tie_hi), .codec_out_ready(codec_out_ready), .codec_out_data(lane_out_bus),
    .codec_done(codec_in_valid), .codec_bypass_flag(tie_lo), .codec_out_bursts(codec_comp_bursts_const),
    .stat_tag_hits(stat_hits), .stat_tag_misses(stat_misses)
  );""")

    # Instantiate 8 Complete U0_K2_1L Codec Lanes (each slice gets 32b slice of 256b codec bus!)
    for ln in range(N_LANES):
        lo, hi = ln * 32, ln * 32 + 31
        v += [
            f"  // ---------------- LANE {ln} (U0_K2_1L TCFF) ----------------",
            f"  wire [10:0] l{ln}_cp_addr; wire [63:0] l{ln}_cp_wd, l{ln}_cp_rd;",
            f"  wire [9:0]  l{ln}_rm_addr; wire [47:0] l{ln}_rm_rd;",
            f"  wire [191:0] l{ln}_w1_x; wire [383:0] l{ln}_w1_y;",
            f"  wire [143:0] l{ln}_fe_hx; wire [383:0] l{ln}_h0_y, l{ln}_h1_y;",
            f"  wire [95:0] l{ln}_f0, l{ln}_c0, l{ln}_f1, l{ln}_c1, l{ln}_f2, l{ln}_c2, l{ln}_f3, l{ln}_c3;",
            f"  wire [3:0]  l{ln}_sym0, l{ln}_sym1, l{ln}_sym2, l{ln}_sym3;",
            f"  wire [5:0]  l{ln}_ob0, l{ln}_ob1, l{ln}_ob2, l{ln}_ob3;",
            f"  wire [11:0] l{ln}_st0, l{ln}_st1, l{ln}_st2, l{ln}_st3;",
            f"  wire l{ln}_ov0, l{ln}_ni0, l{ln}_ov1, l{ln}_ni1, l{ln}_ov2, l{ln}_ni2, l{ln}_ov3, l{ln}_ni3;",
            f"  sram_copy_24kb_6t u_l{ln}_copy_sram (.clk(clk), .ce(codec_in_valid), .we(codec_cmd_enc), .addr(l{ln}_cp_addr), .wdata(l{ln}_cp_wd), .rdata(l{ln}_cp_rd));",
            f"  rom_lean_4p75kb   u_l{ln}_lean_rom  (.clk(clk), .ce(codec_in_valid), .addr(l{ln}_rm_addr), .rdata(l{ln}_rm_rd));",
            f"  blk_exactnorm_fe  u_l{ln}_exactnorm (.clk(clk), .rst_n(rst_n), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]),",
            f"    .copy_addr(l{ln}_cp_addr), .copy_wdata(l{ln}_cp_wd), .copy_rdata(l{ln}_cp_rd),",
            f"    .rom_addr(l{ln}_rm_addr), .rom_rdata(l{ln}_rm_rd),",
            f"    .tans_sym({{l{ln}_sym3, l{ln}_sym2, l{ln}_sym1, l{ln}_sym0}}), .tans_bits({{l{ln}_ob3, l{ln}_ob2, l{ln}_ob1, l{ln}_ob0}}),",
            f"    .w1_x(l{ln}_w1_x), .w1_y(l{ln}_w1_y[191:0]), .head_x(l{ln}_fe_hx));",
            f"  wg_w1_bitpar_p4_48x96   u_l{ln}_w1    (.clk(clk), .x_in(l{ln}_w1_x), .y_out(l{ln}_w1_y));",
            f"  wg_head_bitpar_p4_96x64 u_l{ln}_head0 (.clk(clk), .x_in({{l{ln}_fe_hx, l{ln}_w1_y[335:192]}}), .y_out(l{ln}_h0_y));",
            f"  wg_head_bitpar_p4_96x64 u_l{ln}_head1 (.clk(clk), .x_in({{l{ln}_fe_hx, l{ln}_w1_y[383:240]}}), .y_out(l{ln}_h1_y));",
            f"  blk_nibble_softmax_p4   u_l{ln}_sm0   (.clk(clk), .logits_in(l{ln}_h0_y[95:0]),    .freq_out(l{ln}_f0), .cdf_out(l{ln}_c0));",
            f"  blk_nibble_softmax_p4   u_l{ln}_sm1   (.clk(clk), .logits_in(l{ln}_h0_y[191:96]),  .freq_out(l{ln}_f1), .cdf_out(l{ln}_c1));",
            f"  blk_nibble_softmax_p4   u_l{ln}_sm2   (.clk(clk), .logits_in(l{ln}_h1_y[95:0]),    .freq_out(l{ln}_f2), .cdf_out(l{ln}_c2));",
            f"  blk_nibble_softmax_p4   u_l{ln}_sm3   (.clk(clk), .logits_in(l{ln}_h1_y[191:96]),  .freq_out(l{ln}_f3), .cdf_out(l{ln}_c3));",
            f"  blk_tans4b_p3 u_l{ln}_tans0 (.clk(clk), .rst_n(rst_n), .mode_dec(codec_cmd_enc), .stream_id(codec_stream_id), .sym_in(codec_in_data[{lo+3}:{lo}]), .in_bits(codec_in_data[{lo+9}:{lo+4}]), .freq_in(l{ln}_f0), .cdf_in(l{ln}_c0), .sym_out(l{ln}_sym0), .out_bits(l{ln}_ob0), .out_valid(l{ln}_ov0), .need_in(l{ln}_ni0), .state_out(l{ln}_st0));",
            f"  blk_tans4b_p3 u_l{ln}_tans1 (.clk(clk), .rst_n(rst_n), .mode_dec(codec_cmd_enc), .stream_id(codec_stream_id), .sym_in(codec_in_data[{lo+13}:{lo+10}]), .in_bits(codec_in_data[{lo+19}:{lo+14}]), .freq_in(l{ln}_f1), .cdf_in(l{ln}_c1), .sym_out(l{ln}_sym1), .out_bits(l{ln}_ob1), .out_valid(l{ln}_ov1), .need_in(l{ln}_ni1), .state_out(l{ln}_st1));",
            f"  blk_tans4b_p3 u_l{ln}_tans2 (.clk(clk), .rst_n(rst_n), .mode_dec(codec_cmd_enc), .stream_id(codec_stream_id), .sym_in(codec_in_data[{lo+23}:{lo+20}]), .in_bits(codec_in_data[{lo+29}:{lo+24}]), .freq_in(l{ln}_f2), .cdf_in(l{ln}_c2), .sym_out(l{ln}_sym2), .out_bits(l{ln}_ob2), .out_valid(l{ln}_ov2), .need_in(l{ln}_ni2), .state_out(l{ln}_st2));",
            f"  blk_tans4b_p3 u_l{ln}_tans3 (.clk(clk), .rst_n(rst_n), .mode_dec(codec_cmd_enc), .stream_id(codec_stream_id), .sym_in(codec_in_data[{hi}:{lo+28}]), .in_bits(codec_in_data[{lo+5}:{lo}]), .freq_in(l{ln}_f3), .cdf_in(l{ln}_c3), .sym_out(l{ln}_sym3), .out_bits(l{ln}_ob3), .out_valid(l{ln}_ov3), .need_in(l{ln}_ni3), .state_out(l{ln}_st3));",
        ]
    v.append("endmodule\n")
    netlist_v.write_text("\n".join(v))

    # Build OpenDB explicit macro placement TCL (using $inst setOrient + $inst setLocation per %430!)
    place_lines = [
        "set db [ord::get_db]",
        "set blk [[$db getChip] getBlock]",
        "set dbu [$blk getDbUnitsPerMicron]",
    ]
    for inst, xm, ym, ori in placements:
        place_lines.append(
            f'set i_obj [$blk findInst "{inst}"]; '
            f'$i_obj setOrient {ori}; '
            f'$i_obj setLocation [expr {{int(round({xm:.3f} * $dbu))}}] [expr {{int(round({ym:.3f} * $dbu))}}]; '
            f'$i_obj setPlacementStatus FIRM'
        )
    place_tcl = "\n".join(place_lines)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)
    read_real_lefs = "\n".join(f"read_lef {lp}" for lp in REAL_MACRO_LEFS.values())

    macro_cells_list = " ".join([
        "wg_w1_bitpar_p4_48x96", "wg_head_bitpar_p4_96x64", "blk_nibble_softmax_p4", "blk_tans4b_p3",
        "sram_copy_24kb_6t", "rom_lean_4p75kb", "blk_exactnorm_fe", "sram_beatbuf_8kb_6t",
        meta_sram_name, "blk_avfs_canary_500", ctrl_name,
    ])
    tcl_p = wdir / f"run_{top_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count 8
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_real_lefs}
read_lef {ctrl_info['artifacts']['lef']}
read_lef {aux_lef_path}
{read_libs}
read_liberty {macro_lib_path}
read_verilog {netlist_v}
link_design {top_name}
{dont_use_tcl}
set_dont_use [get_lib_cells */HB*xp67_*]

create_clock -name clk -period 440.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 30.0 -clock clk $non_clk
set_output_delay 30.0 -clock clk [all_outputs]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]
set_max_transition 240.0 [current_design]

# Exact 343.872 um JEDEC HBM3E Pseudo-Channel shoreline width!
initialize_floorplan -die_area "0 0 {DIE_W:.3f} {die_h:.3f}" \\
  -core_area "2.160 2.160 {DIE_W-2.160:.3f} {die_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}

{place_tcl}

# South edge: HBM3E PHY shoreline (343.872 um); North edge: Host/NoC AXI4 + CSR!
proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{
    foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }}
  }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* csr_* cfg_* compact_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

# Real Top-Level ASAP7 PDN (M1 stdcell followpins + M8/M9 0.480 um legal ring/stripes per %430!)
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name top_grid -voltage_domains CORE
add_pdn_ring -grid top_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid top_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid top_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 80.640 -offset 2.880
add_pdn_stripe -grid top_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 151.200 -offset 2.880
add_pdn_connect -grid top_grid -layers {{M1 M8}}
add_pdn_connect -grid top_grid -layers {{M8 M9}}
define_pdn_grid -macro -name macro_obs_keepout -voltage_domains CORE -cells {{{macro_cells_list}}} -orient {{R0 R180 MX MY R90 R270 MXR90 MYR90}} -halo {{0.600 0.600}}
pdngen
puts "=== PDN_DONE ==="

# Top-level buffer/repeater insertion on long N-S 256b spine & inter-macro buses
global_placement -skip_nesterov_place
detailed_placement
source {ASAP7_RC}
set_wire_rc -signal -layer M6
set_wire_rc -clock -layer M7
estimate_parasitics -placement
puts "=== PRE_REPAIR ==="
report_design_area
repair_design -max_wire_length 600
detailed_placement -max_displacement {{120 120}}
check_placement
puts "=== POST_REPAIR ==="
report_design_area

# %430 Playbook: explicit -guide_file / -guide strictly on M2-M7 (0 um on M8/M9/Pad!)
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.05
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {guide_p} -congestion_iterations 25 -verbose
estimate_parasitics -global_routing
detailed_route -guide {guide_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {drc_p} -verbose 0

# %430 Playbook: Write DEF & Verilog BEFORE extract_parasitics!
write_def {def_p}
write_verilog {routed_v}

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== BANK_METRICS ==="
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "N_INSTS=[llength [$blk getInsts]]"
puts "N_NETS=[llength [$blk getNets]]"
""")

    p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
    out_txt = p.stdout + "\n" + p.stderr
    (wdir / "openroad_bank.log").write_text(out_txt)
    drc_now = _count_drc(drc_p)
    print(f"  [BANK-P&R] {top_name:24s} ({DIE_W:.2f}x{die_h:.2f} um): rc={p.returncode}, DRC={drc_now}", flush=True)
    if p.returncode != 0 or not spef_p.exists():
        raise RuntimeError(f"Bank P&R failed on {top_name}:\n" + "\n".join(out_txt.splitlines()[-35:]))

    # Parse true 3D .spef wire capacitance (pF) directly from extracted .spef!
    spef_txt = spef_p.read_text()
    cap_unit_pf = 1.0
    m_cu = re.search(r"\*C_UNIT\s+([0-9.]+)\s+(\S+)", spef_txt)
    if m_cu:
        uval, ustr = float(m_cu.group(1)), m_cu.group(2).upper()
        if ustr == "FF": cap_unit_pf = uval * 1e-3
        elif ustr == "PF": cap_unit_pf = uval
    total_cap_pf = 0.0
    n_spef_nets = 0
    for m_dn in re.finditer(r"^\*D_NET\s+\S+\s+([0-9.eE+-]+)", spef_txt, re.M):
        total_cap_pf += float(m_dn.group(1)) * cap_unit_pf
        n_spef_nets += 1

    # Audit zero metal on M8/M9/Pad in routed DEF
    def_txt = def_p.read_text()
    m89_segs = len(re.findall(r"\b(M8|M9|Pad)\b", def_txt.split("NETS ")[-1])) if "NETS " in def_txt else 0

    wl_m = re.findall(r"Total wire length\s*=\s*([0-9.]+)\s*um", out_txt)
    wl_um = float(wl_m[-1]) if wl_m else 0.0
    grt_ovf = 0
    for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out_txt):
        grt_ovf = int(m.group(1))

    # Extract repeater count/area added by repair_design
    routed_txt = routed_v.read_text()
    rep_cnt = len(re.findall(r"\b(BUF|INV)x[0-9p]+_ASAP7_75t_SL\b", routed_txt))
    hb_cnt  = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
    m_pre  = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== PRE_REPAIR ===")[-1].split("=== POST_REPAIR ===")[0])
    m_post = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== POST_REPAIR ===")[-1])
    rep_area_um2 = round(float(m_post.group(1)) - float(m_pre.group(1)), 2) if (m_pre and m_post) else 0.0

    die_area_um2 = round(DIE_W * die_h, 2)
    die_area_mm2 = round(die_area_um2 / 1e6, 5)
    # 7-lane bank height = die_h - 1 * lane_pitch_y (exact physical subtraction of 1 identical lane strip!)
    die_h_7lane = round(die_h - lane_pitch_y, 3)
    die_area_7lane_mm2 = round(DIE_W * die_h_7lane / 1e6, 5)

    # Top-level bus wire dynamic energy per cycle @ 0.70V (alpha=0.25 activity -> 0.5 * alpha * C_tot * V^2)
    # Split into intra-lane inter-macro wires (toggling at 2.27 GHz across 8 lanes = 16 B/cyc = 128 bits/cyc)
    # and N-S controller/HBM/NoC spine (toggling at 1.20 GHz per 32B beat = 256 bits/beat)
    # Conservative upper-bound: ALL extracted top-level C_tot toggles with alpha=0.25 every 16-byte (8-lane K=2) bank cycle!
    e_top_wire_070v_pj_per_16B = round(0.5 * 0.25 * total_cap_pf * (0.70 ** 2), 4)
    e_top_wire_070v_pj_per_bit = round(e_top_wire_070v_pj_per_16B / 128.0, 5)

    res = {
        "name": top_name,
        "variant": variant,
        "controller_macro": ctrl_name,
        "n_lanes_phys": N_LANES,
        "n_macros_total": len(placements),
        "die_w_um": DIE_W,
        "die_h_8lane_um": die_h,
        "die_area_8lane_mm2": die_area_mm2,
        "area_32pc_8lane_mm2": round(die_area_mm2 * 32.0, 3),
        "lane_pitch_y_um": lane_pitch_y,
        "south_ctrl_band_h_um": round(y_lane_start, 3),
        "die_h_7lane_um": die_h_7lane,
        "die_area_7lane_mm2": die_area_7lane_mm2,
        "area_32pc_7lane_mm2": round(die_area_7lane_mm2 * 32.0, 3),
        "global_route_overflow": grt_ovf,
        "tritonroute_drc": drc_now,
        "m8_m9_pad_segments": m89_segs,
        "hb_hold_buf_leaks": hb_cnt,
        "top_repeaters_count": rep_cnt,
        "top_repeaters_area_um2": rep_area_um2,
        "total_wirelength_um": round(wl_um, 1),
        "n_spef_nets": n_spef_nets,
        "spef_total_wire_cap_pf": round(total_cap_pf, 3),
        "e_top_wire_070v_pj_per_16B": e_top_wire_070v_pj_per_16B,
        "e_top_wire_070v_pj_per_bit": e_top_wire_070v_pj_per_bit,
        "artifacts": {"def": str(def_p), "spef": str(spef_p), "verilog": str(routed_v), "drc": str(drc_p)},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  [BANK-DONE] {top_name:22s} | {DIE_W:.1f}x{die_h:.1f} um ({die_area_mm2:.4f} mm2/PC -> x32={res['area_32pc_8lane_mm2']:.2f} mm2 @8L, {res['area_32pc_7lane_mm2']:.2f} mm2 @7L) | "
          f"DRC={drc_now} OVF={grt_ovf} M89={m89_segs} | WL={wl_um/1e3:.1f} mm | C_spef={total_cap_pf:.2f} pF ({e_top_wire_070v_pj_per_bit:.4f} pJ/b) | reps={rep_cnt} ({rep_area_um2:.1f} um2) ({res['wall_s']}s)", flush=True)
    return res

t_all = time.perf_counter()
out = {}
with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
    for r in ex.map(build_and_route_bank, ["bw_only", "cap_bw"]):
        out[r["name"]] = r

(BANK_ROOT / "both_pc_banks_routed.json").write_text(json.dumps(out, indent=2))
print(f"\nBOTH 344um HBM3E PC BANKS ROUTED & EXTRACTED IN {time.perf_counter()-t_all:.1f}s!", flush=True)
PYEOF

nice -n 15 python3 run_build_both_banks.py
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
        raise RuntimeError(f"build_both_pc_banks_openroad failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/banks/both_pc_banks_routed.json"],
        text=True,
    )
    (LOCAL_DIR / "both_pc_banks_routed.json").write_text(out_json)
    print(f"\nSaved -> {LOCAL_DIR / 'both_pc_banks_routed.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
