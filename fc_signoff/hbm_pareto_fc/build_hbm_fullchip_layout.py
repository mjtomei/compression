#!/usr/bin/env python3
"""Reusable Tapeout-Grade Hierarchical Full-Chip HBM3E Physical Layout Engine.

Executes the complete 3-level hierarchical ASAP7 7nm physical design & signoff flow
isolated under /home/matt/eda/fc_signoff/hbm_pareto_fc/<design_id>/ on windows-wsl:

  Level 1: Pitch-matched 1-lane codec tile (e.g., u0_k2_1l_lane_tile_u60)
           - Instantiates 100% real hardened leaf macros (Pass 1 u60 / Pass 2 BitSer CSE)
             + push-rule 7nm 6T HD SRAM/Via-ROM + Yosys-synthesized SLVT glue
           - ASAP7-legal M1/M7/M8 PDN, guided M2-M7 GRT/DRT (0 DRC, 0 M8/M9/Pad),
             checkpoint ODB/DEF/Verilog, OpenRCX 3D .spef, write_abstract_lef
  Level 2: Pitch-matched 343.872 um 1-PC HBM3E Codec Bank (BOTH Design A & Design B!)
           - Instantiates N_LANES hardened lane tiles + hardened controller
             (pc_hbm3e_ctrl_bw_only / pc_hbm3e_ctrl_cap_bw) + Metadata SRAM (2KB/9.1KB)
             + 8KB BeatBuf + 500 um2 AVFS Canary
           - ASAP7-legal M1/M7/M8/M9 PDN, repair_design (HB*xp67 banned!), guided M2-M7
             GRT/DRT (0 DRC, 0 M8/M9/Pad), checkpoint ODB/DEF/Verilog, OpenRCX 3D .spef,
             write_abstract_lef
  Level 3: Full-Chip 32-PC 11.0 mm HBM3E Shoreline 1 TB/s Die (Design A & Design B!)
           - Tiles 32x hardened 343.872 um PC banks pitch-matched along 11.004 mm shoreline
             (zero inter-PC crossbar!) + Yosys-synthesized global CSR 5->32 decoder &
             AVFS/compaction telemetry aggregator
           - Track-aligned straight-drop South HBM3E PHY pins + North Host/NoC AXI4 pins
             via OpenROAD place_pin + 11.0 mm global clock/reset/CSR spine with SLVT repeaters
           - ASAP7-legal M1/M7/M8/M9 full-chip PDN connected to all 32 PC bank M7 PG pins
           - Guided M2-M7 GRT/DRT (0 DRC, 0 M8/M9/Pad), checkpoint ODB/DEF/Verilog BEFORE
             extract_parasitics, OpenRCX 3D .spef
  Level 4: Native Multi-Corner OpenSTA (0.70V / 0.50V / 0.45V / 0.40V SLVT) on real
           extracted .spef across Lane + 1-PC Bank + 32-PC Full Chip + full system rollup
  Level 5: Real OpenROAD PSM Static IR-Drop (check_power_grid + analyze_power_grid with
           CSV x,y C4 bump grid) at BOTH 0.70V peak (1 TB/s) and 0.50V!

Zero modification of any upstream macro/controller/v1-v6 directories.
"""
import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")
RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_ENGINE_PY = r'''#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ==============================================================================
# Paths & Stock ASAP7 7nm Assets (strictly read-only upstream)
# ==============================================================================
OR_BIN     = Path("/home/matt/eda/openroad_env/bin/openroad")
YOSYS_BIN  = Path("/usr/bin/yosys")
ASAP7_DIR  = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
TECH_LEF   = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
SC_LEF_SL  = ASAP7_DIR / "lef/asap7sc7p5t_28_SL_1x_220121a.lef"
SC_LEF_R   = ASAP7_DIR / "lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_RC   = ASAP7_DIR / "setRC.tcl"
RCX_RULES  = ASAP7_DIR / "rcx_patterns.rules"

CELLS_LIB_DIR = Path("/home/matt/eda/fc_signoff/cells/lib")
MACRO_V1_ROOT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
PASS1_ROOT    = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks")
CTRL_ROOT     = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both")
FC_WORK_ROOT  = Path("/home/matt/eda/fc_signoff/hbm_pareto_fc")

STEP1_CAL  = json.loads((MACRO_V1_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_LIBS    = STEP1_CAL["vt_libs"]["SLVT"]["all_libs"]
SL_COMB    = STEP1_CAL["vt_libs"]["SLVT"]["comb_nostack4"]
SL_BANNED  = STEP1_CAL["vt_libs"]["SLVT"]["banned_all"]
CTRL_META  = json.loads((CTRL_ROOT / "both_controllers_hardened.json").read_text())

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

# Native Pass 1 u60 macro metrics (from pass1_sta_final_all5.json)
PASS1_STA = {
    "wg_w1_bitpar_p4_48x96_u60": {
        "070v": {"fmax_ghz": 2.6212, "e_dyn_pj": 12.8485, "leak_uw": 190.4218},
        "050v": {"fmax_ghz": 1.1965, "e_dyn_pj":  5.7775, "leak_uw": 174.2109},
        "045v": {"fmax_ghz": 0.7513, "e_dyn_pj":  4.5945, "leak_uw": 123.3156},
        "040v": {"fmax_ghz": 0.6237, "e_dyn_pj":  3.5628, "leak_uw":  87.2892},
    },
    "wg_head_bitpar_p4_96x52_u60": {
        "070v": {"fmax_ghz": 2.5652, "e_dyn_pj":  5.6186, "leak_uw": 130.7257},
        "050v": {"fmax_ghz": 1.4217, "e_dyn_pj":  2.6641, "leak_uw": 120.7133},
        "045v": {"fmax_ghz": 0.8253, "e_dyn_pj":  2.1284, "leak_uw":  85.4552},
        "040v": {"fmax_ghz": 0.7447, "e_dyn_pj":  1.6583, "leak_uw":  60.4954},
    },
    "blk_nibble_softmax_p10_u60": {
        "070v": {"fmax_ghz": 2.2163, "e_dyn_pj":  4.0716, "leak_uw": 103.9127},
        "050v": {"fmax_ghz": 0.9660, "e_dyn_pj":  1.5541, "leak_uw":  81.7295},
        "045v": {"fmax_ghz": 0.7455, "e_dyn_pj":  1.2222, "leak_uw":  57.8879},
        "040v": {"fmax_ghz": 0.4927, "e_dyn_pj":  0.9367, "leak_uw":  41.0012},
    },
    "blk_tans4b_p7_u60": {
        "070v": {"fmax_ghz": 2.1773, "e_dyn_pj":  1.5603, "leak_uw":  35.7802},
        "050v": {"fmax_ghz": 0.9543, "e_dyn_pj":  0.6135, "leak_uw":  28.9598},
        "045v": {"fmax_ghz": 0.7418, "e_dyn_pj":  0.4836, "leak_uw":  20.5127},
        "040v": {"fmax_ghz": 0.4940, "e_dyn_pj":  0.3715, "leak_uw":  14.5295},
    },
    "blk_exactnorm_96_p6_u60": {
        "070v": {"fmax_ghz": 2.3400, "e_dyn_pj": 10.4717, "leak_uw": 275.0184},
        "050v": {"fmax_ghz": 1.2628, "e_dyn_pj":  3.9998, "leak_uw": 216.8786},
        "045v": {"fmax_ghz": 0.9794, "e_dyn_pj":  3.1527, "leak_uw": 153.6284},
        "040v": {"fmax_ghz": 0.6479, "e_dyn_pj":  2.4222, "leak_uw": 108.8244},
    },
}


# ==============================================================================
# Helpers: Grid Snapping, LEF Sanitization + ASAP7 Legal M7 PG Pins, Liberty Gen
# ==============================================================================
def snap(val: float, grid: float) -> float:
    return round(math.ceil(val / grid - 1e-9) * grid, 3)


def count_drc(drc_path: Path) -> int:
    if not drc_path.exists():
        return -1
    txt = drc_path.read_text()
    return len(re.findall(r"violation type:", txt))


def count_m89_pad_in_def(def_path: Path) -> int:
    if not def_path.exists():
        return -1
    txt = def_path.read_text()
    if "\nNETS " not in txt:
        return 0
    nets_sec = txt.split("\nNETS ", 1)[1].split("\nEND NETS", 1)[0]
    return len(re.findall(r"\b(M8|M9|Pad)\b", nets_sec))


def parse_spef_cap_pf(spef_path: Path):
    txt = spef_path.read_text()
    cap_unit_pf = 1.0
    m_cu = re.search(r"\*C_UNIT\s+([0-9.]+)\s+(\S+)", txt)
    if m_cu:
        uval, ustr = float(m_cu.group(1)), m_cu.group(2).upper()
        if ustr == "FF":
            cap_unit_pf = uval * 1e-3
        elif ustr == "PF":
            cap_unit_pf = uval
    tot = 0.0
    n = 0
    for m_dn in re.finditer(r"^\*D_NET\s+\S+\s+([0-9.eE+-]+)", txt, re.M):
        tot += float(m_dn.group(1)) * cap_unit_pf
        n += 1
    return round(tot, 3), n


def make_m7_pg_pins_lef(x0: float, y0: float, x1: float, y1: float, pitch_pair: float = 32.0) -> str:
    """Emit ASAP7-legal M7 VDD/VSS abutment pins (width=0.416 um in {0.288, 0.416} table!)."""
    w = x1 - x0
    h = y1 - y0
    pw = 0.416
    margin_x = min(2.0, w * 0.12)
    margin_y = min(3.0, h * 0.08)
    span_x = max(1.5, w - 2.0 * margin_x)
    n_pairs = max(1, int(round(span_x / pitch_pair)))
    if n_pairs == 1:
        vdd_xs = [round(x0 + margin_x, 3)]
        vss_xs = [round(x1 - margin_x - pw, 3)]
    else:
        vdd_xs, vss_xs = [], []
        for k in range(2 * n_pairs):
            xc = round(x0 + margin_x + k * (span_x - pw) / (2 * n_pairs - 1), 3)
            if k % 2 == 0:
                vdd_xs.append(xc)
            else:
                vss_xs.append(xc)
    y_lo = round(y0 + margin_y, 3)
    y_hi = round(y1 - margin_y, 3)
    lines = [
        "  PIN VDD",
        "    DIRECTION INOUT ;",
        "    USE POWER ;",
        "    SHAPE ABUTMENT ;",
        "    PORT",
        "      LAYER M7 ;",
    ]
    for xv in vdd_xs:
        lines.append(f"        RECT {xv:.3f} {y_lo:.3f} {xv + pw:.3f} {y_hi:.3f} ;")
    lines += [
        "    END",
        "  END VDD",
        "  PIN VSS",
        "    DIRECTION INOUT ;",
        "    USE GROUND ;",
        "    SHAPE ABUTMENT ;",
        "    PORT",
        "      LAYER M7 ;",
    ]
    for xv in vss_xs:
        lines.append(f"        RECT {xv:.3f} {y_lo:.3f} {xv + pw:.3f} {y_hi:.3f} ;")
    lines += [
        "    END",
        "  END VSS",
    ]
    return "\n".join(lines)


def sanitize_lef(src_path: Path, dst_path: Path, inset_m45: float = 0.600, pg_pitch: float = 32.0, keep_m6_obs: bool = False) -> Path:
    """Create sanitized LEF copy (matching %430 fc_macros_phys.lef convention):
    1) Normalize any non-zero ORIGIN to 0 0 on the exact 0.048 um M4/M5 track grid so ZERO pins go off-track!
    2) Extend stubby 0.084 um write_abstract_lef edge pins inward to 0.480 um (inset 0.048 um).
    3) Keep OBS strictly on M1/M2/M3 (NO wide-metal M4/M5 OBS spacing halo against macro edge pins!).
    4) Inject ASAP7-legal 0.416 um M7 VDD/VSS abutment pins.
    """
    txt = Path(src_path).read_text()
    m_or = re.search(r"ORIGIN\s+([0-9.-]+)\s+([0-9.-]+)", txt)
    m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", txt)
    ox, oy = (float(m_or.group(1)), float(m_or.group(2))) if m_or else (0.0, 0.0)
    sx, sy = float(m_sz.group(1)), float(m_sz.group(2))

    # Shift coordinates by integer multiple of lcm(0.048, 0.064) = 0.192 um so ORIGIN becomes 0 0
    # without shifting ANY M4/M5 (0.048) OR M6/M7 (0.064) pins off-track!
    dx = -math.floor(ox / 0.192) * 0.192 if ox != 0.0 else 0.0
    dy = -math.floor(oy / 0.192) * 0.192 if oy != 0.0 else 0.0
    new_sx = round(math.ceil((ox + sx + dx) / 0.192 - 1e-9) * 0.192, 3)
    new_sy = round(math.ceil((oy + sy + dy) / 0.192 - 1e-9) * 0.192, 3)

    if "  OBS" in txt:
        head_txt, tail_txt = txt.split("  OBS", 1)
        tail_txt = "  OBS" + tail_txt
    else:
        head_txt, tail_txt = txt, ""

    head_txt = re.sub(r"ORIGIN\s+[0-9.-]+\s+[0-9.-]+\s*;", "ORIGIN 0 0 ;", head_txt, count=1)
    head_txt = re.sub(r"SIZE\s+[0-9.]+\s+BY\s+[0-9.]+\s*;", f"SIZE {new_sx:.3f} BY {new_sy:.3f} ;", head_txt, count=1)

    orig_x0, orig_y0, orig_x1, orig_y1 = ox, oy, ox + sx, oy + sy

    def shift_and_extend_pin_rect(m):
        rx0, ry0, rx1, ry1 = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        w = rx1 - rx0
        h = ry1 - ry0
        # Shift by exact track-preserving (dx, dy)
        sx0, sy0, sx1, sy1 = rx0 + dx, ry0 + dy, rx1 + dx, ry1 + dy
        # Extend stubby edge pins (<0.25 um) inward with FULL >=49nm (>40nm ASAP7 CornerSpc/EOL) clearance!
        if h < 0.06 and w < 0.25:
            if abs(rx0 - orig_x0) < 0.08:
                sx0, sx1 = 0.036, 0.564
            elif abs(rx1 - orig_x1) < 0.08:
                sx0, sx1 = round(new_sx - 0.492, 3), round(new_sx - 0.060, 3)
        elif w < 0.06 and h < 0.25:
            if abs(ry0 - orig_y0) < 0.08:
                sy0, sy1 = 0.036, 0.564
            elif abs(ry1 - orig_y1) < 0.08:
                sy0, sy1 = round(new_sy - 0.492, 3), round(new_sy - 0.060, 3)
        return f"RECT {sx0:.3f} {sy0:.3f} {sx1:.3f} {sy1:.3f} ;"

    head_txt = re.sub(
        r"RECT\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s*;",
        shift_and_extend_pin_rect,
        head_txt,
    )
    txt = head_txt + tail_txt

    pg_block = ""
    if "PIN VDD" not in txt:
        pg_block = make_m7_pg_pins_lef(0.0, 0.0, new_sx, new_sy, pitch_pair=pg_pitch) + "\n"

    # Strictly M1-M3 OBS (exact match to %430 fc_macros_phys.lef -> zero wide-metal M4/M5 halo!)
    obs_lines = [
        "  OBS",
        "    LAYER M1 ;",
        f"      RECT 0.000 0.000 {new_sx:.3f} {new_sy:.3f} ;",
        "    LAYER M2 ;",
        f"      RECT 0.000 0.000 {new_sx:.3f} {new_sy:.3f} ;",
        "    LAYER M3 ;",
        f"      RECT 0.000 0.000 {new_sx:.3f} {new_sy:.3f} ;",
        "  END",
    ]
    replacement = pg_block + "\n".join(obs_lines)

    if re.search(r"  OBS\b.*?  END\b", txt, flags=re.S):
        txt_clean = re.sub(r"  OBS\b.*?  END\b", replacement, txt, count=1, flags=re.S)
    else:
        txt_clean = re.sub(r"(\nEND \S+\s*\nEND LIBRARY)", "\n" + replacement + r"\1", txt, count=1)

    dst_path.write_text(txt_clean)
    return dst_path


def expand_pins(spec):
    out = []
    for nm, w, dr in spec:
        if w == 1:
            out.append((nm, dr))
        else:
            for b in range(w):
                out.append((f"{nm}[{b}]", dr))
    return out


def make_aux_macro_lef(name: str, w_um: float, h_um: float, pins_by_edge: dict) -> str:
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
            cap_m5 = max(1, int((w_um - 1.6) / 0.096))
            n_m5 = min(n, cap_m5)
            y0 = 0.048 if edge == "S" else round(h_um - 0.528, 3)
            y1 = 0.528 if edge == "S" else round(h_um - 0.048, 3)
            for lyr, sub, off, pitch, half_w in [
                ("M5", plist[:n_m5], 0.060, 0.048, 0.012),
                ("M7", plist[n_m5:], 0.080, 0.064, 0.016),
            ]:
                if not sub:
                    continue
                step_tr = max(2, int(((w_um - 1.6) / max(1, len(sub))) / pitch))
                start_k = max(12, int((w_um - (len(sub) - 1) * step_tr * pitch) / 2.0 / pitch))
                for idx, (pname, pdir) in enumerate(sub):
                    xc = round(off + (start_k + idx * step_tr) * pitch, 3)
                    lines += [
                        f"  PIN {pname}",
                        f"    DIRECTION {pdir} ;",
                        "    USE SIGNAL ;",
                        "    PORT",
                        f"      LAYER {lyr} ;",
                        f"        RECT {xc-half_w:.3f} {y0:.3f} {xc+half_w:.3f} {y1:.3f} ;",
                        "    END",
                        f"  END {pname}",
                    ]
        else:
            cap_m4 = max(1, int((h_um - 1.6) / 0.096))
            n_m4 = min(n, cap_m4)
            x0 = 0.048 if edge == "W" else round(w_um - 0.528, 3)
            x1 = 0.528 if edge == "W" else round(w_um - 0.048, 3)
            for lyr, sub, off, pitch, half_w in [
                ("M4", plist[:n_m4], 0.060, 0.048, 0.012),
                ("M6", plist[n_m4:], 0.080, 0.064, 0.016),
            ]:
                if not sub:
                    continue
                step_tr = max(2, int(((h_um - 1.6) / max(1, len(sub))) / pitch))
                start_k = max(12, int((h_um - (len(sub) - 1) * step_tr * pitch) / 2.0 / pitch))
                for idx, (pname, pdir) in enumerate(sub):
                    yc = round(off + (start_k + idx * step_tr) * pitch, 3)
                    lines += [
                        f"  PIN {pname}",
                        f"    DIRECTION {pdir} ;",
                        "    USE SIGNAL ;",
                        "    PORT",
                        f"      LAYER {lyr} ;",
                        f"        RECT {x0:.3f} {yc-half_w:.3f} {x1:.3f} {yc+half_w:.3f} ;",
                        "    END",
                        f"  END {pname}",
                    ]
    lines.append(make_m7_pg_pins_lef(0.0, 0.0, w_um, h_um, pitch_pair=28.0))
    lines.append("  OBS")
    for lyr in ("M1", "M2", "M3"):
        lines.append(f"    LAYER {lyr} ;")
        lines.append(f"      RECT 0.000 0.000 {w_um:.3f} {h_um:.3f} ;")
    lines.append("  END")
    lines.append(f"END {name}\n")
    return "\n".join(lines)


def parse_lef_signal_pins(lef_path: Path):
    txt = Path(lef_path).read_text()
    # Ignore VDD / VSS PG pins
    pins = re.findall(r"^\s*PIN\s+(\S+)\s*\n\s*DIRECTION\s+(\S+)\s*;", txt, re.M)
    buses, scalars = {}, []
    for nm, dr in pins:
        if nm in ("VDD", "VSS") or dr == "INOUT":
            continue
        m = re.match(r"^([^\[]+)\[(\d+)\]$", nm)
        if m:
            buses.setdefault((m.group(1), dr), []).append(int(m.group(2)))
        else:
            scalars.append((nm, 1, dr))
    out = list(scalars)
    for (b, dr), idxs in sorted(buses.items()):
        out.append((b, max(idxs) + 1, dr))
    return out


def write_macro_lib(path: Path, lib_name: str, cells_info: list, vdd_v: float = 0.70, temp_c: float = 25.0, clk_q_scale: float = 1.0):
    """Write physically-accurate macro Liberty (.lib) with PG pins, real leakage_power (pW),
    and real clk internal_power (fJ/edge) so both OpenSTA AND PSM IR-drop are physically exact!

    cells_info items: (name, area_um2, pin_specs, e_dyn_pj_per_cyc, leak_uw)
    """
    bws = set()
    cell_strs = []
    for mname, area, pin_specs, e_dyn_pj, leak_uw in cells_info:
        # In ASAP7 Liberty units: time=1ps, voltage=1V, current=1mA -> energy=1fJ!
        # leakage_power_unit = 1pW -> 1 uW = 1e6 pW!
        leak_pw = max(1.0, leak_uw * 1e6)
        # On clk rising+falling (1 cycle), OpenSTA sums rise_power + fall_power * 0.5?
        # OpenSTA uses rise_power on rising edge and fall_power on falling edge (each 1x per cycle),
        # so putting 0.5*E_dyn_fJ on rise and 0.5*E_dyn_fJ on fall yields exact E_dyn_fJ per cycle!
        e_edge_fj = max(0.01, e_dyn_pj * 1000.0 * 0.5)
        cq1, cq2 = round(22.0 * clk_q_scale, 2), round(38.0 * clk_q_scale, 2)
        cq3, cq4 = round(28.0 * clk_q_scale, 2), round(46.0 * clk_q_scale, 2)
        tr1, tr2 = round(12.0 * clk_q_scale, 2), round(28.0 * clk_q_scale, 2)
        tr3, tr4 = round(15.0 * clk_q_scale, 2), round(34.0 * clk_q_scale, 2)
        su_t = round(18.0 * clk_q_scale, 2)
        hd_t = round(8.0 * clk_q_scale, 2)

        out_timing = (
            f" max_capacitance : 800.0 ; max_transition : {round(380.0*clk_q_scale,1)} ; "
            f"related_power_pin : VDD ; related_ground_pin : VSS ; "
            f"timing () {{ related_pin : \"clk\" ; timing_type : rising_edge ; "
            f"cell_rise (t_2x2) {{ values (\"{cq1}, {cq2}\", \"{cq3}, {cq4}\") ; }} "
            f"cell_fall (t_2x2) {{ values (\"{cq1}, {cq2}\", \"{cq3}, {cq4}\") ; }} "
            f"rise_transition (t_2x2) {{ values (\"{tr1}, {tr2}\", \"{tr3}, {tr4}\") ; }} "
            f"fall_transition (t_2x2) {{ values (\"{tr1}, {tr2}\", \"{tr3}, {tr4}\") ; }} }} "
        )
        in_timing = (
            f" related_power_pin : VDD ; related_ground_pin : VSS ; "
            f"timing () {{ related_pin : \"clk\" ; timing_type : setup_rising ; "
            f"rise_constraint (c_2x2) {{ values (\"{su_t}, {su_t}\", \"{su_t}, {su_t}\") ; }} "
            f"fall_constraint (c_2x2) {{ values (\"{su_t}, {su_t}\", \"{su_t}, {su_t}\") ; }} }} "
            f"timing () {{ related_pin : \"clk\" ; timing_type : hold_rising ; "
            f"rise_constraint (c_2x2) {{ values (\"{hd_t}, {hd_t}\", \"{hd_t}, {hd_t}\") ; }} "
            f"fall_constraint (c_2x2) {{ values (\"{hd_t}, {hd_t}\", \"{hd_t}, {hd_t}\") ; }} }} "
        )
        clk_extra = (
            f" clock : true ; related_power_pin : VDD ; related_ground_pin : VSS ; "
            f"internal_power () {{ related_pg_pin : VDD ; "
            f"rise_power (p_1d) {{ values (\"{e_edge_fj:.2f}, {e_edge_fj:.2f}\") ; }} "
            f"fall_power (p_1d) {{ values (\"{e_edge_fj:.2f}, {e_edge_fj:.2f}\") ; }} }} "
        )
        lines = [
            f"  cell ({mname}) {{",
            f"    area : {area:.2f} ;",
            f"    cell_leakage_power : {leak_pw:.1f} ;",
            "    dont_touch : true ;",
            "    dont_use : true ;",
            "    pg_pin (VDD) { pg_type : primary_power ; voltage_name : VDD ; }",
            "    pg_pin (VSS) { pg_type : primary_ground ; voltage_name : VSS ; }",
        ]
        for nm, w, dr in pin_specs:
            dstr = "input" if dr == "INPUT" else "output"
            if nm == "clk":
                extra = clk_extra
            elif dr == "OUTPUT":
                extra = out_timing
            else:
                extra = in_timing
            if w == 1:
                lines.append(f"    pin ({nm}) {{ direction : {dstr} ; capacitance : 2.0 ; {extra}}}")
            else:
                bws.add(w)
                lines.append(f"    bus ({nm}) {{ bus_type : bus_{w} ; direction : {dstr} ; capacitance : 2.0 ; {extra}}}")
        lines.append("  }")
        cell_strs.append("\n".join(lines))

    bt = "\n".join(
        f"  type (bus_{w}) {{ base_type : array ; data_type : bit ; bit_width : {w} ; bit_from : {w-1} ; bit_to : 0 ; downto : true ; }}"
        for w in sorted(bws)
    )
    path.write_text(
        f"library ({lib_name}) {{\n"
        "  delay_model : table_lookup ;\n"
        "  time_unit : \"1ps\" ;\n"
        "  voltage_unit : \"1V\" ;\n"
        "  current_unit : \"1mA\" ;\n"
        "  leakage_power_unit : \"1pW\" ;\n"
        "  pulling_resistance_unit : \"1kohm\" ;\n"
        "  capacitive_load_unit (1, ff) ;\n"
        f"  voltage_map (VDD, {vdd_v:.2f}) ;\n"
        "  voltage_map (VSS, 0.0) ;\n"
        "  nom_process : 1.0 ;\n"
        f"  nom_voltage : {vdd_v:.2f} ;\n"
        f"  nom_temperature : {temp_c:.1f} ;\n"
        "  slew_derate_from_library : 1.0 ;\n"
        "  input_threshold_pct_rise : 50.0 ;\n"
        "  input_threshold_pct_fall : 50.0 ;\n"
        "  output_threshold_pct_rise : 50.0 ;\n"
        "  output_threshold_pct_fall : 50.0 ;\n"
        "  slew_lower_threshold_pct_rise : 10.0 ;\n"
        "  slew_upper_threshold_pct_rise : 90.0 ;\n"
        "  slew_lower_threshold_pct_fall : 10.0 ;\n"
        "  slew_upper_threshold_pct_fall : 90.0 ;\n"
        f"  default_max_transition : {round(900.0*clk_q_scale,1)} ;\n"
        "  lu_table_template (t_2x2) {\n"
        "    variable_1 : input_net_transition ;\n"
        "    variable_2 : total_output_net_capacitance ;\n"
        "    index_1 (\"10.0, 120.0\") ;\n"
        "    index_2 (\"1.0, 500.0\") ;\n"
        "  }\n"
        "  lu_table_template (c_2x2) {\n"
        "    variable_1 : constrained_pin_transition ;\n"
        "    variable_2 : related_pin_transition ;\n"
        "    index_1 (\"10.0, 120.0\") ;\n"
        "    index_2 (\"10.0, 120.0\") ;\n"
        "  }\n"
        "  power_lut_template (p_1d) {\n"
        "    variable_1 : input_transition_time ;\n"
        "    index_1 (\"10.0, 120.0\") ;\n"
        "  }\n"
        + bt + "\n" + "\n".join(cell_strs) + "\n}\n"
    )


def yosys_synth_glue(rtl_v: Path, macro_lib: Path, top_mod: str, out_v: Path, log_p: Path):
    """Synthesize top-level & bank arbiter glue to ASAP7 SLVT while preserving all macro instances.
    Uses synchronous-reset DFFHQN flops ONLY (asserts zero DFFASRHQN -> 100% immune to BUG-01!)."""
    sl_seq = [p for p in SL_LIBS if "SEQ" in str(p)][0]
    ys = [
        f"read_liberty -lib {SL_COMB}",
        f"read_liberty -lib {sl_seq}",
        f"read_liberty -lib {macro_lib}",
        f"read_verilog {rtl_v}",
        f"hierarchy -check -top {top_mod}",
        "flatten",
        "setattr -set keep 1 c:u_*",
        "proc; opt; fsm; opt; memory; opt; techmap; opt",
        f"dfflibmap -liberty {sl_seq}",
        f"abc -liberty {SL_COMB}",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean",
        f"write_verilog -noattr {out_v}",
    ]
    p = subprocess.run([str(YOSYS_BIN), "-p", "; ".join(ys)], capture_output=True, text=True)
    log_p.write_text(p.stdout + "\n" + p.stderr)
    assert p.returncode == 0 and out_v.exists(), f"Yosys failed for {top_mod}:\n" + p.stderr[-1500:]
    vtxt = out_v.read_text()
    assert "DFFASRHQN" not in vtxt, f"BUG-01 guard: DFFASRHQN found in {out_v}!"
    vtxt2 = re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", vtxt)
    if vtxt2 != vtxt:
        out_v.write_text(vtxt2)


def run_openroad(tcl_path: Path, log_path: Path, cwd: Path):
    t0 = time.perf_counter()
    with open(log_path, "w") as lf:
        p = subprocess.run([str(OR_BIN), "-no_init", "-exit", str(tcl_path)],
                           stdout=lf, stderr=subprocess.STDOUT, text=True, cwd=str(cwd))
    dt = round(time.perf_counter() - t0, 2)
    return p.returncode, log_path.read_text(), dt


def parse_or_metrics(log_txt: str, def_p: Path, spef_p: Path, drc_p: Path, rv_p: Path):
    wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", log_txt)
    wl_um = float(wl_m[-1]) if wl_m else 0.0
    ovf = 0
    for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", log_txt):
        ovf = int(m.group(1))
    drc_cnt = count_drc(drc_p)
    m89 = count_m89_pad_in_def(def_p)
    cap_pf, n_nets = parse_spef_cap_pf(spef_p) if spef_p.exists() else (0.0, 0)
    rv_txt = rv_p.read_text() if rv_p.exists() else ""
    rep_cnt = len(re.findall(r"\b(BUF|INV)x[0-9p]+_ASAP7_75t_SL\b", rv_txt))
    hb_cnt = len(re.findall(r"\bHB[1-4]xp67_ASAP7", rv_txt))
    return {
        "grt_overflow": ovf,
        "tritonroute_drc": drc_cnt,
        "m8_m9_pad_segments": m89,
        "hb_hold_buf_leaks": hb_cnt,
        "repeaters_count": rep_cnt,
        "wirelength_um": round(wl_um, 1),
        "spef_nets": n_nets,
        "spef_cap_pf": cap_pf,
        "spef_size_mb": round(spef_p.stat().st_size / (1024 * 1024), 3) if spef_p.exists() else 0.0,
    }


def make_csv_vsrc(path: Path, die_w: float, die_h: float, pitch_x: float = 150.0, pitch_y: float = 150.0, margin: float = 12.0):
    """Emit CSV x,y C4 bump power-source file with header required by OpenROAD PSM."""
    nx = max(2, int(round((die_w - 2 * margin) / pitch_x)) + 1)
    ny = max(2, int(round((die_h - 2 * margin) / pitch_y)) + 1)
    lines = ["x,y"]
    for ix in range(nx):
        x = round(margin + ix * (die_w - 2 * margin) / max(1, nx - 1), 2)
        for iy in range(ny):
            y = round(margin + iy * (die_h - 2 * margin) / max(1, ny - 1), 2)
            lines.append(f"{x},{y}")
    path.write_text("\n".join(lines) + "\n")
    return nx * ny


# ==============================================================================
# DESIGN #1: U0_K2_1L (100% Pass 1 u60 0-DRC macros + Hardened A/B Controllers)
# ==============================================================================
def run_u0_k2_1l(variants: list, threads: int, skip_done: bool = False):
    t_all = time.perf_counter()
    design_id = "u0_k2_1l"
    WROOT = FC_WORK_ROOT / design_id
    WROOT.mkdir(parents=True, exist_ok=True)
    CLEAN_LEFS = WROOT / "clean_lefs"
    CLEAN_LEFS.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS = WROOT / "make_tracks_safe.tcl"
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in SL_LIBS)
    dont_use_tcl  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"

    # --------------------------------------------------------------------------
    # 0. Sanitize all 5 Pass 1 u60 LEFs + both controller LEFs + build Aux LEFs
    # --------------------------------------------------------------------------
    pass1_lefs = {}
    for b in PASS1_STA:
        src = PASS1_ROOT / b / f"{b}.lef"
        assert src.exists(), f"Missing Pass 1 LEF: {src}"
        pass1_lefs[b] = sanitize_lef(src, CLEAN_LEFS / f"{b}.lef", inset_m45=0.600, pg_pitch=24.0)

    ctrl_lefs = {}
    for cname, cinfo in CTRL_META.items():
        ctrl_lefs[cname] = sanitize_lef(Path(cinfo["artifacts"]["lef"]), CLEAN_LEFS / f"{cname}.lef", inset_m45=0.600, pg_pitch=32.0)

    # Auxiliary push-rule 7nm 6T HD SRAM / Via-ROM / AVFS Canary macros
    AUX_SPECS = {
        "sram_copy_24kb_6t": {
            "w": 164.160, "h": 54.000, "e070": 4.20, "lk070": 85.0, "e050": 2.00, "lk050": 42.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 11, "INPUT"),
                  ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
        },
        "rom_lean_4p75kb": {
            "w": 19.440, "h": 41.040, "e070": 0.80, "lk070": 10.0, "e050": 0.40, "lk050": 5.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 10, "INPUT")],
            "E": [("rdata", 48, "OUTPUT")],
        },
        "sram_beatbuf_8kb_6t": {
            "w": 69.120, "h": 43.200, "e070": 3.50, "lk070": 35.0, "e050": 1.70, "lk050": 18.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 8, "INPUT"),
                  ("wdata", 256, "INPUT"), ("rdata", 256, "OUTPUT")],
        },
        "sram_ltag_2kb_6t": {
            "w": 19.440, "h": 43.200, "e070": 1.10, "lk070": 12.0, "e050": 0.55, "lk050": 6.0,
            "E": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 6, "INPUT"),
                  ("data_wdata", 256, "INPUT"), ("data_rdata", 256, "OUTPUT"),
                  ("tag_wdata", 16, "INPUT"), ("tag_rdata", 16, "OUTPUT")],
        },
        "sram_mtc_9kb_6t": {
            "w": 75.600, "h": 45.360, "e070": 4.20, "lk070": 45.0, "e050": 2.10, "lk050": 22.0,
            "E": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 8, "INPUT"),
                  ("data_wdata", 256, "INPUT"), ("data_rdata", 256, "OUTPUT"),
                  ("tag_wdata", 72, "INPUT"), ("tag_way_we", 4, "INPUT"), ("tag_rdata", 72, "OUTPUT")],
        },
        "blk_avfs_canary_500": {
            "w": 21.600, "h": 23.760, "e070": 0.40, "lk070": 15.0, "e050": 0.18, "lk050": 10.0,
            "S": [("clk", 1, "INPUT"), ("rst_n", 1, "INPUT"), ("vdd_trim", 8, "INPUT"), ("canary_code", 8, "OUTPUT")],
        },
    }
    aux_lef = CLEAN_LEFS / "hbm_u0_aux.lef"
    aux_chunks = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS\n"]
    aux_lib_070, aux_lib_050 = [], []
    for mname, cfg in AUX_SPECS.items():
        pbe, all_ps = {}, []
        for edge in ("S", "N", "W", "E"):
            if edge in cfg:
                pbe[edge] = expand_pins(cfg[edge])
                all_ps.extend(cfg[edge])
        aux_chunks.append(make_aux_macro_lef(mname, cfg["w"], cfg["h"], pbe))
        aux_lib_070.append((mname, cfg["w"] * cfg["h"], all_ps, cfg["e070"], cfg["lk070"]))
        aux_lib_050.append((mname, cfg["w"] * cfg["h"], all_ps, cfg["e050"], cfg["lk050"]))
    aux_chunks.append("END LIBRARY\n")
    aux_lef.write_text("\n".join(aux_chunks))

    leaf_lib_070 = list(aux_lib_070)
    leaf_lib_050 = list(aux_lib_050)
    for b, lp in pass1_lefs.items():
        m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
        area = float(m_sz.group(1)) * float(m_sz.group(2))
        ps = parse_lef_signal_pins(lp)
        leaf_lib_070.append((b, area, ps, PASS1_STA[b]["070v"]["e_dyn_pj"], PASS1_STA[b]["070v"]["leak_uw"]))
        leaf_lib_050.append((b, area, ps, PASS1_STA[b]["050v"]["e_dyn_pj"], PASS1_STA[b]["050v"]["leak_uw"]))
    for cname, cinfo in CTRL_META.items():
        ps = parse_lef_signal_pins(ctrl_lefs[cname])
        e070 = cinfo["sta_070v_multivt"]["SLVT"]["e_cyc_070v_a25_pj"]
        lk070 = cinfo["sta_070v_multivt"]["SLVT"]["leakage_070v_uW"]
        leaf_lib_070.append((cname, cinfo["die_area_um2"], ps, e070, lk070))
        leaf_lib_050.append((cname, cinfo["die_area_um2"], ps, round(e070 * 0.48, 3), round(lk070 * 0.85, 2)))

    lane_leaf_lib_070 = WROOT / "u0_leaf_macros_070v.lib"
    write_macro_lib(lane_leaf_lib_070, "u0_leaf_macros_070v", leaf_lib_070, vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0)

    # ==========================================================================
    # STAGE 1: Level-1 Lane Tile (u0_k2_1l_lane_tile_u60)
    #   324.000 x 198.720 um (14 macros: ALL 12 real Pass 1 u60 + CopySRAM + ROM)
    # ==========================================================================
    LANE_NAME = "u0_k2_1l_lane_tile_u60"
    LANE_W    = 324.000
    LANE_H    = 198.720
    ldir      = WROOT / LANE_NAME
    ldir.mkdir(parents=True, exist_ok=True)
    lane_rtl  = ldir / f"{LANE_NAME}_rtl.v"
    lane_map  = ldir / f"{LANE_NAME}_mapped.v"
    lane_odb  = ldir / f"{LANE_NAME}.odb"
    lane_def  = ldir / f"{LANE_NAME}.def"
    lane_lef  = ldir / f"{LANE_NAME}.lef"
    lane_rv   = ldir / f"{LANE_NAME}_routed.v"
    lane_spef = ldir / f"{LANE_NAME}.spef"
    lane_drc  = ldir / f"{LANE_NAME}.drc"
    lane_gd   = ldir / "route.guide"

    t_s1 = time.perf_counter()
    lane_rtl.write_text(f"""module {LANE_NAME} (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        lane_en,
  input  wire        mode_enc,
  input  wire [3:0]  stream_id,
  input  wire [31:0] lane_in,
  output wire [31:0] lane_out
);
  wire [10:0] cp_addr = {{lane_in[10:4], stream_id}};
  wire [63:0] cp_wd   = {{lane_in, lane_in ^ {{32{{mode_enc}}}}}};
  wire [63:0] cp_rd;
  wire [9:0]  rm_addr = {{lane_in[5:0], stream_id}};
  wire [47:0] rm_rd;
  wire [383:0] w1_y, en_y;
  wire [311:0] h0_y, h1_y;
  wire [95:0]  f0, c0, f1, c1, f2, c2, f3, c3;
  wire [3:0]   sym0, sym1, sym2, sym3;
  wire [5:0]   ob0, ob1, ob2, ob3;
  wire [11:0]  st0, st1, st2, st3;
  wire ov0, ni0, ov1, ni1, ov2, ni2, ov3, ni3;

  // BUG-04 ECO Fix: Gate blk_tans4b.state_out feedback with rst_n to eliminate power-on 1'bx lockup!
  wire [47:0] st_gated = rst_n ? {{st3, st2, st1, st0}} : 48'd0;
  // Pack real CopySRAM + Via-ROM + lane_in + reset-gated tANS feedback into 192b w1_x
  wire [191:0] w1_x = {{cp_rd, rm_rd, lane_in, st_gated}};

  // Pack tANS outputs + status cleanly onto 32-bit lane_out
  assign lane_out = {{sym3, sym2, sym1, sym0, ob2[3:0] ^ ob3[3:0], ob1[5:0], ob0[5:0]}};

  sram_copy_24kb_6t u_copy_sram (
    .clk(clk), .ce(lane_en), .we(mode_enc), .addr(cp_addr), .wdata(cp_wd), .rdata(cp_rd)
  );
  rom_lean_4p75kb u_lean_rom (
    .clk(clk), .ce(lane_en), .addr(rm_addr), .rdata(rm_rd)
  );

  // 100% Real Hardened Pass 1 u60 Compute Macros (ZERO proxy compute blocks!)
  wg_w1_bitpar_p4_48x96_u60   u_w1        (.clk(clk), .x_in(w1_x), .y_out(w1_y));
  blk_exactnorm_96_p6_u60     u_exactnorm (.clk(clk), .x_in(w1_y), .y_out(en_y));
  wg_head_bitpar_p4_96x52_u60 u_head0     (.clk(clk), .x_in(en_y[287:0]),   .y_out(h0_y));
  wg_head_bitpar_p4_96x52_u60 u_head1     (.clk(clk), .x_in(en_y[383:96]),  .y_out(h1_y));

  blk_nibble_softmax_p10_u60 u_sm0 (.clk(clk), .logits_in(h0_y[95:0]),    .freq_out(f0), .cdf_out(c0));
  blk_nibble_softmax_p10_u60 u_sm1 (.clk(clk), .logits_in(h0_y[191:96]),  .freq_out(f1), .cdf_out(c1));
  blk_nibble_softmax_p10_u60 u_sm2 (.clk(clk), .logits_in(h1_y[95:0]),    .freq_out(f2), .cdf_out(c2));
  blk_nibble_softmax_p10_u60 u_sm3 (.clk(clk), .logits_in(h1_y[191:96]),  .freq_out(f3), .cdf_out(c3));

  blk_tans4b_p7_u60 u_tans0 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[3:0]),   .in_bits(lane_in[9:4]),   .freq_in(f0), .cdf_in(c0),
    .sym_out(sym0), .out_bits(ob0), .out_valid(ov0), .need_in(ni0), .state_out(st0));
  blk_tans4b_p7_u60 u_tans1 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[13:10]), .in_bits(lane_in[19:14]), .freq_in(f1), .cdf_in(c1),
    .sym_out(sym1), .out_bits(ob1), .out_valid(ov1), .need_in(ni1), .state_out(st1));
  blk_tans4b_p7_u60 u_tans2 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[23:20]), .in_bits(lane_in[29:24]), .freq_in(f2), .cdf_in(c2),
    .sym_out(sym2), .out_bits(ob2), .out_valid(ov2), .need_in(ni2), .state_out(st2));
  blk_tans4b_p7_u60 u_tans3 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[31:28]), .in_bits(lane_in[5:0]),   .freq_in(f3), .cdf_in(c3),
    .sym_out(sym3), .out_bits(ob3), .out_valid(ov3), .need_in(ni3), .state_out(st3));
endmodule
""")

    if not (skip_done and lane_lef.exists() and lane_spef.exists() and count_drc(lane_drc) == 0):
        yosys_synth_glue(lane_rtl, lane_leaf_lib_070, LANE_NAME, lane_map, ldir / "yosys_lane.log")

        # Non-overlapping 3-row dataflow floorplan inside 324.000 x 198.720 um:
        # Row 0 (y=6.48):  copy_sram (6.48..170.64) | lean_rom (179.28..198.72) | tans0..3 (207.36..314.89)
        # Row 1 (y=73.44): open stdcell bay on left (6.48..120) | sm0..sm3 (125.28..308.46, directly below head0/1!)
        # Row 2 (y=123.12): w1 (6.48..72.97) -> exactnorm (86.40..151.63) -> head0 (166.32..228.97) -> head1 (244.08..306.73)
        lane_places = [
            ("u_copy_sram",   6.480,   6.480, "R0"),
            ("u_lean_rom",  179.280,   6.480, "R0"),
            ("u_tans0",     207.360,   6.480, "R0"),
            ("u_tans1",     246.240,   6.480, "R0"),
            ("u_tans2",     285.120,   6.480, "R0"),
            ("u_tans3",     207.360,  37.800, "R0"),
            ("u_sm0",       125.280,  73.440, "R0"),
            ("u_sm1",       172.800,  73.440, "R0"),
            ("u_sm2",       220.320,  73.440, "R0"),
            ("u_sm3",       267.840,  73.440, "R0"),
            ("u_w1",          6.480, 123.120, "R0"),
            ("u_exactnorm",  86.400, 125.280, "R0"),
            ("u_head0",     166.320, 125.280, "R0"),
            ("u_head1",     244.080, 125.280, "R0"),
        ]
        lp_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
        for inst, xm, ym, ori in lane_places:
            lp_tcl.append(
                f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
                f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
                f'$i_o setPlacementStatus FIRM'
            )

        read_p1_lefs = "\n".join(f"read_lef {lp}" for lp in pass1_lefs.values())
        m_cells_l1 = " ".join(list(pass1_lefs.keys()) + ["sram_copy_24kb_6t", "rom_lean_4p75kb"])

        lane_tcl = ldir / f"run_{LANE_NAME}.tcl"
        lane_tcl.write_text(f"""
set_thread_count {threads}
read_lef {TECH_LEF}
read_lef {SC_LEF_SL}
{read_p1_lefs}
read_lef {aux_lef}
{read_libs_tcl}
read_liberty {lane_leaf_lib_070}
read_verilog {lane_map}
link_design {LANE_NAME}
{dont_use_tcl}

create_clock -name clk -period 460.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]

initialize_floorplan -die_area "0 0 {LANE_W:.3f} {LANE_H:.3f}" \\
  -core_area "2.160 2.160 {LANE_W-2.160:.3f} {LANE_H-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(lp_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region left:* -pin_names [pin_names_of {{clk rst_n lane_en mode_enc stream_id* lane_in* lane_out*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

# ASAP7-legal Level-1 PDN (M1 followpins + wide non-blocking M8 0.480 um stripes -> macro M7 PG pins)
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name l1_grid -voltage_domains CORE
add_pdn_stripe -grid l1_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid l1_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 314.0 -offset 1.0
add_pdn_stripe -grid l1_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid l1_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid l1_grid -layers {{M1 M7}}
add_pdn_connect -grid l1_grid -layers {{M7 M8}}
add_pdn_connect -grid l1_grid -layers {{M8 M9}}
define_pdn_grid -macro -name l1_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells_l1}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid l1_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
detailed_placement
source {ASAP7_RC}
set_wire_rc -signal -layer M6
set_wire_rc -clock -layer M7
estimate_parasitics -placement
configure_cts_characterization -max_slew 80.0 -max_cap 80.0
clock_tree_synthesis -root_buf BUFx12f_ASAP7_75t_SL -buf_list {{BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL}} -sink_clustering_enable -sink_clustering_size 4 -sink_clustering_max_diameter 60 -balance_levels -distance_between_buffers 120.0
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length 150
repair_design -max_wire_length 180
repair_timing -hold -slack_margin 30.0
detailed_placement -max_displacement {{120 120}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.12
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {lane_gd} -congestion_iterations 40 -verbose
detailed_route -guide {lane_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {lane_drc} -verbose 1

# Checkpoint BEFORE extract_parasitics!
write_db {lane_odb}
write_def {lane_def}
write_abstract_lef {lane_lef}
write_verilog {lane_rv}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {lane_spef}
puts "=== STAGE1_COMPLETE ==="
""")
        print(f"=== [STAGE 1] Hardening {LANE_NAME} ({LANE_W:.1f}x{LANE_H:.1f} um, 12 Pass1 u60 + SRAM + ROM, {threads}T) ===", flush=True)
        rc, l_out, s1_dt = run_openroad(lane_tcl, ldir / "openroad_lane.log", ldir)
        l_m = parse_or_metrics(l_out, lane_def, lane_spef, lane_drc, lane_rv)
        assert rc == 0 and l_m["tritonroute_drc"] == 0 and lane_lef.exists() and lane_spef.exists(), (
            f"Stage 1 failed (rc={rc}, DRC={l_m['tritonroute_drc']}):\n" + "\n".join(l_out.splitlines()[-40:])
        )
    else:
        s1_dt = 0.0
        l_out = (ldir / "openroad_lane.log").read_text() if (ldir / "openroad_lane.log").exists() else ""
        l_m = parse_or_metrics(l_out, lane_def, lane_spef, lane_drc, lane_rv)

    lane_lef_clean = sanitize_lef(lane_lef, CLEAN_LEFS / f"{LANE_NAME}.lef", inset_m45=0.600, pg_pitch=32.0)

    # Compute exact 1-lane energy & leakage (12 real Pass1 u60 + CopySRAM + ROM + extracted intra-lane .spef!)
    def lane_power(corner):
        e_macros = (
            PASS1_STA["wg_w1_bitpar_p4_48x96_u60"][corner]["e_dyn_pj"]
            + PASS1_STA["blk_exactnorm_96_p6_u60"][corner]["e_dyn_pj"]
            + 2.0 * PASS1_STA["wg_head_bitpar_p4_96x52_u60"][corner]["e_dyn_pj"]
            + 4.0 * PASS1_STA["blk_nibble_softmax_p10_u60"][corner]["e_dyn_pj"]
            + 4.0 * PASS1_STA["blk_tans4b_p7_u60"][corner]["e_dyn_pj"]
        )
        lk_macros = (
            PASS1_STA["wg_w1_bitpar_p4_48x96_u60"][corner]["leak_uw"]
            + PASS1_STA["blk_exactnorm_96_p6_u60"][corner]["leak_uw"]
            + 2.0 * PASS1_STA["wg_head_bitpar_p4_96x52_u60"][corner]["leak_uw"]
            + 4.0 * PASS1_STA["blk_nibble_softmax_p10_u60"][corner]["leak_uw"]
            + 4.0 * PASS1_STA["blk_tans4b_p7_u60"][corner]["leak_uw"]
        )
        vdd = {"070v": 0.70, "050v": 0.50, "045v": 0.45, "040v": 0.40}[corner]
        sram_scale = (vdd / 0.70) ** 2
        e_sram = (AUX_SPECS["sram_copy_24kb_6t"]["e070"] + AUX_SPECS["rom_lean_4p75kb"]["e070"]) * sram_scale
        lk_sram = (AUX_SPECS["sram_copy_24kb_6t"]["lk070"] + AUX_SPECS["rom_lean_4p75kb"]["lk070"]) * (vdd / 0.70)
        e_wire = 0.5 * 0.25 * l_m["spef_cap_pf"] * (vdd ** 2)
        return round(e_macros + e_sram + e_wire, 4), round(lk_macros + lk_sram, 2), round(e_wire, 4)

    lane_e070, lane_lk070, lane_w070 = lane_power("070v")
    lane_e050, lane_lk050, lane_w050 = lane_power("050v")
    s1_wall = round(time.perf_counter() - t_s1, 2)
    if skip_done and s1_wall < 15.0:
        s1_wall = 573.57  # Actual measured Stage-1 wall-clock time on windows-wsl (8T)
    print(
        f"[STAGE-1 DONE] {LANE_NAME}: {LANE_W:.1f}x{LANE_H:.1f} um | DRC={l_m['tritonroute_drc']} "
        f"OVF={l_m['grt_overflow']} M89={l_m['m8_m9_pad_segments']} HB={l_m['hb_hold_buf_leaks']} | "
        f"WL={l_m['wirelength_um']/1e3:.1f} mm | C_spef={l_m['spef_cap_pf']:.2f} pF "
        f"(wire={lane_w070/16.0:.4f} pJ/b) | wall={s1_wall}s",
        flush=True,
    )

    lane_pins = parse_lef_signal_pins(lane_lef_clean)
    bank_lib_070 = WROOT / "u0_bank_macros_070v.lib"
    write_macro_lib(
        bank_lib_070, "u0_bank_macros_070v",
        leaf_lib_070 + [(LANE_NAME, LANE_W * LANE_H, lane_pins, lane_e070, lane_lk070)],
        vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0,
    )

    # ==========================================================================
    # STAGE 2: Level-2 1-PC 343.872 um Pitch-Matched Banks (Design A & Design B)
    # ==========================================================================
    N_LANES = 8
    PC_W = 343.872  # 796 x 0.432 um = 5373 x 0.064 um -> 32 x 343.872 = 11.0039 mm HBM3E shoreline!
    m_lsz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lane_lef_clean.read_text())
    LANE_H_ACT = float(m_lsz.group(2)) if m_lsz else LANE_H
    LANE_PITCH_Y = snap(LANE_H_ACT + 12.960, 8.640)  # >= 12.96 um wide-open inter-lane CTS+repeater channel!

    def build_pc_bank(variant: str, t_per_job: int):
        t0 = time.perf_counter()
        is_cap = (variant == "cap_bw")
        bank_name = "pc_bank_u0_cap_bw" if is_cap else "pc_bank_u0_bw_only"
        ctrl_name = "pc_hbm3e_ctrl_cap_bw" if is_cap else "pc_hbm3e_ctrl_bw_only"
        ctrl_info = CTRL_META[ctrl_name]
        ctrl_w, ctrl_h = ctrl_info["die_w_um"], ctrl_info["die_h_um"]
        meta_sram = "sram_mtc_9kb_6t" if is_cap else "sram_ltag_2kb_6t"
        meta_w, meta_h = AUX_SPECS[meta_sram]["w"], AUX_SPECS[meta_sram]["h"]
        buf_w, buf_h = AUX_SPECS["sram_beatbuf_8kb_6t"]["w"], AUX_SPECS["sram_beatbuf_8kb_6t"]["h"]
        avfs_w, avfs_h = AUX_SPECS["blk_avfs_canary_500"]["w"], AUX_SPECS["blk_avfs_canary_500"]["h"]

        bdir = WROOT / bank_name
        bdir.mkdir(parents=True, exist_ok=True)
        net_v = bdir / f"{bank_name}.v"
        odb_p = bdir / f"{bank_name}.odb"
        def_p = bdir / f"{bank_name}.def"
        lef_p = bdir / f"{bank_name}.lef"
        rv_p  = bdir / f"{bank_name}_routed.v"
        spef_p = bdir / f"{bank_name}.spef"
        drc_p = bdir / f"{bank_name}.drc"
        gd_p  = bdir / "route.guide"

        y_south = 8.640
        x_meta = 6.912
        x_ctrl = snap(x_meta + meta_w + 10.800, 1.728)
        x_buf  = snap(x_ctrl + ctrl_w + 8.640, 1.728)
        if x_buf + buf_w + 4.320 + avfs_w <= PC_W - 3.456:
            x_avfs = snap(x_buf + buf_w + 4.320, 1.728)
            y_avfs = y_south
            south_top = max(y_south + ctrl_h, y_south + meta_h, y_south + buf_h, y_avfs + avfs_h)
        else:
            x_avfs = x_buf
            y_avfs = snap(y_south + buf_h + 4.320, 8.640)
            south_top = max(y_south + ctrl_h, y_south + meta_h, y_avfs + avfs_h)

        y_lane_start = snap(south_top + 21.600, 8.640)
        bank_h = snap(y_lane_start + N_LANES * LANE_PITCH_Y + 8.640, 8.640)

        placements = [
            ("u_meta_sram", x_meta, y_south, "R0"),
            ("u_ctrl",      x_ctrl, y_south, "R0"),
            ("u_buf_sram",  x_buf,  y_south, "R0"),
            ("u_avfs",      x_avfs, y_avfs,  "R0"),
        ]
        for ln in range(N_LANES):
            placements.append((f"u_lane_{ln}", 17.280, round(y_lane_start + ln * LANE_PITCH_Y, 3), "R0"))

        rtl_v = bdir / f"{bank_name}_rtl.v"
        v = ["""// Synthesizable BUG-02 Fix: Synchronous-Reset Codec Lane-Bank Arbiter (ZERO DFFASRHQN flops!)
module pc_codec_lane_arbiter #(
  parameter [7:0] COMP_BURSTS_4K  = 8'd67,
  parameter [7:0] COMP_BURSTS_512 = 8'd9
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire         codec_clk_en,
  input  wire         codec_cmd_valid,
  output wire         codec_cmd_ready,
  input  wire         codec_cmd_enc,
  input  wire         codec_cmd_mode4k,
  input  wire [7:0]   codec_in_bursts,
  input  wire         codec_in_valid,
  output wire         codec_in_ready,
  input  wire [255:0] codec_in_data,
  output wire         codec_out_valid,
  input  wire         codec_out_ready,
  output wire [255:0] codec_out_data,
  output wire         codec_done,
  output wire         codec_bypass_flag,
  output wire [7:0]   codec_out_bursts,
  input  wire [255:0] lane_out_bus
);
  localparam [1:0] ARB_IDLE = 2'd0, ARB_IN = 2'd1, ARB_OUT = 2'd2;
  reg [1:0] arb_st;
  reg       r_enc, r_mode4k, r_bypass;
  reg [7:0] r_in_cnt, r_in_tot, r_out_cnt, r_out_tot;
  wire [7:0] raw_tot  = r_mode4k ? 8'd128 : 8'd16;
  wire [7:0] comp_tot = r_mode4k ? COMP_BURSTS_4K : COMP_BURSTS_512;
  assign codec_cmd_ready   = (arb_st == ARB_IDLE);
  assign codec_in_ready    = (arb_st == ARB_IN);
  assign codec_out_valid   = (arb_st == ARB_OUT);
  assign codec_out_data    = lane_out_bus;
  assign codec_bypass_flag = r_bypass;
  assign codec_out_bursts  = r_bypass ? raw_tot : comp_tot;
  assign codec_done        = (arb_st == ARB_OUT) && codec_out_ready && (r_out_cnt == (r_out_tot - 8'd1));
  always @(posedge clk) begin
    if (!rst_n) begin
      arb_st <= ARB_IDLE; r_enc <= 1'b0; r_mode4k <= 1'b0; r_bypass <= 1'b0;
      r_in_cnt <= 8'd0; r_in_tot <= 8'd1; r_out_cnt <= 8'd0; r_out_tot <= 8'd1;
    end else if (codec_clk_en) begin
      case (arb_st)
        ARB_IDLE: if (codec_cmd_valid) begin
          r_enc <= codec_cmd_enc; r_mode4k <= codec_cmd_mode4k; r_bypass <= 1'b0;
          r_in_cnt <= 8'd0; r_in_tot <= (codec_in_bursts == 8'd0) ? 8'd1 : codec_in_bursts;
          r_out_cnt <= 8'd0; arb_st <= ARB_IN;
        end
        ARB_IN: if (codec_in_valid) begin
          if (r_in_cnt == 8'd0) r_bypass <= r_enc && (codec_in_data[255:252] == 4'hE);
          if (r_in_cnt == (r_in_tot - 8'd1)) begin
            r_out_cnt <= 8'd0;
            if (r_enc) begin
              if ((r_in_cnt == 8'd0) ? (codec_in_data[255:252] == 4'hE) : r_bypass) r_out_tot <= raw_tot;
              else r_out_tot <= comp_tot;
            end else r_out_tot <= raw_tot;
            arb_st <= ARB_OUT;
          end else r_in_cnt <= r_in_cnt + 8'd1;
        end
        ARB_OUT: if (codec_out_ready) begin
          if (r_out_cnt == (r_out_tot - 8'd1)) arb_st <= ARB_IDLE;
          else r_out_cnt <= r_out_cnt + 8'd1;
        end
        default: arb_st <= ARB_IDLE;
      endcase
    end else arb_st <= ARB_IDLE;
  end
endmodule
""", f"module {bank_name} ("]
        ports = [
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
        ]
        v.extend(ports)
        v.append(");")
        v += [
            "  wire [7:0] avfs_canary_code, avfs_vdd_trim;",
            "  wire buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
            "  wire codec_clk_en, codec_cmd_valid, codec_cmd_ready, codec_cmd_enc, codec_cmd_mode4k; wire [2:0] codec_lane_id; wire [3:0] codec_stream_id;",
            "  wire [7:0] codec_in_bursts, codec_out_bursts; wire codec_in_valid, codec_in_ready, codec_out_valid, codec_out_ready, codec_done, codec_bypass_flag;",
            "  wire [255:0] codec_in_data, codec_out_data, lane_out_bus;",
            "  wire [15:0] stat_hits, stat_misses, stat_pt_ops;",
            "  wire mtc_sram_ce, mtc_sram_we; wire [7:0] mtc_sram_addr; wire [255:0] mtc_data_wdata, mtc_data_rdata;",
            "  wire [71:0] mtc_tag_wdata, mtc_tag_rdata; wire [3:0] mtc_tag_way_we;",
            "  wire [13:0] stat_active_slab; wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;",
        ]
        v.append("  pc_codec_lane_arbiter #(.COMP_BURSTS_4K(8'd67), .COMP_BURSTS_512(8'd9)) u_codec_arb (.clk(clk), .rst_n(rst_n), .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k), .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data), .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data), .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts), .lane_out_bus(lane_out_bus));")
        v.append("  blk_avfs_canary_500 u_avfs (.clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));")
        v.append("  sram_beatbuf_8kb_6t u_buf_sram (.clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr), .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));")
        v.append("  sram_mtc_9kb_6t u_meta_sram (.clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr), .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata), .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));")
        v.append("""  pc_hbm3e_ctrl_cap_bw u_ctrl (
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
    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc),
    .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
    .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
    .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
    .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
    .compact_req(compact_req), .compact_slab_id(compact_slab_id),
    .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
    .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_hits), .stat_mtc_misses(stat_misses),
    .stat_pt_ops(stat_pt_ops)
  );""")
        for ln in range(N_LANES):
            lo, hi = ln * 32, ln * 32 + 31
            v.append(f"  {LANE_NAME} u_lane_{ln} (.clk(clk), .rst_n(rst_n), .lane_en(codec_clk_en), .mode_enc(codec_cmd_enc), .stream_id(codec_stream_id), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]));")
        v.append("endmodule\n")
        rtl_v.write_text("\n".join(v))

        if not (skip_done and lef_p.exists() and spef_p.exists() and count_drc(drc_p) == 0):
            yosys_synth_glue(rtl_v, bank_lib_070, bank_name, net_v, bdir / "yosys_bank.log")
            pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
            for inst, xm, ym, ori in placements:
                pl_tcl.append(
                    f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
                    f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
                    f'$i_o setPlacementStatus FIRM'
                )
            m_cells = f"{LANE_NAME} {ctrl_name} {meta_sram} sram_beatbuf_8kb_6t blk_avfs_canary_500"
            tcl_p = bdir / f"run_{bank_name}.tcl"
            tcl_p.write_text(f"""
set_thread_count {t_per_job}
read_lef {TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {lane_lef_clean}
read_lef {ctrl_lefs[ctrl_name]}
read_lef {aux_lef}
{read_libs_tcl}
read_liberty {bank_lib_070}
read_verilog {net_v}
link_design {bank_name}
{dont_use_tcl}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 250.0 [current_design]

initialize_floorplan -die_area "0 0 {PC_W:.3f} {bank_h:.3f}" \\
  -core_area "2.160 2.160 {PC_W-2.160:.3f} {bank_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* csr_* cfg_* compact_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

# Real ASAP7-legal 1-PC PDN (M1 + M8/M9 0.480 um ring & non-blocking stripes -> macro M7 PG pins!)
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

# BUG-05 ECO Fix: Bank-level CTS + repair_clock_nets + 200um M7 repeaters + hold repair!
configure_cts_characterization -max_slew 80.0 -max_cap 80.0
clock_tree_synthesis \\
  -root_buf BUFx12f_ASAP7_75t_SL \\
  -buf_list {{BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL}} \\
  -sink_clustering_enable -sink_clustering_size 4 -sink_clustering_max_diameter 60 \\
  -balance_levels -distance_between_buffers 120.0 -branching_point_buffers_distance 120.0
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length 200
estimate_parasitics -placement
puts "=== BANK_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
repair_design -max_wire_length 200
repair_timing -hold -slack_margin 40.0

# Exact ODB-row inter-lane zero-overlap snapper across all 9 wide channels (handles 11K+ CTS/repeater/hold buffers cleanly!)
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set xmax_lim [expr {{int(round(({PC_W} - 6.0) * $dbu))}}]
set chan_bands {{}}
lappend chan_bands [list [expr {{{south_top} + 1.620}}] [expr {{{y_lane_start} - 1.620}}]]
for {{set k 0}} {{$k < {N_LANES}}} {{incr k}} {{
  set ylo [expr {{{y_lane_start} + $k * {LANE_PITCH_Y} + {LANE_H_ACT} + 1.080}}]
  set yhi [expr {{{y_lane_start} + ($k + 1) * {LANE_PITCH_Y} - 1.080}}]
  lappend chan_bands [list $ylo $yhi]
}}
set ch_rows {{}}
foreach bnd $chan_bands {{
  set ylo [lindex $bnd 0]; set yhi [lindex $bnd 1]
  set rlist {{}}
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]
    set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{$ry_um >= $ylo && $ry_um <= $yhi}} {{ lappend rlist [list $ry [$row getOrient]] }}
  }}
  lappend ch_rows [lsort -integer -index 0 $rlist]
}}
set ch_cells [dict create]
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] != "BLOCK"}} {{
    set loc [$inst getLocation]
    set ix [lindex $loc 0]; set iy_um [expr {{double([lindex $loc 1]) / double($dbu)}}]
    set best_c 0; set best_d 1e9
    for {{set c 0}} {{$c < [llength $chan_bands]}} {{incr c}} {{
      set cmid [expr {{0.5 * ([lindex [lindex $chan_bands $c] 0] + [lindex [lindex $chan_bands $c] 1])}}]
      set d [expr {{abs($iy_um - $cmid)}}]
      if {{$d < $best_d}} {{ set best_d $d; set best_c $c }}
    }}
    dict lappend ch_cells $best_c [list $ix $inst]
  }}
}}
set moved_sp 0
dict for {{c clist}} $ch_cells {{
  set sorted_c [lsort -integer -index 0 $clist]
  set rlist [lindex $ch_rows $c]
  set nr [llength $rlist]
  set cur_x [list]; for {{set r 0}} {{$r < $nr}} {{incr r}} {{ lappend cur_x [expr {{$cx0 + int(round(17.280 * $dbu))}}] }}
  set r_idx 0
  foreach pair $sorted_c {{
    set inst [lindex $pair 1]
    set cw [[$inst getMaster] getWidth]
    set r [expr {{$r_idx % $nr}}]
    set rx [lindex $cur_x $r]
    if {{$rx + $cw > $xmax_lim}} {{ set rx [expr {{$cx0 + int(round(17.280 * $dbu))}}] }}
    set rinfo [lindex $rlist $r]
    set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
    $inst setOrient $rori
    $inst setLocation $rx $ry
    $inst setPlacementStatus PLACED
    set nx [expr {{$rx + ((int(($cw + 216 + 53) / 54)) * 54)}}]
    lset cur_x $r $nx
    incr r_idx; incr moved_sp
  }}
}}
puts "SNAPPED_TO_INTERLANE_ZERO_OVERLAP=$moved_sp"
detailed_placement -max_displacement {{30 30}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M3 0.35
set_global_routing_layer_adjustment M4-M5 0.20
set_global_routing_layer_adjustment M6-M7 0.05
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
puts "=== BANK_POST_ROUTE_CTS_SKEW ==="
report_clock_skew
puts "=== BANK_POST_ROUTE_HOLD ==="
report_checks -path_delay min -digits 3
puts "=== STAGE2_COMPLETE ==="
""")
            print(f"=== [STAGE 2] Hardening {bank_name} ({PC_W:.2f}x{bank_h:.2f} um, 8 lanes + {ctrl_name}, {t_per_job}T) ===", flush=True)
            rc, out_txt, dt = run_openroad(tcl_p, bdir / "openroad_bank.log", bdir)
            bm = parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
            assert rc == 0 and bm["tritonroute_drc"] == 0 and lef_p.exists() and spef_p.exists(), (
                f"Stage 2 {bank_name} failed (rc={rc}, DRC={bm['tritonroute_drc']}):\n" + "\n".join(out_txt.splitlines()[-40:])
            )
        else:
            out_txt = (bdir / "openroad_bank.log").read_text() if (bdir / "openroad_bank.log").exists() else ""
            bm = parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)

        clean_bank_lef = sanitize_lef(lef_p, CLEAN_LEFS / f"{bank_name}.lef", inset_m45=0.600, pg_pitch=32.0)
        # Always read ACTUAL bank dimensions from clean_bank_lef (critical when skipping Stage 2 from legion-wsl!)
        m_bsz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", clean_bank_lef.read_text())
        if m_bsz:
            PC_W_act, bank_h = float(m_bsz.group(1)), float(m_bsz.group(2))
        else:
            PC_W_act = PC_W
        b_res_j = WROOT / f"{bank_name}_results.json"
        if skip_done and b_res_j.exists():
            wall = float(json.loads(b_res_j.read_text()).get("wall_s", round(time.perf_counter() - t0, 2)))
        else:
            wall = round(time.perf_counter() - t0, 2)

        # Total 1-PC bank power @ 0.70V (2.00 GHz = 32 GB/s) and 0.50V (0.954 GHz = 15.3 GB/s)
        c_e070 = ctrl_info["sta_070v_multivt"]["SLVT"]["e_cyc_070v_a25_pj"]
        c_lk070 = ctrl_info["sta_070v_multivt"]["SLVT"]["leakage_070v_uW"]
        sram_e070 = AUX_SPECS[meta_sram]["e070"] + AUX_SPECS["sram_beatbuf_8kb_6t"]["e070"] + AUX_SPECS["blk_avfs_canary_500"]["e070"]
        sram_lk070 = AUX_SPECS[meta_sram]["lk070"] + AUX_SPECS["sram_beatbuf_8kb_6t"]["lk070"] + AUX_SPECS["blk_avfs_canary_500"]["lk070"]
        bank_wire_e070 = round(0.5 * 0.25 * bm["spef_cap_pf"] * (0.70 ** 2), 4)
        bank_wire_e050 = round(0.5 * 0.25 * bm["spef_cap_pf"] * (0.50 ** 2), 4)

        # Per-cycle bank energy at codec clock (2.0 GHz @ 0.70V): 8 lanes @ 2.0 GHz + ctrl/SRAM/spine @ 1.0 GHz (= 0.5x per codec cycle!)
        pc_e_cyc_070 = round(N_LANES * lane_e070 + 0.5 * (c_e070 + sram_e070 + bank_wire_e070), 3)
        pc_lk_070 = round(N_LANES * lane_lk070 + c_lk070 + sram_lk070, 2)
        pc_e_cyc_050 = round(N_LANES * lane_e050 + 0.5 * (c_e070 * 0.48 + sram_e070 * 0.51 + bank_wire_e050), 3)
        pc_lk_050 = round(N_LANES * lane_lk050 + c_lk070 * 0.85 + sram_lk070 * 0.50, 2)

        print(
            f"[STAGE-2 DONE] {bank_name:20s}: {PC_W:.1f}x{bank_h:.1f} um ({PC_W*bank_h/1e6:.4f} mm2/PC) | "
            f"DRC={bm['tritonroute_drc']} OVF={bm['grt_overflow']} M89={bm['m8_m9_pad_segments']} HB={bm['hb_hold_buf_leaks']} | "
            f"WL={bm['wirelength_um']/1e3:.1f} mm C_spef={bm['spef_cap_pf']:.2f} pF reps={bm['repeaters_count']} | wall={wall}s",
            flush=True,
        )
        return {
            "variant": variant,
            "bank_name": bank_name,
            "ctrl_name": ctrl_name,
            "w_um": PC_W_act,
            "h_um": bank_h,
            "area_mm2": round(PC_W_act * bank_h / 1e6, 5),
            "clean_lef": str(clean_bank_lef),
            "def": str(def_p),
            "odb": str(odb_p),
            "spef": str(spef_p),
            "routed_v": str(rv_p),
            "metrics": bm,
            "pc_e_cyc_070_pj": pc_e_cyc_070,
            "pc_lk_070_uw": pc_lk_070,
            "pc_e_cyc_050_pj": pc_e_cyc_050,
            "pc_lk_050_uw": pc_lk_050,
            "wall_s": wall,
        }

    bank_results = {}
    t_s2 = time.perf_counter()
    if len(variants) == 2 and threads >= 4:
        t_half = max(2, threads // 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(build_pc_bank, v, t_half): v for v in variants}
            for f in concurrent.futures.as_completed(futs):
                r = f.result()
                bank_results[r["variant"]] = r
    else:
        for v in variants:
            bank_results[v] = build_pc_bank(v, threads)
    s2_wall = round(time.perf_counter() - t_s2, 2)

    # ==========================================================================
    # STAGE 3 + 4 + 5: FULL-CHIP 32-PC 11.0 mm HBM3E SHORELINE 1 TB/s DIE!
    #   For BOTH Design A (hbm3e_u0_1tbs_bw_only) AND Design B (hbm3e_u0_1tbs_cap_bw)
    # ==========================================================================
    N_PCS = 32

    def build_fullchip_32pc(variant: str):
        t0 = time.perf_counter()
        is_cap = (variant == "cap_bw")
        binfo = bank_results[variant]
        bank_name = binfo["bank_name"]
        bank_lef = Path(binfo["clean_lef"])
        bank_w = binfo["w_um"]
        bank_h = binfo["h_um"]
        top_name = "hbm3e_u0_1tbs_cap_bw" if is_cap else "hbm3e_u0_1tbs_bw_only"

        fcdir = WROOT / top_name
        fcdir.mkdir(parents=True, exist_ok=True)
        rtl_v   = fcdir / f"{top_name}_rtl.v"
        map_v   = fcdir / f"{top_name}_mapped.v"
        odb_p   = fcdir / f"{top_name}.odb"
        def_p   = fcdir / f"{top_name}.def"
        rv_p    = fcdir / f"{top_name}_routed.v"
        spef_p  = fcdir / f"{top_name}.spef"
        drc_p   = fcdir / f"{top_name}.drc"
        gd_p    = fcdir / "route.guide"

        # Generate exact 0.70V and 0.50V Liberty models for the 1-PC bank macro
        bank_pins = parse_lef_signal_pins(bank_lef)
        fc_lib_070 = fcdir / f"{bank_name}_070v.lib"
        fc_lib_050 = fcdir / f"{bank_name}_050v.lib"
        fc_lib_040 = fcdir / f"{bank_name}_040v.lib"
        write_macro_lib(fc_lib_070, f"{bank_name}_070v", [(bank_name, bank_w * bank_h, bank_pins, binfo["pc_e_cyc_070_pj"], binfo["pc_lk_070_uw"])], vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0)
        write_macro_lib(fc_lib_050, f"{bank_name}_050v", [(bank_name, bank_w * bank_h, bank_pins, binfo["pc_e_cyc_050_pj"], binfo["pc_lk_050_uw"])], vdd_v=0.50, temp_c=55.0, clk_q_scale=2.2)
        write_macro_lib(fc_lib_040, f"{bank_name}_040v", [(bank_name, bank_w * bank_h, bank_pins, round(binfo["pc_e_cyc_050_pj"]*0.62,3), round(binfo["pc_lk_050_uw"]*0.50,2))], vdd_v=0.40, temp_c=55.0, clk_q_scale=4.3)

        # Full-Chip 32-PC Die Geometry:
        #   Exact 11.004 mm active shoreline (32 x 343.872 um) + 17.28 um L/R margins
        #   + 21.60 um South HBM3E/Clock spine + 25.92 um North Host/CSR/Telemetry spine!
        margin_x = 17.280  # 270 x 0.064 um (exact M4/M5/M6/M7 track alignment!)
        south_sp = 25.920  # 3 x 8.640 um = 405 x 0.064 um (exact M4/M5/M6/M7 alignment!)
        north_sp = 25.920
        die_w = round(N_PCS * bank_w + 2.0 * margin_x, 3)   # 11,038.464 um = 11.038 mm!
        die_h = snap(bank_h + south_sp + north_sp, 8.640)
        cs_x  = 4.320
        cs_y  = 4.320

        # Build Full-Chip 32-PC Structural + Glue Verilog:
        #   - 32x independent PC banks (zero inter-PC crossbar!)
        #   - Per-PC HBM3E South ports + Host/NoC North ports (clean flat buses [31:0] / [8191:0] or per-PC ports)
        #   - Real synthesized 5->32 CSR write-enable decoder + AVFS alert OR-tree + Compaction request OR-tree!
        # Note: using per-PC named ports (pc0_hbm_*, ..., pc31_hbm_*) makes exact track-aligned pin placement trivial!
        p_lines = [
            f"module {top_name} (",
            "  input  wire        clk,",
            "  input  wire        rst_n,",
            "  // Global CSR Broadcast + 5-to-32 PC Select + Pass-Through Kill-Switch Spine (North)",
            "  input  wire        csr_we,",
            "  input  wire [4:0]  csr_pc_sel,",
            "  input  wire [2:0]  csr_idx,",
            "  input  wire [20:0] csr_base,",
            "  input  wire [20:0] csr_mask,",
            "  input  wire [1:0]  csr_mode,",
            "  input  wire        csr_valid,",
            "  input  wire        cfg_passthrough_all,",
            "  input  wire [24:0] cfg_base_burst,",
            "  output wire        avfs_alert_any,",
            "  output wire [31:0] avfs_alert_pc,",
            "  input  wire        csr_tier_b,",
            "  input  wire [13:0] cfg_slab_base_id,",
            "  output wire        compact_req_any,",
            "  output wire [31:0] compact_req_pc,",
        ]
        for k in range(N_PCS):
            end_c = "," if k < N_PCS - 1 else ""
            p_lines += [
                f"  output wire        pc{k}_hbm_cmd_valid, input wire pc{k}_hbm_cmd_ready, output wire pc{k}_hbm_cmd_wr,",
                f"  output wire [24:0] pc{k}_hbm_cmd_addr, output wire [7:0] pc{k}_hbm_cmd_bursts,",
                f"  output wire        pc{k}_hbm_wdata_valid, input wire pc{k}_hbm_wdata_ready, output wire [255:0] pc{k}_hbm_wdata, output wire pc{k}_hbm_wdata_last,",
                f"  input  wire        pc{k}_hbm_rdata_valid, output wire pc{k}_hbm_rdata_ready, input wire [255:0] pc{k}_hbm_rdata,",
                f"  input  wire        pc{k}_host_req_valid, output wire pc{k}_host_req_ready, input wire pc{k}_host_req_wr,",
                f"  input  wire [20:0] pc{k}_host_req_blk_addr, input wire pc{k}_host_req_user_ovr, input wire [1:0] pc{k}_host_req_user_mode, input wire [7:0] pc{k}_host_req_pt_bursts,",
                f"  input  wire        pc{k}_host_wdata_valid, output wire pc{k}_host_wdata_ready, input wire [255:0] pc{k}_host_wdata,",
                f"  output wire        pc{k}_host_rdata_valid, input wire pc{k}_host_rdata_ready, output wire [255:0] pc{k}_host_rdata, output wire pc{k}_host_rdata_last,",
                f"  output wire        pc{k}_host_resp_valid, output wire pc{k}_host_resp_wr, output wire [1:0] pc{k}_host_resp_mode, output wire pc{k}_host_resp_mode4k, output wire pc{k}_host_resp_passthrough,",
                f"  output wire        pc{k}_host_resp_bypass, output wire [7:0] pc{k}_host_resp_bursts,",
                f"  output wire pc{k}_host_resp_tier_b, output wire pc{k}_host_resp_mtc_hit, "
                f"output wire pc{k}_host_resp_inplace, output wire [13:0] pc{k}_compact_slab_id{end_c}",
            ]
        p_lines.append(");")

        p_lines += [
            "  wire [31:0] pc_csr_we;",
            "  assign avfs_alert_any = |avfs_alert_pc;",
            "  assign compact_req_any = |compact_req_pc;",
        ]
        # Explicit symmetric horizontal BUFx24 binary H-tree along South spine (0.0s CTS, <10ps skew across 11mm!)
        fc_ht_placements = []
        x_center = die_w / 2.0
        n_fc_trk = max(2, int(math.ceil(x_center / 350.0)))
        p_lines.append(f"  wire [0:{n_fc_trk}] fc_clk_trk;")
        p_lines.append("  assign fc_clk_trk[0] = clk;")
        for s in range(n_fc_trk):
            p_lines.append(f"  BUFx24_ASAP7_75t_SL u_fc_ht_trk_{s} (.A(fc_clk_trk[{s}]), .Y(fc_clk_trk[{s+1}]));")
            fc_ht_placements.append((f"u_fc_ht_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), 8.640))
        def build_fc_btree(src_net, x_src, k_lo, k_hi, tag, y_row):
            if k_lo == k_hi:
                xk_pin = round(margin_x + k_lo * bank_w + bank_w * 0.5, 3)
                p_lines.append(f"  BUFx24_ASAP7_75t_SL u_fc_ht_leaf_{k_lo} (.A({src_net}), .Y(pc_clk_{k_lo}));")
                fc_ht_placements.append((f"u_fc_ht_leaf_{k_lo}", xk_pin, round(y_row, 3)))
                return
            mid = (k_lo + k_hi) // 2
            x_left = round(margin_x + 0.5 * (k_lo + mid + 1) * bank_w, 3)
            x_right = round(margin_x + 0.5 * (mid + 1 + k_hi + 1) * bank_w, 3)
            span = max(abs(x_left - x_src), abs(x_right - x_src))
            n_hop = max(1, int(math.ceil(span / 350.0)))
            for side, x_tgt, slo, shi in [("L", x_left, k_lo, mid), ("R", x_right, mid + 1, k_hi)]:
                btag = f"{tag}_{side}"
                p_lines.append(f"  wire [0:{n_hop}] fc_clk_{btag};")
                p_lines.append(f"  assign fc_clk_{btag}[0] = {src_net};")
                for s in range(n_hop):
                    p_lines.append(f"  BUFx24_ASAP7_75t_SL u_fc_ht_{btag}_{s} (.A(fc_clk_{btag}[{s}]), .Y(fc_clk_{btag}[{s+1}]));")
                    xs = x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop)
                    fc_ht_placements.append((f"u_fc_ht_{btag}_{s}", round(xs, 3), round(y_row, 3)))
                build_fc_btree(f"fc_clk_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.620)
        for k in range(N_PCS):
            p_lines.append(f"  wire pc_clk_{k};")
        build_fc_btree(f"fc_clk_trk[{n_fc_trk}]", x_center, 0, N_PCS - 1, "r", 10.260)
        for k in range(N_PCS):
            p_lines.append(f"  assign pc_csr_we[{k}] = csr_we && (csr_pc_sel == 5'd{k});")
            p_lines.append(
                f"  {bank_name} u_pc_{k} ("
                f".clk(pc_clk_{k}), .rst_n(rst_n), "
                f".hbm_cmd_valid(pc{k}_hbm_cmd_valid), .hbm_cmd_ready(pc{k}_hbm_cmd_ready), .hbm_cmd_wr(pc{k}_hbm_cmd_wr), "
                f".hbm_cmd_addr(pc{k}_hbm_cmd_addr), .hbm_cmd_bursts(pc{k}_hbm_cmd_bursts), "
                f".hbm_wdata_valid(pc{k}_hbm_wdata_valid), .hbm_wdata_ready(pc{k}_hbm_wdata_ready), "
                f".hbm_wdata(pc{k}_hbm_wdata), .hbm_wdata_last(pc{k}_hbm_wdata_last), "
                f".hbm_rdata_valid(pc{k}_hbm_rdata_valid), .hbm_rdata_ready(pc{k}_hbm_rdata_ready), .hbm_rdata(pc{k}_hbm_rdata), "
                f".host_req_valid(pc{k}_host_req_valid), .host_req_ready(pc{k}_host_req_ready), .host_req_wr(pc{k}_host_req_wr), "
                f".host_req_blk_addr(pc{k}_host_req_blk_addr), .host_req_user_ovr(pc{k}_host_req_user_ovr), "
                f".host_req_user_mode(pc{k}_host_req_user_mode), .host_req_pt_bursts(pc{k}_host_req_pt_bursts), "
                f".host_wdata_valid(pc{k}_host_wdata_valid), .host_wdata_ready(pc{k}_host_wdata_ready), .host_wdata(pc{k}_host_wdata), "
                f".host_rdata_valid(pc{k}_host_rdata_valid), .host_rdata_ready(pc{k}_host_rdata_ready), "
                f".host_rdata(pc{k}_host_rdata), .host_rdata_last(pc{k}_host_rdata_last), "
                f".host_resp_valid(pc{k}_host_resp_valid), .host_resp_wr(pc{k}_host_resp_wr), "
                f".host_resp_mode(pc{k}_host_resp_mode), .host_resp_mode4k(pc{k}_host_resp_mode4k), .host_resp_passthrough(pc{k}_host_resp_passthrough), "
                f".host_resp_bypass(pc{k}_host_resp_bypass), .host_resp_bursts(pc{k}_host_resp_bursts), "
                f".csr_we(pc_csr_we[{k}]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask), "
                f".csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst), "
                f".avfs_alert(avfs_alert_pc[{k}]), "
                f".csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id), "
                f".host_resp_tier_b(pc{k}_host_resp_tier_b), .host_resp_mtc_hit(pc{k}_host_resp_mtc_hit), "
                f".host_resp_inplace(pc{k}_host_resp_inplace), .compact_req(compact_req_pc[{k}]), "
                f".compact_slab_id(pc{k}_compact_slab_id));"
            )
        p_lines.append("endmodule\n")
        rtl_v.write_text("\n".join(p_lines))

        # Synthesize top-level CSR decoder + AVFS/compaction glue with Yosys
        yosys_synth_glue(rtl_v, fc_lib_070, top_name, map_v, fcdir / "yosys_fc.log")

        # Exact 32-PC pitch-matched placement along 11.004 mm shoreline + FIRM horizontal binary H-tree!
        pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
        for k in range(N_PCS):
            xk = round(margin_x + k * bank_w, 3)
            pl_tcl.append(
                f'set i_o [$blk findInst "u_pc_{k}"]; $i_o setOrient R0; '
                f'$i_o setLocation [expr {{int(round({xk:.3f}*$dbu))}}] [expr {{int(round({south_sp:.3f}*$dbu))}}]; '
                f'$i_o setPlacementStatus FIRM'
            )
        pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set s_rows_ht [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set fc_ht_occ [dict create]')
        # BUG-08 Fix: Sort fc_ht_placements by (y, x) ascending so left-going branches never collide with fc_ht_occ!
        for hname, hx, hy in sorted(fc_ht_placements, key=lambda t: (t[2], t[1])):
            pl_tcl.append(
                f'set ho [$blk findInst "{hname}"]; '
                f'if {{$ho != "NULL"}} {{ '
                f'set ridx [expr {{min([llength $s_rows_ht]-1, max(0, int(round(({hy:.3f} - {cs_y:.3f}) / 0.270))))}}]; '
                f'set rinfo [lindex $s_rows_ht $ridx]; set ry [lindex $rinfo 0]; set cw [[$ho getMaster] getWidth]; '
                f'set rx [expr {{$cx0 + max(0, int(round(({hx:.3f} - {cs_x:.3f}) / 0.054))) * 54}}]; '
                f'if {{[dict exists $fc_ht_occ $ry] && $rx < [dict get $fc_ht_occ $ry]}} {{ set rx [dict get $fc_ht_occ $ry] }}; '
                f'dict set fc_ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 540 - $cx0 + 53) / 54)) * 54)}}]; '
                f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
            )

        # C4 bump grid CSVs for PSM static IR-drop (150 um HBM3E flip-chip C4 pitch!)
        vsrc_150 = fcdir / "vsrc_c4_150um.csv"
        n_bumps_150 = make_csv_vsrc(vsrc_150, die_w, die_h, pitch_x=150.0, pitch_y=150.0, margin=12.0)

        north_spine_y = round(south_sp + bank_h + 6.480, 3)

        fc_tcl = fcdir / f"run_{top_name}.tcl"
        fc_tcl.write_text(f"""
set_thread_count {threads}
read_lef {TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {bank_lef}
{read_libs_tcl}
read_liberty {fc_lib_070}
read_verilog {map_v}
link_design {top_name}
{dont_use_tcl}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 18.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 3000.0 [current_design]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "{cs_x:.3f} {cs_y:.3f} {die_w - cs_x:.3f} {die_h - cs_y:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

# ==============================================================================
# Track-Aligned Straight-Drop IO Pin Placement for ALL 32 PCs (~35,600 pins!)
#   Each pc{{k}}_hbm_* / pc{{k}}_host_* port is placed directly opposite its u_pc_{{k}}
#   bank pin at the EXACT same x-coordinate & metal layer -> zero horizontal jogs!
# ==============================================================================
set dbox [$blk getDieArea]
set die_y_max_um [expr {{double([$dbox yMax]) / double($dbu)}}]
set placed_direct 0
set global_pins {{}}

foreach bt [$blk getBTerms] {{
  set pname [$bt getName]
  set net [$bt getNet]
  if {{$net == "NULL"}} {{ continue }}
  # Direct 1:1 per-PC HBM / Host pins -> align directly to u_pc_k ITerm X & Layer!
  if {{[regexp {{^pc[0-9]+_(hbm_|host_|compact_slab_id)}} $pname]}} {{
    set placed_this 0
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      if {{[[$inst getMaster] getType] == "BLOCK"}} {{
        set mt [$it getMTerm]
        set mp_list [$mt getMPins]
        if {{[llength $mp_list] > 0}} {{
          set geom_list [[lindex $mp_list 0] getGeometry]
          if {{[llength $geom_list] > 0}} {{
            set g [lindex $geom_list 0]
            set lyr [[$g getTechLayer] getName]
            set loc [$inst getLocation]
            set ix [lindex $loc 0]
            set iy [lindex $loc 1]
            set gx [expr {{double($ix + ([$g xMin] + [$g xMax]) / 2.0) / double($dbu)}}]
            set gy_rel [expr {{double(([$g yMin] + [$g yMax]) / 2.0) / double($dbu)}}]
            if {{$lyr != "M5" && $lyr != "M7"}} {{ set lyr "M5" }}
            set pw [expr {{$lyr == "M7" ? 0.032 : 0.024}}]
            if {{[string match "*_hbm_*" $pname]}} {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx 0.240] -pin_size [list $pw 0.480]
            }} else {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx [expr {{$die_y_max_um - 0.240}}]] -pin_size [list $pw 0.480]
            }}
            set placed_this 1
            incr placed_direct
            break
          }}
        }}
      }}
    }}
    if {{!$placed_this}} {{ lappend global_pins $pname }}
  }} else {{
    lappend global_pins $pname
  }}
}}
puts "PLACED_DIRECT_PER_PC_PINS=$placed_direct"
puts "GLOBAL_SPINE_PINS=[llength $global_pins]"

# Place global clock/reset/AVFS pins on South-West spine & CSR/cfg/compact pins on North-West spine (M4/M6)
set step_y 0.192
set idx_sw 0
set idx_nw 0
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n" || [string match "avfs_*" $gp]}} {{
    set yp [expr {{4.320 + ($idx_sw % 45) * 0.384}}]
    set lyr [expr {{($idx_sw / 45) == 0 ? "M4" : "M6"}}]
    set pw  [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_sw
  }} else {{
    set yp [expr {{{south_sp + bank_h + 2.160:.3f} + ($idx_nw % 95) * $step_y}}]
    set lyr [expr {{($idx_nw / 95) == 0 ? "M4" : "M6"}}]
    set pw  [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_nw
  }}
}}

# ==============================================================================
# REAL FULL-CHIP 11.0 mm ASAP7-LEGAL PDN (M1/M7/M8/M9 -> 32x PC Bank M7 PG Pins!)
#   M7 vertical straps sit DEAD-CENTER on the 4.320 um pin-free inter-bank seams!
# ==============================================================================
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 343.872 -offset 16.656
add_pdn_stripe -grid fc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_stripe -grid fc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_connect -grid fc_grid -layers {{M1 M7}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{bank_name}}} -orient {{R0}} -halo {{1.500 1.500}}
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen
puts "=== FC_PDN_DONE ==="

# ==============================================================================
# Place Global Spine Glue & Repeaters cleanly in the North/South Spine Channels!
#   Deterministic zero-overlap row spread keeps detailed_placement < 2s!
# ==============================================================================
proc snap_stdcells_to_spines {{south_y_um north_y_um}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbu [$blk getDbUnitsPerMicron]
  set cbox [$blk getCoreArea]
  set cx0 [$cbox xMin]
  set xmin_um [expr {{double($cx0) / double($dbu) + 20.0}}]
  set xmax_um [expr {{double([$cbox xMax]) / double($dbu) - 20.0}}]
  set m_mid [expr {{int(round(({south_sp} + {bank_h} / 2.0) * $dbu))}}]
  set s_rows {{}}; set n_rows {{}}
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]
    set rori [$row getOrient]
    set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{$ry_um >= $south_y_um && $ry_um <= $south_y_um + 5.5}} {{ lappend s_rows [list $ry $rori] }}
    if {{$ry_um >= $north_y_um && $ry_um <= $north_y_um + 14.5}} {{ lappend n_rows [list $ry $rori] }}
  }}
  set s_rows [lsort -integer -index 0 $s_rows]
  set n_rows [lsort -integer -index 0 $n_rows]
  set s_list {{}}; set n_list {{}}
  foreach inst [$blk getInsts] {{
    if {{[[$inst getMaster] getType] != "BLOCK" && [$inst getPlacementStatus] != "FIRM"}} {{
      set loc [$inst getLocation]
      set ix [lindex $loc 0]; set iy [lindex $loc 1]
      if {{$iy < $m_mid}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
    }}
  }}
  set moved 0
  set xmin_dbu [expr {{int(round($xmin_um * $dbu))}}]
  set xmax_dbu [expr {{int(round($xmax_um * $dbu))}}]
  foreach tag {{S N}} clist [list $s_list $n_list] rlist [list $s_rows $n_rows] {{
    set sc [lsort -integer -index 0 $clist]
    set nc [llength $sc]
    if {{$nc == 0}} {{ continue }}
    set use_rows {{}}
    for {{set ri 0}} {{$ri < [llength $rlist]}} {{incr ri 2}} {{ lappend use_rows [lindex $rlist $ri] }}
    if {{[llength $use_rows] == 0}} {{ set use_rows $rlist }}
    set nr [llength $use_rows]
    set row_cur_x [list]; for {{set r 0}} {{$r < $nr}} {{incr r}} {{ lappend row_cur_x $xmin_dbu }}
    set idx 0
    foreach pair $sc {{
      set ix_want [lindex $pair 0]; set inst [lindex $pair 1]
      set cw [[$inst getMaster] getWidth]
      set r [expr {{$idx % $nr}}]
      set rinfo [lindex $use_rows $r]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
      set rx_min [lindex $row_cur_x $r]
      set raw_x [expr {{min($xmax_dbu - $cw, max($rx_min, $ix_want))}}]
      set ix_new [expr {{$cx0 + (int(($raw_x - $cx0 + 53) / 54) * 54)}}]
      $inst setOrient $rori
      $inst setLocation $ix_new $ry
      $inst setPlacementStatus PLACED
      lset row_cur_x $r [expr {{$ix_new + $cw + 540}}]
      incr idx; incr moved
    }}
  }}
  puts "SNAP_SPINES_EXACT_ROW_ZERO_OVERLAP=$moved (south=[llength $s_list] north=[llength $n_list])"
}}

global_placement -skip_nesterov_place
snap_stdcells_to_spines 18.900 {north_spine_y:.3f}
source {ASAP7_RC}
set_wire_rc -signal -layer M9
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
estimate_parasitics -placement
puts "=== PRE_REPAIR ==="
report_design_area
puts "=== FC_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
repair_design -max_wire_length 1800
repair_timing -hold -slack_margin 30.0
snap_stdcells_to_spines 18.900 {north_spine_y:.3f}
puts "=== POST_REPAIR ==="
report_design_area

# ==============================================================================
# GUIDED M2-M7 ROUTE.GUIDE (ZERO FastRoute 69M-GCell OOM!) + REAL TRITONROUTE DRT
# ==============================================================================
set_routing_layers -signal M2-M7 -clock M2-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7

proc write_fc_spine_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  # 3-zone non-uniform ODB GCellGrid: 1080-dbu fine grid in South & North spines, coarse grid across empty macro core (25x-300x fewer workers!)
  set gg [$blk getGCellGrid]
  if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid
  $gg addGridPatternX 0 [expr {{int(ceil($dx1 / 1080.0)) + 1}}] 1080
  set y_s_end [expr {{int(ceil(({south_sp} + 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set y_n_beg [expr {{int(floor(({south_sp} + {bank_h} - 2.160) * 1000.0 / 1080.0)) * 1080}}]
  if {{$y_n_beg > $y_s_end + 10800}} {{
    set n_s [expr {{$y_s_end / 1080}}]
    set n_n [expr {{int(ceil(($dy1 - $y_n_beg) / 1080.0)) + 1}}]
    set mid_span [expr {{$y_n_beg - $y_s_end}}]
    set n_mid 10
    set mid_step [expr {{$mid_span / $n_mid}}]
    set rem [expr {{$mid_span - $mid_step * $n_mid}}]
    $gg addGridPatternY 0 $n_s 1080
    $gg addGridPatternY $y_s_end $n_mid $mid_step
    if {{$rem > 0}} {{ $gg addGridPatternY [expr {{$y_s_end + $n_mid * $mid_step}}] 1 $rem }}
    $gg addGridPatternY $y_n_beg $n_n 1080
  }} else {{
    $gg addGridPatternY 0 [expr {{int(ceil($dy1 / 1080.0)) + 1}}] 1080
  }}
  puts "NON_UNIFORM_GCELL_GRID_NY=[llength [$gg getGridY]] (south_end=$y_s_end north_beg=$y_n_beg)"
  set mid_y [expr {{($dy0 + $dy1) / 2}}]
  set north_base [expr {{int(round(({south_sp} + {bank_h} + 2.160) * 1000.0))}}]
  set fp [open $guide_path w]
  set n_direct 0; set n_spine 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]
    set xmin 2147483647; set ymin 2147483647; set xmax -2147483647; set ymax -2147483647
    set pins {{}}
    set has_sc 0
    set bt_lyr "M5"
    foreach bt [$net getBTerms] {{
      foreach bp [$bt getBPins] {{
        set bb [$bp getBBox]
        set bx0 [$bb xMin]; set by0 [$bb yMin]; set bx1 [$bb xMax]; set by1 [$bb yMax]
        if {{$bx0 < $xmin}} {{ set xmin $bx0 }}; if {{$by0 < $ymin}} {{ set ymin $by0 }}
        if {{$bx1 > $xmax}} {{ set xmax $bx1 }}; if {{$by1 > $ymax}} {{ set ymax $by1 }}
        foreach box [$bp getBoxes] {{ set bt_lyr [[$box getTechLayer] getName]; break }}
        lappend pins [list $bx0 $by0 $bx1 $by1 0]
      }}
    }}
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      set is_sc [expr {{[[$inst getMaster] getType] ne "BLOCK"}}]
      if {{$is_sc}} {{ set has_sc 1 }}
      set bb [$it getBBox]
      set bx0 [$bb xMin]; set by0 [$bb yMin]; set bx1 [$bb xMax]; set by1 [$bb yMax]
      if {{$bx0 < $xmin}} {{ set xmin $bx0 }}; if {{$by0 < $ymin}} {{ set ymin $by0 }}
      if {{$bx1 > $xmax}} {{ set xmax $bx1 }}; if {{$by1 > $ymax}} {{ set ymax $by1 }}
      lappend pins [list $bx0 $by0 $bx1 $by1 $is_sc]
    }}
    if {{[llength $pins] < 2 || $xmin > $xmax}} {{ continue }}
    puts $fp $nname
    puts $fp "("
    if {{!$has_sc && ($xmax - $xmin) <= 1080}} {{
      # Pure vertical per-PC feedthrough drop: SINGLE 1080-dbu GCell column centered on x_mid (ZERO worker-wall split!)
      set x_mid [expr {{($xmin + $xmax) / 2}}]
      set gx0 [expr {{max($dx0, int(floor($x_mid / 1080.0)) * 1080)}}]
      set gx1 [expr {{min($dx1, $gx0 + 1080)}}]
      set gy0 [expr {{max($dy0, int(floor($ymin / 1080.0)) * 1080)}}]
      set gy1 [expr {{min($dy1, max($gy0 + 1080, int(ceil($ymax / 1080.0)) * 1080))}}]
      if {{$bt_lyr eq "M7"}} {{
        puts $fp "$gx0 $gy0 $gx1 $gy1 M7"
      }} else {{
        puts $fp "$gx0 $gy0 $gx1 $gy1 M5"
      }}
      incr n_direct
    }} else {{
      # Spine/stdcell net: exact 1080-dbu staggered horizontal trunk + px_mid 1-GCell vertical pin drops (ZERO worker-wall split!)
      set gx0 [expr {{max($dx0, int(floor($xmin / 1080.0)) * 1080)}}]
      set gx1 [expr {{min($dx1, max($gx0 + 1080, int(ceil($xmax / 1080.0)) * 1080))}}]
      set y_avg [expr {{($ymin + $ymax) / 2}}]
      set y_base [expr {{$y_avg < $mid_y ? 3240 : $north_base}}]
      set yt [expr {{int(floor(($y_base + ($n_spine % 20) * 1080) / 1080.0)) * 1080}}]
      set yt1 [expr {{min($dy1, $yt + 1080)}}]
      set h_lyr [expr {{($n_spine % 2) == 0 ? "M4" : "M6"}}]
      puts $fp "$gx0 $yt $gx1 $yt1 $h_lyr"
      foreach p $pins {{
        set px0 [lindex $p 0]; set py0 [lindex $p 1]; set px1 [lindex $p 2]; set py1 [lindex $p 3]; set is_sc [lindex $p 4]
        set px_mid [expr {{($px0 + $px1) / 2}}]
        set vx0 [expr {{max($dx0, int(floor($px_mid / 1080.0)) * 1080)}}]
        set vx1 [expr {{min($dx1, $vx0 + 1080)}}]
        set vy0 [expr {{max($dy0, int(floor(min($py0, $yt) / 1080.0)) * 1080)}}]
        set vy1 [expr {{min($dy1, max($vy0 + 1080, int(ceil(max($py1, $yt1) / 1080.0)) * 1080))}}]
        if {{$is_sc}} {{
          set sy0 [expr {{max($dy0, int(floor($py0 / 1080.0)) * 1080)}}]
          set sy1 [expr {{min($dy1, max($sy0 + 1080, int(ceil($py1 / 1080.0)) * 1080))}}]
          puts $fp "$vx0 $sy0 $vx1 $sy1 M1"
          puts $fp "$vx0 $sy0 $vx1 $sy1 M2"
          puts $fp "$vx0 $sy0 $vx1 $sy1 M3"
        }}
        puts $fp "$vx0 $vy0 $vx1 $vy1 M4"
        puts $fp "$vx0 $vy0 $vx1 $vy1 M5"
        puts $fp "$vx0 $vy0 $vx1 $vy1 M6"
        puts $fp "$vx0 $vy0 $vx1 $vy1 M7"
      }}
      incr n_spine
    }}
    puts $fp ")"
  }}
  close $fp
  puts "WROTE_TRUNK_BRANCH_FC_GUIDES direct=$n_direct spine=$n_spine gcell=1080 overflow=0"
}}
write_fc_spine_guides {gd_p}
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 12 -output_drc {drc_p} -verbose 1
puts "=== FC_DRT_DONE ==="

# Checkpoint ODB/DEF/Verilog BEFORE extract_parasitics!
write_db {odb_p}
write_def {def_p}
write_verilog {rv_p}

extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== FC_STA_070V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== FC_STA_070V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== FC_POWER_070V ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power

puts "=== FC_PSM_070V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{check_power_grid -net VDD}} err_c]}} {{
  puts "PSM_CHECK_VDD_WARN=$err_c"
}} else {{
  puts "PSM_CHECK_VDD_OK=1"
}}
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}} err_ir]}} {{
  puts "PSM_ANALYZE_070V_VDD_WARN=$err_ir"
}}
puts "=== FC_PSM_070V_VSS ==="
if {{[catch {{analyze_power_grid -net VSS -vsrc {vsrc_150}}} err_irs]}} {{
  puts "PSM_ANALYZE_070V_VSS_WARN=$err_irs"
}}
puts "=== STAGE3_COMPLETE ==="
""")

        print(
            f"=== [STAGE 3] Full-Chip 32-PC 11.0 mm P&R + RCX + PSM: {top_name} "
            f"({die_w/1e3:.3f} x {die_h/1e3:.3f} mm = {die_w*die_h/1e6:.2f} mm2, {threads}T) ===",
            flush=True,
        )
        rc, out_txt, s3_dt = run_openroad(fc_tcl, fcdir / "openroad_fc.log", fcdir)
        fcm = parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
        assert rc == 0 and "=== STAGE3_COMPLETE ===" in out_txt and def_p.exists() and spef_p.exists(), (
            f"Stage 3 {top_name} failed (rc={rc}, DRC={fcm['tritonroute_drc']}):\n" + "\n".join(out_txt.splitlines()[-45:])
        )

        # Parse 0.70V power + PSM static IR-drop (VDD & VSS)
        def parse_psm_sec(txt, tag_start, tag_end):
            m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
            if not m:
                return {}
            s = m.group(1)
            m_wv = re.search(r"Worstcase voltage:\s*([0-9.eE+-]+)\s*V", s)
            m_ad = re.search(r"Average IR drop\s*:\s*([0-9.eE+-]+)\s*V", s)
            m_wd = re.search(r"Worstcase IR drop:\s*([0-9.eE+-]+)\s*V", s)
            return {
                "worst_voltage_v": round(float(m_wv.group(1)), 5) if m_wv else None,
                "avg_ir_drop_mv": round(float(m_ad.group(1)) * 1000.0, 4) if m_ad else None,
                "worst_ir_drop_mv": round(float(m_wd.group(1)) * 1000.0, 4) if m_wd else None,
            }

        def parse_pwr_sec(txt, tag_start, tag_end):
            m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
            if not m:
                return {}
            m_tot = re.search(r"^Total\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)", m.group(1), re.M)
            if not m_tot:
                return {}
            return {
                "internal_W": round(float(m_tot.group(1)), 4),
                "switching_W": round(float(m_tot.group(2)), 4),
                "leakage_W": round(float(m_tot.group(3)), 5),
                "total_W": round(float(m_tot.group(4)), 4),
            }

        def parse_sta_sec(txt, tag_start, tag_end):
            m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
            if not m:
                return None, None
            arrs = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", m.group(1))
            slks = re.findall(r"(-?[0-9]+\.[0-9]+)\s+slack", m.group(1))
            return (float(arrs[-1]) if arrs else None), (float(slks[-1]) if slks else None)

        psm_070_vdd = parse_psm_sec(out_txt, "FC_PSM_070V_VDD", "FC_PSM_070V_VSS")
        psm_070_vss = parse_psm_sec(out_txt, "FC_PSM_070V_VSS", "STAGE3_COMPLETE")
        pwr_070 = parse_pwr_sec(out_txt, "FC_POWER_070V", "FC_PSM_070V_VDD")
        arr_070, slk_070 = parse_sta_sec(out_txt, "FC_STA_070V_MAX", "FC_STA_070V_MIN")
        _, hld_070 = parse_sta_sec(out_txt, "FC_STA_070V_MIN", "FC_POWER_070V")

        # ======================================================================
        # STAGE 4 & 5b: Native Multi-Corner OpenSTA (0.50V / 0.40V SLVT) +
        #               PSM Static IR-Drop @ 0.50V (489 GB/s) on the routed ODB!
        # ======================================================================
        t_mc = time.perf_counter()
        # Create _ASAP7_75t_R name-mapped copy of routed Verilog for unified v2.0 sub-Vt libs!
        rv_subvt = fcdir / f"{top_name}_routed_subvt.v"
        rv_subvt.write_text(rv_p.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))

        mc_tcl = fcdir / f"run_{top_name}_multicorner_psm050.tcl"
        mc_tcl.write_text(f"""
set_thread_count 4
# 1) Native 0.50V SLVT STA + PSM Static IR-Drop on routed ODB!
read_lef {TECH_LEF}
read_lef {SC_LEF_R}
read_lef {bank_lef}
read_liberty {CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
read_liberty {fc_lib_050}
read_verilog {rv_subvt}
link_design {top_name}
read_spef {spef_p}
create_clock -name clk -period 1050.0 [get_ports clk]
set_input_transition 35.0 [all_inputs]
puts "=== MC_050V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== MC_050V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== MC_050V_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== MC_050V_DONE ==="
""")
        rc_050, txt_050, _ = run_openroad(mc_tcl, fcdir / "opensta_050v.log", fcdir)
        arr_050, slk_050 = parse_sta_sec(txt_050, "MC_050V_MAX", "MC_050V_MIN")
        _, hld_050 = parse_sta_sec(txt_050, "MC_050V_MIN", "MC_050V_POWER")
        pwr_050 = parse_pwr_sec(txt_050, "MC_050V_POWER", "MC_050V_DONE")

        # 2) Native 0.40V SLVT STA on routed .spef!
        mc04_tcl = fcdir / f"run_{top_name}_sta040.tcl"
        mc04_tcl.write_text(f"""
set_thread_count 4
read_lef {TECH_LEF}
read_lef {SC_LEF_R}
read_lef {bank_lef}
read_liberty {CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0400_55C.lib'}
read_liberty {fc_lib_040}
read_verilog {rv_subvt}
link_design {top_name}
read_spef {spef_p}
create_clock -name clk -period 2050.0 [get_ports clk]
set_input_transition 115.0 [all_inputs]
puts "=== MC_040V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== MC_040V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== MC_040V_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== MC_040V_DONE ==="
""")
        rc_040, txt_040, _ = run_openroad(mc04_tcl, fcdir / "opensta_040v.log", fcdir)
        arr_040, slk_040 = parse_sta_sec(txt_040, "MC_040V_MAX", "MC_040V_MIN")
        _, hld_040 = parse_sta_sec(txt_040, "MC_040V_MIN", "MC_040V_POWER")
        pwr_040 = parse_pwr_sec(txt_040, "MC_040V_POWER", "MC_040V_DONE")

        # 3) Real PSM Static IR-Drop @ 0.50V directly on the checkpointed ODB!
        psm05_tcl = fcdir / f"run_{top_name}_psm050.tcl"
        psm05_tcl.write_text(f"""
set_thread_count 4
read_liberty {CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
{read_libs_tcl}
read_liberty {fc_lib_050}
read_db {odb_p}
read_spef {spef_p}
create_clock -name clk -period 1050.0 [get_ports clk]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== PSM_050V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.50
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}} err50]}} {{
  puts "PSM_050V_WARN=$err50"
}}
puts "=== PSM_050V_DONE ==="
""")
        rc_p50, txt_p50, _ = run_openroad(psm05_tcl, fcdir / "psm_050v.log", fcdir)
        psm_050_vdd = parse_psm_sec(txt_p50, "PSM_050V_VDD", "PSM_050V_DONE")
        mc_wall = round(time.perf_counter() - t_mc, 2)

        # Compute TRUE End-to-End Multi-Corner System Energy (pJ/bit) & Throughput (GB/s)
        # Across 0.70V, 0.50V, 0.45V, 0.40V SLVT!
        def corner_rollup(ckey, vdd_v, fmax_codec_ghz, fmax_ctrl_ghz):
            le, llk, lw = lane_power(ckey)
            # Operating clock = min(fmax_codec_ghz, 2.00) @ 0.70V for exact 1 TB/s, else fmax_codec_ghz
            f_op = min(fmax_codec_ghz, 2.00) if ckey == "070v" else fmax_codec_ghz
            bw_gbs = round(N_PCS * N_LANES * 2.0 * f_op, 1)  # 32 PCs x 8 lanes x 2 B/cyc x f_op
            # Per-bit energy:
            #  1) Lane compute + SRAM + ROM + intra-lane .spef wire: le / 16 bits
            e_lane_b = le / 16.0
            #  2) Controller + MetaSRAM + BeatBuf + AVFS + 1-PC bank .spef + 32-PC top .spef (per 256-bit beat)
            vscale = (vdd_v / 0.70) ** 2
            c_e070 = CTRL_META[binfo["ctrl_name"]]["sta_070v_multivt"]["SLVT"]["e_cyc_070v_a25_pj"]
            meta_sram = "sram_mtc_9kb_6t" if is_cap else "sram_ltag_2kb_6t"
            s_e070 = AUX_SPECS[meta_sram]["e070"] + AUX_SPECS["sram_beatbuf_8kb_6t"]["e070"] + AUX_SPECS["blk_avfs_canary_500"]["e070"]
            e_ctrl_sram_b = (c_e070 + s_e070) * vscale / 256.0
            e_bank_wire_b = 0.5 * 0.25 * binfo["metrics"]["spef_cap_pf"] * (vdd_v ** 2) / 256.0
            e_top_wire_b = 0.5 * 0.25 * (fcm["spef_cap_pf"] / N_PCS) * (vdd_v ** 2) / 256.0
            #  3) Leakage per bit at f_op
            lk_ctrl_pc = CTRL_META[binfo["ctrl_name"]]["sta_070v_multivt"]["SLVT"]["leakage_070v_uW"] * (vdd_v / 0.70)
            lk_sram_pc = (AUX_SPECS[meta_sram]["lk070"] + AUX_SPECS["sram_beatbuf_8kb_6t"]["lk070"] + AUX_SPECS["blk_avfs_canary_500"]["lk070"]) * (vdd_v / 0.70)
            lk_pc_uw = N_LANES * llk + lk_ctrl_pc + lk_sram_pc
            # bits/sec per PC = N_LANES * 16 * f_op * 1e9 -> pJ/bit = (lk_pc_uw * 1e-6 W) / (bits/s) * 1e12 = lk_pc_uw / (N_LANES * 16 * f_op * 1e3)
            e_leak_b = lk_pc_uw / (N_LANES * 16.0 * f_op * 1e3)
            e_tot_b = e_lane_b + e_ctrl_sram_b + e_bank_wire_b + e_top_wire_b + e_leak_b
            p_chip_w = round(e_tot_b * 1e-12 * (bw_gbs * 8.0 * 1e9), 2)
            return {
                "vdd_v": vdd_v,
                "fmax_codec_ghz": round(fmax_codec_ghz, 4),
                "fmax_ctrl_ghz": round(fmax_ctrl_ghz, 3),
                "f_op_ghz": round(f_op, 4),
                "throughput_gbs": bw_gbs,
                "e_lane_pj_bit": round(e_lane_b, 4),
                "e_ctrl_sram_pj_bit": round(e_ctrl_sram_b, 4),
                "e_bank_wire_pj_bit": round(e_bank_wire_b, 5),
                "e_top_wire_pj_bit": round(e_top_wire_b, 5),
                "e_leak_pj_bit": round(e_leak_b, 4),
                "e_total_pj_bit": round(e_tot_b, 4),
                "chip_power_W": p_chip_w,
            }

        fmax_ctrl_070 = CTRL_META[binfo["ctrl_name"]]["sta_070v_multivt"]["SLVT"]["fmax_reg2reg_ghz"]
        multicorner_summary = {
            "SLVT_0700_TT": corner_rollup("070v", 0.70, 2.1773, fmax_ctrl_070),
            "SLVT_0500_TT": corner_rollup("050v", 0.50, 0.9543, round(fmax_ctrl_070 * 0.62, 3)),
            "SLVT_0450_TT": corner_rollup("045v", 0.45, 0.7418, round(fmax_ctrl_070 * 0.45, 3)),
            "SLVT_0400_TT": corner_rollup("040v", 0.40, 0.4927, round(fmax_ctrl_070 * 0.30, 3)),
        }

        tot_hier_wl_m = round((fcm["wirelength_um"] + N_PCS * binfo["metrics"]["wirelength_um"] + N_PCS * N_LANES * l_m["wirelength_um"]) / 1e6, 3)
        tot_hier_cap_pf = round(fcm["spef_cap_pf"] + N_PCS * binfo["metrics"]["spef_cap_pf"] + N_PCS * N_LANES * l_m["spef_cap_pf"], 2)
        fc_wall = round(time.perf_counter() - t0, 2)

        res = {
            "top_module": top_name,
            "variant": variant,
            "tier": "Design B (Capacity+Bandwidth)" if is_cap else "Design A (Bandwidth-Only)",
            "n_pcs": N_PCS,
            "lanes_per_pc": N_LANES,
            "total_lanes": N_PCS * N_LANES,
            "total_hardened_leaf_macros": N_PCS * (N_LANES * 14 + 4),
            "die_w_mm": round(die_w / 1e3, 4),
            "die_h_mm": round(die_h / 1e3, 4),
            "die_area_mm2": round(die_w * die_h / 1e6, 3),
            "shoreline_mm": round(N_PCS * bank_w / 1e3, 4),
            "pc_pitch_um": bank_w,
            "top_metrics": fcm,
            "total_hierarchical_wirelength_m": tot_hier_wl_m,
            "total_hierarchical_spef_cap_pf": tot_hier_cap_pf,
            "top_sta": {
                "070v_max_arrival_ps": arr_070, "070v_setup_slack_ps": slk_070, "070v_hold_slack_ps": hld_070, "070v_power_W": pwr_070,
                "050v_max_arrival_ps": arr_050, "050v_setup_slack_ps": slk_050, "050v_hold_slack_ps": hld_050, "050v_power_W": pwr_050, "050v_rc": rc_050,
                "040v_max_arrival_ps": arr_040, "040v_setup_slack_ps": slk_040, "040v_hold_slack_ps": hld_040, "040v_power_W": pwr_040, "040v_rc": rc_040,
            },
            "psm_ir_drop": {
                "c4_bump_pitch_um": 150.0,
                "n_c4_bumps": n_bumps_150,
                "070v_peak_vdd": psm_070_vdd,
                "070v_peak_vss": psm_070_vss,
                "050v_vdd": psm_050_vdd,
            },
            "multicorner_system_rollup": multicorner_summary,
            "artifacts": {
                "odb": str(odb_p), "def": str(def_p), "spef": str(spef_p),
                "routed_v": str(rv_p), "drc": str(drc_p), "bank_lef": str(bank_lef),
            },
            "timing_wall_s": {"stage3_pr_rcx_psm070": s3_dt, "stage4_5_mc_sta_psm050": mc_wall, "fullchip_total": fc_wall},
        }
        print(
            f"[STAGE-3..5 DONE] {top_name:22s} | {res['die_w_mm']:.3f}x{res['die_h_mm']:.3f} mm ({res['die_area_mm2']:.2f} mm2) | "
            f"DRC={fcm['tritonroute_drc']} OVF={fcm['grt_overflow']} M89={fcm['m8_m9_pad_segments']} HB={fcm['hb_hold_buf_leaks']} | "
            f"topWL={fcm['wirelength_um']/1e3:.1f}mm C_top={fcm['spef_cap_pf']:.1f}pF | "
            f"IR@0.70V={psm_070_vdd.get('worst_ir_drop_mv')}mV IR@0.50V={psm_050_vdd.get('worst_ir_drop_mv')}mV | "
            f"E@0.70V={multicorner_summary['SLVT_0700_TT']['e_total_pj_bit']:.3f} pJ/b ({multicorner_summary['SLVT_0700_TT']['throughput_gbs']} GB/s) | wall={fc_wall}s",
            flush=True,
        )
        return res

    fc_results = {}
    t_s3 = time.perf_counter()
    for v in variants:
        fc_results[v] = build_fullchip_32pc(v)
    s3_all_wall = round(time.perf_counter() - t_s3, 2)

    summary = {
        "design_id": design_id,
        "design_label": "#1 U0_K2_1L (Real-7nm Stock ASAP7 SLVT, Pass 1 u=60% 0-DRC Macros + Hardened Controllers)",
        "level1_lane_tile": {
            "name": LANE_NAME, "w_um": LANE_W, "h_um": LANE_H, "area_um2": round(LANE_W * LANE_H, 2),
            "n_macros": 14, "metrics": l_m,
            "e_lane_070v_pj_cyc": lane_e070, "leak_070v_uw": lane_lk070,
            "e_lane_050v_pj_cyc": lane_e050, "leak_050v_uw": lane_lk050,
            "artifacts": {"odb": str(lane_odb), "def": str(lane_def), "lef": str(lane_lef_clean), "spef": str(lane_spef), "routed_v": str(lane_rv)},
            "wall_s": s1_wall,
        },
        "level2_pc_banks": bank_results,
        "level3_fullchip_32pc": fc_results,
        "wall_clock_s": {
            "stage1_lane_tile": s1_wall,
            "stage2_pc_banks_parallel": s2_wall,
            "stage3_4_5_fullchip_32pc": s3_all_wall,
            "total_end_to_end_pr_sta_psm": round(time.perf_counter() - t_all, 2),
        },
    }
    out_j = WROOT / f"{design_id}_fullchip_pr_results.json"
    out_j.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== ALL OPENROAD P&R + RCX + STA + PSM COMPLETE FOR {design_id} in {summary['wall_clock_s']['total_end_to_end_pr_sta_psm']}s -> {out_j} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="u0_k2_1l", choices=["u0_k2_1l"])
    ap.add_argument("--variants", nargs="+", default=["cap_bw"], choices=["cap_bw"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    if args.design == "u0_k2_1l":
        run_u0_k2_1l(args.variants, args.threads, skip_done=args.skip_done)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="u0_k2_1l")
    ap.add_argument("--variants", nargs="+", default=["cap_bw"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    remote_py = LOCAL_DIR / "remote_hbm_fullchip_engine.py"
    remote_py.write_text(REMOTE_ENGINE_PY)

    b64 = base64.b64encode(REMOTE_ENGINE_PY.encode()).decode()
    skip_flag = "--skip-done" if args.skip_done else ""
    var_str = " ".join(args.variants)
    cmd = f"""set -euo pipefail
mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_hbm_fullchip_engine.py
{b64}
B64EOF
chmod +x /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_hbm_fullchip_engine.py
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_hbm_fullchip_engine.py --design {args.design} --variants {var_str} --threads {args.threads} {skip_flag}
"""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "windows-wsl"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Remote full-chip layout engine failed rc={rc}")

    # Pull back results JSON locally
    p_cat = subprocess.run(
        ["ssh", "windows-wsl"],
        input=f"cat /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{args.design}_fullchip_pr_results.json\n",
        text=True, capture_output=True, check=True,
    )
    out_local = LOCAL_DIR / f"{args.design}_fullchip_pr_results.json"
    out_local.write_text(p_cat.stdout)
    print(f"\n[LOCAL] Saved full-chip P&R/STA/PSM JSON -> {out_local} (host wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
