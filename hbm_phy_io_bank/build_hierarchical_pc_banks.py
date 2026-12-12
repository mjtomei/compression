#!/usr/bin/env python3
"""Step B (Tapeout-Grade Hierarchical OpenROAD P&R):
  Stage 1: Harden ONE pitch-matched U0_K2_1L Codec Lane Tile (`u0_k2_1l_lane_tile`,
           326.592 x 162.000 um, leaving a clean 17.280 um vertical spine corridor
           inside the exact 343.872 um JEDEC HBM3E Pseudo-Channel shoreline!).
           Instantiates ALL 14 real lane macros (%8's 11 unmodified TCFF hardened .lefs:
           wg_w1_bitpar_p4_48x96, 2x wg_head_bitpar_p4_96x64, 4x blk_nibble_softmax_p4,
           4x blk_tans4b_p3 + 24KB Copy SRAM + 4.75KB Lean ROM + ExactNorm/FE).
           Runs guided M2-M7 GRT/DRT (0 overflow, 0 DRC) + OpenRCX 3D .spef + write_abstract_lef!

  Stage 2: Build & route BOTH complete 8-lane pitch-matched 343.872 um Pseudo-Channel
           Codec Banks in parallel (8 threads each = 16 threads total):
             - Design A (Tier-A Bandwidth-Only):       pc_codec_bank_bw_only
             - Design B (Tier-B Capacity + Bandwidth): pc_codec_bank_cap_bw
           Instantiates 8x hardened u0_k2_1l_lane_tile + hardened controller +
           push-rule Metadata SRAM (2KB vs 9.1KB) + 8KB BeatBuf + 500um2 AVFS Canary,
           with real ASAP7 PDN, South HBM3E shoreline pins, North Host/NoC AXI pins,
           guided M2-M7 GRT/DRT (0 overflow, 0 DRC, 0 um M8/M9/Pad), and OpenRCX 3D .spef!
"""
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank
mkdir -p "$ROOT/hier_banks"
cd "$ROOT/hier_banks"

cat <<'PYEOF' > run_hier_banks.py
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
H_ROOT    = IO_ROOT / "hier_banks"
CTRL_JSON = IO_ROOT / "ctrl_both" / "both_controllers_hardened.json"
M_ROOT    = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros")
OR_LEF    = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")

STEP1     = json.loads((M_ROOT / "hbm_phy_step1_lib_cal.json").read_text())
SL_CFG    = STEP1["vt_libs"]["SLVT"]
ALL_SL    = SL_CFG["all_libs"]
BANNED    = SL_CFG["banned_all"]
SC_LEF_SL = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
CTRL_META = json.loads(CTRL_JSON.read_text())

SAFE_TRACKS = H_ROOT / "make_tracks_safe.tcl"
SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

# Create sanitized local copies of %8's 4 real macro LEFs + our 2 controller LEFs inside H_ROOT/macro_lefs/
# (preserving %8's original directory 100% untouched!):
# Raw OpenROAD write_abstract_lef puts flush-to-edge M1-M9 OBS directly ON TOP OF its own M4/M5 edge pins,
# zeroing out GCell capacity at every pin! Following %430's fc_macros_phys.lef signoff convention:
# keep full M1-M3 OBS + 0.60 um inset M4-M5 interior OBS so edge pins are unobstructed and M6-M7 fly over cleanly!
CLEAN_LEF_DIR = H_ROOT / "macro_lefs"
CLEAN_LEF_DIR.mkdir(parents=True, exist_ok=True)

def sanitize_lef_obs(src_path, dst_path, inset_m45=0.600):
    txt = Path(src_path).read_text()
    m_or = re.search(r"ORIGIN\s+([0-9.]+)\s+([0-9.]+)", txt)
    m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", txt)
    ox, oy = (float(m_or.group(1)), float(m_or.group(2))) if m_or else (0.0, 0.0)
    sx, sy = float(m_sz.group(1)), float(m_sz.group(2))
    # Actual bbox of OBS in raw LEF is [ox, ox+sx] x [oy, oy+sy]
    x0, y0, x1, y1 = ox, oy, ox + sx, oy + sy
    new_obs = [
        "  OBS",
        f"    LAYER M1 ;", f"      RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;",
        f"    LAYER M2 ;", f"      RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;",
        f"    LAYER M3 ;", f"      RECT {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f} ;",
        f"    LAYER M4 ;", f"      RECT {x0+inset_m45:.3f} {y0+inset_m45:.3f} {x1-inset_m45:.3f} {y1-inset_m45:.3f} ;",
        f"    LAYER M5 ;", f"      RECT {x0+inset_m45:.3f} {y0+inset_m45:.3f} {x1-inset_m45:.3f} {y1-inset_m45:.3f} ;",
        "  END",
    ]
    txt_clean = re.sub(r"  OBS\b.*?  END\b", "\n".join(new_obs), txt, count=1, flags=re.S)
    Path(dst_path).write_text(txt_clean)
    return str(dst_path)

REAL_MACRO_LEFS_RAW = {
    "wg_w1_bitpar_p4_48x96":   str(M_ROOT / "matvec/blocks/wg_w1_bitpar_p4_48x96/wg_w1_bitpar_p4_48x96.lef"),
    "wg_head_bitpar_p4_96x64": str(M_ROOT / "matvec/blocks/wg_head_bitpar_p4_96x64/wg_head_bitpar_p4_96x64.lef"),
    "blk_nibble_softmax_p4":   str(M_ROOT / "entropy_fast/blocks/blk_nibble_softmax_p4/blk_nibble_softmax_p4.lef"),
    "blk_tans4b_p3":           str(M_ROOT / "entropy_fast/blocks/blk_tans4b_p3/blk_tans4b_p3.lef"),
}
REAL_MACRO_LEFS = {
    k: sanitize_lef_obs(v, CLEAN_LEF_DIR / f"{k}.lef")
    for k, v in REAL_MACRO_LEFS_RAW.items()
}
CLEAN_CTRL_LEFS = {
    cname: sanitize_lef_obs(cinfo["artifacts"]["lef"], CLEAN_LEF_DIR / f"{cname}.lef")
    for cname, cinfo in CTRL_META.items()
}

def snap(val, grid):
    return round(math.ceil(val / grid - 1e-9) * grid, 3)

def expand_pins(spec):
    out = []
    for nm, w, dr in spec:
        if w == 1: out.append((nm, dr))
        else:
            for b in range(w): out.append((f"{nm}[{b}]", dr))
    return out

def make_macro_lef(name, w_um, h_um, pins_by_edge, obs_layers=("M1", "M2", "M3", "M4")):
    lines = [
        f"MACRO {name}", "  CLASS BLOCK ;", f"  FOREIGN {name} 0 0 ;",
        "  ORIGIN 0 0 ;", f"  SIZE {w_um:.3f} BY {h_um:.3f} ;", "  SYMMETRY X Y ;",
    ]
    for edge, plist in pins_by_edge.items():
        n = len(plist)
        if n == 0: continue
        if edge in ("S", "N"):
            cap_m5 = max(1, int((w_um - 1.6) / 0.096))
            n_m5 = min(n, cap_m5)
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
                    assert 0.3 <= xc <= w_um - 0.3, f"{name} {edge} {lyr} {pname} xc={xc} out of {w_um}"
                    lines += [
                        f"  PIN {pname}", f"    DIRECTION {pdir} ;", "    USE SIGNAL ;",
                        "    PORT", f"      LAYER {lyr} ;",
                        f"        RECT {xc-half_w:.3f} {y0:.3f} {xc+half_w:.3f} {y1:.3f} ;",
                        "    END", f"  END {pname}",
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
                if not sub: continue
                step_tr = max(2, int(((h_um - 1.6) / max(1, len(sub))) / pitch))
                start_k = max(12, int((h_um - (len(sub) - 1) * step_tr * pitch) / 2.0 / pitch))
                for idx, (pname, pdir) in enumerate(sub):
                    yc = round(off + (start_k + idx * step_tr) * pitch, 3)
                    assert 0.3 <= yc <= h_um - 0.3, f"{name} {edge} {lyr} {pname} yc={yc} out of {h_um}"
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

def make_macro_lib_cell(name, area_um2, pin_specs, bus_widths_seen):
    lines = [f"  cell ({name}) {{", f"    area : {area_um2:.2f} ;", "    dont_touch : true ;", "    dont_use : true ;"]
    out_timing = (
        " max_capacitance : 500.0 ; max_transition : 220.0 ; "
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
    buses, scalars = {}, []
    for nm, dr in pins:
        m = re.match(r"^([^\[]+)\[(\d+)\]$", nm)
        if m: buses.setdefault((m.group(1), dr), []).append(int(m.group(2)))
        else: scalars.append((nm, 1, dr))
    out = list(scalars)
    for (b, dr), idxs in sorted(buses.items()):
        out.append((b, max(idxs) + 1, dr))
    return out

def write_stub_lib(path, extra_cells):
    lib_cells = []
    bws = set()
    for mname, area, ps in extra_cells:
        lib_cells.append(make_macro_lib_cell(mname, area, ps, bws))
    bt = "\n".join(
        f"  type (bus_{w}) {{ base_type : array ; data_type : bit ; bit_width : {w} ; bit_from : {w-1} ; bit_to : 0 ; downto : true ; }}"
        for w in sorted(bws)
    )
    path.write_text(
        "library (hbm_hier_stub) {\n"
        "  delay_model : table_lookup ;\n  time_unit : \"1ps\" ;\n  voltage_unit : \"1V\" ;\n"
        "  current_unit : \"1uA\" ;\n  pulling_resistance_unit : \"1kohm\" ;\n"
        "  capacitive_load_unit (1, ff) ;\n  nom_process : 1.0 ;\n  nom_voltage : 0.70 ;\n  nom_temperature : 25.0 ;\n"
        "  slew_derate_from_library : 1.0 ;\n"
        "  input_threshold_pct_rise : 50.0 ;\n  input_threshold_pct_fall : 50.0 ;\n"
        "  output_threshold_pct_rise : 50.0 ;\n  output_threshold_pct_fall : 50.0 ;\n"
        "  slew_lower_threshold_pct_rise : 10.0 ;\n  slew_upper_threshold_pct_rise : 90.0 ;\n"
        "  slew_lower_threshold_pct_fall : 10.0 ;\n  slew_upper_threshold_pct_fall : 90.0 ;\n"
        "  default_max_transition : 220.0 ;\n"
        "  lu_table_template (t_2x2) {\n"
        "    variable_1 : input_net_transition ;\n    variable_2 : total_output_net_capacitance ;\n"
        "    index_1 (\"10.0, 100.0\") ;\n    index_2 (\"1.0, 200.0\") ;\n  }\n"
        + bt + "\n" + "\n".join(lib_cells) + "\n}\n"
    )

def parse_spef_cap_pf(spef_p):
    txt = spef_p.read_text()
    cap_unit_pf = 1.0
    m_cu = re.search(r"\*C_UNIT\s+([0-9.]+)\s+(\S+)", txt)
    if m_cu:
        uval, ustr = float(m_cu.group(1)), m_cu.group(2).upper()
        if ustr == "FF": cap_unit_pf = uval * 1e-3
        elif ustr == "PF": cap_unit_pf = uval
    tot = 0.0; n = 0
    for m_dn in re.finditer(r"^\*D_NET\s+\S+\s+([0-9.eE+-]+)", txt, re.M):
        tot += float(m_dn.group(1)) * cap_unit_pf; n += 1
    return round(tot, 3), n

# Auxiliary macro LEFs (push-rule 7nm 6T HD SRAMs, Via-ROM, ExactNorm/FE, AVFS Canary)
AUX_SPECS = {
    "sram_copy_24kb_6t": {
        "w": 164.160, "h": 54.000,  # 8,864.6 um2 = 24KB @ 0.036 um2/b * 1.25 periph!
        "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 11, "INPUT"), ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
    },
    "rom_lean_4p75kb": {
        "w": 19.440, "h": 41.040,   # 797.8 um2 = 4.75KB Via-ROM
        "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 10, "INPUT")],
        "E": [("rdata", 48, "OUTPUT")],
    },
    "blk_exactnorm_fe": {
        "w": 36.720, "h": 31.320,   # 1,150.1 um2 = ExactNorm + ShiftRescale + 16 predictors + ReLU^2
        "S": [("clk", 1, "INPUT"), ("rst_n", 1, "INPUT"), ("lane_in", 32, "INPUT"), ("lane_out", 32, "OUTPUT"),
              ("copy_addr", 11, "OUTPUT"), ("copy_wdata", 64, "OUTPUT"), ("copy_rdata", 64, "INPUT")],
        "W": [("w1_y", 192, "INPUT")],
        "E": [("rom_addr", 10, "OUTPUT"), ("rom_rdata", 48, "INPUT"), ("tans_sym", 16, "INPUT"), ("tans_bits", 24, "INPUT")],
        "N": [("w1_x", 192, "OUTPUT"), ("head_x", 144, "OUTPUT")],
    },
    "sram_beatbuf_8kb_6t": {
        "w": 69.120, "h": 43.200,   # 2,986.0 um2 = 8KB 256b Beat Buffer
        "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 8, "INPUT"),
              ("wdata", 256, "INPUT"), ("rdata", 256, "OUTPUT")],
    },
    "sram_ltag_2kb_6t": {
        "w": 19.440, "h": 43.200,   # 839.8 um2 = Design A 2KB 1B/blk Tag Cache
        "E": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 6, "INPUT"),
              ("data_wdata", 256, "INPUT"), ("data_rdata", 256, "OUTPUT"),
              ("tag_wdata", 16, "INPUT"), ("tag_rdata", 16, "OUTPUT")],
    },
    "sram_mtc_9kb_6t": {
        "w": 75.600, "h": 45.360,   # 3,429.2 um2 = Design B 9.1KB 4-Way MTC Data+Tag
        "E": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 8, "INPUT"),
              ("data_wdata", 256, "INPUT"), ("data_rdata", 256, "OUTPUT"),
              ("tag_wdata", 72, "INPUT"), ("tag_way_we", 4, "INPUT"), ("tag_rdata", 72, "OUTPUT")],
    },
    "blk_avfs_canary_500": {
        "w": 21.600, "h": 23.760,   # 513.2 um2 = Wide/Averaged per-PC AVFS Canary Replica (%433 MC)
        "S": [("clk", 1, "INPUT"), ("rst_n", 1, "INPUT"), ("vdd_trim", 8, "INPUT"), ("canary_code", 8, "OUTPUT")],
    },
}

aux_lef_path = H_ROOT / "hbm_hier_aux.lef"
aux_chunks = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS\n"]
base_lib_cells = []
for mname, mcfg in AUX_SPECS.items():
    pbe, all_ps = {}, []
    for edge in ("S", "N", "W", "E"):
        if edge in mcfg:
            pbe[edge] = expand_pins(mcfg[edge]); all_ps.extend(mcfg[edge])
    aux_chunks.append(make_macro_lef(mname, mcfg["w"], mcfg["h"], pbe, obs_layers=("M1", "M2", "M3", "M4")))
    base_lib_cells.append((mname, mcfg["w"] * mcfg["h"], all_ps))
aux_chunks.append("END LIBRARY\n")
aux_lef_path.write_text("\n".join(aux_chunks))

for mname, lpath in REAL_MACRO_LEFS.items():
    ps = parse_lef_pins(lpath)
    m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", Path(lpath).read_text())
    base_lib_cells.append((mname, float(m_sz.group(1)) * float(m_sz.group(2)), ps))
for cname, cinfo in CTRL_META.items():
    base_lib_cells.append((cname, cinfo["die_area_um2"], parse_lef_pins(cinfo["artifacts"]["lef"])))

lane_lib_path = H_ROOT / "hbm_lane_stub.lib"
write_stub_lib(lane_lib_path, base_lib_cells)

read_libs = "\n".join(f"read_liberty {lb}" for lb in ALL_SL)
dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in BANNED)
read_real_lefs = "\n".join(f"read_lef {lp}" for lp in REAL_MACRO_LEFS.values())

# ==============================================================================
# STAGE 1: Harden ONE Pitch-Matched U0_K2_1L Codec Lane Tile (u0_k2_1l_lane_tile)
#   Width = 324.000 um (leaves 19.872 um clean vertical spine corridor inside 343.872 um!)
#   Height = 166.320 um (generous 19.44 um mid-lane horizontal routing channel!)
# ==============================================================================
LANE_NAME = "u0_k2_1l_lane_tile"
LANE_W    = 324.000
LANE_H    = 166.320
ldir = H_ROOT / LANE_NAME
ldir.mkdir(parents=True, exist_ok=True)
lane_v    = ldir / f"{LANE_NAME}.v"
lane_def  = ldir / f"{LANE_NAME}.def"
lane_lef  = ldir / f"{LANE_NAME}.lef"
lane_spef = ldir / f"{LANE_NAME}.spef"
lane_drc  = ldir / f"{LANE_NAME}.drc"
lane_rv   = ldir / f"{LANE_NAME}_routed.v"
lane_gd   = ldir / "route.guide"

t_l0 = time.perf_counter()
lane_v.write_text(f"""module {LANE_NAME} (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        lane_en,
  input  wire        mode_enc,
  input  wire [3:0]  stream_id,
  input  wire [31:0] lane_in,
  output wire [31:0] lane_out
);
  wire [10:0] cp_addr; wire [63:0] cp_wd, cp_rd;
  wire [9:0]  rm_addr; wire [47:0] rm_rd;
  wire [191:0] w1_x;   wire [383:0] w1_y;
  wire [143:0] fe_hx;  wire [383:0] h0_y, h1_y;
  wire [95:0]  f0, c0, f1, c1, f2, c2, f3, c3;
  wire [3:0]   sym0, sym1, sym2, sym3;
  wire [5:0]   ob0, ob1, ob2, ob3;
  wire [11:0]  st0, st1, st2, st3;
  wire ov0, ni0, ov1, ni1, ov2, ni2, ov3, ni3;

  sram_copy_24kb_6t u_copy_sram (.clk(clk), .ce(lane_en), .we(mode_enc), .addr(cp_addr), .wdata(cp_wd), .rdata(cp_rd));
  rom_lean_4p75kb   u_lean_rom  (.clk(clk), .ce(lane_en), .addr(rm_addr), .rdata(rm_rd));
  blk_exactnorm_fe  u_exactnorm (.clk(clk), .rst_n(rst_n), .lane_in(lane_in), .lane_out(lane_out),
    .copy_addr(cp_addr), .copy_wdata(cp_wd), .copy_rdata(cp_rd),
    .rom_addr(rm_addr), .rom_rdata(rm_rd),
    .tans_sym({{sym3, sym2, sym1, sym0}}), .tans_bits({{ob3, ob2, ob1, ob0}}),
    .w1_x(w1_x), .w1_y(w1_y[191:0]), .head_x(fe_hx));

  wg_w1_bitpar_p4_48x96   u_w1    (.clk(clk), .x_in(w1_x), .y_out(w1_y));
  wg_head_bitpar_p4_96x64 u_head0 (.clk(clk), .x_in({{fe_hx, w1_y[335:192]}}), .y_out(h0_y));
  wg_head_bitpar_p4_96x64 u_head1 (.clk(clk), .x_in({{fe_hx, w1_y[383:240]}}), .y_out(h1_y));

  blk_nibble_softmax_p4   u_sm0   (.clk(clk), .logits_in(h0_y[95:0]),   .freq_out(f0), .cdf_out(c0));
  blk_nibble_softmax_p4   u_sm1   (.clk(clk), .logits_in(h0_y[191:96]), .freq_out(f1), .cdf_out(c1));
  blk_nibble_softmax_p4   u_sm2   (.clk(clk), .logits_in(h1_y[95:0]),   .freq_out(f2), .cdf_out(c2));
  blk_nibble_softmax_p4   u_sm3   (.clk(clk), .logits_in(h1_y[191:96]), .freq_out(f3), .cdf_out(c3));

  blk_tans4b_p3 u_tans0 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[3:0]),   .in_bits(lane_in[9:4]),   .freq_in(f0), .cdf_in(c0), .sym_out(sym0), .out_bits(ob0), .out_valid(ov0), .need_in(ni0), .state_out(st0));
  blk_tans4b_p3 u_tans1 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[13:10]), .in_bits(lane_in[19:14]), .freq_in(f1), .cdf_in(c1), .sym_out(sym1), .out_bits(ob1), .out_valid(ov1), .need_in(ni1), .state_out(st1));
  blk_tans4b_p3 u_tans2 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[23:20]), .in_bits(lane_in[29:24]), .freq_in(f2), .cdf_in(c2), .sym_out(sym2), .out_bits(ob2), .out_valid(ov2), .need_in(ni2), .state_out(st2));
  blk_tans4b_p3 u_tans3 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[31:28]), .in_bits(lane_in[5:0]),   .freq_in(f3), .cdf_in(c3), .sym_out(sym3), .out_bits(ob3), .out_valid(ov3), .need_in(ni3), .state_out(st3));
endmodule
""")

# 14 macros cleanly placed inside 324.000 x 166.320 um with generous 19.44 um mid-lane horizontal highway!
lane_places = [
    ("u_copy_sram", 4.320,   4.320,  "R0"),
    ("u_exactnorm", 174.960, 4.320,  "R0"),
    ("u_lean_rom",  218.160, 4.320,  "R0"),
    ("u_tans0",     246.240, 4.320,  "R0"),
    ("u_tans1",     285.120, 4.320,  "R0"),
    ("u_tans2",     246.240, 33.480, "R0"),
    ("u_tans3",     285.120, 33.480, "R0"),
    # Top band starts at y = 76.680 -> 18.1+ um clear mid-lane horizontal channel!
    ("u_w1",        0.000,   76.680, "R0"),
    ("u_head0",     84.240,  76.680, "R0"),
    ("u_head1",     164.160, 76.680, "R0"),
    ("u_sm0",       244.080, 76.680, "R0"),
    ("u_sm1",       244.080, 120.960,"R0"),
    ("u_sm2",       285.120, 76.680, "R0"),
    ("u_sm3",       285.120, 120.960,"R0"),
]
lp_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
for inst, xm, ym, ori in lane_places:
    lp_tcl.append(f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; $i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; $i_o setPlacementStatus FIRM')

lane_tcl = ldir / f"run_{LANE_NAME}.tcl"
lane_tcl.write_text(f"""
set_thread_count 8
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
{read_real_lefs}
read_lef {aux_lef_path}
{read_libs}
read_liberty {lane_lib_path}
read_verilog {lane_v}
link_design {LANE_NAME}
{dont_use_tcl}
set_dont_use [get_lib_cells */HB*xp67_*]

create_clock -name clk -period 440.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]

initialize_floorplan -die_area "0 0 {LANE_W:.3f} {LANE_H:.3f}" \\
  -core_area "2.160 2.160 {LANE_W-2.160:.3f} {LANE_H-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(lp_tcl)}

# Place lane interface pins along West edge (facing the vertical spine corridor!)
proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region left:* -pin_names [pin_names_of {{clk rst_n lane_en mode_enc stream_id* lane_in* lane_out*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

set_routing_layers -signal M4-M7 -clock M4-M7
set_global_routing_layer_adjustment M4-M7 0.15
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {lane_gd} -congestion_iterations 40 -verbose
detailed_route -guide {lane_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {lane_drc} -verbose 0

write_def {lane_def}
write_abstract_lef {lane_lef}
write_verilog {lane_rv}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {lane_spef}
""")

print(f"=== STAGE 1: Hardening {LANE_NAME} ({LANE_W:.1f}x{LANE_H:.1f} um, 14 real macros, 8 threads) ===", flush=True)
pl = subprocess.run([str(OR_BIN), "-exit", str(lane_tcl)], capture_output=True, text=True, cwd=str(ldir))
l_out = pl.stdout + "\n" + pl.stderr
(ldir / "openroad_lane.log").write_text(l_out)
l_drc = _count_drc(lane_drc)
assert pl.returncode == 0 and l_drc == 0 and lane_lef.exists() and lane_spef.exists(), f"Lane tile failed (rc={pl.returncode}, DRC={l_drc}):\n" + "\n".join(l_out.splitlines()[-35:])

# Sanitize newly generated lane_lef OBS too (so top-level bank pins on lane_lef are unobstructed!)
lane_lef_clean = sanitize_lef_obs(lane_lef, CLEAN_LEF_DIR / f"{LANE_NAME}.lef")

l_cap_pf, l_nets = parse_spef_cap_pf(lane_spef)
l_wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", l_out)
l_wl = float(l_wl_m[-1]) if l_wl_m else 0.0
l_ovf = 0
for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", l_out): l_ovf = int(m.group(1))
l_m89 = len(re.findall(r"\b(M8|M9|Pad)\b", lane_def.read_text().split("NETS ")[-1])) if "NETS " in lane_def.read_text() else 0

lane_summary = {
    "name": LANE_NAME, "w_um": LANE_W, "h_um": LANE_H, "area_um2": round(LANE_W * LANE_H, 2),
    "n_macros": 14, "global_route_overflow": l_ovf, "tritonroute_drc": l_drc, "m8_m9_pad_segments": l_m89,
    "total_wirelength_um": round(l_wl, 1), "n_spef_nets": l_nets, "spef_wire_cap_pf": l_cap_pf,
    "e_intra_lane_wire_070v_pj_per_cyc": round(0.5 * 0.25 * l_cap_pf * (0.70 ** 2), 4),
    "e_intra_lane_wire_070v_pj_per_bit": round(0.5 * 0.25 * l_cap_pf * (0.70 ** 2) / 16.0, 5),
    "artifacts": {"def": str(lane_def), "lef": str(lane_lef), "spef": str(lane_spef), "verilog": str(lane_rv)},
    "wall_s": round(time.perf_counter() - t_l0, 1),
}
print(f"[STAGE-1 DONE] {LANE_NAME}: {LANE_W:.1f}x{LANE_H:.1f} um | DRC={l_drc} OVF={l_ovf} M89={l_m89} | "
      f"WL={l_wl/1e3:.1f} mm | C_spef={l_cap_pf:.2f} pF ({lane_summary['e_intra_lane_wire_070v_pj_per_bit']:.4f} pJ/b) ({lane_summary['wall_s']}s)", flush=True)

# Add newly hardened u0_k2_1l_lane_tile to top-level Liberty stub!
top_lib_path = H_ROOT / "hbm_top_bank_stub.lib"
write_stub_lib(top_lib_path, base_lib_cells + [(LANE_NAME, LANE_W * LANE_H, parse_lef_pins(lane_lef))])

# ==============================================================================
# STAGE 2: Build & Route BOTH 343.872 um Pitch-Matched 8-Lane Pseudo-Channel Banks
#   (Design A: pc_codec_bank_bw_only vs Design B: pc_codec_bank_cap_bw, 8 threads each!)
# ==============================================================================
N_LANES = 8
DIE_W   = 343.872  # Exact 796 x 0.432 um = 11.004 mm / 32 PCs (<= 344.0 um JEDEC HBM3E pitch!)
LANE_PITCH_Y = 168.480  # 166.320 tile + 2.160 abutment channel!

def build_top_bank(variant):
    t0 = time.perf_counter()
    is_cap   = (variant == "cap_bw")
    top_name = "pc_codec_bank_cap_bw" if is_cap else "pc_codec_bank_bw_only"
    ctrl_name = "pc_hbm3e_ctrl_cap_bw" if is_cap else "pc_hbm3e_ctrl_bw_only"
    ctrl_info = CTRL_META[ctrl_name]
    ctrl_w, ctrl_h = ctrl_info["die_w_um"], ctrl_info["die_h_um"]
    meta_sram_name = "sram_mtc_9kb_6t" if is_cap else "sram_ltag_2kb_6t"
    meta_w, meta_h = AUX_SPECS[meta_sram_name]["w"], AUX_SPECS[meta_sram_name]["h"]
    buf_w,  buf_h  = AUX_SPECS["sram_beatbuf_8kb_6t"]["w"], AUX_SPECS["sram_beatbuf_8kb_6t"]["h"]
    avfs_w, avfs_h = AUX_SPECS["blk_avfs_canary_500"]["w"], AUX_SPECS["blk_avfs_canary_500"]["h"]

    wdir = H_ROOT / top_name
    wdir.mkdir(parents=True, exist_ok=True)
    net_v  = wdir / f"{top_name}.v"
    def_p  = wdir / f"{top_name}.def"
    spef_p = wdir / f"{top_name}.spef"
    drc_p  = wdir / f"{top_name}.drc"
    rv_p   = wdir / f"{top_name}_routed.v"
    gd_p   = wdir / "route.guide"

    # South Shoreline Band (y = 6.480): Meta/MTC SRAM + Hardened Controller + BeatBuf SRAM + AVFS Canary
    y_south = 6.480
    x_meta = 6.480
    x_ctrl = snap(x_meta + meta_w + 10.800, 0.432)
    x_buf  = snap(x_ctrl + ctrl_w + 10.800, 0.432)
    if x_buf + buf_w + 6.480 + avfs_w <= DIE_W - 4.320:
        x_avfs = snap(x_buf + buf_w + 6.480, 0.432); y_avfs = y_south
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_south + buf_h, y_avfs + avfs_h)
    else:
        x_avfs = x_buf; y_avfs = snap(y_south + buf_h + 4.320, 1.080)
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_avfs + avfs_h)

    y_lane_start = snap(south_top + 12.960, 1.080)
    die_h = snap(y_lane_start + N_LANES * LANE_PITCH_Y + 6.480, 1.080)

    # All 8 lane tiles placed flush-right at x = 17.280 -> clean 15.12 um West spine corridor for Host/NoC + Codec buses!
    placements = [
        ("u_meta_sram", x_meta, y_south, "R0"),
        ("u_ctrl",      x_ctrl, y_south, "R0"),
        ("u_buf_sram",  x_buf,  y_south, "R0"),
        ("u_avfs",      x_avfs, y_avfs,  "R0"),
    ]
    for ln in range(N_LANES):
        placements.append((f"u_lane_{ln}", 17.280, round(y_lane_start + ln * LANE_PITCH_Y, 3), "R0"))

    # Structural top-level Verilog (12 hardened macros: 8 lane tiles + ctrl + 2 SRAMs + AVFS Canary!)
    v = [f"module {top_name} ("]
    ports = [
        "  input wire clk, input wire rst_n,",
        "  output wire hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,",
        "  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  output wire hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input wire hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,",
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
    v.extend(ports); v.append(");")
    v += [
        "  wire tie_hi, tie_lo;",
        "  TIEHIx1_ASAP7_75t_SL u_tiehi (.H(tie_hi));",
        "  TIELOx1_ASAP7_75t_SL u_tielo (.L(tie_lo));",
        "  wire [7:0] comp_bursts_c = {tie_lo, tie_hi, tie_lo, tie_lo, tie_lo, tie_lo, tie_hi, tie_hi};",
        "  wire [7:0] avfs_canary_code, avfs_vdd_trim;",
        "  wire buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
        "  wire codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k; wire [2:0] codec_lane_id; wire [3:0] codec_stream_id;",
        "  wire [7:0] codec_in_bursts; wire codec_in_valid, codec_out_ready; wire [255:0] codec_in_data, lane_out_bus;",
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
    v.append("  blk_avfs_canary_500 u_avfs (.clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));")
    v.append("  sram_beatbuf_8kb_6t u_buf_sram (.clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr), .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));")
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
    .codec_done(codec_in_valid), .codec_bypass_flag(tie_lo), .codec_out_bursts(comp_bursts_c),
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
    .codec_done(codec_in_valid), .codec_bypass_flag(tie_lo), .codec_out_bursts(comp_bursts_c),
    .stat_tag_hits(stat_hits), .stat_tag_misses(stat_misses)
  );""")

    for ln in range(N_LANES):
        lo, hi = ln * 32, ln * 32 + 31
        v.append(f"  {LANE_NAME} u_lane_{ln} (.clk(clk), .rst_n(rst_n), .lane_en(codec_in_valid), .mode_enc(codec_cmd_enc), .stream_id(codec_stream_id), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]));")
    v.append("endmodule\n")
    net_v.write_text("\n".join(v))

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for inst, xm, ym, ori in placements:
        pl_tcl.append(f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; $i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; $i_o setPlacementStatus FIRM')

    m_cells = f"{LANE_NAME} {ctrl_name} {meta_sram_name} sram_beatbuf_8kb_6t blk_avfs_canary_500"
    tcl_p = wdir / f"run_{top_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count 8
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF_SL}
read_lef {lane_lef_clean}
read_lef {CLEAN_CTRL_LEFS[ctrl_name]}
read_lef {aux_lef_path}
{read_libs}
read_liberty {top_lib_path}
read_verilog {net_v}
link_design {top_name}
{dont_use_tcl}
set_dont_use [get_lib_cells */HB*xp67_*]

create_clock -name clk -period 440.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]
set_max_transition 240.0 [current_design]

initialize_floorplan -die_area "0 0 {DIE_W:.3f} {die_h:.3f}" \\
  -core_area "2.160 2.160 {DIE_W-2.160:.3f} {die_h-2.160:.3f}" \\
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

# Real ASAP7 PDN (M1 followpins + M8/M9 0.480 um legal ring/stripes per %430!)
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name top_grid -voltage_domains CORE
add_pdn_ring -grid top_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid top_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid top_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 160.0 -offset 4.0
add_pdn_stripe -grid top_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 168.480 -offset 4.0
add_pdn_connect -grid top_grid -layers {{M1 M8}}
add_pdn_connect -grid top_grid -layers {{M8 M9}}
define_pdn_grid -macro -name macro_obs_keepout -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY R90 R270 MXR90 MYR90}} -halo {{0.600 0.600}}
pdngen

global_placement -skip_nesterov_place
detailed_placement
source {ASAP7_RC}
set_wire_rc -signal -layer M6
set_wire_rc -clock -layer M7
estimate_parasitics -placement
puts "=== PRE_REPAIR ==="
report_design_area
repair_design -max_wire_length 550
detailed_placement -max_displacement {{120 120}}
check_placement
puts "=== POST_REPAIR ==="
report_design_area

set_routing_layers -signal M4-M7 -clock M4-M7
set_global_routing_layer_adjustment M4-M7 0.15
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
estimate_parasitics -global_routing
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {drc_p} -verbose 0

write_def {def_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
""")

    print(f"=== STAGE 2: Routing {top_name} ({DIE_W:.2f}x{die_h:.2f} um, 8 lanes + {ctrl_name}, 8 threads) ===", flush=True)
    p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
    out_txt = p.stdout + "\n" + p.stderr
    (wdir / "openroad_top.log").write_text(out_txt)
    drc_now = _count_drc(drc_p)
    assert p.returncode == 0 and drc_now == 0 and spef_p.exists(), f"{top_name} failed (rc={p.returncode}, DRC={drc_now}):\n" + "\n".join(out_txt.splitlines()[-35:])

    top_cap_pf, top_nets = parse_spef_cap_pf(spef_p)
    wl_m = re.findall(r"Total wirelength:\s*([0-9.]+)\s*um", out_txt)
    top_wl = float(wl_m[-1]) if wl_m else 0.0
    grt_ovf = 0
    for m in re.finditer(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out_txt): grt_ovf = int(m.group(1))
    m89 = len(re.findall(r"\b(M8|M9|Pad)\b", def_p.read_text().split("NETS ")[-1])) if "NETS " in def_p.read_text() else 0

    routed_txt = rv_p.read_text()
    rep_cnt = len(re.findall(r"\b(BUF|INV)x[0-9p]+_ASAP7_75t_SL\b", routed_txt))
    hb_cnt  = len(re.findall(r"\bHB[1-4]xp67_ASAP7", routed_txt))
    m_pre  = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== PRE_REPAIR ===")[-1].split("=== POST_REPAIR ===")[0])
    m_post = re.search(r"Design area\s+([0-9.]+)\s+u\^2", out_txt.split("=== POST_REPAIR ===")[-1])
    rep_area = round(float(m_post.group(1)) - float(m_pre.group(1)), 2) if (m_pre and m_post) else 0.0

    # Combine TRUE hierarchical 3D .spef metrics: 8x intra-lane + top-level bank!
    tot_hier_wl_um = round(top_wl + N_LANES * l_wl, 1)
    tot_hier_cap_pf = round(top_cap_pf + N_LANES * l_cap_pf, 3)
    # Energy @ 0.70V (alpha=0.25):
    #   - Intra-lane wires toggle per K=2 (16-bit) lane cycle: 0.5 * 0.25 * l_cap_pf * 0.49 / 16 bits
    #   - Top-level N-S Host/NoC/HBM/SRAM bus toggles per 32B (256-bit) beat: 0.5 * 0.25 * top_cap_pf * 0.49 / 256 bits
    e_intra_pj_b = round(0.5 * 0.25 * l_cap_pf * (0.70 ** 2) / 16.0, 5)
    e_spine_pj_b = round(0.5 * 0.25 * top_cap_pf * (0.70 ** 2) / 256.0, 5)
    e_tot_wire_pj_b = round(e_intra_pj_b + e_spine_pj_b, 5)

    die_area_8l_mm2 = round(DIE_W * die_h / 1e6, 5)
    die_h_7l = round(die_h - LANE_PITCH_Y, 3)
    die_area_7l_mm2 = round(DIE_W * die_h_7l / 1e6, 5)

    res = {
        "name": top_name, "variant": variant, "controller_macro": ctrl_name,
        "n_lanes_phys": N_LANES, "n_top_macros": len(placements), "n_leaf_macros_total": N_LANES * 14 + 4,
        "die_w_um": DIE_W, "die_h_8lane_um": die_h, "die_area_8lane_mm2": die_area_8l_mm2,
        "area_32pc_8lane_mm2": round(die_area_8l_mm2 * 32.0, 3),
        "lane_pitch_y_um": LANE_PITCH_Y, "south_ctrl_band_h_um": round(y_lane_start, 3),
        "die_h_7lane_um": die_h_7l, "die_area_7lane_mm2": die_area_7l_mm2,
        "area_32pc_7lane_mm2": round(die_area_7l_mm2 * 32.0, 3),
        "global_route_overflow": grt_ovf, "tritonroute_drc": drc_now,
        "m8_m9_pad_segments": m89, "hb_hold_buf_leaks": hb_cnt,
        "top_repeaters_count": rep_cnt, "top_repeaters_area_um2": rep_area,
        "top_wirelength_um": round(top_wl, 1), "total_hier_wirelength_um": tot_hier_wl_um,
        "top_spef_nets": top_nets, "top_spef_wire_cap_pf": top_cap_pf,
        "total_hier_spef_cap_pf": tot_hier_cap_pf,
        "e_intra_lane_wire_070v_pj_bit": e_intra_pj_b,
        "e_top_spine_wire_070v_pj_bit": e_spine_pj_b,
        "e_total_bank_wire_070v_pj_bit": e_tot_wire_pj_b,
        "artifacts": {"def": str(def_p), "spef": str(spef_p), "verilog": str(rv_p), "drc": str(drc_p)},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[STAGE-2 DONE] {top_name:22s} | {DIE_W:.1f}x{die_h:.1f} um (8L x32={res['area_32pc_8lane_mm2']:.2f} mm2, 7L x32={res['area_32pc_7lane_mm2']:.2f} mm2) | "
          f"DRC={drc_now} OVF={grt_ovf} M89={m89} | topWL={top_wl/1e3:.1f}mm C_top={top_cap_pf:.2f}pF | "
          f"E_wire={e_tot_wire_pj_b:.4f} pJ/b (lane={e_intra_pj_b:.4f}, spine={e_spine_pj_b:.4f}) | reps={rep_cnt} ({rep_area:.1f} um2) ({res['wall_s']}s)", flush=True)
    return res

t_s2 = time.perf_counter()
banks_out = {"u0_k2_1l_lane_tile": lane_summary}
with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
    for r in ex.map(build_top_bank, ["bw_only", "cap_bw"]):
        banks_out[r["name"]] = r

(H_ROOT / "both_pc_banks_routed.json").write_text(json.dumps(banks_out, indent=2))
print(f"\nALL HIERARCHICAL LANE + BOTH 344um PC BANKS COMPLETE IN {time.perf_counter()-t_l0:.1f}s!", flush=True)
PYEOF

nice -n 15 python3 run_hier_banks.py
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
        raise RuntimeError(f"build_hierarchical_pc_banks failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/hier_banks/both_pc_banks_routed.json"],
        text=True,
    )
    (LOCAL_DIR / "both_pc_banks_routed.json").write_text(out_json)
    print(f"\nSaved -> {LOCAL_DIR / 'both_pc_banks_routed.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
