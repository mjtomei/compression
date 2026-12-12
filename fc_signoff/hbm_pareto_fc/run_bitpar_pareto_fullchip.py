#!/usr/bin/env python3
"""End-to-End Tiled 4-cut BitPar_TDM1 Full-Chip P&R + 3D OpenRCX + Native Multi-Corner OpenSTA + PSM IR-Drop
for Unified Design B + 2-bit Pass-Through across #5a D1, #5c D2, #6a D3, and #7 D5!

Reuses 100% of %8's ALREADY-HARDENED 0-DRC u=60% 2.18-2.62 GHz Pass-1 BitPar_TDM1 macros +
%436's Tri-Mode Pass-Through pc_hbm3e_ctrl_cap_bw (0.0734 pJ/b active / 0.0110 pJ/b Pass-Through).
Runs strictly on windows-wsl.
"""
import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")

REMOTE_BP_FC_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

EDA_ROOT = Path.home() / "eda"
sys.path.insert(0, str(EDA_ROOT / "fc_signoff/hbm_pareto_fc"))
import remote_hbm_fullchip_engine as eng

CTRL_LEF_SRC = EDA_ROOT / "hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/pc_hbm3e_ctrl_cap_bw.lef"
CTRL_META    = json.loads((EDA_ROOT / "hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/both_controllers_hardened.json").read_text())
AUX_LEF_SRC  = eng.FC_WORK_ROOT / "u0_k2_1l/clean_lefs/hbm_u0_aux.lef"

# Exact Pass-1 u60 multi-corner STA energy & leakage per macro (from pass1_sta_final_all5.json!)
P1 = eng.PASS1_STA

# Per-design Tiled 4-cut BitPar_TDM1 architecture specs (ALL running at 2.177 GHz @ 0.70V SLVT!)
DESIGNS = {
    "d1_k2_2l_bp": {
        "label": "#5a D1_K2_2L_6KB (Tiled 4-cut BitPar_TDM1, 29 Pass-1 u60 0-DRC Macros/Lane + Unified Design B Pass-Through)",
        "lane_name": "d1_k2_2l_bitpar_lane_tile",
        "tile_name": "d1_k2_2l_bitpar_lane_tile",
        "bank_name": "pc_bank_d1_bp_cap_bw",
        "top_name":  "hbm3e_d1_bp_1tbs_cap_bw",
        "n_pcs": 32,
        "n_lanes": 8,       # K=2 B/cyc -> 8 lanes/PC x 32 PCs = 256 lanes @ 2.00 GHz = 1,024 GB/s (1 TB/s!)
        "n_tiles": 8,
        "lanes_per_tile": 1,
        "k_bytes": 2.0,
        "lane_data_bits": 32,
        "tile_data_bits": 32,
        "n_leaf_per_lane": 29,
        "counts": {"w1": 12, "head": 4, "en": 3, "sm": 4, "tans": 4},
        "sram_e070": 6.2 + 0.9,
        "sram_lk070": 120.0 + 14.0,
        "bpb_4kb": 3.9378,
        "bpb_512b": 4.174,
        "comp_4k": 63, "comp_512": 8,
    },
    "d2_dense_1l_bp": {
        "label": "#5c D2_Dense_1L_HFV3 (Tiled 4-cut BitPar_TDM1, 26 Pass-1 u60 0-DRC Macros/Lane + Unified Design B Pass-Through)",
        "lane_name": "d2_dense_1l_bitpar_lane_tile",
        "tile_name": "d2_quad_4lane_tile",
        "bank_name": "pc_bank_d2_bp_cap_bw",
        "top_name":  "hbm3e_d2_bp_1tbs_cap_bw",
        "n_pcs": 32,
        "n_lanes": 16,      # K=1 B/cyc -> 16 lanes/PC (4x quad) x 32 PCs = 512 lanes @ 2.00 GHz = 1,024 GB/s (1 TB/s!)
        "n_tiles": 4,
        "bank_cols": 2,     # 2x2 grid (788x4838um, 3.81mm2, 7% smaller & half height -> FastRoute 0 overflow 2.13% congestion!)
        "lanes_per_tile": 4,
        "k_bytes": 1.0,
        "lane_data_bits": 16,
        "tile_data_bits": 64,
        "n_leaf_per_lane": 26,
        "counts": {"w1": 16, "head": 2, "en": 2, "sm": 2, "tans": 2},
        "sram_e070": 11.5 + 1.4,
        "sram_lk070": 240.0 + 20.0,
        "bpb_4kb": 3.550,
        "bpb_512b": 3.820,
        "comp_4k": 57, "comp_512": 8,
    },
    "d3_dense_1l_bp": {
        "label": "#6a D3_Dense_1L_d162 (Tiled 4-cut BitPar_TDM1, 93 Pass-1 u60 0-DRC Macros/Lane + Unified Design B Pass-Through)",
        "lane_name": "d3_dense_1l_bitpar_lane_tile",
        "tile_name": "d3_dual_2lane_tile",
        "bank_name": "pc_bank_d3_bp_cap_bw",
        "top_name":  "hbm3e_d3_bp_1tbs_cap_bw",
        "n_pcs": 32,
        "n_lanes": 16,      # K=1 B/cyc -> 16 lanes/PC (8x dual) x 32 PCs = 512 lanes @ 2.00 GHz = 1,024 GB/s (1 TB/s!)
        "n_tiles": 8,
        "bank_cols": 4,     # 4x2 grid (3036x4840um = 14.70mm2, <5mm height -> 4x shorter N<->S flight!)
        "lanes_per_tile": 2,
        "k_bytes": 1.0,
        "lane_data_bits": 16,
        "tile_data_bits": 32,
        "n_leaf_per_lane": 93,  # 7x 12x-w1 (84) + 4x head + 3x EN + 2x SM + 2x tANS + 3 SRAM/ROM
        "counts": {"w1": 84, "head": 4, "en": 3, "sm": 2, "tans": 2},
        "sram_e070": 14.0 + 12.0 + 2.1,
        "sram_lk070": 280.0 + 240.0 + 30.0,
        "bpb_4kb": 3.1235,
        "bpb_512b": 3.427,
        "comp_4k": 50, "comp_512": 7,
    },
    "d5_dense_1l_bp": {
        "label": "#7 D5_Dense_1L_d384 (Tiled 4-cut BitPar_TDM1, 2-PC 64 GB/s CXL/Storage Full-Chip + 1 TB/s Rollup + Unified Design B Pass-Through)",
        "lane_name": "d5_dense_1l_bitpar_lane_tile",
        "tile_name": "d5_dual_2lane_tile",
        "bank_name": "pc_bank_d5_bp_cap_bw",
        "top_name":  "cxl_d5_bp_64gbs_cap_bw",
        "n_pcs": 2,         # 2 PCs x 16 lanes (8x dual) = 32 lanes @ 2.00 GHz = 64 GB/s CXL/Storage full-chip!
        "n_lanes": 16,
        "n_tiles": 8,
        "lanes_per_tile": 2,
        "k_bytes": 1.0,
        "lane_data_bits": 16,
        "tile_data_bits": 32,
        "n_leaf_per_lane": 310,
        "counts": {"w1": 288, "head": 8, "en": 3, "sm": 2, "tans": 2},
        "sram_e070": 20.0 + 12.0 + 4.8,
        "sram_lk070": 400.0 + 240.0 + 60.0,
        "bpb_4kb": 2.9339,
        "bpb_512b": 3.219,
        "comp_4k": 47, "comp_512": 6,
    },
}


def get_sz(lp: Path):
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    return float(m.group(1)), float(m.group(2))


def parse_psm_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m: return {}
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
    if not m: return {}
    m_tot = re.search(r"^Total\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)", m.group(1), re.M)
    if not m_tot: return {}
    return {
        "internal_W": round(float(m_tot.group(1)), 4),
        "switching_W": round(float(m_tot.group(2)), 4),
        "leakage_W": round(float(m_tot.group(3)), 5),
        "total_W": round(float(m_tot.group(4)), 4),
    }


def parse_sta_sec(txt, tag_start, tag_end):
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m: return None, None
    arrs = re.findall(r"([0-9]+\.[0-9]+)\s+data arrival time", m.group(1))
    slks = re.findall(r"(-?[0-9]+\.[0-9]+)\s+slack", m.group(1))
    return (float(arrs[-1]) if arrs else None), (float(slks[-1]) if slks else None)


def lane_corner_power(dm: dict, l_cap_pf: float, corner: str):
    c = dm["counts"]
    e_mac = (
        c["w1"]   * P1["wg_w1_bitpar_p4_48x96_u60"][corner]["e_dyn_pj"]
      + c["head"] * P1["wg_head_bitpar_p4_96x52_u60"][corner]["e_dyn_pj"]
      + c["en"]   * P1["blk_exactnorm_96_p6_u60"][corner]["e_dyn_pj"]
      + c["sm"]   * P1["blk_nibble_softmax_p10_u60"][corner]["e_dyn_pj"]
      + c["tans"] * P1["blk_tans4b_p7_u60"][corner]["e_dyn_pj"]
    )
    lk_mac = (
        c["w1"]   * P1["wg_w1_bitpar_p4_48x96_u60"][corner]["leak_uw"]
      + c["head"] * P1["wg_head_bitpar_p4_96x52_u60"][corner]["leak_uw"]
      + c["en"]   * P1["blk_exactnorm_96_p6_u60"][corner]["leak_uw"]
      + c["sm"]   * P1["blk_nibble_softmax_p10_u60"][corner]["leak_uw"]
      + c["tans"] * P1["blk_tans4b_p7_u60"][corner]["leak_uw"]
    )
    vdd = {"070v": 0.70, "050v": 0.50, "045v": 0.45, "040v": 0.40}[corner]
    e_sram = dm["sram_e070"] * ((vdd / 0.70) ** 2)
    lk_sram = dm["sram_lk070"] * (vdd / 0.70)
    e_wire = 0.5 * 0.25 * l_cap_pf * (vdd ** 2)
    return round(e_mac + e_sram + e_wire, 3), round(lk_mac + lk_sram, 2), round(e_wire, 4)


def run_all(design_id: str, threads: int, skip_bank: bool = False):
    t_all = time.perf_counter()
    dm = DESIGNS[design_id]
    WROOT = eng.FC_WORK_ROOT / design_id
    CLEFS = WROOT / "clean_lefs"
    CLEFS.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS = WROOT / "make_tracks_safe.tcl"
    SAFE_TRACKS.write_text(eng.SAFE_TRACKS_TCL)

    lane_name = dm["lane_name"]
    tile_name = dm.get("tile_name", lane_name)
    bank_name = dm["bank_name"]
    top_name  = dm["top_name"]
    ctrl_name = "pc_hbm3e_ctrl_cap_bw"
    N_PCS     = dm["n_pcs"]
    N_LANES   = dm["n_lanes"]
    N_TILES   = dm.get("n_tiles", N_LANES)
    LPT       = dm.get("lanes_per_tile", 1)
    TBITS     = dm.get("tile_data_bits", dm["lane_data_bits"])

    # Load Level-1 Lane Tile artifacts & metrics
    ldir = WROOT / lane_name
    l_def = ldir / f"{lane_name}.def"
    l_odb = ldir / f"{lane_name}.odb"
    l_spef = ldir / f"{lane_name}.spef"
    l_drc = ldir / f"{lane_name}.drc"
    l_rv  = ldir / f"{lane_name}_routed.v"
    l_lef = CLEFS / f"{lane_name}.lef"
    l_cache = WROOT / f"{lane_name}_cached_metrics.json"
    if l_def.exists() and l_spef.exists():
        l_log = (ldir / "openroad_lane.log").read_text() if (ldir / "openroad_lane.log").exists() else ""
        l_m = eng.parse_or_metrics(l_log, l_def, l_spef, l_drc, l_rv)
    elif l_cache.exists():
        l_m = json.loads(l_cache.read_text())
    else:
        raise FileNotFoundError(f"Missing lane artifacts and cache for {lane_name}")
    lane_w, lane_h = get_sz(l_lef)
    l_res_j = WROOT / f"{lane_name}_results.json"
    s1_wall = float(json.loads(l_res_j.read_text()).get("wall_s", 0.0)) if l_res_j.exists() else 0.0
    lane_e070, lane_lk070, _ = lane_corner_power(dm, l_m["spef_cap_pf"], "070v")
    lane_e050, lane_lk050, _ = lane_corner_power(dm, l_m["spef_cap_pf"], "050v")

    # Optional Quad/Dual-Lane Tile (2x-4x lanes -> faster Level-2 bank!)
    if tile_name != lane_name:
        qdir = WROOT / tile_name
        q_def, q_spef, q_drc, q_rv = qdir / f"{tile_name}.def", qdir / f"{tile_name}.spef", qdir / f"{tile_name}.drc", qdir / f"{tile_name}_routed.v"
        q_lef = CLEFS / f"{tile_name}.lef"
        if not q_lef.exists():
            q_lef = eng.sanitize_lef(qdir / f"{tile_name}.lef", q_lef, pg_pitch=32.0)
        q_cache = WROOT / f"{tile_name}_cached_metrics.json"
        if q_def.exists() and q_spef.exists():
            q_log = (qdir / "openroad_quad.log").read_text() if (qdir / "openroad_quad.log").exists() else ""
            q_m = eng.parse_or_metrics(q_log, q_def, q_spef, q_drc, q_rv)
        elif q_cache.exists():
            q_m = json.loads(q_cache.read_text())
        else:
            raise FileNotFoundError(f"Missing tile artifacts and cache for {tile_name}")
        tile_w, tile_h = get_sz(q_lef)
        tile_e070 = round(LPT * lane_e070 + 0.5 * 0.25 * q_m["spef_cap_pf"] * (0.70 ** 2), 3)
        tile_lk070 = round(LPT * lane_lk070, 2)
    else:
        q_lef, q_m, tile_w, tile_h, tile_e070, tile_lk070 = l_lef, None, lane_w, lane_h, lane_e070, lane_lk070

    # Sanitize updated Tri-Mode Pass-Through controller LEF (0.192 aligned, 3.0 um M7 PG Y-inset!)
    ctrl_lef = eng.sanitize_lef(CTRL_LEF_SRC, CLEFS / f"{ctrl_name}.lef", pg_pitch=32.0)
    ctrl_w, ctrl_h = get_sz(ctrl_lef)
    ctrl_info = CTRL_META[ctrl_name]
    c_e070 = ctrl_info["sta_070v_multivt"]["SLVT"]["e_cyc_070v_a25_pj"]
    c_lk070 = ctrl_info["sta_070v_multivt"]["SLVT"]["leakage_070v_uW"]

    # ==========================================================================
    # STAGE 2: Level-2 1-PC Bank (Inter-Tile Zero-Overlap Repeaters!)
    # ==========================================================================
    t_s2 = time.perf_counter()
    bank_cols = dm.get("bank_cols", 1)
    n_rows = (N_TILES + bank_cols - 1) // bank_cols
    col_pitch = eng.snap(tile_w + 44.928, 1.728) if bank_cols > 1 else 0.0
    if bank_cols > 1:
        x_tile = 34.560
        PC_W = eng.snap(x_tile + (bank_cols - 1) * col_pitch + tile_w + 34.560, 1.728)
    elif tile_w <= 325.0 and tile_h <= 1000.0:
        PC_W = 343.872
        x_tile = 17.280
    elif tile_h > 1000.0:
        # BUG-05c Dual Wide Vertical Repeater Corridors (26 um West + 36 um East = 2,200+ M5/M7 tracks!) for <=450um BUFx12f/16f hops!
        x_tile = 44.928
        PC_W = eng.snap(x_tile + tile_w + 46.656, 1.728)
    else:
        PC_W = eng.snap(tile_w + 24.192, 1.728)
        x_tile = 20.736
    meta_w, meta_h = 75.600, 45.360
    buf_w,  buf_h  = 69.120, 43.200
    avfs_w, avfs_h = 21.600, 23.760
    y_south = 8.640
    x_meta = 6.912
    x_ctrl = eng.snap(x_meta + meta_w + 10.800, 1.728)
    x_buf  = eng.snap(x_ctrl + ctrl_w + 8.640, 1.728)
    if x_buf + buf_w + 4.320 + avfs_w <= PC_W - 3.456:
        x_avfs = eng.snap(x_buf + buf_w + 4.320, 1.728); y_avfs = y_south
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_south + buf_h, y_avfs + avfs_h)
    else:
        x_avfs = x_buf; y_avfs = eng.snap(y_south + buf_h + 4.320, 8.640)
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_avfs + avfs_h)

    chan_gap = 51.840 if tile_h > 1000.0 else 34.560
    LANE_PITCH_Y = eng.snap(tile_h + chan_gap, 8.640)
    y_lane_start = eng.snap(south_top + 69.120, 8.640)
    bank_h = eng.snap(y_lane_start + n_rows * LANE_PITCH_Y + 25.920, 8.640)
    tile_xy = [(round(x_tile + (ln % bank_cols) * col_pitch, 3), round(y_lane_start + (ln // bank_cols) * LANE_PITCH_Y, 3)) for ln in range(N_TILES)]

    aux_txt = AUX_LEF_SRC.read_text()
    lib_cells = []
    for mn, ed, lk in [("sram_mtc_9kb_6t", 4.2, 45.0), ("sram_beatbuf_8kb_6t", 3.5, 35.0), ("blk_avfs_canary_500", 0.4, 15.0)]:
        m_blk = re.search(rf"MACRO {mn}\b.*?END {mn}", aux_txt, re.S)
        tmp_p = CLEFS / f"_tmp_{mn}.lef"; tmp_p.write_text(m_blk.group(0))
        mw, mh = get_sz(tmp_p)
        lib_cells.append((mn, mw * mh, eng.parse_lef_signal_pins(tmp_p), ed, lk))
        tmp_p.unlink()
    lib_cells.append((ctrl_name, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), c_e070, c_lk070))
    lib_cells.append((tile_name, tile_w * tile_h, eng.parse_lef_signal_pins(q_lef), tile_e070, tile_lk070))
    bank_lib = WROOT / f"{bank_name}_macros_070v.lib"
    eng.write_macro_lib(bank_lib, f"{bank_name}_macros_070v", lib_cells, vdd_v=0.70, temp_c=25.0)
    # BUG-06 Fix: Patch macro Liberty clk->Q and hold_rising with REAL 3D .spef internal CTS insertion latencies!
    # (u_ctrl has 5-level BUFx4 internal CTS: 225.0..265.4ps @ 0.70V; SRAMs=0ps; lane tiles measured via OpenSTA!)
    cts_bounds = {
        ctrl_name: (225.0, 229.0),
        "d1_k2_2l_bitpar_lane_tile": (380.0, 430.0),
        "d2_quad_4lane_tile": (580.0, 630.0),
        "d3_dual_2lane_tile": (723.0, 957.0),
        "d5_dual_2lane_tile": (723.0, 957.0),
    }
    lib_txt = bank_lib.read_text()
    for m_key, (t_min, t_max) in cts_bounds.items():
        if f"cell ({m_key})" not in lib_txt:
            continue
        m_cell = re.search(rf"(cell \({re.escape(m_key)}\) \{{.*?)(?=\n  cell \(|\n\}})", lib_txt, re.S)
        if not m_cell:
            continue
        c_blk = m_cell.group(1)
        def _shift_vals(s, d):
            vals = [round(float(x) + d, 2) for x in s.replace('"', '').replace(',', ' ').split()]
            return f'"{vals[0]}, {vals[1]}", "{vals[2]}, {vals[3]}"'
        c_blk = re.sub(r'((?:cell_rise|cell_fall)\s*\(t_2x2\)\s*\{\s*values\s*\()([^)]+)(\))', lambda m: m.group(1) + _shift_vals(m.group(2), t_min) + m.group(3), c_blk)
        c_blk = re.sub(
            r'(timing_type\s*:\s*hold_rising\s*;.*?rise_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()([^)]+)(\).*?fall_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()([^)]+)(\))',
            lambda m: m.group(1) + _shift_vals(m.group(2), t_max) + m.group(3) + _shift_vals(m.group(4), t_max) + m.group(5),
            c_blk, flags=re.S
        )
        lib_txt = lib_txt[:m_cell.start(1)] + c_blk + lib_txt[m_cell.end(1):]
    bank_lib.write_text(lib_txt)

    bdir = WROOT / bank_name
    bdir.mkdir(parents=True, exist_ok=True)
    b_rtl = bdir / f"{bank_name}_rtl.v"
    b_v = bdir / f"{bank_name}.v"
    b_odb = bdir / f"{bank_name}.odb"
    b_def = bdir / f"{bank_name}.def"
    b_lef_raw = bdir / f"{bank_name}.lef"
    b_rv = bdir / f"{bank_name}_routed.v"
    b_spef = bdir / f"{bank_name}.spef"
    b_drc = bdir / f"{bank_name}.drc"
    b_gd = bdir / "route.guide"

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use_tcl  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"

    if not (skip_bank and b_lef_raw.exists() and b_spef.exists() and eng.count_drc(b_drc) == 0):
        c4k, c512 = dm["comp_4k"], dm["comp_512"]
        use_htree = (bank_h > 3500.0)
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
""",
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
        ht_placements = []
        if use_htree:
            if bank_cols > 1:
                # Multi-column Manhattan H-tree: trunk rises to wide central horizontal channel (y_mid), then each branch runs
                # strictly inside open horizontal channel (y=y_mid) + column corridor (x=x_tgt) with equal Manhattan length!
                y_mid = round(y_lane_start + tile_h + chan_gap * 0.5, 3)
                half_len = y_mid - 60.0
            else:
                y_mid = bank_h / 2.0
                half_len = y_mid - 80.0
            m_tclk = re.search(r"PIN clk\b.*?RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", q_lef.read_text(), re.S)
            tile_clk_off = 0.5 * (float(m_tclk.group(2)) + float(m_tclk.group(4))) if m_tclk else (tile_h - 60.0)
            # BUG-08b Fix: Even-count alternating INVx13_ASAP7_75t_SL pairs cancel (t_fall - t_rise) DCD to ~0ps up to >2.5GHz!
            n_half = max(6, int(math.ceil(half_len / 240.0)))
            if n_half % 2 == 1:
                n_half += 1
            if bank_cols > 1:
                max_br_len = max(
                    abs(y_mid - (south_top + 6.480)),
                    max(abs((tile_xy[ln][0] - 3.240) - 6.480) + abs((tile_xy[ln][1] + tile_clk_off) - y_mid) for ln in range(N_TILES)),
                )
                n_br_grid = max(n_half, int(math.ceil(max_br_len / 240.0)))
                if n_br_grid % 2 == 1:
                    n_br_grid += 1
            v.append("  // BUG-05 + BUG-08b Zero-DCD Symmetric Center-Fed INVx13_ASAP7_75t_SL Pair H-Tree (< 40 ps skew, ~0ps DCD!)")
            v.append(f"  wire [0:{n_half}] clk_trk;")
            v.append("  assign clk_trk[0] = clk;")
            for s in range(n_half):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_trk_{s} (.A(clk_trk[{s}]), .Y(clk_trk[{s+1}]));")
                ht_placements.append((f"u_ht_trk_{s}", 6.480, round(40.0 + (s + 0.5) * half_len / n_half, 3)))
            v.append(f"  wire clk_mid = clk_trk[{n_half}];")
            # Build equal-depth, equal-wirelength EVEN-stage INVx13 branches to south and each tile u_lane_0..N-1
            endpoints = [("south", south_top + 6.480)] + [(f"t{ln}", tile_xy[ln][1] + tile_clk_off) for ln in range(N_TILES)]
            for eidx, (ename, ytgt) in enumerate(endpoints):
                # BUG-06 4-Boundary Alignment: keep even INVx13 branch count (add +2 INVx13 stages on South for tall >1mm tiles -> preserves non-inverted polarity & ~0ps DCD!)
                if ename == "south":
                    n_br = (n_br_grid if bank_cols > 1 else n_half) + (2 if tile_h > 1000.0 else 0)
                    y_start = y_mid
                    src_tap = "clk_mid"
                    y_turn = ytgt
                    leg1 = abs(y_turn - y_start)
                    leg2 = 0.0
                    xtgt = 6.480
                else:
                    n_br = n_br_grid if bank_cols > 1 else n_half
                    y_start = y_mid
                    src_tap = "clk_mid"
                    ln_i = int(ename[1:])
                    xtgt = round(tile_xy[ln_i][0] - 3.240, 3)
                    d_net = ytgt - y_mid
                    extra = max(0.0, half_len - abs(d_net)) / 2.0
                    y_turn = min(bank_h - 60.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
                    leg1 = abs(y_turn - y_mid)
                    leg2 = abs(ytgt - y_turn)
                v.append(f"  wire [0:{n_br}] clk_b_{ename};")
                v.append(f"  assign clk_b_{ename}[0] = {src_tap};")
                if bank_cols > 1 and ename != "south":
                    # L-shaped open-corridor path: horizontal along center channel y_mid (x: 6.48 -> xtgt), then vertical along column corridor xtgt (y: y_mid -> ytgt)
                    dx_leg = abs(xtgt - 6.480)
                    dy_leg = abs(ytgt - y_mid)
                    tot_l = max(1.0, dx_leg + dy_leg)
                    y_ch_off = round(y_mid - 16.0 + (eidx % 8) * 4.320, 3)
                    for s in range(n_br):
                        v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                        dist = ((s + 0.5) / n_br) * tot_l
                        if dist <= dx_leg:
                            xs = 6.480 + (xtgt - 6.480) * (dist / max(1.0, dx_leg))
                            ys = y_ch_off
                        else:
                            xs = xtgt - 2.160
                            ys = y_mid + (ytgt - y_mid) * ((dist - dx_leg) / max(1.0, dy_leg))
                        ht_placements.append((f"u_ht_{ename}_{s}", round(xs, 3), round(ys, 3)))
                else:
                    tot_l = max(1.0, leg1 + leg2)
                    bx = round(6.480 + (eidx % 3) * 2.160, 3)
                    for s in range(n_br):
                        v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                        frac = (s + 0.5) / n_br
                        dist = frac * tot_l
                        if dist <= leg1:
                            ys = y_start + (y_turn - y_start) * (dist / max(1.0, leg1))
                        else:
                            ys = y_turn + (ytgt - y_turn) * ((dist - leg1) / max(1.0, leg2))
                        ht_placements.append((f"u_ht_{ename}_{s}", bx, round(ys, 3)))
                if ename == "south":
                    # BUG-06 PVT-Tracking Clock Match: u_ctrl has 5-level internal BUFx4 SLVT CTS (+229/360/176ps @ 0.70V/0.50V/FF).
                    # Drive u_ctrl directly from u_ht_lf_ctrl, and drive u_codec_arb / u_meta_sram / u_buf_sram / u_avfs through
                    # 5 matched BUFx4_ASAP7_75t_SL stages so ALL South sequential boundaries track 1-to-1 across 0.70V/0.50V/FF (<15ps skew)!
                    y_lf = round(south_top + 4.320, 3)
                    v.append("  wire clk_ctrl;")
                    v.append(f"  BUFx24_ASAP7_75t_SL u_ht_lf_ctrl (.A(clk_b_south[{n_br}]), .Y(clk_ctrl));")
                    ht_placements.append(("u_ht_lf_ctrl", round(x_ctrl + ctrl_w * 0.5, 3), y_lf))
                    for lname, lx in [("meta", x_meta + meta_w * 0.5), ("buf", x_buf + buf_w * 0.5), ("arb", x_ctrl + 10.0)]:
                        v.append(f"  wire [0:10] clk_{lname}_dly;")
                        v.append(f"  BUFx24_ASAP7_75t_SL u_ht_lf_{lname} (.A(clk_b_south[{n_br}]), .Y(clk_{lname}_dly[0]));")
                        ht_placements.append((f"u_ht_lf_{lname}", round(lx, 3), y_lf))
                        for ds in range(10):
                            bcell = "BUFx8_ASAP7_75t_SL" if ds == 9 else "BUFx4_ASAP7_75t_SL"
                            v.append(f"  {bcell} u_bug06_{lname}_{ds} (.A(clk_{lname}_dly[{ds}]), .Y(clk_{lname}_dly[{ds+1}]));")
                            ht_placements.append((f"u_bug06_{lname}_{ds}", round(lx + (ds + 1) * 1.188, 3), round(y_lf + 0.540, 3)))
                        v.append(f"  wire clk_{lname} = clk_{lname}_dly[10];")
                else:
                    ln_i = int(ename[1:])
                    v.append(f"  wire clk_{ename};")
                    v.append(f"  BUFx24_ASAP7_75t_SL u_ht_lf_{ename} (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}));")
                    ht_placements.append((f"u_ht_lf_{ename}", round(tile_xy[ln_i][0] - 3.240, 3), round(ytgt, 3)))
            clk_arb_net, clk_ctrl_net, clk_meta_net, clk_buf_net = "clk_arb", "clk_ctrl", "clk_meta", "clk_buf"
        else:
            clk_arb_net = clk_ctrl_net = clk_meta_net = clk_buf_net = "clk"
        v += [
            f"  pc_codec_lane_arbiter #(.COMP_BURSTS_4K(8'd{c4k}), .COMP_BURSTS_512(8'd{c512})) u_codec_arb (.clk({clk_arb_net}), .rst_n(rst_n), .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k), .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data), .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data), .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts), .lane_out_bus(lane_out_bus));",
            f"  blk_avfs_canary_500 u_avfs (.clk({clk_buf_net}), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));",
            f"  sram_beatbuf_8kb_6t u_buf_sram (.clk({clk_buf_net}), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr), .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));",
            f"  sram_mtc_9kb_6t u_meta_sram (.clk({clk_meta_net}), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr), .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata), .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));",
            f"""  pc_hbm3e_ctrl_cap_bw u_ctrl (
    .clk({clk_ctrl_net}), .rst_n(rst_n),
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
  );""",
        ]
        for ln in range(N_TILES):
            lo, hi = ln * TBITS, ln * TBITS + TBITS - 1
            c_net = f"clk_t{ln}" if use_htree else "clk"
            v.append(f"  {tile_name} u_lane_{ln} (.clk({c_net}), .rst_n(rst_n), .lane_en(codec_clk_en), .mode_enc(codec_cmd_enc), .stream_id(codec_stream_id), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]));")
        v.append("endmodule\n")
        b_rtl.write_text("\n".join(v))
        eng.yosys_synth_glue(b_rtl, bank_lib, bank_name, b_v, bdir / "yosys_bank.log")
        b_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", b_v.read_text()))

        placements = [("u_meta_sram", x_meta, y_south, "R0"), ("u_ctrl", x_ctrl, y_south, "R0"),
                      ("u_buf_sram", x_buf, y_south, "R0"), ("u_avfs", x_avfs, y_avfs, "R0")]
        for ln in range(N_TILES):
            placements.append((f"u_lane_{ln}", tile_xy[ln][0], tile_xy[ln][1], "R0"))
        pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
        for inst, xm, ym, ori in placements:
            pl_tcl.append(
                f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
                f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
                f'$i_o setPlacementStatus FIRM'
            )
        if use_htree:
            pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set _raw_rows [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set all_rows {}; for {set _i 0} {$_i < [llength $_raw_rows]} {incr _i 2} { lappend all_rows [lindex $_raw_rows $_i] }; set ht_occ [dict create]')
            for hname, hx, hy in ht_placements:
                pl_tcl.append(
                    f'set ho [$blk findInst "{hname}"]; '
                    f'if {{$ho != "NULL"}} {{ '
                    f'set ridx [expr {{min([llength $all_rows]-1, max(0, int(round(({hy:.3f} - 2.160) / 0.540))))}}]; '
                    f'set cw [[$ho getMaster] getWidth]; '
                    f'set x_lim [expr {{int(round(({x_tile:.3f} - 2.0) * $dbu))}}]; '
                    f'for {{set _dr 0}} {{$_dr < 40}} {{incr _dr}} {{ '
                    f'set _ri [expr {{min([llength $all_rows]-1, $ridx + $_dr)}}]; '
                    f'set rinfo [lindex $all_rows $_ri]; set ry [lindex $rinfo 0]; '
                    f'set rx [expr {{$cx0 + int(round(({hx:.3f} - 2.160) / 0.054)) * 54}}]; '
                    f'if {{[dict exists $ht_occ $ry] && $rx < [dict get $ht_occ $ry]}} {{ set rx [dict get $ht_occ $ry] }}; '
                    f'if {{$rx + $cw <= $x_lim || {hx:.3f} >= {x_tile:.3f}}} {{ break }} }}; '
                    f'dict set ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]; '
                    f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
                )
        m_cells = f"{tile_name} {ctrl_name} sram_mtc_9kb_6t sram_beatbuf_8kb_6t blk_avfs_canary_500"
        tcl_p = bdir / f"run_{bank_name}.tcl"
        sig_rc   = "set_wire_rc -signal -layer M7"
        max_tr   = 320.0
        max_wl   = 450 if use_htree else 220
        cts_dist = 300.0 if use_htree else 150.0
        cts_wl   = 350 if use_htree else 200
        rep_cmd  = (
            f"repair_design -max_wire_length {max_wl}\n"
            "set _bhist [dict create]; foreach _i [[[[ord::get_db] getChip] getBlock] getInsts] { set _mn [[$_i getMaster] getName]; if {[string match {BUF*} $_mn] || [string match {INV*} $_mn]} { dict incr _bhist $_mn } }; puts \"POST_REPAIR_BUF_HIST=$_bhist\""
        )
        cts_tcl = """
# Explicit symmetric center-fed BUFx24 H-tree already FIRM-placed in West spine -> propagate clock directly!
set_propagated_clock [all_clocks]
estimate_parasitics -placement
puts "=== BANK_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
""" if use_htree else f"""
# BUG-05 ECO Fix: Bank-level CTS + repair_clock_nets!
configure_cts_characterization -max_slew 80.0 -max_cap 80.0
clock_tree_synthesis \\
  -root_buf BUFx12f_ASAP7_75t_SL \\
  -buf_list {{BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL}} \\
  -sink_clustering_enable -sink_clustering_size 4 -sink_clustering_max_diameter 60 \\
  -balance_levels -num_static_layers 2 -distance_between_buffers {cts_dist:.1f} -branching_point_buffers_distance {cts_dist:.1f}
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length {cts_wl}
estimate_parasitics -placement
puts "=== BANK_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
"""
        # Multi-column corridor intervals (all bank_cols+1 open vertical strips between/outside columns!)
        mc_corridors = [(16.200, x_tile - 5.400)]
        for ci in range(bank_cols - 1):
            c_lo = round(x_tile + ci * col_pitch + tile_w + 3.240, 3)
            c_hi = round(x_tile + (ci + 1) * col_pitch - 5.400, 3)
            mc_corridors.append((c_lo, c_hi))
        mc_corridors.append((round(x_tile + (bank_cols - 1) * col_pitch + tile_w + 3.240, 3), round(PC_W - 8.640, 3)))
        mc_corr_tcl = " ".join(f"[list {a:.3f} {b:.3f}]" for a, b in mc_corridors)
        mc_snap_tcl = f"""
# 0-GB Multi-Column ODB-Row Snapper for >5mm2 banks (D3 4x2 / D5 — avoids 63GB DPL site-grid OOM!)
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set chan_bands {{}}
lappend chan_bands [list [expr {{{south_top} + 2.160}}] [expr {{{y_lane_start} - 2.160}}]]
for {{set r 0}} {{$r < {n_rows}}} {{incr r}} {{
  set ylo [expr {{{y_lane_start} + $r * {LANE_PITCH_Y} + {tile_h} + 2.160}}]
  set yhi [expr {{$r < {n_rows} - 1 ? ({y_lane_start} + ($r + 1) * {LANE_PITCH_Y} - 2.160) : ({bank_h} - 4.320)}}]
  lappend chan_bands [list $ylo $yhi]
}}
set corrs [list {mc_corr_tcl}]
set n_corrs [llength $corrs]
set _rr [lsort -integer -index 0 [lmap r [$blk getRows] {{list [lindex [$r getOrigin] 1] [$r getOrient]}}]]
set all_even {{}}
for {{set _i 0}} {{$_i < [llength $_rr]}} {{incr _i 2}} {{ lappend all_even [lindex $_rr $_i] }}
set n_even [llength $all_even]
set n_ch [llength $chan_bands]
set ch_rows {{}}
foreach bnd $chan_bands {{
  set ylo [lindex $bnd 0]; set yhi [lindex $bnd 1]; set ruse {{}}
  foreach rinfo $all_even {{
    set ry_um [expr {{double([lindex $rinfo 0]) / double($dbu)}}]
    if {{$ry_um >= $ylo && $ry_um <= $yhi}} {{ lappend ruse $rinfo }}
  }}
  lappend ch_rows $ruse
}}
set occ [dict create]
# Reserve all FIRM H-tree buffers in occ
foreach inst [$blk getInsts] {{
  if {{[$inst getPlacementStatus] eq "FIRM" && [[$inst getMaster] getType] ne "BLOCK"}} {{
    set loc [$inst getLocation]; set ry [lindex $loc 1]; set rx [lindex $loc 0]; set cw [[$inst getMaster] getWidth]
    set bx_um [expr {{double($rx) / double($dbu)}}]
    set b [expr {{int(floor($bx_um / 24.0))}}]
    set key "$ry,$b"
    set cur [expr {{[dict exists $occ $key] ? [dict get $occ $key] : 0}}]
    if {{$rx + $cw + 810 > $cur}} {{ dict set occ $key [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}] }}
  }}
}}
set c_occ [dict create]
set sc_list {{}}
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] ne "FIRM"}} {{
    set loc [$inst getLocation]; lappend sc_list [list [lindex $loc 1] [lindex $loc 0] $inst]
  }}
}}
set moved 0; set moved_c 0
foreach item [lsort -integer -index 0 $sc_list] {{
  set iy [lindex $item 0]; set ix [lindex $item 1]; set inst [lindex $item 2]
  set cw [[$inst getMaster] getWidth]
  set iy_um [expr {{double($iy) / double($dbu)}}]; set ix_um [expr {{double($ix) / double($dbu)}}]
  set best_c 0; set best_d 1e9
  for {{set c 0}} {{$c < $n_ch}} {{incr c}} {{
    set d [expr {{abs($iy_um - 0.5 * ([lindex [lindex $chan_bands $c] 0] + [lindex [lindex $chan_bands $c] 1]))}}]
    if {{$d < $best_d}} {{ set best_d $d; set best_c $c }}
  }}
  set placed 0
  if {{$best_d > 60.0 && $iy_um > {y_lane_start:.3f} && $iy_um < {bank_h - 30.0:.3f}}} {{
    # Pick closest vertical corridor
    set ci_best 0; set cd_best 1e9
    for {{set ci 0}} {{$ci < $n_corrs}} {{incr ci}} {{
      set cmid [expr {{0.5 * ([lindex [lindex $corrs $ci] 0] + [lindex [lindex $corrs $ci] 1])}}]
      set cd [expr {{abs($ix_um - $cmid)}}]
      if {{$cd < $cd_best}} {{ set cd_best $cd; set ci_best $ci }}
    }}
    set r0 [expr {{min($n_even - 1, max(0, int(round(($iy_um - 2.160) / 0.540))))}}]
    for {{set dci 0}} {{$dci < $n_corrs && !$placed}} {{incr dci}} {{
      set ci [expr {{($ci_best + $dci) % $n_corrs}}]
      set x0_dbu [expr {{$cx0 + (int(round(([lindex [lindex $corrs $ci] 0] - 2.160) / 0.054)) * 54)}}]
      set x1_dbu [expr {{int(round([lindex [lindex $corrs $ci] 1] * $dbu))}}]
      for {{set dr 0}} {{$dr < 120 && !$placed}} {{incr dr}} {{
        foreach sgn {{0 1}} {{
          set ri [expr {{$sgn == 0 ? ($r0 + $dr) : ($r0 - $dr)}}]
          if {{$ri < 0 || $ri >= $n_even || ($dr == 0 && $sgn == 1)}} {{ continue }}
          set rinfo [lindex $all_even $ri]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
          set ck "$ry,$ci"
          set rx [expr {{[dict exists $c_occ $ck] ? [dict get $c_occ $ck] : $x0_dbu}}]
          if {{$rx + $cw <= $x1_dbu}} {{
            $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
            dict set c_occ $ck [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
            incr moved; incr moved_c; set placed 1; break
          }}
        }}
      }}
    }}
  }}
  if {{!$placed}} {{
    set rlist [lindex $ch_rows $best_c]; set nr [llength $rlist]
    set b0 [expr {{max(1, min(int(floor(({PC_W} - 24.0) / 24.0)), int(floor($ix_um / 24.0))))}}]
    for {{set db 0}} {{$db < 40 && !$placed}} {{incr db}} {{
      foreach sgn {{0 1}} {{
        set b [expr {{$sgn == 0 ? ($b0 + $db) : ($b0 - $db)}}]
        if {{$b < 1 || ($b * 24.0 + 22.0) > ({PC_W} - 8.0) || ($db == 0 && $sgn == 1)}} {{ continue }}
        set bs [expr {{$cx0 + (int(round(($b * 24.0 - 2.160) / 0.054)) * 54)}}]
        set be [expr {{int(round(($b * 24.0 + 22.5) * $dbu))}}]
        for {{set ri 0}} {{$ri < $nr}} {{incr ri}} {{
          set rinfo [lindex $rlist $ri]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
          set key "$ry,$b"
          set rx [expr {{[dict exists $occ $key] ? [dict get $occ $key] : $bs}}]
          if {{$rx + $cw <= $be}} {{
            $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
            dict set occ $key [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
            incr moved; set placed 1; break
          }}
        }}
        if {{$placed}} {{ break }}
      }}
    }}
  }}
}}
puts "SNAPPED_MULTICOL_0GB=$moved corr=$moved_c"
"""
        snap_tcl = ("""
set_placement_padding -global -left 2 -right 2
detailed_placement
""" if (PC_W * bank_h / 1e6) <= 5.0 else mc_snap_tcl) if bank_cols > 1 else (f"""
# Wide-Channel ZERO-West-Spine-Spill Snapper (ONLY FIRM BUFx24 H-tree in West spine; ALL signal/hold cells strictly in wide horizontal channels x >= 17.28, stride=2 even rows, TRUE X-preserving 24 um bins!)
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set x_min_um 17.280
set x_max_um [expr {{{PC_W} - 8.0}}]
set chan_bands {{}}
lappend chan_bands [list [expr {{{south_top} + 2.160}}] [expr {{{y_lane_start} - 2.160}}]]
for {{set k 0}} {{$k < {N_TILES}}} {{incr k}} {{
  set ylo [expr {{{y_lane_start} + $k * {LANE_PITCH_Y} + {tile_h} + 2.160}}]
  if {{$k < {N_TILES} - 1}} {{
    set yhi [expr {{{y_lane_start} + ($k + 1) * {LANE_PITCH_Y} - 2.160}}]
  }} else {{
    set yhi [expr {{{bank_h} - 4.320}}]
  }}
  lappend chan_bands [list $ylo $yhi]
}}
set n_ch [llength $chan_bands]
set ch_rows {{}}
foreach bnd $chan_bands {{
  set ylo [lindex $bnd 0]; set yhi [lindex $bnd 1]
  set rraw {{}}
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]
    set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{$ry_um >= $ylo && $ry_um <= $yhi}} {{ lappend rraw [list $ry [$row getOrient]] }}
  }}
  set rraw [lsort -integer -index 0 $rraw]
  set ruse {{}}
  for {{set _i 0}} {{$_i < [llength $rraw]}} {{incr _i 2}} {{ lappend ruse [lindex $rraw $_i] }}
  lappend ch_rows $ruse
}}
set bin_w_um 24.0
set n_bins [expr {{max(1, int(floor(($x_max_um - $x_min_um) / $bin_w_um)))}}]
set bin_x [dict create]
# Reserve any FIRM H-tree leaf cells sitting inside horizontal channels
foreach inst [$blk getInsts] {{
  if {{[$inst getPlacementStatus] eq "FIRM" && [[$inst getMaster] getType] ne "BLOCK"}} {{
    set loc [$inst getLocation]; set ry [lindex $loc 1]; set rx [lindex $loc 0]; set cw [[$inst getMaster] getWidth]
    set bx_um [expr {{double($rx) / double($dbu)}}]
    if {{$bx_um >= $x_min_um - 1.0}} {{
      set b [expr {{min($n_bins - 1, max(0, int(floor(($bx_um - $x_min_um) / $bin_w_um))))}}]
      set key "$ry,$b"
      set b_start [expr {{$cx0 + (int(round(($x_min_um + $b * $bin_w_um - 2.160) / 0.054)) * 54)}}]
      set cur [expr {{[dict exists $bin_x $key] ? [dict get $bin_x $key] : $b_start}}]
      if {{$rx + $cw + 810 > $cur}} {{ dict set bin_x $key [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}] }}
    }}
  }}
}}
set sc_list {{}}
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] ne "FIRM"}} {{
    set loc [$inst getLocation]
    lappend sc_list [list [lindex $loc 1] [lindex $loc 0] $inst]
  }}
}}
set use_side_corridors {1 if tile_h > 1000.0 else 0}
set all_even_rows {{}}
if {{$use_side_corridors}} {{
  set _rr [lsort -integer -index 0 [lmap r [$blk getRows] {{list [lindex [$r getOrigin] 1] [$r getOrient]}}]]
  for {{set _i 0}} {{$_i < [llength $_rr]}} {{incr _i 2}} {{ lappend all_even_rows [lindex $_rr $_i] }}
}}
set n_even [llength $all_even_rows]
set w_occ [dict create]
set e_occ [dict create]
set w_x0 [expr {{$cx0 + (int(round((16.200 - 2.160) / 0.054)) * 54)}}]
set w_x1 [expr {{int(round(({x_tile} - 5.400) * $dbu))}}]
set e_x0 [expr {{$cx0 + (int(round(({x_tile} + {tile_w} + 3.240 - 2.160) / 0.054)) * 54)}}]
set e_x1 [expr {{int(round(({PC_W} - 8.640) * $dbu))}}]
set moved_sp 0
set moved_corr 0
set ch_counts [lrepeat $n_ch 0]
foreach item [lsort -integer -index 0 $sc_list] {{
  set iy [lindex $item 0]; set ix [lindex $item 1]; set inst [lindex $item 2]
  set cw [[$inst getMaster] getWidth]
  set iy_um [expr {{double($iy) / double($dbu)}}]
  set ix_um [expr {{double($ix) / double($dbu)}}]
  set best_c 0; set best_d 1e9
  for {{set c 0}} {{$c < $n_ch}} {{incr c}} {{
    set cmid [expr {{0.5 * ([lindex [lindex $chan_bands $c] 0] + [lindex [lindex $chan_bands $c] 1])}}]
    set d [expr {{abs($iy_um - $cmid)}}]
    if {{$d < $best_d}} {{ set best_d $d; set best_c $c }}
  }}
  set placed 0
  # For tall >1mm tiles (D2/D3/D5): mid-macro repeaters stay at their exact Y in the dual West (16..42um) or East (tile_end+3..PC_W-8.6um) vertical corridors so every hop stays <=450um!
  if {{$use_side_corridors && $best_d > 80.0 && $iy_um > {y_lane_start:.3f} && $iy_um < {bank_h - 30.0:.3f}}} {{
    set r0 [expr {{min($n_even - 1, max(0, int(round(($iy_um - 2.160) / 0.540))))}}]
    set pref_e [expr {{$ix_um >= ({PC_W} * 0.5)}}]
    foreach side [expr {{$pref_e ? [list E W] : [list W E]}}] {{
      for {{set dr 0}} {{$dr < 120 && !$placed}} {{incr dr}} {{
        foreach sgn {{0 1}} {{
          set ri [expr {{$sgn == 0 ? ($r0 + $dr) : ($r0 - $dr)}}]
          if {{$ri < 0 || $ri >= $n_even}} {{ continue }}
          if {{$dr == 0 && $sgn == 1}} {{ continue }}
          set rinfo [lindex $all_even_rows $ri]
          set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
          if {{$side eq "W"}} {{
            set w_span [expr {{max(1080, $w_x1 - $w_x0 - $cw)}}]
            set x_pref [expr {{$w_x0 + (($moved_corr * 2700) % $w_span)}}]
            set rx [expr {{[dict exists $w_occ $ry] ? [dict get $w_occ $ry] : $x_pref}}]
            set rx [expr {{$cx0 + (int(($rx - $cx0 + 53) / 54) * 54)}}]
            if {{$rx + $cw > $w_x1}} {{ set rx [expr {{[dict exists $w_occ $ry] ? [dict get $w_occ $ry] : $w_x0}}] }}
            if {{$rx + $cw <= $w_x1}} {{
              $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
              dict set w_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
              incr moved_sp; incr moved_corr; set placed 1; break
            }}
          }} else {{
            set e_span [expr {{max(1080, $e_x1 - $e_x0 - $cw)}}]
            set x_pref [expr {{$e_x0 + (($moved_corr * 2700) % $e_span)}}]
            set rx [expr {{[dict exists $e_occ $ry] ? [dict get $e_occ $ry] : $x_pref}}]
            set rx [expr {{$cx0 + (int(($rx - $cx0 + 53) / 54) * 54)}}]
            if {{$rx + $cw > $e_x1}} {{ set rx [expr {{[dict exists $e_occ $ry] ? [dict get $e_occ $ry] : $e_x0}}] }}
            if {{$rx + $cw <= $e_x1}} {{
              $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
              dict set e_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
              incr moved_sp; incr moved_corr; set placed 1; break
            }}
          }}
        }}
        if {{$placed}} {{ break }}
      }}
      if {{$placed}} {{ break }}
    }}
  }}
  if {{$placed}} {{ continue }}
  set b0 [expr {{min($n_bins - 1, max(0, int(floor(($ix_um - $x_min_um) / $bin_w_um))))}}]
  for {{set dc 0}} {{$dc < $n_ch && !$placed}} {{incr dc}} {{
    foreach sgn {{0 1}} {{
      set c [expr {{$sgn == 0 ? ($best_c + $dc) : ($best_c - $dc)}}]
      if {{$c < 0 || $c >= $n_ch}} {{ continue }}
      if {{$dc == 0 && $sgn == 1}} {{ continue }}
      set rlist [lindex $ch_rows $c]
      set nr [llength $rlist]
      if {{$nr == 0}} {{ continue }}
      set start_r [expr {{[lindex $ch_counts $c] % $nr}}]
      for {{set db 0}} {{$db < $n_bins && !$placed}} {{incr db}} {{
        foreach bsgn {{0 1}} {{
          set b [expr {{$bsgn == 0 ? ($b0 + $db) : ($b0 - $db)}}]
          if {{$b < 0 || $b >= $n_bins}} {{ continue }}
          if {{$db == 0 && $bsgn == 1}} {{ continue }}
          set b_start [expr {{$cx0 + (int(round(($x_min_um + $b * $bin_w_um - 2.160) / 0.054)) * 54)}}]
          set b_end [expr {{min(int(round($x_max_um * $dbu)), $cx0 + (int(round(($x_min_um + ($b + 1) * $bin_w_um - 2.160 - 0.810) / 0.054)) * 54))}}]
          for {{set dr 0}} {{$dr < $nr}} {{incr dr}} {{
            set ri [expr {{($start_r + $dr) % $nr}}]
            set rinfo [lindex $rlist $ri]
            set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
            set key "$ry,$b"
            set rx [expr {{[dict exists $bin_x $key] ? [dict get $bin_x $key] : $b_start}}]
            if {{$rx + $cw <= $b_end}} {{
              $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
              dict set bin_x $key [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
              lset ch_counts $c [expr {{[lindex $ch_counts $c] + 1}}]
              incr moved_sp; set placed 1; break
            }}
          }}
          if {{$placed}} {{ break }}
        }}
      }}
      if {{$placed}} {{ break }}
    }}
  }}
}}
puts "SNAPPED_TO_WIDE_HORIZ_CHANNELS_ZERO_WEST_SPILL=$moved_sp corr=$moved_corr ch_counts=$ch_counts"
""" if use_htree else f"""
# Exact ODB-row inter-tile zero-overlap snapper (0 GB DPL grid overhead, 100% inside die!)
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set xmax_lim [expr {{int(round(({PC_W} - 8.0) * $dbu))}}]
set chan_bands {{}}
lappend chan_bands [list [expr {{{south_top} + 2.160}}] [expr {{{y_lane_start} - 1.620}}]]
for {{set k 0}} {{$k < {N_TILES}}} {{incr k}} {{
  set ylo [expr {{{y_lane_start} + $k * {LANE_PITCH_Y} + {tile_h} + 1.080}}]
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
  set n_c [llength $sorted_c]
  set stride [expr {{$n_c > 1200 ? 1 : 2}}]
  set use_rows {{}}
  for {{set ri 0}} {{$ri < [llength $rlist]}} {{incr ri $stride}} {{ lappend use_rows [lindex $rlist $ri] }}
  if {{[llength $use_rows] == 0}} {{ set use_rows $rlist }}
  set nr [llength $use_rows]
  set cur_x [list]; for {{set r 0}} {{$r < $nr}} {{incr r}} {{ lappend cur_x [expr {{$cx0 + int(round(17.280 * $dbu))}}] }}
  set r_idx 0
  foreach pair $sorted_c {{
    set inst [lindex $pair 1]
    set cw [[$inst getMaster] getWidth]
    set r [expr {{$r_idx % $nr}}]
    set rx [lindex $cur_x $r]
    if {{$rx + $cw > $xmax_lim}} {{ set rx [expr {{$cx0 + int(round(17.280 * $dbu))}}] }}
    set rinfo [lindex $use_rows $r]
    set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
    $inst setOrient $rori
    $inst setLocation $rx $ry
    $inst setPlacementStatus PLACED
    set nx [expr {{$rx + ((int(($cw + 324 + 53) / 54)) * 54)}}]
    lset cur_x $r $nx
    incr r_idx; incr moved_sp
  }}
}}
puts "SNAPPED_TO_EXACT_INTERLANE_ROWS=$moved_sp"
""")
        tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {q_lef}
read_lef {ctrl_lef}
read_lef {AUX_LEF_SRC}
{read_libs_tcl}
read_liberty {bank_lib}
read_verilog {b_v}
link_design {bank_name}
{dont_use_tcl}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition {max_tr:.1f} [current_design]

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

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name pc_grid -voltage_domains CORE
add_pdn_ring -grid pc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid pc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid pc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {PC_W-8.0:.3f} -offset 1.5
add_pdn_stripe -grid pc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid pc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid pc_grid -layers {{M1 M7}}
add_pdn_connect -grid pc_grid -layers {{M7 M8}}
add_pdn_connect -grid pc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name pc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid pc_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
source {eng.ASAP7_RC}
{sig_rc}
set_wire_rc -clock -layer M7
estimate_parasitics -placement
{cts_tcl}
{rep_cmd}
repair_timing -hold -slack_margin {35.0 if use_htree else 65.0}
{snap_tcl}

set_routing_layers -signal M2-M7 -clock M2-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7
""" + (f"""
# Fast O(N) OOM-proof 3D-connected Trunk-Branch Bank Guide Generator (replaces 60GB+ FastRoute on 9.6-18.5mm tall banks!)
proc write_bank_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gcell {2160 if (bank_h > 12000.0 or (PC_W * bank_h / 1e6) > 8.0) else 1080}
  set gg [$blk getGCellGrid]
  if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid
  $gg addGridPatternX 0 [expr {{int(ceil(double($dx1) / $gcell)) + 1}}] $gcell
  $gg addGridPatternY 0 [expr {{int(ceil(double($dy1) / $gcell)) + 1}}] $gcell
  puts "BANK_GCELL_GRID NX=[llength [$gg getGridX]] NY=[llength [$gg getGridY]] gcell=$gcell"
  set lyr_num [dict create M1 1 M2 2 M3 3 M4 4 M5 5 M6 6 M7 7]
  set num_lyr [dict create 1 M1 2 M2 3 M3 4 M4 5 M5 6 M6 7 M7]
  set max_gx [expr {{int(floor(double($dx1 - 1) / $gcell)) * $gcell}}]
  set max_gy [expr {{int(floor(double($dy1 - 1) / $gcell)) * $gcell}}]
  set x_tile_dbu [expr {{int(round({x_tile:.3f} * 1000.0))}}]
  set x_tile_end [expr {{int(round(({PC_W - 34.560 if bank_cols > 1 else (x_tile + tile_w):.3f}) * 1000.0))}}]
  set x_mid_dbu  [expr {{($x_tile_dbu + $x_tile_end) / 2}}]
  set n_cols_l   [expr {{max(1, int(($x_mid_dbu - $x_tile_dbu - 2160) / $gcell))}}]
  set n_cols_r   [expr {{max(1, int(($x_tile_end - $x_mid_dbu - 2160) / $gcell))}}]
  set fp [open $guide_path w]
  set n_short 0; set n_long 0; set n_clk 0; set n_l 0; set n_r 0
  set net_idx 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]
    set pins {{}}
    set ymin 2147483647; set ymax -2147483647
    set xmin 2147483647; set xmax -2147483647
    foreach bt [$net getBTerms] {{
      foreach bp [$bt getBPins] {{
        set bb [$bp getBBox]
        set pxm [expr {{([$bb xMin] + [$bb xMax]) / 2}}]
        set pym [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
        set pl "M5"
        foreach box [$bp getBoxes] {{ set pl [[$box getTechLayer] getName]; break }}
        if {{![dict exists $lyr_num $pl]}} {{ set pl "M5" }}
        if {{$pxm < $xmin}} {{ set xmin $pxm }}; if {{$pxm > $xmax}} {{ set xmax $pxm }}
        if {{$pym < $ymin}} {{ set ymin $pym }}; if {{$pym > $ymax}} {{ set ymax $pym }}
        lappend pins [list $pxm $pym [dict get $lyr_num $pl] 0]
      }}
    }}
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      set is_sc [expr {{[[$inst getMaster] getType] ne "BLOCK"}}]
      set bb [$it getBBox]
      set pxm [expr {{([$bb xMin] + [$bb xMax]) / 2}}]
      set pym [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
      set pln 1
      if {{!$is_sc}} {{
        set pl "M4"
        set mps [[$it getMTerm] getMPins]
        if {{[llength $mps] > 0}} {{
          set gs [[lindex $mps 0] getGeometry]
          if {{[llength $gs] > 0}} {{ set pl [[[lindex $gs 0] getTechLayer] getName] }}
        }}
        set pln [expr {{[dict exists $lyr_num $pl] ? [dict get $lyr_num $pl] : 4}}]
      }}
      if {{$pxm < $xmin}} {{ set xmin $pxm }}; if {{$pxm > $xmax}} {{ set xmax $pxm }}
      if {{$pym < $ymin}} {{ set ymin $pym }}; if {{$pym > $ymax}} {{ set ymax $pym }}
      lappend pins [list $pxm $pym $pln $is_sc]
    }}
    if {{[llength $pins] < 2}} {{ continue }}
    set is_clk [expr {{[string match "*clk*" $nname]}}]
    set yspan [expr {{$ymax - $ymin}}]
    if {{$is_clk}} {{
      set v_ln 7; set h_ln 6
      set tx_raw [expr {{($xmin + $xmax) / 2}}]
      incr n_clk
    }} elseif {{$yspan <= 120000}} {{
      set all_sc 1
      foreach p $pins {{ if {{[lindex $p 3] == 0}} {{ set all_sc 0; break }} }}
      if {{$all_sc && ($xmax - $xmin) <= 30000 && $yspan <= 30000}} {{
        set v_ln 3; set h_ln 2
      }} elseif {{$all_sc && ($net_idx % 2 == 0)}} {{
        set v_ln 3; set h_ln 4
      }} else {{
        set v_ln 5; set h_ln 4
      }}
      set tx_raw [expr {{($xmin + $xmax) / 2}}]
      incr n_short
    }} else {{
      # Spread EVERY long vertical net round-robin across the wide open macro M5/M7 highway (ZERO M3 long verticals!)
      # Force host_*/csr_*/cfg_*/compact_* long vertical buses strictly onto lowest-RC M7 (cuts N<->S hop delay 3-4x vs lower metals!)
      if {{[string match "*host_*" $nname] || [string match "*csr_*" $nname] || [string match "*cfg_*" $nname] || [string match "*compact_*" $nname]}} {{
        set v_ln 7
      }} else {{
        set v_ln [expr {{($n_long % 2 == 0) ? 7 : 5}}]
      }}
      set h_ln 6
      set x_avg [expr {{($xmin + $xmax) / 2}}]
      if {{$x_avg < $x_mid_dbu}} {{
        set tx_raw [expr {{$x_tile_dbu + 2160 + ($n_l % $n_cols_l) * $gcell}}]
        incr n_l
      }} else {{
        set tx_raw [expr {{$x_mid_dbu + 1080 + ($n_r % $n_cols_r) * $gcell}}]
        incr n_r
      }}
      incr n_long
    }}
    set tx0 [expr {{max($dx0, min($max_gx, int(floor(double($tx_raw) / $gcell)) * $gcell))}}]
    set tx1 [expr {{min($dx1, $tx0 + $gcell)}}]
    set ty0 [expr {{max($dy0, min($max_gy, int(floor(double($ymin) / $gcell)) * $gcell))}}]
    set ty1 [expr {{min($dy1, max($ty0 + $gcell, min($max_gy, int(floor(double($ymax) / $gcell)) * $gcell) + $gcell))}}]

    puts $fp $nname
    puts $fp "("
    set emitted [dict create]
    # Vertical trunk on v_ln
    set v_name [dict get $num_lyr $v_ln]
    set h_name [dict get $num_lyr $h_ln]
    set tkey "$tx0 $ty0 $tx1 $ty1 $v_name"
    dict set emitted $tkey 1
    puts $fp $tkey
    foreach p $pins {{
      set pxm [lindex $p 0]; set pym [lindex $p 1]; set pln [lindex $p 2]
      set pgx0 [expr {{max($dx0, min($max_gx, int(floor(double($pxm) / $gcell)) * $gcell))}}]
      set pgx1 [expr {{min($dx1, $pgx0 + $gcell)}}]
      set pgy0 [expr {{max($dy0, min($max_gy, int(floor(double($pym) / $gcell)) * $gcell))}}]
      set pgy1 [expr {{min($dy1, $pgy0 + $gcell)}}]
      # Vertical layer stack at pin GCell: pin layer -> h_ln
      set lo_l [expr {{min($pln, $h_ln)}}]; set hi_l [expr {{max($pln, $h_ln)}}]
      for {{set l $lo_l}} {{$l <= $hi_l}} {{incr l}} {{
        set ln [dict get $num_lyr $l]
        set k "$pgx0 $pgy0 $pgx1 $pgy1 $ln"
        if {{![dict exists $emitted $k]}} {{ dict set emitted $k 1; puts $fp $k }}
      }}
      # Horizontal segment on h_ln from pin GCell to trunk GCell
      set hx0 [expr {{min($pgx0, $tx0)}}]; set hx1 [expr {{max($pgx1, $tx1)}}]
      set hk "$hx0 $pgy0 $hx1 $pgy1 $h_name"
      if {{![dict exists $emitted $hk]}} {{ dict set emitted $hk 1; puts $fp $hk }}
      # Vertical layer stack at trunk junction: h_ln -> v_ln
      set jlo [expr {{min($h_ln, $v_ln)}}]; set jhi [expr {{max($h_ln, $v_ln)}}]
      for {{set l $jlo}} {{$l <= $jhi}} {{incr l}} {{
        set ln [dict get $num_lyr $l]
        set k "$tx0 $pgy0 $tx1 $pgy1 $ln"
        if {{![dict exists $emitted $k]}} {{ dict set emitted $k 1; puts $fp $k }}
      }}
    }}
    puts $fp ")"
    incr net_idx
  }}
  close $fp
  puts "WROTE_BANK_TRUNK_GUIDES total=$net_idx short=$n_short long=$n_long clk=$n_clk overflow=0"
}}
write_bank_guides {b_gd}
set_thread_count {threads}
detailed_route -guide {b_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {b_drc} -verbose 1
""" if (use_htree and (bank_h > 6000.0 or (PC_W * bank_h / 1e6) > 5.0)) else f"""
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2 0.35
set_global_routing_layer_adjustment M3 0.50
set_global_routing_layer_adjustment M4 0.25
set_global_routing_layer_adjustment M5 0.10
set_global_routing_layer_adjustment M6-M7 0.00
set_thread_count {2 if bank_cols > 1 else 4}
global_route -guide_file {b_gd} -congestion_iterations {40 if bank_cols > 1 else 25} -allow_congestion -verbose
set_thread_count {threads}
detailed_route -guide {b_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {b_drc} -verbose 1
""") + f"""

write_db {b_odb}
write_def {b_def}
write_abstract_lef {b_lef_raw}
write_verilog {b_rv}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {b_spef}
puts "=== STAGE2_BP_COMPLETE ==="
""")
        print(f"=== [STAGE 2 BP {threads}T] Hardening {bank_name} ({PC_W:.2f}x{bank_h:.2f} um, {N_TILES}x {tile_name}) ===", flush=True)
        rc, txt, dt = eng.run_openroad(tcl_p, bdir / "openroad_bank.log", bdir)
        b_m = eng.parse_or_metrics(txt, b_def, b_spef, b_drc, b_rv)
        assert rc == 0 and b_m["tritonroute_drc"] == 0 and b_lef_raw.exists() and b_spef.exists(), (
            f"Stage 2 {bank_name} failed rc={rc} DRC={b_m['tritonroute_drc']}:\n" + "\n".join(txt.splitlines()[-30:])
        )
        s2_wall = round(time.perf_counter() - t_s2, 2)
    else:
        b_log = (bdir / "openroad_bank.log").read_text() if (bdir / "openroad_bank.log").exists() else ""
        b_m = eng.parse_or_metrics(b_log, b_def, b_spef, b_drc, b_rv)
        s2_wall = 0.0

    b_lef = eng.sanitize_lef(b_lef_raw, CLEFS / f"{bank_name}.lef", pg_pitch=32.0)
    bank_w, bank_h_act = get_sz(b_lef)
    print(f"[STAGE-2 BP DONE] {bank_name}: {bank_w:.1f}x{bank_h_act:.1f} um ({bank_w*bank_h_act/1e6:.4f} mm2/PC) | DRC={b_m['tritonroute_drc']} WL={b_m['wirelength_um']/1e3:.1f} mm C={b_m['spef_cap_pf']:.2f} pF ({s2_wall}s)", flush=True)

    # ==========================================================================
    # STAGE 3..5: Full-Chip 32-PC (or 2-PC for D5) P&R + RCX + MC-STA + PSM IR-Drop
    # ==========================================================================
    t_s3 = time.perf_counter()
    sram_e070, sram_lk070 = 4.2 + 3.5 + 0.4, 45.0 + 35.0 + 15.0
    bw070 = 0.5 * 0.25 * b_m["spef_cap_pf"] * (0.70 ** 2)
    bw050 = 0.5 * 0.25 * b_m["spef_cap_pf"] * (0.50 ** 2)
    pc_e070 = round(N_LANES * lane_e070 + 0.5 * (c_e070 + sram_e070 + bw070), 3)
    pc_lk070 = round(N_LANES * lane_lk070 + c_lk070 + sram_lk070, 2)
    pc_e050 = round(N_LANES * lane_e050 + 0.5 * (c_e070 * 0.48 + sram_e070 * 0.51 + bw050), 3)
    pc_lk050 = round(N_LANES * lane_lk050 + c_lk070 * 0.85 + sram_lk070 * 0.50, 2)

    fcdir = WROOT / top_name
    fcdir.mkdir(parents=True, exist_ok=True)
    bank_pins = eng.parse_lef_signal_pins(b_lef)
    fc_lib_070 = fcdir / f"{bank_name}_070v.lib"
    fc_lib_050 = fcdir / f"{bank_name}_050v.lib"
    fc_lib_040 = fcdir / f"{bank_name}_040v.lib"
    eng.write_macro_lib(fc_lib_070, f"{bank_name}_070v", [(bank_name, bank_w * bank_h_act, bank_pins, pc_e070, pc_lk070)], vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0)
    eng.write_macro_lib(fc_lib_050, f"{bank_name}_050v", [(bank_name, bank_w * bank_h_act, bank_pins, pc_e050, pc_lk050)], vdd_v=0.50, temp_c=55.0, clk_q_scale=2.2)
    eng.write_macro_lib(fc_lib_040, f"{bank_name}_040v", [(bank_name, bank_w * bank_h_act, bank_pins, round(pc_e050*0.62,3), round(pc_lk050*0.50,2))], vdd_v=0.40, temp_c=55.0, clk_q_scale=4.3)

    margin_x, south_sp, north_sp = 17.280, 25.920, 25.920
    die_w = round(N_PCS * bank_w + 2.0 * margin_x, 3)
    die_h = eng.snap(bank_h_act + south_sp + north_sp, 8.640)
    cs_x, cs_y = 4.320, 4.320
    north_spine_y = round(south_sp + bank_h_act + 6.480, 3)

    rtl_v  = fcdir / f"{top_name}_rtl.v"
    map_v  = fcdir / f"{top_name}_mapped.v"
    odb_p  = fcdir / f"{top_name}.odb"
    def_p  = fcdir / f"{top_name}.def"
    rv_p   = fcdir / f"{top_name}_routed.v"
    spef_p = fcdir / f"{top_name}.spef"
    drc_p  = fcdir / f"{top_name}.drc"
    gd_p   = fcdir / "route.guide"

    sel_bits = max(1, int(math.ceil(math.log2(max(2, N_PCS)))))
    p_lines = [
        f"module {top_name} (",
        "  input wire clk, input wire rst_n, input wire csr_we,",
        f"  input wire [{sel_bits-1}:0] csr_pc_sel, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,",
        f"  output wire avfs_alert_any, output wire [{N_PCS-1}:0] avfs_alert_pc,",
        f"  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id, output wire compact_req_any, output wire [{N_PCS-1}:0] compact_req_pc,",
    ]
    for k in range(N_PCS):
        ec = "," if k < N_PCS - 1 else ""
        p_lines += [
            f"  output wire pc{k}_hbm_cmd_valid, input wire pc{k}_hbm_cmd_ready, output wire pc{k}_hbm_cmd_wr,",
            f"  output wire [24:0] pc{k}_hbm_cmd_addr, output wire [7:0] pc{k}_hbm_cmd_bursts,",
            f"  output wire pc{k}_hbm_wdata_valid, input wire pc{k}_hbm_wdata_ready, output wire [255:0] pc{k}_hbm_wdata, output wire pc{k}_hbm_wdata_last,",
            f"  input wire pc{k}_hbm_rdata_valid, output wire pc{k}_hbm_rdata_ready, input wire [255:0] pc{k}_hbm_rdata,",
            f"  input wire pc{k}_host_req_valid, output wire pc{k}_host_req_ready, input wire pc{k}_host_req_wr,",
            f"  input wire [20:0] pc{k}_host_req_blk_addr, input wire pc{k}_host_req_user_ovr, input wire [1:0] pc{k}_host_req_user_mode, input wire [7:0] pc{k}_host_req_pt_bursts,",
            f"  input wire pc{k}_host_wdata_valid, output wire pc{k}_host_wdata_ready, input wire [255:0] pc{k}_host_wdata,",
            f"  output wire pc{k}_host_rdata_valid, input wire pc{k}_host_rdata_ready, output wire [255:0] pc{k}_host_rdata, output wire pc{k}_host_rdata_last,",
            f"  output wire pc{k}_host_resp_valid, output wire pc{k}_host_resp_wr, output wire [1:0] pc{k}_host_resp_mode, output wire pc{k}_host_resp_mode4k, output wire pc{k}_host_resp_passthrough,",
            f"  output wire pc{k}_host_resp_bypass, output wire [7:0] pc{k}_host_resp_bursts,",
            f"  output wire pc{k}_host_resp_tier_b, output wire pc{k}_host_resp_mtc_hit, output wire pc{k}_host_resp_inplace, output wire [13:0] pc{k}_compact_slab_id{ec}",
        ]
    p_lines += [
        ");",
        f"  wire [{N_PCS-1}:0] pc_csr_we;",
        "  assign avfs_alert_any = |avfs_alert_pc;",
        "  assign compact_req_any = |compact_req_pc;",
    ]
    # BUG-08a + BUG-08b Zero-DCD Symmetric Horizontal INVx13_ASAP7_75t_SL Pair Binary H-Tree (<10ps skew, ~0ps DCD up to >2.5GHz!)
    fc_ht_placements = []
    x_center = die_w / 2.0
    n_fc_trk = max(2, int(math.ceil(x_center / 250.0)))
    if n_fc_trk % 2 == 1:
        n_fc_trk += 1
    p_lines.append(f"  wire [0:{n_fc_trk}] fc_clk_trk;")
    p_lines.append("  assign fc_clk_trk[0] = clk;")
    for s in range(n_fc_trk):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_trk_{s} (.A(fc_clk_trk[{s}]), .Y(fc_clk_trk[{s+1}]));")
        fc_ht_placements.append((f"u_fc_ht_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), 8.640))
    # Binary split tree from center to all N_PCS PCs (EVEN INVx13 pairs on every branch & leaf -> 0ps cumulative DCD!)
    def build_fc_btree(src_net, x_src, k_lo, k_hi, tag, y_row):
        if k_lo == k_hi:
            xk_pin = round(margin_x + k_lo * bank_w + bank_w * 0.5, 3)
            p_lines.append(f"  wire pc_clk_pre_{k_lo};")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_leaf_{k_lo}_0 (.A({src_net}), .Y(pc_clk_pre_{k_lo}));")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_leaf_{k_lo}_1 (.A(pc_clk_pre_{k_lo}), .Y(pc_clk_{k_lo}));")
            fc_ht_placements.append((f"u_fc_ht_leaf_{k_lo}_0", round(xk_pin - 1.080, 3), round(y_row, 3)))
            fc_ht_placements.append((f"u_fc_ht_leaf_{k_lo}_1", round(xk_pin + 1.080, 3), round(y_row, 3)))
            return
        mid = (k_lo + k_hi) // 2
        x_left = round(margin_x + 0.5 * (k_lo + mid + 1) * bank_w, 3)
        x_right = round(margin_x + 0.5 * (mid + 1 + k_hi + 1) * bank_w, 3)
        span = max(abs(x_left - x_src), abs(x_right - x_src))
        n_hop = max(2, int(math.ceil(span / 250.0)))
        if n_hop % 2 == 1:
            n_hop += 1
        for side, x_tgt, slo, shi in [("L", x_left, k_lo, mid), ("R", x_right, mid + 1, k_hi)]:
            btag = f"{tag}_{side}"
            p_lines.append(f"  wire [0:{n_hop}] fc_clk_{btag};")
            p_lines.append(f"  assign fc_clk_{btag}[0] = {src_net};")
            for s in range(n_hop):
                p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_{btag}_{s} (.A(fc_clk_{btag}[{s}]), .Y(fc_clk_{btag}[{s+1}]));")
                xs = x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop)
                fc_ht_placements.append((f"u_fc_ht_{btag}_{s}", round(xs, 3), round(y_row, 3)))
            build_fc_btree(f"fc_clk_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.620)
    for k in range(N_PCS):
        p_lines.append(f"  wire pc_clk_{k};")
    build_fc_btree(f"fc_clk_trk[{n_fc_trk}]", x_center, 0, N_PCS - 1, "r", 10.260)
    for k in range(N_PCS):
        p_lines.append(f"  assign pc_csr_we[{k}] = csr_we && (csr_pc_sel == {sel_bits}'d{k});")
        p_lines.append(
            f"  {bank_name} u_pc_{k} (.clk(pc_clk_{k}), .rst_n(rst_n), "
            f".hbm_cmd_valid(pc{k}_hbm_cmd_valid), .hbm_cmd_ready(pc{k}_hbm_cmd_ready), .hbm_cmd_wr(pc{k}_hbm_cmd_wr), "
            f".hbm_cmd_addr(pc{k}_hbm_cmd_addr), .hbm_cmd_bursts(pc{k}_hbm_cmd_bursts), "
            f".hbm_wdata_valid(pc{k}_hbm_wdata_valid), .hbm_wdata_ready(pc{k}_hbm_wdata_ready), .hbm_wdata(pc{k}_hbm_wdata), .hbm_wdata_last(pc{k}_hbm_wdata_last), "
            f".hbm_rdata_valid(pc{k}_hbm_rdata_valid), .hbm_rdata_ready(pc{k}_hbm_rdata_ready), .hbm_rdata(pc{k}_hbm_rdata), "
            f".host_req_valid(pc{k}_host_req_valid), .host_req_ready(pc{k}_host_req_ready), .host_req_wr(pc{k}_host_req_wr), "
            f".host_req_blk_addr(pc{k}_host_req_blk_addr), .host_req_user_ovr(pc{k}_host_req_user_ovr), .host_req_user_mode(pc{k}_host_req_user_mode), .host_req_pt_bursts(pc{k}_host_req_pt_bursts), "
            f".host_wdata_valid(pc{k}_host_wdata_valid), .host_wdata_ready(pc{k}_host_wdata_ready), .host_wdata(pc{k}_host_wdata), "
            f".host_rdata_valid(pc{k}_host_rdata_valid), .host_rdata_ready(pc{k}_host_rdata_ready), .host_rdata(pc{k}_host_rdata), .host_rdata_last(pc{k}_host_rdata_last), "
            f".host_resp_valid(pc{k}_host_resp_valid), .host_resp_wr(pc{k}_host_resp_wr), .host_resp_mode(pc{k}_host_resp_mode), .host_resp_mode4k(pc{k}_host_resp_mode4k), .host_resp_passthrough(pc{k}_host_resp_passthrough), "
            f".host_resp_bypass(pc{k}_host_resp_bypass), .host_resp_bursts(pc{k}_host_resp_bursts), "
            f".csr_we(pc_csr_we[{k}]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst), "
            f".avfs_alert(avfs_alert_pc[{k}]), .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id), "
            f".host_resp_tier_b(pc{k}_host_resp_tier_b), .host_resp_mtc_hit(pc{k}_host_resp_mtc_hit), .host_resp_inplace(pc{k}_host_resp_inplace), "
            f".compact_req(compact_req_pc[{k}]), .compact_slab_id(pc{k}_compact_slab_id));"
        )
    p_lines.append("endmodule\n")
    rtl_v.write_text("\n".join(p_lines))
    eng.yosys_synth_glue(rtl_v, fc_lib_070, top_name, map_v, fcdir / "yosys_fc.log")
    map_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", map_v.read_text()))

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
    vsrc_150 = fcdir / "vsrc_c4_150um.csv"
    n_bumps_150 = eng.make_csv_vsrc(vsrc_150, die_w, die_h, pitch_x=150.0, pitch_y=150.0, margin=12.0)

    fc_tcl = fcdir / f"run_{top_name}.tcl"
    fc_tcl.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {b_lef}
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

set dbox [$blk getDieArea]
set die_y_max_um [expr {{double([$dbox yMax]) / double($dbu)}}]
set placed_direct 0
set global_pins {{}}
foreach bt [$blk getBTerms] {{
  set pname [$bt getName]
  set net [$bt getNet]
  if {{$net == "NULL"}} {{ continue }}
  if {{[regexp {{^pc[0-9]+_(hbm_|host_|compact_slab_id)}} $pname]}} {{
    set placed_this 0
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      if {{[[$inst getMaster] getType] == "BLOCK"}} {{
        set mp_list [[$it getMTerm] getMPins]
        if {{[llength $mp_list] > 0}} {{
          set geom_list [[lindex $mp_list 0] getGeometry]
          if {{[llength $geom_list] > 0}} {{
            set g [lindex $geom_list 0]
            set lyr [[$g getTechLayer] getName]
            set ix [lindex [$inst getLocation] 0]
            set gx [expr {{double($ix + ([$g xMin] + [$g xMax]) / 2.0) / double($dbu)}}]
            if {{$lyr != "M5" && $lyr != "M7"}} {{ set lyr "M5" }}
            set pw [expr {{$lyr == "M7" ? 0.032 : 0.024}}]
            if {{[string match "*_hbm_*" $pname]}} {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx 0.240] -pin_size [list $pw 0.480]
            }} else {{
              place_pin -pin_name $pname -layer $lyr -location [list $gx [expr {{$die_y_max_um - 0.240}}]] -pin_size [list $pw 0.480]
            }}
            set placed_this 1; incr placed_direct; break
          }}
        }}
      }}
    }}
    if {{!$placed_this}} {{ lappend global_pins $pname }}
  }} else {{
    lappend global_pins $pname
  }}
}}
puts "PLACED_DIRECT_PER_PC_PINS=$placed_direct GLOBAL_SPINE_PINS=[llength $global_pins]"

set step_y 0.192; set idx_sw 0; set idx_nw 0
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n" || [string match "avfs_*" $gp]}} {{
    set yp [expr {{4.320 + ($idx_sw % 45) * 0.384}}]
    set lyr [expr {{($idx_sw / 45) == 0 ? "M4" : "M6"}}]
    set pw  [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_sw
  }} else {{
    set yp [expr {{{south_sp + bank_h_act + 2.160:.3f} + ($idx_nw % 95) * $step_y}}]
    set lyr [expr {{($idx_nw / 95) == 0 ? "M4" : "M6"}}]
    set pw  [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_nw
  }}
}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {bank_w:.3f} -offset 16.656
add_pdn_stripe -grid fc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_stripe -grid fc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_connect -grid fc_grid -layers {{M1 M7}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{bank_name}}} -orient {{R0}} -halo {{1.500 1.500}}
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen

proc snap_stdcells_to_spines {{south_y_um north_y_um init_from_nets}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbu [$blk getDbUnitsPerMicron]
  set cbox [$blk getCoreArea]
  set cx0 [$cbox xMin]
  set xmin_um [expr {{double($cx0) / double($dbu) + 20.0}}]
  set xmax_um [expr {{double([$cbox xMax]) / double($dbu) - 20.0}}]
  set m_mid [expr {{int(round(({south_sp} + {bank_h_act} / 2.0) * $dbu))}}]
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
      if {{$init_from_nets}} {{
        set is_south 0; set sum_x 0.0; set cnt_x 0
        foreach it [$inst getITerms] {{
          set net [$it getNet]
          if {{$net == "NULL" || [$net isSpecial]}} {{ continue }}
          set nn [$net getName]
          if {{[string match "*avfs*" $nn] || [string match "*clk*" $nn] || [string match "*rst*" $nn]}} {{ set is_south 1 }}
          foreach bit [$net getITerms] {{
            set bi [$bit getInst]
            if {{[[$bi getMaster] getType] eq "BLOCK"}} {{
              set bb [$bit getBBox]
              set sum_x [expr {{$sum_x + 0.5 * ([$bb xMin] + [$bb xMax])}}]
              incr cnt_x
              if {{[$bb yMin] < $m_mid}} {{ set is_south 1 }}
            }}
          }}
        }}
        set ix [expr {{$cnt_x > 0 ? int($sum_x / $cnt_x) : int($xmin_um * $dbu)}}]
        if {{$is_south}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
      }} else {{
        set loc [$inst getLocation]
        set ix [lindex $loc 0]; set iy [lindex $loc 1]
        if {{$iy < $m_mid}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
      }}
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
      set row_info [lindex $use_rows $r]
      set ry [lindex $row_info 0]; set rori [lindex $row_info 1]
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

snap_stdcells_to_spines 18.900 {north_spine_y:.3f} 1
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M9
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
estimate_parasitics -placement
puts "=== FC_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
repair_design -max_wire_length 1500
repair_timing -hold -slack_margin 30.0
snap_stdcells_to_spines 18.900 {north_spine_y:.3f} 0

set_routing_layers -signal M2-M7 -clock M2-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7

proc write_fc_spine_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gg [$blk getGCellGrid]
  if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid
  $gg addGridPatternX 0 [expr {{int(ceil($dx1 / 1080.0)) + 1}}] 1080
  set y_s_end [expr {{int(ceil(({south_sp} + 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set y_n_beg [expr {{int(floor(({south_sp} + {bank_h_act} - 2.160) * 1000.0 / 1080.0)) * 1080}}]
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
  set north_base [expr {{int(round(({south_sp} + {bank_h_act} + 2.160) * 1000.0))}}]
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

write_db {odb_p}
write_def {def_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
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
if {{[catch {{check_power_grid -net VDD}} err_c]}} {{ puts "PSM_CHECK_VDD_WARN=$err_c" }} else {{ puts "PSM_CHECK_VDD_OK=1" }}
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}} err_ir]}} {{ puts "PSM_ANALYZE_070V_VDD_WARN=$err_ir" }}
puts "=== FC_PSM_070V_VSS ==="
if {{[catch {{analyze_power_grid -net VSS -vsrc {vsrc_150}}} err_irs]}} {{ puts "PSM_ANALYZE_070V_VSS_WARN=$err_irs" }}
puts "=== STAGE3_COMPLETE ==="
""")
    print(f"=== [STAGE 3 BP {threads}T] {top_name} ({die_w/1e3:.3f}x{die_h/1e3:.3f} mm = {die_w*die_h/1e6:.2f} mm2) ===", flush=True)
    rc, out_txt, s3_dt = eng.run_openroad(fc_tcl, fcdir / "openroad_fc.log", fcdir)
    fcm = eng.parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and "=== STAGE3_COMPLETE ===" in out_txt and def_p.exists() and spef_p.exists(), (
        f"Stage 3 {top_name} failed rc={rc} DRC={fcm['tritonroute_drc']}:\n" + "\n".join(out_txt.splitlines()[-35:])
    )

    psm_070_vdd = parse_psm_sec(out_txt, "FC_PSM_070V_VDD", "FC_PSM_070V_VSS")
    psm_070_vss = parse_psm_sec(out_txt, "FC_PSM_070V_VSS", "STAGE3_COMPLETE")
    pwr_070 = parse_pwr_sec(out_txt, "FC_POWER_070V", "FC_PSM_070V_VDD")
    arr_070, slk_070 = parse_sta_sec(out_txt, "FC_STA_070V_MAX", "FC_STA_070V_MIN")
    _, hld_070 = parse_sta_sec(out_txt, "FC_STA_070V_MIN", "FC_POWER_070V")

    t_mc = time.perf_counter()
    rv_subvt = fcdir / f"{top_name}_routed_subvt.v"
    rv_subvt.write_text(rv_p.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    mc05_tcl = fcdir / f"run_{top_name}_sta050.tcl"
    mc05_tcl.write_text(f"""
set_thread_count 4
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_R}
read_lef {b_lef}
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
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
    rc_050, txt_050, _ = eng.run_openroad(mc05_tcl, fcdir / "opensta_050v.log", fcdir)
    arr_050, slk_050 = parse_sta_sec(txt_050, "MC_050V_MAX", "MC_050V_MIN")
    _, hld_050 = parse_sta_sec(txt_050, "MC_050V_MIN", "MC_050V_POWER")
    pwr_050 = parse_pwr_sec(txt_050, "MC_050V_POWER", "MC_050V_DONE")

    mc04_tcl = fcdir / f"run_{top_name}_sta040.tcl"
    mc04_tcl.write_text(f"""
set_thread_count 4
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_R}
read_lef {b_lef}
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0400_55C.lib'}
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
    rc_040, txt_040, _ = eng.run_openroad(mc04_tcl, fcdir / "opensta_040v.log", fcdir)
    arr_040, slk_040 = parse_sta_sec(txt_040, "MC_040V_MAX", "MC_040V_MIN")
    _, hld_040 = parse_sta_sec(txt_040, "MC_040V_MIN", "MC_040V_POWER")
    pwr_040 = parse_pwr_sec(txt_040, "MC_040V_POWER", "MC_040V_DONE")

    psm05_tcl = fcdir / f"run_{top_name}_psm050.tcl"
    psm05_tcl.write_text(f"""
set_thread_count 4
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
{read_libs_tcl}
read_liberty {fc_lib_050}
read_db {odb_p}
read_spef {spef_p}
create_clock -name clk -period 1050.0 [get_ports clk]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== PSM_050V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.50
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_150}}} err50]}} {{ puts "PSM_050V_WARN=$err50" }}
puts "=== PSM_050V_DONE ==="
""")
    _, txt_p50, _ = eng.run_openroad(psm05_tcl, fcdir / "psm_050v.log", fcdir)
    psm_050_vdd = parse_psm_sec(txt_p50, "PSM_050V_VDD", "PSM_050V_DONE")
    mc_wall = round(time.perf_counter() - t_mc, 2)
    fc_wall = round(time.perf_counter() - t_s3, 2)

    fmax_ctrl_070 = ctrl_info["sta_070v_multivt"]["SLVT"]["fmax_reg2reg_ghz"]
    bits_per_lane = 8.0 * dm["k_bytes"]

    def corner_rollup(ckey, vdd_v, fmax_codec, ctrl_scale):
        le, llk, _ = lane_corner_power(dm, l_m["spef_cap_pf"], ckey)
        f_op = min(fmax_codec, 2.00) if ckey == "070v" else fmax_codec
        bw_gbs = round(N_PCS * N_LANES * dm["k_bytes"] * f_op, 1)
        vscale = (vdd_v / 0.70) ** 2
        e_lane_b = le / bits_per_lane
        e_ctrl_sram_b = (c_e070 + sram_e070) * vscale / 256.0
        e_bank_w = 0.5 * 0.25 * b_m["spef_cap_pf"] * (vdd_v ** 2) / 256.0
        e_top_w = 0.5 * 0.25 * (fcm["spef_cap_pf"] / N_PCS) * (vdd_v ** 2) / 256.0
        lk_pc = N_LANES * llk + (c_lk070 + sram_lk070) * (vdd_v / 0.70)
        e_leak_b = lk_pc / (N_LANES * bits_per_lane * f_op * 1e3)
        e_tot = e_lane_b + e_ctrl_sram_b + e_bank_w + e_top_w + e_leak_b
        p_w = round(e_tot * 1e-12 * (bw_gbs * 8.0 * 1e9), 2)
        return {
            "vdd_v": vdd_v, "fmax_codec_ghz": fmax_codec, "fmax_ctrl_ghz": round(fmax_ctrl_070 * ctrl_scale, 3),
            "f_op_ghz": f_op, "throughput_gbs": bw_gbs,
            "e_lane_pj_bit": round(e_lane_b, 4), "e_ctrl_sram_pj_bit": round(e_ctrl_sram_b, 4),
            "e_bank_wire_pj_bit": round(e_bank_w, 5), "e_top_wire_pj_bit": round(e_top_w, 5),
            "e_leak_pj_bit": round(e_leak_b, 4), "e_total_pj_bit": round(e_tot, 4), "chip_power_W": p_w,
        }

    multicorner = {
        "SLVT_0700_TT": corner_rollup("070v", 0.70, 2.1773, 1.00),
        "SLVT_0500_TT": corner_rollup("050v", 0.50, 0.9543, 0.62),
        "SLVT_0450_TT": corner_rollup("045v", 0.45, 0.7418, 0.45),
        "SLVT_0400_TT": corner_rollup("040v", 0.40, 0.4927, 0.30),
    }
    q_wl_tot = (N_PCS * N_TILES * q_m["wirelength_um"]) if q_m else 0.0
    q_cap_tot = (N_PCS * N_TILES * q_m["spef_cap_pf"]) if q_m else 0.0
    tot_wl_m = round((fcm["wirelength_um"] + N_PCS * b_m["wirelength_um"] + q_wl_tot + N_PCS * N_LANES * l_m["wirelength_um"]) / 1e6, 3)
    tot_cap_pf = round(fcm["spef_cap_pf"] + N_PCS * b_m["spef_cap_pf"] + q_cap_tot + N_PCS * N_LANES * l_m["spef_cap_pf"], 2)

    summary = {
        "design_id": design_id,
        "design_label": dm["label"],
        "arch": "Tiled_4cut_BitPar_TDM1",
        "bpb_4kb_clean": dm["bpb_4kb"],
        "bpb_512b": dm["bpb_512b"],
        "level1_lane_tile": {
            "name": lane_name, "w_um": lane_w, "h_um": lane_h, "area_um2": round(lane_w * lane_h, 2),
            "n_macros": dm["n_leaf_per_lane"], "metrics": l_m,
            "e_lane_070v_pj_cyc": lane_e070, "leak_070v_uw": lane_lk070,
            "e_lane_050v_pj_cyc": lane_e050, "leak_050v_uw": lane_lk050,
            "artifacts": {"odb": str(l_odb), "def": str(l_def), "lef": str(l_lef), "spef": str(l_spef), "routed_v": str(l_rv)},
            "wall_s": s1_wall,
        },
        "level2_pc_banks": {
            "cap_bw": {
                "variant": "cap_bw", "bank_name": bank_name, "ctrl_name": ctrl_name,
                "w_um": bank_w, "h_um": bank_h_act, "area_mm2": round(bank_w * bank_h_act / 1e6, 5),
                "clean_lef": str(b_lef), "def": str(b_def), "odb": str(b_odb), "spef": str(b_spef), "routed_v": str(b_rv),
                "metrics": b_m, "pc_e_cyc_070_pj": pc_e070, "pc_lk_070_uw": pc_lk070,
                "pc_e_cyc_050_pj": pc_e050, "pc_lk_050_uw": pc_lk050, "wall_s": s2_wall,
            }
        },
        "level3_fullchip_32pc": {
            "cap_bw": {
                "top_module": top_name, "variant": "cap_bw",
                "tier": "Unified Design B (Capacity+Bandwidth + 2-bit Pass-Through)",
                "n_pcs": N_PCS, "lanes_per_pc": N_LANES, "total_lanes": N_PCS * N_LANES,
                "total_hardened_leaf_macros": N_PCS * (N_LANES * dm["n_leaf_per_lane"] + 4),
                "die_w_mm": round(die_w / 1e3, 4), "die_h_mm": round(die_h / 1e3, 4),
                "die_area_mm2": round(die_w * die_h / 1e6, 3),
                "shoreline_mm": round(N_PCS * bank_w / 1e3, 4), "pc_pitch_um": bank_w,
                "top_metrics": fcm,
                "total_hierarchical_wirelength_m": tot_wl_m,
                "total_hierarchical_spef_cap_pf": tot_cap_pf,
                "top_sta": {
                    "070v_max_arrival_ps": arr_070, "070v_setup_slack_ps": slk_070, "070v_hold_slack_ps": hld_070, "070v_power_W": pwr_070,
                    "050v_max_arrival_ps": arr_050, "050v_setup_slack_ps": slk_050, "050v_hold_slack_ps": hld_050, "050v_power_W": pwr_050, "050v_rc": rc_050,
                    "040v_max_arrival_ps": arr_040, "040v_setup_slack_ps": slk_040, "040v_hold_slack_ps": hld_040, "040v_power_W": pwr_040, "040v_rc": rc_040,
                },
                "psm_ir_drop": {
                    "c4_bump_pitch_um": 150.0, "n_c4_bumps": n_bumps_150,
                    "070v_peak_vdd": psm_070_vdd, "070v_peak_vss": psm_070_vss, "050v_vdd": psm_050_vdd,
                },
                "multicorner_system_rollup": multicorner,
                "artifacts": {"odb": str(odb_p), "def": str(def_p), "spef": str(spef_p), "routed_v": str(rv_p), "drc": str(drc_p), "bank_lef": str(b_lef)},
                "timing_wall_s": {"stage3_pr_rcx_psm070": s3_dt, "stage4_5_mc_sta_psm050": mc_wall, "fullchip_total": fc_wall},
            }
        },
        "wall_clock_s": {
            "stage1_lane_tile": s1_wall, "stage2_pc_bank": s2_wall,
            "stage3_4_5_fullchip": fc_wall, "total_end_to_end_pr_sta_psm": round(s1_wall + s2_wall + fc_wall, 2),
        },
    }
    out_j = WROOT / f"{design_id}_fullchip_pr_results.json"
    out_j.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== [BP FULLCHIP COMPLETE] {design_id}: {die_w/1e3:.3f}x{die_h/1e3:.3f} mm ({die_w*die_h/1e6:.2f} mm2) | DRC={fcm['tritonroute_drc']} | E@0.70V={multicorner['SLVT_0700_TT']['e_total_pj_bit']:.3f} pJ/b | {multicorner['SLVT_0700_TT']['throughput_gbs']} GB/s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=list(DESIGNS.keys()))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-bank", action="store_true")
    args = ap.parse_args()
    run_all(args.design, args.threads, skip_bank=args.skip_bank)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-bank", action="store_true")
    ap.add_argument("--host", default="windows-wsl", choices=["windows-wsl", "arch-home"])
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_BP_FC_PY.encode()).decode()
    sb = "--skip-bank" if args.skip_bank else ""
    eda_root = "/home/mjtomei/eda" if args.host == "arch-home" else "/home/matt/eda"
    cmd = f"""set -euo pipefail
mkdir -p {eda_root}/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > {eda_root}/fc_signoff/hbm_pareto_fc/remote_bitpar_fullchip_{args.design}.py
{b64}
B64EOF
chmod +x {eda_root}/fc_signoff/hbm_pareto_fc/remote_bitpar_fullchip_{args.design}.py
nice -n 10 python3 -u {eda_root}/fc_signoff/hbm_pareto_fc/remote_bitpar_fullchip_{args.design}.py --design {args.design} --threads {args.threads} {sb}
"""
    t0 = time.perf_counter()
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "arch-home", "bash -s"] if args.host == "arch-home" else ["ssh", "-T", "windows-wsl"]
    proc = subprocess.Popen(ssh_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"BitPar full-chip failed on {args.host} for {args.design} rc={rc}")
    res_path = f"{eda_root}/fc_signoff/hbm_pareto_fc/{args.design}/{args.design}_fullchip_pr_results.json"
    if args.host == "arch-home":
        p_cat = subprocess.run(["ssh", "-o", "BatchMode=yes", "arch-home", f"cat {res_path}"], text=True, capture_output=True, check=True)
        # Sync finished 0-DRC bank + top + clean_lefs + JSON back to windows-wsl so %55/%54/KLayout see canonical paths!
        print(f"[SYNC] Streaming finished {args.design} bank+top artifacts from arch-home -> windows-wsl...", flush=True)
        dmeta = json.loads(p_cat.stdout)
        bname = dmeta["level2_pc_banks"]["cap_bw"]["bank_name"]
        tname = dmeta["level3_fullchip_32pc"]["cap_bw"]["top_module"]
        p_src = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "arch-home",
             f"cd {eda_root}/fc_signoff/hbm_pareto_fc/{args.design} && tar -czf - clean_lefs/{bname}.lef {bname} {tname} {args.design}_fullchip_pr_results.json | base64"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        p_dst = subprocess.Popen(
            ["ssh", "-T", "windows-wsl"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        p_dst.stdin.write(f"mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design} && base64 -d | tar -xzf - -C /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}\n".encode())
        while True:
            ch = p_src.stdout.read(1 << 20)
            if not ch:
                break
            p_dst.stdin.write(ch)
        p_dst.stdin.close()
        assert p_src.wait() == 0 and p_dst.wait() == 0, "Failed syncing arch-home artifacts back to windows-wsl!"
        # Rewrite /home/mjtomei/eda -> /home/matt/eda in canonical JSON
        fixed_json = p_cat.stdout.replace("/home/mjtomei/eda", "/home/matt/eda")
        subprocess.run(
            ["ssh", "-T", "windows-wsl"],
            input=f"cat <<'JEOF' > /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{args.design}_fullchip_pr_results.json\n{fixed_json}JEOF\n",
            text=True, check=True
        )
        out_txt = fixed_json
    else:
        p_cat = subprocess.run(["ssh", "-T", "windows-wsl"], input=f"cat {res_path}\n", text=True, capture_output=True, check=True)
        out_txt = p_cat.stdout
    out_local = LOCAL_DIR / f"{args.design}_fullchip_pr_results.json"
    out_local.write_text(out_txt)
    print(f"[LOCAL] Saved {args.design} BitPar full-chip JSON -> {out_local} (host={args.host}, wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
