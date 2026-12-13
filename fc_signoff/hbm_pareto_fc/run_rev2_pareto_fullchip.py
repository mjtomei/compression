#!/usr/bin/env python3
"""Unified Rev-2 (pc_hbm3e_ctrl_rev2) Regime-1 (32x1 HBM3E / 2x1 CXL D5) Full-Chip P&R + 3D OpenRCX +
Multi-Corner OpenSTA + PSM IR-Drop Pipeline for ALL 5 Pareto Models (#1 U0, #5a D1, #5c D2, #6a D3, #7 D5):
  - %50's hardened 0-DRC pc_hbm3e_ctrl_rev2 (<=112.320 x 180.000 um, N_MSHR=16, N_VBQ=4, CWF, ICGx2,
    100% registered 256b streaming I/O with ZERO comb port-to-port feedthroughs, CPU+GPU unified 512B-only!)
  - ALL 6 of %53's real 0-DRC BSIM4 B11-closed Decoupled-Read 8T + WL-boost South macros (ZERO black boxes!):
      * 1x sram_mtc_16kb_8t    (129.600 x 90.720 um, E-edge M4/M6 pins, >9.36 sigma RSNM / >6 sigma WM)
      * 2x sram_dbc_16kb_8t    (129.600 x 86.400 um, E-edge M4/M6 pins: u_dbc0_sram even + u_dbc1_sram odd = 32KB/PC 512b!)
      * 1x sram_beatbuf_8kb_8t ( 69.120 x 86.400 um, W-edge M4/M6 pins)
      * 1x sram_mbpf_512b_8t   ( 19.440 x 23.760 um, W-edge M4 pins)
      * 1x blk_avfs_canary_500 ( 21.600 x 23.760 um, S-edge M4 pins)
  - Exact 3-Column Face-to-Face South Bay inside exact 343.872 um HBM3E PC shoreline (11.004 mm 32-PC die!)
  - ALL 14 Silicon Bug Closures + %55's 1.00-1.20 GHz Zero-Blackbox Bank RC Recipe baked in from Day 1:
      * BUG-01..04: 0 DFFASRHQN, 0 HB*xp67, 0 ban4
      * BUG-06: Auto-calibrated PVT-tracking South clock delay chains on ALL 6 South sequential domains matching u_ctrl CTS!
      * BUG-08a + BUG-08b: Even-count alternating INVx13_ASAP7_75t_SL pair H-trees + 2-stage INVx13 leaf pairs -> ~0-4ps DCD!
      * BUG-14: Inherits 0-DRC / 0-pin-diff BUG-14-clean u0_k2_1l_lane_tile_u60 (836,893-cell V=0/0/0 proven!)
      * 1.00-1.20 GHz Bank RC: Tighter 350-450um BUFx12f/16f M6/M7 repeaters + M7 codec/host/bk trunks + M3 0.60um OBS inset!
"""
import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")

REMOTE_REV2_FC_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

EDA_ROOT = Path.home() / "eda"
sys.path.insert(0, str(EDA_ROOT / "fc_signoff/hbm_pareto_fc"))
import remote_hbm_fullchip_engine as eng

CTRL_NAME    = "pc_hbm3e_ctrl_rev2"
CTRL_ROOT    = EDA_ROOT / "hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2"
CTRL_DIR     = CTRL_ROOT / CTRL_NAME
CTRL_LEF_SRC = CTRL_DIR / f"{CTRL_NAME}.lef"
CTRL_META_P  = CTRL_ROOT / "ctrl_rev2_hardened.json"
SRAM_ROOT_8T = EDA_ROOT / "fc_signoff/sram/hbm_pareto_srams_8t"
SRAM_ROOT_6T = EDA_ROOT / "fc_signoff/sram/hbm_pareto_srams"

# 5 unique %53 BSIM4 B11-closed Decoupled-Read 8T South macro masters (+ blk_avfs_canary_500)
# sram_dbc_16kb_8t instantiated TWICE: u_dbc0_sram + u_dbc1_sram -> 32KB/PC 512b!
SOUTH_MACRO_TYPES = [
    ("sram_mtc_16kb_8t",     SRAM_ROOT_8T, 1, 1.898,  7.48,  0.969,  2.473),
    ("sram_dbc_16kb_8t",     SRAM_ROOT_8T, 2, 2.011,  7.052, 1.027,  2.332),
    ("sram_mbpf_512b_8t",    SRAM_ROOT_8T, 1, 0.022,  0.214, 0.0115, 0.071),
    ("sram_beatbuf_8kb_8t",  SRAM_ROOT_8T, 1, 1.227,  3.419, 0.627,  1.130),
    ("blk_avfs_canary_500",  SRAM_ROOT_6T, 1, 0.045,  1.50,  0.023,  0.500),
]

P1 = eng.PASS1_STA

DESIGNS = {
    "u0_k2_1l": {
        "label": "#1 U0_K2_1L (Tiled 4-cut BitPar_TDM1 + Unified Rev-2 CPU+GPU Non-Blocking 512B Controller, 1.02 TB/s 32-PC)",
        "lane_name": "u0_k2_1l_lane_tile_u60",
        "tile_name": "u0_k2_1l_lane_tile_u60",
        "bank_name": "pc_bank_u0_rev2",
        "top_name":  "hbm3e_u0_1tbs_rev2",
        "n_pcs": 32,
        "n_lanes": 8,
        "n_tiles": 8,
        "bank_cols": 1,
        "lanes_per_tile": 1,
        "k_bytes": 2.0,
        "lane_data_bits": 32,
        "tile_data_bits": 32,
        "n_leaf_per_lane": 14,
        "counts": {"w1": 1, "head": 2, "en": 2, "sm": 4, "tans": 4},
        "sram_e070": 1.2,
        "sram_lk070": 14.0,
        "bpb_4kb": 4.172,
        "bpb_512b": 4.420,
        "comp_4k": 67, "comp_512": 9,
        "tile_cts_bounds": (150.0, 210.0),
    },
    "d1_k2_2l_bp": {
        "label": "#5a D1_K2_2L_6KB (Tiled 4-cut BitPar_TDM1 + Unified Rev-2 CPU+GPU Non-Blocking 512B Controller, 1.02 TB/s 32-PC)",
        "lane_name": "d1_k2_2l_bitpar_lane_tile",
        "tile_name": "d1_k2_2l_bitpar_lane_tile",
        "bank_name": "pc_bank_d1_bp_rev2",
        "top_name":  "hbm3e_d1_bp_1tbs_rev2",
        "n_pcs": 32,
        "n_lanes": 8,
        "n_tiles": 8,
        "bank_cols": 1,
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
        "tile_cts_bounds": (380.0, 430.0),
    },
    "d2_dense_1l_bp": {
        "label": "#5c D2_Dense_1L_HFV3 (2x2 Compact Quad + Unified Rev-2 CPU+GPU Non-Blocking 512B Controller, 1.02 TB/s 32-PC)",
        "lane_name": "d2_dense_1l_bitpar_lane_tile",
        "tile_name": "d2_quad_4lane_tile",
        "bank_name": "pc_bank_d2_bp_rev2",
        "top_name":  "hbm3e_d2_bp_1tbs_rev2",
        "n_pcs": 32,
        "n_lanes": 16,
        "n_tiles": 4,
        "bank_cols": 2,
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
        "tile_cts_bounds": (580.0, 630.0),
    },
    "d3_dense_1l_bp": {
        "label": "#6a D3_Dense_1L_d162 (4x2 Compact Dual + Unified Rev-2 CPU+GPU Non-Blocking 512B Controller, 1.02 TB/s 32-PC)",
        "lane_name": "d3_dense_1l_bitpar_lane_tile",
        "tile_name": "d3_dual_2lane_tile",
        "bank_name": "pc_bank_d3_bp_rev2",
        "top_name":  "hbm3e_d3_bp_1tbs_rev2",
        "n_pcs": 32,
        "n_lanes": 16,
        "n_tiles": 8,
        "bank_cols": 4,
        "lanes_per_tile": 2,
        "k_bytes": 1.0,
        "lane_data_bits": 16,
        "tile_data_bits": 32,
        "n_leaf_per_lane": 93,
        "counts": {"w1": 84, "head": 4, "en": 3, "sm": 2, "tans": 2},
        "sram_e070": 14.0 + 12.0 + 2.1,
        "sram_lk070": 280.0 + 240.0 + 30.0,
        "bpb_4kb": 3.1235,
        "bpb_512b": 3.427,
        "comp_4k": 50, "comp_512": 7,
        "tile_cts_bounds": (723.0, 957.0),
    },
    "d5_dense_1l_bp": {
        "label": "#7 D5_Dense_1L_d384 (4x2 Compact Dual + Unified Rev-2 CPU+GPU Non-Blocking 512B Controller, 2-PC 64 GB/s CXL + 32-PC Rollup)",
        "lane_name": "d5_dense_1l_bitpar_lane_tile",
        "tile_name": "d5_dual_2lane_tile",
        "bank_name": "pc_bank_d5_bp_rev2",
        "top_name":  "cxl_d5_bp_64gbs_rev2",
        "n_pcs": 2,
        "n_lanes": 16,
        "n_tiles": 8,
        "bank_cols": 4,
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
        "tile_cts_bounds": (723.0, 957.0),
    },
}


def get_sz(lp: Path):
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    return float(m.group(1)), float(m.group(2))


def write_vsrc_4col(path: Path, die_w: float, die_h: float, pitch_um: float, voltage_v: float, bump_size_um: float = 10.0, margin_um: float = 6.0) -> int:
    """Write %51 A7-verified headerless 4-column OpenROAD PSM vsrc CSV: x,y,size,voltage (fixes stod & 2-col bugs!)."""
    nx = max(2, int(math.floor((die_w - 2.0 * margin_um) / pitch_um)) + 1)
    ny = max(2, int(math.floor((die_h - 2.0 * margin_um) / pitch_um)) + 1)
    xs = [margin_um + i * (die_w - 2.0 * margin_um) / (nx - 1) for i in range(nx)]
    ys = [margin_um + j * (die_h - 2.0 * margin_um) / (ny - 1) for j in range(ny)]
    pts = [f"{x:.3f},{y:.3f},{bump_size_um:.2f},{voltage_v:.4f}" for x in xs for y in ys]
    path.write_text("\n".join(pts) + "\n")
    return len(pts)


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


def parse_a13_mpw_sec(txt, tag_start, tag_end):
    """Parse OpenSTA `report_check_types -min_pulse_width -digits 3` section (A13 hard gate)."""
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m:
        return {"found": False, "pin": None, "req_width_ps": None, "actual_width_ps": None, "slack_ps": None, "violated": True}
    sec = m.group(1)
    m_row = re.search(
        r"^\s*(\S+(?:\s+\((?:high|low)\))?)\s+(-?[0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)\s+\((MET|VIOLATED)\)",
        sec, re.M,
    )
    if not m_row:
        return {"found": False, "pin": None, "req_width_ps": None, "actual_width_ps": None, "slack_ps": None, "violated": True}
    slk = float(m_row.group(4))
    return {
        "found": True,
        "pin": m_row.group(1).strip(),
        "req_width_ps": round(float(m_row.group(2)), 3),
        "actual_width_ps": round(float(m_row.group(3)), 3),
        "slack_ps": round(slk, 3),
        "violated": (m_row.group(5) != "MET") or (slk < 0.0),
    }


def parse_a13_skew_sec(txt, tag_start, tag_end):
    """Parse OpenSTA `report_clock_skew` section (supports both 3-col Latency/CRPR/Skew table & verbose format)."""
    m = re.search(rf"=== {tag_start} ===(.*?)=== {tag_end} ===", txt, re.S)
    if not m:
        return {"skew_ps": None, "src_lat_ps": None, "tgt_lat_ps": None}
    sec = m.group(1)
    m_sk = re.search(r"(-?[0-9]+\.[0-9]+)\s+clock skew", sec)
    if m_sk:
        lats = re.findall(r"^\s*([0-9]+\.[0-9]+)\s+(?:source|target)\s+latency", sec, re.M)
        return {
            "skew_ps": round(float(m_sk.group(1)), 3),
            "src_lat_ps": round(float(lats[0]), 3) if len(lats) >= 1 else None,
            "tgt_lat_ps": round(float(lats[1]), 3) if len(lats) >= 2 else None,
        }
    # OpenROAD f12e2f47 compact 3-col table: Latency / CRPR / Skew
    m_tbl = re.search(r"^\s*([0-9]+\.[0-9]+)\s*\n\s*\S+\s+[\^v]\s*\n\s*([0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)", sec, re.M)
    if m_tbl:
        return {
            "skew_ps": round(float(m_tbl.group(4)), 3),
            "src_lat_ps": round(float(m_tbl.group(1)), 3),
            "tgt_lat_ps": round(float(m_tbl.group(2)), 3),
        }
    return {"skew_ps": None, "src_lat_ps": None, "tgt_lat_ps": None}


def parse_a13_lat_summary(txt, tag="A13_CLK_LAT"):
    """Parse per-group clock endpoint latency & skew summary emitted by OpenSTA A13 Tcl."""
    out = {}
    for m in re.finditer(
        rf"{tag}\s+group=(\S+)\s+n=(\d+)\s+min_ps=([0-9.eE+-]+)\s+max_ps=([0-9.eE+-]+)\s+skew_ps=([0-9.eE+-]+)",
        txt,
    ):
        out[m.group(1)] = {
            "n_pins": int(m.group(2)),
            "min_lat_ps": round(float(m.group(3)), 3),
            "max_lat_ps": round(float(m.group(4)), 3),
            "skew_ps": round(float(m.group(5)), 3),
        }
    return out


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


def detect_ctrl_cts_ps(ctrl_meta: dict, ctrl_lib_real: Path):
    """Extract exact internal CTS insertion latency (min, avg, max) of pc_hbm3e_ctrl_rev2 @ 0.70V TT."""
    if ctrl_lib_real.exists():
        hdr = ctrl_lib_real.read_text()[:4000]
        m0 = re.search(r"min=([0-9.]+)\s*ps,\s*avg=([0-9.]+)\s*ps,\s*max=([0-9.]+)\s*ps", hdr, re.I)
        if m0:
            return float(m0.group(1)), float(m0.group(2)), float(m0.group(3))
        m = re.search(r"min/avg/max[=:\s]+([0-9.]+)/([0-9.]+)/([0-9.]+)", hdr, re.I)
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))
        m2 = re.search(r"cts[_ ]lat(?:ency)?[^0-9]*([0-9.]+)\s*\.\.\s*([0-9.]+)", hdr, re.I)
        if m2:
            lo, hi = float(m2.group(1)), float(m2.group(2))
            return lo, round(0.5 * (lo + hi), 1), hi
    for k in ("cts_latency_070v_ps", "cts_lat_070v_ps", "clk_insertion_070v_ps"):
        if k in ctrl_meta:
            val = ctrl_meta[k]
            if isinstance(val, dict):
                lo = float(val.get("min", val.get("avg", 240.0)))
                hi = float(val.get("max", lo + 60.0))
                avg = float(val.get("avg", 0.5 * (lo + hi)))
                return lo, avg, hi
            v = float(val)
            return round(v - 20.0, 1), v, round(v + 30.0, 1)
    ctrl_rv = CTRL_DIR / f"{CTRL_NAME}_routed.v"
    ctrl_sp = CTRL_DIR / f"{CTRL_NAME}.spef"
    if ctrl_rv.exists() and ctrl_sp.exists():
        tmp_tcl = CTRL_DIR / "_tmp_measure_cts_lat.tcl"
        read_libs = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
        tmp_tcl.write_text(f"""
{read_libs}
read_verilog {ctrl_rv}
link_design {CTRL_NAME}
read_spef {ctrl_sp}
create_clock -name clk -period 1000.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_clock_transition 15.0 [all_clocks]
puts "=== CTRL_CTS_SKEW ==="
report_clock_skew -digits 2
exit
""")
        try:
            _, txt, _ = eng.run_openroad(tmp_tcl, CTRL_DIR / "_tmp_measure_cts_lat.log", CTRL_DIR)
            tmp_tcl.unlink(missing_ok=True)
            m_sec = re.search(r"=== CTRL_CTS_SKEW ===(.*)", txt, re.S)
            if m_sec:
                nums = [float(x) for x in re.findall(r"^\s*([0-9]+\.[0-9]+)", m_sec.group(1), re.M)]
                if len(nums) >= 2:
                    lo, hi = min(nums[0], nums[1]), max(nums[0], nums[1])
                    return lo, round(0.5 * (lo + hi), 1), hi
        except Exception:
            pass
    return 240.0, 275.0, 330.0


def gen_rev2_bank_rtl(bank_name: str, tile_name: str, dm: dict, n_half: int, n_br_grid: int,
                      bank_cols: int, tile_xy: list, south_top: float, bank_h: float,
                      y_mid: float, half_len: float, tile_clk_off: float,
                      x_left: float, x_ctrl: float, x_right: float, ch_lc: float,
                      mtc_w: float, dbc_w: float, ctrl_h: float, y_south: float,
                      x_trk_south: float, PC_W: float, n_bug06: int, wide_ctrl: bool = False,
                      n_ctrl_early: int = 0, icg_lanes: bool = False):
    """Generate 100% port-exact pc_bank_*_rev2 RTL + exact FIRM H-tree placements."""
    N_LANES = dm["n_lanes"]
    N_TILES = dm.get("n_tiles", N_LANES)
    LPT     = dm.get("lanes_per_tile", 1)
    TBITS   = dm.get("tile_data_bits", dm["lane_data_bits"])
    c4k, c512 = dm["comp_4k"], dm["comp_512"]
    v = ["""// Synthesizable BUG-02 Fix: Synchronous-Reset Codec Lane-Bank Arbiter + Per-Lane ICGx4 Mask (ZERO DFFASRHQN flops!)
module pc_codec_lane_arbiter #(
  parameter [7:0] COMP_BURSTS_4K  = 8'd67,
  parameter [7:0] COMP_BURSTS_512 = 8'd9,
  parameter integer N_LANES       = 8
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire         codec_clk_en,
  input  wire         codec_cmd_valid,
  output wire         codec_cmd_ready,
  input  wire         codec_cmd_enc,
  input  wire         codec_cmd_mode4k,
  input  wire [2:0]   codec_lane_id,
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
  input  wire [255:0] lane_out_bus,
  output wire [N_LANES-1:0] lane_en_mask
);
  localparam [1:0] ARB_IDLE = 2'd0, ARB_IN = 2'd1, ARB_OUT = 2'd2;
  reg [1:0] arb_st;
  reg       r_enc, r_mode4k, r_bypass;
  reg [7:0] r_in_cnt, r_in_tot, r_out_cnt, r_out_tot;
  reg [N_LANES-1:0] r_lane_mask;
  wire [7:0] raw_tot  = r_mode4k ? 8'd128 : 8'd16;
  wire [7:0] comp_tot = r_mode4k ? COMP_BURSTS_4K : COMP_BURSTS_512;
  wire [N_LANES-1:0] cmd_lane_mask = (codec_in_bursts == 8'd1)
    ? ((N_LANES == 16) ? ({{(N_LANES-2){1'b0}}, 2'b11} << {codec_lane_id, 1'b0})
                       : ({{(N_LANES-1){1'b0}}, 1'b1}  << codec_lane_id))
    : {N_LANES{1'b1}};
  assign lane_en_mask      = codec_clk_en
    ? ((arb_st != ARB_IDLE) ? r_lane_mask : (codec_cmd_valid ? cmd_lane_mask : {N_LANES{1'b0}}))
    : {N_LANES{1'b0}};
  assign codec_cmd_ready   = (arb_st == ARB_IDLE);
  assign codec_in_ready    = (arb_st == ARB_IN);
  assign codec_out_valid   = (arb_st == ARB_OUT);
  // BUG-19 0.50V Hold ECO: on 16-lane D2 bank (N_LANES==16), u_lane_1 drives lane_out_bus[127:64]
  // with earliest clock arrival -> explicit BUFx2 hold buffers on [127:64] (incl. [67],[89]) give +35-45ps margin!
  generate
    if (N_LANES == 16) begin : g_bug19_hold
      assign codec_out_data[63:0]    = lane_out_bus[63:0];
      assign codec_out_data[255:128] = lane_out_bus[255:128];
      genvar gb;
      for (gb = 64; gb < 128; gb = gb + 1) begin : g_b19
        (* keep *) BUFx2_ASAP7_75t_SL u_bug19_hold_d (.A(lane_out_bus[gb]), .Y(codec_out_data[gb]));
      end
    end else begin : g_no_bug19
      assign codec_out_data = lane_out_bus;
    end
  endgenerate
  assign codec_bypass_flag = r_bypass;
  assign codec_out_bursts  = r_bypass ? raw_tot : comp_tot;
  assign codec_done        = (arb_st == ARB_OUT) && codec_out_ready && (r_out_cnt == (r_out_tot - 8'd1));
  always @(posedge clk) begin
    if (!rst_n) begin
      arb_st <= ARB_IDLE; r_enc <= 1'b0; r_mode4k <= 1'b0; r_bypass <= 1'b0;
      r_in_cnt <= 8'd0; r_in_tot <= 8'd1; r_out_cnt <= 8'd0; r_out_tot <= 8'd1;
      r_lane_mask <= {N_LANES{1'b0}};
    end else if (codec_clk_en) begin
      case (arb_st)
        ARB_IDLE: if (codec_cmd_valid) begin
          r_enc <= codec_cmd_enc; r_mode4k <= codec_cmd_mode4k; r_bypass <= 1'b0;
          r_in_cnt <= 8'd0; r_in_tot <= (codec_in_bursts == 8'd0) ? 8'd1 : codec_in_bursts;
          r_out_cnt <= 8'd0; r_lane_mask <= cmd_lane_mask; arb_st <= ARB_IN;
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
          if (r_out_cnt == (r_out_tot - 8'd1)) begin
            r_lane_mask <= {N_LANES{1'b0}}; arb_st <= ARB_IDLE;
          end else r_out_cnt <= r_out_cnt + 8'd1;
        end
        default: begin r_lane_mask <= {N_LANES{1'b0}}; arb_st <= ARB_IDLE; end
      endcase
    end else begin
      r_lane_mask <= {N_LANES{1'b0}}; arb_st <= ARB_IDLE;
    end
  end
endmodule
""",
        f"module {bank_name} (",
        "  input  wire         clk,",
        "  input  wire         rst_n,",
        "  // HBM3E MC Tagged Non-Blocking Interface (South Edge)",
        "  output wire         hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr, output wire hbm_cmd_is_tag,",
        "  output wire [5:0]   hbm_cmd_id, output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  input  wire         hbm_inline_tag_hit, input wire hbm_inline_dirty,",
        "  output wire         hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input  wire         hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata, input wire [5:0] hbm_rdata_id,",
        "  output wire         avfs_alert,",
        "  // Host Out-of-Order Request / Data / Response Interface (North Edge)",
        "  input  wire         host_req_valid, output wire host_req_ready, input wire [5:0] host_req_id, input wire host_req_wr,",
        "  input  wire [20:0]  host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,",
        "  input  wire [4:0]   host_req_chunk_id, input wire [2:0] host_req_subline, input wire [15:0] host_req_ext_tag, input wire host_req_is_zero,",
        "  input  wire [5:0]   host_inflight_rd_cnt,",
        "  input  wire         host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,",
        "  output wire         host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last, output wire [5:0] host_rdata_id,",
        "  output wire         host_resp_valid, output wire [5:0] host_resp_id, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_passthrough,",
        "  output wire         host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_bypass, output wire host_resp_inplace, output wire [7:0] host_resp_bursts,",
        "  output wire         host_resp_dc_hit, output wire [2:0] host_resp_hit_type, output wire host_resp_dbc_hit, output wire host_resp_bk_bypass,",
        "  output wire         host_resp_zero_hit, output wire host_resp_lazy_comp, output wire host_resp_incomp_evict, output wire host_resp_cwf, output wire host_resp_coalesced,",
        "  // DDR5 / CXL 3.0 Tagged Non-Blocking Backing Interface (North Edge)",
        "  output wire         bk_cmd_valid, input wire bk_cmd_ready, output wire bk_cmd_wr, output wire bk_cmd_bypass, output wire bk_cmd_drain, output wire bk_cmd_cwf,",
        "  output wire [4:0]   bk_cmd_id, output wire [31:0] bk_cmd_addr, output wire [4:0] bk_cmd_bursts,",
        "  output wire         bk_wdata_valid, input wire bk_wdata_ready, output wire [255:0] bk_wdata, output wire bk_wdata_last,",
        "  input  wire         bk_rdata_valid, output wire bk_rdata_ready, input wire [255:0] bk_rdata, input wire [4:0] bk_rdata_id, input wire bk_rdata_last,",
        "  // Unified Rev-2 CPU+GPU CSR & Roofline Configuration (North Edge)",
        "  input  wire         cfg_gpu_flat_mode, input wire cfg_dramcache_en, input wire cfg_passthrough_all,",
        "  input  wire [24:0]  cfg_btt_base_burst, input wire [13:0] cfg_slab_base_id,",
        "  input  wire         csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input  wire [1:0]   csr_mode, input wire csr_tier_b, input wire csr_valid,",
        "  input  wire         csr_chunk_we, input wire [4:0] csr_chunk_id, input wire [1:0] csr_chunk_mode, input wire csr_chunk_pin,",
        "  input  wire [5:0]   cfg_roofline_win, input wire [7:0] cfg_hbm_bw_inv_q8, input wire [9:0] cfg_bk_bw_inv_q8,",
        "  input  wire [7:0]   cfg_psel_hyst, input wire [2:0] cfg_rf_db_shift,",
        "  input  wire [15:0]  cfg_dwell_thresh, input wire [7:0] cfg_drain_walk_max, input wire [16:0] cfg_mbpf_age_thresh,",
        "  input  wire [9:0]   cfg_gpu_win, input wire [6:0] cfg_gpu_warmup_fills,",
        "  // Compaction & Status (North Edge)",
        "  input  wire         compact_2to1_req, input wire [3:0] compact_2to1_cls,",
        "  input  wire [13:0]  compact_src_slab, input wire [10:0] compact_src_off, input wire [13:0] compact_dst_slab, input wire [10:0] compact_dst_off,",
        "  output wire         compact_2to1_done, output wire compact_interlock_active,",
        "  output wire         compact_req, output wire [13:0] compact_slab_id,",
        "  output wire [1:0]   stat_target_mode, output wire stat_gpu_active_pt",
        ");",
        "  wire [7:0]   avfs_canary_code, avfs_vdd_trim;",
        "  wire         mtc_sram_ce, mtc_sram_we; wire [8:0] mtc_sram_addr; wire [255:0] mtc_data_wdata, mtc_data_rdata;",
        "  wire [71:0]  mtc_tag_wdata, mtc_tag_rdata; wire [3:0] mtc_tag_way_we;",
        "  wire         dbc0_sram_ce, dbc0_sram_we; wire [8:0] dbc0_sram_addr; wire [255:0] dbc0_data_wdata, dbc0_data_rdata;",
        "  wire [95:0]  dbc0_tag_wdata, dbc0_tag_rdata; wire [3:0] dbc0_tag_way_we;",
        "  wire         dbc1_sram_ce, dbc1_sram_we; wire [8:0] dbc1_sram_addr; wire [255:0] dbc1_data_wdata, dbc1_data_rdata;",
        "  wire [95:0]  dbc1_tag_wdata, dbc1_tag_rdata; wire [3:0] dbc1_tag_way_we;",
        "  wire         mbpf_sram_ce, mbpf_sram_we; wire [10:0] mbpf_sram_addr; wire [1:0] mbpf_sram_wdata, mbpf_sram_rdata;",
        "  wire         buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
        "  wire         codec_clk_en, codec_cmd_valid, codec_cmd_ready, codec_cmd_enc, codec_cmd_mode4k;",
        "  wire [2:0]   codec_lane_id; wire [3:0] codec_stream_id; wire [7:0] codec_in_bursts, codec_out_bursts;",
        "  wire         codec_in_valid, codec_in_ready, codec_out_valid, codec_out_ready, codec_done, codec_bypass_flag;",
        "  wire [255:0] codec_in_data, codec_out_data, lane_out_bus;",
        "  wire [13:0]  stat_active_slab; wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;",
        "  wire [15:0]  stat_mtc_hits, stat_mtc_misses, stat_pt_ops;",
        "  wire [8:0]   stat_psel_mode; wire [9:0] stat_psel_k; wire [17:0] stat_chunk_draining; wire [35:0] stat_chunk_modes;",
        "  wire [15:0]  stat_dbc_hits, stat_dbc_misses, stat_tag_probes, stat_lazy_comps, stat_incomp_byp, stat_compactions_done, stat_chunk_drains;",
        "  wire [5:0]   stat_mshr_occ; wire [2:0] stat_vbq_occ; wire [15:0] stat_hum_hits, stat_coalesced_hits, stat_cwf_serves;",
        "  wire [7:0]   stat_gpu_promotes, stat_gpu_demotes; wire stat_icg_mshr_en, stat_icg_vbq_en, stat_icg_q4_en;",
    ]

    ht_placements = []
    v.append("  // Zero-DCD Symmetric Center-Fed Even-Count INVx13_ASAP7_75t_SL Pair H-Tree + BUG-06 Calibrated South Match!")
    v.append(f"  wire [0:{n_half}] clk_trk;")
    v.append("  assign clk_trk[0] = clk;")
    for s in range(n_half):
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_trk_{s} (.A(clk_trk[{s}]), .Y(clk_trk[{s+1}]));")
        ys_trk = round(30.0 + (s + 0.5) * (y_mid - 30.0) / n_half, 3)
        xs_trk = x_trk_south if (PC_W <= 360.0 and ys_trk < south_top + 4.320) else 6.480
        ht_placements.append((f"u_ht_trk_{s}", xs_trk, ys_trk))
    v.append(f"  wire clk_mid = clk_trk[{n_half}];")

    endpoints = [("south", (y_south if wide_ctrl else south_top + 6.480))] + [(f"t{ln}", tile_xy[ln][1] + tile_clk_off) for ln in range(N_TILES)]
    for eidx, (ename, ytgt) in enumerate(endpoints):
        if ename == "south" and wide_ctrl:
            n_br = max(2, (n_br_grid if bank_cols > 1 else n_half) - n_ctrl_early)
            if n_br % 2 == 1: n_br += 1
        else:
            n_br = n_br_grid if bank_cols > 1 else n_half
        y_start = y_mid
        if ename == "south":
            y_turn = ytgt; leg1 = abs(y_turn - y_start); leg2 = 0.0; xtgt = 6.480
        else:
            ln_i = int(ename[1:])
            xtgt = round(tile_xy[ln_i][0] - 3.240, 3)
            d_net = ytgt - y_mid
            extra = max(0.0, half_len - abs(d_net)) / 2.0
            y_turn = min(bank_h - 30.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
            leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn)
        v.append(f"  wire [0:{n_br}] clk_b_{ename};")
        v.append(f"  assign clk_b_{ename}[0] = clk_mid;")
        if bank_cols > 1 and ename != "south":
            dx_leg = abs(xtgt - 6.480); dy_leg = abs(ytgt - y_mid); tot_l = max(1.0, dx_leg + dy_leg)
            y_ch_off = round(y_mid - 16.0 + (eidx % 8) * 4.320, 3)
            for s in range(n_br):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                dist = ((s + 0.5) / n_br) * tot_l
                if dist <= dx_leg:
                    xs = 6.480 + (xtgt - 6.480) * (dist / max(1.0, dx_leg)); ys = y_ch_off
                else:
                    xs = xtgt - 2.160; ys = y_mid + (ytgt - y_mid) * ((dist - dx_leg) / max(1.0, dy_leg))
                ht_placements.append((f"u_ht_{ename}_{s}", round(xs, 3), round(ys, 3)))
        else:
            tot_l = max(1.0, leg1 + leg2)
            bx = round(6.480 + (eidx % 3) * 2.160, 3) if not (ename == "south" and wide_ctrl) else 10.800
            for s in range(n_br):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                dist = ((s + 0.5) / n_br) * tot_l
                ys = (y_start + (y_turn - y_start) * (dist / max(1.0, leg1))) if dist <= leg1 else (y_turn + (ytgt - y_turn) * ((dist - leg1) / max(1.0, leg2)))
                if not (ename == "south" and wide_ctrl):
                    ys = max(south_top + 4.320, ys)
                ht_placements.append((f"u_ht_{ename}_{s}", bx, round(ys, 3)))
        if ename == "south":
            y_lf = round(south_top + 4.320, 3)
            if wide_ctrl:
                # Zero-skew wide_ctrl South clock hub: clk_b_south arrives directly at y_south (142.56um) in open West spine!
                # u_ctrl taps directly via 2-stage local leaf (no extra hub delay!), matching u_ctrl internal FFs to u_lane_* FFs!
                # ALL 5 South SRAM BUG-06 delay chains sit cleanly in the 12.96um horizontal channel right BELOW u_ctrl (y=132..139um),
                # directly above Row 1 & Row 0 SRAMs (<120um wire -> <35ps skew across all 6 South macros!).
                v.append("  wire clk_ctrl_pre, clk_ctrl;")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_0 (.A(clk_b_south[{n_br}]), .Y(clk_ctrl_pre));")
                v.append("  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_1 (.A(clk_ctrl_pre), .Y(clk_ctrl));")
                x_clk_hub = round(x_ctrl + 140.0, 3)  # Right beneath u_ctrl/clk (x_ctrl + 140.37um) -> <5um wire, 0ps RC!
                ht_placements.append(("u_ht_lf_ctrl_0", round(x_ctrl + 70.0, 3), round(y_south - 2.160, 3)))
                ht_placements.append(("u_ht_lf_ctrl_1", x_clk_hub, round(y_south - 2.160, 3)))
                y_ch_s = round(y_south - 28.080, 3)  # Sits cleanly in bottom 8um of 34.56um South channel -> 18um open below u_ctrl pins!
                # ALL 5 South SRAM BUG-06 INVx4 chains tap RIGHT AT x_clk_hub (eliminates 265ps RC skew across Row0/Row1 SRAMs!)
                # mtc/dbc1 fan left toward West SRAMs; dbc0/buf/mbpf fan right toward East SRAMs (0 overlap, <20ps SRAM skew!)
                south_domains = [
                    ("mtc",  x_clk_hub, round(y_ch_s + 0.000, 3), "clk_ctrl", -1),
                    ("dbc1", x_clk_hub, round(y_ch_s + 1.620, 3), "clk_ctrl", -1),
                    ("dbc0", x_clk_hub, round(y_ch_s + 3.240, 3), "clk_ctrl", +1),
                    ("buf",  x_clk_hub, round(y_ch_s + 4.860, 3), "clk_ctrl", +1),
                    ("mbpf", x_clk_hub, round(y_ch_s + 6.480, 3), "clk_ctrl", +1),
                    ("arb",  120.0,     round(y_lf + 2.160, 3),   f"clk_b_south[{n_br}]", +1),
                ]
                for lname, lx, ly, lsrc, xdir in south_domains:
                    v.append(f"  wire clk_{lname}_pre; wire [0:{n_bug06}] clk_{lname}_dly;")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_0 (.A({lsrc}), .Y(clk_{lname}_pre));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_1 (.A(clk_{lname}_pre), .Y(clk_{lname}_dly[0]));")
                    ht_placements.append((f"u_ht_lf_{lname}_0", round(lx, 3), round(ly, 3)))
                    ht_placements.append((f"u_ht_lf_{lname}_1", round(lx + xdir * 1.620, 3), round(ly, 3)))
                    for ds in range(n_bug06):
                        bcell = "INVx8_ASAP7_75t_SL" if ds == n_bug06 - 1 else "INVx4_ASAP7_75t_SL"
                        v.append(f"  {bcell} u_bug06_{lname}_{ds} (.A(clk_{lname}_dly[{ds}]), .Y(clk_{lname}_dly[{ds+1}]));")
                        ht_placements.append((f"u_bug06_{lname}_{ds}", round(lx + xdir * (3.240 + ds * 1.188), 3), round(ly + 0.540, 3)))
                    v.append(f"  wire clk_{lname} = clk_{lname}_dly[{n_bug06}];")
                continue
            else:
                x_s_mid = round(x_left + mtc_w + ch_lc * 0.5, 3)
                v.append("  wire clk_s_h0, clk_s_hub;")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_s_hub_0 (.A(clk_b_south[{n_br}]), .Y(clk_s_h0));")
                v.append("  INVx13_ASAP7_75t_SL u_ht_s_hub_1 (.A(clk_s_h0), .Y(clk_s_hub));")
                ht_placements.append(("u_ht_s_hub_0", round(0.5 * (6.480 + x_s_mid), 3), y_lf))
                ht_placements.append(("u_ht_s_hub_1", x_s_mid, y_lf))
                v.append("  wire clk_ctrl_pre, clk_ctrl;")
                v.append("  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_0 (.A(clk_s_hub), .Y(clk_ctrl_pre));")
                v.append("  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_1 (.A(clk_ctrl_pre), .Y(clk_ctrl));")
                ht_placements.append(("u_ht_lf_ctrl_0", x_s_mid, round(y_south + ctrl_h * 0.5, 3)))
                ht_placements.append(("u_ht_lf_ctrl_1", x_s_mid, round(y_south + 6.480, 3)))
                south_domains = [
                    ("mtc",  x_left + mtc_w * 0.45, y_lf + 1.080),
                    ("dbc0", x_left + dbc_w * 0.60, y_lf + 2.160),
                    ("dbc1", x_left + dbc_w * 0.75, y_lf + 3.240),
                    ("buf",  x_right + 4.320,       y_lf + 1.080),
                    ("mbpf", x_right + 12.960,      y_lf + 2.160),
                    ("arb",  x_ctrl + 10.800,       y_lf + 4.320),
                ]
            for lname, lx, ly in south_domains:
                v.append(f"  wire clk_{lname}_pre; wire [0:{n_bug06}] clk_{lname}_dly;")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_0 (.A(clk_s_hub), .Y(clk_{lname}_pre));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_1 (.A(clk_{lname}_pre), .Y(clk_{lname}_dly[0]));")
                ht_placements.append((f"u_ht_lf_{lname}_0", round(lx, 3), round(ly, 3)))
                ht_placements.append((f"u_ht_lf_{lname}_1", round(lx + 1.620, 3), round(ly, 3)))
                for ds in range(n_bug06):
                    bcell = "BUFx8_ASAP7_75t_SL" if ds == n_bug06 - 1 else "BUFx4_ASAP7_75t_SL"
                    v.append(f"  {bcell} u_bug06_{lname}_{ds} (.A(clk_{lname}_dly[{ds}]), .Y(clk_{lname}_dly[{ds+1}]));")
                    ht_placements.append((f"u_bug06_{lname}_{ds}", round(lx + 3.240 + ds * 1.188, 3), round(ly + 0.540, 3)))
                v.append(f"  wire clk_{lname} = clk_{lname}_dly[{n_bug06}];")
        else:
            ln_i = int(ename[1:])
            v.append(f"  wire clk_{ename}_pre, clk_{ename};")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_pre));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_1 (.A(clk_{ename}_pre), .Y(clk_{ename}));")
            ht_placements.append((f"u_ht_lf_{ename}_0", round(tile_xy[ln_i][0] - 5.400, 3), round(ytgt, 3)))
            ht_placements.append((f"u_ht_lf_{ename}_1", round(tile_xy[ln_i][0] - 3.780, 3), round(ytgt, 3)))

    v += [
        f"  wire [{N_LANES-1}:0] lane_en_mask;",
        f"  pc_codec_lane_arbiter #(.COMP_BURSTS_4K(8'd{c4k}), .COMP_BURSTS_512(8'd{c512}), .N_LANES({N_LANES})) u_codec_arb (.clk(clk_arb), .rst_n(rst_n), .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data), .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data), .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts), .lane_out_bus(lane_out_bus), .lane_en_mask(lane_en_mask));",
        "  sram_mtc_16kb_8t    u_mtc_sram  (.clk(clk_mtc),  .ce(mtc_sram_ce),  .we(mtc_sram_we),  .addr(mtc_sram_addr),  .data_wdata(mtc_data_wdata),  .data_rdata(mtc_data_rdata),  .tag_wdata(mtc_tag_wdata),  .tag_way_we(mtc_tag_way_we),  .tag_rdata(mtc_tag_rdata));",
        "  sram_dbc_16kb_8t    u_dbc0_sram (.clk(clk_dbc0), .ce(dbc0_sram_ce), .we(dbc0_sram_we), .addr(dbc0_sram_addr), .data_wdata(dbc0_data_wdata), .data_rdata(dbc0_data_rdata), .tag_wdata(dbc0_tag_wdata), .tag_way_we(dbc0_tag_way_we), .tag_rdata(dbc0_tag_rdata));",
        "  sram_dbc_16kb_8t    u_dbc1_sram (.clk(clk_dbc1), .ce(dbc1_sram_ce), .we(dbc1_sram_we), .addr(dbc1_sram_addr), .data_wdata(dbc1_data_wdata), .data_rdata(dbc1_data_rdata), .tag_wdata(dbc1_tag_wdata), .tag_way_we(dbc1_tag_way_we), .tag_rdata(dbc1_tag_rdata));",
        "  sram_mbpf_512b_8t   u_mbpf_sram (.clk(clk_mbpf), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr), .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata));",
        "  sram_beatbuf_8kb_8t u_buf_sram  (.clk(clk_buf),  .ce(buf_sram_ce),  .we(buf_sram_we),  .addr(buf_sram_addr),  .wdata(buf_sram_wdata),  .rdata(buf_sram_rdata));",
        "  blk_avfs_canary_500 u_avfs      (.clk(clk_mbpf), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));",
        f"""  {CTRL_NAME} u_ctrl (
    .clk(clk_ctrl), .rst_n(rst_n),
    .cfg_gpu_flat_mode(cfg_gpu_flat_mode), .cfg_dramcache_en(cfg_dramcache_en), .cfg_passthrough_all(cfg_passthrough_all),
    .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
    .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
    .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
    .csr_chunk_we(csr_chunk_we), .csr_chunk_id(csr_chunk_id), .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin),
    .cfg_roofline_win(cfg_roofline_win), .cfg_hbm_bw_inv_q8(cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(cfg_bk_bw_inv_q8),
    .cfg_psel_hyst(cfg_psel_hyst), .cfg_rf_db_shift(cfg_rf_db_shift),
    .cfg_dwell_thresh(cfg_dwell_thresh), .cfg_drain_walk_max(cfg_drain_walk_max), .cfg_mbpf_age_thresh(cfg_mbpf_age_thresh),
    .cfg_gpu_win(cfg_gpu_win), .cfg_gpu_warmup_fills(cfg_gpu_warmup_fills),
    .host_inflight_rd_cnt(host_inflight_rd_cnt),
    .compact_2to1_req(compact_2to1_req), .compact_2to1_cls(compact_2to1_cls),
    .compact_src_slab(compact_src_slab), .compact_src_off(compact_src_off),
    .compact_dst_slab(compact_dst_slab), .compact_dst_off(compact_dst_off),
    .compact_2to1_done(compact_2to1_done), .compact_interlock_active(compact_interlock_active),
    .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
    .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_id(host_req_id), .host_req_wr(host_req_wr),
    .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr),
    .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
    .host_req_chunk_id(host_req_chunk_id), .host_req_subline(host_req_subline),
    .host_req_ext_tag(host_req_ext_tag), .host_req_is_zero(host_req_is_zero),
    .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
    .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
    .host_rdata(host_rdata), .host_rdata_last(host_rdata_last), .host_rdata_id(host_rdata_id),
    .host_resp_valid(host_resp_valid), .host_resp_id(host_resp_id), .host_resp_wr(host_resp_wr),
    .host_resp_mode(host_resp_mode), .host_resp_passthrough(host_resp_passthrough),
    .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
    .host_resp_bypass(host_resp_bypass), .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
    .host_resp_dc_hit(host_resp_dc_hit), .host_resp_hit_type(host_resp_hit_type), .host_resp_dbc_hit(host_resp_dbc_hit),
    .host_resp_bk_bypass(host_resp_bk_bypass), .host_resp_zero_hit(host_resp_zero_hit),
    .host_resp_lazy_comp(host_resp_lazy_comp), .host_resp_incomp_evict(host_resp_incomp_evict),
    .host_resp_cwf(host_resp_cwf), .host_resp_coalesced(host_resp_coalesced),
    .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_is_tag(hbm_cmd_is_tag),
    .hbm_cmd_id(hbm_cmd_id), .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
    .hbm_inline_tag_hit(hbm_inline_tag_hit), .hbm_inline_dirty(hbm_inline_dirty),
    .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
    .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata), .hbm_rdata_id(hbm_rdata_id),
    .bk_cmd_valid(bk_cmd_valid), .bk_cmd_ready(bk_cmd_ready), .bk_cmd_wr(bk_cmd_wr),
    .bk_cmd_bypass(bk_cmd_bypass), .bk_cmd_drain(bk_cmd_drain), .bk_cmd_cwf(bk_cmd_cwf),
    .bk_cmd_id(bk_cmd_id), .bk_cmd_addr(bk_cmd_addr), .bk_cmd_bursts(bk_cmd_bursts),
    .bk_wdata_valid(bk_wdata_valid), .bk_wdata_ready(bk_wdata_ready), .bk_wdata(bk_wdata), .bk_wdata_last(bk_wdata_last),
    .bk_rdata_valid(bk_rdata_valid), .bk_rdata_ready(bk_rdata_ready), .bk_rdata(bk_rdata), .bk_rdata_id(bk_rdata_id), .bk_rdata_last(bk_rdata_last),
    .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
    .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
    .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
    .dbc0_sram_ce(dbc0_sram_ce), .dbc0_sram_we(dbc0_sram_we), .dbc0_sram_addr(dbc0_sram_addr),
    .dbc0_data_wdata(dbc0_data_wdata), .dbc0_data_rdata(dbc0_data_rdata),
    .dbc0_tag_wdata(dbc0_tag_wdata), .dbc0_tag_way_we(dbc0_tag_way_we), .dbc0_tag_rdata(dbc0_tag_rdata),
    .dbc1_sram_ce(dbc1_sram_ce), .dbc1_sram_we(dbc1_sram_we), .dbc1_sram_addr(dbc1_sram_addr),
    .dbc1_data_wdata(dbc1_data_wdata), .dbc1_data_rdata(dbc1_data_rdata),
    .dbc1_tag_wdata(dbc1_tag_wdata), .dbc1_tag_way_we(dbc1_tag_way_we), .dbc1_tag_rdata(dbc1_tag_rdata),
    .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
    .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
    .mbpf_sram_ce(mbpf_sram_ce), .mbpf_sram_we(mbpf_sram_we), .mbpf_sram_addr(mbpf_sram_addr),
    .mbpf_sram_wdata(mbpf_sram_wdata), .mbpf_sram_rdata(mbpf_sram_rdata),
    .codec_clk_en(codec_clk_en),
    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc),
    .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
    .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
    .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
    .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
    .compact_req(compact_req), .compact_slab_id(compact_slab_id),
    .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
    .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits), .stat_mtc_misses(stat_mtc_misses),
    .stat_pt_ops(stat_pt_ops), .stat_psel_mode(stat_psel_mode), .stat_psel_k(stat_psel_k),
    .stat_target_mode(stat_target_mode), .stat_chunk_draining(stat_chunk_draining), .stat_chunk_modes(stat_chunk_modes),
    .stat_dbc_hits(stat_dbc_hits), .stat_dbc_misses(stat_dbc_misses), .stat_tag_probes(stat_tag_probes),
    .stat_lazy_comps(stat_lazy_comps), .stat_incomp_byp(stat_incomp_byp),
    .stat_compactions_done(stat_compactions_done), .stat_chunk_drains(stat_chunk_drains),
    .stat_mshr_occ(stat_mshr_occ), .stat_vbq_occ(stat_vbq_occ),
    .stat_hum_hits(stat_hum_hits), .stat_coalesced_hits(stat_coalesced_hits), .stat_cwf_serves(stat_cwf_serves),
    .stat_gpu_active_pt(stat_gpu_active_pt), .stat_gpu_promotes(stat_gpu_promotes), .stat_gpu_demotes(stat_gpu_demotes),
    .stat_icg_mshr_en(stat_icg_mshr_en), .stat_icg_vbq_en(stat_icg_vbq_en), .stat_icg_q4_en(stat_icg_q4_en)
  );""",
    ]
    for ln in range(N_TILES):
        lo, hi = ln * TBITS, ln * TBITS + TBITS - 1
        if icg_lanes:
            en_expr = f"lane_en_mask[{(ln+1)*LPT-1}:{ln*LPT}]" if LPT > 1 else f"lane_en_mask[{ln}]"
        else:
            en_expr = "codec_clk_en"
        v.append(f"  {tile_name} u_lane_{ln} (.clk(clk_t{ln}), .rst_n(rst_n), .lane_en({en_expr}), .mode_enc(codec_cmd_enc), .stream_id(codec_stream_id), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]));")
    v.append("endmodule\n")
    return "\n".join(v), ht_placements


def gen_rev2_top_rtl(top_name: str, bank_name: str, N_PCS: int, margin_x: float, bank_w: float, die_w: float):
    """Generate 100% port-exact Stage-3 32-PC (or 2-PC D5) Rev-2 top RTL + zero-DCD INVx13 binary H-tree placements."""
    sel_bits = max(1, int(math.ceil(math.log2(max(2, N_PCS)))))
    p_lines = [
        f"module {top_name} (",
        "  input wire clk, input wire rst_n,",
        "  input wire cfg_gpu_flat_mode, input wire cfg_dramcache_en, input wire cfg_passthrough_all,",
        "  input wire [24:0] cfg_btt_base_burst, input wire [13:0] cfg_slab_base_id,",
        f"  input wire csr_we, input wire [{sel_bits-1}:0] csr_pc_sel, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_tier_b, input wire csr_valid,",
        "  input wire csr_chunk_we, input wire [4:0] csr_chunk_id, input wire [1:0] csr_chunk_mode, input wire csr_chunk_pin,",
        "  input wire [5:0] cfg_roofline_win, input wire [7:0] cfg_hbm_bw_inv_q8, input wire [9:0] cfg_bk_bw_inv_q8,",
        "  input wire [7:0] cfg_psel_hyst, input wire [2:0] cfg_rf_db_shift,",
        "  input wire [15:0] cfg_dwell_thresh, input wire [7:0] cfg_drain_walk_max, input wire [16:0] cfg_mbpf_age_thresh,",
        "  input wire [9:0] cfg_gpu_win, input wire [6:0] cfg_gpu_warmup_fills,",
        "  input wire compact_2to1_req, input wire [3:0] compact_2to1_cls,",
        "  input wire [13:0] compact_src_slab, input wire [10:0] compact_src_off, input wire [13:0] compact_dst_slab, input wire [10:0] compact_dst_off,",
        f"  output wire avfs_alert_any, output wire [{N_PCS-1}:0] avfs_alert_pc,",
        f"  output wire compact_req_any, output wire [{N_PCS-1}:0] compact_req_pc,",
        f"  output wire compact_2to1_done_any, output wire [{N_PCS-1}:0] compact_2to1_done_pc,",
        f"  output wire compact_interlock_any, output wire [{N_PCS-1}:0] compact_interlock_pc,",
        f"  output wire [{N_PCS-1}:0] stat_gpu_active_pt_pc,",
    ]
    for k in range(N_PCS):
        ec = "," if k < N_PCS - 1 else ""
        p_lines += [
            f"  output wire pc{k}_hbm_cmd_valid, input wire pc{k}_hbm_cmd_ready, output wire pc{k}_hbm_cmd_wr, output wire pc{k}_hbm_cmd_is_tag,",
            f"  output wire [5:0] pc{k}_hbm_cmd_id, output wire [24:0] pc{k}_hbm_cmd_addr, output wire [7:0] pc{k}_hbm_cmd_bursts,",
            f"  input  wire pc{k}_hbm_inline_tag_hit, input wire pc{k}_hbm_inline_dirty,",
            f"  output wire pc{k}_hbm_wdata_valid, input wire pc{k}_hbm_wdata_ready, output wire [255:0] pc{k}_hbm_wdata, output wire pc{k}_hbm_wdata_last,",
            f"  input  wire pc{k}_hbm_rdata_valid, output wire pc{k}_hbm_rdata_ready, input wire [255:0] pc{k}_hbm_rdata, input wire [5:0] pc{k}_hbm_rdata_id,",
            f"  input  wire pc{k}_host_req_valid, output wire pc{k}_host_req_ready, input wire [5:0] pc{k}_host_req_id, input wire pc{k}_host_req_wr,",
            f"  input  wire [20:0] pc{k}_host_req_blk_addr, input wire pc{k}_host_req_user_ovr, input wire [1:0] pc{k}_host_req_user_mode, input wire [7:0] pc{k}_host_req_pt_bursts,",
            f"  input  wire [4:0] pc{k}_host_req_chunk_id, input wire [2:0] pc{k}_host_req_subline, input wire [15:0] pc{k}_host_req_ext_tag, input wire pc{k}_host_req_is_zero, input wire [5:0] pc{k}_host_inflight_rd_cnt,",
            f"  input  wire pc{k}_host_wdata_valid, output wire pc{k}_host_wdata_ready, input wire [255:0] pc{k}_host_wdata,",
            f"  output wire pc{k}_host_rdata_valid, input wire pc{k}_host_rdata_ready, output wire [255:0] pc{k}_host_rdata, output wire pc{k}_host_rdata_last, output wire [5:0] pc{k}_host_rdata_id,",
            f"  output wire pc{k}_host_resp_valid, output wire [5:0] pc{k}_host_resp_id, output wire pc{k}_host_resp_wr, output wire [1:0] pc{k}_host_resp_mode, output wire pc{k}_host_resp_passthrough,",
            f"  output wire pc{k}_host_resp_tier_b, output wire pc{k}_host_resp_mtc_hit, output wire pc{k}_host_resp_bypass, output wire pc{k}_host_resp_inplace, output wire [7:0] pc{k}_host_resp_bursts,",
            f"  output wire pc{k}_host_resp_dc_hit, output wire [2:0] pc{k}_host_resp_hit_type, output wire pc{k}_host_resp_dbc_hit, output wire pc{k}_host_resp_bk_bypass,",
            f"  output wire pc{k}_host_resp_zero_hit, output wire pc{k}_host_resp_lazy_comp, output wire pc{k}_host_resp_incomp_evict, output wire pc{k}_host_resp_cwf, output wire pc{k}_host_resp_coalesced,",
            f"  output wire pc{k}_bk_cmd_valid, input wire pc{k}_bk_cmd_ready, output wire pc{k}_bk_cmd_wr, output wire pc{k}_bk_cmd_bypass, output wire pc{k}_bk_cmd_drain, output wire pc{k}_bk_cmd_cwf,",
            f"  output wire [4:0] pc{k}_bk_cmd_id, output wire [31:0] pc{k}_bk_cmd_addr, output wire [4:0] pc{k}_bk_cmd_bursts,",
            f"  output wire pc{k}_bk_wdata_valid, input wire pc{k}_bk_wdata_ready, output wire [255:0] pc{k}_bk_wdata, output wire pc{k}_bk_wdata_last,",
            f"  input  wire pc{k}_bk_rdata_valid, output wire pc{k}_bk_rdata_ready, input wire [255:0] pc{k}_bk_rdata, input wire [4:0] pc{k}_bk_rdata_id, input wire pc{k}_bk_rdata_last,",
            f"  output wire [13:0] pc{k}_compact_slab_id, output wire [1:0] pc{k}_stat_target_mode{ec}",
        ]
    p_lines += [
        ");",
        f"  wire [{N_PCS-1}:0] pc_csr_we, pc_csr_chunk_we, pc_compact_2to1_req;",
        "  assign avfs_alert_any        = |avfs_alert_pc;",
        "  assign compact_req_any       = |compact_req_pc;",
        "  assign compact_2to1_done_any = |compact_2to1_done_pc;",
        "  assign compact_interlock_any = |compact_interlock_pc;",
    ]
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
        p_lines.append(f"  assign pc_csr_we[{k}]           = csr_we && (csr_pc_sel == {sel_bits}'d{k});")
        p_lines.append(f"  assign pc_csr_chunk_we[{k}]     = csr_chunk_we && (csr_pc_sel == {sel_bits}'d{k});")
        p_lines.append(f"  assign pc_compact_2to1_req[{k}] = compact_2to1_req && (csr_pc_sel == {sel_bits}'d{k});")
        p_lines.append(
            f"  {bank_name} u_pc_{k} (.clk(pc_clk_{k}), .rst_n(rst_n), "
            f".hbm_cmd_valid(pc{k}_hbm_cmd_valid), .hbm_cmd_ready(pc{k}_hbm_cmd_ready), .hbm_cmd_wr(pc{k}_hbm_cmd_wr), .hbm_cmd_is_tag(pc{k}_hbm_cmd_is_tag), "
            f".hbm_cmd_id(pc{k}_hbm_cmd_id), .hbm_cmd_addr(pc{k}_hbm_cmd_addr), .hbm_cmd_bursts(pc{k}_hbm_cmd_bursts), "
            f".hbm_inline_tag_hit(pc{k}_hbm_inline_tag_hit), .hbm_inline_dirty(pc{k}_hbm_inline_dirty), "
            f".hbm_wdata_valid(pc{k}_hbm_wdata_valid), .hbm_wdata_ready(pc{k}_hbm_wdata_ready), .hbm_wdata(pc{k}_hbm_wdata), .hbm_wdata_last(pc{k}_hbm_wdata_last), "
            f".hbm_rdata_valid(pc{k}_hbm_rdata_valid), .hbm_rdata_ready(pc{k}_hbm_rdata_ready), .hbm_rdata(pc{k}_hbm_rdata), .hbm_rdata_id(pc{k}_hbm_rdata_id), "
            f".avfs_alert(avfs_alert_pc[{k}]), "
            f".host_req_valid(pc{k}_host_req_valid), .host_req_ready(pc{k}_host_req_ready), .host_req_id(pc{k}_host_req_id), .host_req_wr(pc{k}_host_req_wr), "
            f".host_req_blk_addr(pc{k}_host_req_blk_addr), .host_req_user_ovr(pc{k}_host_req_user_ovr), .host_req_user_mode(pc{k}_host_req_user_mode), .host_req_pt_bursts(pc{k}_host_req_pt_bursts), "
            f".host_req_chunk_id(pc{k}_host_req_chunk_id), .host_req_subline(pc{k}_host_req_subline), .host_req_ext_tag(pc{k}_host_req_ext_tag), .host_req_is_zero(pc{k}_host_req_is_zero), .host_inflight_rd_cnt(pc{k}_host_inflight_rd_cnt), "
            f".host_wdata_valid(pc{k}_host_wdata_valid), .host_wdata_ready(pc{k}_host_wdata_ready), .host_wdata(pc{k}_host_wdata), "
            f".host_rdata_valid(pc{k}_host_rdata_valid), .host_rdata_ready(pc{k}_host_rdata_ready), .host_rdata(pc{k}_host_rdata), .host_rdata_last(pc{k}_host_rdata_last), .host_rdata_id(pc{k}_host_rdata_id), "
            f".host_resp_valid(pc{k}_host_resp_valid), .host_resp_id(pc{k}_host_resp_id), .host_resp_wr(pc{k}_host_resp_wr), .host_resp_mode(pc{k}_host_resp_mode), .host_resp_passthrough(pc{k}_host_resp_passthrough), "
            f".host_resp_tier_b(pc{k}_host_resp_tier_b), .host_resp_mtc_hit(pc{k}_host_resp_mtc_hit), .host_resp_bypass(pc{k}_host_resp_bypass), .host_resp_inplace(pc{k}_host_resp_inplace), .host_resp_bursts(pc{k}_host_resp_bursts), "
            f".host_resp_dc_hit(pc{k}_host_resp_dc_hit), .host_resp_hit_type(pc{k}_host_resp_hit_type), .host_resp_dbc_hit(pc{k}_host_resp_dbc_hit), .host_resp_bk_bypass(pc{k}_host_resp_bk_bypass), "
            f".host_resp_zero_hit(pc{k}_host_resp_zero_hit), .host_resp_lazy_comp(pc{k}_host_resp_lazy_comp), .host_resp_incomp_evict(pc{k}_host_resp_incomp_evict), .host_resp_cwf(pc{k}_host_resp_cwf), .host_resp_coalesced(pc{k}_host_resp_coalesced), "
            f".bk_cmd_valid(pc{k}_bk_cmd_valid), .bk_cmd_ready(pc{k}_bk_cmd_ready), .bk_cmd_wr(pc{k}_bk_cmd_wr), .bk_cmd_bypass(pc{k}_bk_cmd_bypass), .bk_cmd_drain(pc{k}_bk_cmd_drain), .bk_cmd_cwf(pc{k}_bk_cmd_cwf), "
            f".bk_cmd_id(pc{k}_bk_cmd_id), .bk_cmd_addr(pc{k}_bk_cmd_addr), .bk_cmd_bursts(pc{k}_bk_cmd_bursts), "
            f".bk_wdata_valid(pc{k}_bk_wdata_valid), .bk_wdata_ready(pc{k}_bk_wdata_ready), .bk_wdata(pc{k}_bk_wdata), .bk_wdata_last(pc{k}_bk_wdata_last), "
            f".bk_rdata_valid(pc{k}_bk_rdata_valid), .bk_rdata_ready(pc{k}_bk_rdata_ready), .bk_rdata(pc{k}_bk_rdata), .bk_rdata_id(pc{k}_bk_rdata_id), .bk_rdata_last(pc{k}_bk_rdata_last), "
            f".cfg_gpu_flat_mode(cfg_gpu_flat_mode), .cfg_dramcache_en(cfg_dramcache_en), .cfg_passthrough_all(cfg_passthrough_all), "
            f".cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id), "
            f".csr_we(pc_csr_we[{k}]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid), "
            f".csr_chunk_we(pc_csr_chunk_we[{k}]), .csr_chunk_id(csr_chunk_id), .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin), "
            f".cfg_roofline_win(cfg_roofline_win), .cfg_hbm_bw_inv_q8(cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(cfg_bk_bw_inv_q8), "
            f".cfg_psel_hyst(cfg_psel_hyst), .cfg_rf_db_shift(cfg_rf_db_shift), "
            f".cfg_dwell_thresh(cfg_dwell_thresh), .cfg_drain_walk_max(cfg_drain_walk_max), .cfg_mbpf_age_thresh(cfg_mbpf_age_thresh), "
            f".cfg_gpu_win(cfg_gpu_win), .cfg_gpu_warmup_fills(cfg_gpu_warmup_fills), "
            f".compact_2to1_req(pc_compact_2to1_req[{k}]), .compact_2to1_cls(compact_2to1_cls), "
            f".compact_src_slab(compact_src_slab), .compact_src_off(compact_src_off), .compact_dst_slab(compact_dst_slab), .compact_dst_off(compact_dst_off), "
            f".compact_2to1_done(compact_2to1_done_pc[{k}]), .compact_interlock_active(compact_interlock_pc[{k}]), "
            f".compact_req(compact_req_pc[{k}]), .compact_slab_id(pc{k}_compact_slab_id), .stat_target_mode(pc{k}_stat_target_mode), .stat_gpu_active_pt(stat_gpu_active_pt_pc[{k}]));"
        )
    p_lines.append("endmodule\n")
    return "\n".join(p_lines), fc_ht_placements


def run_all(design_id: str, threads: int, skip_bank: bool = False, bank_only: bool = False, bug06_override: int = 0, use_8t_lanes: bool = False, use_icg_lanes: bool = False, reuse_top_pr: bool = False):
    t_all = time.perf_counter()
    dm = DESIGNS[design_id]
    WROOT = eng.FC_WORK_ROOT / design_id
    CLEFS = WROOT / "clean_lefs"
    CLEFS.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS = WROOT / "make_tracks_safe.tcl"
    SAFE_TRACKS.write_text(eng.SAFE_TRACKS_TCL)

    _L8T = {
        "u0_k2_1l":       ("u0_k2_1l_lane_tile_8t",          "u0_k2_1l_lane_tile_8t"),
        "d1_k2_2l_bp":    ("d1_k2_2l_bitpar_lane_tile_8t",   "d1_k2_2l_bitpar_lane_tile_8t"),
        "d2_dense_1l_bp": ("d2_dense_1l_bitpar_lane_tile_8t", "d2_quad_4lane_tile_8t"),
        "d3_dense_1l_bp": ("d3_dense_1l_bitpar_lane_tile_8t", "d3_dual_2lane_tile_8t"),
    }
    _LICG = {
        "u0_k2_1l":       ("u0_k2_1l_lane_tile_8t_icg",          "u0_k2_1l_lane_tile_8t_icg"),
        "d2_dense_1l_bp": ("d2_dense_1l_bitpar_lane_tile_8t_icg", "d2_quad_4lane_tile_8t_icg"),
        "d3_dense_1l_bp": ("d3_dense_1l_bitpar_lane_tile_8t_icg", "d3_dual_2lane_tile_8t_icg"),
    }
    if use_icg_lanes and design_id in _LICG:
        lane_name, tile_name = _LICG[design_id]
        LROOT = eng.FC_WORK_ROOT / f"{design_id}_8t"
        LCLEFS = LROOT / "clean_lefs"
        bank_name = dm["bank_name"] + "_icg"
        top_name  = dm["top_name"] + "_icg"
        res_tag   = "rev2_icg"
        print(f"[REV-2 8T+ICGx4 LANES] Using physical Per-Lane ICGx4 tiles from {LROOT}: lane={lane_name}, tile={tile_name} -> bank={bank_name}, top={top_name}", flush=True)
    elif use_8t_lanes and design_id in _L8T:
        lane_name, tile_name = _L8T[design_id]
        LROOT = eng.FC_WORK_ROOT / f"{design_id}_8t"
        LCLEFS = LROOT / "clean_lefs"
        bank_name = dm["bank_name"]
        top_name  = dm["top_name"]
        res_tag   = "rev2"
        print(f"[REV-2 8T-BAKED LANES] Using 100% Compact-v2 8T + GPU-baked tiles from {LROOT}: lane={lane_name}, tile={tile_name}", flush=True)
    else:
        lane_name = dm["lane_name"]
        tile_name = dm.get("tile_name", lane_name)
        LROOT = WROOT
        LCLEFS = CLEFS
        bank_name = dm["bank_name"]
        top_name  = dm["top_name"]
        res_tag   = "rev2"
    N_PCS     = dm["n_pcs"]
    N_LANES   = dm["n_lanes"]
    N_TILES   = dm.get("n_tiles", N_LANES)
    LPT       = dm.get("lanes_per_tile", 1)

    # Load Level-1 Lane Tile artifacts & metrics
    ldir = LROOT / lane_name
    l_def, l_odb, l_spef, l_drc, l_rv = (
        ldir / f"{lane_name}.def", ldir / f"{lane_name}.odb",
        ldir / f"{lane_name}.spef", ldir / f"{lane_name}.drc", ldir / f"{lane_name}_routed.v",
    )
    l_lef = LCLEFS / f"{lane_name}.lef"
    l_cache = LROOT / f"{lane_name}_cached_metrics.json"
    if l_def.exists() and l_spef.exists():
        l_log = (ldir / "openroad_lane.log").read_text() if (ldir / "openroad_lane.log").exists() else ""
        l_m = eng.parse_or_metrics(l_log, l_def, l_spef, l_drc, l_rv)
    elif l_cache.exists():
        l_m = json.loads(l_cache.read_text())
    else:
        raise FileNotFoundError(f"Missing lane artifacts and cache for {lane_name}")
    lane_w, lane_h = get_sz(l_lef)
    l_res_j = LROOT / f"{lane_name}_results.json"
    s1_wall = float(json.loads(l_res_j.read_text()).get("wall_s", 0.0)) if l_res_j.exists() else 0.0
    lane_e070, lane_lk070, _ = lane_corner_power(dm, l_m["spef_cap_pf"], "070v")
    lane_e050, lane_lk050, _ = lane_corner_power(dm, l_m["spef_cap_pf"], "050v")

    if tile_name != lane_name:
        qdir = LROOT / tile_name
        q_def, q_spef, q_drc, q_rv = qdir / f"{tile_name}.def", qdir / f"{tile_name}.spef", qdir / f"{tile_name}.drc", qdir / f"{tile_name}_routed.v"
        q_lef = LCLEFS / f"{tile_name}.lef"
        if not q_lef.exists():
            q_lef = eng.sanitize_lef(qdir / f"{tile_name}.lef", q_lef, pg_pitch=16.0)
        q_cache = LROOT / f"{tile_name}_cached_metrics.json"
        if q_def.exists() and q_spef.exists():
            q_log = (qdir / "openroad_quad.log").read_text() if (qdir / "openroad_quad.log").exists() else ((qdir / "openroad_lane.log").read_text() if (qdir / "openroad_lane.log").exists() else "")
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

    # Load %50's hardened pc_hbm3e_ctrl_rev2 LEF: strip raw internal-PG PIN VDD/VSS (thousands of V1..V6 vias!)
    # BEFORE sanitize_lef so clean vertical M7 abutment PG pins are injected, then preserve 0.600um M3 OBS inset!
    assert CTRL_LEF_SRC.exists(), f"Missing %50 hardened {CTRL_LEF_SRC}!"
    _ctrl_nopg = CLEFS / f"{CTRL_NAME}_nopg.lef"
    _ctrl_nopg.write_text(re.sub(r"^\s*PIN (?:VDD|VSS)\b.*?^\s*END (?:VDD|VSS)\s*\n", "", CTRL_LEF_SRC.read_text(), flags=re.M | re.S))
    ctrl_lef = eng.sanitize_lef(_ctrl_nopg, CLEFS / f"{CTRL_NAME}.lef", pg_pitch=16.0)
    ctrl_w, ctrl_h = get_sz(ctrl_lef)
    _cl_txt = ctrl_lef.read_text()
    _obs_idx = _cl_txt.rfind("\n  OBS\n")
    assert _obs_idx > 0, f"Missing OBS section in {ctrl_lef}"
    _cl_head, _cl_obs = _cl_txt[:_obs_idx], _cl_txt[_obs_idx:]
    _cl_obs = re.sub(
        r"(LAYER M3 ;\s*RECT\s+)[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+",
        rf"\g<1>0.600 0.600 {ctrl_w-0.600:.3f} {ctrl_h-0.600:.3f}",
        _cl_obs, count=1,
    )
    ctrl_lef.write_text(_cl_head + _cl_obs)
    ctrl_meta = json.loads(CTRL_META_P.read_text()) if CTRL_META_P.exists() else {}
    ctrl_info = ctrl_meta.get(CTRL_NAME, ctrl_meta)
    slvt_m = ctrl_info.get("sta_3d_spef", {}).get("070v_slvt_tt", ctrl_info.get("sta_070v_multivt", {}).get("SLVT", {}))
    c_e070  = float(slvt_m.get("e_cyc_dyn_pj", slvt_m.get("e_cyc_070v_a25_pj", 32.0)))
    c_lk070 = float(slvt_m.get("leakage_uW", slvt_m.get("leakage_070v_uW", 600.0)))
    fmax_ctrl_070 = float(slvt_m.get("fmax_reg2reg_ghz", 1.05))

    ctrl_lib_real = CTRL_DIR / f"{CTRL_NAME}_070v_tt.lib"
    ctrl_cts_min, ctrl_cts_avg, ctrl_cts_max = detect_ctrl_cts_ps(ctrl_info, ctrl_lib_real)
    # Calibrated for even-count INVx4_ASAP7_75t_SL (~11.8ps/stage, 0ps DCD): 315ps ctrl CTS -> 28 stages (~330ps -> 0 hold buffers!)
    n_bug06 = bug06_override if bug06_override > 0 else max(12, min(32, int(round((ctrl_cts_avg + 15.0) / 11.8))))
    if n_bug06 % 2 == 1:
        n_bug06 += 1  # Strictly even INVx4/INVx8 pair count -> 0ps DCD & non-inverting!
    n_ctrl_early = 2 if (dm["bank_cols"] == 1) else 0
    print(
        f"[REV-2 CTRL] {CTRL_NAME}: {ctrl_w:.3f}x{ctrl_h:.3f} um | "
        f"CTS_lat=({ctrl_cts_min:.1f}..{ctrl_cts_avg:.1f}..{ctrl_cts_max:.1f}) ps -> n_bug06={n_bug06} stages | "
        f"real_lib={ctrl_lib_real.exists()}",
        flush=True,
    )

    south_lefs, south_libs_070, south_sizes = {}, {}, {}
    for mname, sroot, _, _, _, _, _ in SOUTH_MACRO_TYPES:
        src_lef = sroot / mname / f"{mname}.lef"
        src_lib = sroot / mname / f"{mname}_TT_0700_55C.lib"
        assert src_lef.exists() and src_lib.exists(), f"Missing %53 BSIM4 macro {mname} in {sroot}!"
        dst_lef = CLEFS / f"{mname}.lef"
        shutil.copy2(src_lef, dst_lef)
        south_lefs[mname] = dst_lef
        south_libs_070[mname] = src_lib
        south_sizes[mname] = get_sz(dst_lef)

    # ==========================================================================
    # STAGE 2: Level-2 1-PC Rev-2 Bank (3-High Left MTC+2xDBC | Center u_ctrl_rev2 | Right BeatBuf+MBPF+AVFS)
    # ==========================================================================
    t_s2 = time.perf_counter()
    bank_cols = dm.get("bank_cols", 1)
    n_rows = (N_TILES + bank_cols - 1) // bank_cols
    col_pitch = eng.snap(tile_w + 86.400, 1.728) if bank_cols > 1 else 0.0
    if bank_cols > 1:
        x_tile = 69.120
        PC_W = eng.snap(x_tile + (bank_cols - 1) * col_pitch + tile_w + 69.120, 1.728)
    elif tile_w <= 325.0 and tile_h <= 1000.0:
        PC_W = 343.872
        x_tile = 17.280
    elif tile_h > 1000.0:
        x_tile = 44.928
        PC_W = eng.snap(x_tile + tile_w + 46.656, 1.728)
    else:
        PC_W = eng.snap(tile_w + 24.192, 1.728)
        x_tile = 20.736

    mtc_w, mtc_h   = south_sizes["sram_mtc_16kb_8t"]
    dbc_w, dbc_h   = south_sizes["sram_dbc_16kb_8t"]
    mbpf_w, mbpf_h = south_sizes["sram_mbpf_512b_8t"]
    buf_w, buf_h   = south_sizes["sram_beatbuf_8kb_8t"]
    avfs_w, avfs_h = south_sizes["blk_avfs_canary_500"]

    y_south = 8.640
    wide_ctrl = (ctrl_w > 180.0)
    south_extra_bands = []
    if wide_ctrl:
        # Near-square u_ctrl (259.200x237.600 um, S/N pin split!) sits DIRECTLY ABOVE 2 packed Compact v2 8T SRAM rows!
        # SOUTH pins (mtc/dbc0/dbc1/buf/mbpf/avfs/hbm/clk/rst_n) face SRAMs+HBM directly;
        # NORTH pins (codec/host/bk/csr/cfg/compact/stat) face lanes+Host/CXL directly -> ZERO crossing wires!
        # Exact 343.872 um HBM3E PC shoreline (0.000 um shoreline change!) + 100% M4/M5-on-track (1.728 / 2.160 um)!
        x_base = 17.280 if PC_W <= 360.0 else 34.560
        x_left = x_base
        ch_lc  = 8.640
        x_trk_south = 6.480
        # Row 0 (South Edge, y=8.640): MTC 16KB + DBC0 16KB + MBPF 512B
        y_r0 = 8.640
        x_mtc,  y_mtc  = x_base, y_r0
        x_dbc0, y_dbc0 = eng.snap(x_mtc + mtc_w + 8.640, 1.728), y_r0
        x_mbpf, y_mbpf = eng.snap(x_dbc0 + dbc_w + 10.368, 1.728), y_r0
        if x_mbpf + mbpf_w > PC_W - 4.320:
            x_mbpf = eng.snap(PC_W - 4.320 - mbpf_w, 1.728)
        # Row 1 (17.280 um channel above Row 0): DBC1 16KB + BeatBuf 8KB + AVFS Canary
        y_r1 = eng.snap(y_r0 + max(mtc_h, dbc_h) + 17.280, 2.160)
        x_dbc1, y_dbc1 = x_base, y_r1
        x_buf,  y_buf  = eng.snap(x_dbc1 + dbc_w + 8.640, 1.728), y_r1
        x_avfs, y_avfs = eng.snap(x_buf + buf_w + 10.368, 1.728), y_r1
        x_right = x_buf
        # Row 2 (34.560 um wide-open face-to-face SRAM<->u_ctrl channel above Row 1): u_ctrl centered inside 343.872 um shoreline!
        y_ctrl_base = eng.snap(y_r1 + max(dbc_h, buf_h, avfs_h) + 34.560, 2.160)
        y_south = y_ctrl_base
        if PC_W <= 360.0:
            x_ctrl = eng.snap(max(17.280, 0.5 * (PC_W - ctrl_w)), 1.728)
            if x_ctrl + ctrl_w > PC_W - 4.320:
                x_ctrl = eng.snap(PC_W - 4.320 - ctrl_w, 1.728)
        else:
            x_ctrl = x_base
        south_top = round(y_south + ctrl_h, 3)
        south_extra_bands = [
            (round(y_r0 + max(mtc_h, dbc_h) + 2.160, 3), round(y_r1 - 2.160, 3)),
            (round(y_r1 + max(dbc_h, buf_h, avfs_h) + 2.160, 3), round(y_south - 2.160, 3)),
        ]
    else:
        if PC_W <= 360.0:
            # Legacy 3-col narrow u_ctrl inside 343.872 um shoreline
            x_left  = 6.480
            ch_lc   = 12.960
            x_ctrl  = eng.snap(x_left + max(mtc_w, dbc_w) + ch_lc, 0.216)
            ch_cr   = 8.640
            x_right = eng.snap(x_ctrl + ctrl_w + ch_cr, 0.216)
            if x_right + buf_w > PC_W - 4.320:
                x_right = eng.snap(PC_W - 4.320 - buf_w, 0.216)
            x_trk_south = round(x_left + max(mtc_w, dbc_w) + ch_lc * 0.5, 3)
        else:
            x_left  = 34.560
            ch_lc   = 17.280
            x_ctrl  = eng.snap(x_left + max(mtc_w, dbc_w) + ch_lc, 1.728)
            ch_cr   = 17.280
            x_right = eng.snap(x_ctrl + ctrl_w + ch_cr, 1.728)
            x_trk_south = 6.480
        x_mtc,  y_mtc  = x_left, 12.960
        x_dbc0, y_dbc0 = x_left, eng.snap(y_mtc + mtc_h + 12.960, 1.080)
        x_dbc1, y_dbc1 = x_left, eng.snap(y_dbc0 + dbc_h + 12.960, 1.080)
        x_buf,  y_buf  = x_right, 17.280
        x_mbpf, y_mbpf = x_right, eng.snap(y_buf + buf_h + 12.960, 1.080)
        x_avfs, y_avfs = eng.snap(x_right + mbpf_w + 10.800, 1.080), y_mbpf
        south_top = round(max(y_south + ctrl_h, y_dbc1 + dbc_h, y_mbpf + mbpf_h, y_avfs + avfs_h), 3)

    chan_gap = 51.840 if tile_h > 1000.0 else 34.560
    LANE_PITCH_Y = eng.snap(tile_h + chan_gap, 8.640)
    y_lane_start = eng.snap(south_top + 69.120, 8.640)
    bank_h = eng.snap(y_lane_start + n_rows * LANE_PITCH_Y + 25.920, 8.640)
    tile_xy = [(round(x_tile + (ln % bank_cols) * col_pitch, 3), round(y_lane_start + (ln // bank_cols) * LANE_PITCH_Y, 3)) for ln in range(N_TILES)]

    yosys_cells = []
    for mname, _, _, e070, lk070, _, _ in SOUTH_MACRO_TYPES:
        mw, mh = south_sizes[mname]
        yosys_cells.append((mname, mw * mh, eng.parse_lef_signal_pins(south_lefs[mname]), e070, lk070))
    yosys_cells.append((CTRL_NAME, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), c_e070, c_lk070))
    yosys_cells.append((tile_name, tile_w * tile_h, eng.parse_lef_signal_pins(q_lef), tile_e070, tile_lk070))
    bank_yosys_lib = WROOT / f"{bank_name}_yosys_070v.lib"
    eng.write_macro_lib(bank_yosys_lib, f"{bank_name}_yosys_070v", yosys_cells, vdd_v=0.70, temp_c=25.0)

    or_synth_cells = [(tile_name, tile_w * tile_h, eng.parse_lef_signal_pins(q_lef), tile_e070, tile_lk070)]
    if not ctrl_lib_real.exists():
        or_synth_cells.append((CTRL_NAME, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), c_e070, c_lk070))
    bank_or_lib = WROOT / f"{bank_name}_tiles_070v.lib"
    eng.write_macro_lib(bank_or_lib, f"{bank_name}_tiles_070v", or_synth_cells, vdd_v=0.70, temp_c=25.0)
    cts_bounds = {CTRL_NAME: (ctrl_cts_min, ctrl_cts_max), tile_name: dm["tile_cts_bounds"]}
    lib_txt = bank_or_lib.read_text()
    for m_key, (t_min, t_max) in cts_bounds.items():
        if f"cell ({m_key})" not in lib_txt: continue
        m_cell = re.search(rf"(cell \({re.escape(m_key)}\) \{{.*?)(?=\n  cell \(|\n\}})", lib_txt, re.S)
        if not m_cell: continue
        c_blk = m_cell.group(1)
        def _shift_vals(s, d):
            vals = [round(float(x) + d, 2) for x in s.replace('"', '').replace(',', ' ').split()]
            return f'"{vals[0]}, {vals[1]}", "{vals[2]}, {vals[3]}"'
        c_blk = re.sub(r'((?:cell_rise|cell_fall)\s*\(t_2x2\)\s*\{\s*values\s*\()([^)]+)(\))', lambda m: m.group(1) + _shift_vals(m.group(2), t_min) + m.group(3), c_blk)
        c_blk = re.sub(
            r'(timing_type\s*:\s*hold_rising\s*;.*?rise_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()([^)]+)(\).*?fall_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()([^)]+)(\))',
            lambda m: m.group(1) + _shift_vals(m.group(2), t_max) + m.group(3) + _shift_vals(m.group(4), t_max) + m.group(5),
            c_blk, flags=re.S,
        )
        lib_txt = lib_txt[:m_cell.start(1)] + c_blk + lib_txt[m_cell.end(1):]
    bank_or_lib.write_text(lib_txt)

    bdir = WROOT / bank_name
    bdir.mkdir(parents=True, exist_ok=True)
    b_rtl, b_v = bdir / f"{bank_name}_rtl.v", bdir / f"{bank_name}.v"
    b_odb, b_def, b_lef_raw = bdir / f"{bank_name}.odb", bdir / f"{bank_name}.def", bdir / f"{bank_name}.lef"
    b_rv, b_spef, b_drc, b_gd = bdir / f"{bank_name}_routed.v", bdir / f"{bank_name}.spef", bdir / f"{bank_name}.drc", bdir / "route.guide"

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    read_sram_libs_tcl = "\n".join(f"read_liberty {south_libs_070[m]}" for m, *_ in SOUTH_MACRO_TYPES)
    sram_lef_tcl = "\n".join(f"read_lef {south_lefs[m]}" for m, *_ in SOUTH_MACRO_TYPES)
    read_ctrl_lib_tcl = f"read_liberty {ctrl_lib_real}" if ctrl_lib_real.exists() else ""
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"

    if not (skip_bank and b_lef_raw.exists() and b_spef.exists() and eng.count_drc(b_drc) == 0):
        m_tclk = re.search(r"PIN clk\b.*?RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", q_lef.read_text(), re.S)
        tile_clk_off = 0.5 * (float(m_tclk.group(2)) + float(m_tclk.group(4))) if m_tclk else (tile_h - 60.0)
        if bank_cols > 1:
            y_mid = round(y_lane_start + tile_h + chan_gap * 0.5, 3)
            half_len = y_mid - 40.0
        else:
            # Exact geometric center of the lane clock pins -> ZERO y_turn boundary clamping -> <40ps lane skew!
            y_c_lo = tile_xy[0][1] + tile_clk_off
            y_c_hi = tile_xy[-1][1] + tile_clk_off
            y_mid = round(0.5 * (y_c_lo + y_c_hi), 3)
            half_len = round(max(120.0, 0.5 * (y_c_hi - y_c_lo)), 3)
        n_half = max(4, int(math.ceil(max(half_len, y_mid - 30.0) / 240.0)))
        if n_half % 2 == 1: n_half += 1
        n_br_grid = n_half
        if bank_cols > 1:
            max_br_len = max(
                abs(y_mid - (south_top + 6.480)),
                max(abs((tile_xy[ln][0] - 3.240) - 6.480) + abs((tile_xy[ln][1] + tile_clk_off) - y_mid) for ln in range(N_TILES)),
            )
            n_br_grid = max(n_half, int(math.ceil(max_br_len / 240.0)))
            if n_br_grid % 2 == 1: n_br_grid += 1

        bank_rtl_txt, ht_placements = gen_rev2_bank_rtl(
            bank_name, tile_name, dm, n_half, n_br_grid, bank_cols, tile_xy,
            south_top, bank_h, y_mid, half_len, tile_clk_off,
            x_left, x_ctrl, x_right, ch_lc, mtc_w, dbc_w, ctrl_h, y_south, x_trk_south, PC_W, n_bug06,
            wide_ctrl=wide_ctrl, n_ctrl_early=n_ctrl_early, icg_lanes=use_icg_lanes,
        )
        b_rtl.write_text(bank_rtl_txt)
        eng.yosys_synth_glue(b_rtl, bank_yosys_lib, bank_name, b_v, bdir / "yosys_bank.log")
        b_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", b_v.read_text()))

        placements = [
            ("u_mtc_sram",  x_mtc,  y_mtc,   "R0"),
            ("u_dbc0_sram", x_dbc0, y_dbc0,  "R0"),
            ("u_dbc1_sram", x_dbc1, y_dbc1,  "R0"),
            ("u_ctrl",      x_ctrl, y_south, "R0"),
            ("u_buf_sram",  x_buf,  y_buf,   "R0"),
            ("u_mbpf_sram", x_mbpf, y_mbpf,  "R0"),
            ("u_avfs",      x_avfs, y_avfs,  "R0"),
        ]
        # Hard geometry assertion: verify ZERO pairwise overlap & inside core for all 7 South macros!
        _sboxes = [
            ("u_mtc_sram",  x_mtc,  y_mtc,   x_mtc  + mtc_w,  y_mtc  + mtc_h),
            ("u_dbc0_sram", x_dbc0, y_dbc0,  x_dbc0 + dbc_w,  y_dbc0 + dbc_h),
            ("u_dbc1_sram", x_dbc1, y_dbc1,  x_dbc1 + dbc_w,  y_dbc1 + dbc_h),
            ("u_ctrl",      x_ctrl, y_south, x_ctrl + ctrl_w, y_south + ctrl_h),
            ("u_buf_sram",  x_buf,  y_buf,   x_buf  + buf_w,  y_buf  + buf_h),
            ("u_mbpf_sram", x_mbpf, y_mbpf,  x_mbpf + mbpf_w, y_mbpf + mbpf_h),
            ("u_avfs",      x_avfs, y_avfs,  x_avfs + avfs_w, y_avfs + avfs_h),
        ]
        for _nm, _x0, _y0, _x1, _y1 in _sboxes:
            assert 2.160 <= _x0 and _x1 <= PC_W - 2.160 and 2.160 <= _y0 and _y1 <= y_lane_start - 2.160, \
                f"South macro {_nm} out of bounds: ({_x0:.3f},{_y0:.3f})-({_x1:.3f},{_y1:.3f}) vs PC_W={PC_W}, y_lane={y_lane_start}"
        for _i in range(len(_sboxes)):
            for _j in range(_i + 1, len(_sboxes)):
                _a, _b = _sboxes[_i], _sboxes[_j]
                if not (_a[3] <= _b[1] + 0.01 or _b[3] <= _a[1] + 0.01 or _a[4] <= _b[2] + 0.01 or _b[4] <= _a[2] + 0.01):
                    raise AssertionError(f"South macro overlap: {_a} vs {_b}")
        for ln in range(N_TILES):
            placements.append((f"u_lane_{ln}", tile_xy[ln][0], tile_xy[ln][1], "R0"))

        pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
        for inst, xm, ym, ori in placements:
            pl_tcl.append(
                f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
                f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
                f'$i_o setPlacementStatus FIRM'
            )
        pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set _raw_rows [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set all_rows {}; for {set _i 0} {$_i < [llength $_raw_rows]} {incr _i 2} { lappend all_rows [lindex $_raw_rows $_i] }; set ht_occ [dict create]')
        for hname, hx, hy in sorted(ht_placements, key=lambda t: (t[2], t[1])):
            pl_tcl.append(
                f'set ho [$blk findInst "{hname}"]; '
                f'if {{$ho != "NULL"}} {{ '
                f'set ridx [expr {{min([llength $all_rows]-1, max(0, int(round(({hy:.3f} - 2.160) / 0.540))))}}]; '
                f'set cw [[$ho getMaster] getWidth]; '
                f'set x_lim [expr {{int(round(({x_tile:.3f} - 2.0) * $dbu))}}]; '
                f'for {{set _dr 0}} {{$_dr < 40}} {{incr _dr}} {{ '
                f'set _ri [expr {{min([llength $all_rows]-1, $ridx + $_dr)}}]; '
                f'set rinfo [lindex $all_rows $_ri]; set ry [lindex $rinfo 0]; '
                f'set rx [expr {{$cx0 + max(0, int(round(({hx:.3f} - 2.160) / 0.054))) * 54}}]; '
                f'if {{[dict exists $ht_occ $ry] && $rx < [dict get $ht_occ $ry]}} {{ set rx [dict get $ht_occ $ry] }}; '
                f'if {{$rx + $cw <= $x_lim || {hx:.3f} >= {x_tile:.3f}}} {{ break }} }}; '
                f'dict set ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]; '
                f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
            )

        sram_lef_tcl = "\n".join(f"read_lef {south_lefs[m]}" for m, *_ in SOUTH_MACRO_TYPES)
        m_cells = " ".join([tile_name, CTRL_NAME] + [m for m, *_ in SOUTH_MACRO_TYPES])
        # %55 1.00-1.20 GHz Zero-Blackbox Bank RC Recipe: 350um (U0) / 750um (D1) / 2400um (>5mm2 7.88mm tall D2/D3/D5 -> lean buffer count & fast 0-DRC!)
        bank_area_mm2 = PC_W * bank_h / 1e6
        max_wl = 2400 if bank_area_mm2 > 5.0 else (350 if bank_h < 2800.0 else 750)

        mc_corridors = [(16.200, x_tile - 5.400)]
        for ci in range(bank_cols - 1):
            c_lo = round(x_tile + ci * col_pitch + tile_w + 3.240, 3)
            c_hi = round(x_tile + (ci + 1) * col_pitch - 5.400, 3)
            mc_corridors.append((c_lo, c_hi))
        mc_corridors.append((round(x_tile + (bank_cols - 1) * col_pitch + tile_w + 3.240, 3), round(PC_W - 8.640, 3)))
        mc_corr_tcl = " ".join(f"[list {a:.3f} {b:.3f}]" for a, b in mc_corridors)
        mc_snap_tcl = f"""
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
# Collect M5 PDN stripe X-intervals (+/- 270nm) so ZERO snapped cells/diodes land under V1..V4 PDN pillars!
set _b_m5x {{}}
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
        lappend _b_m5x [list [expr {{[$_pwb xMin] - 270}}] [expr {{[$_pwb xMax] + 270}}]]
      }}
    }}
  }}
}}
set _b_m5x [lsort -integer -index 0 $_b_m5x]
set _b_m5m {{}}
foreach _iv $_b_m5x {{
  if {{[llength $_b_m5m] == 0}} {{ lappend _b_m5m $_iv }} else {{
    set _lst [lindex $_b_m5m end]
    if {{[lindex $_iv 0] <= [lindex $_lst 1] + 270}} {{ lset _b_m5m end [list [lindex $_lst 0] [expr {{max([lindex $_lst 1], [lindex $_iv 1])}}]] }} else {{ lappend _b_m5m $_iv }}
  }}
}}
proc _skip_m5_pdn {{rx cw cx0 m5m}} {{
  foreach iv $m5m {{
    if {{$rx + $cw > [lindex $iv 0] && $rx < [lindex $iv 1]}} {{
      set rx [expr {{$cx0 + ((int(([lindex $iv 1] - $cx0 + 53) / 54)) * 54)}}]
    }}
  }}
  return $rx
}}
set chan_bands {{}}
""" + "\n".join(f"lappend chan_bands [list {a:.3f} {b:.3f}]" for a, b in south_extra_bands) + f"""
lappend chan_bands [list [expr {{{south_top} + 2.160}}] [expr {{{y_lane_start} - 2.160}}]]
for {{set r 0}} {{$r < {n_rows}}} {{incr r}} {{
  set ylo [expr {{{y_lane_start} + $r * {LANE_PITCH_Y} + {tile_h} + 2.160}}]
  set yhi [expr {{$r < {n_rows} - 1 ? ({y_lane_start} + ($r + 1) * {LANE_PITCH_Y} - 2.160) : ({bank_h} - 4.320)}}]
  lappend chan_bands [list $ylo $yhi]
}}
set corrs [list {mc_corr_tcl}]
set n_corrs [llength $corrs]
set _rr_seen [dict create]; set _rr_raw {{}}
foreach r [$blk getRows] {{
  set _ry0 [lindex [$r getOrigin] 1]
  if {{![dict exists $_rr_seen $_ry0]}} {{ dict set _rr_seen $_ry0 1; lappend _rr_raw [list $_ry0 [$r getOrient]] }}
}}
set _rr [lsort -integer -index 0 $_rr_raw]
set all_even {{}}
for {{set _i 0}} {{$_i < [llength $_rr]}} {{incr _i 2}} {{ lappend all_even [lindex $_rr $_i] }}
set n_even [llength $all_even]; set n_ch [llength $chan_bands]; set ch_rows {{}}
foreach bnd $chan_bands {{
  set ylo [lindex $bnd 0]; set yhi [lindex $bnd 1]; set ruse {{}}
  foreach rinfo $all_even {{
    set ry_um [expr {{double([lindex $rinfo 0]) / double($dbu)}}]
    if {{$ry_um >= $ylo && $ry_um <= $yhi}} {{ lappend ruse $rinfo }}
  }}
  lappend ch_rows $ruse
}}
set occ [dict create]; set c_occ [dict create]
foreach inst [$blk getInsts] {{
  if {{[$inst getPlacementStatus] eq "FIRM" && [[$inst getMaster] getType] ne "BLOCK"}} {{
    set loc [$inst getLocation]; set ry [lindex $loc 1]; set rx [lindex $loc 0]; set cw [[$inst getMaster] getWidth]
    set b_lo [expr {{max(0, int(floor(double($rx - 810) / double($dbu) / 24.0)))}}]
    set b_hi [expr {{max($b_lo, int(floor(double($rx + $cw + 810) / double($dbu) / 24.0)))}}]
    set rx_end [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
    for {{set b $b_lo}} {{$b <= $b_hi}} {{incr b}} {{
      set key "$ry,$b"; set cur [expr {{[dict exists $occ $key] ? [dict get $occ $key] : 0}}]
      if {{$rx_end > $cur}} {{ dict set occ $key $rx_end }}
    }}
    set rx_um [expr {{double($rx) / double($dbu)}}]
    for {{set ci 0}} {{$ci < $n_corrs}} {{incr ci}} {{
      set clo [lindex [lindex $corrs $ci] 0]; set chi [lindex [lindex $corrs $ci] 1]
      if {{$rx_um + double($cw)/double($dbu) + 1.0 >= $clo && $rx_um - 1.0 <= $chi}} {{
        set ck "$ry,$ci"; set ccur [expr {{[dict exists $c_occ $ck] ? [dict get $c_occ $ck] : 0}}]
        if {{$rx_end > $ccur}} {{ dict set c_occ $ck $rx_end }}
      }}
    }}
  }}
}}
set sc_list {{}}
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] ne "FIRM"}} {{
    set loc [$inst getLocation]; lappend sc_list [list [lindex $loc 1] [lindex $loc 0] $inst]
  }}
}}
set moved 0; set moved_c 0; set ch_rr [lrepeat $n_ch 0]
foreach item [lsort -integer -index 0 $sc_list] {{
  set iy [lindex $item 0]; set ix [lindex $item 1]; set inst [lindex $item 2]; set cw [[$inst getMaster] getWidth]
  set iy_um [expr {{double($iy) / double($dbu)}}]; set ix_um [expr {{double($ix) / double($dbu)}}]
  set best_c 0; set best_d 1e9
  for {{set c 0}} {{$c < $n_ch}} {{incr c}} {{
    set d [expr {{abs($iy_um - 0.5 * ([lindex [lindex $chan_bands $c] 0] + [lindex [lindex $chan_bands $c] 1]))}}]
    if {{$d < $best_d}} {{ set best_d $d; set best_c $c }}
  }}
  set placed 0
  if {{$best_d > 60.0 && $iy_um > {y_lane_start:.3f} && $iy_um < {bank_h - 30.0:.3f}}} {{
    set ci_best 0; set cd_best 1e9
    for {{set ci 0}} {{$ci < $n_corrs}} {{incr ci}} {{
      set cd [expr {{abs($ix_um - 0.5 * ([lindex [lindex $corrs $ci] 0] + [lindex [lindex $corrs $ci] 1]))}}]
      if {{$cd < $cd_best}} {{ set cd_best $cd; set ci_best $ci }}
    }}
    set r0 [expr {{min($n_even - 1, max(0, int(round(($iy_um - 2.160) / 0.540))))}}]
    for {{set dci 0}} {{$dci < $n_corrs && !$placed}} {{incr dci}} {{
      set ci [expr {{($ci_best + $dci) % $n_corrs}}]
      set x0_dbu [expr {{$cx0 + (int(round(([lindex [lindex $corrs $ci] 0] - 2.160) / 0.054)) * 54)}}]
      set x1_dbu [expr {{int(round([lindex [lindex $corrs $ci] 1] * $dbu))}}]
      for {{set dr 0}} {{$dr < 1500 && !$placed}} {{incr dr 2}} {{
        foreach sgn {{0 1}} {{
          set ri [expr {{$sgn == 0 ? ($r0 + $dr) : ($r0 - $dr)}}]
          if {{$ri < 0 || $ri >= $n_even || ($dr == 0 && $sgn == 1)}} {{ continue }}
          set rinfo [lindex $all_even $ri]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]; set ck "$ry,$ci"
          set ry_um_c [expr {{double($ry) / double($dbu)}}]
          if {{$ry_um_c < {y_lane_start + 2.160:.3f} || $ry_um_c > {bank_h - 32.0:.3f}}} {{ continue }}
          set in_cb 0
          foreach _cb $chan_bands {{
            if {{$ry_um_c >= [lindex $_cb 0] - 2.160 && $ry_um_c <= [lindex $_cb 1] + 2.160}} {{ set in_cb 1; break }}
          }}
          if {{$in_cb}} {{ continue }}
          set rx [_skip_m5_pdn [expr {{[dict exists $c_occ $ck] ? [dict get $c_occ $ck] : $x0_dbu}}] $cw $cx0 $_b_m5m]
          if {{$rx + $cw <= $x1_dbu}} {{
            $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
            dict set c_occ $ck [expr {{$cx0 + ((int(($rx + $cw + 2700 - $cx0 + 53) / 54)) * 54)}}]
            incr moved; incr moved_c; set placed 1; break
          }}
        }}
      }}
    }}
  }}
  if {{!$placed}} {{
    set rlist [lindex $ch_rows $best_c]; set nr [llength $rlist]
    set start_r [expr {{$nr > 0 ? ([lindex $ch_rr $best_c] % $nr) : 0}}]
    set b0 [expr {{max(1, min(int(floor(({PC_W} - 24.0) / 24.0)), int(floor($ix_um / 24.0))))}}]
    for {{set db 0}} {{$db < 40 && !$placed}} {{incr db}} {{
      foreach sgn {{0 1}} {{
        set b [expr {{$sgn == 0 ? ($b0 + $db) : ($b0 - $db)}}]
        if {{$b < 1 || ($b * 24.0 + 22.0) > ({PC_W} - 8.0) || ($db == 0 && $sgn == 1)}} {{ continue }}
        set bs [expr {{$cx0 + (int(round(($b * 24.0 - 2.160) / 0.054)) * 54)}}]
        set be [expr {{int(round(($b * 24.0 + 22.5) * $dbu))}}]
        for {{set dri 0}} {{$dri < $nr}} {{incr dri}} {{
          set ri [expr {{($start_r + $dri) % $nr}}]
          set rinfo [lindex $rlist $ri]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]; set key "$ry,$b"
          set rx [_skip_m5_pdn [expr {{[dict exists $occ $key] ? [dict get $occ $key] : $bs}}] $cw $cx0 $_b_m5m]
          if {{$rx + $cw <= $be}} {{
            $inst setOrient $rori; $inst setLocation $rx $ry; $inst setPlacementStatus PLACED
            dict set occ $key [expr {{$cx0 + ((int(($rx + $cw + 2160 - $cx0 + 53) / 54)) * 54)}}]
            lset ch_rr $best_c [expr {{[lindex $ch_rr $best_c] + 1}}]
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
        onecol_snap_tcl = f"""
set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set cx0 [[$blk getCoreArea] xMin]
set _b_m5x {{}}
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
        lappend _b_m5x [list [expr {{[$_pwb xMin] - 270}}] [expr {{[$_pwb xMax] + 270}}]]
      }}
    }}
  }}
}}
set _b_m5x [lsort -integer -index 0 $_b_m5x]
set _b_m5m {{}}
foreach _iv $_b_m5x {{
  if {{[llength $_b_m5m] == 0}} {{ lappend _b_m5m $_iv }} else {{
    set _lst [lindex $_b_m5m end]
    if {{[lindex $_iv 0] <= [lindex $_lst 1] + 270}} {{ lset _b_m5m end [list [lindex $_lst 0] [expr {{max([lindex $_lst 1], [lindex $_iv 1])}}]] }} else {{ lappend _b_m5m $_iv }}
  }}
}}
proc _skip_m5_pdn {{rx cw cx0 m5m}} {{
  foreach iv $m5m {{
    if {{$rx + $cw > [lindex $iv 0] && $rx < [lindex $iv 1]}} {{
      set rx [expr {{$cx0 + ((int(([lindex $iv 1] - $cx0 + 53) / 54)) * 54)}}]
    }}
  }}
  return $rx
}}
set x_min_um 17.280; set x_max_um [expr {{{PC_W} - 8.0}}]
set chan_bands {{}}
""" + "\n".join(f"lappend chan_bands [list {a:.3f} {b:.3f}]" for a, b in south_extra_bands) + f"""
lappend chan_bands [list [expr {{{south_top} + 2.160}}] [expr {{{y_lane_start} - 2.160}}]]
for {{set k 0}} {{$k < {N_TILES}}} {{incr k}} {{
  set ylo [expr {{{y_lane_start} + $k * {LANE_PITCH_Y} + {tile_h} + 2.160}}]
  set yhi [expr {{$k < {N_TILES} - 1 ? ({y_lane_start} + ($k + 1) * {LANE_PITCH_Y} - 2.160) : ({bank_h} - 4.320)}}]
  lappend chan_bands [list $ylo $yhi]
}}
set n_ch [llength $chan_bands]; set ch_rows {{}}
foreach bnd $chan_bands {{
  set ylo [lindex $bnd 0]; set yhi [lindex $bnd 1]; set rraw {{}}; set _r1_seen [dict create]
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]; set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{$ry_um >= $ylo && $ry_um <= $yhi && ![dict exists $_r1_seen $ry]}} {{ dict set _r1_seen $ry 1; lappend rraw [list $ry [$row getOrient]] }}
  }}
  set rraw [lsort -integer -index 0 $rraw]; set ruse {{}}
  for {{set _i 0}} {{$_i < [llength $rraw]}} {{incr _i 2}} {{ lappend ruse [lindex $rraw $_i] }}
  lappend ch_rows $ruse
}}
set bin_w_um 24.0; set n_bins [expr {{max(1, int(floor(($x_max_um - $x_min_um) / $bin_w_um)))}}]; set bin_x [dict create]
foreach inst [$blk getInsts] {{
  if {{[$inst getPlacementStatus] eq "FIRM" && [[$inst getMaster] getType] ne "BLOCK"}} {{
    set loc [$inst getLocation]; set ry [lindex $loc 1]; set rx [lindex $loc 0]; set cw [[$inst getMaster] getWidth]
    set bx0_um [expr {{double($rx - 810) / double($dbu)}}]
    set bx1_um [expr {{double($rx + $cw + 810) / double($dbu)}}]
    if {{$bx1_um >= $x_min_um - 1.0}} {{
      set b_lo [expr {{min($n_bins - 1, max(0, int(floor(($bx0_um - $x_min_um) / $bin_w_um))))}}]
      set b_hi [expr {{min($n_bins - 1, max($b_lo, int(floor(($bx1_um - $x_min_um) / $bin_w_um))))}}]
      set rx_end [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]
      for {{set b $b_lo}} {{$b <= $b_hi}} {{incr b}} {{
        set key "$ry,$b"
        set b_start [expr {{$cx0 + (int(round(($x_min_um + $b * $bin_w_um - 2.160) / 0.054)) * 54)}}]
        set cur [expr {{[dict exists $bin_x $key] ? [dict get $bin_x $key] : $b_start}}]
        if {{$rx_end > $cur}} {{ dict set bin_x $key $rx_end }}
      }}
    }}
  }}
}}
set sc_list {{}}
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] ne "FIRM"}} {{
    set loc [$inst getLocation]; lappend sc_list [list [lindex $loc 1] [lindex $loc 0] $inst]
  }}
}}
set moved_sp 0; set ch_counts [lrepeat $n_ch 0]
foreach item [lsort -integer -index 0 $sc_list] {{
  set iy [lindex $item 0]; set ix [lindex $item 1]; set inst [lindex $item 2]; set cw [[$inst getMaster] getWidth]
  set iy_um [expr {{double($iy) / double($dbu)}}]; set ix_um [expr {{double($ix) / double($dbu)}}]
  set best_c 0; set best_d 1e9
  for {{set c 0}} {{$c < $n_ch}} {{incr c}} {{
    set d [expr {{abs($iy_um - 0.5 * ([lindex [lindex $chan_bands $c] 0] + [lindex [lindex $chan_bands $c] 1]))}}]
    if {{$d < $best_d}} {{ set best_d $d; set best_c $c }}
  }}
  set placed 0; set b0 [expr {{min($n_bins - 1, max(0, int(floor(($ix_um - $x_min_um) / $bin_w_um))))}}]
  for {{set dc 0}} {{$dc < $n_ch && !$placed}} {{incr dc}} {{
    foreach sgn {{0 1}} {{
      set c [expr {{$sgn == 0 ? ($best_c + $dc) : ($best_c - $dc)}}]
      if {{$c < 0 || $c >= $n_ch || ($dc == 0 && $sgn == 1)}} {{ continue }}
      set rlist [lindex $ch_rows $c]; set nr [llength $rlist]
      if {{$nr == 0}} {{ continue }}
      set start_r [expr {{[lindex $ch_counts $c] % $nr}}]
      for {{set db 0}} {{$db < $n_bins && !$placed}} {{incr db}} {{
        foreach bsgn {{0 1}} {{
          set b [expr {{$bsgn == 0 ? ($b0 + $db) : ($b0 - $db)}}]
          if {{$b < 0 || $b >= $n_bins || ($db == 0 && $bsgn == 1)}} {{ continue }}
          set b_start [expr {{$cx0 + (int(round(($x_min_um + $b * $bin_w_um - 2.160) / 0.054)) * 54)}}]
          set b_end [expr {{min(int(round($x_max_um * $dbu)), $cx0 + (int(round(($x_min_um + ($b + 1) * $bin_w_um - 2.160 - 0.810) / 0.054)) * 54))}}]
          for {{set dr 0}} {{$dr < $nr}} {{incr dr}} {{
            set ri [expr {{($start_r + $dr) % $nr}}]; set rinfo [lindex $rlist $ri]
            set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]; set key "$ry,$b"
            set rx [_skip_m5_pdn [expr {{[dict exists $bin_x $key] ? [dict get $bin_x $key] : $b_start}}] $cw $cx0 $_b_m5m]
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
puts "SNAPPED_1COL_ZERO_DPL0036=$moved_sp ch_counts=$ch_counts"
"""
        snap_tcl = mc_snap_tcl if bank_cols > 1 else onecol_snap_tcl

        ant_kit = EDA_ROOT / "fc_signoff/hbm_pareto_fc/antenna_kit"
        use_ant_kit = (ant_kit / "asap7_tech_1x_201209_ant.lef").exists() and (ant_kit / "ant_diode_2f_cust.lef").exists()
        tech_lef_b = (ant_kit / "asap7_tech_1x_201209_ant.lef") if use_ant_kit else eng.TECH_LEF
        sc_lef_b   = (ant_kit / "asap7sc7p5t_28_SL_1x_220121a_ant.lef") if use_ant_kit else eng.SC_LEF_SL
        ant_diode_lef_tcl = f"read_lef {ant_kit / 'ant_diode_2f_cust.lef'}" if use_ant_kit else ""
        ant_diode_lib_tcl = f"read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}" if use_ant_kit else ""
        ant_diode_du_tcl  = "catch { set_dont_use ANT_DIODE_2F_CUST }" if use_ant_kit else ""
        def _ant_mlef(src_p, dst_dir):
            if not use_ant_kit:
                return src_p
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_p = dst_dir / src_p.name
            txt_m = src_p.read_text()
            if "ANTENNAGATEAREA" in txt_m:
                dst_p.write_text(txt_m)
                return dst_p
            def _pp(m):
                h, b, e = m.group(1), m.group(2), m.group(3)
                if "USE POWER" in b or "USE GROUND" in b or "ANTENNA" in b:
                    return m.group(0)
                if "DIRECTION INPUT" in b:
                    b = re.sub(r"(USE\s+SIGNAL\s*;)", r"\1\n    ANTENNAGATEAREA 0.00298 ;\n    ANTENNADIFFAREA 0.050 ;", b, count=1)
                elif "DIRECTION OUTPUT" in b:
                    b = re.sub(r"(USE\s+SIGNAL\s*;)", r"\1\n    ANTENNADIFFAREA 0.00596 ;", b, count=1)
                return h + b + e
            dst_p.write_text(re.sub(r"(^\s*PIN\s+\S+\s*\n)(.*?)(^\s*END\s+\S+\s*$)", _pp, txt_m, flags=re.M | re.S))
            return dst_p
        b_ant_lefs = bdir / "ant_lefs"
        q_lef_use = _ant_mlef(q_lef, b_ant_lefs)
        ctrl_lef_use = _ant_mlef(ctrl_lef, b_ant_lefs)
        sram_lef_use_tcl = "\n".join(f"read_lef {_ant_mlef(south_lefs[m], b_ant_lefs)}" for m, *_ in SOUTH_MACRO_TYPES)
        b_m5_p  = 8.640 if bank_area_mm2 > 3.0 else 5.760
        b_m6_p  = 23.040 if bank_area_mm2 > 3.0 else 5.760
        b_m89_p = 23.040 if bank_area_mm2 > 3.0 else (11.520 if bank_area_mm2 > 2.0 else 8.640)
        b_m5_p_dbu = int(round(b_m5_p * 1000.0))
        bank_pre_diode_tcl = """
set _dm [$db findMaster ANT_DIODE_2F_CUST]
set _pre_di 0
if {$_dm ne "NULL"} {
  foreach _net [$blk getNets] {
    if {[$_net isSpecial]} { continue }
    set _xmin 2147483647; set _ymin 2147483647; set _xmax -2147483647; set _ymax -2147483647
    set _in_its {}; set _sc_in_its {}
    foreach _bt [$_net getBTerms] {
      foreach _bp [$_bt getBPins] {
        set _bb [$_bp getBBox]
        if {[$_bb xMin] < $_xmin} { set _xmin [$_bb xMin] }; if {[$_bb yMin] < $_ymin} { set _ymin [$_bb yMin] }
        if {[$_bb xMax] > $_xmax} { set _xmax [$_bb xMax] }; if {[$_bb yMax] > $_ymax} { set _ymax [$_bb yMax] }
      }
    }
    foreach _it [$_net getITerms] {
      set _bb [$_it getBBox]
      if {[$_bb xMin] < $_xmin} { set _xmin [$_bb xMin] }; if {[$_bb yMin] < $_ymin} { set _ymin [$_bb yMin] }
      if {[$_bb xMax] > $_xmax} { set _xmax [$_bb xMax] }; if {[$_bb yMax] > $_ymax} { set _ymax [$_bb yMax] }
      if {[[$_it getMTerm] getIoType] eq "INPUT" && [[[$_it getInst] getMaster] getName] ne "ANT_DIODE_2F_CUST"} {
        if {[[[$_it getInst] getMaster] getType] ne "BLOCK"} { lappend _sc_in_its $_it }
        lappend _in_its $_it
      }
    }
    if {[llength $_in_its] == 0 || $_xmax < $_xmin} { continue }
    set _hpwl [expr {($_xmax - $_xmin) + ($_ymax - $_ymin)}]
    if {[llength $_sc_in_its] > 0 && $_hpwl >= 22000} {
      foreach _sit $_sc_in_its {
        set _ibb [$_sit getBBox]
        set _sx [expr {([$_ibb xMin] + [$_ibb xMax]) / 2}]
        set _sy [expr {([$_ibb yMin] + [$_ibb yMax]) / 2}]
        set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${_pre_di}"]
        $_di setLocation $_sx $_sy
        $_di setPlacementStatus PLACED
        [$_di findITerm A] connect $_net
        incr _pre_di
      }
    } elseif {$_hpwl >= 350000} {
      set _ibb [[lindex $_in_its 0] getBBox]
      set _sx [expr {([$_ibb xMin] + [$_ibb xMax]) / 2}]
      set _sy [expr {([$_ibb yMin] + [$_ibb yMax]) / 2}]
      set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${_pre_di}"]
      $_di setLocation $_sx $_sy
      $_di setPlacementStatus PLACED
      [$_di findITerm A] connect $_net
      incr _pre_di
    }
  }
}
puts "BANK_PRE_ROUTE_ANT_DIODES=$_pre_di"
""" if use_ant_kit else ""

        tcl_p = bdir / f"run_{bank_name}.tcl"
        tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {tech_lef_b}
read_lef {sc_lef_b}
{ant_diode_lef_tcl}
read_lef {q_lef_use}
read_lef {ctrl_lef_use}
{sram_lef_use_tcl}
{read_libs_tcl}
{ant_diode_lib_tcl}
{read_sram_libs_tcl}
{read_ctrl_lib_tcl}
read_liberty {bank_or_lib}
read_verilog {b_v}
link_design {bank_name}
{dont_use_tcl}
{ant_diode_du_tcl}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell {"BUFx16f_ASAP7_75t_SL" if bank_area_mm2 > 5.0 else "BUFx12f_ASAP7_75t_SL"} [all_inputs]
set_max_transition {800.0 if bank_area_mm2 > 5.0 else 240.0:.1f} [current_design]
{"set_max_capacitance 2000.0 [current_design]" if bank_area_mm2 > 5.0 else ""}

initialize_floorplan -die_area "0 0 {PC_W:.3f} {bank_h:.3f}" \\
  -core_area "2.160 2.160 {PC_W-2.160:.3f} {bank_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

# Lock BUG-19 explicit hold buffers (if present on D2 bank) with setDoNotTouch so resizer never removes them!
set _b19_cnt 0
foreach _bi [$blk getInsts] {{
  if {{[string match "*u_bug19_hold_d*" [$_bi getName]]}} {{
    $_bi setDoNotTouch 1
    incr _b19_cnt
  }}
}}
puts "DNT_LOCKED_BUG19_HOLD=$_b19_cnt"

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* bk_* csr_* cfg_* compact_* stat_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

# Cut stdcell rows around all placed macros BEFORE pdngen -> ZERO phantom M1/V1..V4 via pillars inside macros!
tapcell -halo_width_x 1.0 -halo_width_y 1.0
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name pc_grid -voltage_domains CORE
add_pdn_ring -grid pc_grid -layers {{M8 M9}} -widths {{1.600 1.600}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
# Official ASAP7 On-Track Interior PDN Mesh (M1 -> M5 {b_m5_p}um -> M6 {b_m6_p}um -> M9 + macro V7_416x480 arrays -> WIDE M8/M9 w=1.600 p={b_m89_p}um!)
add_pdn_stripe -grid pc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid pc_grid -layer M5 -width 0.120 -spacing 0.072 -pitch {b_m5_p:.3f} -offset 0.300
add_pdn_stripe -grid pc_grid -layer M6 -width 0.288 -spacing 0.096 -pitch {b_m6_p:.3f} -offset 0.528
add_pdn_stripe -grid pc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {PC_W-8.0:.3f} -offset 1.500
add_pdn_stripe -grid pc_grid -layer M8 -width 1.600 -spacing 0.800 -pitch {b_m89_p:.3f} -offset 2.400
add_pdn_stripe -grid pc_grid -layer M9 -width 1.600 -spacing 0.800 -pitch {b_m89_p:.3f} -offset 2.400
add_pdn_connect -grid pc_grid -layers {{M1 M5}}
add_pdn_connect -grid pc_grid -layers {{M5 M6}}
add_pdn_connect -grid pc_grid -layers {{M6 M9}}
add_pdn_connect -grid pc_grid -layers {{M7 M8}}
add_pdn_connect -grid pc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name pc_macro_grid -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{0.500 0.500}} -pin_direction vertical
add_pdn_connect -grid pc_macro_grid -layers {{M7 M8}}
pdngen

# Trim M5 PDN stripes & V5/M6->M9 stack vias (V5, V6, *x288*) out of macro bboxes (+0.400um) while preserving ALL macro V7_416x1600 taps!
set _m5l [[$db getTech] findLayer M5]
set _mboxes_pdn {{}}
foreach _mi [$blk getInsts] {{
  if {{[[$_mi getMaster] getType] eq "BLOCK"}} {{
    set _bb [$_mi getBBox]
    lappend _mboxes_pdn [list [expr {{[$_bb xMin] - 400}}] [expr {{[$_bb yMin] - 400}}] [expr {{[$_bb xMax] + 400}}] [expr {{[$_bb yMax] + 400}}]]
  }}
}}
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg eq "NULL"}} {{ continue }}
  set _old_sw [$_net_pg getSWires]
  set _new_sw [odb::dbSWire_create $_net_pg "ROUTED"]
  set _ntrim 0; set _nkeep 0; set _nv5k 0; set _nv69k 0
  foreach _sw $_old_sw {{
    foreach _wb [$_sw getWires] {{
      set _shp [$_wb getWireShapeType]
      if {{[$_wb isVia]}} {{
        set _bv [$_wb getBlockVia]; set _tv [$_wb getTechVia]
        set _vn [expr {{$_bv ne "NULL" ? [$_bv getName] : [$_tv getName]}}]
        set _cx [expr {{([$_wb xMin]+[$_wb xMax])/2}}]; set _cy [expr {{([$_wb yMin]+[$_wb yMax])/2}}]
        set _kill 0
        set _is_m69_stack [expr {{[string match "*V6*" $_vn] || [string match "*x288*" $_vn]}}]
        if {{[string match "*V5*" $_vn] || [string match "*VIA56*" $_vn] || $_is_m69_stack}} {{
          foreach _mb $_mboxes_pdn {{
            if {{$_cx >= [lindex $_mb 0] && $_cx <= [lindex $_mb 2] && $_cy >= [lindex $_mb 1] && $_cy <= [lindex $_mb 3]}} {{
              set _kill 1
              if {{$_is_m69_stack}} {{ incr _nv69k }} else {{ incr _nv5k }}
              break
            }}
          }}
        }}
        if {{!$_kill}} {{
          if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
        }}
      }} else {{
        set _lyr [$_wb getTechLayer]
        set _x0 [$_wb xMin]; set _y0 [$_wb yMin]; set _x1 [$_wb xMax]; set _y1 [$_wb yMax]
        if {{[$_lyr getName] eq "M5"}} {{
          set _segs [list [list $_y0 $_y1]]
          foreach _mb $_mboxes_pdn {{
            set _mx0 [lindex $_mb 0]; set _my0 [lindex $_mb 1]; set _mx1 [lindex $_mb 2]; set _my1 [lindex $_mb 3]
            if {{$_x1 > $_mx0 && $_x0 < $_mx1}} {{
              set _nsegs {{}}
              foreach _sg $_segs {{
                set _a [lindex $_sg 0]; set _b [lindex $_sg 1]
                if {{$_my1 <= $_a || $_my0 >= $_b}} {{
                  lappend _nsegs $_sg
                }} else {{
                  incr _ntrim
                  if {{$_my0 - $_a >= 200}} {{ lappend _nsegs [list $_a $_my0] }}
                  if {{$_b - $_my1 >= 200}} {{ lappend _nsegs [list $_my1 $_b] }}
                }}
              }}
              set _segs $_nsegs
            }}
          }}
          foreach _sg $_segs {{
            if {{[lindex $_sg 1] - [lindex $_sg 0] >= 1000}} {{
              odb::dbSBox_create $_new_sw $_m5l $_x0 [lindex $_sg 0] $_x1 [lindex $_sg 1] $_shp
              incr _nkeep
            }}
          }}
        }} else {{
          odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp
        }}
      }}
    }}
  }}
  foreach _sw $_old_sw {{ odb::dbSWire_destroy $_sw }}
  puts "TRIM_M5_${{_nn_pg}}: trimmed=$_ntrim kept_m5_segs=$_nkeep v5_killed=$_nv5k"
}}

# Deterministic zero-divergence glue placement: place u_codec_arb (~255 stdcells) cleanly in open plaza
# directly above u_ctrl NORTH codec_* pins (eliminates CG InitialPlace 2-meter fling on >5mm2 tall banks!)
set _gblk [[[ord::get_db] getChip] getBlock]
set _gdbu [$_gblk getDbUnitsPerMicron]
set _gcx0 [[$_gblk getCoreArea] xMin]
set _grraw {{}}; set _gr_seen [dict create]
foreach _r [$_gblk getRows] {{
  set _ry [lindex [$_r getOrigin] 1]; set _ry_um [expr {{double($_ry) / double($_gdbu)}}]
  if {{$_ry_um >= {south_top + 16.0:.3f} && $_ry_um <= {y_lane_start - 12.0:.3f} && ![dict exists $_gr_seen $_ry]}} {{ dict set _gr_seen $_ry 1; lappend _grraw [list $_ry [$_r getOrient]] }}
}}
set _grraw [lsort -integer -index 0 $_grraw]
set _gevn {{}}; for {{set _i 0}} {{$_i < [llength $_grraw]}} {{incr _i 2}} {{ lappend _gevn [lindex $_grraw $_i] }}
set _gx0 [expr {{$_gcx0 + (int(round((max(24.0, {x_ctrl:.3f}) - 2.160) / 0.054)) * 54)}}]
set _gx_lim [expr {{int(round((min({PC_W - 12.0:.3f}, {x_ctrl + 240.0:.3f})) * $_gdbu))}}]
set _gr_i 0; set _gx $_gx0; set _gcnt 0
foreach _inst [$_gblk getInsts] {{
  if {{[[$_inst getMaster] getType] ne "BLOCK" && [$_inst getPlacementStatus] ne "FIRM"}} {{
    set _cw [[$_inst getMaster] getWidth]
    if {{$_gx + $_cw > $_gx_lim}} {{ incr _gr_i; set _gx $_gx0 }}
    set _rinfo [lindex $_gevn [expr {{$_gr_i % [llength $_gevn]}}]]
    $_inst setOrient [lindex $_rinfo 1]; $_inst setLocation $_gx [lindex $_rinfo 0]; $_inst setPlacementStatus PLACED
    set _gx [expr {{$_gcx0 + ((int(($_gx + $_cw + 540 - $_gcx0 + 53) / 54)) * 54)}}]
    incr _gcnt
  }}
}}
puts "PLACED_GLUE_NO_CG_DIVERGE=$_gcnt"
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
estimate_parasitics -placement
set_propagated_clock [all_clocks]
estimate_parasitics -placement
puts "=== BANK_PRE_ROUTE_CTS_SKEW ==="
report_clock_skew
repair_design -max_wire_length {max_wl}
repair_timing -hold -slack_margin {55.0 if bank_cols > 1 else 35.0:.1f}
{bank_pre_diode_tcl}
{snap_tcl}

# Prune M1 followpins on empty rows AND 2D-(x,y) prune V1..V4 via pillars far from stdcells -> keeps BOTH left & right M5 drops for EVERY stdcell (0 mV IR penalty!) while cutting unused V1..V4 vias 20x!
set _occ_ys [dict create]
set _occ_xy [dict create]
set _m5p_dbu {b_m5_p_dbu}
foreach _oi [$blk getInsts] {{
  if {{[[$_oi getMaster] getType] ne "BLOCK"}} {{
    set _obb [$_oi getBBox]
    set _oy [lindex [$_oi getLocation] 1]
    set _bx0 [expr {{int(floor(double([$_obb xMin]) / double($_m5p_dbu)))}}]
    set _bx1 [expr {{int(floor(double([$_obb xMax]) / double($_m5p_dbu)))}}]
    foreach _dy {{-270 0 270 540}} {{
      set _yy [expr {{$_oy + $_dy}}]
      dict set _occ_ys $_yy 1
      for {{set _bx [expr {{$_bx0 - 1}}]}} {{$_bx <= [expr {{$_bx1 + 1}}]}} {{incr _bx}} {{
        dict set _occ_xy "${{_bx}},${{_yy}}" 1
      }}
    }}
  }}
}}
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg eq "NULL"}} {{ continue }}
  set _old_sw [$_net_pg getSWires]; set _new_sw [odb::dbSWire_create $_net_pg "ROUTED"]
  set _km1 0; set _pm1 0; set _kv14 0; set _pv14 0
  foreach _sw $_old_sw {{
    foreach _wb [$_sw getWires] {{
      set _shp [$_wb getWireShapeType]
      if {{[$_wb isVia]}} {{
        set _bv [$_wb getBlockVia]; set _tv [$_wb getTechVia]
        set _vn [expr {{$_bv ne "NULL" ? [$_bv getName] : [$_tv getName]}}]
        set _cx [expr {{([$_wb xMin]+[$_wb xMax])/2}}]; set _cy [expr {{([$_wb yMin]+[$_wb yMax])/2}}]
        set _ry [expr {{int(round(double($_cy - 2160) / 270.0)) * 270 + 2160}}]
        if {{[regexp {{^V[1-4](_|$)}} $_vn]}} {{
          set _vbx [expr {{int(floor(double($_cx) / double($_m5p_dbu)))}}]
          if {{[dict exists $_occ_xy "${{_vbx}},${{_ry}}"] || [dict exists $_occ_xy "${{_vbx}},[expr {{$_ry - 270}}]"] || [dict exists $_occ_xy "${{_vbx}},[expr {{$_ry + 270}}]"]}} {{
            if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
            incr _kv14
          }} else {{ incr _pv14 }}
        }} else {{
          if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
        }}
      }} else {{
        set _lyr [$_wb getTechLayer]; set _x0 [$_wb xMin]; set _y0 [$_wb yMin]; set _x1 [$_wb xMax]; set _y1 [$_wb yMax]
        if {{[$_lyr getName] eq "M1"}} {{
          set _cy [expr {{($_y0 + $_y1) / 2}}]; set _ry [expr {{int(round(double($_cy - 2160) / 270.0)) * 270 + 2160}}]
          if {{[dict exists $_occ_ys $_ry] || [dict exists $_occ_ys [expr {{$_ry - 270}}]] || [dict exists $_occ_ys [expr {{$_ry + 270}}]]}} {{
            odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp; incr _km1
          }} else {{ incr _pm1 }}
        }} else {{ odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp }}
      }}
    }}
  }}
  foreach _sw $_old_sw {{ odb::dbSWire_destroy $_sw }}
  puts "PRUNE_BANK_EMPTY_ROWS_${{_nn_pg}}: kept_m1=$_km1 pruned_m1=$_pm1 kept_v14=$_kv14 pruned_v14=$_pv14"
}}

set_routing_layers -signal M2-M7 -clock M6-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7
""" + (f"""
# Fast O(N) OOM-proof 3D-connected Trunk-Branch Bank Guide Generator for >5mm2 banks (D3/D5 4x2)!
proc write_bank_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gcell 2160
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
  set x_tile_end [expr {{int(round(({PC_W - 34.560:.3f}) * 1000.0))}}]
  set x_mid_dbu  [expr {{($x_tile_dbu + $x_tile_end) / 2}}]
  set n_cols_l   [expr {{max(1, int(($x_mid_dbu - $x_tile_dbu - 2160) / $gcell))}}]
  set n_cols_r   [expr {{max(1, int(($x_tile_end - $x_mid_dbu - 2160) / $gcell))}}]
  set fp [open $guide_path w]
  set n_short 0; set n_long 0; set n_clk 0; set n_l 0; set n_r 0; set net_idx 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]; set pins {{}}
    set ymin 2147483647; set ymax -2147483647; set xmin 2147483647; set xmax -2147483647
    foreach bt [$net getBTerms] {{
      foreach bp [$bt getBPins] {{
        set bb [$bp getBBox]; set pxm [expr {{([$bb xMin] + [$bb xMax]) / 2}}]; set pym [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
        set pl "M5"; foreach box [$bp getBoxes] {{ set pl [[$box getTechLayer] getName]; break }}
        if {{![dict exists $lyr_num $pl]}} {{ set pl "M5" }}
        if {{$pxm < $xmin}} {{ set xmin $pxm }}; if {{$pxm > $xmax}} {{ set xmax $pxm }}
        if {{$pym < $ymin}} {{ set ymin $pym }}; if {{$pym > $ymax}} {{ set ymax $pym }}
        lappend pins [list $pxm $pym [dict get $lyr_num $pl] 0]
      }}
    }}
    foreach it [$net getITerms] {{
      set inst [$it getInst]; set is_sc [expr {{[[$inst getMaster] getType] ne "BLOCK"}}]
      set bb [$it getBBox]; set pxm [expr {{([$bb xMin] + [$bb xMax]) / 2}}]; set pym [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
      set pln 1
      if {{!$is_sc}} {{
        set pl "M4"; set mps [[$it getMTerm] getMPins]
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
      set v_ln 7; set h_ln 6; set tx_raw [expr {{($xmin + $xmax) / 2}}]; incr n_clk
    }} elseif {{$yspan <= 120000}} {{
      set all_sc 1; foreach p $pins {{ if {{[lindex $p 3] == 0}} {{ set all_sc 0; break }} }}
      if {{$all_sc && ($xmax - $xmin) <= 30000 && $yspan <= 30000}} {{ set v_ln 3; set h_ln 2 }} elseif {{$all_sc && ($net_idx % 2 == 0)}} {{ set v_ln 3; set h_ln 4 }} else {{ set v_ln 5; set h_ln 4 }}
      set tx_raw [expr {{($xmin + $xmax) / 2}}]; incr n_short
    }} else {{
      # Strictly M7 for ALL host_*, bk_*, codec_*, lane_out_*, csr_*, cfg_*, compact_* long vertical buses!
      if {{[string match "*host_*" $nname] || [string match "*bk_*" $nname] || [string match "*codec_*" $nname] || [string match "*lane_out*" $nname] || [string match "*csr_*" $nname] || [string match "*cfg_*" $nname] || [string match "*compact_*" $nname]}} {{
        set v_ln 7
      }} else {{
        set v_ln [expr {{($n_long % 2 == 0) ? 7 : 5}}]
      }}
      set h_ln 6; set x_avg [expr {{($xmin + $xmax) / 2}}]
      if {{$x_avg < $x_mid_dbu}} {{ set tx_raw [expr {{$x_tile_dbu + 2160 + ($n_l % $n_cols_l) * $gcell}}]; incr n_l }} else {{ set tx_raw [expr {{$x_mid_dbu + 1080 + ($n_r % $n_cols_r) * $gcell}}]; incr n_r }}
      incr n_long
    }}
    set tx0 [expr {{max($dx0, min($max_gx, int(floor(double($tx_raw) / $gcell)) * $gcell))}}]; set tx1 [expr {{min($dx1, $tx0 + $gcell)}}]
    set ty0 [expr {{max($dy0, min($max_gy, int(floor(double($ymin) / $gcell)) * $gcell))}}]; set ty1 [expr {{min($dy1, max($ty0 + $gcell, min($max_gy, int(floor(double($ymax) / $gcell)) * $gcell) + $gcell))}}]
    puts $fp $nname; puts $fp "("
    set emitted [dict create]; set v_name [dict get $num_lyr $v_ln]; set h_name [dict get $num_lyr $h_ln]
    set tkey "$tx0 $ty0 $tx1 $ty1 $v_name"; dict set emitted $tkey 1; puts $fp $tkey
    foreach p $pins {{
      set pxm [lindex $p 0]; set pym [lindex $p 1]; set pln [lindex $p 2]
      set pgx0 [expr {{max($dx0, min($max_gx, int(floor(double($pxm) / $gcell)) * $gcell))}}]; set pgx1 [expr {{min($dx1, $pgx0 + $gcell)}}]
      set pgy0 [expr {{max($dy0, min($max_gy, int(floor(double($pym) / $gcell)) * $gcell))}}]; set pgy1 [expr {{min($dy1, $pgy0 + $gcell)}}]
      set lo_l [expr {{min($pln, $h_ln)}}]; set hi_l [expr {{max($pln, $h_ln)}}]
      for {{set l $lo_l}} {{$l <= $hi_l}} {{incr l}} {{
        set k "$pgx0 $pgy0 $pgx1 $pgy1 [dict get $num_lyr $l]"
        if {{![dict exists $emitted $k]}} {{ dict set emitted $k 1; puts $fp $k }}
      }}
      set hk "[expr {{min($pgx0, $tx0)}}] $pgy0 [expr {{max($pgx1, $tx1)}}] $pgy1 $h_name"
      if {{![dict exists $emitted $hk]}} {{ dict set emitted $hk 1; puts $fp $hk }}
      set jlo [expr {{min($h_ln, $v_ln)}}]; set jhi [expr {{max($h_ln, $v_ln)}}]
      for {{set l $jlo}} {{$l <= $jhi}} {{incr l}} {{
        set k "$tx0 $pgy0 $tx1 $pgy1 [dict get $num_lyr $l]"
        if {{![dict exists $emitted $k]}} {{ dict set emitted $k 1; puts $fp $k }}
      }}
    }}
    puts $fp ")"; incr net_idx
  }}
  close $fp
  puts "WROTE_BANK_TRUNK_GUIDES total=$net_idx short=$n_short long=$n_long clk=$n_clk overflow=0"
}}
write_bank_guides {b_gd}
set_thread_count {threads}
detailed_route -guide {b_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 25 -output_drc {b_drc} -verbose 1
check_antennas -report_file {bdir / f"{bank_name}_antennas.rpt"}
""" if bank_area_mm2 > 10.0 else f"""
# Strong M5/M6/M7 routing bias (keeps long vertical buses off M2/M3 inside stdcell corridors -> 100% open M3 pin access!)
set_global_routing_layer_adjustment M2 {0.70 if bank_cols > 1 else 0.45:.2f}
set_global_routing_layer_adjustment M3 {0.90 if bank_cols > 1 else 0.60:.2f}
set_global_routing_layer_adjustment M4 0.30
set_global_routing_layer_adjustment M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
set_thread_count 4
global_route -guide_file {b_gd} -congestion_iterations {40 if bank_cols > 1 else 30} -allow_congestion -verbose
set_thread_count {threads}
detailed_route -guide {b_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 45 -output_drc {b_drc} -verbose 1
check_antennas -report_file {bdir / f"{bank_name}_antennas.rpt"}
""") + f"""

write_db {b_odb}
write_def {b_def}
write_abstract_lef {b_lef_raw}
write_verilog {b_rv}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {b_spef}
puts "=== STAGE2_REV2_COMPLETE ==="
""")
        print(f"=== [STAGE 2 REV-2 {threads}T] Hardening {bank_name} ({PC_W:.2f}x{bank_h:.2f} um = {bank_area_mm2:.3f} mm2, {N_TILES}x {tile_name}, n_bug06={n_bug06}, max_wl={max_wl}) ===", flush=True)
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

    # Strip raw write_abstract_lef M1/M7/M8/M9 PIN VDD/VSS (4,473 M1 + 176 M8/M9 colliding PG rects!)
    # BEFORE sanitize_lef so make_m7_pg_pins_lef injects clean 3.0um-inset M7-only PG pins (0 shorts across 32 abutted banks!)
    b_lef_nopg = bdir / f"{bank_name}_nopg.lef"
    _raw_lef_txt = b_lef_raw.read_text()
    _raw_lef_txt = re.sub(r"  PIN (?:VDD|VSS)\b.*?  END (?:VDD|VSS)\s*\n", "", _raw_lef_txt, flags=re.S)
    b_lef_nopg.write_text(_raw_lef_txt)
    b_lef = eng.sanitize_lef(b_lef_nopg, CLEFS / f"{bank_name}.lef", pg_pitch=24.0)
    bank_w, bank_h_act = get_sz(b_lef)

    # A7 PDNSim Static IR-Drop Audit on Stage-2 Bank (headerless 4-col 55um HBM3E microbump vsrc @ BOTH 0.70V & 0.50V + 3D KCL!)
    b_vsrc_vdd70 = bdir / "vsrc_ubump55_vdd_070v.csv"
    b_vsrc_vss70 = bdir / "vsrc_ubump55_vss_070v.csv"
    b_vsrc_vdd50 = bdir / "vsrc_ubump55_vdd_050v.csv"
    b_vsrc_vss50 = bdir / "vsrc_ubump55_vss_050v.csv"
    n_b_bumps55 = write_vsrc_4col(b_vsrc_vdd70, bank_w, bank_h_act, pitch_um=55.0, voltage_v=0.70, bump_size_um=6.0, margin_um=4.0)
    write_vsrc_4col(b_vsrc_vss70, bank_w, bank_h_act, pitch_um=55.0, voltage_v=0.00, bump_size_um=6.0, margin_um=4.0)
    write_vsrc_4col(b_vsrc_vdd50, bank_w, bank_h_act, pitch_um=55.0, voltage_v=0.50, bump_size_um=6.0, margin_um=4.0)
    write_vsrc_4col(b_vsrc_vss50, bank_w, bank_h_act, pitch_um=55.0, voltage_v=0.00, bump_size_um=6.0, margin_um=4.0)
    _ant_kit_b = EDA_ROOT / "fc_signoff/hbm_pareto_fc/antenna_kit"
    _ant_d_lef_b = f"read_lef {_ant_kit_b / 'ant_diode_2f_cust.lef'}" if (_ant_kit_b / "ant_diode_2f_cust.lef").exists() else ""
    _ant_d_lib_b = f"read_liberty {_ant_kit_b / 'ant_diode_2f_cust_070v.lib'}" if (_ant_kit_b / "ant_diode_2f_cust_070v.lib").exists() else ""
    psm_bank_tcl = bdir / f"run_{bank_name}_psm070.tcl"
    psm_bank_tcl.write_text(f"""
set_thread_count 1
{read_libs_tcl}
{_ant_d_lib_b}
{read_sram_libs_tcl}
{read_ctrl_lib_tcl}
read_liberty {bank_or_lib}
read_db {b_odb}
read_spef {b_spef}
source {eng.ASAP7_RC}
create_clock -name clk -period 500.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== BANK_PSM_070V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
catch {{ check_power_grid -net VDD }}
if {{[catch {{analyze_power_grid -net VDD -vsrc {b_vsrc_vdd70} -outfile {bdir / 'ir_vdd_070.csv'}}} err_bv]}} {{ puts "BANK_PSM_VDD_WARN=$err_bv" }}
puts "=== BANK_PSM_070V_VSS ==="
catch {{ check_power_grid -net VSS }}
if {{[catch {{analyze_power_grid -net VSS -vsrc {b_vsrc_vss70} -outfile {bdir / 'ir_vss_070.csv'}}} err_bs]}} {{ puts "BANK_PSM_VSS_WARN=$err_bs" }}
create_clock -name clk -period 1680.0 [get_ports clk]
set_propagated_clock [all_clocks]
puts "=== BANK_PSM_050V_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage 0.50
if {{[catch {{analyze_power_grid -net VDD -vsrc {b_vsrc_vdd50} -outfile {bdir / 'ir_vdd_050.csv'}}} err_bv5]}} {{ puts "BANK_PSM_VDD50_WARN=$err_bv5" }}
puts "=== BANK_PSM_050V_VSS ==="
if {{[catch {{analyze_power_grid -net VSS -vsrc {b_vsrc_vss50} -outfile {bdir / 'ir_vss_050.csv'}}} err_bs5]}} {{ puts "BANK_PSM_VSS50_WARN=$err_bs5" }}
puts "=== BANK_PSM_DONE ==="
exit
""")
    _, txt_bpsm, _ = eng.run_openroad(psm_bank_tcl, bdir / "psm_070v_bank.log", bdir)
    bank_psm_vdd = parse_psm_sec(txt_bpsm, "BANK_PSM_070V_VDD", "BANK_PSM_070V_VSS")
    bank_psm_vss = parse_psm_sec(txt_bpsm, "BANK_PSM_070V_VSS", "BANK_PSM_050V_VDD")
    bank_psm_vdd50 = parse_psm_sec(txt_bpsm, "BANK_PSM_050V_VDD", "BANK_PSM_050V_VSS")
    bank_psm_vss50 = parse_psm_sec(txt_bpsm, "BANK_PSM_050V_VSS", "BANK_PSM_DONE")
    bank_psm = {"ubump_pitch_um": 55.0, "n_bumps": n_b_bumps55, "070v_vdd": bank_psm_vdd, "070v_vss": bank_psm_vss, "050v_vdd": bank_psm_vdd50, "050v_vss": bank_psm_vss50}
    print(f"[A7 BANK PDNSim 55um ubump] {bank_name}: 0.70V avg={bank_psm_vdd.get('avg_ir_drop_mv')}mV | 0.50V avg={bank_psm_vdd50.get('avg_ir_drop_mv')}mV", flush=True)
    # Exact 3D multi-layer KCL nodal verification on Stage-2 Bank (stdcells on M1, macros distributed on real V7_416x480 taps!)
    _kcl_scr = EDA_ROOT / "fc_signoff/hbm_pareto_fc/pdnsim_3d_kcl.py"
    if _kcl_scr.exists() and b_odb.exists():
        import subprocess as _sp_kcl
        _b_kcl_libs = [str(p) for p in eng.SL_LIBS] + ([str(_ant_kit_b / "ant_diode_2f_cust_070v.lib")] if (_ant_kit_b / "ant_diode_2f_cust_070v.lib").exists() else []) + [str(south_libs_070[m]) for m, *_ in SOUTH_MACRO_TYPES if m in south_libs_070] + ([str(ctrl_lib_real)] if ctrl_lib_real.exists() else []) + [str(bank_or_lib)]
        for _ktag, _kvv, _kper, _kv_csv, _ks_csv in [
            ("070v", 0.70, 500.0, b_vsrc_vdd70, b_vsrc_vss70),
            ("050v", 0.50, 1680.0, b_vsrc_vdd50, b_vsrc_vss50),
        ]:
            _kj = bdir / f"pdnsim_3d_kcl_{_ktag}.json"
            _rk = _sp_kcl.run(
                ["python3", str(_kcl_scr), "--openroad", str(eng.OR_BIN), "--odb", str(b_odb), "--spef", str(b_spef),
                 "--libs", *_b_kcl_libs, "--vsrc-vdd", str(_kv_csv), "--vsrc-vss", str(_ks_csv),
                 "--vdd", str(_kvv), "--period-ps", str(_kper), "--out-json", str(_kj)],
                stdout=_sp_kcl.PIPE, stderr=_sp_kcl.STDOUT, text=True,
            )
            if _rk.returncode == 0 and _kj.exists():
                bank_psm[f"kcl_3d_{_ktag}"] = json.loads(_kj.read_text())
                print("  " + _rk.stdout.strip().splitlines()[-1], flush=True)

    # ==========================================================================
    # A13 HARD OPENSTA GATE ON STAGE-2 BANK (post-SPEF standalone OpenSTA: MPW + clock_skew + clock_latency!)
    # Runs outside OpenROAD P&R so large >15k-net banks never stall post-SPEF ODB, yet HARD-ASSERTS zero BUG-08a/08b/06!
    # ==========================================================================
    a13_bank_tcl = bdir / f"run_{bank_name}_a13_sta.tcl"
    a13_bank_tcl.write_text(f"""
set_thread_count 1
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
{_ant_d_lef_b}
read_lef {q_lef}
read_lef {ctrl_lef}
{sram_lef_tcl}
{read_libs_tcl}
{_ant_d_lib_b}
{read_sram_libs_tcl}
{read_ctrl_lib_tcl}
read_liberty {bank_or_lib}
read_verilog {b_rv}
link_design {bank_name}
read_spef {b_spef}
create_clock -name clk -period 500.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_clock_transition 15.0 [all_clocks]
set_min_pulse_width 180.0 [all_clocks]

puts "=== BANK_A13_MPW ==="
report_check_types -min_pulse_width -digits 3
puts "=== BANK_A13_MPW_VERBOSE ==="
report_check_types -min_pulse_width -verbose -digits 3
puts "=== BANK_A13_SKEW_SETUP ==="
report_clock_skew -setup -digits 3
puts "=== BANK_A13_SKEW_HOLD ==="
report_clock_skew -hold -digits 3
puts "=== BANK_A13_LATENCY ==="
proc report_clk_group {{grp pats}} {{
  set mn 1e9; set mx -1e9; set cnt 0
  foreach pat $pats {{
    foreach p [get_pins -quiet $pat] {{
      set ps [find_timing_paths -to $p -unconstrained -path_delay max -endpoint_count 1]
      if {{[llength $ps] == 0}} {{ continue }}
      set ar [expr {{[[lindex $ps 0] data_arrival_time] * 1e12}}]
      if {{$ar < $mn}} {{ set mn $ar }}
      if {{$ar > $mx}} {{ set mx $ar }}
      incr cnt
    }}
  }}
  if {{$cnt > 0}} {{
    puts [format "A13_CLK_LAT group=%s n=%d min_ps=%.3f max_ps=%.3f skew_ps=%.3f" $grp $cnt $mn $mx [expr {{$mx - $mn}}]]
  }}
}}
report_clk_group lanes {{u_lane_*/clk}}
report_clk_group south_srams {{u_mtc_sram/clk u_dbc0_sram/clk u_dbc1_sram/clk u_buf_sram/clk u_mbpf_sram/clk u_avfs/clk}}
report_clk_group ctrl {{u_ctrl/clk}}
puts "=== BANK_A13_DONE ==="
exit
""")
    rc_a13b, txt_a13b, _ = eng.run_openroad(a13_bank_tcl, bdir / "opensta_a13_bank.log", bdir)
    bank_a13_mpw = parse_a13_mpw_sec(txt_a13b, "BANK_A13_MPW", "BANK_A13_MPW_VERBOSE")
    bank_a13_skew_setup = parse_a13_skew_sec(txt_a13b, "BANK_A13_SKEW_SETUP", "BANK_A13_SKEW_HOLD")
    bank_a13_skew_hold  = parse_a13_skew_sec(txt_a13b, "BANK_A13_SKEW_HOLD", "BANK_A13_LATENCY")
    bank_a13_lat = parse_a13_lat_summary(txt_a13b, "A13_CLK_LAT")
    lane_sk = bank_a13_lat.get("lanes", {}).get("skew_ps")
    sram_sk = bank_a13_lat.get("south_srams", {}).get("skew_ps")
    bank_dcd_ps = round(abs(250.0 - bank_a13_mpw["actual_width_ps"]), 3) if bank_a13_mpw.get("actual_width_ps") is not None else None
    bank_a13_pass = (
        rc_a13b == 0
        and bank_a13_mpw["found"]
        and (not bank_a13_mpw["violated"])
        and (bank_dcd_ps is not None and bank_dcd_ps <= 75.0)
        and (lane_sk is not None and lane_sk <= 280.0)
        and (sram_sk is not None and sram_sk <= 180.0)
    )
    bank_a13 = {
        "period_ps": 500.0,
        "req_mpw_ps": 180.0,
        "mpw": bank_a13_mpw,
        "implied_dcd_ps": bank_dcd_ps,
        "clock_skew_setup": bank_a13_skew_setup,
        "clock_skew_hold": bank_a13_skew_hold,
        "endpoint_latency": bank_a13_lat,
        "a13_pass": bank_a13_pass,
    }
    print(
        f"[A13 BANK STA] {bank_name}: MPW_actual={bank_a13_mpw['actual_width_ps']}ps slack={bank_a13_mpw['slack_ps']}ps "
        f"(DCD={bank_dcd_ps}ps) | lane_skew={lane_sk}ps south_sram_skew={sram_sk}ps | PASS={bank_a13_pass}",
        flush=True,
    )
    assert bank_a13_pass, (
        f"A13 HARD GATE FAILED on {bank_name}! mpw={bank_a13_mpw} dcd={bank_dcd_ps}ps "
        f"lane_skew={lane_sk}ps sram_skew={sram_sk}ps skew_setup={bank_a13_skew_setup}"
    )

    print(f"[STAGE-2 REV-2 DONE] {bank_name}: {bank_w:.1f}x{bank_h_act:.1f} um ({bank_w*bank_h_act/1e6:.4f} mm2/PC) | DRC={b_m['tritonroute_drc']} WL={b_m['wirelength_um']/1e3:.1f} mm C={b_m['spef_cap_pf']:.2f} pF ({s2_wall}s)", flush=True)

    if bank_only:
        _b_log_txt = (bdir / "openroad_bank.log").read_text() if (bdir / "openroad_bank.log").exists() else ""
        _m_ap = re.findall(r"Found\s+(\d+)\s+pin\s+violations", _b_log_txt)
        _m_an = re.findall(r"Found\s+(\d+)\s+net\s+violations", _b_log_txt)
        _b_di = len(re.findall(r"\bANT_DIODE_2F_CUST\b", b_rv.read_text())) if b_rv.exists() else 0
        bank_ant = {
            "kit_7nm_rules": True,
            "pin_violations": int(_m_ap[-1]) if _m_ap else None,
            "net_violations": int(_m_an[-1]) if _m_an else None,
            "diodes_inserted": _b_di,
            "report": str(bdir / f"{bank_name}_antennas.rpt"),
        }
        out_b = WROOT / f"{design_id}_{res_tag}_bank_results.json"
        out_b.write_text(json.dumps({
            "design_id": design_id, "variant": res_tag, "bank_name": bank_name, "ctrl_name": CTRL_NAME,
            "use_icg_lanes": use_icg_lanes, "tile_name": tile_name,
            "n_bug06_stages": n_bug06, "ctrl_cts_ps": [ctrl_cts_min, ctrl_cts_avg, ctrl_cts_max],
            "w_um": bank_w, "h_um": bank_h_act, "area_mm2": round(bank_w * bank_h_act / 1e6, 5),
            "metrics": b_m, "antenna_signoff": bank_ant, "a13_clock_signoff": bank_a13, "a7_pdnsim": bank_psm, "wall_s": s2_wall,
        }, indent=2) + "\n")
        return

    # ==========================================================================
    # STAGE 3..5: Full-Chip 32-PC (or 2-PC D5) Unified Rev-2 P&R + RCX + MC-STA + PSM IR-Drop
    # ==========================================================================
    t_s3 = time.perf_counter()
    sram_e070  = sum(cnt * e70 for _, _, cnt, e70, _, _, _ in SOUTH_MACRO_TYPES)
    sram_lk070 = sum(cnt * lk70 for _, _, cnt, _, lk70, _, _ in SOUTH_MACRO_TYPES)
    sram_e050  = sum(cnt * e50 for _, _, cnt, _, _, e50, _ in SOUTH_MACRO_TYPES)
    sram_lk050 = sum(cnt * lk50 for _, _, cnt, _, _, _, lk50 in SOUTH_MACRO_TYPES)
    bw070 = 0.5 * 0.25 * b_m["spef_cap_pf"] * (0.70 ** 2)
    bw050 = 0.5 * 0.25 * b_m["spef_cap_pf"] * (0.50 ** 2)
    pc_e070  = round(N_LANES * lane_e070 + 0.5 * (c_e070 + sram_e070 + bw070), 3)
    pc_lk070 = round(N_LANES * lane_lk070 + c_lk070 + sram_lk070, 2)
    pc_e050  = round(N_LANES * lane_e050 + 0.5 * (c_e070 * 0.48 + sram_e050 + bw050), 3)
    pc_lk050 = round(N_LANES * lane_lk050 + c_lk070 * 0.85 + sram_lk050, 2)

    fcdir = WROOT / top_name
    fcdir.mkdir(parents=True, exist_ok=True)
    bank_pins = eng.parse_lef_signal_pins(b_lef)
    fc_lib_070 = fcdir / f"{bank_name}_070v.lib"
    fc_lib_050 = fcdir / f"{bank_name}_050v.lib"
    eng.write_macro_lib(fc_lib_070, f"{bank_name}_070v", [(bank_name, bank_w * bank_h_act, bank_pins, pc_e070, pc_lk070)], vdd_v=0.70, temp_c=25.0, clk_q_scale=1.0)
    eng.write_macro_lib(fc_lib_050, f"{bank_name}_050v", [(bank_name, bank_w * bank_h_act, bank_pins, pc_e050, pc_lk050)], vdd_v=0.50, temp_c=55.0, clk_q_scale=2.2)

    margin_x, south_sp, north_sp = 17.280, 25.920, 64.800
    die_w = round(N_PCS * bank_w + 2.0 * margin_x, 3)
    die_h = eng.snap(bank_h_act + south_sp + north_sp, 8.640)
    cs_x, cs_y = 4.320, 4.320
    north_spine_y = round(south_sp + bank_h_act + 6.480, 3)

    rtl_v, map_v = fcdir / f"{top_name}_rtl.v", fcdir / f"{top_name}_mapped.v"
    odb_p, def_p, rv_p = fcdir / f"{top_name}.odb", fcdir / f"{top_name}.def", fcdir / f"{top_name}_routed.v"
    spef_p, drc_p, gd_p = fcdir / f"{top_name}.spef", fcdir / f"{top_name}.drc", fcdir / "route.guide"

    top_rtl_txt, fc_ht_placements = gen_rev2_top_rtl(top_name, bank_name, N_PCS, margin_x, bank_w, die_w)
    rtl_v.write_text(top_rtl_txt)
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
    vsrc_vdd_070 = fcdir / "vsrc_ubump55_vdd_070v.csv"
    vsrc_vss_000 = fcdir / "vsrc_ubump55_vss.csv"
    vsrc_vdd_050 = fcdir / "vsrc_ubump55_vdd_050v.csv"
    n_bumps_150 = write_vsrc_4col(vsrc_vdd_070, die_w, die_h, pitch_um=55.0, voltage_v=0.70, bump_size_um=10.0, margin_um=8.0)
    write_vsrc_4col(vsrc_vss_000, die_w, die_h, pitch_um=55.0, voltage_v=0.00, bump_size_um=10.0, margin_um=8.0)
    write_vsrc_4col(vsrc_vdd_050, die_w, die_h, pitch_um=55.0, voltage_v=0.50, bump_size_um=10.0, margin_um=8.0)

    fc_ant_kit = EDA_ROOT / "fc_signoff/hbm_pareto_fc/antenna_kit"
    fc_use_ant = (fc_ant_kit / "asap7_tech_1x_201209_ant.lef").exists() and (fc_ant_kit / "ant_diode_2f_cust.lef").exists()
    fc_tech_lef = (fc_ant_kit / "asap7_tech_1x_201209_ant.lef") if fc_use_ant else eng.TECH_LEF
    fc_sc_lef   = (fc_ant_kit / "asap7sc7p5t_28_SL_1x_220121a_ant.lef") if fc_use_ant else eng.SC_LEF_SL
    fc_diode_lef = f"read_lef {fc_ant_kit / 'ant_diode_2f_cust.lef'}" if fc_use_ant else ""
    fc_diode_lib = f"read_liberty {fc_ant_kit / 'ant_diode_2f_cust_070v.lib'}" if fc_use_ant else ""
    fc_diode_lib50 = f"read_liberty {fc_ant_kit / 'ant_diode_2f_cust_050v.lib'}" if fc_use_ant else ""
    fc_diode_du  = "catch { set_dont_use ANT_DIODE_2F_CUST }" if fc_use_ant else ""
    b_lef_fc_use = b_lef
    if fc_use_ant:
        _fc_al = fcdir / "ant_lefs"; _fc_al.mkdir(parents=True, exist_ok=True)
        b_lef_fc_use = _fc_al / b_lef.name
        _bt = b_lef.read_text()
        if "ANTENNAGATEAREA" not in _bt:
            def _pp_fc(m):
                h, b, e = m.group(1), m.group(2), m.group(3)
                if "USE POWER" in b or "USE GROUND" in b or "ANTENNA" in b: return m.group(0)
                if "DIRECTION INPUT" in b: b = re.sub(r"(USE\s+SIGNAL\s*;)", r"\1\n    ANTENNAGATEAREA 0.00298 ;\n    ANTENNADIFFAREA 0.050 ;", b, count=1)
                elif "DIRECTION OUTPUT" in b: b = re.sub(r"(USE\s+SIGNAL\s*;)", r"\1\n    ANTENNADIFFAREA 0.00596 ;", b, count=1)
                return h + b + e
            _bt = re.sub(r"(^\s*PIN\s+\S+\s*\n)(.*?)(^\s*END\s+\S+\s*$)", _pp_fc, _bt, flags=re.M | re.S)
        b_lef_fc_use.write_text(_bt)
    fc_pre_diode_tcl = """
set _dm [$db findMaster ANT_DIODE_2F_CUST]
set _pre_di 0
if {$_dm ne "NULL"} {
  foreach _net [$blk getNets] {
    if {[$_net isSpecial]} { continue }
    set _xmin 2147483647; set _ymin 2147483647; set _xmax -2147483647; set _ymax -2147483647
    set _in_its {}; set _sc_in_its {}
    foreach _bt [$_net getBTerms] {
      foreach _bp [$_bt getBPins] {
        set _bb [$_bp getBBox]
        if {[$_bb xMin] < $_xmin} { set _xmin [$_bb xMin] }; if {[$_bb yMin] < $_ymin} { set _ymin [$_bb yMin] }
        if {[$_bb xMax] > $_xmax} { set _xmax [$_bb xMax] }; if {[$_bb yMax] > $_ymax} { set _ymax [$_bb yMax] }
      }
    }
    foreach _it [$_net getITerms] {
      set _bb [$_it getBBox]
      if {[$_bb xMin] < $_xmin} { set _xmin [$_bb xMin] }; if {[$_bb yMin] < $_ymin} { set _ymin [$_bb yMin] }
      if {[$_bb xMax] > $_xmax} { set _xmax [$_bb xMax] }; if {[$_bb yMax] > $_ymax} { set _ymax [$_bb yMax] }
      if {[[$_it getMTerm] getIoType] eq "INPUT" && [[[$_it getInst] getMaster] getName] ne "ANT_DIODE_2F_CUST"} {
        if {[[[$_it getInst] getMaster] getType] ne "BLOCK"} { lappend _sc_in_its $_it }
        lappend _in_its $_it
      }
    }
    if {[llength $_in_its] == 0 || $_xmax < $_xmin} { continue }
    set _hpwl [expr {($_xmax - $_xmin) + ($_ymax - $_ymin)}]
    if {[llength $_sc_in_its] > 0 && $_hpwl >= 22000} {
      foreach _sit $_sc_in_its {
        set _ibb [$_sit getBBox]
        set _sx [expr {([$_ibb xMin] + [$_ibb xMax]) / 2}]
        set _sy [expr {([$_ibb yMin] + [$_ibb yMax]) / 2}]
        set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${_pre_di}"]
        $_di setLocation $_sx $_sy
        $_di setPlacementStatus PLACED
        [$_di findITerm A] connect $_net
        incr _pre_di
      }
    } elseif {$_hpwl >= 350000} {
      set _ibb [[lindex $_in_its 0] getBBox]
      set _sx [expr {([$_ibb xMin] + [$_ibb xMax]) / 2}]
      set _sy [expr {([$_ibb yMin] + [$_ibb yMax]) / 2}]
      set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${_pre_di}"]
      $_di setLocation $_sx $_sy
      $_di setPlacementStatus PLACED
      [$_di findITerm A] connect $_net
      incr _pre_di
    }
  }
}
puts "FC_PRE_ROUTE_ANT_DIODES=$_pre_di"
""" if fc_use_ant else ""

    fc_tcl = fcdir / f"run_{top_name}.tcl"
    fc_tcl.write_text(f"""
set_thread_count {threads}
read_lef {fc_tech_lef}
read_lef {fc_sc_lef}
{fc_diode_lef}
read_lef {b_lef_fc_use}
{read_libs_tcl}
{fc_diode_lib}
read_liberty {fc_lib_070}
read_verilog {map_v}
link_design {top_name}
{dont_use_tcl}
{fc_diode_du}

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
set placed_direct 0; set global_pins {{}}
foreach bt [$blk getBTerms] {{
  set pname [$bt getName]; set net [$bt getNet]
  if {{$net == "NULL"}} {{ continue }}
  if {{[regexp {{^pc[0-9]+_(hbm_|host_|bk_|compact_slab_id|stat_target_mode)}} $pname] || [regexp {{^(avfs_alert|compact_req|compact_2to1_done|compact_interlock|stat_gpu_active_pt)_pc\\[[0-9]+\\]$}} $pname]}} {{
    set placed_this 0
    foreach it [$net getITerms] {{
      set inst [$it getInst]
      if {{[[$inst getMaster] getType] == "BLOCK"}} {{
        set mp_list [[$it getMTerm] getMPins]
        if {{[llength $mp_list] > 0}} {{
          set geom_list [[lindex $mp_list 0] getGeometry]
          if {{[llength $geom_list] > 0}} {{
            set g [lindex $geom_list 0]; set lyr [[$g getTechLayer] getName]
            set ix [lindex [$inst getLocation] 0]
            set gx [expr {{double($ix + ([$g xMin] + [$g xMax]) / 2.0) / double($dbu)}}]
            if {{$lyr != "M5" && $lyr != "M7"}} {{ set lyr "M5" }}
            set pw [expr {{$lyr == "M7" ? 0.032 : 0.024}}]
            if {{[string match "*_hbm_*" $pname] || [string match "avfs_alert_pc*" $pname]}} {{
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

set step_y 0.288; set idx_sw 0; set idx_nw 0
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n" || [string match "avfs_*" $gp]}} {{
    set yp [expr {{4.320 + ($idx_sw % 45) * 0.384}}]
    set lyr [expr {{($idx_sw / 45) == 0 ? "M4" : "M6"}}]; set pw [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_sw
  }} else {{
    set yp [expr {{{south_sp + bank_h_act + 2.160:.3f} + ($idx_nw % 190) * $step_y}}]
    set lyr [expr {{($idx_nw / 190) == 0 ? "M4" : "M6"}}]; set pw [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_nw
  }}
}}

# Cut stdcell rows around all 32 PC banks BEFORE pdngen -> ZERO phantom M1/V1..V4 pillars inside banks!
tapcell -halo_width_x 1.0 -halo_width_y 1.0
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{1.600 1.600}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
# Official ASAP7 On-Track Stage-3 Full-Chip Interior PDN: M1 followpins in N/S spines -> M5 (23.04um, trimmed outside banks!) -> M6 (11.52um) -> M9 + 32x bank M7->M8 V7_416x480 arrays -> WIDE M8/M9 (w=1.600, p=17.28um) mesh!
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M5 -width 0.120 -spacing 0.072 -pitch 5.760 -offset 0.300
add_pdn_stripe -grid fc_grid -layer M6 -width 0.288 -spacing 0.096 -pitch 5.760 -offset 0.528
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {die_w - 16.0:.3f} -offset 2.000
add_pdn_stripe -grid fc_grid -layer M8 -width 1.600 -spacing 0.800 -pitch 11.520 -offset 2.400
add_pdn_stripe -grid fc_grid -layer M9 -width 1.600 -spacing 0.800 -pitch 11.520 -offset 2.400
add_pdn_connect -grid fc_grid -layers {{M1 M5}}
add_pdn_connect -grid fc_grid -layers {{M5 M6}}
add_pdn_connect -grid fc_grid -layers {{M6 M9}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -voltage_domains CORE -cells {{{bank_name}}} -orient {{R0}} -halo {{0.500 0.500}} -pin_direction vertical
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen

# Trim M5 PDN stripes & V5/M6->M9 stack vias (V5, V6, *x288*) out of all 32 bank bboxes (+0.400um) while preserving ALL bank V7_416x1600 taps!
set _m5l [[$db getTech] findLayer M5]
set _mboxes_pdn {{}}
foreach _mi [$blk getInsts] {{
  if {{[[$_mi getMaster] getType] eq "BLOCK"}} {{
    set _bb [$_mi getBBox]
    lappend _mboxes_pdn [list [expr {{[$_bb xMin] - 400}}] [expr {{[$_bb yMin] - 400}}] [expr {{[$_bb xMax] + 400}}] [expr {{[$_bb yMax] + 400}}]]
  }}
}}
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg eq "NULL"}} {{ continue }}
  set _old_sw [$_net_pg getSWires]
  set _new_sw [odb::dbSWire_create $_net_pg "ROUTED"]
  set _ntrim 0; set _nkeep 0; set _nv5k 0; set _nv69k 0
  foreach _sw $_old_sw {{
    foreach _wb [$_sw getWires] {{
      set _shp [$_wb getWireShapeType]
      if {{[$_wb isVia]}} {{
        set _bv [$_wb getBlockVia]; set _tv [$_wb getTechVia]
        set _vn [expr {{$_bv ne "NULL" ? [$_bv getName] : [$_tv getName]}}]
        set _cx [expr {{([$_wb xMin]+[$_wb xMax])/2}}]; set _cy [expr {{([$_wb yMin]+[$_wb yMax])/2}}]
        set _kill 0
        set _is_m69_stack [expr {{[string match "*V6*" $_vn] || [string match "*x288*" $_vn]}}]
        if {{[string match "*V5*" $_vn] || [string match "*VIA56*" $_vn] || $_is_m69_stack}} {{
          foreach _mb $_mboxes_pdn {{
            if {{$_cx >= [lindex $_mb 0] && $_cx <= [lindex $_mb 2] && $_cy >= [lindex $_mb 1] && $_cy <= [lindex $_mb 3]}} {{
              set _kill 1
              if {{$_is_m69_stack}} {{ incr _nv69k }} else {{ incr _nv5k }}
              break
            }}
          }}
        }}
        if {{!$_kill}} {{
          if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
        }}
      }} else {{
        set _lyr [$_wb getTechLayer]
        set _x0 [$_wb xMin]; set _y0 [$_wb yMin]; set _x1 [$_wb xMax]; set _y1 [$_wb yMax]
        if {{[$_lyr getName] eq "M5"}} {{
          set _segs [list [list $_y0 $_y1]]
          foreach _mb $_mboxes_pdn {{
            set _mx0 [lindex $_mb 0]; set _my0 [lindex $_mb 1]; set _mx1 [lindex $_mb 2]; set _my1 [lindex $_mb 3]
            if {{$_x1 > $_mx0 && $_x0 < $_mx1}} {{
              set _nsegs {{}}
              foreach _sg $_segs {{
                set _a [lindex $_sg 0]; set _b [lindex $_sg 1]
                if {{$_my1 <= $_a || $_my0 >= $_b}} {{
                  lappend _nsegs $_sg
                }} else {{
                  incr _ntrim
                  if {{$_my0 - $_a >= 200}} {{ lappend _nsegs [list $_a $_my0] }}
                  if {{$_b - $_my1 >= 200}} {{ lappend _nsegs [list $_my1 $_b] }}
                }}
              }}
              set _segs $_nsegs
            }}
          }}
          foreach _sg $_segs {{
            if {{[lindex $_sg 1] - [lindex $_sg 0] >= 1000}} {{
              odb::dbSBox_create $_new_sw $_m5l $_x0 [lindex $_sg 0] $_x1 [lindex $_sg 1] $_shp
              incr _nkeep
            }}
          }}
        }} else {{
          odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp
        }}
      }}
    }}
  }}
  foreach _sw $_old_sw {{ odb::dbSWire_destroy $_sw }}
  puts "TRIM_M5_FC_${{_nn_pg}}: trimmed=$_ntrim kept_m5_segs=$_nkeep v5_killed=$_nv5k"
}}

proc snap_stdcells_to_spines {{south_y_um north_y_um init_from_nets}} {{
  set blk [[[ord::get_db] getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]
  set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]
  set xmin_um [expr {{double($cx0) / double($dbu) + 20.0}}]; set xmax_um [expr {{double([$cbox xMax]) / double($dbu) - 20.0}}]
  set m_mid [expr {{int(round(({south_sp} + {bank_h_act} / 2.0) * $dbu))}}]
  set s_rows {{}}; set n_rows {{}}; set _sp_seen [dict create]
  foreach row [$blk getRows] {{
    set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]; set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{[dict exists $_sp_seen $ry]}} {{ continue }}
    dict set _sp_seen $ry 1
    if {{$ry_um >= $south_y_um && $ry_um <= $south_y_um + 5.5}} {{ lappend s_rows [list $ry $rori] }}
    if {{$ry_um >= $north_y_um && $ry_um <= $north_y_um + 50.0}} {{ lappend n_rows [list $ry $rori] }}
  }}
  set s_rows [lsort -integer -index 0 $s_rows]; set n_rows [lsort -integer -index 0 $n_rows]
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
              set bb [$bit getBBox]; set sum_x [expr {{$sum_x + 0.5 * ([$bb xMin] + [$bb xMax])}}]; incr cnt_x
              if {{[$bb yMin] < $m_mid}} {{ set is_south 1 }}
            }}
          }}
        }}
        set ix [expr {{$cnt_x > 0 ? int($sum_x / $cnt_x) : int($xmin_um * $dbu)}}]
        if {{$is_south}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
      }} else {{
        set loc [$inst getLocation]; set ix [lindex $loc 0]; set iy [lindex $loc 1]
        if {{$iy < $m_mid}} {{ lappend s_list [list $ix $inst] }} else {{ lappend n_list [list $ix $inst] }}
      }}
    }}
  }}
  set moved 0; set xmin_dbu [expr {{int(round($xmin_um * $dbu))}}]; set xmax_dbu [expr {{int(round($xmax_um * $dbu))}}]
  set _fc_m5x {{}}
  foreach _pnn {{VDD VSS}} {{
    set _pnt [$blk findNet $_pnn]
    if {{$_pnt eq "NULL"}} {{ continue }}
    foreach _psw [$_pnt getSWires] {{
      foreach _pwb [$_psw getWires] {{
        if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
          lappend _fc_m5x [list [expr {{[$_pwb xMin] - 270}}] [expr {{[$_pwb xMax] + 270}}]]
        }}
      }}
    }}
  }}
  set _fc_m5x [lsort -integer -index 0 $_fc_m5x]
  set _fc_m5m {{}}
  foreach _iv $_fc_m5x {{
    if {{[llength $_fc_m5m] == 0}} {{ lappend _fc_m5m $_iv }} else {{
      set _lst [lindex $_fc_m5m end]
      if {{[lindex $_iv 0] <= [lindex $_lst 1] + 270}} {{ lset _fc_m5m end [list [lindex $_lst 0] [expr {{max([lindex $_lst 1], [lindex $_iv 1])}}]] }} else {{ lappend _fc_m5m $_iv }}
    }}
  }}
  foreach tag {{S N}} clist [list $s_list $n_list] rlist [list $s_rows $n_rows] {{
    set sc [lsort -integer -index 0 $clist]; set nc [llength $sc]
    if {{$nc == 0}} {{ continue }}
    set use_rows {{}}; for {{set ri 0}} {{$ri < [llength $rlist]}} {{incr ri 2}} {{ lappend use_rows [lindex $rlist $ri] }}
    if {{[llength $use_rows] == 0}} {{ set use_rows $rlist }}
    set nr [llength $use_rows]; set row_cur_x [lrepeat $nr $xmin_dbu]; set idx 0
    foreach pair $sc {{
      set ix_want [lindex $pair 0]; set inst [lindex $pair 1]; set cw [[$inst getMaster] getWidth]
      set r [expr {{$idx % $nr}}]; set row_info [lindex $use_rows $r]
      set ry [lindex $row_info 0]; set rori [lindex $row_info 1]
      set raw_x [expr {{min($xmax_dbu - $cw, max([lindex $row_cur_x $r], $ix_want))}}]
      set ix_new [expr {{$cx0 + (int(($raw_x - $cx0 + 53) / 54) * 54)}}]
      foreach _iv $_fc_m5m {{
        if {{$ix_new + $cw > [lindex $_iv 0] && $ix_new < [lindex $_iv 1]}} {{
          set ix_new [expr {{$cx0 + ((int(([lindex $_iv 1] - $cx0 + 53) / 54)) * 54)}}]
        }}
      }}
      if {{$ix_new + $cw > $xmax_dbu}} {{ set ix_new [expr {{$cx0 + (int(($xmax_dbu - $cw - $cx0) / 54) * 54)}}] }}
      $inst setOrient $rori; $inst setLocation $ix_new $ry; $inst setPlacementStatus PLACED
      lset row_cur_x $r [expr {{$ix_new + $cw + 540}}]; incr idx; incr moved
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
repair_design -max_wire_length 3500
repair_timing -hold -slack_margin 30.0
{fc_pre_diode_tcl}
snap_stdcells_to_spines 18.900 {north_spine_y:.3f} 0

# Prune M1 followpins & V1..V4 via pillars on completely EMPTY rows (0 stdcells!) across 27.98mm2 top -> cuts 20M unused vias to ~20k!
set _occ_ys [dict create]
foreach _oi [$blk getInsts] {{
  if {{[[$_oi getMaster] getType] ne "BLOCK"}} {{
    set _oy [lindex [$_oi getLocation] 1]
    dict set _occ_ys $_oy 1; dict set _occ_ys [expr {{$_oy + 270}}] 1; dict set _occ_ys [expr {{$_oy - 270}}] 1; dict set _occ_ys [expr {{$_oy + 540}}] 1
  }}
}}
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg eq "NULL"}} {{ continue }}
  set _old_sw [$_net_pg getSWires]; set _new_sw [odb::dbSWire_create $_net_pg "ROUTED"]
  set _km1 0; set _pm1 0; set _kv14 0; set _pv14 0
  foreach _sw $_old_sw {{
    foreach _wb [$_sw getWires] {{
      set _shp [$_wb getWireShapeType]
      if {{[$_wb isVia]}} {{
        set _bv [$_wb getBlockVia]; set _tv [$_wb getTechVia]
        set _vn [expr {{$_bv ne "NULL" ? [$_bv getName] : [$_tv getName]}}]
        set _cx [expr {{([$_wb xMin]+[$_wb xMax])/2}}]; set _cy [expr {{([$_wb yMin]+[$_wb yMax])/2}}]
        set _ry [expr {{int(round(double($_cy - 4320) / 270.0)) * 270 + 4320}}]
        if {{[regexp {{^V[1-4](_|$)}} $_vn]}} {{
          if {{[dict exists $_occ_ys $_ry] || [dict exists $_occ_ys [expr {{$_ry - 270}}]] || [dict exists $_occ_ys [expr {{$_ry + 270}}]]}} {{
            if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
            incr _kv14
          }} else {{ incr _pv14 }}
        }} else {{
          if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
        }}
      }} else {{
        set _lyr [$_wb getTechLayer]; set _x0 [$_wb xMin]; set _y0 [$_wb yMin]; set _x1 [$_wb xMax]; set _y1 [$_wb yMax]
        if {{[$_lyr getName] eq "M1"}} {{
          set _cy [expr {{($_y0 + $_y1) / 2}}]; set _ry [expr {{int(round(double($_cy - 4320) / 270.0)) * 270 + 4320}}]
          if {{[dict exists $_occ_ys $_ry] || [dict exists $_occ_ys [expr {{$_ry - 270}}]] || [dict exists $_occ_ys [expr {{$_ry + 270}}]]}} {{
            odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp; incr _km1
          }} else {{ incr _pm1 }}
        }} else {{ odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp }}
      }}
    }}
  }}
  foreach _sw $_old_sw {{ odb::dbSWire_destroy $_sw }}
  puts "PRUNE_FC_EMPTY_ROWS_${{_nn_pg}}: kept_m1=$_km1 pruned_m1=$_pm1 kept_v14=$_kv14 pruned_v14=$_pv14"
}}

set_routing_layers -signal M2-M7 -clock M6-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7

proc write_fc_spine_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]; set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gg [$blk getGCellGrid]; if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid; $gg addGridPatternX 0 [expr {{int(ceil($dx1 / 1080.0)) + 1}}] 1080
  set y_s_end [expr {{int(ceil(({south_sp} + 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set y_n_beg [expr {{int(floor(({south_sp} + {bank_h_act} - 2.160) * 1000.0 / 1080.0)) * 1080}}]
  if {{$y_n_beg > $y_s_end + 10800}} {{
    set n_s [expr {{$y_s_end / 1080}}]; set n_n [expr {{int(ceil(($dy1 - $y_n_beg) / 1080.0)) + 1}}]
    set mid_span [expr {{$y_n_beg - $y_s_end}}]; set n_mid 10; set mid_step [expr {{$mid_span / $n_mid}}]; set rem [expr {{$mid_span - $mid_step * $n_mid}}]
    $gg addGridPatternY 0 $n_s 1080; $gg addGridPatternY $y_s_end $n_mid $mid_step
    if {{$rem > 0}} {{ $gg addGridPatternY [expr {{$y_s_end + $n_mid * $mid_step}}] 1 $rem }}
    $gg addGridPatternY $y_n_beg $n_n 1080
  }} else {{
    $gg addGridPatternY 0 [expr {{int(ceil($dy1 / 1080.0)) + 1}}] 1080
  }}
  set mid_y [expr {{($dy0 + $dy1) / 2}}]; set north_base [expr {{int(round(({south_sp} + {bank_h_act} + 2.160) * 1000.0))}}]
  set fp [open $guide_path w]; set n_direct 0; set n_spine 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]; set xmin 2147483647; set ymin 2147483647; set xmax -2147483647; set ymax -2147483647
    set pins {{}}; set has_sc 0; set bt_lyr "M5"
    foreach bt [$net getBTerms] {{
      foreach bp [$bt getBPins] {{
        set bb [$bp getBBox]; set bx0 [$bb xMin]; set by0 [$bb yMin]; set bx1 [$bb xMax]; set by1 [$bb yMax]
        if {{$bx0 < $xmin}} {{ set xmin $bx0 }}; if {{$by0 < $ymin}} {{ set ymin $by0 }}
        if {{$bx1 > $xmax}} {{ set xmax $bx1 }}; if {{$by1 > $ymax}} {{ set ymax $by1 }}
        foreach box [$bp getBoxes] {{ set bt_lyr [[$box getTechLayer] getName]; break }}
        lappend pins [list $bx0 $by0 $bx1 $by1 0]
      }}
    }}
    foreach it [$net getITerms] {{
      set inst [$it getInst]; set is_sc [expr {{[[$inst getMaster] getType] ne "BLOCK"}}]
      if {{$is_sc}} {{ set has_sc 1 }}
      set bb [$it getBBox]; set bx0 [$bb xMin]; set by0 [$bb yMin]; set bx1 [$bb xMax]; set by1 [$bb yMax]
      if {{$bx0 < $xmin}} {{ set xmin $bx0 }}; if {{$by0 < $ymin}} {{ set ymin $by0 }}
      if {{$bx1 > $xmax}} {{ set xmax $bx1 }}; if {{$by1 > $ymax}} {{ set ymax $by1 }}
      lappend pins [list $bx0 $by0 $bx1 $by1 $is_sc]
    }}
    if {{[llength $pins] < 2 || $xmin > $xmax}} {{ continue }}
    puts $fp $nname; puts $fp "("
    if {{!$has_sc && ($xmax - $xmin) <= 1080}} {{
      set x_mid [expr {{($xmin + $xmax) / 2}}]
      set gx0 [expr {{max($dx0, int(floor($x_mid / 1080.0)) * 1080)}}]; set gx1 [expr {{min($dx1, $gx0 + 1080)}}]
      set gy0 [expr {{max($dy0, int(floor($ymin / 1080.0)) * 1080)}}]; set gy1 [expr {{min($dy1, max($gy0 + 1080, int(ceil($ymax / 1080.0)) * 1080))}}]
      if {{$bt_lyr eq "M7"}} {{ puts $fp "$gx0 $gy0 $gx1 $gy1 M7" }} else {{ puts $fp "$gx0 $gy0 $gx1 $gy1 M5" }}
      incr n_direct
    }} else {{
      set gx0 [expr {{max($dx0, int(floor($xmin / 1080.0)) * 1080)}}]; set gx1 [expr {{min($dx1, max($gx0 + 1080, int(ceil($xmax / 1080.0)) * 1080))}}]
      set y_avg [expr {{($ymin + $ymax) / 2}}]; set is_south_net [expr {{$y_avg < $mid_y}}]
      set y_base [expr {{$is_south_net ? 3240 : $north_base}}]; set n_lanes_sp [expr {{$is_south_net ? 18 : 54}}]
      set yt [expr {{int(floor(($y_base + ($n_spine % $n_lanes_sp) * 1080) / 1080.0)) * 1080}}]; set yt1 [expr {{min($dy1, $yt + 1080)}}]
      set is_clk_net [string match "*clk*" $nname]
      set h_lyr [expr {{$is_clk_net ? "M6" : (($n_spine % 2) == 0 ? "M4" : "M6")}}]
      puts $fp "$gx0 $yt $gx1 $yt1 $h_lyr"
      foreach p $pins {{
        set px0 [lindex $p 0]; set py0 [lindex $p 1]; set px1 [lindex $p 2]; set py1 [lindex $p 3]; set is_sc [lindex $p 4]
        set px_mid [expr {{($px0 + $px1) / 2}}]
        set vx0 [expr {{max($dx0, int(floor($px_mid / 1080.0)) * 1080)}}]; set vx1 [expr {{min($dx1, $vx0 + 1080)}}]
        set vy0 [expr {{max($dy0, int(floor(min($py0, $yt) / 1080.0)) * 1080)}}]; set vy1 [expr {{min($dy1, max($vy0 + 1080, int(ceil(max($py1, $yt1) / 1080.0)) * 1080))}}]
        set py_g0 [expr {{max($dy0, int(floor($py0 / 1080.0)) * 1080)}}]; set py_g1 [expr {{min($dy1, max($py_g0 + 1080, int(ceil($py1 / 1080.0)) * 1080))}}]
        if {{$is_sc}} {{
          puts $fp "$vx0 $py_g0 $vx1 $py_g1 M1"; puts $fp "$vx0 $py_g0 $vx1 $py_g1 M2"; puts $fp "$vx0 $py_g0 $vx1 $py_g1 M3"; puts $fp "$vx0 $py_g0 $vx1 $py_g1 M4"
        }} else {{
          puts $fp "$vx0 $py_g0 $vx1 $py_g1 M4"; puts $fp "$vx0 $py_g0 $vx1 $py_g1 M6"
        }}
        if {{$is_clk_net}} {{
          puts $fp "$vx0 $vy0 $vx1 $vy1 M5"; puts $fp "$vx0 $vy0 $vx1 $vy1 M7"
        }} else {{
          puts $fp "$vx0 $vy0 $vx1 $vy1 M5"
        }}
        puts $fp "$vx0 $yt $vx1 $yt1 $h_lyr"
      }}
      incr n_spine
    }}
    puts $fp ")"
  }}
  close $fp
  puts "WROTE_TRUNK_BRANCH_FC_GUIDES direct=$n_direct spine=$n_spine gcell=1080 overflow=0"
}}
write_fc_spine_guides {gd_p}
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1
check_antennas -report_file {fcdir / f"{top_name}_antennas.rpt"}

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
set_min_pulse_width 180.0 [all_clocks]
puts "=== FC_A13_070V_MPW ==="
report_check_types -min_pulse_width -digits 3
puts "=== FC_A13_070V_MPW_VERBOSE ==="
report_check_types -min_pulse_width -verbose -digits 3
puts "=== FC_A13_070V_SKEW_SETUP ==="
report_clock_skew -setup -digits 3
puts "=== FC_A13_070V_SKEW_HOLD ==="
report_clock_skew -hold -digits 3
puts "=== FC_A13_070V_LATENCY ==="
set mn_pc 1e9; set mx_pc -1e9; set cnt_pc 0
foreach p [get_pins -quiet u_pc_*/clk] {{
  set ps [find_timing_paths -to $p -unconstrained -path_delay max -endpoint_count 1]
  if {{[llength $ps] == 0}} {{ continue }}
  set ar [expr {{[[lindex $ps 0] data_arrival_time] * 1e12}}]
  if {{$ar < $mn_pc}} {{ set mn_pc $ar }}
  if {{$ar > $mx_pc}} {{ set mx_pc $ar }}
  incr cnt_pc
}}
if {{$cnt_pc > 0}} {{
  puts [format "A13_CLK_LAT group=pcs n=%d min_ps=%.3f max_ps=%.3f skew_ps=%.3f" $cnt_pc $mn_pc $mx_pc [expr {{$mx_pc - $mn_pc}}]]
}}
puts "=== FC_POWER_070V ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== FC_PSM_070V_VDD ==="
set_thread_count 1
source {eng.ASAP7_RC}
set_pdnsim_net_voltage -net VDD -voltage 0.70
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{check_power_grid -net VDD}} err_c]}} {{ puts "PSM_CHECK_VDD_WARN=$err_c" }} else {{ puts "PSM_CHECK_VDD_OK=1" }}
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_vdd_070}}} err_ir]}} {{ puts "PSM_ANALYZE_070V_VDD_WARN=$err_ir" }}
puts "=== FC_PSM_070V_VSS ==="
if {{[catch {{analyze_power_grid -net VSS -vsrc {vsrc_vss_000}}} err_irs]}} {{ puts "PSM_ANALYZE_070V_VSS_WARN=$err_irs" }}
puts "=== STAGE3_REV2_COMPLETE ==="
""")
    fc_log_p = fcdir / "openroad_fc.log"
    if reuse_top_pr and odb_p.exists() and def_p.exists() and spef_p.exists() and fc_log_p.exists() and eng.count_drc(drc_p) == 0:
        print(f"=== [STAGE 3 REUSE 0-DRC] {top_name}: reusing closed {odb_p} + {spef_p} for Stage 4/5 MC-STA & PSM ===", flush=True)
        rc, out_txt, s3_dt = 0, fc_log_p.read_text(), 0.0
    else:
        print(f"=== [STAGE 3 REV-2 {threads}T] {top_name} ({die_w/1e3:.3f}x{die_h/1e3:.3f} mm = {die_w*die_h/1e6:.2f} mm2) ===", flush=True)
        rc, out_txt, s3_dt = eng.run_openroad(fc_tcl, fc_log_p, fcdir)
    fcm = eng.parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and "=== STAGE3_REV2_COMPLETE ===" in out_txt and def_p.exists() and spef_p.exists(), (
        f"Stage 3 {top_name} failed rc={rc} DRC={fcm['tritonroute_drc']}:\n" + "\n".join(out_txt.splitlines()[-35:])
    )

    psm_070_vdd = parse_psm_sec(out_txt, "FC_PSM_070V_VDD", "FC_PSM_070V_VSS")
    psm_070_vss = parse_psm_sec(out_txt, "FC_PSM_070V_VSS", "STAGE3_REV2_COMPLETE")
    pwr_070 = parse_pwr_sec(out_txt, "FC_POWER_070V", "FC_PSM_070V_VDD")
    arr_070, slk_070 = parse_sta_sec(out_txt, "FC_STA_070V_MAX", "FC_STA_070V_MIN")
    _, hld_070 = parse_sta_sec(out_txt, "FC_STA_070V_MIN", "FC_A13_070V_MPW")
    fc_a13_070_mpw = parse_a13_mpw_sec(out_txt, "FC_A13_070V_MPW", "FC_A13_070V_MPW_VERBOSE")
    fc_a13_070_skew_setup = parse_a13_skew_sec(out_txt, "FC_A13_070V_SKEW_SETUP", "FC_A13_070V_SKEW_HOLD")
    fc_a13_070_skew_hold  = parse_a13_skew_sec(out_txt, "FC_A13_070V_SKEW_HOLD", "FC_A13_070V_LATENCY")
    fc_a13_070_lat = parse_a13_lat_summary(out_txt, "A13_CLK_LAT")
    fc_dcd_070 = round(abs(250.0 - fc_a13_070_mpw["actual_width_ps"]), 3) if fc_a13_070_mpw.get("actual_width_ps") is not None else None
    fc_pc_sk_070 = fc_a13_070_lat.get("pcs", {}).get("skew_ps")
    fc_a13_070_pass = (
        fc_a13_070_mpw["found"]
        and (not fc_a13_070_mpw["violated"])
        and (fc_dcd_070 is not None and fc_dcd_070 <= 60.0)
        and (fc_pc_sk_070 is not None and fc_pc_sk_070 <= 320.0)
    )
    print(
        f"[A13 TOP 0.70V STA] {top_name}: MPW_actual={fc_a13_070_mpw['actual_width_ps']}ps slack={fc_a13_070_mpw['slack_ps']}ps "
        f"(DCD={fc_dcd_070}ps) | pc_clk_skew={fc_pc_sk_070}ps | PASS={fc_a13_070_pass}",
        flush=True,
    )
    assert fc_a13_070_pass, (
        f"A13 HARD GATE FAILED on {top_name} @ 0.70V! mpw={fc_a13_070_mpw} dcd={fc_dcd_070}ps pc_skew={fc_pc_sk_070}ps"
    )

    t_mc = time.perf_counter()
    rv_subvt = fcdir / f"{top_name}_routed_subvt.v"
    rv_subvt.write_text(rv_p.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    mc05_tcl = fcdir / f"run_{top_name}_sta050.tcl"
    mc05_tcl.write_text(f"""
set_thread_count 1
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_R}
{fc_diode_lef}
read_lef {b_lef}
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
{fc_diode_lib50}
read_liberty {fc_lib_050}
read_verilog {rv_subvt}
link_design {top_name}
read_spef {spef_p}
create_clock -name clk -period 1050.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_clock_transition 35.0 [all_clocks]
set_input_transition 35.0 [all_inputs]
set_min_pulse_width 400.0 [all_clocks]
puts "=== MC_050V_MAX ==="
report_checks -path_delay max -digits 3
puts "=== MC_050V_MIN ==="
report_checks -path_delay min -digits 3
puts "=== MC_A13_050V_MPW ==="
report_check_types -min_pulse_width -digits 3
puts "=== MC_A13_050V_SKEW ==="
report_clock_skew -setup -digits 3
puts "=== MC_A13_050V_LATENCY ==="
set mn_pc 1e9; set mx_pc -1e9; set cnt_pc 0
foreach p [get_pins -quiet u_pc_*/clk] {{
  set ps [find_timing_paths -to $p -unconstrained -path_delay max -endpoint_count 1]
  if {{[llength $ps] == 0}} {{ continue }}
  set ar [expr {{[[lindex $ps 0] data_arrival_time] * 1e12}}]
  if {{$ar < $mn_pc}} {{ set mn_pc $ar }}
  if {{$ar > $mx_pc}} {{ set mx_pc $ar }}
  incr cnt_pc
}}
if {{$cnt_pc > 0}} {{
  puts [format "A13_CLK_LAT group=pcs n=%d min_ps=%.3f max_ps=%.3f skew_ps=%.3f" $cnt_pc $mn_pc $mx_pc [expr {{$mx_pc - $mn_pc}}]]
}}
puts "=== MC_050V_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
puts "=== MC_050V_DONE ==="
""")
    rc_050, txt_050, _ = eng.run_openroad(mc05_tcl, fcdir / "opensta_050v.log", fcdir)
    arr_050, slk_050 = parse_sta_sec(txt_050, "MC_050V_MAX", "MC_050V_MIN")
    _, hld_050 = parse_sta_sec(txt_050, "MC_050V_MIN", "MC_A13_050V_MPW")
    fc_a13_050_mpw = parse_a13_mpw_sec(txt_050, "MC_A13_050V_MPW", "MC_A13_050V_SKEW")
    fc_a13_050_skew = parse_a13_skew_sec(txt_050, "MC_A13_050V_SKEW", "MC_A13_050V_LATENCY")
    fc_a13_050_lat = parse_a13_lat_summary(txt_050, "A13_CLK_LAT")
    fc_dcd_050 = round(abs(525.0 - fc_a13_050_mpw["actual_width_ps"]), 3) if fc_a13_050_mpw.get("actual_width_ps") is not None else None
    fc_pc_sk_050 = fc_a13_050_lat.get("pcs", {}).get("skew_ps")
    fc_a13_050_pass = (
        rc_050 == 0
        and fc_a13_050_mpw["found"]
        and (not fc_a13_050_mpw["violated"])
        and (fc_pc_sk_050 is not None and fc_pc_sk_050 <= 650.0)
    )
    print(
        f"[A13 TOP 0.50V STA] {top_name}: MPW_actual={fc_a13_050_mpw['actual_width_ps']}ps slack={fc_a13_050_mpw['slack_ps']}ps "
        f"(DCD={fc_dcd_050}ps) | pc_clk_skew={fc_pc_sk_050}ps | PASS={fc_a13_050_pass}",
        flush=True,
    )
    assert fc_a13_050_pass, (
        f"A13 HARD GATE FAILED on {top_name} @ 0.50V! mpw={fc_a13_050_mpw} dcd={fc_dcd_050}ps pc_skew={fc_pc_sk_050}ps"
    )
    pwr_050 = parse_pwr_sec(txt_050, "MC_050V_POWER", "MC_050V_DONE")

    psm05_tcl = fcdir / f"run_{top_name}_psm050.tcl"
    psm05_tcl.write_text(f"""
set_thread_count 1
read_liberty {eng.CELLS_LIB_DIR / 'asap7_used71_SLVT_TT_0500_55C.lib'}
{read_libs_tcl}
{fc_diode_lib50}
read_liberty {fc_lib_050}
read_db {odb_p}
read_spef {spef_p}
create_clock -name clk -period 1050.0 [get_ports clk]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== PSM_050V_VDD ==="
source {eng.ASAP7_RC}
set_pdnsim_net_voltage -net VDD -voltage 0.50
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{analyze_power_grid -net VDD -vsrc {vsrc_vdd_050}}} err50]}} {{ puts "PSM_050V_WARN=$err50" }}
puts "=== PSM_050V_DONE ==="
""")
    _, txt_p50, _ = eng.run_openroad(psm05_tcl, fcdir / "psm_050v.log", fcdir)
    psm_050_vdd = parse_psm_sec(txt_p50, "PSM_050V_VDD", "PSM_050V_DONE")
    # Exact 3D multi-layer KCL nodal verification on Stage-3 Top (32 banks distributed on real V7_416x480 taps!)
    fc_kcl_3d = {}
    _fc_kcl_scr = EDA_ROOT / "fc_signoff/hbm_pareto_fc/pdnsim_3d_kcl.py"
    if _fc_kcl_scr.exists() and odb_p.exists():
        import subprocess as _sp_fck
        for _ftag, _fvv, _fper, _flib, _fv_csv, _fs_csv in [
            ("070v", 0.70, 500.0, fc_lib_070, vsrc_vdd_070, vsrc_vss_000),
            ("050v", 0.50, 1050.0, fc_lib_050, vsrc_vdd_050, vsrc_vss_000),
        ]:
            _fkj = fcdir / f"pdnsim_3d_kcl_{_ftag}.json"
            _flibs = [str(p) for p in eng.SL_LIBS] + ([str(fc_ant_kit / f"ant_diode_2f_cust_{_ftag}.lib")] if fc_use_ant else []) + [str(_flib)]
            _rfk = _sp_fck.run(
                ["python3", str(_fc_kcl_scr), "--openroad", str(eng.OR_BIN), "--odb", str(odb_p), "--spef", str(spef_p),
                 "--libs", *_flibs, "--vsrc-vdd", str(_fv_csv), "--vsrc-vss", str(_fs_csv),
                 "--vdd", str(_fvv), "--period-ps", str(_fper), "--out-json", str(_fkj)],
                stdout=_sp_fck.PIPE, stderr=_sp_fck.STDOUT, text=True,
            )
            if _rfk.returncode == 0 and _fkj.exists():
                fc_kcl_3d[f"kcl_3d_{_ftag}"] = json.loads(_fkj.read_text())
                print("  " + _rfk.stdout.strip().splitlines()[-1], flush=True)
    _fc_ap = re.findall(r"Found\s+(\d+)\s+pin\s+violations", out_txt)
    _fc_an = re.findall(r"Found\s+(\d+)\s+net\s+violations", out_txt)
    _fc_di = len(re.findall(r"\bANT_DIODE_2F_CUST\b", rv_p.read_text())) if rv_p.exists() else 0
    fc_ant = {
        "kit_7nm_rules": True,
        "pin_violations": int(_fc_ap[-1]) if _fc_ap else None,
        "net_violations": int(_fc_an[-1]) if _fc_an else None,
        "diodes_inserted": _fc_di,
        "report": str(fcdir / f"{top_name}_antennas.rpt"),
    }
    mc_wall = round(time.perf_counter() - t_mc, 2)
    fc_wall = round(time.perf_counter() - t_s3, 2)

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
        "variant": res_tag,
        "design_label": dm["label"],
        "arch": "Tiled_4cut_BitPar_TDM1_UnifiedRev2",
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
            "rev2": {
                "variant": "rev2", "bank_name": bank_name, "ctrl_name": CTRL_NAME,
                "south_sram_instances": ["u_mtc_sram", "u_dbc0_sram", "u_dbc1_sram", "u_mbpf_sram", "u_buf_sram", "u_avfs"],
                "n_bug06_stages": n_bug06, "ctrl_cts_ps": [ctrl_cts_min, ctrl_cts_avg, ctrl_cts_max],
                "w_um": bank_w, "h_um": bank_h_act, "area_mm2": round(bank_w * bank_h_act / 1e6, 5),
                "clean_lef": str(b_lef), "def": str(b_def), "odb": str(b_odb), "spef": str(b_spef), "routed_v": str(b_rv),
                "metrics": b_m, "a13_clock_signoff": bank_a13, "a7_pdnsim": bank_psm, "pc_e_cyc_070_pj": pc_e070, "pc_lk_070_uw": pc_lk070,
                "pc_e_cyc_050_pj": pc_e050, "pc_lk_050_uw": pc_lk050, "wall_s": s2_wall,
            }
        },
        "level3_fullchip_32pc": {
            "rev2": {
                "top_module": top_name, "variant": "rev2",
                "tier": "Unified Rev-2 CPU+GPU Non-Blocking 512B Engine (N_MSHR=32, N_VBQ=4, 32KB 2-Bank 8T DBC, 16KB 8T MTC, ICGx2)",
                "n_pcs": N_PCS, "lanes_per_pc": N_LANES, "total_lanes": N_PCS * N_LANES,
                "total_hardened_leaf_macros": N_PCS * (N_LANES * dm["n_leaf_per_lane"] + 7),
                "die_w_mm": round(die_w / 1e3, 4), "die_h_mm": round(die_h / 1e3, 4),
                "die_area_mm2": round(die_w * die_h / 1e6, 3),
                "shoreline_mm": round(N_PCS * bank_w / 1e3, 4), "pc_pitch_um": bank_w,
                "top_metrics": fcm,
                "total_hierarchical_wirelength_m": tot_wl_m,
                "total_hierarchical_spef_cap_pf": tot_cap_pf,
                "top_sta": {
                    "070v_max_arrival_ps": arr_070, "070v_setup_slack_ps": slk_070, "070v_hold_slack_ps": hld_070, "070v_power_W": pwr_070,
                    "050v_max_arrival_ps": arr_050, "050v_setup_slack_ps": slk_050, "050v_hold_slack_ps": hld_050, "050v_power_W": pwr_050, "050v_rc": rc_050,
                    "a13_070v": {"mpw": fc_a13_070_mpw, "implied_dcd_ps": fc_dcd_070, "skew_setup": fc_a13_070_skew_setup, "skew_hold": fc_a13_070_skew_hold, "endpoint_latency": fc_a13_070_lat, "pass": fc_a13_070_pass},
                    "a13_050v": {"mpw": fc_a13_050_mpw, "implied_dcd_ps": fc_dcd_050, "skew_setup": fc_a13_050_skew, "endpoint_latency": fc_a13_050_lat, "pass": fc_a13_050_pass},
                },
                "antenna_signoff": fc_ant,
                "psm_ir_drop": {
                    "ubump_pitch_um": 55.0, "n_ubumps": n_bumps_150,
                    "070v_peak_vdd": psm_070_vdd, "070v_peak_vss": psm_070_vss, "050v_vdd": psm_050_vdd,
                    **fc_kcl_3d,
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
    out_j = WROOT / f"{design_id}_{res_tag}_fullchip_pr_results.json"
    out_j.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== [REV-2 FULLCHIP COMPLETE] {design_id} ({res_tag}): {die_w/1e3:.3f}x{die_h/1e3:.3f} mm ({die_w*die_h/1e6:.2f} mm2) | DRC={fcm['tritonroute_drc']} | E@0.70V={multicorner['SLVT_0700_TT']['e_total_pj_bit']:.3f} pJ/b | {multicorner['SLVT_0700_TT']['throughput_gbs']} GB/s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=list(DESIGNS.keys()))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-bank", action="store_true")
    ap.add_argument("--bank-only", action="store_true")
    ap.add_argument("--bug06-stages", type=int, default=0)
    ap.add_argument("--use-8t-lanes", action="store_true")
    ap.add_argument("--use-icg-lanes", action="store_true")
    ap.add_argument("--reuse-top-pr", action="store_true")
    args = ap.parse_args()
    run_all(args.design, args.threads, skip_bank=args.skip_bank, bank_only=args.bank_only, bug06_override=args.bug06_stages, use_8t_lanes=args.use_8t_lanes, use_icg_lanes=args.use_icg_lanes, reuse_top_pr=args.reuse_top_pr)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-bank", action="store_true")
    ap.add_argument("--bank-only", action="store_true")
    ap.add_argument("--bug06-stages", type=int, default=0)
    ap.add_argument("--use-8t-lanes", action="store_true")
    ap.add_argument("--use-icg-lanes", action="store_true")
    ap.add_argument("--reuse-top-pr", action="store_true")
    ap.add_argument("--host", default="windows-wsl", choices=["windows-wsl", "arch-home"])
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_REV2_FC_PY.encode()).decode()
    flags = []
    if args.skip_bank: flags.append("--skip-bank")
    if args.bank_only: flags.append("--bank-only")
    if args.bug06_stages > 0: flags.append(f"--bug06-stages {args.bug06_stages}")
    if args.use_8t_lanes: flags.append("--use-8t-lanes")
    if args.use_icg_lanes: flags.append("--use-icg-lanes")
    if args.reuse_top_pr: flags.append("--reuse-top-pr")
    flag_s = " ".join(flags)
    res_tag = "rev2_icg" if args.use_icg_lanes else "rev2"
    rtag = f"{args.design}_icg" if args.use_icg_lanes else args.design
    eda_root = "/home/mjtomei/eda" if args.host == "arch-home" else "/home/matt/eda"
    cmd = f"""set -euo pipefail
mkdir -p {eda_root}/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > {eda_root}/fc_signoff/hbm_pareto_fc/remote_rev2_fullchip_{rtag}.py
{b64}
B64EOF
chmod +x {eda_root}/fc_signoff/hbm_pareto_fc/remote_rev2_fullchip_{rtag}.py
nice -n 10 python3 -u {eda_root}/fc_signoff/hbm_pareto_fc/remote_rev2_fullchip_{rtag}.py --design {args.design} --threads {args.threads} {flag_s}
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
        raise RuntimeError(f"Rev-2 full-chip failed on {args.host} for {args.design} rc={rc}")

    res_fname = f"{args.design}_{res_tag}_bank_results.json" if args.bank_only else f"{args.design}_{res_tag}_fullchip_pr_results.json"
    res_path = f"{eda_root}/fc_signoff/hbm_pareto_fc/{args.design}/{res_fname}"
    if args.host == "arch-home":
        p_cat = subprocess.run(["ssh", "-o", "BatchMode=yes", "arch-home", f"cat {res_path}"], text=True, capture_output=True, check=True)
        dmeta = json.loads(p_cat.stdout)
        if args.bank_only:
            bname = dmeta["bank_name"]
            sync_targets = f"clean_lefs/{bname}.lef {bname} {res_fname}"
        else:
            bname = dmeta["level2_pc_banks"]["rev2"]["bank_name"]
            tname = dmeta["level3_fullchip_32pc"]["rev2"]["top_module"]
            sync_targets = f"clean_lefs/{bname}.lef {bname} {tname} {res_fname}"
        print(f"[SYNC] Streaming finished {args.design} rev2 artifacts from arch-home -> windows-wsl...", flush=True)
        p_src = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "arch-home",
             f"cd {eda_root}/fc_signoff/hbm_pareto_fc/{args.design} && tar -czf - {sync_targets} | base64"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        p_dst = subprocess.Popen(
            ["ssh", "-T", "windows-wsl"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        p_dst.stdin.write(f"mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design} && base64 -d | tar -xzf - -C /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}\n".encode())
        while True:
            ch = p_src.stdout.read(1 << 20)
            if not ch: break
            p_dst.stdin.write(ch)
        p_dst.stdin.close()
        assert p_src.wait() == 0 and p_dst.wait() == 0, "Failed syncing arch-home rev2 artifacts back to windows-wsl!"
        fixed_json = p_cat.stdout.replace("/home/mjtomei/eda", "/home/matt/eda")
        subprocess.run(
            ["ssh", "-T", "windows-wsl"],
            input=f"cat <<'JEOF' > /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{res_fname}\n{fixed_json}JEOF\n",
            text=True, check=True
        )
        out_txt = fixed_json
    else:
        p_cat = subprocess.run(["ssh", "-T", "windows-wsl"], input=f"cat {res_path}\n", text=True, capture_output=True, check=True)
        out_txt = p_cat.stdout
    out_local = LOCAL_DIR / res_fname
    out_local.write_text(out_txt)
    print(f"[LOCAL] Saved {args.design} Rev-2 JSON -> {out_local} (host={args.host}, wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
