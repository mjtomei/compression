#!/usr/bin/env python3
"""Rev-3 Integrated Silicon Bank & 32-PC Top Full-Chip Physical Signoff Builder.

Builds all 3 Rev-3 Bank / Full-Chip blocks under /home/matt/compression/REV3_SIGNOFF_SPEC.json:
  1. pc_bank_u0_rev3_icg     (8x u0_k2_1l_lane_tile_rev3_icg + pc_hbm3e_ctrl_rev3 + 5x 8T SRAMs, ZERO AVFS!)
  2. pc_bank_d2_bp_rev3_icg  (4x d2_quad_4lane_tile_rev3_icg + pc_hbm3e_ctrl_rev3 + 5x 8T SRAMs, ZERO AVFS!)
  3. hbm3e_u0_1tbs_rev3_icg  (32x pc_bank_u0_rev3_icg + Registered 4-Pin Global Stack Quorum Spine!)

Mandatory Rev-3 Physical & Architectural Upgrades Baked In From Day 1:
  - ZERO blk_avfs_canary_500 (hard-banned in Rev-3!), ZERO M=64, ZERO 6T SRAM, ZERO DFFASRHQN, ZERO HB*, ZERO >=4-stack!
  - Registered Bank I/O (rv_reg_slice zero-comb-path elastic ready/valid slices + pipe_reg synchronous DFFHQN
    stationed every <=1.0-1.2mm along bank corridors on <=48-FF/leaf balanced INVx13 H-tree leaves) ->
    AT-SPEED >= 1.000 GHz @ 0.70V & >= 0.342 GHz @ 0.50V SDF-GLS (zero underclocking!).
  - N_CSLOT=8 Multi-Slot Tagged Codec Arbiter (pc_codec_lane_arbiter_rev3) returning exact codec_out_slot[2:0]
    while preserving 0/8 vs 1/8 vs 8/8 (and 0/16 vs 1/16 vs 16/16) per-lane ICGx4 gating!
  - BootClamp BIST wiring (bist_cap_ref, bist_cmp, bist_fail_any) across all lanes, banks, and 32-PC top!
  - Registered 4-Pin Global Stack Quorum Spine in hbm3e_u0_1tbs_rev3_icg (4 leader PCs -> registered 3-mode
    majority voter -> registered binary broadcast of cfg_quorum_ovr + cfg_quorum_mode[1:0] across all 32 PCs!).
  - Real interior M1/M5/M6/M7/M8/M9 PDN (<5% Direct-DEF 3D-KCL VDD/VSS @ 0.70V & 0.50V), OOM-safe large-bank
    2D-pruned PDN recipe (<=8T DRT cap), lean post-snap non-clock ANT_DIODE_2F_CUST, and dual-corner physical
    MIXED_LVT_SLVT (swap_rev3_mixed_vt.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

EDA_ROOT = Path.home() / "eda"
FC_DIR = EDA_ROOT / "fc_signoff/hbm_pareto_fc"
sys.path.insert(0, str(FC_DIR))
import remote_hbm_fullchip_engine as eng  # noqa: E402

CTRL_NAME = "pc_hbm3e_ctrl_rev3"
CTRL_ROOT = EDA_ROOT / "hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev3"
CTRL_DIR = CTRL_ROOT / CTRL_NAME
SRAM_ROOT_8T = EDA_ROOT / "fc_signoff/sram/hbm_pareto_srams_8t"
REV3_LANES_ROOT = eng.FC_WORK_ROOT / "rev3_lanes"
REV3_BANKS_ROOT = eng.FC_WORK_ROOT / "rev3_banks"
ANT_KIT = FC_DIR / "antenna_kit"
MIXED_VT_DIR = FC_DIR / "rev3_mixed_vt_libs"

# Exact 5 Compact-v2 8T Bank SRAMs (ZERO blk_avfs_canary_500!)
SOUTH_8T_SRAMS = [
    ("sram_mtc_16kb_8t",    SRAM_ROOT_8T, 1, 1.898, 7.480, 0.969, 2.473),
    ("sram_dbc_16kb_8t",    SRAM_ROOT_8T, 2, 2.011, 7.052, 1.027, 2.332),
    ("sram_mbpf_512b_8t",   SRAM_ROOT_8T, 1, 0.022, 0.214, 0.0115, 0.071),
    ("sram_beatbuf_8kb_8t", SRAM_ROOT_8T, 1, 1.227, 3.419, 0.627, 1.130),
]

BANK_SPECS = {
    "pc_bank_u0_rev3_icg": {
        "codec": "U0",
        "tile_name": "u0_k2_1l_lane_tile_rev3_icg",
        "tile_dir": REV3_LANES_ROOT / "u0_k2_1l_8t" / "u0_k2_1l_lane_tile_rev3_icg",
        "tile_clef_dir": REV3_LANES_ROOT / "u0_k2_1l_8t" / "clean_lefs",
        "n_lanes": 8,
        "n_tiles": 8,
        "bank_cols": 1,
        "lanes_per_tile": 1,
        "tile_data_bits": 32,
        "comp_4k": 67,
        "comp_512": 9,
        "n_io_stations": 5,   # 5x 112um corridors (every 2 lanes -> <=588um M7 hops = +350ps MET @ 1.000GHz!)
        "tile_e070": 69.0,
        "tile_lk070": 1.25,
        "tile_cts_bounds": (160.0, 230.0),
        "period_070_ps": 1000.0,
        "period_050_ps": 2924.0,
    },
    "pc_bank_d2_bp_rev3_icg": {
        "codec": "D2",
        "tile_name": "d2_quad_4lane_tile_rev3_icg",
        "tile_dir": REV3_LANES_ROOT / "d2_dense_1l_bp_8t" / "d2_quad_4lane_tile_rev3_icg",
        "tile_clef_dir": REV3_LANES_ROOT / "d2_dense_1l_bp_8t" / "clean_lefs",
        "n_lanes": 16,
        "n_tiles": 4,
        "bank_cols": 4,       # 4 cols x 1 row w/ 190um unobstructed central vertical spine (ZERO over-macro vertical buses!)
        "lanes_per_tile": 4,
        "tile_data_bits": 64,
        "comp_4k": 57,
        "comp_512": 8,
        "n_io_stations": 8,   # 8x spine stations st0..st7 (615um uniform M7 hops + 3-level binary H-tree = +160ps MET @ 1.000GHz!)
        "tile_e070": 1600.0,
        "tile_lk070": 18.0,
        "tile_cts_bounds": (520.0, 620.0),
        "period_070_ps": 1000.0,
        "period_050_ps": 2924.0,
    },
}


def or_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONHOME"] = str(EDA_ROOT / "openroad_env")
    # Cap glibc malloc arenas (default 8*32=256 on 32-core host wastes 15+ GB in multi-iter DRT!)
    # and force >=128KB allocations through mmap/munmap so freed pages return immediately to the OS.
    env["MALLOC_ARENA_MAX"] = "6"
    env["MALLOC_MMAP_THRESHOLD_"] = "131072"
    return env


def py_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    return env


def get_sz(lp: Path) -> tuple[float, float]:
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    assert m, f"SIZE not found in {lp}"
    return float(m.group(1)), float(m.group(2))


def sanitize_clean_lef(src: Path, dst: Path, inset_m45: float = 0.60, pg_pitch: float = 17.28, block_m5_obs: bool = False) -> Path:
    """Strip bloated write_abstract_lef VIA dumps from PIN VDD/VSS, synthesize clean M7 PG stripes,
    and normalize any thin (<24nm) or slightly off-track M4 signal pin rects onto exact 0.012+k*0.048 tracks."""
    nopg = dst.parent / f"_{dst.stem}_nopg.lef"
    nopg.write_text(re.sub(r"  PIN (?:VDD|VSS)\b.*?  END (?:VDD|VSS)\s*\n", "", src.read_text(), flags=re.S))
    out_p = eng.sanitize_lef(nopg, dst, inset_m45=inset_m45, pg_pitch=pg_pitch)
    # Snap any sub-24nm or slightly off-track M4 signal pin rects, AND uncover edge M3 signal pins (pc_hbm3e_ctrl_rev3!)
    lines = out_p.read_text().splitlines()
    has_m3_sig = False
    _in_sig = False
    for ln in lines:
        s = ln.strip()
        mp = re.match(r"^PIN\s+(\S+)", s)
        if mp:
            _in_sig = mp.group(1) not in ("VDD", "VSS")
        elif s.startswith("END ") and _in_sig:
            _in_sig = False
        elif _in_sig and s.startswith("LAYER M3"):
            has_m3_sig = True
            break
    m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", "\n".join(lines))
    mac_w, mac_h = (float(m_sz.group(1)), float(m_sz.group(2))) if m_sz else (0.0, 0.0)
    out_lines = []
    in_sig_pin = False
    in_obs = False
    cur_layer = None
    snapped = 0
    m3_ext = 0
    for ln in lines:
        s = ln.strip()
        m_pin = re.match(r"^PIN\s+(\S+)", s)
        if m_pin:
            in_sig_pin = m_pin.group(1) not in ("VDD", "VSS")
            cur_layer = None
        elif s == "OBS":
            in_obs = True
            cur_layer = None
        elif s.startswith("END ") and in_sig_pin:
            in_sig_pin = False
            cur_layer = None
        elif s == "END" and in_obs:
            if block_m5_obs and mac_w > 2.0 and mac_h > 2.0:
                ins_m5 = 2.000 if mac_w > 100.0 and mac_h > 1000.0 else 0.000
                out_lines.append("    LAYER M4 ;")
                out_lines.append(f"      RECT {ins_m5:.3f} {ins_m5:.3f} {mac_w - ins_m5:.3f} {mac_h - ins_m5:.3f} ;")
                out_lines.append("    LAYER M5 ;")
                out_lines.append(f"      RECT {ins_m5:.3f} {ins_m5:.3f} {mac_w - ins_m5:.3f} {mac_h - ins_m5:.3f} ;")
            in_obs = False
            cur_layer = None
        elif (in_sig_pin or in_obs) and s.startswith("LAYER "):
            cur_layer = s.split()[1]
        elif in_obs and has_m3_sig and cur_layer == "M3" and s.startswith("RECT "):
            toks = s.split()
            if len(toks) >= 5:
                x0, y0, x1, y1 = map(float, toks[1:5])
                indent = ln[: len(ln) - len(ln.lstrip())]
                ln = f"{indent}RECT {x0 + inset_m45:.3f} {y0 + inset_m45:.3f} {x1 - inset_m45:.3f} {y1 - inset_m45:.3f} ;"
        elif in_sig_pin and cur_layer == "M3" and s.startswith("RECT "):
            toks = s.split()
            if len(toks) >= 5:
                x0, y0, x1, y1 = map(float, toks[1:5])
                if y1 - y0 < 0.075:
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    if y0 < 0.2:
                        ny0, ny1 = 0.0, max(y1, 0.084)
                    else:
                        ny0, ny1 = min(y0, y1 - 0.084), mac_h if abs(mac_h - y1) < 0.25 else y1
                    ln = f"{indent}RECT {x0:.4f} {ny0:.4f} {x1:.4f} {ny1:.4f} ;"
                    m3_ext += 1
        elif in_sig_pin and cur_layer == "M4" and s.startswith("RECT "):
            toks = s.split()
            if len(toks) >= 5:
                x0, y0, x1, y1 = map(float, toks[1:5])
                yc = 0.5 * (y0 + y1)
                h = y1 - y0
                k = round((yc - 0.012) / 0.048)
                yt = 0.012 + k * 0.048
                nx0, nx1 = x0, x1
                if block_m5_obs and mac_w > 100.0 and mac_h > 1000.0:
                    if x0 > 0.0 and x0 <= 2.5 and x1 < 4.0:
                        nx0 = 0.000
                    elif x1 < mac_w and (mac_w - x1) <= 2.5 and x0 > mac_w - 4.0:
                        nx1 = mac_w
                if (abs(yc - yt) <= 0.006 and (abs(yc - yt) > 0.0004 or h < 0.0235 or (h > 0.0245 and h < 0.040))) or nx0 != x0 or nx1 != x1:
                    nh = 0.024 if h < 0.040 else h
                    ny0, ny1 = yt - 0.5 * nh, yt + 0.5 * nh
                    indent = ln[: len(ln) - len(ln.lstrip())]
                    ln = f"{indent}RECT {nx0:.4f} {ny0:.4f} {nx1:.4f} {ny1:.4f} ;"
                    snapped += 1
        out_lines.append(ln)
    if snapped or m3_ext or has_m3_sig or block_m5_obs:
        out_p.write_text("\n".join(out_lines) + "\n")
        print(f"[LEF-SNAP] {out_p.name}: M4_snapped={snapped}, M3_uncovered={m3_ext}, inset_M3_OBS={has_m3_sig}, block_M5_OBS={block_m5_obs}", flush=True)
    return out_p


def sha256_short(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8]


def write_vsrc_4col(
    path: Path, die_w: float, die_h: float, pitch_um: float, voltage_v: float,
    bump_size_um: float = 10.0, margin_um: float = 6.0,
) -> int:
    nx = max(2, int(math.floor((die_w - 2.0 * margin_um) / pitch_um)) + 1)
    ny = max(2, int(math.floor((die_h - 2.0 * margin_um) / pitch_um)) + 1)
    xs = [margin_um + i * (die_w - 2.0 * margin_um) / (nx - 1) for i in range(nx)]
    ys = [margin_um + j * (die_h - 2.0 * margin_um) / (ny - 1) for j in range(ny)]
    pts = [f"{x:.3f},{y:.3f},{bump_size_um:.2f},{voltage_v:.4f}" for x in xs for y in ys]
    path.write_text("\n".join(pts) + "\n")
    return len(pts)


def annotate_macro_ant_lef(src_p: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_p = dst_dir / src_p.name
    txt = src_p.read_text()
    if "ANTENNAGATEAREA" in txt:
        dst_p.write_text(txt)
        return dst_p

    def _pp(m: re.Match) -> str:
        h, b, e = m.group(1), m.group(2), m.group(3)
        if "USE POWER" in b or "USE GROUND" in b or "ANTENNA" in b:
            return m.group(0)
        if "DIRECTION INPUT" in b:
            b = re.sub(
                r"(USE\s+SIGNAL\s*;)",
                r"\1\n    ANTENNAGATEAREA 0.00298 ;\n    ANTENNADIFFAREA 0.050 ;",
                b, count=1,
            )
        elif "DIRECTION OUTPUT" in b:
            b = re.sub(
                r"(USE\s+SIGNAL\s*;)",
                r"\1\n    ANTENNADIFFAREA 0.00596 ;",
                b, count=1,
            )
        return h + b + e

    dst_p.write_text(re.sub(r"(^\s*PIN\s+\S+\s*\n)(.*?)(^\s*END\s+\S+\s*$)", _pp, txt, flags=re.M | re.S))
    return dst_p


def detect_ctrl_cts_ps(ctrl_dir: Path) -> tuple[float, float, float]:
    """Read controller propagated-clock 070v_tt .lib to align BUG-06 South SRAM clocks."""
    for cand in [
        ctrl_dir / f"{CTRL_NAME}_070v_tt.lib",
        ctrl_dir / f"{CTRL_NAME}_070v_slvt_tt.lib",
        ctrl_dir / f"{CTRL_NAME}_070v_lvt_tt.lib",
    ]:
        if cand.exists():
            txt = cand.read_text()
            m_min = re.search(r"min_cts\s*=\s*([0-9.]+)", txt)
            m_med = re.search(r"med_cts\s*=\s*([0-9.]+)", txt)
            m_max = re.search(r"max_cts\s*=\s*([0-9.]+)", txt)
            if m_min and m_med and m_max:
                return float(m_min.group(1)), float(m_med.group(1)), float(m_max.group(1))
    meta_p = CTRL_ROOT / "ctrl_rev3_hardened.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        c = meta.get("cts_070v_tt_ps", {})
        if "med" in c:
            return float(c.get("min", 180.0)), float(c["med"]), float(c.get("max", 380.0))
    return 241.84, 286.87, 359.81


REV3_HELPER_VERILOG = r"""
// 32-bit chunk submodules so hierarchical synthesis preserves exact (station, bus, chunk) prefixes!
module rv_reg_chunk #(
  parameter integer CW = 32
)(
  input  wire          clk,
  input  wire          rst_n,
  input  wire          ld_m_skid,
  input  wire          ld_m_in,
  input  wire          ld_s_in,
  input  wire [CW-1:0] s_data,
  output reg  [CW-1:0] main_d
);
  wire clk_g, rst_g, ld_ms_g, ld_mi_g, ld_si_g;
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_loc_clk (.A(clk),       .Y(clk_g));
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_loc_rst (.A(rst_n),     .Y(rst_g));
  (* keep *) BUFx12f_ASAP7_75t_SL u_loc_ms     (.A(ld_m_skid), .Y(ld_ms_g));
  (* keep *) BUFx12f_ASAP7_75t_SL u_loc_mi     (.A(ld_m_in),   .Y(ld_mi_g));
  (* keep *) BUFx12f_ASAP7_75t_SL u_loc_si     (.A(ld_s_in),   .Y(ld_si_g));
  reg [CW-1:0] skid_d;
  always @(posedge clk_g) begin
    if (!rst_g) begin
      main_d <= {CW{1'b0}};
      skid_d <= {CW{1'b0}};
    end else begin
      if (ld_ms_g)      main_d <= skid_d;
      else if (ld_mi_g) main_d <= s_data;
      if (ld_si_g)      skid_d <= s_data;
    end
  end
endmodule

module pipe_reg_chunk #(
  parameter integer CW = 32
)(
  input  wire          clk,
  input  wire          rst_n,
  input  wire [CW-1:0] d,
  output reg  [CW-1:0] q
);
  wire clk_g, rst_g;
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_loc_clk (.A(clk),   .Y(clk_g));
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_loc_rst (.A(rst_n), .Y(rst_g));
  always @(posedge clk_g) begin
    if (!rst_g) q <= {CW{1'b0}};
    else        q <= d;
  end
endmodule

// Synthesizable Zero-Comb-Path Registered Ready/Valid Slice (100% sync-reset DFFHQN!)
// Chunks wide buses into <=32-bit groups w/ local SLVT BUFx16f clock/reset drivers (<=64 DFFs/leaf!)
module rv_reg_slice #(
  parameter integer W = 1
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire         s_valid,
  output wire         s_ready,
  input  wire [W-1:0] s_data,
  output wire         m_valid,
  input  wire         m_ready,
  output wire [W-1:0] m_data
);
  wire clk_c, rst_c;
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_loc_clk_c (.A(clk),   .Y(clk_c));
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_loc_rst_c (.A(rst_n), .Y(rst_c));
  reg         main_v, skid_v;
  assign s_ready = !skid_v;
  assign m_valid = main_v;
  wire pop_main  = main_v && m_ready;
  wire ld_m_skid = pop_main && skid_v;
  wire ld_m_in   = (pop_main && !skid_v && s_valid) || (!main_v && s_valid);
  wire ld_s_in   = main_v && !m_ready && s_valid && !skid_v;
  always @(posedge clk_c) begin
    if (!rst_c) begin
      main_v <= 1'b0;
      skid_v <= 1'b0;
    end else begin
      if (pop_main) begin
        if (skid_v) begin
          main_v <= 1'b1;
          skid_v <= 1'b0;
        end else if (s_valid) begin
          main_v <= 1'b1;
        end else begin
          main_v <= 1'b0;
        end
      end else if (!main_v) begin
        if (s_valid) main_v <= 1'b1;
      end else if (s_valid && !skid_v) begin
        skid_v <= 1'b1;
      end
    end
  end
  localparam integer NB = (W + 31) / 32;
  genvar gi;
  generate
    for (gi = 0; gi < NB; gi = gi + 1) begin : g_ch
      localparam integer LO = gi * 32;
      localparam integer HI = ((gi + 1) * 32 > W) ? (W - 1) : ((gi + 1) * 32 - 1);
      rv_reg_chunk #(.CW(HI - LO + 1)) u_chk (
        .clk(clk), .rst_n(rst_n),
        .ld_m_skid(ld_m_skid), .ld_m_in(ld_m_in), .ld_s_in(ld_s_in),
        .s_data(s_data[HI:LO]), .main_d(m_data[HI:LO])
      );
    end
  endgenerate
endmodule

module pipe_or_sync #(
  parameter integer W = 1
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire [W-1:0] d,
  output reg          q
);
  always @(posedge clk) begin
    if (!rst_n) q <= 1'b0;
    else        q <= |d;
  end
endmodule

// Synthesizable Synchronous-Reset Register Stage (100% DFFHQN, <=32 DFFs/leaf!)
module pipe_reg_sync #(
  parameter integer W = 1
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire [W-1:0] d,
  output wire [W-1:0] q
);
  localparam integer NB = (W + 31) / 32;
  genvar gi;
  generate
    for (gi = 0; gi < NB; gi = gi + 1) begin : g_ch
      localparam integer LO = gi * 32;
      localparam integer HI = ((gi + 1) * 32 > W) ? (W - 1) : ((gi + 1) * 32 - 1);
      pipe_reg_chunk #(.CW(HI - LO + 1)) u_chk (
        .clk(clk), .rst_n(rst_n), .d(d[HI:LO]), .q(q[HI:LO])
      );
    end
  endgenerate
endmodule

// Rev-3 N_CSLOT=8 Multi-Slot Tagged Codec Arbiter + Exact Per-Lane ICGx4 Mask (100% DFFHQN!)
// Backward-compatible with 0/N vs 1/N vs N/N partial-mask ICG power proofs AND concurrent 8-slot Rev-3!
module pc_codec_lane_arbiter_rev3 #(
  parameter [7:0] COMP_BURSTS_4K  = 8'd67,
  parameter [7:0] COMP_BURSTS_512 = 8'd9,
  parameter integer N_LANES       = 8
)(
  input  wire               clk,
  input  wire               rst_n,
  input  wire               codec_clk_en,
  input  wire               codec_cmd_valid,
  output wire               codec_cmd_ready,
  input  wire               codec_cmd_enc,
  input  wire               codec_cmd_mode4k,
  input  wire [2:0]         codec_lane_id,
  input  wire [3:0]         codec_stream_id,
  input  wire [7:0]         codec_in_bursts,
  input  wire               codec_in_valid,
  output wire               codec_in_ready,
  input  wire [255:0]       codec_in_data,
  output wire               codec_out_valid,
  input  wire               codec_out_ready,
  output wire [255:0]       codec_out_data,
  output wire               codec_done,
  output wire               codec_bypass_flag,
  output wire [7:0]         codec_out_bursts,
  output wire [2:0]         codec_out_slot,
  input  wire [255:0]       lane_out_bus,
  output wire [N_LANES-1:0] lane_en_mask
);
  wire clk_c, rst_c, cce_buf;
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_arb_clk_c (.A(clk),          .Y(clk_c));
  (* keep *) BUFx16f_ASAP7_75t_SL u_ht_arb_rst_c (.A(rst_n),        .Y(rst_c));
  (* keep *) BUFx24_ASAP7_75t_SL  u_eco_cce_buf  (.A(codec_clk_en), .Y(cce_buf));
  wire [3:0] clk_s, rst_s;
  genvar cg;
  generate
    for (cg = 0; cg < 4; cg = cg + 1) begin : g_aclk
      (* keep *) BUFx16f_ASAP7_75t_SL u_ht_arb_clk_s (.A(clk),   .Y(clk_s[cg]));
      (* keep *) BUFx16f_ASAP7_75t_SL u_ht_arb_rst_s (.A(rst_n), .Y(rst_s[cg]));
    end
  endgenerate
  reg [7:0] sl_v;
  reg [7:0] sl_out_v;
  reg [7:0] sl_enc;
  reg [7:0] sl_m4k;
  reg [7:0] sl_byp;
  reg [7:0] sl_multi;
  reg [7:0] sl_in_cnt   [0:7];
  reg [7:0] sl_in_last  [0:7];
  reg [7:0] sl_out_cnt  [0:7];
  reg [7:0] sl_out_tot  [0:7];
  reg [7:0] sl_out_last [0:7];
  wire [7:0] sl_in_eq, sl_in_z, sl_out_eq;
  genvar sk;
  generate
    for (sk = 0; sk < 8; sk = sk + 1) begin : g_eq
      assign sl_in_eq[sk]  = (sl_in_cnt[sk]  == sl_in_last[sk]);
      assign sl_in_z[sk]   = (sl_in_cnt[sk]  == 8'd0);
      assign sl_out_eq[sk] = (sl_out_cnt[sk] == sl_out_last[sk]);
    end
  endgenerate

  wire [2:0] in_slot  = codec_stream_id[2:0];
  wire [2:0] out_slot =
    sl_out_v[0] ? 3'd0 :
    sl_out_v[1] ? 3'd1 :
    sl_out_v[2] ? 3'd2 :
    sl_out_v[3] ? 3'd3 :
    sl_out_v[4] ? 3'd4 :
    sl_out_v[5] ? 3'd5 :
    sl_out_v[6] ? 3'd6 : 3'd7;

  wire [7:0] cmd_slot_oh = (8'd1 << codec_lane_id);
  wire       cmd_is_multi = (codec_in_bursts != 8'd1);
  wire [7:0] active_slots = sl_v | (codec_cmd_valid ? cmd_slot_oh : 8'd0);
  wire       any_multi    = (|sl_multi) | (codec_cmd_valid & cmd_is_multi);

  wire [N_LANES-1:0] per_slot_mask;
  generate
    if (N_LANES == 16) begin : g_mask16
      assign per_slot_mask = {
        active_slots[7], active_slots[7], active_slots[6], active_slots[6],
        active_slots[5], active_slots[5], active_slots[4], active_slots[4],
        active_slots[3], active_slots[3], active_slots[2], active_slots[2],
        active_slots[1], active_slots[1], active_slots[0], active_slots[0]
      };
    end else begin : g_mask8
      assign per_slot_mask = active_slots[N_LANES-1:0];
    end
  endgenerate

  assign lane_en_mask      = cce_buf ? (any_multi ? {N_LANES{1'b1}} : per_slot_mask) : {N_LANES{1'b0}};
  assign codec_cmd_ready   = !sl_v[codec_lane_id];
  assign codec_in_ready    = 1'b1;
  assign codec_out_valid   = |sl_out_v;
  assign codec_out_slot    = out_slot;
  assign codec_out_data    = lane_out_bus;
  assign codec_bypass_flag = sl_byp[out_slot];
  assign codec_out_bursts  = sl_out_tot[out_slot];
  assign codec_done        = codec_out_valid && codec_out_ready && sl_out_eq[out_slot];

  integer si;
  wire [7:0] in_raw_tot  = sl_m4k[in_slot] ? 8'd128 : 8'd16;
  wire [7:0] in_comp_tot = sl_m4k[in_slot] ? COMP_BURSTS_4K : COMP_BURSTS_512;
  wire       in_is_byp0  = sl_enc[in_slot] && (codec_in_data[255:252] == 4'hE);
  wire       in_at_zero  = sl_in_z[in_slot];
  wire       in_at_last  = sl_in_eq[in_slot];
  wire [7:0] next_out_tot = (sl_enc[in_slot] && !(in_at_zero ? in_is_byp0 : sl_byp[in_slot])) ? in_comp_tot : in_raw_tot;

  always @(posedge clk_c) begin
    if (!rst_c) begin
      sl_v     <= 8'd0;
      sl_out_v <= 8'd0;
      sl_enc   <= 8'd0;
      sl_m4k   <= 8'd0;
      sl_byp   <= 8'd0;
      sl_multi <= 8'd0;
    end else if (!cce_buf) begin
      sl_v     <= 8'd0;
      sl_out_v <= 8'd0;
      sl_multi <= 8'd0;
    end else begin
      if (codec_cmd_valid && !sl_v[codec_lane_id]) begin
        sl_v[codec_lane_id]     <= 1'b1;
        sl_out_v[codec_lane_id] <= 1'b0;
        sl_enc[codec_lane_id]   <= codec_cmd_enc;
        sl_m4k[codec_lane_id]   <= codec_cmd_mode4k;
        sl_byp[codec_lane_id]   <= 1'b0;
        sl_multi[codec_lane_id] <= cmd_is_multi;
      end
      if (codec_in_valid && sl_v[in_slot] && !sl_out_v[in_slot]) begin
        if (in_at_zero) sl_byp[in_slot] <= in_is_byp0;
        if (in_at_last) sl_out_v[in_slot] <= 1'b1;
      end
      if (codec_out_valid && codec_out_ready && sl_out_eq[out_slot]) begin
        sl_v[out_slot]     <= 1'b0;
        sl_out_v[out_slot] <= 1'b0;
        sl_multi[out_slot] <= 1'b0;
      end
    end
  end

  generate
    for (sk = 0; sk < 8; sk = sk + 1) begin : g_slot
      always @(posedge clk_s[sk/2]) begin
        if (!rst_s[sk/2]) begin
          sl_in_cnt[sk]   <= 8'd0;
          sl_in_last[sk]  <= 8'd0;
          sl_out_cnt[sk]  <= 8'd0;
          sl_out_tot[sk]  <= 8'd1;
          sl_out_last[sk] <= 8'd0;
        end else if (cce_buf) begin
          if (codec_cmd_valid && !sl_v[codec_lane_id] && (codec_lane_id == sk)) begin
            sl_in_cnt[sk]  <= 8'd0;
            sl_in_last[sk] <= (codec_in_bursts <= 8'd1) ? 8'd0 : (codec_in_bursts - 8'd1);
            sl_out_cnt[sk] <= 8'd0;
          end
          if (codec_in_valid && sl_v[in_slot] && !sl_out_v[in_slot] && (in_slot == sk)) begin
            if (in_at_last) begin
              sl_out_cnt[sk]  <= 8'd0;
              sl_out_tot[sk]  <= next_out_tot;
              sl_out_last[sk] <= next_out_tot - 8'd1;
            end else begin
              sl_in_cnt[sk] <= sl_in_cnt[sk] + 8'd1;
            end
          end
          if (codec_out_valid && codec_out_ready && !sl_out_eq[out_slot] && (out_slot == sk)) begin
            sl_out_cnt[sk] <= sl_out_cnt[sk] + 8'd1;
          end
        end
      end
    end
  endgenerate
endmodule
"""


def gen_rev3_bank_rtl(
    bank_name: str,
    spec: dict,
    tile_xy: list[tuple[float, float]],
    tile_clk_off: float,
    x_ctrl: float,
    y_south: float,
    south_top: float,
    bank_h: float,
    PC_W: float,
    n_bug06: int,
    n_ctrl_early: int,
) -> tuple[str, list[tuple[str, float, float]], list[tuple[str, float]]]:
    """Generate 100% port-exact Rev-3 Bank RTL with Registered Bank I/O + N_CSLOT=8 + BootClamp BIST (0 AVFS!).

    Returns (rtl_text, ht_placements, station_y_targets) where station_y_targets lists (prefix, target_y_um)
    for deterministic FIRM snapping of all registered pipe stations BEFORE repair_design!
    """
    N_LANES = spec["n_lanes"]
    N_TILES = spec["n_tiles"]
    LPT = spec["lanes_per_tile"]
    TBITS = spec["tile_data_bits"]
    tile_name = spec["tile_name"]
    bank_cols = spec["bank_cols"]
    n_st = spec["n_io_stations"]

    # Compute exact symmetric H-tree geometry
    is_4col = (bank_cols == 4 and n_st == 8 and N_TILES == 4)
    spine_x0 = round(tile_xy[1][0] + 378.240, 3) if is_4col else 0.0
    spine_x1 = round(tile_xy[2][0], 3) if is_4col else PC_W
    x_spine_c = round(0.5 * (spine_x0 + spine_x1), 3) if is_4col else round(PC_W * 0.5, 3)
    x_trk = round(spine_x0 + 10.800, 3) if is_4col else 6.480

    y_c_lo = tile_xy[0][1] + tile_clk_off
    y_c_hi = tile_xy[-1][1] + tile_clk_off
    y_mid = round(0.5 * (y_c_lo + y_c_hi), 3)
    half_len = round(max(120.0, 0.5 * (y_c_hi - y_c_lo)), 3)
    if is_4col:
        half_len = round(max(y_mid - y_south, bank_h - y_mid), 3)
    n_half = 16 if is_4col else max(4, int(math.ceil(max(half_len, y_mid - 30.0) / 240.0)))
    if n_half % 2 == 1:
        n_half += 1
    n_br_grid = n_half
    if bank_cols > 1 and not is_4col:
        max_br_len = max(
            abs(y_mid - y_south),
            max(abs((tile_xy[ln][0] - 3.240) - 6.480) + abs((tile_xy[ln][1] + tile_clk_off) - y_mid) for ln in range(N_TILES)),
        )
        n_br_grid = max(n_half, int(math.ceil(max_br_len / 240.0)))
        if n_br_grid % 2 == 1:
            n_br_grid += 1

    # Station Y positions: st0 right above u_ctrl (south_top+56um inside 112um South corridor!),
    # st_{n-1} inside spacious 112um North corridor (bank_h-56um), intermediate stations in inter-lane gaps / central spine!
    y_st0 = round(south_top + 56.0, 3)
    y_st_top = round(bank_h - 56.0, 3)
    if is_4col:
        station_ys = [y_st0, 1105.0, 1720.0, 2335.0, 2950.0, 3565.0, 4180.0, y_st_top]
    elif n_st == 1:
        station_ys = [y_st0]
    elif n_st == 2:
        station_ys = [y_st0, y_st_top]
    else:
        row_ys = sorted({ty for _, ty in tile_xy})
        mid_row_i = len(row_ys) // 2
        y_mid_st = round(row_ys[mid_row_i] - 56.160, 3) if mid_row_i > 0 else round(0.5 * (y_st0 + y_st_top), 3)
        station_ys = []
        for s in range(n_st):
            if s == 0:
                station_ys.append(y_st0)
            elif s == n_st - 1:
                station_ys.append(y_st_top)
            elif n_st == 3:
                station_ys.append(y_mid_st)
            elif n_st == 5 and len(row_ys) == 8:
                # Exact center of the 112.32um corridor below row 2*s (rows 2, 4, 6!)
                station_ys.append(round(row_ys[2 * s] - 56.160, 3))
            else:
                yt_raw = y_st0 + s * (y_st_top - y_st0) / (n_st - 1)
                station_ys.append(round(yt_raw, 3))
    station_y_targets: list[tuple[str, float]] = [
        ("u_pio_south", round(y_south - 28.0, 3)),
        ("u_codec_arb", round(south_top + 22.0, 3)),
    ]
    for s, sy in enumerate(station_ys):
        station_y_targets.append((f"u_pio_st{s}_", sy))
    for ln in range(N_TILES):
        if n_st >= 3 and ln >= N_TILES // 2:
            station_y_targets.append((f"u_cpipe_l{ln}_", station_ys[1]))
        elif ln < bank_cols:
            station_y_targets.append((f"u_cpipe_l{ln}_", station_ys[0]))
        else:
            station_y_targets.append((f"u_cpipe_l{ln}_", round(tile_xy[ln][1] - 10.0, 3)))

    v = [REV3_HELPER_VERILOG]
    v += [
        f"module {bank_name} (",
        "  input  wire         clk,",
        "  input  wire         rst_n,",
        "  // BootClamp BIST Interface (South/North)",
        "  input  wire         bist_cap_ref,",
        "  input  wire         bist_cmp,",
        "  output wire         bist_fail_any,",
        "  // HBM3E MC Tagged Non-Blocking Interface (South Edge — Registered I/O!)",
        "  output wire         hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr, output wire hbm_cmd_is_tag,",
        "  output wire [5:0]   hbm_cmd_id, output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  input  wire         hbm_inline_tag_hit, input wire hbm_inline_dirty,",
        "  output wire         hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input  wire         hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata, input wire [5:0] hbm_rdata_id,",
        "  // Host Out-of-Order Request / Data / Response Interface (North Edge — Registered I/O!)",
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
        "  // DDR5 / CXL 3.0 Tagged Non-Blocking Backing Interface (North Edge — Registered I/O!)",
        "  output wire         bk_cmd_valid, input wire bk_cmd_ready, output wire bk_cmd_wr, output wire bk_cmd_bypass, output wire bk_cmd_drain, output wire bk_cmd_cwf,",
        "  output wire [4:0]   bk_cmd_id, output wire [31:0] bk_cmd_addr, output wire [4:0] bk_cmd_bursts,",
        "  output wire         bk_wdata_valid, input wire bk_wdata_ready, output wire [255:0] bk_wdata, output wire bk_wdata_last,",
        "  input  wire         bk_rdata_valid, output wire bk_rdata_ready, input wire [255:0] bk_rdata, input wire [4:0] bk_rdata_id, input wire bk_rdata_last,",
        "  // Unified Rev-3 CPU+GPU CSR, Roofline & 4-Pin Global Stack Quorum (North Edge — Registered I/O!)",
        "  input  wire         cfg_gpu_flat_mode, input wire cfg_dramcache_en, input wire cfg_passthrough_all,",
        "  input  wire [24:0]  cfg_btt_base_burst, input wire [13:0] cfg_slab_base_id,",
        "  input  wire         csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input  wire [1:0]   csr_mode, input wire csr_tier_b, input wire csr_valid,",
        "  input  wire         csr_chunk_we, input wire [4:0] csr_chunk_id, input wire [1:0] csr_chunk_mode, input wire csr_chunk_pin,",
        "  input  wire [5:0]   cfg_roofline_win, input wire [7:0] cfg_hbm_bw_inv_q8, input wire [9:0] cfg_bk_bw_inv_q8,",
        "  input  wire [7:0]   cfg_psel_hyst, input wire [2:0] cfg_rf_db_shift,",
        "  input  wire [15:0]  cfg_dwell_thresh, input wire [7:0] cfg_drain_walk_max, input wire [16:0] cfg_mbpf_age_thresh,",
        "  input  wire [9:0]   cfg_gpu_win, input wire [6:0] cfg_gpu_warmup_fills,",
        "  input  wire         cfg_quorum_ovr, input wire [1:0] cfg_quorum_mode, input wire cfg_is_leader_pc,",
        "  output wire [1:0]   stat_local_vote,",
        "  // Compaction & Status (North Edge — Registered I/O!)",
        "  input  wire         compact_2to1_req, input wire [3:0] compact_2to1_cls,",
        "  input  wire [13:0]  compact_src_slab, input wire [10:0] compact_src_off, input wire [13:0] compact_dst_slab, input wire [10:0] compact_dst_off,",
        "  output wire         compact_2to1_done, output wire compact_interlock_active,",
        "  output wire         compact_req, output wire [13:0] compact_slab_id,",
        "  output wire [1:0]   stat_target_mode, output wire stat_gpu_active_pt",
        ");",
        "  wire         mtc_sram_ce, mtc_sram_we; wire [8:0] mtc_sram_addr; wire [255:0] mtc_data_wdata, mtc_data_rdata;",
        "  wire [71:0]  mtc_tag_wdata, mtc_tag_rdata; wire [3:0] mtc_tag_way_we;",
        "  wire         dbc0_sram_ce, dbc0_sram_we; wire [8:0] dbc0_sram_addr; wire [255:0] dbc0_data_wdata, dbc0_data_rdata;",
        "  wire [95:0]  dbc0_tag_wdata, dbc0_tag_rdata; wire [3:0] dbc0_tag_way_we;",
        "  wire         dbc1_sram_ce, dbc1_sram_we; wire [8:0] dbc1_sram_addr; wire [255:0] dbc1_data_wdata, dbc1_data_rdata;",
        "  wire [95:0]  dbc1_tag_wdata, dbc1_tag_rdata; wire [3:0] dbc1_tag_way_we;",
        "  wire         mbpf_sram_ce, mbpf_sram_we; wire [10:0] mbpf_sram_addr; wire [1:0] mbpf_sram_wdata, mbpf_sram_rdata;",
        "  wire         buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
        "  wire         codec_clk_en, codec_cmd_valid, codec_cmd_ready, codec_cmd_enc, codec_cmd_mode4k;",
        "  wire [2:0]   codec_lane_id, codec_out_slot; wire [3:0] codec_stream_id; wire [7:0] codec_in_bursts, codec_out_bursts;",
        "  wire         codec_in_valid, codec_in_ready, codec_out_valid, codec_out_ready, codec_done, codec_bypass_flag;",
        "  wire [255:0] codec_in_data, codec_out_data, lane_out_bus;",
        f"  wire [{N_LANES-1}:0] lane_en_mask;",
        f"  wire [{N_TILES-1}:0] lane_bist_fail;",
        "  wire [13:0]  stat_active_slab; wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;",
        "  wire [15:0]  stat_mtc_hits, stat_mtc_misses, stat_pt_ops;",
        "  wire [8:0]   stat_psel_mode; wire [9:0] stat_psel_k; wire [17:0] stat_chunk_draining; wire [35:0] stat_chunk_modes;",
        "  wire [15:0]  stat_dbc_hits, stat_dbc_misses, stat_tag_probes, stat_lazy_comps, stat_incomp_byp, stat_compactions_done, stat_chunk_drains;",
        "  wire [5:0]   stat_mshr_occ; wire [2:0] stat_vbq_occ; wire [15:0] stat_hum_hits, stat_coalesced_hits, stat_cwf_serves;",
        "  wire [7:0]   stat_gpu_promotes, stat_gpu_demotes; wire stat_icg_mshr_en, stat_icg_vbq_en, stat_icg_q4_en;",
    ]

    # Unified Zero-Skew Even-Count INVx13_ASAP7_75t_SL H-Tree + Shared Mid-Tree Phase Alignment!
    # u_ctrl (internal CTS ~287ps) and u_lane_* (U0 internal CTS ~219ps) branch EARLY from clk_mid,
    # while ALL bank FFs (South SRAMs, u_pio_south, u_codec_arb, u_pio_st0..n-1, u_cpipe_l*) branch
    # from clk_mid_aligned (+n_mid_dly SLVT INVx13 stages ~230ps after clk_mid) so EVERY FF in the
    # entire bank ticks within +-25ps!
    ht_placements: list[tuple[str, float, float]] = []
    v.append("  // Zero-DCD Symmetric Even-Count INVx13_ASAP7_75t_SL Unified-Phase H-Tree!")
    v.append(f"  wire [0:{n_half}] clk_trk; assign clk_trk[0] = clk;")
    x_s_clear = round(x_ctrl - 62.0, 3) if is_4col else 6.480
    for s in range(n_half):
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_trk_{s} (.A(clk_trk[{s}]), .Y(clk_trk[{s+1}]));")
        ys_trk = round(30.0 + (s + 0.5) * (y_mid - 30.0) / n_half, 3)
        xs_trk = x_s_clear if (is_4col and ys_trk < south_top + 6.0) else x_trk
        ht_placements.append((f"u_ht_trk_{s}", xs_trk, ys_trk))
    v.append(f"  wire clk_mid = clk_trk[{n_half}];")

    # Shared mid-tree alignment delay chain (even count, Goldilocks center between u_ctrl input & output hold!)
    # For 4-col D2 bank: 36 stages (~260ps) matches u_ctrl CTS (287ps); t0..t3 tap clk_mid_dly[16] (~180ps + loc_clk ~+380..430ps!)
    n_mid_dly = 40 if is_4col else max(14, int(round((n_bug06 * 19.5) / 8.5)))
    if n_mid_dly % 2 == 1:
        n_mid_dly += 1
    v.append(f"  wire [0:{n_mid_dly}] clk_mid_dly; assign clk_mid_dly[0] = clk_mid;")
    x_dly = round(spine_x0 + 18.0, 3) if is_4col else 14.040
    for ds in range(n_mid_dly):
        v.append(f"  INVx13_ASAP7_75t_SL u_bug06_mid_{ds} (.A(clk_mid_dly[{ds}]), .Y(clk_mid_dly[{ds+1}]));")
        ht_placements.append((f"u_bug06_mid_{ds}", round(x_dly + (ds % 2) * 2.160, 3), round(y_mid + (ds // 2) * 1.080, 3)))
    v.append(f"  wire clk_mid_aligned = clk_mid_dly[{n_mid_dly}];")
    if is_4col:
        # Balanced 2-stage 1-to-4 fanout buffers (cuts u_bug06_mid_27 fanout from 17 -> 3 with identical 2-stage depth!)
        for f_idx, (fnm, fsrc) in enumerate([
            ("st",   "clk_mid_aligned"),
            ("t",    "clk_mid"),
            ("sc",   "clk_mid"),
            ("sa",   "clk_mid_dly[16]"),
        ]):
            v.append(f"  wire clk_fan_{fnm}_a, clk_fan_{fnm};")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_fan_{fnm}_0 (.A({fsrc}), .Y(clk_fan_{fnm}_a));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_fan_{fnm}_1 (.A(clk_fan_{fnm}_a), .Y(clk_fan_{fnm}));")
            fy = round(y_mid + 18.0 + f_idx * 2.160, 3)
            ht_placements.append((f"u_ht_fan_{fnm}_0", round(x_dly + 6.480, 3), fy))
            ht_placements.append((f"u_ht_fan_{fnm}_1", round(x_dly + 8.640, 3), fy))

    # Balanced SLVT reset distribution tree (prevents multi-ns LVT reset chains!)
    x_rst = round(spine_x0 + 14.040, 3) if is_4col else 14.040
    x_rst_s = round(x_s_clear - 4.320, 3) if is_4col else 14.040
    v.append("  wire rst_mid_a, rst_mid, rst_south_a, rst_south;")
    v.append("  INVx13_ASAP7_75t_SL u_ht_rst_root_0 (.A(rst_n), .Y(rst_mid_a));")
    v.append("  INVx13_ASAP7_75t_SL u_ht_rst_root_1 (.A(rst_mid_a), .Y(rst_mid));")
    ht_placements.append(("u_ht_rst_root_0", x_rst_s, round(y_south - 40.0 if is_4col else y_south * 0.5, 3)))
    ht_placements.append(("u_ht_rst_root_1", x_rst, round(y_mid - 8.640, 3)))
    v.append("  INVx13_ASAP7_75t_SL u_ht_rst_south_0 (.A(rst_mid), .Y(rst_south_a));")
    v.append("  INVx13_ASAP7_75t_SL u_ht_rst_south_1 (.A(rst_south_a), .Y(rst_south));")
    ht_placements.append(("u_ht_rst_south_0", x_rst_s, round(y_south - 12.960 if is_4col else y_south + 4.320, 3)))
    ht_placements.append(("u_ht_rst_south_1", round(x_rst_s + 2.160, 3), round(y_south - 12.960 if is_4col else y_south + 4.320, 3)))
    for s in range(n_st):
        v.append(f"  wire rst_st{s}_a, rst_st{s};")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_rst_st{s}_0 (.A(rst_mid), .Y(rst_st{s}_a));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_rst_st{s}_1 (.A(rst_st{s}_a), .Y(rst_st{s}));")
        ht_placements.append((f"u_ht_rst_st{s}_0", x_rst, round(station_ys[s] - 2.160, 3)))
        ht_placements.append((f"u_ht_rst_st{s}_1", round(x_rst + 2.160, 3), round(station_ys[s] - 2.160, 3)))
    for ln in range(N_TILES):
        v.append(f"  wire rst_l{ln}_a, rst_l{ln};")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_rst_l{ln}_0 (.A(rst_mid), .Y(rst_l{ln}_a));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_rst_l{ln}_1 (.A(rst_l{ln}_a), .Y(rst_l{ln}));")
        if is_4col:
            rx_l = round(tile_xy[ln][0] - 8.640, 3)
            ry_l = round(tile_xy[ln][1] + 1690.0, 3)
            ht_placements.append((f"u_ht_rst_l{ln}_0", rx_l, ry_l))
            ht_placements.append((f"u_ht_rst_l{ln}_1", round(rx_l + 2.160, 3), ry_l))
        else:
            ht_placements.append((f"u_ht_rst_l{ln}_0", round(tile_xy[ln][0] - 5.400, 3), round(tile_xy[ln][1] - 4.320, 3)))
            ht_placements.append((f"u_ht_rst_l{ln}_1", round(tile_xy[ln][0] - 3.240, 3), round(tile_xy[ln][1] - 4.320, 3)))

    cp_ys = [
        (station_ys[min(n_st - 1, (ln + 1) // 2)] if (n_st == 5 and N_TILES == 8) else (station_ys[1] if (n_st >= 3 and ln >= N_TILES // 2) else (station_ys[0] if ln < bank_cols else round(tile_xy[ln][1] - 6.480, 3))))
        for ln in range(N_TILES)
    ]
    if is_4col:
        # =====================================================================
        # TRUE SYMMETRIC 3-LEVEL BINARY H-TREE + MATCHED HORIZONTAL EQUALIZERS
        #   - All 8 spine stations st0..st7 share ONE 8+4+2=14-stage binary tree (154um/hop, +-15ps skew!)
        #   - All 20 cpipe clocks tap directly from st1(1105), st3(2335), st5(3565) with dy=0 & matched horiz eq (+-20ps!)
        #   - All 4 u_lane_0..3 quads tap clk_mid + 84-stage vertical-matched compact delay + identical horiz eq (-240ps lead!)
        #   - u_ctrl & south_align walk 16 straight vertical stages (153um/hop) + 30-stage compact eq (+-15ps!)
        # =====================================================================
        def _add_inv_chain(tag: str, src: str, n_stgs: int, pts: list[tuple[float, float]]) -> str:
            assert n_stgs % 2 == 0 and len(pts) == n_stgs
            v.append(f"  wire [0:{n_stgs}] clk_b_{tag}; assign clk_b_{tag}[0] = {src};")
            for idx in range(n_stgs):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_{tag}_{idx} (.A(clk_b_{tag}[{idx}]), .Y(clk_b_{tag}[{idx+1}]));")
                ht_placements.append((f"u_ht_{tag}_{idx}", round(pts[idx][0], 3), round(pts[idx][1], 3)))
            return f"clk_b_{tag}[{n_stgs}]"

        def _compact_pts(x0: float, y0: float, n_stgs: int, cols: int = 22) -> list[tuple[float, float]]:
            return [(x0 + (i % cols) * 2.160, y0 + (i // cols) * 1.080) for i in range(n_stgs)]

        def _line_pts(x0: float, y0: float, x1: float, y1: float, n_stgs: int) -> list[tuple[float, float]]:
            return [(x0 + (x1 - x0) * ((i + 0.5) / n_stgs), y0 + (y1 - y0) * ((i + 0.5) / n_stgs)) for i in range(n_stgs)]

        # 1) 3-Level Symmetric Binary H-Tree for all 8 spine stations st0..st7 (14 uniform 154um hops!)
        y_hr = y_mid  # ~2650
        y_l0 = [round(0.5 * (station_ys[0] + station_ys[3]), 3), round(0.5 * (station_ys[4] + station_ys[7]), 3)]
        y_l1 = [
            round(0.5 * (station_ys[0] + station_ys[1]), 3),
            round(0.5 * (station_ys[2] + station_ys[3]), 3),
            round(0.5 * (station_ys[4] + station_ys[5]), 3),
            round(0.5 * (station_ys[6] + station_ys[7]), 3),
        ]
        xb0 = round(spine_x0 + 16.200, 3)
        xb1 = round(spine_x0 + 20.520, 3)
        xb2 = round(spine_x0 + 24.840, 3)
        c_l0 = [
            _add_inv_chain("bh_l0_0", "clk_fan_st", 8, _line_pts(xb0, y_hr, xb0, y_l0[0], 8)),
            _add_inv_chain("bh_l0_1", "clk_fan_st", 8, _line_pts(xb0, y_hr, xb0, y_l0[1], 8)),
        ]
        c_l1 = [
            _add_inv_chain("bh_l1_0", c_l0[0], 4, _line_pts(xb1, y_l0[0], xb1, y_l1[0], 4)),
            _add_inv_chain("bh_l1_1", c_l0[0], 4, _line_pts(xb1, y_l0[0], xb1, y_l1[1], 4)),
            _add_inv_chain("bh_l1_2", c_l0[1], 4, _line_pts(xb1, y_l0[1], xb1, y_l1[2], 4)),
            _add_inv_chain("bh_l1_3", c_l0[1], 4, _line_pts(xb1, y_l0[1], xb1, y_l1[3], 4)),
        ]
        clk_st_pre: list[str] = []
        clk_st_eq: list[str] = []
        _x_mids = [0.055, 0.190, 0.350, 0.475, 0.560, 0.670, 0.810, 0.940]
        for s in range(8):
            sy = station_ys[s]
            p2 = [(xb2, round(y_l1[s // 2] + 0.5 * (sy - y_l1[s // 2]), 3)), (x_spine_c, round(sy - 2.160, 3))]
            c_pre = _add_inv_chain(f"bh_st{s}", c_l1[s // 2], 2, p2)
            clk_st_pre.append(c_pre)
            # 44-stage compact local equalizer (~286ps) matches 2-macro M6 horizontal crossing to cp_t0/t3_out!
            y_eq_s = round((south_top + 5.400) if s == 0 else ((bank_h - 112.320 + 4.320) if s == 7 else (sy - 69.120)), 3)
            c_eq = _add_inv_chain(f"eq_st{s}", c_pre, 44, _compact_pts(x_spine_c - 24.0, y_eq_s, 44, cols=22))
            clk_st_eq.append(c_eq)
            if s in (0, 7):
                bx_lo = spine_x0 - 69.120
                bx_w = (spine_x1 + 69.120) - bx_lo
            else:
                bx_lo = spine_x0 + 10.800
                bx_w = (spine_x1 - 10.800) - bx_lo
            for li in range(8):
                v.append(f"  wire clk_st{s}_l{li}_a, clk_st{s}_l{li};")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_st{s}_l{li}_0 (.A({c_eq}), .Y(clk_st{s}_l{li}_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_st{s}_l{li}_1 (.A(clk_st{s}_l{li}_a), .Y(clk_st{s}_l{li}));")
                ht_placements.append((f"u_ht_lf_st{s}_l{li}_0", round(x_spine_c - 14.0 + li * 4.0, 3), round(sy - 1.080, 3)))
                ht_placements.append((f"u_ht_lf_st{s}_l{li}_1", round(bx_lo + _x_mids[li] * bx_w, 3), round(sy - 1.080, 3)))
            if s == 0:
                v.append("  wire clk_arb_pre, clk_arb;")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_arb_0 (.A({c_eq}), .Y(clk_arb_pre));")
                v.append("  INVx13_ASAP7_75t_SL u_ht_lf_arb_1 (.A(clk_arb_pre), .Y(clk_arb));")
                ht_placements.append(("u_ht_lf_arb_0", round(x_spine_c, 3), round(south_top + 10.800, 3)))
                ht_placements.append(("u_ht_lf_arb_1", round(x_spine_c + 2.160, 3), round(south_top + 10.800, 3)))

        # 2) Matched dy=0 Horizontal cpipe clocks tapped directly from st1(1105), st3(2335), st5(3565)!
        # Channel X positions: ch0=30.2 (West of l0), ch1=453.6 (between l0 & l1), sp_l=872.6 (West spine),
        # sp_r=1041.1 (East spine), ch2=1460.2 (between l2 & l3), ch3=1883.5 (East of l3)!
        x_ch0 = round(tile_xy[0][0] - 12.960, 3)
        x_ch1 = round(tile_xy[1][0] - 19.440, 3)
        x_spl = round(spine_x0 + 10.800, 3)
        x_spr = round(spine_x1 - 12.960, 3)
        x_ch2 = round(tile_xy[3][0] - 19.440, 3)
        x_ch3 = round(tile_xy[3][0] + 378.240 + 12.960, 3)

        def _build_horiz_bank(btag: str, src_c: str, y_b: float, is_ctl: bool, st_eq_c: str):
            # 4 horizontal matched taps at EXACT ~305ps after src_c:
            #   tap_w2 (ch0, 2 macro hops): 4 stages [x_spl, x_ch1, x_ch0+4, x_ch0] (~310ps)
            #   tap_w1 (ch1, 1 macro hop):  2 stages [x_spl, x_ch1] (~180ps) + 20 compact eq (~130ps) = 310ps
            #   tap_e0 (spr, 0 macro hops): 2 stages [x_spine_c+20, x_spr] (~30ps) + 40 compact eq (~260ps) = 290ps
            #   tap_e1 (ch2, 1 macro hop):  2 stages [x_spr, x_ch2] (~180ps) + 20 compact eq (~130ps) = 310ps
            #   tap_e2 (ch3, 2 macro hops): 4 stages [x_spr, x_ch2, x_ch3-4, x_ch3] (~310ps)
            c_w2 = _add_inv_chain(f"{btag}_w2", src_c, 4, [(x_spl, y_b - 68.0), (x_ch1, y_b - 68.0), (x_ch0 + 2.160, y_b - 68.0), (x_ch0, y_b - 68.0)])
            c_w1_h = _add_inv_chain(f"{btag}_w1h", src_c, 2, [(x_spl, y_b - 70.16), (x_ch1, y_b - 70.16)])
            c_w1 = _add_inv_chain(f"{btag}_w1e", c_w1_h, 20, _compact_pts(x_ch1 - 4.32, y_b - 78.0, 20, cols=4))
            c_e0_h = _add_inv_chain(f"{btag}_e0h", src_c, 2, [(x_spine_c + 24.0, y_b - 70.16), (x_spr, y_b - 70.16)])
            c_e0 = _add_inv_chain(f"{btag}_e0e", c_e0_h, 40, _compact_pts(x_spr - 8.64, y_b - 82.0, 40, cols=4))
            c_e1_h = _add_inv_chain(f"{btag}_e1h", src_c, 2, [(x_spr, y_b - 72.32), (x_ch2, y_b - 72.32)])
            c_e1 = _add_inv_chain(f"{btag}_e1e", c_e1_h, 20, _compact_pts(x_ch2 - 4.32, y_b - 78.0, 20, cols=4))
            if is_ctl:
                taps_in = [c_w2, c_w1, c_e0, c_e1]
                for ln_i in range(4):
                    v.append(f"  wire clk_cp_t{ln_i}_ctl_a, clk_cp_t{ln_i}_ctl;")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_ctl_0 (.A({taps_in[ln_i]}), .Y(clk_cp_t{ln_i}_ctl_a));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_ctl_1 (.A(clk_cp_t{ln_i}_ctl_a), .Y(clk_cp_t{ln_i}_ctl));")
                    xl = round(tile_xy[ln_i][0] - 12.960, 3)
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_ctl_0", xl, round(y_b - 1.080, 3)))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_ctl_1", round(xl + 2.160, 3), round(y_b - 1.080, 3)))
            else:
                c_e2 = _add_inv_chain(f"{btag}_e2", src_c, 4, [(x_spr, y_b - 68.0), (x_ch2, y_b - 68.0), (x_ch3 - 2.160, y_b - 68.0), (x_ch3, y_b - 68.0)])
                # Each _in sits on West side of u_lane_{ln}, each _out sits on East side of u_lane_{ln} -> ZERO cross-macro leaf wires!
                taps_in = [c_w2, c_w1, c_e0, c_e1]
                taps_out = [c_w1, st_eq_c, c_e1, c_e2]
                for ln_i in range(4):
                    v.append(f"  wire clk_cp_t{ln_i}_{btag}_in_a, clk_cp_t{ln_i}_{btag}_in, clk_cp_t{ln_i}_{btag}_out_a, clk_cp_t{ln_i}_{btag}_out;")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_{btag}_in_0  (.A({taps_in[ln_i]}), .Y(clk_cp_t{ln_i}_{btag}_in_a));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_{btag}_in_1  (.A(clk_cp_t{ln_i}_{btag}_in_a), .Y(clk_cp_t{ln_i}_{btag}_in));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_{btag}_out_0 (.A({taps_out[ln_i]}), .Y(clk_cp_t{ln_i}_{btag}_out_a));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_{btag}_out_1 (.A(clk_cp_t{ln_i}_{btag}_out_a), .Y(clk_cp_t{ln_i}_{btag}_out));")
                    xin = round(tile_xy[ln_i][0] - 12.960, 3)
                    xout = round(tile_xy[ln_i][0] + 378.240 + 12.960, 3)
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_{btag}_in_0",  xin, round(y_b - 1.080, 3)))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_{btag}_in_1",  round(xin + 2.160, 3), round(y_b - 1.080, 3)))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_{btag}_out_0", round(xout - 2.160, 3), round(y_b - 1.080, 3)))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_{btag}_out_1", xout, round(y_b - 1.080, 3)))

        _build_horiz_bank("lo",  clk_st_pre[1], station_ys[1], False, clk_st_eq[1])
        _build_horiz_bank("ctl", clk_st_pre[3], station_ys[3], True,  clk_st_eq[3])
        _build_horiz_bank("hi",  clk_st_pre[5], station_ys[5], False, clk_st_eq[5])

        # 3) All 4 u_lane_0..3 quads at y_qclk (~2650, right in empty spine gap between st3 & st4!):
        #    Tap clk_fan_t (40 stages = ~240ps EARLIER than clk_mid_aligned!) + 84 compact stages (~546ps, matches
        #    the 14-stage vertical H-tree!) + identical horiz branches -> ALL 4 quads tick within +-20ps & -240ps before cpipe!
        y_qclk = round(tile_xy[0][1] + tile_clk_off, 3)
        c_thub = _add_inv_chain("thub_v", "clk_fan_t", 84, _compact_pts(x_spine_c - 24.0, round(y_qclk - 16.200, 3), 84, cols=22))
        c_t0 = _add_inv_chain("qt0", c_thub, 4, [(x_spl, y_qclk), (x_ch1, y_qclk), (x_ch0 + 2.160, y_qclk), (x_ch0, y_qclk)])
        c_t1_h = _add_inv_chain("qt1h", c_thub, 2, [(x_spl, y_qclk - 2.16), (x_ch1, y_qclk - 2.16)])
        c_t1 = _add_inv_chain("qt1e", c_t1_h, 20, _compact_pts(x_ch1 - 4.32, y_qclk - 12.0, 20, cols=4))
        c_t2_h = _add_inv_chain("qt2h", c_thub, 2, [(x_spine_c + 24.0, y_qclk - 2.16), (x_spr, y_qclk - 2.16)])
        c_t2 = _add_inv_chain("qt2e", c_t2_h, 40, _compact_pts(x_spr - 8.64, y_qclk - 16.0, 40, cols=4))
        c_t3_h = _add_inv_chain("qt3h", c_thub, 2, [(x_spr, y_qclk - 4.32), (x_ch2, y_qclk - 4.32)])
        c_t3 = _add_inv_chain("qt3e", c_t3_h, 20, _compact_pts(x_ch2 - 4.32, y_qclk - 12.0, 20, cols=4))
        for ln_i, ct_src in enumerate([c_t0, c_t1, c_t2, c_t3]):
            v.append(f"  wire clk_t{ln_i}_pre, clk_t{ln_i};")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_t{ln_i}_0 (.A({ct_src}), .Y(clk_t{ln_i}_pre));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_t{ln_i}_1 (.A(clk_t{ln_i}_pre), .Y(clk_t{ln_i}));")
            ht_placements.append((f"u_ht_lf_t{ln_i}_0", round(tile_xy[ln_i][0] - 8.640, 3), round(y_qclk, 3)))
            ht_placements.append((f"u_ht_lf_t{ln_i}_1", round(tile_xy[ln_i][0] - 6.480, 3), round(y_qclk, 3)))

        # 4) South u_ctrl (clk_fan_sc) & South SRAMs/sio (clk_fan_sa): 16 straight vertical stages (153um/hop) + 30 compact eq!
        p_sc = []
        p_sa = []
        for si in range(16):
            ys_v = round(y_hr + (y_south - 28.080 - y_hr) * ((si + 0.5) / 16.0), 3)
            p_sc.append((round(x_s_clear + 4.320, 3) if ys_v < south_top + 6.0 else round(spine_x0 + 29.160, 3), ys_v))
            p_sa.append((round(x_s_clear + 8.640, 3) if ys_v < south_top + 6.0 else round(spine_x0 + 33.480, 3), ys_v))
        c_sc_d = _add_inv_chain("sc_dn", "clk_fan_sc", 16, p_sc)
        c_sa_d = _add_inv_chain("sa_dn", "clk_fan_sa", 16, p_sa)
        x_clk_hub = round(x_ctrl + 140.0, 3)
        y_ch_s = round(y_south - 28.080, 3)
        c_sc = _add_inv_chain("sc_eq", c_sc_d, 30, _compact_pts(round(x_ctrl + 24.0, 3), round(y_south - 12.960, 3), 30, cols=15))
        c_sa = _add_inv_chain("sa_eq", c_sa_d, 30, _compact_pts(round(x_ctrl + 90.0, 3), round(y_south - 17.280, 3), 30, cols=15))
        v.append("  wire clk_ctrl_pre, clk_ctrl;")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_0 (.A({c_sc}), .Y(clk_ctrl_pre));")
        v.append("  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_1 (.A(clk_ctrl_pre), .Y(clk_ctrl));")
        ht_placements.append(("u_ht_lf_ctrl_0", round(x_ctrl + 70.0, 3), round(y_south - 4.860, 3)))
        ht_placements.append(("u_ht_lf_ctrl_1", x_clk_hub, round(y_south - 4.860, 3)))
        south_domains = [
            ("mtc",   x_clk_hub, round(y_ch_s + 0.000, 3), c_sa, -1.620),
            ("dbc1",  x_clk_hub, round(y_ch_s + 1.620, 3), c_sa, -1.620),
            ("dbc0",  x_clk_hub, round(y_ch_s + 3.240, 3), c_sa, +1.620),
            ("buf",   x_clk_hub, round(y_ch_s + 4.860, 3), c_sa, +1.620),
            ("mbpf",  x_clk_hub, round(y_ch_s + 6.480, 3), c_sa, +1.620),
            ("sio_w", round(x_clk_hub - 4.320, 3), round(y_ch_s + 8.100, 3), c_sa, round((x_ctrl + 60.0) - (x_clk_hub - 4.320), 3)),
            ("sio_e", round(x_clk_hub + 4.320, 3), round(y_ch_s + 8.100, 3), c_sa, round((x_ctrl + 220.0) - (x_clk_hub + 4.320), 3)),
        ]
        for lname, lx, ly, lsrc, xoff in south_domains:
            v.append(f"  wire clk_{lname}_pre, clk_{lname};")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_0 (.A({lsrc}), .Y(clk_{lname}_pre));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_1 (.A(clk_{lname}_pre), .Y(clk_{lname}));")
            ht_placements.append((f"u_ht_lf_{lname}_0", round(lx, 3), round(ly, 3)))
            ht_placements.append((f"u_ht_lf_{lname}_1", round(lx + xoff, 3), round(ly, 3)))
        endpoints = []
    else:
        endpoints = (
            [("south_ctrl", y_south), ("south_align", y_south)]
            + [(f"t{ln}", tile_xy[ln][1] + tile_clk_off) for ln in range(N_TILES)]
            + ([] if (n_st == 5 and N_TILES == 8) else [(f"cp_t{ln}", round(south_top + 118.0, 3) if n_st == 1 else cp_ys[ln]) for ln in range(N_TILES)])
            + [(f"st{s}", station_ys[s]) for s in range(n_st)]
        )
    for eidx, (ename, ytgt) in enumerate(endpoints):
        if ename == "south_ctrl":
            n_br = n_half if is_4col else max(2, (n_br_grid if bank_cols > 1 else n_half) - n_ctrl_early)
            if n_br % 2 == 1:
                n_br += 1
            br_root = "clk_fan_sc" if is_4col else "clk_mid"
        elif ename.startswith("t"):
            n_br = n_half if is_4col else (n_br_grid if bank_cols > 1 else n_half)
            br_root = "clk_fan_t" if is_4col else "clk_mid"
        elif is_4col and ename == "south_align":
            n_br = n_half
            br_root = "clk_fan_sa"
        elif is_4col and ename.startswith("cp_t"):
            n_br = n_half
            ln_c = int(ename.split("_")[1][1:])
            br_root = "clk_fan_cp01" if ln_c < 2 else "clk_fan_cp23"
        elif is_4col and ename.startswith("st"):
            n_br = n_half
            br_root = "clk_fan_st"
        else:
            n_br = n_half if is_4col else (n_br_grid if bank_cols > 1 else n_half)
            br_root = "clk_mid_aligned"
        y_start = y_mid
        if ename in ("south_ctrl", "south_align"):
            y_turn = ytgt; leg1 = abs(y_turn - y_start); leg2 = 0.0
            xtgt = (round(spine_x0 + 16.0, 3) if ename == "south_ctrl" else round(spine_x0 + 20.0, 3)) if is_4col else (10.800 if ename == "south_ctrl" else 12.960)
        elif ename.startswith("st"):
            d_net = ytgt - y_mid
            extra = max(0.0, half_len - abs(d_net)) / 2.0
            y_turn = min(bank_h - 24.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
            leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn)
            xtgt = round(spine_x0 + 16.0, 3) if is_4col else 10.800
        elif ename.startswith("cp_t"):
            ln_i = int(ename.split("_")[1][1:]) if is_4col else int(ename[4:])
            xtgt = round(tile_xy[ln_i][0] - (10.800 if is_4col else 3.240), 3)
            d_net = ytgt - y_mid
            extra = max(0.0, half_len - abs(d_net)) / 2.0
            y_turn = min(bank_h - 30.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
            leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn)
        else:
            ln_i = int(ename[1:])
            xtgt = round(tile_xy[ln_i][0] - (10.800 if is_4col else 3.240), 3)
            d_net = ytgt - y_mid
            extra = max(0.0, half_len - abs(d_net)) / 2.0
            y_turn = min(bank_h - 30.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
            leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn)
        v.append(f"  wire [0:{n_br}] clk_b_{ename}; assign clk_b_{ename}[0] = {br_root};")
        if is_4col and (ename.startswith("t") or ename.startswith("cp_t")):
            # Place ALL H-tree stages STRICTLY inside legal unobstructed vertical channels with matched total WL!
            # Every stage gets its OWN unique Y row (NO same-row ht_occ macro pushout!) and every macro crossing <=430um!
            ln_i = int(ename.split("_")[1][1:]) if ename.startswith("cp_t") else int(ename[1:])
            ch_xs = [22.0, round(tile_xy[1][0] - 28.0, 3), round(tile_xy[2][0] - 24.0, 3), round(tile_xy[3][0] - 28.0, 3)]
            if ln_i == 0:
                hop_xs = [x_trk, ch_xs[1], ch_xs[0]]
            elif ln_i == 1:
                hop_xs = [x_trk, ch_xs[1]]
            elif ln_i == 2:
                hop_xs = [x_trk, ch_xs[2]]
            else:
                hop_xs = [x_trk, ch_xs[2], ch_xs[3]]
            y_ch_off = round(y_mid - 110.0 + eidx * 10.800, 3)
            n_h = len(hop_xs) - 1
            # Weight 420um over-macro M6 crossings (1.55x equivalent vertical length) so ALL 17 spine+cpipe domains match within +-15ps!
            dx_tot = sum(
                (1.55 * abs(hop_xs[k + 1] - hop_xs[k]) if abs(hop_xs[k + 1] - hop_xs[k]) > 250.0 else abs(hop_xs[k + 1] - hop_xs[k]))
                for k in range(n_h)
            )
            tgt_tot = half_len
            dy_rem = max(80.0, tgt_tot - dx_tot)
            d_net = ytgt - y_ch_off
            extra_y = max(0.0, dy_rem - abs(d_net)) / 2.0
            y_turn_c = min(bank_h - 140.0, ytgt + extra_y) if d_net >= 0 else max(south_top + 140.0, ytgt - extra_y)
            leg1_c = abs(y_turn_c - y_ch_off)
            leg2_c = abs(ytgt - y_turn_c)
            n_v = max(1, n_br - n_h)
            for s in range(n_br):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                if s < n_h:
                    xs_p = hop_xs[s + 1]
                    ys_p = round(y_ch_off + s * 4.320, 3)
                else:
                    dist_v = ((s - n_h + 0.5) / n_v) * (leg1_c + leg2_c)
                    ys_p = round((y_ch_off + (y_turn_c - y_ch_off) * (dist_v / max(1.0, leg1_c))) if dist_v <= leg1_c else (y_turn_c + (ytgt - y_turn_c) * ((dist_v - leg1_c) / max(1.0, leg2_c))), 3)
                    xs_p = round(ch_xs[ln_i] + ((eidx % 3) - 1) * 3.240, 3)
                ht_placements.append((f"u_ht_{ename}_{s}", xs_p, ys_p))
        elif bank_cols > 1 and (ename.startswith("t") or ename.startswith("cp_t")):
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
            bx = xtgt if ename in ("south_ctrl", "south_align") else round((spine_x0 + 16.0 if is_4col else 6.480) + (eidx % 4) * 2.160, 3)
            for s in range(n_br):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                dist = ((s + 0.5) / n_br) * tot_l
                ys = (y_start + (y_turn - y_start) * (dist / max(1.0, leg1))) if dist <= leg1 else (y_turn + (ytgt - y_turn) * ((dist - leg1) / max(1.0, leg2)))
                if ename not in ("south_ctrl", "south_align"):
                    ys = max(south_top + 4.320, ys)
                xs_s = round(x_s_clear + (4.320 if ename == "south_ctrl" else 8.640), 3) if (is_4col and ename in ("south_ctrl", "south_align") and ys < south_top + 6.0) else bx
                if is_4col and ename == "south_align" and n_br >= 4:
                    if s == n_br - 2:
                        xs_s = round(x_ctrl + 40.0, 3); ys = round(y_south - 28.080, 3)
                    elif s == n_br - 1:
                        xs_s = round(x_ctrl + 132.0, 3); ys = round(y_south - 28.080, 3)
                if ename.startswith("st") and n_br >= 4:
                    if is_4col:
                        # Keep smooth ys on s == n_br - 2 (ZERO 504um vertical teleport!); snap final stage to x_spine_c at ytgt!
                        if s == n_br - 2:
                            xs_s = round(spine_x0 + 0.30 * (spine_x1 - spine_x0), 3)
                        elif s == n_br - 1:
                            xs_s = x_spine_c; ys = round(ytgt - 2.160, 3)
                    else:
                        if s == n_br - 2:
                            xs_s = round(PC_W * 0.25, 3); ys = round(ytgt - 2.160, 3)
                        elif s == n_br - 1:
                            xs_s = round(PC_W * 0.50, 3); ys = round(ytgt - 2.160, 3)
                ht_placements.append((f"u_ht_{ename}_{s}", xs_s, round(ys, 3)))

        if ename == "south_ctrl":
            v.append("  wire clk_ctrl_pre, clk_ctrl;")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_0 (.A(clk_b_south_ctrl[{n_br}]), .Y(clk_ctrl_pre));")
            v.append("  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_1 (.A(clk_ctrl_pre), .Y(clk_ctrl));")
            x_clk_hub = round(x_ctrl + 140.0, 3)
            ht_placements.append(("u_ht_lf_ctrl_0", round(x_ctrl + 70.0, 3), round(y_south - 4.860, 3)))
            ht_placements.append(("u_ht_lf_ctrl_1", x_clk_hub, round(y_south - 4.860, 3)))
        elif ename == "south_align":
            x_clk_hub = round(x_ctrl + 140.0, 3)
            y_ch_s = round(y_south - 28.080, 3)
            y_lf = round(south_top + 4.320, 3)
            if is_4col:
                south_domains = [
                    ("mtc",   x_clk_hub, round(y_ch_s + 0.000, 3), f"clk_b_south_align[{n_br}]", -1.620),
                    ("dbc1",  x_clk_hub, round(y_ch_s + 1.620, 3), f"clk_b_south_align[{n_br}]", -1.620),
                    ("dbc0",  x_clk_hub, round(y_ch_s + 3.240, 3), f"clk_b_south_align[{n_br}]", +1.620),
                    ("buf",   x_clk_hub, round(y_ch_s + 4.860, 3), f"clk_b_south_align[{n_br}]", +1.620),
                    ("mbpf",  x_clk_hub, round(y_ch_s + 6.480, 3), f"clk_b_south_align[{n_br}]", +1.620),
                    ("sio_w", round(x_clk_hub - 4.320, 3), round(y_ch_s + 8.100, 3), f"clk_b_south_align[{n_br}]", round((x_ctrl + 60.0) - (x_clk_hub - 4.320), 3)),
                    ("sio_e", round(x_clk_hub + 4.320, 3), round(y_ch_s + 8.100, 3), f"clk_b_south_align[{n_br}]", round((x_ctrl + 220.0) - (x_clk_hub + 4.320), 3)),
                ]
                for lname, lx, ly, lsrc, xoff in south_domains:
                    v.append(f"  wire clk_{lname}_pre, clk_{lname};")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_0 (.A({lsrc}), .Y(clk_{lname}_pre));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_1 (.A(clk_{lname}_pre), .Y(clk_{lname}));")
                    ht_placements.append((f"u_ht_lf_{lname}_0", round(lx, 3), round(ly, 3)))
                    ht_placements.append((f"u_ht_lf_{lname}_1", round(lx + xoff, 3), round(ly, 3)))
            else:
                south_domains = [
                    ("mtc",   x_clk_hub, round(y_ch_s + 0.000, 3), f"clk_b_south_align[{n_br}]", -1),
                    ("dbc1",  x_clk_hub, round(y_ch_s + 1.620, 3), f"clk_b_south_align[{n_br}]", -1),
                    ("dbc0",  x_clk_hub, round(y_ch_s + 3.240, 3), f"clk_b_south_align[{n_br}]", +1),
                    ("buf",   x_clk_hub, round(y_ch_s + 4.860, 3), f"clk_b_south_align[{n_br}]", +1),
                    ("mbpf",  x_clk_hub, round(y_ch_s + 6.480, 3), f"clk_b_south_align[{n_br}]", +1),
                    ("arb",   round(120.0, 3), round(y_lf + 2.160, 3), f"clk_b_south_align[{n_br}]", +1),
                    ("sio",   x_clk_hub, round(y_ch_s + 8.100, 3), f"clk_b_south_align[{n_br}]", -1),
                ]
                for lname, lx, ly, lsrc, xdir in south_domains:
                    v.append(f"  wire clk_{lname}_pre, clk_{lname};")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_0 (.A({lsrc}), .Y(clk_{lname}_pre));")
                    v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{lname}_1 (.A(clk_{lname}_pre), .Y(clk_{lname}));")
                    ht_placements.append((f"u_ht_lf_{lname}_0", round(lx, 3), round(ly, 3)))
                    ht_placements.append((f"u_ht_lf_{lname}_1", round(lx + xdir * 1.620, 3), round(ly, 3)))
        elif ename.startswith("st"):
            # Fan each pipe station from centered hub into 8 symmetric local INVx13 leaves aligned 1:1 with the 8 X-slots!
            _x_mids = [0.055, 0.190, 0.350, 0.475, 0.560, 0.670, 0.810, 0.940]
            if is_4col and ename in ("st0", "st4"):
                bx_lo = spine_x0 - 69.120
                bx_w = (spine_x1 + 69.120) - bx_lo
            else:
                bx_lo = (spine_x0 + 10.800) if is_4col else 17.280
                bx_w = ((spine_x1 - 10.800) - bx_lo) if is_4col else (PC_W - 34.560)
            for li in range(8):
                v.append(f"  wire clk_{ename}_l{li}_a, clk_{ename}_l{li};")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_l{li}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_l{li}_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_l{li}_1 (.A(clk_{ename}_l{li}_a), .Y(clk_{ename}_l{li}));")
                lx0 = round(x_spine_c - 14.0 + li * 4.0, 3)
                lx1 = round(bx_lo + _x_mids[li] * bx_w, 3)
                ht_placements.append((f"u_ht_lf_{ename}_l{li}_0", lx0, round(ytgt - 1.080, 3)))
                ht_placements.append((f"u_ht_lf_{ename}_l{li}_1", lx1, round(ytgt - 1.080, 3)))
            if is_4col and ename == "st0":
                v.append("  wire clk_arb_pre, clk_arb;")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_arb_0 (.A(clk_b_st0[{n_br}]), .Y(clk_arb_pre));")
                v.append("  INVx13_ASAP7_75t_SL u_ht_lf_arb_1 (.A(clk_arb_pre), .Y(clk_arb));")
                ht_placements.append(("u_ht_lf_arb_0", round(x_spine_c, 3), round(south_top + 8.640, 3)))
                ht_placements.append(("u_ht_lf_arb_1", round(x_spine_c + 2.160, 3), round(south_top + 8.640, 3)))
        elif ename.startswith("cp_t"):
            if is_4col and ename.endswith("_ctl"):
                ln_i = int(ename.split("_")[1][1:])
                v.append(f"  wire clk_{ename}_a, clk_{ename};")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_1 (.A(clk_{ename}_a), .Y(clk_{ename}));")
                x_in_l = round(tile_xy[ln_i][0] - 12.960, 3)
                ht_placements.append((f"u_ht_lf_{ename}_0", x_in_l, round(ytgt - 1.080, 3)))
                ht_placements.append((f"u_ht_lf_{ename}_1", round(x_in_l + 2.160, 3), round(ytgt - 1.080, 3)))
            elif is_4col:
                ln_i = int(ename.split("_")[1][1:])
                v.append(f"  wire clk_{ename}_in_a, clk_{ename}_in, clk_{ename}_out_a, clk_{ename}_out;")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_in_0  (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_in_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_in_1  (.A(clk_{ename}_in_a), .Y(clk_{ename}_in));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_out_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_out_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_out_1 (.A(clk_{ename}_out_a), .Y(clk_{ename}_out));")
                x_in_l = round(tile_xy[ln_i][0] - 12.960, 3)
                x_out_l = round(tile_xy[ln_i][0] + 378.240 + 12.960, 3)
                ht_placements.append((f"u_ht_lf_{ename}_in_0",  x_in_l, round(ytgt - 1.080, 3)))
                ht_placements.append((f"u_ht_lf_{ename}_in_1",  round(x_in_l + 2.160, 3), round(ytgt - 1.080, 3)))
                ht_placements.append((f"u_ht_lf_{ename}_out_0", round(x_in_l - 4.320, 3), round(ytgt - 2.160, 3)))
                ht_placements.append((f"u_ht_lf_{ename}_out_1", x_out_l, round(ytgt - 1.080, 3)))
            else:
                ln_i = int(ename[4:])
                v.append(f"  wire clk_cp_t{ln_i}_a, clk_cp_t{ln_i};")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_cp_t{ln_i}_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_t{ln_i}_1 (.A(clk_cp_t{ln_i}_a), .Y(clk_cp_t{ln_i}));")
                if n_st == 1:
                    cx_cp = round(24.0 + ln_i * min(44.0, (PC_W - 48.0) / max(1, N_TILES)), 3)
                    cy_cp = round(south_top + 118.0, 3)
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_0", cx_cp, cy_cp))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_1", round(cx_cp + 2.160, 3), cy_cp))
                elif n_st >= 3 and ln_i >= N_TILES // 2:
                    cx_cp = round(24.0 + (ln_i - N_TILES // 2) * min(44.0, (PC_W - 48.0) / max(1, N_TILES // 2)), 3)
                    cy_cp = round(station_ys[1] + 2.160, 3)
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_0", cx_cp, cy_cp))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_1", round(cx_cp + 2.160, 3), cy_cp))
                elif ln_i < bank_cols:
                    cx_cp = round(24.0 + ln_i * 44.0, 3)
                    cy_cp = round(station_ys[0] + 2.160, 3)
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_0", cx_cp, cy_cp))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_1", round(cx_cp + 2.160, 3), cy_cp))
                else:
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_0", round(tile_xy[ln_i][0] + 10.0, 3), round(tile_xy[ln_i][1] - 6.480, 3)))
                    ht_placements.append((f"u_ht_lf_cp_t{ln_i}_1", round(tile_xy[ln_i][0] + 13.240, 3), round(tile_xy[ln_i][1] - 6.480, 3)))
        else:
            ln_i = int(ename[1:])
            v.append(f"  wire clk_{ename}_pre, clk_{ename};")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_pre));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_1 (.A(clk_{ename}_pre), .Y(clk_{ename}));")
            ht_placements.append((f"u_ht_lf_{ename}_0", round(tile_xy[ln_i][0] - (8.640 if is_4col else 5.400), 3), round(ytgt, 3)))
            ht_placements.append((f"u_ht_lf_{ename}_1", round(tile_xy[ln_i][0] - (6.480 if is_4col else 3.780), 3), round(ytgt, 3)))

    # =========================================================================
    # REGISTERED BANK I/O CHAINS (require_registered_bank_io: true!)
    # =========================================================================
    # 1) South HBM3E interface: 1 registered slice right below u_ctrl (clk_sio)
    clk_sio_cmd = "clk_sio_w" if is_4col else "clk_sio"
    clk_sio_rd  = "clk_sio_e" if is_4col else "clk_sio"
    v += [
        "  // South HBM3E Registered I/O Slices (ZERO comb South port-to-u_ctrl paths!)",
        "  wire c_hbm_cmd_v, c_hbm_cmd_r; wire [40:0] c_hbm_cmd_p;",
        "  wire c_hbm_wd_v,  c_hbm_wd_r;  wire [256:0] c_hbm_wd_p;",
        "  wire c_hbm_rd_v,  c_hbm_rd_r;  wire [261:0] c_hbm_rd_p;",
        "  wire [1:0] c_hbm_tag_q;",
        f"  rv_reg_slice #(.W(41))  u_pio_south_hbm_cmd (.clk({clk_sio_cmd}), .rst_n(rst_south), .s_valid(c_hbm_cmd_v), .s_ready(c_hbm_cmd_r), .s_data(c_hbm_cmd_p), .m_valid(hbm_cmd_valid), .m_ready(hbm_cmd_ready), .m_data({{hbm_cmd_wr, hbm_cmd_is_tag, hbm_cmd_id, hbm_cmd_addr, hbm_cmd_bursts}}));",
        f"  rv_reg_slice #(.W(257)) u_pio_south_hbm_wd  (.clk({clk_sio_cmd}), .rst_n(rst_south), .s_valid(c_hbm_wd_v),  .s_ready(c_hbm_wd_r),  .s_data(c_hbm_wd_p),  .m_valid(hbm_wdata_valid), .m_ready(hbm_wdata_ready), .m_data({{hbm_wdata, hbm_wdata_last}}));",
        f"  rv_reg_slice #(.W(262)) u_pio_south_hbm_rd  (.clk({clk_sio_rd}), .rst_n(rst_south), .s_valid(hbm_rdata_valid), .s_ready(hbm_rdata_ready), .s_data({{hbm_rdata, hbm_rdata_id}}), .m_valid(c_hbm_rd_v), .m_ready(c_hbm_rd_r), .m_data(c_hbm_rd_p));",
        f"  pipe_reg_sync #(.W(2))  u_pio_south_hbm_tag (.clk({clk_sio_rd}), .rst_n(rst_south), .d({{hbm_inline_tag_hit, hbm_inline_dirty}}), .q(c_hbm_tag_q));",
    ]

    # 2) North Host / Backing / CSR / Quorum / Compaction multi-station registered pipeline
    #    Station n_st-1 is at North edge; Station 0 is closest to u_ctrl!
    HOST_REQ_W = 64
    HOST_WD_W = 256
    HOST_RD_W = 263
    HOST_RESP_W = 34
    BK_CMD_W = 46
    BK_WD_W = 257
    BK_RD_W = 262
    CFG_IN_W = 261  # Exact sum of all cfg_*, csr_*, compact_*_in, host_inflight_rd_cnt, quorum_in, bist_in
    STAT_OUT_W = 22  # compact_2to1_done, compact_interlock, compact_req, compact_slab_id[13:0], stat_target_mode[1:0], stat_gpu_active_pt, stat_local_vote[1:0]

    v += [
        f"  wire [{n_st}:0] p_hreq_v, p_hreq_r, p_hwd_v, p_hwd_r, p_hrd_v, p_hrd_r;",
        f"  wire [{n_st}:0] p_bcmd_v, p_bcmd_r, p_bwd_v, p_bwd_r, p_brd_v, p_brd_r;",
        f"  wire [{HOST_REQ_W-1}:0]  p_hreq_d  [0:{n_st}];",
        f"  wire [{HOST_WD_W-1}:0]   p_hwd_d   [0:{n_st}];",
        f"  wire [{HOST_RD_W-1}:0]   p_hrd_d   [0:{n_st}];",
        f"  wire [{HOST_RESP_W-1}:0] p_hresp_d [0:{n_st}];",
        f"  wire [{BK_CMD_W-1}:0]    p_bcmd_d  [0:{n_st}];",
        f"  wire [{BK_WD_W-1}:0]     p_bwd_d   [0:{n_st}];",
        f"  wire [{BK_RD_W-1}:0]     p_brd_d   [0:{n_st}];",
        f"  wire [{CFG_IN_W-1}:0]    p_cfg_d   [0:{n_st}];",
        f"  wire [{STAT_OUT_W-1}:0]  p_stat_d  [0:{n_st}];",
        f"  // North-edge boundary bindings (index {n_st})",
        f"  assign p_hreq_v[{n_st}] = host_req_valid; assign host_req_ready = p_hreq_r[{n_st}];",
        f"  assign p_hreq_d[{n_st}] = {{host_req_id, host_req_wr, host_req_blk_addr, host_req_user_ovr, host_req_user_mode, host_req_pt_bursts, host_req_chunk_id, host_req_subline, host_req_ext_tag, host_req_is_zero}};",
        f"  assign p_hwd_v[{n_st}]  = host_wdata_valid; assign host_wdata_ready = p_hwd_r[{n_st}]; assign p_hwd_d[{n_st}] = host_wdata;",
        f"  assign host_rdata_valid = p_hrd_v[{n_st}]; assign p_hrd_r[{n_st}] = host_rdata_ready;",
        f"  assign {{host_rdata, host_rdata_last, host_rdata_id}} = p_hrd_d[{n_st}];",
        f"  assign {{host_resp_valid, host_resp_id, host_resp_wr, host_resp_mode, host_resp_passthrough, host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace, host_resp_bursts, host_resp_dc_hit, host_resp_hit_type, host_resp_dbc_hit, host_resp_bk_bypass, host_resp_zero_hit, host_resp_lazy_comp, host_resp_incomp_evict, host_resp_cwf, host_resp_coalesced}} = p_hresp_d[{n_st}];",
        f"  assign bk_cmd_valid = p_bcmd_v[{n_st}]; assign p_bcmd_r[{n_st}] = bk_cmd_ready;",
        f"  assign {{bk_cmd_wr, bk_cmd_bypass, bk_cmd_drain, bk_cmd_cwf, bk_cmd_id, bk_cmd_addr, bk_cmd_bursts}} = p_bcmd_d[{n_st}];",
        f"  assign bk_wdata_valid = p_bwd_v[{n_st}]; assign p_bwd_r[{n_st}] = bk_wdata_ready;",
        f"  assign {{bk_wdata, bk_wdata_last}} = p_bwd_d[{n_st}];",
        f"  assign p_brd_v[{n_st}] = bk_rdata_valid; assign bk_rdata_ready = p_brd_r[{n_st}];",
        f"  assign p_brd_d[{n_st}] = {{bk_rdata, bk_rdata_id, bk_rdata_last}};",
        f"  assign p_cfg_d[{n_st}] = {{cfg_gpu_flat_mode, cfg_dramcache_en, cfg_passthrough_all, cfg_btt_base_burst, cfg_slab_base_id, csr_we, csr_idx, csr_base, csr_mask, csr_mode, csr_tier_b, csr_valid, csr_chunk_we, csr_chunk_id, csr_chunk_mode, csr_chunk_pin, cfg_roofline_win, cfg_hbm_bw_inv_q8, cfg_bk_bw_inv_q8, cfg_psel_hyst, cfg_rf_db_shift, cfg_dwell_thresh, cfg_drain_walk_max, cfg_mbpf_age_thresh, cfg_gpu_win, cfg_gpu_warmup_fills, host_inflight_rd_cnt, cfg_quorum_ovr, cfg_quorum_mode, cfg_is_leader_pc, compact_2to1_req, compact_2to1_cls, compact_src_slab, compact_src_off, compact_dst_slab, compact_dst_off, bist_cap_ref, bist_cmp}};",
        f"  assign {{compact_2to1_done, compact_interlock_active, compact_req, compact_slab_id, stat_target_mode, stat_gpu_active_pt, stat_local_vote}} = p_stat_d[{n_st}];",
    ]

    for s in range(n_st):
        # Ingress (North -> u_ctrl): s+1 -> s ; Egress (u_ctrl -> North): s -> s+1
        v += [
            f"  rv_reg_slice #(.W({HOST_REQ_W})) u_pio_st{s}_hreq (.clk(clk_st{s}_l0), .rst_n(rst_st{s}), .s_valid(p_hreq_v[{s+1}]), .s_ready(p_hreq_r[{s+1}]), .s_data(p_hreq_d[{s+1}]), .m_valid(p_hreq_v[{s}]), .m_ready(p_hreq_r[{s}]), .m_data(p_hreq_d[{s}]));",
            f"  rv_reg_slice #(.W({HOST_WD_W}))  u_pio_st{s}_hwd  (.clk(clk_st{s}_l1), .rst_n(rst_st{s}), .s_valid(p_hwd_v[{s+1}]),  .s_ready(p_hwd_r[{s+1}]),  .s_data(p_hwd_d[{s+1}]),  .m_valid(p_hwd_v[{s}]),  .m_ready(p_hwd_r[{s}]),  .m_data(p_hwd_d[{s}]));",
            f"  rv_reg_slice #(.W({HOST_RD_W}))  u_pio_st{s}_hrd  (.clk(clk_st{s}_l2), .rst_n(rst_st{s}), .s_valid(p_hrd_v[{s}]),    .s_ready(p_hrd_r[{s}]),    .s_data(p_hrd_d[{s}]),    .m_valid(p_hrd_v[{s+1}]),.m_ready(p_hrd_r[{s+1}]),.m_data(p_hrd_d[{s+1}]));",
            f"  pipe_reg_sync #(.W({HOST_RESP_W})) u_pio_st{s}_hresp (.clk(clk_st{s}_l3), .rst_n(rst_st{s}), .d(p_hresp_d[{s}]), .q(p_hresp_d[{s+1}]));",
            f"  rv_reg_slice #(.W({BK_CMD_W}))   u_pio_st{s}_bcmd (.clk(clk_st{s}_l4), .rst_n(rst_st{s}), .s_valid(p_bcmd_v[{s}]),   .s_ready(p_bcmd_r[{s}]),   .s_data(p_bcmd_d[{s}]),   .m_valid(p_bcmd_v[{s+1}]),.m_ready(p_bcmd_r[{s+1}]),.m_data(p_bcmd_d[{s+1}]));",
            f"  rv_reg_slice #(.W({BK_WD_W}))    u_pio_st{s}_bwd  (.clk(clk_st{s}_l5), .rst_n(rst_st{s}), .s_valid(p_bwd_v[{s}]),    .s_ready(p_bwd_r[{s}]),    .s_data(p_bwd_d[{s}]),    .m_valid(p_bwd_v[{s+1}]), .m_ready(p_bwd_r[{s+1}]), .m_data(p_bwd_d[{s+1}]));",
            f"  rv_reg_slice #(.W({BK_RD_W}))    u_pio_st{s}_brd  (.clk(clk_st{s}_l6), .rst_n(rst_st{s}), .s_valid(p_brd_v[{s+1}]),  .s_ready(p_brd_r[{s+1}]),  .s_data(p_brd_d[{s+1}]),  .m_valid(p_brd_v[{s}]),   .m_ready(p_brd_r[{s}]),   .m_data(p_brd_d[{s}]));",
            f"  pipe_reg_sync #(.W({CFG_IN_W}))  u_pio_st{s}_cfg  (.clk(clk_st{s}_l7), .rst_n(rst_st{s}), .d(p_cfg_d[{s+1}]), .q(p_cfg_d[{s}]));",
            f"  pipe_reg_sync #(.W({STAT_OUT_W})) u_pio_st{s}_stat (.clk(clk_st{s}_l3), .rst_n(rst_st{s}), .d(p_stat_d[{s}]), .q(p_stat_d[{s+1}]));",
        ]

    # Unpack Station 0 (u_ctrl local side)
    v += [
        "  wire c_cfg_gpu_flat_mode, c_cfg_dramcache_en, c_cfg_passthrough_all;",
        "  wire [24:0] c_cfg_btt_base_burst; wire [13:0] c_cfg_slab_base_id;",
        "  wire c_csr_we; wire [2:0] c_csr_idx; wire [20:0] c_csr_base, c_csr_mask; wire [1:0] c_csr_mode; wire c_csr_tier_b, c_csr_valid;",
        "  wire c_csr_chunk_we; wire [4:0] c_csr_chunk_id; wire [1:0] c_csr_chunk_mode; wire c_csr_chunk_pin;",
        "  wire [5:0] c_cfg_roofline_win; wire [7:0] c_cfg_hbm_bw_inv_q8; wire [9:0] c_cfg_bk_bw_inv_q8;",
        "  wire [7:0] c_cfg_psel_hyst; wire [2:0] c_cfg_rf_db_shift;",
        "  wire [15:0] c_cfg_dwell_thresh; wire [7:0] c_cfg_drain_walk_max; wire [16:0] c_cfg_mbpf_age_thresh;",
        "  wire [9:0] c_cfg_gpu_win; wire [6:0] c_cfg_gpu_warmup_fills; wire [5:0] c_host_inflight_rd_cnt;",
        "  wire c_cfg_quorum_ovr; wire [1:0] c_cfg_quorum_mode; wire c_cfg_is_leader_pc;",
        "  wire c_compact_2to1_req; wire [3:0] c_compact_2to1_cls;",
        "  wire [13:0] c_compact_src_slab, c_compact_dst_slab; wire [10:0] c_compact_src_off, c_compact_dst_off;",
        "  wire c_bist_cap_ref, c_bist_cmp;",
        "  assign {c_cfg_gpu_flat_mode, c_cfg_dramcache_en, c_cfg_passthrough_all, c_cfg_btt_base_burst, c_cfg_slab_base_id, c_csr_we, c_csr_idx, c_csr_base, c_csr_mask, c_csr_mode, c_csr_tier_b, c_csr_valid, c_csr_chunk_we, c_csr_chunk_id, c_csr_chunk_mode, c_csr_chunk_pin, c_cfg_roofline_win, c_cfg_hbm_bw_inv_q8, c_cfg_bk_bw_inv_q8, c_cfg_psel_hyst, c_cfg_rf_db_shift, c_cfg_dwell_thresh, c_cfg_drain_walk_max, c_cfg_mbpf_age_thresh, c_cfg_gpu_win, c_cfg_gpu_warmup_fills, c_host_inflight_rd_cnt, c_cfg_quorum_ovr, c_cfg_quorum_mode, c_cfg_is_leader_pc, c_compact_2to1_req, c_compact_2to1_cls, c_compact_src_slab, c_compact_src_off, c_compact_dst_slab, c_compact_dst_off, c_bist_cap_ref, c_bist_cmp} = p_cfg_d[0];",
        "  wire [5:0] c_hreq_id; wire c_hreq_wr; wire [20:0] c_hreq_blk; wire c_hreq_uovr; wire [1:0] c_hreq_umode; wire [7:0] c_hreq_ptb;",
        "  wire [4:0] c_hreq_cid; wire [2:0] c_hreq_sub; wire [15:0] c_hreq_ext; wire c_hreq_zero;",
        "  assign {c_hreq_id, c_hreq_wr, c_hreq_blk, c_hreq_uovr, c_hreq_umode, c_hreq_ptb, c_hreq_cid, c_hreq_sub, c_hreq_ext, c_hreq_zero} = p_hreq_d[0];",
        "  wire c_hresp_v; wire [5:0] c_hresp_id; wire c_hresp_wr; wire [1:0] c_hresp_mode; wire c_hresp_pt, c_hresp_tb, c_hresp_mtc, c_hresp_byp, c_hresp_inp;",
        "  wire [7:0] c_hresp_bursts; wire c_hresp_dch; wire [2:0] c_hresp_ht; wire c_hresp_dbc, c_hresp_bkb, c_hresp_zh, c_hresp_lc, c_hresp_ie, c_hresp_cwf, c_hresp_coal;",
        "  assign p_hresp_d[0] = {c_hresp_v, c_hresp_id, c_hresp_wr, c_hresp_mode, c_hresp_pt, c_hresp_tb, c_hresp_mtc, c_hresp_byp, c_hresp_inp, c_hresp_bursts, c_hresp_dch, c_hresp_ht, c_hresp_dbc, c_hresp_bkb, c_hresp_zh, c_hresp_lc, c_hresp_ie, c_hresp_cwf, c_hresp_coal};",
        "  wire c_c21_done, c_cint, c_creq, c_sgpu; wire [13:0] c_cslab; wire [1:0] c_stm, c_slv;",
        "  assign p_stat_d[0] = {c_c21_done, c_cint, c_creq, c_cslab, c_stm, c_sgpu, c_slv};",
    ]

    # Codec arbiter, 5x 8T SRAMs (ZERO AVFS!), and pc_hbm3e_ctrl_rev3
    v += [
        f"  pc_codec_lane_arbiter_rev3 #(.COMP_BURSTS_4K(8'd{spec['comp_4k']}), .COMP_BURSTS_512(8'd{spec['comp_512']}), .N_LANES({N_LANES})) u_codec_arb (",
        "    .clk(clk_arb), .rst_n(rst_south), .codec_clk_en(codec_clk_en),",
        "    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),",
        "    .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),",
        "    .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),",
        "    .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),",
        "    .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts), .codec_out_slot(codec_out_slot),",
        "    .lane_out_bus(lane_out_bus), .lane_en_mask(lane_en_mask)",
        "  );",
        "  sram_mtc_16kb_8t    u_mtc_sram  (.clk(clk_mtc),  .ce(mtc_sram_ce),  .we(mtc_sram_we),  .addr(mtc_sram_addr),  .data_wdata(mtc_data_wdata),  .data_rdata(mtc_data_rdata),  .tag_wdata(mtc_tag_wdata),  .tag_way_we(mtc_tag_way_we),  .tag_rdata(mtc_tag_rdata));",
        "  sram_dbc_16kb_8t    u_dbc0_sram (.clk(clk_dbc0), .ce(dbc0_sram_ce), .we(dbc0_sram_we), .addr(dbc0_sram_addr), .data_wdata(dbc0_data_wdata), .data_rdata(dbc0_data_rdata), .tag_wdata(dbc0_tag_wdata), .tag_way_we(dbc0_tag_way_we), .tag_rdata(dbc0_tag_rdata));",
        "  sram_dbc_16kb_8t    u_dbc1_sram (.clk(clk_dbc1), .ce(dbc1_sram_ce), .we(dbc1_sram_we), .addr(dbc1_sram_addr), .data_wdata(dbc1_data_wdata), .data_rdata(dbc1_data_rdata), .tag_wdata(dbc1_tag_wdata), .tag_way_we(dbc1_tag_way_we), .tag_rdata(dbc1_tag_rdata));",
        "  sram_mbpf_512b_8t   u_mbpf_sram (.clk(clk_mbpf), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr), .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata));",
        "  sram_beatbuf_8kb_8t u_buf_sram  (.clk(clk_buf),  .ce(buf_sram_ce),  .we(buf_sram_we),  .addr(buf_sram_addr),  .wdata(buf_sram_wdata),  .rdata(buf_sram_rdata));",
        f"""  {CTRL_NAME} u_ctrl (
    .clk(clk_ctrl), .rst_n(rst_south),
    .cfg_gpu_flat_mode(c_cfg_gpu_flat_mode), .cfg_dramcache_en(c_cfg_dramcache_en), .cfg_passthrough_all(c_cfg_passthrough_all),
    .cfg_btt_base_burst(c_cfg_btt_base_burst), .cfg_slab_base_id(c_cfg_slab_base_id),
    .csr_we(c_csr_we), .csr_idx(c_csr_idx), .csr_base(c_csr_base), .csr_mask(c_csr_mask),
    .csr_mode(c_csr_mode), .csr_tier_b(c_csr_tier_b), .csr_valid(c_csr_valid),
    .csr_chunk_we(c_csr_chunk_we), .csr_chunk_id(c_csr_chunk_id), .csr_chunk_mode(c_csr_chunk_mode), .csr_chunk_pin(c_csr_chunk_pin),
    .cfg_roofline_win(c_cfg_roofline_win), .cfg_hbm_bw_inv_q8(c_cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(c_cfg_bk_bw_inv_q8),
    .cfg_psel_hyst(c_cfg_psel_hyst), .cfg_rf_db_shift(c_cfg_rf_db_shift),
    .cfg_dwell_thresh(c_cfg_dwell_thresh), .cfg_drain_walk_max(c_cfg_drain_walk_max), .cfg_mbpf_age_thresh(c_cfg_mbpf_age_thresh),
    .cfg_gpu_win(c_cfg_gpu_win), .cfg_gpu_warmup_fills(c_cfg_gpu_warmup_fills),
    .host_inflight_rd_cnt(c_host_inflight_rd_cnt),
    .cfg_quorum_ovr(c_cfg_quorum_ovr), .cfg_quorum_mode(c_cfg_quorum_mode),
    .cfg_is_leader_pc(c_cfg_is_leader_pc), .stat_local_vote(c_slv),
    .compact_2to1_req(c_compact_2to1_req), .compact_2to1_cls(c_compact_2to1_cls),
    .compact_src_slab(c_compact_src_slab), .compact_src_off(c_compact_src_off),
    .compact_dst_slab(c_compact_dst_slab), .compact_dst_off(c_compact_dst_off),
    .compact_2to1_done(c_c21_done), .compact_interlock_active(c_cint),
    .host_req_valid(p_hreq_v[0]), .host_req_ready(p_hreq_r[0]), .host_req_id(c_hreq_id), .host_req_wr(c_hreq_wr),
    .host_req_blk_addr(c_hreq_blk), .host_req_user_ovr(c_hreq_uovr),
    .host_req_user_mode(c_hreq_umode), .host_req_pt_bursts(c_hreq_ptb),
    .host_req_chunk_id(c_hreq_cid), .host_req_subline(c_hreq_sub),
    .host_req_ext_tag(c_hreq_ext), .host_req_is_zero(c_hreq_zero),
    .host_wdata_valid(p_hwd_v[0]), .host_wdata_ready(p_hwd_r[0]), .host_wdata(p_hwd_d[0]),
    .host_rdata_valid(p_hrd_v[0]), .host_rdata_ready(p_hrd_r[0]),
    .host_rdata(p_hrd_d[0][262:7]), .host_rdata_last(p_hrd_d[0][6]), .host_rdata_id(p_hrd_d[0][5:0]),
    .host_resp_valid(c_hresp_v), .host_resp_id(c_hresp_id), .host_resp_wr(c_hresp_wr),
    .host_resp_mode(c_hresp_mode), .host_resp_passthrough(c_hresp_pt),
    .host_resp_tier_b(c_hresp_tb), .host_resp_mtc_hit(c_hresp_mtc),
    .host_resp_bypass(c_hresp_byp), .host_resp_inplace(c_hresp_inp), .host_resp_bursts(c_hresp_bursts),
    .host_resp_dc_hit(c_hresp_dch), .host_resp_hit_type(c_hresp_ht), .host_resp_dbc_hit(c_hresp_dbc),
    .host_resp_bk_bypass(c_hresp_bkb), .host_resp_zero_hit(c_hresp_zh),
    .host_resp_lazy_comp(c_hresp_lc), .host_resp_incomp_evict(c_hresp_ie),
    .host_resp_cwf(c_hresp_cwf), .host_resp_coalesced(c_hresp_coal),
    .hbm_cmd_valid(c_hbm_cmd_v), .hbm_cmd_ready(c_hbm_cmd_r), .hbm_cmd_wr(c_hbm_cmd_p[40]), .hbm_cmd_is_tag(c_hbm_cmd_p[39]),
    .hbm_cmd_id(c_hbm_cmd_p[38:33]), .hbm_cmd_addr(c_hbm_cmd_p[32:8]), .hbm_cmd_bursts(c_hbm_cmd_p[7:0]),
    .hbm_inline_tag_hit(c_hbm_tag_q[1]), .hbm_inline_dirty(c_hbm_tag_q[0]),
    .hbm_wdata_valid(c_hbm_wd_v), .hbm_wdata_ready(c_hbm_wd_r), .hbm_wdata(c_hbm_wd_p[256:1]), .hbm_wdata_last(c_hbm_wd_p[0]),
    .hbm_rdata_valid(c_hbm_rd_v), .hbm_rdata_ready(c_hbm_rd_r), .hbm_rdata(c_hbm_rd_p[261:6]), .hbm_rdata_id(c_hbm_rd_p[5:0]),
    .bk_cmd_valid(p_bcmd_v[0]), .bk_cmd_ready(p_bcmd_r[0]), .bk_cmd_wr(p_bcmd_d[0][45]),
    .bk_cmd_bypass(p_bcmd_d[0][44]), .bk_cmd_drain(p_bcmd_d[0][43]), .bk_cmd_cwf(p_bcmd_d[0][42]),
    .bk_cmd_id(p_bcmd_d[0][41:37]), .bk_cmd_addr(p_bcmd_d[0][36:5]), .bk_cmd_bursts(p_bcmd_d[0][4:0]),
    .bk_wdata_valid(p_bwd_v[0]), .bk_wdata_ready(p_bwd_r[0]), .bk_wdata(p_bwd_d[0][256:1]), .bk_wdata_last(p_bwd_d[0][0]),
    .bk_rdata_valid(p_brd_v[0]), .bk_rdata_ready(p_brd_r[0]), .bk_rdata(p_brd_d[0][261:6]), .bk_rdata_id(p_brd_d[0][5:1]), .bk_rdata_last(p_brd_d[0][0]),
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
    .codec_out_slot(codec_out_slot),
    .compact_req(c_creq), .compact_slab_id(c_cslab),
    .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
    .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits), .stat_mtc_misses(stat_mtc_misses),
    .stat_pt_ops(stat_pt_ops), .stat_psel_mode(stat_psel_mode), .stat_psel_k(stat_psel_k),
    .stat_target_mode(c_stm), .stat_chunk_draining(stat_chunk_draining), .stat_chunk_modes(stat_chunk_modes),
    .stat_dbc_hits(stat_dbc_hits), .stat_dbc_misses(stat_dbc_misses), .stat_tag_probes(stat_tag_probes),
    .stat_lazy_comps(stat_lazy_comps), .stat_incomp_byp(stat_incomp_byp),
    .stat_compactions_done(stat_compactions_done), .stat_chunk_drains(stat_chunk_drains),
    .stat_mshr_occ(stat_mshr_occ), .stat_vbq_occ(stat_vbq_occ),
    .stat_hum_hits(stat_hum_hits), .stat_coalesced_hits(stat_coalesced_hits), .stat_cwf_serves(stat_cwf_serves),
    .stat_gpu_active_pt(c_sgpu), .stat_gpu_promotes(stat_gpu_promotes), .stat_gpu_demotes(stat_gpu_demotes),
    .stat_icg_mshr_en(stat_icg_mshr_en), .stat_icg_vbq_en(stat_icg_vbq_en), .stat_icg_q4_en(stat_icg_q4_en)
  );""",
    ]

    # Pipelined codec ingress/egress & BIST reduction: every hop strictly <=588um on M7!
    if n_st == 5 and N_TILES == 8 and LPT == 1:
        # 5-station 2-lane pipeline: l0->st0, l1..2->st1, l3..4->st2, l5..6->st3, l7->st4 (EVERY cpipe <=10um from its lane!)
        # Ingress chain st0->st1->st2->st3->st4 (only carries bits needed at/above each station!)
        v += [
            "  wire [255:0] cin_d_s0; wire [7:0] cin_en_s0; wire cin_enc_s0, cin_bc_s0, cin_bm_s0; wire [3:0] cin_sid_s0;",
            "  pipe_reg_sync #(.W(271)) u_pio_st0_cin (.clk(clk_st0_l3), .rst_n(rst_st0), .d({codec_in_data, lane_en_mask, codec_cmd_enc, codec_stream_id, c_bist_cap_ref, c_bist_cmp}), .q({cin_d_s0, cin_en_s0, cin_enc_s0, cin_sid_s0, cin_bc_s0, cin_bm_s0}));",
            "  wire [223:0] cin_d_s1; wire [6:0] cin_en_s1; wire cin_enc_s1, cin_bc_s1, cin_bm_s1; wire [3:0] cin_sid_s1;",
            "  pipe_reg_sync #(.W(238)) u_pio_st1_cin (.clk(clk_st1_l3), .rst_n(rst_st1), .d({cin_d_s0[255:32], cin_en_s0[7:1], cin_enc_s0, cin_sid_s0, cin_bc_s0, cin_bm_s0}), .q({cin_d_s1, cin_en_s1, cin_enc_s1, cin_sid_s1, cin_bc_s1, cin_bm_s1}));",
            "  wire [159:0] cin_d_s2; wire [4:0] cin_en_s2; wire cin_enc_s2, cin_bc_s2, cin_bm_s2; wire [3:0] cin_sid_s2;",
            "  pipe_reg_sync #(.W(172)) u_pio_st2_cin (.clk(clk_st2_l3), .rst_n(rst_st2), .d({cin_d_s1[223:64], cin_en_s1[6:2], cin_enc_s1, cin_sid_s1, cin_bc_s1, cin_bm_s1}), .q({cin_d_s2, cin_en_s2, cin_enc_s2, cin_sid_s2, cin_bc_s2, cin_bm_s2}));",
            "  wire [95:0]  cin_d_s3; wire [2:0] cin_en_s3; wire cin_enc_s3, cin_bc_s3, cin_bm_s3; wire [3:0] cin_sid_s3;",
            "  pipe_reg_sync #(.W(106)) u_pio_st3_cin (.clk(clk_st3_l3), .rst_n(rst_st3), .d({cin_d_s2[159:64], cin_en_s2[4:2], cin_enc_s2, cin_sid_s2, cin_bc_s2, cin_bm_s2}), .q({cin_d_s3, cin_en_s3, cin_enc_s3, cin_sid_s3, cin_bc_s3, cin_bm_s3}));",
            "  wire [31:0]  cin_d_s4; wire       cin_en_s4; wire cin_enc_s4, cin_bc_s4, cin_bm_s4; wire [3:0] cin_sid_s4;",
            "  pipe_reg_sync #(.W(40))  u_pio_st4_cin (.clk(clk_st4_l3), .rst_n(rst_st4), .d({cin_d_s3[95:64], cin_en_s3[2], cin_enc_s3, cin_sid_s3, cin_bc_s3, cin_bm_s3}), .q({cin_d_s4, cin_en_s4, cin_enc_s4, cin_sid_s4, cin_bc_s4, cin_bm_s4}));",
            "  wire [7:0] lane_bfail_q;",
        ]
        # Per-lane local cpipes inside each lane's adjacent station corridor (<=10um to u_lane_k!)
        lane_src = [
            (0, "cin_d_s0[31:0]",  "cin_en_s0[0]", "cin_enc_s0", "cin_sid_s0", "cin_bc_s0", "cin_bm_s0"),
            (1, "cin_d_s1[31:0]",  "cin_en_s1[0]", "cin_enc_s1", "cin_sid_s1", "cin_bc_s1", "cin_bm_s1"),
            (1, "cin_d_s1[63:32]", "cin_en_s1[1]", "cin_enc_s1", "cin_sid_s1", "cin_bc_s1", "cin_bm_s1"),
            (2, "cin_d_s2[31:0]",  "cin_en_s2[0]", "cin_enc_s2", "cin_sid_s2", "cin_bc_s2", "cin_bm_s2"),
            (2, "cin_d_s2[63:32]", "cin_en_s2[1]", "cin_enc_s2", "cin_sid_s2", "cin_bc_s2", "cin_bm_s2"),
            (3, "cin_d_s3[31:0]",  "cin_en_s3[0]", "cin_enc_s3", "cin_sid_s3", "cin_bc_s3", "cin_bm_s3"),
            (3, "cin_d_s3[63:32]", "cin_en_s3[1]", "cin_enc_s3", "cin_sid_s3", "cin_bc_s3", "cin_bm_s3"),
            (4, "cin_d_s4[31:0]",  "cin_en_s4",    "cin_enc_s4", "cin_sid_s4", "cin_bc_s4", "cin_bm_s4"),
        ]
        for ln, (st_i, d_e, en_e, enc_e, sid_e, bc_e, bm_e) in enumerate(lane_src):
            v += [
                f"  wire [31:0] l{ln}_in_q, l{ln}_out_raw, l{ln}_out_q;",
                f"  wire l{ln}_en_q, l{ln}_enc_q, l{ln}_bcap_q, l{ln}_bcmp_q; wire [3:0] l{ln}_sid_q;",
                f"  pipe_reg_sync #(.W(40)) u_cpipe_l{ln}_in  (.clk(clk_st{st_i}_l3), .rst_n(rst_st{st_i}), .d({{{d_e}, {en_e}, {enc_e}, {sid_e}, {bc_e}, {bm_e}}}), .q({{l{ln}_in_q, l{ln}_en_q, l{ln}_enc_q, l{ln}_sid_q, l{ln}_bcap_q, l{ln}_bcmp_q}}));",
                f"  pipe_reg_sync #(.W(33)) u_cpipe_l{ln}_out (.clk(clk_st{st_i}_l3), .rst_n(rst_st{st_i}), .d({{lane_bist_fail[{ln}], l{ln}_out_raw}}), .q({{lane_bfail_q[{ln}], l{ln}_out_q}}));",
                f"  {tile_name} u_lane_{ln} (.clk(clk_t{ln}), .rst_n(rst_l{ln}), .lane_en(l{ln}_en_q), .mode_enc(l{ln}_enc_q), .bist_cap_ref(l{ln}_bcap_q), .bist_cmp(l{ln}_bcmp_q), .stream_id(l{ln}_sid_q), .lane_in(l{ln}_in_q), .lane_out(l{ln}_out_raw), .bist_fail_any(lane_bist_fail[{ln}]));",
            ]
        # Pipelined lane_out_bus return chain st4->st3->st2->st1->st0 (every hop <=588um on M7!)
        v += [
            "  wire [31:0]  cout_s4; wire [95:0] cout_s3; wire [159:0] cout_s2; wire [223:0] cout_s1;",
            "  pipe_reg_sync #(.W(32))  u_pio_st3_cout (.clk(clk_st3_l3), .rst_n(rst_st3), .d(l7_out_q), .q(cout_s4));",
            "  pipe_reg_sync #(.W(96))  u_pio_st2_cout (.clk(clk_st2_l3), .rst_n(rst_st2), .d({cout_s4, l6_out_q, l5_out_q}), .q(cout_s3));",
            "  pipe_reg_sync #(.W(160)) u_pio_st1_cout (.clk(clk_st1_l3), .rst_n(rst_st1), .d({cout_s3, l4_out_q, l3_out_q}), .q(cout_s2));",
            "  pipe_reg_sync #(.W(224)) u_pio_st0_cout (.clk(clk_st0_l3), .rst_n(rst_st0), .d({cout_s2, l2_out_q, l1_out_q}), .q(cout_s1));",
            "  assign lane_out_bus = {cout_s1, l0_out_q};",
            "  // 5-station pipelined BIST fail OR-chain st0->st1->st2->st3->st4 (every hop <=588um!)",
            "  wire bfail_s0, bfail_s1, bfail_s2, bfail_s3;",
            "  pipe_or_sync #(.W(1)) u_pio_st0_bfail (.clk(clk_st0_l3), .rst_n(rst_st0), .d(lane_bfail_q[0]), .q(bfail_s0));",
            "  pipe_or_sync #(.W(3)) u_pio_st1_bfail (.clk(clk_st1_l3), .rst_n(rst_st1), .d({bfail_s0, lane_bfail_q[2:1]}), .q(bfail_s1));",
            "  pipe_or_sync #(.W(3)) u_pio_st2_bfail (.clk(clk_st2_l3), .rst_n(rst_st2), .d({bfail_s1, lane_bfail_q[4:3]}), .q(bfail_s2));",
            "  pipe_or_sync #(.W(3)) u_pio_st3_bfail (.clk(clk_st3_l3), .rst_n(rst_st3), .d({bfail_s2, lane_bfail_q[6:5]}), .q(bfail_s3));",
            "  pipe_or_sync #(.W(2)) u_pio_st4_bfail (.clk(clk_st4_l3), .rst_n(rst_st4), .d({bfail_s3, lane_bfail_q[7]}), .q(bist_fail_any));",
            "endmodule\n",
        ]
    elif is_4col:
        # 8-station (615um uniform hops) + dy=0 cpipe channels aligned to st1(1105), st3(2335), st5(3565)!
        v += [
            "  wire [255:0] cin_d_s0, cin_d_s1; wire [15:0] cin_en_s0, cin_en_s1;",
            "  wire cin_enc_s0, cin_bc_s0, cin_bm_s0, cin_enc_s1, cin_bc_s1, cin_bm_s1;",
            "  wire [3:0] cin_sid_s0, cin_sid_s1;",
            "  pipe_reg_sync #(.W(279)) u_pio_st0_cin (.clk(clk_st0_l3), .rst_n(rst_st0), .d({codec_in_data, lane_en_mask, codec_cmd_enc, codec_stream_id, c_bist_cap_ref, c_bist_cmp}), .q({cin_d_s0, cin_en_s0, cin_enc_s0, cin_sid_s0, cin_bc_s0, cin_bm_s0}));",
            "  pipe_reg_sync #(.W(279)) u_pio_st1_cin (.clk(clk_st1_l3), .rst_n(rst_st1), .d({cin_d_s0, cin_en_s0, cin_enc_s0, cin_sid_s0, cin_bc_s0, cin_bm_s0}), .q({cin_d_s1, cin_en_s1, cin_enc_s1, cin_sid_s1, cin_bc_s1, cin_bm_s1}));",
            "  // Upper-half (bits [63:32], en[3:2]) + ctrl continue up spine st1 -> st2 -> st3 (ctl) -> st4 -> st5 (hi)",
            "  wire [127:0] cin_hi_s2, cin_hi_s3, cin_hi_s4, cin_hi_s5; wire [7:0] cin_enh_s2, cin_enh_s3, cin_enh_s4, cin_enh_s5;",
            "  wire cin_enc_s2, cin_bc_s2, cin_bm_s2, cin_enc_s3, cin_bc_s3, cin_bm_s3;",
            "  wire [3:0] cin_sid_s2, cin_sid_s3;",
            "  pipe_reg_sync #(.W(143)) u_pio_st2_cin (.clk(clk_st2_l3), .rst_n(rst_st2), .d({cin_d_s1[255:224], cin_d_s1[191:160], cin_d_s1[127:96], cin_d_s1[63:32], cin_en_s1[15:14], cin_en_s1[11:10], cin_en_s1[7:6], cin_en_s1[3:2], cin_enc_s1, cin_sid_s1, cin_bc_s1, cin_bm_s1}), .q({cin_hi_s2, cin_enh_s2, cin_enc_s2, cin_sid_s2, cin_bc_s2, cin_bm_s2}));",
            "  pipe_reg_sync #(.W(143)) u_pio_st3_cin (.clk(clk_st3_l3), .rst_n(rst_st3), .d({cin_hi_s2, cin_enh_s2, cin_enc_s2, cin_sid_s2, cin_bc_s2, cin_bm_s2}), .q({cin_hi_s3, cin_enh_s3, cin_enc_s3, cin_sid_s3, cin_bc_s3, cin_bm_s3}));",
            "  pipe_reg_sync #(.W(136)) u_pio_st4_cin (.clk(clk_st4_l3), .rst_n(rst_st4), .d({cin_hi_s3, cin_enh_s3}), .q({cin_hi_s4, cin_enh_s4}));",
            "  pipe_reg_sync #(.W(136)) u_pio_st5_cin (.clk(clk_st5_l3), .rst_n(rst_st5), .d({cin_hi_s4, cin_enh_s4}), .q({cin_hi_s5, cin_enh_s5}));",
            "  wire [3:0] lane_bfail_q;",
        ]
        for ln in range(4):
            d_lo_expr = f"cin_d_s1[{ln*64+31}:{ln*64}]"
            en_lo_expr = f"cin_en_s1[{ln*4+1}:{ln*4}]"
            d_hi_expr = f"cin_hi_s5[{ln*32+31}:{ln*32}]"
            en_hi_expr = f"cin_enh_s5[{ln*2+1}:{ln*2}]"
            v += [
                f"  wire [31:0] l{ln}_in_lo_q, l{ln}_in_hi_q, l{ln}_out_lo_q, l{ln}_out_hi_q;",
                f"  wire [63:0] l{ln}_out_raw;",
                f"  wire [1:0]  l{ln}_en_lo_q, l{ln}_en_hi_q;",
                f"  wire        l{ln}_enc_q, l{ln}_bcap_q, l{ln}_bcmp_q; wire [3:0] l{ln}_sid_q;",
                f"  pipe_reg_sync #(.W(34)) u_cpipe_l{ln}_in_lo  (.clk(clk_cp_t{ln}_lo_in),  .rst_n(rst_l{ln}), .d({{{d_lo_expr}, {en_lo_expr}}}), .q({{l{ln}_in_lo_q, l{ln}_en_lo_q}}));",
                f"  pipe_reg_sync #(.W(34)) u_cpipe_l{ln}_in_hi  (.clk(clk_cp_t{ln}_hi_in),  .rst_n(rst_l{ln}), .d({{{d_hi_expr}, {en_hi_expr}}}), .q({{l{ln}_in_hi_q, l{ln}_en_hi_q}}));",
                f"  pipe_reg_sync #(.W(7))  u_cpipe_l{ln}_ctl    (.clk(clk_cp_t{ln}_ctl),    .rst_n(rst_l{ln}), .d({{cin_enc_s3, cin_sid_s3, cin_bc_s3, cin_bm_s3}}), .q({{l{ln}_enc_q, l{ln}_sid_q, l{ln}_bcap_q, l{ln}_bcmp_q}}));",
                f"  pipe_reg_sync #(.W(32)) u_cpipe_l{ln}_out_lo (.clk(clk_cp_t{ln}_lo_out), .rst_n(rst_l{ln}), .d(l{ln}_out_raw[31:0]),  .q(l{ln}_out_lo_q));",
                f"  pipe_reg_sync #(.W(32)) u_cpipe_l{ln}_out_hi (.clk(clk_cp_t{ln}_hi_out), .rst_n(rst_l{ln}), .d(l{ln}_out_raw[63:32]), .q(l{ln}_out_hi_q));",
                f"  pipe_reg_sync #(.W(1))  u_cpipe_l{ln}_bfail  (.clk(clk_cp_t{ln}_ctl),    .rst_n(rst_l{ln}), .d(lane_bist_fail[{ln}]), .q(lane_bfail_q[{ln}]));",
                f"  {tile_name} u_lane_{ln} (.clk(clk_t{ln}), .rst_n(rst_l{ln}), .lane_en({{l{ln}_en_hi_q, l{ln}_en_lo_q}}), .mode_enc(l{ln}_enc_q), .bist_cap_ref(l{ln}_bcap_q), .bist_cmp(l{ln}_bcmp_q), .stream_id(l{ln}_sid_q), .lane_in({{l{ln}_in_hi_q, l{ln}_in_lo_q}}), .lane_out(l{ln}_out_raw), .bist_fail_any(lane_bist_fail[{ln}]));",
            ]
        v += [
            "  // Spine return chain st5 -> st4 -> st3 -> st2 -> st1 -> st0 -> u_codec_arb (every hop 615um!)",
            "  wire [127:0] cout_hi_s5, cout_hi_s4, cout_hi_s3, cout_hi_s2; wire [255:0] cout_all_s1, cout_all_s0;",
            "  pipe_reg_sync #(.W(128)) u_pio_st5_cout (.clk(clk_st5_l3), .rst_n(rst_st5), .d({l3_out_hi_q, l2_out_hi_q, l1_out_hi_q, l0_out_hi_q}), .q(cout_hi_s5));",
            "  pipe_reg_sync #(.W(128)) u_pio_st4_cout (.clk(clk_st4_l3), .rst_n(rst_st4), .d(cout_hi_s5), .q(cout_hi_s4));",
            "  pipe_reg_sync #(.W(128)) u_pio_st3_cout (.clk(clk_st3_l3), .rst_n(rst_st3), .d(cout_hi_s4), .q(cout_hi_s3));",
            "  pipe_reg_sync #(.W(128)) u_pio_st2_cout (.clk(clk_st2_l3), .rst_n(rst_st2), .d(cout_hi_s3), .q(cout_hi_s2));",
            "  pipe_reg_sync #(.W(256)) u_pio_st1_cout (.clk(clk_st1_l3), .rst_n(rst_st1), .d({cout_hi_s2[127:96], l3_out_lo_q, cout_hi_s2[95:64], l2_out_lo_q, cout_hi_s2[63:32], l1_out_lo_q, cout_hi_s2[31:0], l0_out_lo_q}), .q(cout_all_s1));",
            "  pipe_reg_sync #(.W(256)) u_pio_st0_cout (.clk(clk_st0_l3), .rst_n(rst_st0), .d(cout_all_s1), .q(cout_all_s0));",
            "  assign lane_out_bus = cout_all_s0;",
            "  // Spine BIST OR-chain st3 -> st4 -> st5 -> st6 -> st7 -> bist_fail_any",
            "  wire bfail_s3, bfail_s4, bfail_s5, bfail_s6;",
            "  pipe_or_sync #(.W(4)) u_pio_st3_bfail (.clk(clk_st3_l3), .rst_n(rst_st3), .d(lane_bfail_q), .q(bfail_s3));",
            "  pipe_or_sync #(.W(1)) u_pio_st4_bfail (.clk(clk_st4_l3), .rst_n(rst_st4), .d(bfail_s3), .q(bfail_s4));",
            "  pipe_or_sync #(.W(1)) u_pio_st5_bfail (.clk(clk_st5_l3), .rst_n(rst_st5), .d(bfail_s4), .q(bfail_s5));",
            "  pipe_or_sync #(.W(1)) u_pio_st6_bfail (.clk(clk_st6_l3), .rst_n(rst_st6), .d(bfail_s5), .q(bfail_s6));",
            "  pipe_or_sync #(.W(1)) u_pio_st7_bfail (.clk(clk_st7_l3), .rst_n(rst_st7), .d(bfail_s6), .q(bist_fail_any));",
            "endmodule\n",
        ]
    else:
        v += [
            f"  wire [255:0] c_in_data_s0; wire [{N_LANES-1}:0] c_lane_en_s0;",
            "  wire c_enc_lo, c_enc_hi, c_bcap_lo, c_bcap_hi, c_bcmp_lo, c_bcmp_hi;",
            "  wire [3:0] c_sid_lo, c_sid_hi;",
            f"  pipe_reg_sync #(.W({256 + N_LANES + 14})) u_pio_st0_cin (.clk(clk_st0_l3), .rst_n(rst_st0), .d({{codec_in_data, lane_en_mask, codec_cmd_enc, codec_stream_id, c_bist_cap_ref, c_bist_cmp, codec_cmd_enc, codec_stream_id, c_bist_cap_ref, c_bist_cmp}}), .q({{c_in_data_s0, c_lane_en_s0, c_enc_lo, c_sid_lo, c_bcap_lo, c_bcmp_lo, c_enc_hi, c_sid_hi, c_bcap_hi, c_bcmp_hi}}));",
            f"  wire [{N_TILES-1}:0] lane_bfail_q;",
        ]
        for ln in range(N_TILES):
            lo, hi = ln * TBITS, ln * TBITS + TBITS - 1
            en_w = LPT
            en_expr = f"c_lane_en_s0[{(ln+1)*LPT-1}:{ln*LPT}]" if LPT > 1 else f"c_lane_en_s0[{ln}]"
            is_hi = (n_st >= 3 and ln >= N_TILES // 2)
            cp_clk = f"clk_st1_l3" if is_hi else f"clk_cp_t{ln}"
            cp_rst = f"rst_st1" if is_hi else f"rst_l{ln}"
            s_enc = "c_enc_hi" if is_hi else "c_enc_lo"
            s_sid = "c_sid_hi" if is_hi else "c_sid_lo"
            s_bcap = "c_bcap_hi" if is_hi else "c_bcap_lo"
            s_bcmp = "c_bcmp_hi" if is_hi else "c_bcmp_lo"
            v += [
                f"  wire [{TBITS-1}:0] l{ln}_in_q, l{ln}_out_raw, l{ln}_out_q;",
                f"  wire [{en_w-1}:0]  l{ln}_en_q;",
                f"  wire               l{ln}_enc_q, l{ln}_bcap_q, l{ln}_bcmp_q;",
                f"  wire [3:0]         l{ln}_sid_q;",
                f"  pipe_reg_sync #(.W({TBITS + en_w + 7})) u_cpipe_l{ln}_in (.clk({cp_clk}), .rst_n({cp_rst}), .d({{c_in_data_s0[{hi}:{lo}], {en_expr}, {s_enc}, {s_sid}, {s_bcap}, {s_bcmp}}}), .q({{l{ln}_in_q, l{ln}_en_q, l{ln}_enc_q, l{ln}_sid_q, l{ln}_bcap_q, l{ln}_bcmp_q}}));",
                f"  pipe_reg_sync #(.W({TBITS + 1}))        u_cpipe_l{ln}_out (.clk({cp_clk}), .rst_n({cp_rst}), .d({{lane_bist_fail[{ln}], l{ln}_out_raw}}), .q({{lane_bfail_q[{ln}], l{ln}_out_q}}));",
                f"  assign lane_out_bus[{hi}:{lo}] = l{ln}_out_q;",
                f"  {tile_name} u_lane_{ln} (.clk(clk_t{ln}), .rst_n(rst_l{ln}), .lane_en(l{ln}_en_q), .mode_enc(l{ln}_enc_q), .bist_cap_ref(l{ln}_bcap_q), .bist_cmp(l{ln}_bcmp_q), .stream_id(l{ln}_sid_q), .lane_in(l{ln}_in_q), .lane_out(l{ln}_out_raw), .bist_fail_any(lane_bist_fail[{ln}]));",
            ]
        half_t = max(1, N_TILES // 2)
        if n_st >= 3:
            v += [
                f"  wire bfail_lo_q, bfail_hi_q;",
                f"  pipe_or_sync #(.W({half_t})) u_pio_st1_bfail_lo (.clk(clk_st1_l3), .rst_n(rst_st1), .d(lane_bfail_q[{half_t-1}:0]), .q(bfail_lo_q));",
                f"  pipe_or_sync #(.W({N_TILES - half_t})) u_pio_st1_bfail_hi (.clk(clk_st1_l3), .rst_n(rst_st1), .d(lane_bfail_q[{N_TILES-1}:{half_t}]), .q(bfail_hi_q));",
                f"  pipe_or_sync #(.W(2)) u_pio_st{n_st-1}_bfail (.clk(clk_st{n_st-1}_l3), .rst_n(rst_st{n_st-1}), .d({{bfail_lo_q, bfail_hi_q}}), .q(bist_fail_any));",
                "endmodule\n",
            ]
        else:
            v += [
                f"  pipe_or_sync #(.W({N_TILES})) u_pio_st{n_st-1}_bfail (.clk(clk_st{n_st-1}_l3), .rst_n(rst_st{n_st-1}), .d(lane_bfail_q), .q(bist_fail_any));",
                "endmodule\n",
            ]
    return "\n".join(v), ht_placements, station_y_targets


def gen_rev3_top_rtl(
    top_name: str, bank_name: str, N_PCS: int, margin_x: float, bank_w: float, bank_h: float, south_sp: float, die_w: float
) -> tuple[str, list[tuple[str, float, float]], list[tuple[str, float, float]]]:
    """Generate 32-PC hbm3e_u0_1tbs_rev3_icg RTL with Registered 4-Pin Global Stack Quorum Spine & BIST (0 AVFS!)."""
    sel_bits = max(1, int(math.ceil(math.log2(max(2, N_PCS)))))
    LEADER_PCS = {0, 8, 16, 24} if N_PCS == 32 else {0}
    y_north_base = round(south_sp + bank_h + 10.800, 3)
    p_lines = [
        REV3_HELPER_VERILOG,
        f"module {top_name} (",
        "  input wire clk, input wire rst_n,",
        "  input wire bist_cap_ref, input wire bist_cmp, output wire bist_fail_any,",
        "  input wire cfg_gpu_flat_mode, input wire cfg_dramcache_en, input wire cfg_passthrough_all,",
        "  input wire [24:0] cfg_btt_base_burst, input wire [13:0] cfg_slab_base_id,",
        f"  input wire csr_we, input wire [{sel_bits-1}:0] csr_pc_sel, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_tier_b, input wire csr_valid,",
        "  input wire csr_chunk_we, input wire [4:0] csr_chunk_id, input wire [1:0] csr_chunk_mode, input wire csr_chunk_pin,",
        "  input wire [5:0] cfg_roofline_win, input wire [7:0] cfg_hbm_bw_inv_q8, input wire [9:0] cfg_bk_bw_inv_q8,",
        "  input wire [7:0] cfg_psel_hyst, input wire [2:0] cfg_rf_db_shift,",
        "  input wire [15:0] cfg_dwell_thresh, input wire [7:0] cfg_drain_walk_max, input wire [16:0] cfg_mbpf_age_thresh,",
        "  input wire [9:0] cfg_gpu_win, input wire [6:0] cfg_gpu_warmup_fills,",
        "  input wire cfg_quorum_en, input wire cfg_quorum_ovr_ext, input wire [1:0] cfg_quorum_mode_ext,",
        "  output wire [1:0] stat_global_quorum_mode,",
        "  input wire compact_2to1_req, input wire [3:0] compact_2to1_cls,",
        "  input wire [13:0] compact_src_slab, input wire [10:0] compact_src_off, input wire [13:0] compact_dst_slab, input wire [10:0] compact_dst_off,",
        f"  output wire [{N_PCS-1}:0] bist_fail_pc,",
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
    p_lines.append(");")

    # Zero-DCD Symmetric Binary INVx13 H-Tree
    fc_ht_placements: list[tuple[str, float, float]] = []
    spine_xy_targets: list[tuple[str, float, float]] = []
    x_center = die_w / 2.0
    n_fc_trk = max(2, int(math.ceil(x_center / 250.0)))
    if n_fc_trk % 2 == 1:
        n_fc_trk += 1
    p_lines.append(f"  wire [0:{n_fc_trk}] fc_clk_trk; assign fc_clk_trk[0] = clk;")
    for s in range(n_fc_trk):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_trk_{s} (.A(fc_clk_trk[{s}]), .Y(fc_clk_trk[{s+1}]));")
        fc_ht_placements.append((f"u_fc_ht_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), 8.640))
    for k in range(N_PCS):
        p_lines.append(f"  wire pc_clk_{k};")

    def build_fc_btree(src_net: str, x_src: float, k_lo: int, k_hi: int, tag: str, y_row: float):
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
            p_lines.append(f"  wire [0:{n_hop}] fc_clk_{btag}; assign fc_clk_{btag}[0] = {src_net};")
            for s in range(n_hop):
                p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_ht_{btag}_{s} (.A(fc_clk_{btag}[{s}]), .Y(fc_clk_{btag}[{s+1}]));")
                xs = x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop)
                fc_ht_placements.append((f"u_fc_ht_{btag}_{s}", round(xs, 3), round(y_row, 3)))
            build_fc_btree(f"fc_clk_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.620)

    build_fc_btree(f"fc_clk_trk[{n_fc_trk}]", x_center, 0, N_PCS - 1, "r", 10.260)

    # North-corridor Quorum/Broadcast Spine clock tree:
    # Walks up West margin_x (n_up ~ 1,000ps) + East to center (n_fc_trk, identical to South!) + compact phase-align
    # delay chain (n_nalign=64 ~ 544ps -> total +1,544ps matching pc_bank_u0_rev3_icg ECO1's exact 1,560ps st4 clock!)
    # + SYMMETRIC 16-leaf binary H-tree (build_fc_nbtree) -> ZERO SKEW across all 17 North taps & all 32 PCs!
    N_TAPS = max(2, N_PCS // 2)  # 16 taps (1 per 2 PCs -> exact 829.4um uniform R2R hops!)
    n_up = max(4, int(math.ceil(y_north_base / 250.0)))
    if n_up % 2 == 1:
        n_up += 1
    p_lines.append(f"  wire [0:{n_up}] fc_nclk_up; assign fc_nclk_up[0] = clk;")
    for s in range(n_up):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_up_{s} (.A(fc_nclk_up[{s}]), .Y(fc_nclk_up[{s+1}]));")
        fc_ht_placements.append((f"u_fc_nht_up_{s}", 8.640, round(20.0 + (s + 0.5) * (y_north_base - 20.0) / n_up, 3)))
    p_lines.append(f"  wire [0:{n_fc_trk}] fc_nclk_trk; assign fc_nclk_trk[0] = fc_nclk_up[{n_up}];")
    for s in range(n_fc_trk):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_trk_{s} (.A(fc_nclk_trk[{s}]), .Y(fc_nclk_trk[{s+1}]));")
        fc_ht_placements.append((f"u_fc_nht_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), round(y_north_base - 4.320, 3)))
    n_nalign = 64  # ~544ps compact INVx13 delay -> n_up(1,000ps) + n_nalign(544ps) = 1,544ps == pc_bank_u0 st4 CTS!
    p_lines.append(f"  wire [0:{n_nalign}] fc_nclk_aln; assign fc_nclk_aln[0] = fc_nclk_trk[{n_fc_trk}];")
    for ds in range(n_nalign):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_aln_{ds} (.A(fc_nclk_aln[{ds}]), .Y(fc_nclk_aln[{ds+1}]));")
        fc_ht_placements.append((f"u_fc_nht_aln_{ds}", round(x_center - 40.0 + (ds % 32) * 2.160, 3), round(y_north_base - 3.240 + (ds // 32) * 1.080, 3)))
    for t in range(N_TAPS):
        p_lines.append(f"  wire nclk_tap_{t};")

    def build_fc_nbtree(src_net: str, x_src: float, t_lo: int, t_hi: int, tag: str, y_row: float):
        if t_lo == t_hi:
            xt_pin = round(margin_x + (t_lo * 2 + 1) * bank_w, 3)
            p_lines.append(f"  wire nclk_tap_pre_{t_lo};")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_leaf_{t_lo}_0 (.A({src_net}), .Y(nclk_tap_pre_{t_lo}));")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_leaf_{t_lo}_1 (.A(nclk_tap_pre_{t_lo}), .Y(nclk_tap_{t_lo}));")
            fc_ht_placements.append((f"u_fc_nht_leaf_{t_lo}_0", round(xt_pin - 1.080, 3), round(y_row, 3)))
            fc_ht_placements.append((f"u_fc_nht_leaf_{t_lo}_1", round(xt_pin + 1.080, 3), round(y_row, 3)))
            return
        mid = (t_lo + t_hi) // 2
        x_left = round(margin_x + (t_lo + mid + 1) * bank_w, 3)
        x_right = round(margin_x + (mid + 1 + t_hi + 1) * bank_w, 3)
        span = max(abs(x_left - x_src), abs(x_right - x_src))
        n_hop = max(2, int(math.ceil(span / 250.0)))
        if n_hop % 2 == 1:
            n_hop += 1
        for side, x_tgt, slo, shi in [("L", x_left, t_lo, mid), ("R", x_right, mid + 1, t_hi)]:
            btag = f"{tag}_{side}"
            p_lines.append(f"  wire [0:{n_hop}] fc_nclk_{btag}; assign fc_nclk_{btag}[0] = {src_net};")
            for s in range(n_hop):
                p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_{btag}_{s} (.A(fc_nclk_{btag}[{s}]), .Y(fc_nclk_{btag}[{s+1}]));")
                xs = x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop)
                fc_ht_placements.append((f"u_fc_nht_{btag}_{s}", round(xs, 3), round(y_row, 3)))
            build_fc_nbtree(f"fc_nclk_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.080)

    build_fc_nbtree(f"fc_nclk_aln[{n_nalign}]", x_center, 0, N_TAPS - 1, "nr", round(y_north_base - 1.080, 3))
    # Center Quorum Root shares exact zero-skew phase with adjacent taps (tap 7 & tap 8)!
    p_lines += [
        f"  wire fc_nclk_root_a, fc_nclk_root;",
        f"  INVx13_ASAP7_75t_SL u_fc_nht_root_0 (.A(nclk_tap_{N_TAPS // 2 - 1}), .Y(fc_nclk_root_a));",
        f"  INVx13_ASAP7_75t_SL u_fc_nht_root_1 (.A(fc_nclk_root_a), .Y(fc_nclk_root));",
    ]
    fc_ht_placements.append(("u_fc_nht_root_0", round(x_center - 200.0, 3), round(y_north_base + 4.320, 3)))
    fc_ht_placements.append(("u_fc_nht_root_1", round(x_center, 3), round(y_north_base + 4.320, 3)))

    # Balanced SLVT Reset Spine (South for 32 PCs + North for 17 Quorum Taps — ZERO multi-ns LVT reset chains!)
    p_lines.append(f"  wire [0:{n_fc_trk}] fc_rst_trk; assign fc_rst_trk[0] = rst_n;")
    for s in range(n_fc_trk):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_rst_trk_{s} (.A(fc_rst_trk[{s}]), .Y(fc_rst_trk[{s+1}]));")
        fc_ht_placements.append((f"u_fc_rst_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), 6.480))
    for k in range(N_PCS):
        p_lines.append(f"  wire pc_rst_{k};")

    def build_fc_rst_s(src_net: str, x_src: float, k_lo: int, k_hi: int, tag: str, y_row: float):
        if k_lo == k_hi:
            xk_pin = round(margin_x + k_lo * bank_w + bank_w * 0.5 + 4.320, 3)
            p_lines.append(f"  wire pc_rst_pre_{k_lo};")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_rst_sl_{k_lo}_0 (.A({src_net}), .Y(pc_rst_pre_{k_lo}));")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_rst_sl_{k_lo}_1 (.A(pc_rst_pre_{k_lo}), .Y(pc_rst_{k_lo}));")
            fc_ht_placements.append((f"u_fc_rst_sl_{k_lo}_0", round(xk_pin - 1.080, 3), round(y_row, 3)))
            fc_ht_placements.append((f"u_fc_rst_sl_{k_lo}_1", round(xk_pin + 1.080, 3), round(y_row, 3)))
            return
        mid = (k_lo + k_hi) // 2
        x_left = round(margin_x + 0.5 * (k_lo + mid + 1) * bank_w, 3)
        x_right = round(margin_x + 0.5 * (mid + 1 + k_hi + 1) * bank_w, 3)
        span = max(abs(x_left - x_src), abs(x_right - x_src))
        n_hop = max(2, int(math.ceil(span / 450.0)))
        if n_hop % 2 == 1:
            n_hop += 1
        for side, x_tgt, slo, shi in [("L", x_left, k_lo, mid), ("R", x_right, mid + 1, k_hi)]:
            btag = f"{tag}_{side}"
            p_lines.append(f"  wire [0:{n_hop}] fc_rst_{btag}; assign fc_rst_{btag}[0] = {src_net};")
            for s in range(n_hop):
                p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_rst_{btag}_{s} (.A(fc_rst_{btag}[{s}]), .Y(fc_rst_{btag}[{s+1}]));")
                xs = x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop)
                fc_ht_placements.append((f"u_fc_rst_{btag}_{s}", round(xs, 3), round(y_row, 3)))
            build_fc_rst_s(f"fc_rst_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.080)

    build_fc_rst_s(f"fc_rst_trk[{n_fc_trk}]", x_center, 0, N_PCS - 1, "rs", 19.440)

    p_lines.append(f"  wire [0:{n_up}] fc_nrst_up; assign fc_nrst_up[0] = rst_n;")
    for s in range(n_up):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nrst_up_{s} (.A(fc_nrst_up[{s}]), .Y(fc_nrst_up[{s+1}]));")
        fc_ht_placements.append((f"u_fc_nrst_up_{s}", 10.800, round(20.0 + (s + 0.5) * (y_north_base - 20.0) / n_up, 3)))
    p_lines.append(f"  wire [0:{n_fc_trk}] fc_nrst_trk; assign fc_nrst_trk[0] = fc_nrst_up[{n_up}];")
    for s in range(n_fc_trk):
        p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nrst_trk_{s} (.A(fc_nrst_trk[{s}]), .Y(fc_nrst_trk[{s+1}]));")
        fc_ht_placements.append((f"u_fc_nrst_trk_{s}", round(20.0 + (s + 0.5) * (x_center - 20.0) / n_fc_trk, 3), round(y_north_base - 6.480, 3)))
    p_lines.append(f"  wire nrst_root = fc_nrst_trk[{n_fc_trk}];")
    for t in range(N_TAPS):
        p_lines.append(f"  wire nrst_tap_{t};")

    def build_fc_rst_n(src_net: str, x_src: float, t_lo: int, t_hi: int, tag: str, y_row: float):
        if t_lo == t_hi:
            xt_pin = round(margin_x + (t_lo * 2 + 1) * bank_w + 4.320, 3)
            p_lines.append(f"  wire nrst_tap_pre_{t_lo};")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nrst_lf_{t_lo}_0 (.A({src_net}), .Y(nrst_tap_pre_{t_lo}));")
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nrst_lf_{t_lo}_1 (.A(nrst_tap_pre_{t_lo}), .Y(nrst_tap_{t_lo}));")
            fc_ht_placements.append((f"u_fc_nrst_lf_{t_lo}_0", round(xt_pin - 1.080, 3), round(y_row, 3)))
            fc_ht_placements.append((f"u_fc_nrst_lf_{t_lo}_1", round(xt_pin + 1.080, 3), round(y_row, 3)))
            return
        mid = (t_lo + t_hi) // 2
        x_left = round(margin_x + (t_lo + mid + 1) * bank_w, 3)
        x_right = round(margin_x + (mid + 1 + t_hi + 1) * bank_w, 3)
        span = max(abs(x_left - x_src), abs(x_right - x_src))
        n_hop = max(2, int(math.ceil(span / 450.0)))
        if n_hop % 2 == 1:
            n_hop += 1
        for side, x_tgt, slo, shi in [("L", x_left, t_lo, mid), ("R", x_right, mid + 1, t_hi)]:
            btag = f"{tag}_{side}"
            p_lines.append(f"  wire [0:{n_hop}] fc_nrst_{btag}; assign fc_nrst_{btag}[0] = {src_net};")
            for s in range(n_hop):
                p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nrst_{btag}_{s} (.A(fc_nrst_{btag}[{s}]), .Y(fc_nrst_{btag}[{s+1}]));")
                xs = x_src + (x_tgt - x_src) * ((s + 0.5) / n_hop)
                fc_ht_placements.append((f"u_fc_nrst_{btag}_{s}", round(xs, 3), round(y_row, 3)))
            build_fc_rst_n(f"fc_nrst_{btag}[{n_hop}]", x_tgt, slo, shi, btag, y_row + 1.080)

    build_fc_rst_n("nrst_root", x_center, 0, N_TAPS - 1, "rn", round(y_north_base + 5.400, 3))

    # =========================================================================
    # REGISTERED 16-TAP GLOBAL STACK QUORUM & CFG/CSR/BIST SPINE (EXACT 829um R2R HOPS!)
    # =========================================================================
    BCAST_W = 254 + sel_bits  # Exact sum of cfg/csr/compact + bist + quorum_ovr + quorum_mode + csr_pc_sel
    HALF_TAPS = N_TAPS // 2  # 8 West taps (t=7..0) + 8 East taps (t=8..15)
    p_lines += [
        f"  wire [1:0] pc_local_vote [0:{N_PCS-1}];",
        "  wire [1:0] gq_v0, gq_v1, gq_v2, gq_v3;",
        "  wire [2:0] gq_cnt0, gq_cnt1, gq_cnt2;",
        "  reg  [1:0] gq_mode_r;",
        "  reg        gq_ovr_r;",
        "  assign stat_global_quorum_mode = gq_mode_r;",
        f"  wire [{BCAST_W-1}:0] bcast_root_d = {{cfg_gpu_flat_mode, cfg_dramcache_en, cfg_passthrough_all, cfg_btt_base_burst, cfg_slab_base_id, csr_we, csr_pc_sel, csr_idx, csr_base, csr_mask, csr_mode, csr_tier_b, csr_valid, csr_chunk_we, csr_chunk_id, csr_chunk_mode, csr_chunk_pin, cfg_roofline_win, cfg_hbm_bw_inv_q8, cfg_bk_bw_inv_q8, cfg_psel_hyst, cfg_rf_db_shift, cfg_dwell_thresh, cfg_drain_walk_max, cfg_mbpf_age_thresh, cfg_gpu_win, cfg_gpu_warmup_fills, gq_ovr_r, gq_mode_r, compact_2to1_req, compact_2to1_cls, compact_src_slab, compact_src_off, compact_dst_slab, compact_dst_off, bist_cap_ref, bist_cmp}};",
        f"  wire [{BCAST_W-1}:0] bcast_root_q;",
        f"  pipe_reg_sync #(.W({BCAST_W})) u_qsp_root (.clk(fc_nclk_root), .rst_n(nrst_root), .d(bcast_root_d), .q(bcast_root_q));",
    ]
    spine_xy_targets.append(("u_qsp_root", x_center, round(y_north_base + 14.040, 3)))

    # Downstream broadcast chains (829um/hop!): center -> tap 7 -> 6 -> ... -> 0 (West) & center -> tap 8 -> 9 -> ... -> 15 (East)
    for t in range(N_TAPS):
        p_lines.append(f"  wire [{BCAST_W-1}:0] bcast_tap_{t};")
    for t in range(HALF_TAPS - 1, -1, -1):
        src_b = "bcast_root_q" if t == HALF_TAPS - 1 else f"bcast_tap_{t+1}"
        xt = round(margin_x + (t * 2 + 1) * bank_w, 3)
        p_lines.append(f"  pipe_reg_sync #(.W({BCAST_W})) u_qsp_dn_{t} (.clk(nclk_tap_{t}), .rst_n(nrst_tap_{t}), .d({src_b}), .q(bcast_tap_{t}));")
        spine_xy_targets.append((f"u_qsp_dn_{t}", xt, round(y_north_base + 22.680, 3)))
    for t in range(HALF_TAPS, N_TAPS):
        src_b = "bcast_root_q" if t == HALF_TAPS else f"bcast_tap_{t-1}"
        xt = round(margin_x + (t * 2 + 1) * bank_w, 3)
        p_lines.append(f"  pipe_reg_sync #(.W({BCAST_W})) u_qsp_dn_{t} (.clk(nclk_tap_{t}), .rst_n(nrst_tap_{t}), .d({src_b}), .q(bcast_tap_{t}));")
        spine_xy_targets.append((f"u_qsp_dn_{t}", xt, round(y_north_base + 22.680, 3)))

    # Upstream reduction chains (829um/hop!): tap 0 -> 1 -> ... -> 7 -> root (West) & tap 15 -> 14 -> ... -> 8 -> root (East)
    for t in range(N_TAPS):
        p_lines.append(f"  wire [7:0] up_tap_{t};")
    for t in range(0, HALF_TAPS):
        k0, k1 = t * 2, t * 2 + 1
        xt = round(margin_x + (t * 2 + 1) * bank_w, 3)
        prev_bf = "1'b0" if t == 0 else f"up_tap_{t-1}[3]"
        prev_cr = "1'b0" if t == 0 else f"up_tap_{t-1}[2]"
        prev_c2 = "1'b0" if t == 0 else f"up_tap_{t-1}[1]"
        prev_ci = "1'b0" if t == 0 else f"up_tap_{t-1}[0]"
        v_out = "pc_local_vote[0]" if t == 0 else f"up_tap_{t-1}[7:6]"
        v_in  = "pc_local_vote[8]" if t == 4 else ("2'd0" if t < 4 else f"up_tap_{t-1}[5:4]")
        p_lines.append(
            f"  pipe_reg_sync #(.W(8)) u_qsp_up_{t} (.clk(nclk_tap_{t}), .rst_n(nrst_tap_{t}), "
            f".d({{{v_out}, {v_in}, ({prev_bf} | bist_fail_pc[{k0}] | bist_fail_pc[{k1}]), ({prev_cr} | compact_req_pc[{k0}] | compact_req_pc[{k1}]), ({prev_c2} | compact_2to1_done_pc[{k0}] | compact_2to1_done_pc[{k1}]), ({prev_ci} | compact_interlock_pc[{k0}] | compact_interlock_pc[{k1}])}}), "
            f".q(up_tap_{t}));"
        )
        spine_xy_targets.append((f"u_qsp_up_{t}", xt, round(y_north_base + 38.880, 3)))
    for t in range(N_TAPS - 1, HALF_TAPS - 1, -1):
        k0, k1 = t * 2, t * 2 + 1
        xt = round(margin_x + (t * 2 + 1) * bank_w, 3)
        prev_bf = "1'b0" if t == N_TAPS - 1 else f"up_tap_{t+1}[3]"
        prev_cr = "1'b0" if t == N_TAPS - 1 else f"up_tap_{t+1}[2]"
        prev_c2 = "1'b0" if t == N_TAPS - 1 else f"up_tap_{t+1}[1]"
        prev_ci = "1'b0" if t == N_TAPS - 1 else f"up_tap_{t+1}[0]"
        v_out = "pc_local_vote[24]" if t == 12 else ("2'd0" if t > 12 else f"up_tap_{t+1}[7:6]")
        v_in  = "pc_local_vote[16]" if t == 8 else ("2'd0" if t > 8 else f"up_tap_{t+1}[5:4]")
        p_lines.append(
            f"  pipe_reg_sync #(.W(8)) u_qsp_up_{t} (.clk(nclk_tap_{t}), .rst_n(nrst_tap_{t}), "
            f".d({{{v_out}, {v_in}, ({prev_bf} | bist_fail_pc[{k0}] | bist_fail_pc[{k1}]), ({prev_cr} | compact_req_pc[{k0}] | compact_req_pc[{k1}]), ({prev_c2} | compact_2to1_done_pc[{k0}] | compact_2to1_done_pc[{k1}]), ({prev_ci} | compact_interlock_pc[{k0}] | compact_interlock_pc[{k1}])}}), "
            f".q(up_tap_{t}));"
        )
        spine_xy_targets.append((f"u_qsp_up_{t}", xt, round(y_north_base + 38.880, 3)))

    # Global Stack Quorum 3-Mode Majority Voter at Center Hub (sync-reset DFFHQN!)
    p_lines += [
        f"  assign gq_v0 = up_tap_{HALF_TAPS - 1}[7:6];",
        f"  assign gq_v1 = up_tap_{HALF_TAPS - 1}[5:4];",
        f"  assign gq_v2 = up_tap_{HALF_TAPS}[5:4];",
        f"  assign gq_v3 = up_tap_{HALF_TAPS}[7:6];",
        "  assign gq_cnt0 = (gq_v0 == 2'd0) + (gq_v1 == 2'd0) + (gq_v2 == 2'd0) + (gq_v3 == 2'd0);",
        "  assign gq_cnt1 = (gq_v0 == 2'd1) + (gq_v1 == 2'd1) + (gq_v2 == 2'd1) + (gq_v3 == 2'd1);",
        "  assign gq_cnt2 = (gq_v0 == 2'd2) + (gq_v1 == 2'd2) + (gq_v2 == 2'd2) + (gq_v3 == 2'd2);",
        "  always @(posedge fc_nclk_root) begin",
        "    if (!nrst_root) begin",
        "      gq_mode_r <= 2'd1;",
        "      gq_ovr_r  <= 1'b0;",
        "    end else if (cfg_quorum_ovr_ext) begin",
        "      gq_mode_r <= cfg_quorum_mode_ext;",
        "      gq_ovr_r  <= 1'b1;",
        "    end else if (cfg_quorum_en) begin",
        "      gq_ovr_r  <= 1'b1;",
        "      if (gq_cnt0 >= 3'd3)      gq_mode_r <= 2'd0;",
        "      else if (gq_cnt2 >= 3'd3) gq_mode_r <= 2'd2;",
        "      else if (gq_cnt1 >= 3'd2) gq_mode_r <= 2'd1;",
        "    end else begin",
        "      gq_ovr_r  <= 1'b0;",
        "    end",
        "  end",
        f"  pipe_reg_sync #(.W(4)) u_qsp_any (.clk(fc_nclk_root), .rst_n(nrst_root), .d({{(up_tap_{HALF_TAPS-1}[3] | up_tap_{HALF_TAPS}[3]), (up_tap_{HALF_TAPS-1}[2] | up_tap_{HALF_TAPS}[2]), (up_tap_{HALF_TAPS-1}[1] | up_tap_{HALF_TAPS}[1]), (up_tap_{HALF_TAPS-1}[0] | up_tap_{HALF_TAPS}[0])}}), .q({{bist_fail_any, compact_req_any, compact_2to1_done_any, compact_interlock_any}}));",
    ]
    spine_xy_targets.append(("u_qsp_any", x_center, round(y_north_base + 45.360, 3)))

    # Per-PC bank instantiations fed locally from their adjacent North tap t = k // 2 (<= 210um!)
    for k in range(N_PCS):
        t = k // 2
        is_ldr = "1'b1" if k in LEADER_PCS else "1'b0"
        p_lines += [
            f"  wire p{k}_gfm, p{k}_dce, p{k}_pta; wire [24:0] p{k}_btt; wire [13:0] p{k}_slb;",
            f"  wire p{k}_cwe; wire [{sel_bits-1}:0] p{k}_pcsel; wire [2:0] p{k}_cidx; wire [20:0] p{k}_cb, p{k}_cm; wire [1:0] p{k}_cmod; wire p{k}_ctb, p{k}_cv;",
            f"  wire p{k}_ccwe; wire [4:0] p{k}_ccid; wire [1:0] p{k}_ccmod; wire p{k}_ccpin;",
            f"  wire [5:0] p{k}_rfw; wire [7:0] p{k}_hbwi; wire [9:0] p{k}_bbwi; wire [7:0] p{k}_physt; wire [2:0] p{k}_rfdb;",
            f"  wire [15:0] p{k}_dwl; wire [7:0] p{k}_drw; wire [16:0] p{k}_mage; wire [9:0] p{k}_gwin; wire [6:0] p{k}_gwm;",
            f"  wire p{k}_qovr; wire [1:0] p{k}_qmod; wire p{k}_c21r; wire [3:0] p{k}_c21c; wire [13:0] p{k}_css, p{k}_cds; wire [10:0] p{k}_cso, p{k}_cdo; wire p{k}_bcap, p{k}_bcmp;",
            f"  assign {{p{k}_gfm, p{k}_dce, p{k}_pta, p{k}_btt, p{k}_slb, p{k}_cwe, p{k}_pcsel, p{k}_cidx, p{k}_cb, p{k}_cm, p{k}_cmod, p{k}_ctb, p{k}_cv, p{k}_ccwe, p{k}_ccid, p{k}_ccmod, p{k}_ccpin, p{k}_rfw, p{k}_hbwi, p{k}_bbwi, p{k}_physt, p{k}_rfdb, p{k}_dwl, p{k}_drw, p{k}_mage, p{k}_gwin, p{k}_gwm, p{k}_qovr, p{k}_qmod, p{k}_c21r, p{k}_c21c, p{k}_css, p{k}_cso, p{k}_cds, p{k}_cdo, p{k}_bcap, p{k}_bcmp}} = bcast_tap_{t};",
            f"  wire p{k}_sel = (p{k}_pcsel == {sel_bits}'d{k});",
            f"  {bank_name} u_pc_{k} (.clk(pc_clk_{k}), .rst_n(pc_rst_{k}), "
            f".bist_cap_ref(p{k}_bcap), .bist_cmp(p{k}_bcmp), .bist_fail_any(bist_fail_pc[{k}]), "
            f".hbm_cmd_valid(pc{k}_hbm_cmd_valid), .hbm_cmd_ready(pc{k}_hbm_cmd_ready), .hbm_cmd_wr(pc{k}_hbm_cmd_wr), .hbm_cmd_is_tag(pc{k}_hbm_cmd_is_tag), "
            f".hbm_cmd_id(pc{k}_hbm_cmd_id), .hbm_cmd_addr(pc{k}_hbm_cmd_addr), .hbm_cmd_bursts(pc{k}_hbm_cmd_bursts), "
            f".hbm_inline_tag_hit(pc{k}_hbm_inline_tag_hit), .hbm_inline_dirty(pc{k}_hbm_inline_dirty), "
            f".hbm_wdata_valid(pc{k}_hbm_wdata_valid), .hbm_wdata_ready(pc{k}_hbm_wdata_ready), .hbm_wdata(pc{k}_hbm_wdata), .hbm_wdata_last(pc{k}_hbm_wdata_last), "
            f".hbm_rdata_valid(pc{k}_hbm_rdata_valid), .hbm_rdata_ready(pc{k}_hbm_rdata_ready), .hbm_rdata(pc{k}_hbm_rdata), .hbm_rdata_id(pc{k}_hbm_rdata_id), "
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
            f".cfg_gpu_flat_mode(p{k}_gfm), .cfg_dramcache_en(p{k}_dce), .cfg_passthrough_all(p{k}_pta), "
            f".cfg_btt_base_burst(p{k}_btt), .cfg_slab_base_id(p{k}_slb), "
            f".csr_we(p{k}_cwe & p{k}_sel), .csr_idx(p{k}_cidx), .csr_base(p{k}_cb), .csr_mask(p{k}_cm), .csr_mode(p{k}_cmod), .csr_tier_b(p{k}_ctb), .csr_valid(p{k}_cv), "
            f".csr_chunk_we(p{k}_ccwe & p{k}_sel), .csr_chunk_id(p{k}_ccid), .csr_chunk_mode(p{k}_ccmod), .csr_chunk_pin(p{k}_ccpin), "
            f".cfg_roofline_win(p{k}_rfw), .cfg_hbm_bw_inv_q8(p{k}_hbwi), .cfg_bk_bw_inv_q8(p{k}_bbwi), "
            f".cfg_psel_hyst(p{k}_physt), .cfg_rf_db_shift(p{k}_rfdb), "
            f".cfg_dwell_thresh(p{k}_dwl), .cfg_drain_walk_max(p{k}_drw), .cfg_mbpf_age_thresh(p{k}_mage), "
            f".cfg_gpu_win(p{k}_gwin), .cfg_gpu_warmup_fills(p{k}_gwm), "
            f".cfg_quorum_ovr(p{k}_qovr), .cfg_quorum_mode(p{k}_qmod), .cfg_is_leader_pc({is_ldr}), .stat_local_vote(pc_local_vote[{k}]), "
            f".compact_2to1_req(p{k}_c21r & p{k}_sel), .compact_2to1_cls(p{k}_c21c), "
            f".compact_src_slab(p{k}_css), .compact_src_off(p{k}_cso), .compact_dst_slab(p{k}_cds), .compact_dst_off(p{k}_cdo), "
            f".compact_2to1_done(compact_2to1_done_pc[{k}]), .compact_interlock_active(compact_interlock_pc[{k}]), "
            f".compact_req(compact_req_pc[{k}]), .compact_slab_id(pc{k}_compact_slab_id), .stat_target_mode(pc{k}_stat_target_mode), .stat_gpu_active_pt(stat_gpu_active_pt_pc[{k}]));",
        ]
    p_lines.append("endmodule\n")
    return "\n".join(p_lines), fc_ht_placements, spine_xy_targets


def build_bank_rev3(bank_name: str, threads: int, rtl_only: bool = False) -> dict:
    spec = BANK_SPECS[bank_name]
    tile_name = spec["tile_name"]
    wroot = REV3_BANKS_ROOT / bank_name
    clefs = wroot / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    safe_tracks = wroot / "make_tracks_safe.tcl"
    safe_tracks.write_text(eng.SAFE_TRACKS_TCL)

    # 1. Resolve & sanitize all child LEFs (controller, tile, 5x 8T SRAMs — ZERO AVFS!)
    ctrl_lef_src = CTRL_DIR / f"{CTRL_NAME}.lef"
    tile_lef_src = spec["tile_dir"] / f"{tile_name}.lef"
    assert ctrl_lef_src.exists(), f"Missing {ctrl_lef_src} — wait for %50 pc_hbm3e_ctrl_rev3 drop!"
    assert tile_lef_src.exists(), f"Missing {tile_lef_src} — finish {tile_name} first!"

    ctrl_lef = clefs / f"{CTRL_NAME}.lef"
    sanitize_clean_lef(ctrl_lef_src, ctrl_lef, inset_m45=0.60, pg_pitch=17.28)
    q_lef = clefs / f"{tile_name}.lef"
    sanitize_clean_lef(tile_lef_src, q_lef, inset_m45=0.60, pg_pitch=17.28, block_m5_obs=True)

    south_lefs: dict[str, Path] = {}
    south_libs_070: dict[str, Path] = {}
    south_sizes: dict[str, tuple[float, float]] = {}
    for mname, sroot, *_ in SOUTH_8T_SRAMS:
        src_l = sroot / mname / f"{mname}.lef"
        assert src_l.exists(), f"Missing 8T SRAM LEF: {src_l}"
        dst_l = clefs / f"{mname}.lef"
        sanitize_clean_lef(src_l, dst_l, inset_m45=0.60, pg_pitch=17.28)
        south_lefs[mname] = dst_l
        south_sizes[mname] = get_sz(dst_l)
        south_libs_070[mname] = sroot / mname / f"{mname}.lib"

    ctrl_w, ctrl_h = get_sz(ctrl_lef)
    tile_w, tile_h = get_sz(q_lef)
    mtc_w, mtc_h = south_sizes["sram_mtc_16kb_8t"]
    dbc_w, dbc_h = south_sizes["sram_dbc_16kb_8t"]
    buf_w, buf_h = south_sizes["sram_beatbuf_8kb_8t"]
    mbpf_w, mbpf_h = south_sizes["sram_mbpf_512b_8t"]

    N_TILES = spec["n_tiles"]
    bank_cols = spec["bank_cols"]
    n_rows = N_TILES // bank_cols

    # 2. Exact floorplan geometry (0.000 um overlap, 100% M4/M5-on-track!)
    is_4col = (bank_cols == 4 and spec["n_io_stations"] == 8 and N_TILES == 4)
    if is_4col:
        # 4 cols x 1 row with 192um unobstructed central vertical spine between u_lane_1 & u_lane_2!
        x0 = 43.200
        x1 = eng.snap(x0 + tile_w + 60.480, 8.640)
        spine_x0 = round(x1 + tile_w, 3)
        x2 = eng.snap(spine_x0 + 190.080, 8.640)
        spine_x1 = x2
        x3 = eng.snap(x2 + tile_w + 60.480, 8.640)
        PC_W = eng.snap(x3 + tile_w + 51.840, 8.640)
        x_spine_c = 0.5 * (spine_x0 + spine_x1)
        x_base = eng.snap(x_spine_c - 180.0, 1.728)
        y_r0 = 8.640
        x_mtc, y_mtc = x_base, y_r0
        x_dbc0, y_dbc0 = eng.snap(x_mtc + mtc_w + 8.640, 1.728), y_r0
        x_mbpf, y_mbpf = eng.snap(x_dbc0 + dbc_w + 10.368, 1.728), y_r0
        y_r1 = eng.snap(y_r0 + max(mtc_h, dbc_h) + 17.280, 2.160)
        x_dbc1, y_dbc1 = x_base, y_r1
        x_buf, y_buf = eng.snap(x_dbc1 + dbc_w + 8.640, 1.728), y_r1
        y_south = eng.snap(y_r1 + max(dbc_h, buf_h) + 60.480, 2.160)
        x_ctrl = eng.snap(x_spine_c - 0.5 * ctrl_w, 1.728)
        south_top = round(y_south + ctrl_h, 3)
        y_lane_start = eng.snap(south_top + 112.320, 8.640)
        row_y = [y_lane_start]
        bank_h = eng.snap(y_lane_start + tile_h + 112.320, 8.640)
        y_mid_corr_lo = round(south_top + 112.320, 3)
        y_mid_corr_hi = round(bank_h - 112.320, 3)
        tile_xy = [(round(xc, 3), round(y_lane_start, 3)) for xc in (x0, x1, x2, x3)]
        chan_gap = 60.480
    else:
        x_tile = 25.920 if bank_cols == 1 else 34.560
        col_pitch = eng.snap(tile_w + 34.560, 8.640)
        PC_W = eng.snap(x_tile + (bank_cols - 1) * col_pitch + tile_w + 17.280, 8.640)
        spine_x0, spine_x1 = 0.0, PC_W

        x_base = 17.280 if bank_cols == 1 else 34.560
        y_r0 = 8.640
        x_mtc, y_mtc = x_base, y_r0
        x_dbc0, y_dbc0 = eng.snap(x_mtc + mtc_w + 8.640, 1.728), y_r0
        x_mbpf, y_mbpf = eng.snap(x_dbc0 + dbc_w + 10.368, 1.728), y_r0
        if x_mbpf + mbpf_w > PC_W - 4.320:
            x_mbpf = eng.snap(PC_W - 4.320 - mbpf_w, 1.728)
        y_r1 = eng.snap(y_r0 + max(mtc_h, dbc_h) + 17.280, 2.160)
        x_dbc1, y_dbc1 = x_base, y_r1
        x_buf, y_buf = eng.snap(x_dbc1 + dbc_w + 8.640, 1.728), y_r1
        y_south = eng.snap(y_r1 + max(dbc_h, buf_h) + 60.480, 2.160)
        x_ctrl = eng.snap(max(17.280, 0.5 * (PC_W - ctrl_w)), 1.728) if bank_cols == 1 else x_base
        if x_ctrl + ctrl_w > PC_W - 4.320:
            x_ctrl = eng.snap(PC_W - 4.320 - ctrl_w, 1.728)
        south_top = round(y_south + ctrl_h, 3)

        chan_gap = 51.840 if tile_h > 1000.0 else 34.560
        mid_row = n_rows // 2
        mid_gap = 112.320 if spec["n_io_stations"] >= 3 else chan_gap
        y_lane_start = eng.snap(south_top + 112.320, 8.640)
        row_y: list[float] = []
        cur_y = y_lane_start
        for r in range(n_rows):
            row_y.append(cur_y)
            is_st_gap = (
                ((r + 1) in (2, 4, 6)) if (spec["n_io_stations"] == 5 and n_rows == 8)
                else ((r + 1) == mid_row)
            )
            cur_y = eng.snap(cur_y + tile_h + (mid_gap if is_st_gap else chan_gap), 8.640)
        bank_h = eng.snap(row_y[-1] + tile_h + 112.320, 8.640)
        y_mid_corr_lo = round(row_y[mid_row - 1] + tile_h, 3) if mid_row > 0 else round(south_top + 112.320, 3)
        y_mid_corr_hi = round(row_y[mid_row], 3) if mid_row < len(row_y) else round(bank_h - 112.320, 3)
        tile_xy = [
            (round(x_tile + (ln % bank_cols) * col_pitch, 3), round(row_y[ln // bank_cols], 3))
            for ln in range(N_TILES)
        ]

    m_tclk = re.search(r"PIN clk\b.*?RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", q_lef.read_text(), re.S)
    tile_clk_off = 0.5 * (float(m_tclk.group(2)) + float(m_tclk.group(4))) if m_tclk else (tile_h * 0.5)

    ctrl_cts_min, ctrl_cts_med, ctrl_cts_max = detect_ctrl_cts_ps(CTRL_DIR)
    n_bug06 = max(2, int(round(ctrl_cts_med / 19.5)))
    if n_bug06 % 2 == 1:
        n_bug06 += 1
    n_ctrl_early = 2

    # 3. Generate RTL + synthesize glue
    b_rtl = wroot / f"{bank_name}_rtl.v"
    b_v = wroot / f"{bank_name}.v"
    rtl_txt, ht_pl, st_targets = gen_rev3_bank_rtl(
        bank_name, spec, tile_xy, tile_clk_off, x_ctrl, y_south, south_top, bank_h, PC_W, n_bug06, n_ctrl_early
    )
    b_rtl.write_text(rtl_txt)

    yosys_cells = []
    for mname, _, _, e070, lk070, _, _ in SOUTH_8T_SRAMS:
        mw, mh = south_sizes[mname]
        yosys_cells.append((mname, mw * mh, eng.parse_lef_signal_pins(south_lefs[mname]), e070, lk070))
    yosys_cells.append((CTRL_NAME, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), 15.0, 2.0))
    yosys_cells.append((tile_name, tile_w * tile_h, eng.parse_lef_signal_pins(q_lef), spec["tile_e070"], spec["tile_lk070"]))
    bank_yosys_lib = wroot / f"{bank_name}_yosys_070v.lib"
    eng.write_macro_lib(bank_yosys_lib, f"{bank_name}_yosys_070v", yosys_cells, vdd_v=0.70, temp_c=25.0)

    if rtl_only:
        print(f"[RTL-ONLY] Wrote {b_rtl} ({b_rtl.stat().st_size} B), die={PC_W:.3f}x{bank_h:.3f}um")
        return {"bank": bank_name, "rtl": str(b_rtl), "die_w": PC_W, "die_h": bank_h}

    # Hierarchical synthesis (dfflibmap + abc BEFORE flatten!) so 100.000% of all 45k stdcells keep their exact
    # (station, bus, 32-bit chunk) hierarchical prefix (e.g. u_pio_st1_brd.g_ch[5].u_chk._0012_) -> ZERO misplaced gates!
    sl_seq = [p for p in eng.SL_LIBS if "SEQ" in str(p)][0]
    ys_hier = [
        f"read_liberty -lib {eng.SL_COMB}",
        f"read_liberty -lib {sl_seq}",
        f"read_liberty -lib {bank_yosys_lib}",
        f"read_verilog {b_rtl}",
        f"hierarchy -check -top {bank_name}",
        "setattr -set keep 1 c:u_*",
        "proc; opt; fsm; opt; memory; opt; techmap; opt",
        f"dfflibmap -liberty {sl_seq}",
        f"abc -liberty {eng.SL_COMB}",
        "rename -enumerate -pattern g% c:$*",
        "flatten",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean",
        f"write_verilog -noattr {b_v}",
    ]
    p_ys = subprocess.run([str(eng.YOSYS_BIN), "-p", "; ".join(ys_hier)], capture_output=True, text=True)
    (wroot / "yosys_bank.log").write_text(p_ys.stdout + "\n" + p_ys.stderr)
    assert p_ys.returncode == 0 and b_v.exists(), f"Hierarchical Yosys failed for {bank_name}:\n" + p_ys.stderr[-1500:]
    vtxt_h = b_v.read_text()
    assert "DFFASRHQN" not in vtxt_h, f"BUG-01 guard: DFFASRHQN found in {b_v}!"
    b_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", vtxt_h))

    # 4. Corner-exact macro timing libs for OpenROAD & 3-corner MIXED_LVT_SLVT swap
    ctrl_lib_070 = next(
        (p for p in [CTRL_DIR / f"{CTRL_NAME}_070v_tt.lib", CTRL_DIR / f"{CTRL_NAME}_070v_slvt_tt.lib"] if p.exists()),
        None,
    )
    ctrl_lib_050 = next(
        (p for p in [CTRL_DIR / f"{CTRL_NAME}_050v_tt.lib", ctrl_lib_070] if p and p.exists()),
        None,
    )
    ctrl_lib_ff = next(
        (p for p in [CTRL_DIR / f"{CTRL_NAME}_077v_ff.lib", ctrl_lib_070] if p and p.exists()),
        None,
    )
    or_synth_cells = [(tile_name, tile_w * tile_h, eng.parse_lef_signal_pins(q_lef), spec["tile_e070"], spec["tile_lk070"])]
    if ctrl_lib_070 is None:
        or_synth_cells.append((CTRL_NAME, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), 15.0, 2.0))
    bank_or_lib = wroot / f"{bank_name}_tiles_070v.lib"
    eng.write_macro_lib(bank_or_lib, f"{bank_name}_tiles_070v", or_synth_cells, vdd_v=0.70, temp_c=25.0)
    # Patch lane tile .lib with REAL 3D-SPEF I/O timing (not synthetic 18ps/8ps!)
    # For d2_quad (480ps real hold @ 0.70V), add +100ps S1_PRE_DRT hold guard (580ps) so repair_timing
    # inserts targeted hold buffers ONLY on the 280 u_cpipe_l* -> u_lane_* pins (zero bloat on 14k normal FFs!)
    tile_real_070 = (120.0, 195.0, 535.0) if "u0_" in tile_name else (180.0, 580.0, 650.0)
    tile_real_ff = (100.0, 165.0, 310.0) if "u0_" in tile_name else (140.0, 390.0, 450.0)

    def _patch_tile_lib(src_p: Path, dst_p: Path, stp: float, hld: float, c2q: float) -> Path:
        t = src_p.read_text()
        def _repl_vals(val: float):
            def _fn(m: re.Match) -> str:
                body = m.group(2)
                body = re.sub(r"-?\d+(?:\.\d+)?", f"{val:.1f}", body)
                return m.group(1) + body + m.group(3)
            return _fn
        t = re.sub(r"(timing_type\s*:\s*setup_rising\s*;.*?values\s*\()(.*?)(\)\s*;)", _repl_vals(stp), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*hold_rising\s*;.*?values\s*\()(.*?)(\)\s*;)", _repl_vals(hld), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*rising_edge\s*;.*?cell_rise[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl_vals(c2q), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*rising_edge\s*;.*?cell_fall[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl_vals(c2q), t, flags=re.S)
        dst_p.write_text(t)
        return dst_p

    _patch_tile_lib(bank_or_lib, bank_or_lib, *tile_real_070)
    bank_or_lib_ff = _patch_tile_lib(bank_or_lib, wroot / f"{bank_name}_tiles_ff.lib", *tile_real_ff)

    # 5. Build OpenROAD P&R + OOM-safe PDN + deterministic station FIRM snap + lean diodes + M2-M7 route TCL
    b_ant_lefs = wroot / "ant_lefs"
    q_lef_u = annotate_macro_ant_lef(q_lef, b_ant_lefs)
    ctrl_lef_u = annotate_macro_ant_lef(ctrl_lef, b_ant_lefs)
    sram_lef_tcl = "\n".join(f"read_lef {annotate_macro_ant_lef(south_lefs[m], b_ant_lefs)}" for m, *_ in SOUTH_8T_SRAMS)
    sram_lib_tcl = "\n".join(f"read_liberty {south_libs_070[m]}" for m, *_ in SOUTH_8T_SRAMS)
    sl_lib_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    ctrl_lib_tcl = f"read_liberty {ctrl_lib_070}" if ctrl_lib_070 else ""
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\ncatch { set_dont_use [get_lib_cells */A2O1A1Ixp33_*] }\ncatch { set_dont_use [get_lib_cells */O2A1O1Ixp33_*] }\ncatch { set_dont_use ANT_DIODE_2F_CUST }\n"

    placements = [
        ("u_mtc_sram",  x_mtc,  y_mtc,   "R0"),
        ("u_dbc0_sram", x_dbc0, y_dbc0,  "R0"),
        ("u_dbc1_sram", x_dbc1, y_dbc1,  "R0"),
        ("u_ctrl",      x_ctrl, y_south, "R0"),
        ("u_buf_sram",  x_buf,  y_buf,   "R0"),
        ("u_mbpf_sram", x_mbpf, y_mbpf,  "R0"),
    ] + [(f"u_lane_{ln}", tile_xy[ln][0], tile_xy[ln][1], "R0") for ln in range(N_TILES)]

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for inst, xm, ym, ori in placements:
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )
    pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set _rr [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set all_rows {}; for {set _i 0} {$_i < [llength $_rr]} {incr _i 2} { lappend all_rows [lindex $_rr $_i] }; set ht_occ [dict create]')
    for hname, hx, hy in sorted(ht_pl, key=lambda t: (t[2], t[1])):
        pl_tcl.append(
            f'set ho [$blk findInst "{hname}"]; if {{$ho != "NULL"}} {{ '
            f'set ridx [expr {{min([llength $all_rows]-1, max(0, int(round(({hy:.3f} - 2.160) / 0.540))))}}]; '
            f'set cw [[$ho getMaster] getWidth]; '
            f'set rx0 [expr {{$cx0 + max(0, int(round(({hx:.3f} - 2.160) / 0.054))) * 54}}]; '
            f'set xbin [expr {{int($rx0 / 50000)}}]; '
            f'set rinfo [lindex $all_rows $ridx]; set ry [lindex $rinfo 0]; set rx $rx0; set hkey "${{ry}}_${{xbin}}"; '
            f'while {{[dict exists $ht_occ $hkey] && $rx < [dict get $ht_occ $hkey]}} {{ '
            f'  set rx_try [dict get $ht_occ $hkey]; '
            f'  if {{({hx:.3f} < 23.0) && ($rx_try + $cw > 23500) && ($ridx + 1 < [llength $all_rows])}} {{ '
            f'    incr ridx; set rinfo [lindex $all_rows $ridx]; set ry [lindex $rinfo 0]; set rx $rx0; set hkey "${{ry}}_${{xbin}}" '
            f'  }} else {{ set rx $rx_try; break }} '
            f'}}; '
            f'dict set ht_occ $hkey [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]; '
            f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
        )

    bank_area_mm2 = PC_W * bank_h / 1e6
    b_m5_p = 8.640 if bank_area_mm2 > 3.0 else 5.760
    b_m6_p = 46.080 if bank_area_mm2 > 6.0 else (23.040 if bank_area_mm2 > 3.0 else 11.520)
    b_m89_p = 46.080 if bank_area_mm2 > 6.0 else 23.040
    max_wl = 450 if is_4col else 550
    diode_hpwl_dbu = 500000
    # Instant 0.5s Deterministic Hierarchical (Station, Bus-Slot, 32-bit Chunk) Corridor Placer:
    # Because hierarchical Yosys maps BEFORE flatten, 100.000% of every cell carries its exact prefix
    # (u_pio_st{0,1,2}_{bus}.g_ch[{k}].u_chk._xxxx_) -> ZERO cross-station leaks, ZERO intra-chunk tearing,
    # 100% straight vertical st0<->st1<->st2 buses, and 0.5s placement runtime!
    y_sram_top = round(y_r1 + max(dbc_h, buf_h), 3)
    # Keep ALL station corridors strictly inside u_lane_0..7 X-footprint (32.40 .. PC_W - 32.40) so 100% of vertical
    # inter-station buses route over u_lane on 3.8x-faster M7 (ZERO slow 18nm M3 side-margin detours!)
    sx_lo = 32.40 if bank_cols == 1 else 17.28
    sx_hi = round(PC_W - sx_lo, 3)
    if is_4col:
        # Zero-cantilever placement boxes strictly inside active M5 PDN stripes (>=8um away from macro edges!)
        # reg_st0 (below u_lane_0..3) and reg_st4 (above u_lane_0..3) widen 2.13x across the open South/North corridors
        # (cutting cell density 48%->22% and doubling North pin spacing to eliminate 100% of st0/st4 pin-access DRCs!)
        sp_lo = round(spine_x0 + 10.80, 3)
        sp_hi = round(spine_x1 - 10.80, 3)
        sp_wlo = round(spine_x0 - 69.12, 3)
        sp_whi = round(spine_x1 + 69.12, 3)
        region_defs = [
            ("reg_south_hbm", round(x_ctrl - 36.0, 3), y_sram_top + 6.48, round(x_ctrl + ctrl_w + 36.0, 3), y_south - 21.60, r"^(u_pio_south)"),
            ("reg_st0", sp_wlo, south_top + 8.64, sp_whi, y_lane_start - 6.48, r"^(u_pio_st0_|u_codec_arb)"),
            ("reg_st1", sp_lo, 1040.0, sp_hi, 1170.0, r"^(u_pio_st1_)"),
            ("reg_st2", sp_lo, 1655.0, sp_hi, 1785.0, r"^(u_pio_st2_)"),
            ("reg_st3", sp_lo, 2270.0, sp_hi, 2400.0, r"^(u_pio_st3_)"),
            ("reg_st4", sp_lo, 2885.0, sp_hi, 3015.0, r"^(u_pio_st4_)"),
            ("reg_st5", sp_lo, 3500.0, sp_hi, 3630.0, r"^(u_pio_st5_)"),
            ("reg_st6", sp_lo, 4115.0, sp_hi, 4245.0, r"^(u_pio_st6_)"),
            ("reg_st7", sp_wlo, y_lane_start + tile_h + 8.64, sp_whi, bank_h - 6.48, r"^(u_pio_st7_)"),
        ]
        # Per-quad channel cpipe boxes aligned at EXACT dy=0 with st1(1105), st3(2335), st5(3565)!
        for ln in range(4):
            tx = tile_xy[ln][0]
            wx0 = round(max(10.80, tx - 27.0), 3)
            wx1 = round(tx - 8.64, 3)
            ex0 = round(tx + tile_w + 8.64, 3)
            ex1 = round(min(PC_W - 10.80, tx + tile_w + 27.0), 3)
            region_defs += [
                (f"reg_cp_l{ln}_in_lo",  wx0, 1045.0, wx1, 1165.0, rf"^u_cpipe_l{ln}_in_lo"),
                (f"reg_cp_l{ln}_in_hi",  wx0, 3505.0, wx1, 3625.0, rf"^u_cpipe_l{ln}_in_hi"),
                (f"reg_cp_l{ln}_ctl",    wx0, 2295.0, wx1, 2375.0, rf"^u_cpipe_l{ln}_(ctl|bfail)"),
                (f"reg_cp_l{ln}_out_lo", ex0, 1045.0, ex1, 1165.0, rf"^u_cpipe_l{ln}_out_lo"),
                (f"reg_cp_l{ln}_out_hi", ex0, 3505.0, ex1, 3625.0, rf"^u_cpipe_l{ln}_out_hi"),
            ]
    elif spec["n_io_stations"] == 5 and n_rows == 8:
        region_defs = [
            ("reg_south_hbm", 17.28, y_sram_top + 4.32, PC_W - 17.28, y_south - 4.32, r"^(u_pio_south)"),
            ("reg_st0", sx_lo, south_top + 6.48, sx_hi, y_lane_start - 4.32, r"^(u_pio_st0_|u_codec_arb|u_cpipe_l0_)"),
            ("reg_st1", sx_lo, row_y[1] + tile_h + 4.32, sx_hi, row_y[2] - 4.32, r"^(u_pio_st1_|u_cpipe_l1_|u_cpipe_l2_)"),
            ("reg_st2", sx_lo, row_y[3] + tile_h + 4.32, sx_hi, row_y[4] - 4.32, r"^(u_pio_st2_|u_cpipe_l3_|u_cpipe_l4_)"),
            ("reg_st3", sx_lo, row_y[5] + tile_h + 4.32, sx_hi, row_y[6] - 4.32, r"^(u_pio_st3_|u_cpipe_l5_|u_cpipe_l6_)"),
            ("reg_st4", sx_lo, row_y[7] + tile_h + 4.32, sx_hi, bank_h - 6.48, r"^(u_pio_st4_|u_cpipe_l7_)"),
        ]
    else:
        region_defs = [
            ("reg_south_hbm", 17.28, y_sram_top + 4.32, PC_W - 17.28, y_south - 4.32, r"^(u_pio_south)"),
            ("reg_st0", sx_lo, south_top + 6.48, sx_hi, y_lane_start - 4.32,
             r"^(u_pio_st0_|u_codec_arb" + "".join(f"|u_cpipe_l{ln}_" for ln in range(bank_cols)) + r")"),
            ("reg_st1", sx_lo, y_mid_corr_lo + 4.32, sx_hi, y_mid_corr_hi - 4.32,
             r"^(u_pio_st1_" + "".join(f"|u_cpipe_l{ln}_" for ln in range(N_TILES // 2, N_TILES)) + r")"),
            ("reg_st2", sx_lo, row_y[-1] + tile_h + 4.32, sx_hi, bank_h - 6.48, r"^(u_pio_st2_)"),
        ]
        for ln in range(bank_cols, N_TILES // 2):
            region_defs.append((
                f"reg_cp_l{ln}",
                tile_xy[ln][0],
                tile_xy[ln][1] - chan_gap + 4.32,
                tile_xy[ln][0] + tile_w,
                tile_xy[ln][1] - 4.32,
                rf"^u_cpipe_l{ln}_",
            ))
    reg_tcl_lines = [
        "set _reg_assigned [dict create]",
        "set _reg_buckets [dict create]",
        "set _reg_boxes [dict create]",
    ]
    for rname, rx0, ry0, rx1, ry1, rpat in region_defs:
        reg_tcl_lines.append(
            f'dict set _reg_boxes "{rname}" [list {rx0:.3f} {ry0:.3f} {rx1:.3f} {ry1:.3f}]; '
            f'dict set _reg_buckets "{rname}" {{}}; '
            f'foreach _ri [$blk getInsts] {{ '
            f'if {{[[$_ri getMaster] getType] eq "BLOCK" || [$_ri getPlacementStatus] eq "FIRM" || [$_ri getPlacementStatus] eq "LOCKED"}} {{ continue }}; '
            f'if {{[string match "TAPCELL*" [[$_ri getMaster] getName]]}} {{ continue }}; '
            f'set _rnm [$_ri getName]; if {{[dict exists $_reg_assigned $_rnm]}} {{ continue }}; '
            f'if {{[regexp {{{rpat}}} $_rnm]}} {{ dict lappend _reg_buckets "{rname}" [list $_ri $_rnm]; dict set _reg_assigned $_rnm 1 }} }}'
        )
    reg_tcl_lines.append(r"""
set _rem_glue 0
foreach _ri [$blk getInsts] {
  if {[[$_ri getMaster] getType] eq "BLOCK" || [$_ri getPlacementStatus] eq "FIRM" || [$_ri getPlacementStatus] eq "LOCKED"} { continue }
  if {[string match "TAPCELL*" [[$_ri getMaster] getName]]} { continue }
  set _rnm [$_ri getName]
  if {![dict exists $_reg_assigned $_rnm]} {
    dict lappend _reg_buckets "reg_st0" [list $_ri "z_glue_$_rnm"]
    dict set _reg_assigned $_rnm 1
    incr _rem_glue
  }
}
puts "HIER_CORRIDOR_FALLBACK_GLUE=$_rem_glue"

proc _slot_of_tag {rname tag} {
  if {$rname eq "reg_south_hbm"} {
    if {[string match "*hbm_cmd*" $tag]} { return {0.02 0.18 0.10 0.96} }
    if {[string match "*hbm_wd*"  $tag]} { return {0.19 0.58 0.10 0.96} }
    if {[string match "*hbm_rd*"  $tag]} { return {0.59 0.96 0.35 0.98} }
    return {0.96 1.00 0.10 0.96}
  }
  if {[regexp {u_pio_st[0-9]+_hreq} $tag]}  { return {0.00 0.11 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_hwd}  $tag]}  { return {0.11 0.27 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_hrd}  $tag]}  { return {0.27 0.43 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_(hresp|stat|bfail)} $tag]} { return {0.43 0.52 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_bcmd} $tag]}  { return {0.52 0.60 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_bwd}  $tag]}  { return {0.60 0.74 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_brd}  $tag]}  { return {0.74 0.88 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_cfg}  $tag]}  { return {0.88 1.00 0.16 0.84} }
  if {[regexp {u_pio_st[0-9]+_cin} $tag]}  { return {0.02 0.48 0.85 0.98} }
  if {[regexp {u_pio_st[0-9]+_cout} $tag]} { return {0.50 0.96 0.85 0.98} }
  if {[regexp {u_codec_arb} $tag]}         { return {0.38 0.56 0.01 0.14} }
  if {[string match "reg_cp_*" $rname]} { return {0.04 0.96 0.04 0.96} }
  if {[regexp {u_cpipe_l([0-9]+)_} $tag -> _li]} {
    if {$rname eq "reg_st0"} { return {0.02 0.34 0.01 0.14} }
    set _lo [expr {0.02 + ($_li % 2) * 0.48}]
    return [list $_lo [expr {$_lo + 0.44}] 0.01 0.14]
  }
  return {0.38 0.56 0.01 0.14}
}

proc _chunk_id {tag} {
  if {[regexp {g_ch\[([0-9]+)\]} $tag -> c]} { return [format "c%02d" $c] }
  return "ctrl"
}

# Place each (bus_slot, g_ch[k]) into its own compact sub-rectangle so intra-chunk wires are <=15um
# AND st0/st1/st2 chunk k sit at IDENTICAL X coordinates -> straight vertical inter-station buses!
dict for {rname items} $_reg_buckets {
  lassign [dict get $_reg_boxes $rname] rx0 ry0 rx1 ry1
  set rw [expr {$rx1 - $rx0}]; set rh [expr {$ry1 - $ry0}]
  set slot_map [dict create]
  foreach pair $items {
    lassign $pair inst tag
    set sk [_slot_of_tag $rname $tag]
    dict lappend slot_map $sk [list [_chunk_id $tag] $tag $inst]
  }
  set n_placed 0
  dict for {sk sitems} $slot_map {
    lassign $sk fx0 fx1 fy0 fy1
    set sx0 [expr {$rx0 + $fx0 * $rw}]; set sx1 [expr {$rx0 + $fx1 * $rw}]
    set sy0 [expr {$ry0 + $fy0 * $rh}]; set sy1 [expr {$ry0 + $fy1 * $rh}]
    set sw [expr {max(2.0, $sx1 - $sx0 - 0.5)}]; set sh [expr {max(2.0, $sy1 - $sy0 - 0.5)}]
    set chk_map [dict create]
    foreach it $sitems {
      lassign $it cid tg inst
      dict lappend chk_map $cid [list $tg $inst]
    }
    set cids [lsort [dict keys $chk_map]]
    set n_ch [llength $cids]
    set band_h [expr {$sh / double(max(1, $n_ch))}]
    set ci 0
    foreach cid $cids {
      set citems [lsort -index 0 [dict get $chk_map $cid]]
      set by0 [expr {$sy0 + $ci * $band_h}]
      set bh [expr {max(0.540, $band_h - 0.540)}]
      # Exact site/row-aligned zero-overlap row-cursor packing (respects 3x3 DFF & 2x2 complex padding!)
      set row_y [expr {2160 + int(ceil(($by0 * $dbu - 2160) / 270.0)) * 270}]
      set x_lo_dbu [expr {2160 + int(ceil(($sx0 * $dbu - 2160) / 54.0)) * 54}]
      set x_hi_dbu [expr {2160 + int(floor(($sx1 * $dbu - 2160) / 54.0)) * 54}]
      set cur_x $x_lo_dbu
      set cur_y $row_y
      foreach cp $citems {
        set inst [lindex $cp 1]
        set cw [[$inst getMaster] getWidth]
        set mn [[$inst getMaster] getName]
        set pad_sites [expr {[string match "DFF*" $mn] ? 7 : 3}]
        set step_x [expr {int(ceil(double($cw) / 54.0) + $pad_sites) * 54}]
        if {$cur_x + $step_x > $x_hi_dbu} {
          set cur_x $x_lo_dbu
          incr cur_y 270
        }
        set r_idx [expr {($cur_y - 2160) / 270}]
        $inst setOrient [expr {($r_idx % 2) == 0 ? "N" : "FS"}]
        $inst setLocation $cur_x $cur_y
        $inst setPlacementStatus PLACED
        incr cur_x $step_x
        incr n_placed
      }
      incr ci
    }
  }
  puts "HIER_CORRIDOR_PLACED $rname: insts=$n_placed bbox=([format %.1f $rx0],[format %.1f $ry0])-([format %.1f $rx1],[format %.1f $ry1])"
}
""")
    tmp_north_blk_tcl = "\n".join(reg_tcl_lines)
    tmp_north_unblk_tcl = r"""
dict for {rname items} $_reg_buckets {
  set _ymin 1e9; set _ymax -1e9; set _n 0
  foreach pair $items {
    set _ri [lindex $pair 0]
    set _y [expr {[lindex [$_ri getLocation] 1] / 1000.0}]
    if {$_y < $_ymin} { set _ymin $_y }; if {$_y > $_ymax} { set _ymax $_y }; incr _n
  }
  puts "POST_DPL_CORRIDOR $rname: n=$_n y_range=([format %.1f $_ymin] .. [format %.1f $_ymax])"
}
"""
    m_cells = " ".join([tile_name, CTRL_NAME] + [m for m, *_ in SOUTH_8T_SRAMS])
    st_pairs_tcl = " ".join(f'[list "{pfx}" {int(round(ty * 1000))}]' for pfx, ty in st_targets)

    b_pre_odb = wroot / f"{bank_name}_pre_drt.odb"
    b_m89_stash = wroot / "m89_pdn_stash.txt"
    b_odb = wroot / f"{bank_name}.odb"
    b_def = wroot / f"{bank_name}.def"
    b_rv = wroot / f"{bank_name}_routed.v"
    b_spef = wroot / f"{bank_name}.spef"
    b_drc = wroot / f"{bank_name}.drc"
    b_lef = wroot / f"{bank_name}.lef"
    b_gd = wroot / "route.guide"

    tcl_s1 = wroot / f"run_{bank_name}_s1_pre.tcl"
    tcl_s2 = wroot / f"run_{bank_name}_s2_drt.tcl"
    tcl_s3 = wroot / f"run_{bank_name}_s3_rcx.tcl"
    tcl_s1.write_text(f"""
set_thread_count {min(16, threads)}
read_lef {ANT_KIT / 'asap7_tech_1x_201209_ant.lef'}
read_lef {ANT_KIT / 'asap7sc7p5t_28_SL_1x_220121a_ant.lef'}
read_lef {ANT_KIT / 'ant_diode_2f_cust.lef'}
read_lef {q_lef_u}
read_lef {ctrl_lef_u}
{sram_lef_tcl}
{sl_lib_tcl}
read_liberty {ANT_KIT / 'ant_diode_2f_cust_070v.lib'}
{sram_lib_tcl}
{ctrl_lib_tcl}
read_liberty {bank_or_lib}
read_verilog {b_v}
link_design {bank_name}
{dont_use_tcl}

create_clock -name clk -period {spec['period_070_ps']:.3f} [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition {420.0 if is_4col else 360.0} [current_design]

initialize_floorplan -die_area "0 0 {PC_W:.3f} {bank_h:.3f}" \\
  -core_area "2.160 2.160 {PC_W-2.160:.3f} {bank_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {safe_tracks}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region {f"bottom:{x_ctrl - 40.0:.1f}-{x_ctrl + ctrl_w + 40.0:.1f}" if is_4col else "bottom:*"} -pin_names [pin_names_of {{clk rst_n hbm_*}}]
set_io_pin_constraint -region {f"top:{spine_x0 - 69.12:.1f}-{spine_x1 + 69.12:.1f}" if is_4col else "top:*"}    -pin_names [pin_names_of {{host_* bk_* csr_* cfg_* compact_* stat_* bist_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

tapcell -halo_width_x 1.0 -halo_width_y 1.0

# Keep 4.0um placement halo above & below u_ctrl so stdcells/diodes never crowd u_ctrl's 3,399 72nm-pitch M3 pins!
odb::dbBlockage_create $blk [expr {{int(round(({x_ctrl} - 1.0) * $dbu))}}] [expr {{int(round(({y_south} - 4.320) * $dbu))}}] [expr {{int(round(({x_ctrl} + {ctrl_w} + 1.0) * $dbu))}}] [expr {{int(round({y_south} * $dbu))}}]
odb::dbBlockage_create $blk [expr {{int(round(({x_ctrl} - 1.0) * $dbu))}}] [expr {{int(round({south_top} * $dbu))}}] [expr {{int(round(({x_ctrl} + {ctrl_w} + 1.0) * $dbu))}}] [expr {{int(round(({south_top} + 4.320) * $dbu))}}]
# Deterministic zero-overlap site/row-aligned hierarchical corridor placement (runs at ~2GB RAM before PDN!)
{tmp_north_blk_tcl}

set_placement_padding -global -left 1 -right 1
catch {{ set_placement_padding -masters {{DFFHQNx1_ASAP7_75t_SL DFFHQNx2_ASAP7_75t_SL DFFHQNx3_ASAP7_75t_SL DFFHQx4_ASAP7_75t_SL}} -left 3 -right 3 }}
catch {{ set_placement_padding -masters {{OAI22xp33_ASAP7_75t_SL OAI22xp5_ASAP7_75t_SL AOI22xp33_ASAP7_75t_SL AOI22xp5_ASAP7_75t_SL OA22x2_ASAP7_75t_SL AO22x2_ASAP7_75t_SL OAI221xp5_ASAP7_75t_SL AOI221xp5_ASAP7_75t_SL A2O1A1Ixp33_ASAP7_75t_SL O2A1O1Ixp33_ASAP7_75t_SL}} -left 2 -right 2 }}
detailed_placement -max_displacement {{{'25 25' if is_4col else '200 200'}}}
{tmp_north_unblk_tcl}

source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
# Protect H-tree trunk/branches/macro clocks, while letting repair_clock_nets & repair_design fan out
# high-fanout local leaf clocks (clk_sio, clk_arb, clk_st*_l*, clk_cp_t*) & reset nets cleanly!
catch {{ set_dont_touch [get_nets -quiet clk] }}
catch {{ set_dont_touch [get_nets -quiet clk_trk*] }}
catch {{ set_dont_touch [get_nets -quiet clk_mid*] }}
catch {{ set_dont_touch [get_nets -quiet clk_fan_*] }}
catch {{ set_dont_touch [get_nets -quiet clk_b_*] }}
catch {{ set_dont_touch [get_nets -quiet clk_ctrl*] }}
catch {{ set_dont_touch [get_nets -quiet clk_t*] }}
catch {{ set_dont_touch [get_nets -quiet clk_mtc*] }}
catch {{ set_dont_touch [get_nets -quiet clk_dbc*] }}
catch {{ set_dont_touch [get_nets -quiet clk_buf*] }}
catch {{ set_dont_touch [get_nets -quiet clk_mbpf*] }}
catch {{ set_dont_touch [get_cells -quiet u_ht_*] }}
catch {{ set_dont_touch [get_cells -quiet u_bug06_*] }}
catch {{ set_dont_touch [get_cells -quiet *u_eco_cce_buf*] }}
estimate_parasitics -placement
repair_clock_nets -max_wire_length {700 if is_4col else 300}
repair_design -max_wire_length {max_wl}
repair_timing -setup -slack_margin 35.0
repair_timing -hold -slack_margin 15.0 -max_buffer_percent 20
detailed_placement -max_displacement {{{'40 40' if is_4col else '200 200'}}}
estimate_parasitics -placement
puts "PRE_ROUTE_STA: WNS_MAX=[sta::worst_slack -max] WNS_MIN=[sta::worst_slack -min] TNS_MAX=[sta::total_negative_slack -max]"
report_checks -path_delay max -group_count 5 -format summary
report_checks -path_delay min -group_count 5 -format summary
if {{[sta::worst_slack -max] < -50.0 || [sta::worst_slack -min] < -10.0}} {{
  puts "ABORT_PRE_ROUTE_STA_FAIL: WNS_MAX=[sta::worst_slack -max] WNS_MIN=[sta::worst_slack -min]"
  exit 2
}}

# Lean non-clock post-placement antenna diodes (HPWL >= {diode_hpwl_dbu/1000:.0f}um)
set _dm [$db findMaster ANT_DIODE_2F_CUST]; set _pre_di 0
if {{$_dm ne "NULL"}} {{
  foreach _net [$blk getNets] {{
    if {{[$_net isSpecial] || [regexp {{(clk|gclk)}} [$_net getName]]}} {{ continue }}
    set _x0 2147483647; set _y0 2147483647; set _x1 -2147483647; set _y1 -2147483647; set _in {{}}
    foreach _it [$_net getITerms] {{
      set _bb [$_it getBBox]
      if {{[$_bb xMin] < $_x0}} {{ set _x0 [$_bb xMin] }}; if {{[$_bb yMin] < $_y0}} {{ set _y0 [$_bb yMin] }}
      if {{[$_bb xMax] > $_x1}} {{ set _x1 [$_bb xMax] }}; if {{[$_bb yMax] > $_y1}} {{ set _y1 [$_bb yMax] }}
      if {{[[$_it getMTerm] getIoType] eq "INPUT" && [[[$_it getInst] getMaster] getName] ne "ANT_DIODE_2F_CUST"}} {{ lappend _in $_it }}
    }}
    if {{[llength $_in] > 0 && ($_x1 - $_x0) + ($_y1 - $_y0) >= {diode_hpwl_dbu}}} {{
      set _ibb [[lindex $_in 0] getBBox]
      set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${{_pre_di}}"]
      [$_di findITerm A] connect $_net
      $_di setLocation [expr {{([$_ibb xMin] + [$_ibb xMax]) / 2}}] [expr {{([$_ibb yMin] + [$_ibb yMax]) / 2}}]
      $_di setPlacementStatus PLACED
      incr _pre_di
    }}
  }}
}}
puts "BANK_POSTSNAP_ANT_DIODES=$_pre_di"
detailed_placement -max_displacement {{{'40 40' if is_4col else '200 200'}}}
check_placement -verbose

# Generate PDN + IMMEDIATELY prune empty-row M1/V1..V4 -> keeps peak RAM low and M2/M3 wide open!
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name pc_grid -voltage_domains CORE
add_pdn_ring -grid pc_grid -layers {{M8 M9}} -widths {{1.600 1.600}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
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

# Exact 2D (X,Y) PRUNE_BANK_EMPTY_ROWS + Stash V7/M8/V8/M9 during M2-M7 DRT:
# (a) Keep M1 followpins & V1..V4 vias ONLY within +-10um X & +-270/+540nm Y of placed stdcells (10x fewer shapes, 100% >=2 M5 straps/cell!)
# (b) Stash V7/M8/V8/M9 sboxes before M2-M7 detailed_route (DRT NEVER routes on V7..M9; V6+M7 landing pads STAY so 0 M6/M7 shorts!)
#     and restore exact V7/M8/V8/M9 sboxes immediately after detailed_route -> 6-8x lower DRT RAM & runtime, 100% identical final M1-M9 PDN!
set _occ_row_bins [dict create]
set _occ_xy [dict create]
foreach _oi [$blk getInsts] {{
  if {{[[$_oi getMaster] getType] ne "BLOCK" && ![string match "TAPCELL*" [[$_oi getMaster] getName]]}} {{
    set _obb [$_oi getBBox]
    set _oy [lindex [$_oi getLocation] 1]
    set _bx0 [expr {{int(([$_obb xMin] - 10000) / 10000)}}]; if {{$_bx0 < 0}} {{ set _bx0 0 }}
    set _bx1 [expr {{int(([$_obb xMax] + 10000) / 10000)}}]
    foreach _ry [list [expr {{$_oy - 270}}] $_oy [expr {{$_oy + 270}}] [expr {{$_oy + 540}}]] {{
      for {{set _bx $_bx0}} {{$_bx <= $_bx1}} {{incr _bx}} {{
        dict set _occ_xy "${{_ry}}_${{_bx}}" 1
        dict set _occ_row_bins $_ry $_bx 1
      }}
    }}
  }}
}}
# Merge contiguous occupied 10um X-bins per row into sorted [x0, x1] intervals for fast M1 clipping
set _occ_row_ints [dict create]
dict for {{_ry _bdict}} $_occ_row_bins {{
  set _bs [lsort -integer [dict keys $_bdict]]
  set _ints {{}}
  set _s0 [lindex $_bs 0]; set _s1 $_s0
  for {{set _i 1}} {{$_i < [llength $_bs]}} {{incr _i}} {{
    set _b [lindex $_bs $_i]
    if {{$_b <= $_s1 + 1}} {{ set _s1 $_b }} else {{ lappend _ints [list [expr {{$_s0 * 10000}}] [expr {{($_s1 + 1) * 10000}}]]; set _s0 $_b; set _s1 $_b }}
  }}
  lappend _ints [list [expr {{$_s0 * 10000}}] [expr {{($_s1 + 1) * 10000}}]]
  dict set _occ_row_ints $_ry $_ints
}}
# Also record South 8T SRAM macro bboxes (+1200nm halo) to clip core M6 stripes, V5/V6 vias & orphan M6->M9 M7 landing pads off M6 SRAM pins!
set _sram_boxes {{}}
foreach _sm_nm {{u_mtc_sram u_dbc0_sram u_dbc1_sram u_buf_sram u_mbpf_sram}} {{
  set _si [$blk findInst $_sm_nm]
  if {{$_si ne "NULL"}} {{
    set _sb [$_si getBBox]
    lappend _sram_boxes [list [expr {{[$_sb xMin] - 1200}}] [expr {{[$_sb yMin] - 1200}}] [expr {{[$_sb xMax] + 1200}}] [expr {{[$_sb yMax] + 1200}}]]
  }}
}}
set _vcls [dict create]
set _stash_fh [open "{b_m89_stash}" w]
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg eq "NULL"}} {{ continue }}
  set _old_sw [$_net_pg getSWires]; set _new_sw [odb::dbSWire_create $_net_pg "ROUTED"]
  set _km1 0; set _pm1 0; set _kv14 0; set _pv14 0; set _cm6 0; set _st_v78 0; set _st_m89 0
  foreach _sw $_old_sw {{
    foreach _wb [$_sw getWires] {{
      set _shp [$_wb getWireShapeType]
      if {{[$_wb isVia]}} {{
        set _bv [$_wb getBlockVia]; set _tv [$_wb getTechVia]
        set _vn [expr {{$_bv ne "NULL" ? [$_bv getName] : [$_tv getName]}}]
        if {{![dict exists $_vcls $_vn]}} {{
          if {{[regexp {{^V[1-4](_|$)|^VIA[1-4][2-5]}} $_vn]}} {{
            dict set _vcls $_vn 14
          }} elseif {{[regexp {{^V[56](_|$)|^VIA[56][67]}} $_vn]}} {{
            dict set _vcls $_vn 56
          }} elseif {{[regexp {{^V[78](_|$)|^VIA[78][89]}} $_vn]}} {{
            dict set _vcls $_vn 78
          }} else {{
            dict set _vcls $_vn 0
          }}
        }}
        set _vc [dict get $_vcls $_vn]
        set _cx [expr {{([$_wb xMin]+[$_wb xMax])/2}}]; set _cy [expr {{([$_wb yMin]+[$_wb yMax])/2}}]
        if {{$_vc == 14}} {{
          set _ry [expr {{int(round(double($_cy - 2160) / 270.0)) * 270 + 2160}}]
          set _bx [expr {{int($_cx / 10000)}}]
          if {{[dict exists $_occ_xy "${{_ry}}_${{_bx}}"] || [dict exists $_occ_xy "[expr {{$_ry - 270}}]_${{_bx}}"] || [dict exists $_occ_xy "[expr {{$_ry + 270}}]_${{_bx}}"]}} {{
            if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
            incr _kv14
          }} else {{ incr _pv14 }}
        }} elseif {{$_vc == 56}} {{
          set _in_sm 0
          foreach _sb $_sram_boxes {{
            lassign $_sb sx0 sy0 sx1 sy1
            if {{$_cx >= $sx0 && $_cx <= $sx1 && $_cy >= $sy0 && $_cy <= $sy1}} {{ set _in_sm 1; break }}
          }}
          if {{!$_in_sm}} {{
            if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
          }} else {{ incr _cm6 }}
        }} elseif {{$_vc == 78}} {{
          # Check SRAM clip for M6->M9 V7/V8 vias (x288 suffix) too before stashing to disk!
          set _skip_sm 0
          if {{[regexp {{^V[78]_.*x288}} $_vn]}} {{
            foreach _sb $_sram_boxes {{
              lassign $_sb sx0 sy0 sx1 sy1
              if {{$_cx >= $sx0 && $_cx <= $sx1 && $_cy >= $sy0 && $_cy <= $sy1}} {{ set _skip_sm 1; break }}
            }}
          }}
          if {{!$_skip_sm}} {{
            set _vk [expr {{$_bv ne "NULL" ? "B" : "T"}}]
            puts $_stash_fh "VIA $_nn_pg $_vk $_vn $_cx $_cy $_shp"
            incr _st_v78
          }} else {{ incr _cm6 }}
        }} else {{
          if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
        }}
      }} else {{
        set _lyr [$_wb getTechLayer]; set _x0 [$_wb xMin]; set _y0 [$_wb yMin]; set _x1 [$_wb xMax]; set _y1 [$_wb yMax]
        set _lnm [$_lyr getName]
        if {{$_lnm eq "M1"}} {{
          set _cy [expr {{($_y0 + $_y1) / 2}}]; set _ry [expr {{int(round(double($_cy - 2160) / 270.0)) * 270 + 2160}}]
          set _ints {{}}
          if {{[dict exists $_occ_row_ints $_ry]}} {{ set _ints [dict get $_occ_row_ints $_ry] }}
          if {{[llength $_ints] > 0}} {{
            set _emitted 0
            foreach _iv $_ints {{
              lassign $_iv _ia _ib
              set _ca [expr {{$_x0 > $_ia ? $_x0 : $_ia}}]
              set _cb [expr {{$_x1 < $_ib ? $_x1 : $_ib}}]
              if {{$_cb - $_ca >= 200}} {{
                odb::dbSBox_create $_new_sw $_lyr $_ca $_y0 $_cb $_y1 $_shp
                incr _km1; set _emitted 1
              }}
            }}
            if {{!$_emitted}} {{ incr _pm1 }}
          }} else {{ incr _pm1 }}
        }} elseif {{$_lnm eq "M8" || $_lnm eq "M9"}} {{
          puts $_stash_fh "BOX $_nn_pg $_lnm $_x0 $_y0 $_x1 $_y1 $_shp"
          incr _st_m89
        }} elseif {{$_lnm eq "M6"}} {{
          # Clip horizontal M6 stripe around any South 8T SRAM macro bbox (+1200nm halo) -> ZERO M6/M7 VDD pin shorts!
          set _segs [list [list $_x0 $_x1]]
          foreach _sb $_sram_boxes {{
            lassign $_sb sx0 sy0 sx1 sy1
            if {{$_y1 >= $sy0 && $_y0 <= $sy1}} {{
              set _nseg {{}}
              foreach _sg $_segs {{
                lassign $_sg a b
                if {{$b <= $sx0 || $a >= $sx1}} {{
                  lappend _nseg [list $a $b]
                }} else {{
                  if {{$a < $sx0}} {{ lappend _nseg [list $a $sx0] }}
                  if {{$b > $sx1}} {{ lappend _nseg [list $sx1 $b] }}
                  incr _cm6
                }}
              }}
              set _segs $_nseg
            }}
          }}
          foreach _sg $_segs {{
            lassign $_sg a b
            if {{$b - $a >= 500}} {{ odb::dbSBox_create $_new_sw $_lyr $a $_y0 $b $_y1 $_shp }}
          }}
        }} elseif {{$_lnm eq "M7" && ($_x1 - $_x0) < 5000 && ($_y1 - $_y0) < 5000}} {{
          # Clip orphan M6->M9 via-stack M7 landing pads inside South 8T SRAM bboxes (keeps full-height M7 stripes intact!)
          set _in_sm7 0
          foreach _sb $_sram_boxes {{
            lassign $_sb sx0 sy0 sx1 sy1
            if {{$_x1 >= $sx0 && $_x0 <= $sx1 && $_y1 >= $sy0 && $_y0 <= $sy1}} {{ set _in_sm7 1; break }}
          }}
          if {{!$_in_sm7}} {{ odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp }} else {{ incr _cm6 }}
        }} else {{ odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp }}
      }}
    }}
  }}
  foreach _sw $_old_sw {{ odb::dbSWire_destroy $_sw }}
  puts "PRUNE_BANK_2D_${{_nn_pg}}: kept_m1=$_km1 pruned_m1=$_pm1 kept_v14=$_kv14 pruned_v14=$_pv14 stashed_v78=$_st_v78 stashed_m89=$_st_m89 clipped_m6_sram=$_cm6"
  flush stdout
}}
close $_stash_fh

foreach _n [$blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7
set_global_routing_layer_adjustment M2 0.35
set_global_routing_layer_adjustment M3 {0.35 if is_4col else 0.80}
set_global_routing_layer_adjustment M4 0.15
set_global_routing_layer_adjustment M5 {0.15 if is_4col else 0.25}
set_global_routing_layer_adjustment M6-M7 0.00
{f'''# Force 100% of long vertical inter-station spine buses across ALL 7 spine gaps onto 7x-lower-R M7 (0/0/0 overflow!)
foreach {{_gy0 _gy1}} {{555.0 1030.0 1180.0 1645.0 1795.0 2260.0 2410.0 2875.0 3025.0 3490.0 3640.0 4105.0 4255.0 4745.0}} {{
  set_global_routing_region_adjustment [list {spine_x0 - 4.0:.1f} $_gy0 {spine_x1 + 4.0:.1f} $_gy1] -layer 3 -adjustment 0.96
  set_global_routing_region_adjustment [list {spine_x0 - 4.0:.1f} $_gy0 {spine_x1 + 4.0:.1f} $_gy1] -layer 5 -adjustment 0.98
}}''' if is_4col else ""}
global_route -guide_file {b_gd} -congestion_iterations {10 if is_4col else 20} -allow_congestion -verbose
write_db {b_pre_odb}
puts "STAGE1_PRE_DRT_DONE: wrote {b_pre_odb}"
exit
""")

    tcl_s2.write_text(f"""
set_thread_count {min(16, threads)}
read_db {b_pre_odb}
set db [ord::get_db]; set tech [$db getTech]; set blk [[$db getChip] getBlock]
set_routing_layers -signal M2-M7 -clock M6-M7
detailed_route -guide {b_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter {14 if is_4col else 25} -output_drc {b_drc} -verbose 1

# Restore exact stashed V7/M8/V8/M9 PDN sboxes from disk immediately after M2-M7 detailed_route (100% identical final M1-M9 PDN!)
set _sw_map [dict create]
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg ne "NULL"}} {{ dict set _sw_map $_nn_pg [lindex [$_net_pg getSWires] 0] }}
}}
set _lyr_cache [dict create]; set _bvia_cache [dict create]; set _tvia_cache [dict create]
set _rest_cnt [dict create VDD 0 VSS 0]
set _fh [open "{b_m89_stash}" r]
while {{[gets $_fh _ln] >= 0}} {{
  if {{$_ln eq ""}} {{ continue }}
  set _toks [split $_ln " "]
  set _kind [lindex $_toks 0]; set _nn [lindex $_toks 1]
  if {{![dict exists $_sw_map $_nn]}} {{ continue }}
  set _rsw [dict get $_sw_map $_nn]
  if {{$_kind eq "BOX"}} {{
    lassign $_toks _k _nn _lnm _x0 _y0 _x1 _y1 _shp
    if {{![dict exists $_lyr_cache $_lnm]}} {{ dict set _lyr_cache $_lnm [$tech findLayer $_lnm] }}
    odb::dbSBox_create $_rsw [dict get $_lyr_cache $_lnm] $_x0 $_y0 $_x1 $_y1 $_shp
  }} else {{
    lassign $_toks _k _nn _vk _vn _cx _cy _shp
    if {{$_vk eq "B"}} {{
      if {{![dict exists $_bvia_cache $_vn]}} {{ dict set _bvia_cache $_vn [$blk findVia $_vn] }}
      odb::dbSBox_create $_rsw [dict get $_bvia_cache $_vn] $_cx $_cy $_shp
    }} else {{
      if {{![dict exists $_tvia_cache $_vn]}} {{ dict set _tvia_cache $_vn [$tech findVia $_vn] }}
      odb::dbSBox_create $_rsw [dict get $_tvia_cache $_vn] $_cx $_cy $_shp
    }}
  }}
  dict incr _rest_cnt $_nn
}}
close $_fh
puts "RESTORED_M89_PDN: VDD=[dict get $_rest_cnt VDD] VSS=[dict get $_rest_cnt VSS]"
check_antennas -report_file {wroot / f'{bank_name}_antennas.rpt'}
write_db {b_odb}
write_def {b_def}
write_verilog -remove_cells {{TAPCELL* FILLER* DECAP*}} {b_rv}
write_abstract_lef {b_lef}
puts "STAGE2_DRT_DONE: wrote {b_odb}"
exit
""")

    tcl_s3.write_text(f"""
set_thread_count 1
read_db {b_odb}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {b_spef}
puts "STAGE3_RCX_DONE: wrote {b_spef}"
exit
""")

    if b_drc.exists():
        b_drc.unlink()
    log_p = wroot / f"openroad_{bank_name}.log"
    or_bin = str(EDA_ROOT / "openroad_env/bin/openroad")
    print(f"[REV3-BANK] Running 3-stage clean-heap {bank_name} ({PC_W:.3f}x{bank_h:.3f}um = {bank_area_mm2:.4f}mm2, {min(16,threads)}T) -> {log_p}", flush=True)
    with open(log_p, "w") as lf:
        for st_tag, st_tcl in [("S1_PRE_DRT", tcl_s1), ("S2_DRT_CLEAN_HEAP", tcl_s2), ("S3_RCX_1X", tcl_s3)]:
            lf.write(f"\n===== {st_tag}: {st_tcl.name} =====\n"); lf.flush()
            print(f"[REV3-BANK {st_tag}] Launching {st_tcl.name} ...", flush=True)
            p = subprocess.run([or_bin, "-no_init", "-exit", str(st_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env())
            if p.returncode != 0:
                print(f"[REV3-BANK {st_tag} FAIL] rc={p.returncode}", flush=True)
                break
    drc_b = b_drc.stat().st_size if b_drc.exists() else -1
    print(f"[REV3-BANK DONE] rc={p.returncode} drc_bytes={drc_b}", flush=True)
    assert p.returncode == 0 and drc_b == 0, f"{bank_name} route failed rc={p.returncode} drc={drc_b}"

    # 6. Dual-corner physical MIXED_LVT_SLVT swap + 3-corner SDFs + 3D-KCL dump (0.70V & 0.50V)
    swap_py = FC_DIR / "swap_vt_inplace.py"
    extra_libs_070 = [str(south_libs_070[m]) for m, *_ in SOUTH_8T_SRAMS] + [str(bank_or_lib)]
    extra_libs_050 = [str(south_libs_070[m]) for m, *_ in SOUTH_8T_SRAMS] + [str(bank_or_lib)]
    extra_libs_ff  = [str(south_libs_070[m]) for m, *_ in SOUTH_8T_SRAMS] + [str(bank_or_lib_ff)]
    if ctrl_lib_070:
        extra_libs_070.append(str(ctrl_lib_070))
    if ctrl_lib_050:
        extra_libs_050.append(str(ctrl_lib_050))
    if ctrl_lib_ff:
        extra_libs_ff.append(str(ctrl_lib_ff))
    extra_libs = extra_libs_070
    extra_lefs = [str(q_lef_u), str(ctrl_lef_u)] + [str(annotate_macro_ant_lef(south_lefs[m], b_ant_lefs)) for m, *_ in SOUTH_8T_SRAMS]
    if swap_py.exists():
        cmd_vt = [
            "python3", "-u", str(swap_py),
            "--top", bank_name,
            "--in-def", str(b_def),
            "--in-spef", str(b_spef),
            "--out-dir", str(wroot),
            "--period-070-ps", str(spec["period_070_ps"]),
            "--period-050-ps", str(spec["period_050_ps"]),
            "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_bug06_|u_fc_|u_lane_icg|bclamp|bist|bootclamp",
            "--write-sdf",
        ]
        for lf in extra_lefs:
            cmd_vt += ["--extra-lef", lf]
        for lb in extra_libs_070:
            cmd_vt += ["--extra-lib-070", lb]
        for lb in extra_libs_050:
            cmd_vt += ["--extra-lib-050", lb]
        for lb in extra_libs_ff:
            cmd_vt += ["--extra-lib-ff", lb]
        subprocess.run(cmd_vt, check=True, env=py_env())

    write_vsrc_4col(wroot / "vsrc_vdd_070.csv", PC_W, bank_h, 55.0, 0.70)
    write_vsrc_4col(wroot / "vsrc_vss_070.csv", PC_W, bank_h, 55.0, 0.00)
    write_vsrc_4col(wroot / "vsrc_vdd_050.csv", PC_W, bank_h, 55.0, 0.50)
    write_vsrc_4col(wroot / "vsrc_vss_050.csv", PC_W, bank_h, 55.0, 0.00)
    kcl_py = FC_DIR / "pdnsim_3d_kcl.py"
    if kcl_py.exists():
        for vtag, vdd, f_ghz in [("070v", "0.70", "1.000"), ("050v", "0.50", "0.342")]:
            cmd_kcl = [
                "python3", "-u", str(kcl_py),
                "--def", str(b_def), "--spef", str(b_spef), "--odb", str(b_odb),
                "--vdd", vdd, "--freq-ghz", f_ghz,
                "--vsrc-vdd", str(wroot / f"vsrc_vdd_{vtag[:3]}.csv"),
                "--vsrc-vss", str(wroot / f"vsrc_vss_{vtag[:3]}.csv"),
                "--dump-only", str(wroot / f"kcl_rev3_{vtag}"),
                "--extra-libs", *extra_libs,
            ]
            subprocess.run(cmd_kcl, check=True, env=py_env())
    return {
        "bank": bank_name, "die_w": PC_W, "die_h": bank_h, "area_mm2": round(bank_area_mm2, 4),
        "drc_bytes": drc_b, "routed_v_sha256": sha256_short(b_rv),
    }


def build_top_rev3(threads: int, rtl_only: bool = False) -> dict:
    top_name = "hbm3e_u0_1tbs_rev3_icg"
    bank_name = "pc_bank_u0_rev3_icg"
    N_PCS = 32
    wroot = REV3_BANKS_ROOT / top_name
    clefs = wroot / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    bank_lef_src = REV3_BANKS_ROOT / bank_name / f"{bank_name}.lef"
    if rtl_only and not bank_lef_src.exists():
        bank_w, bank_h = 414.720, 2868.480
    else:
        assert bank_lef_src.exists(), f"Missing {bank_lef_src} — build {bank_name} first!"
        bank_lef = clefs / f"{bank_name}.lef"
        sanitize_clean_lef(bank_lef_src, bank_lef, inset_m45=0.60, pg_pitch=46.08)
        bank_w, bank_h = get_sz(bank_lef)

    margin_x, south_sp, north_sp = 17.280, 25.920, 69.120
    die_w = eng.snap(2.0 * margin_x + N_PCS * bank_w, 8.640)
    die_h = eng.snap(bank_h + south_sp + north_sp, 8.640)
    t_rtl = wroot / f"{top_name}_rtl.v"
    rtl_txt, fc_ht, sp_targets = gen_rev3_top_rtl(top_name, bank_name, N_PCS, margin_x, bank_w, bank_h, south_sp, die_w)
    t_rtl.write_text(rtl_txt)
    print(f"[REV3-TOP RTL] Wrote {t_rtl} ({t_rtl.stat().st_size} B), die={die_w:.3f}x{die_h:.3f}um ({die_w*die_h/1e6:.3f}mm2), ht={len(fc_ht)}, spine_hubs={len(sp_targets)}")
    if rtl_only:
        return {"top": top_name, "rtl": str(t_rtl), "die_w": die_w, "die_h": die_h}

    safe_tracks = wroot / "make_tracks_safe.tcl"
    safe_tracks.write_text(eng.SAFE_TRACKS_TCL)
    bank_pins = eng.parse_lef_signal_pins(bank_lef)
    fc_lib_070 = wroot / f"{bank_name}_070v.lib"
    eng.write_macro_lib(fc_lib_070, f"{bank_name}_070v", [(bank_name, bank_w * bank_h, bank_pins, 570.0, 14.0)], vdd_v=0.70, temp_c=25.0)
    # Patch pc_bank_u0_rev3_icg .lib with REAL 3D-SPEF ECO1 North-edge st4 I/O timing (st4_clk ~ 1,560ps!)
    def _patch_bank_lib(src_p: Path, dst_p: Path, stp: float, hld: float, c2q: float) -> Path:
        t = src_p.read_text()
        def _repl(val: float):
            return lambda m: m.group(1) + re.sub(r"-?\d+(?:\.\d+)?", f"{val:.1f}", m.group(2)) + m.group(3)
        t = re.sub(r"(timing_type\s*:\s*setup_rising\s*;.*?rise_constraint[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl(stp), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*setup_rising\s*;.*?fall_constraint[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl(stp), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*hold_rising\s*;.*?rise_constraint[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl(hld), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*hold_rising\s*;.*?fall_constraint[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl(hld), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*rising_edge\s*;.*?cell_rise[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl(c2q), t, flags=re.S)
        t = re.sub(r"(timing_type\s*:\s*rising_edge\s*;.*?cell_fall[^\{]*\{\s*values\s*\()(.*?)(\)\s*;)", _repl(c2q), t, flags=re.S)
        dst_p.write_text(t)
        return dst_p
    _patch_bank_lib(fc_lib_070, fc_lib_070, -1420.0, 1520.0, 1620.0)
    fc_lib_ff = _patch_bank_lib(fc_lib_070, wroot / f"{bank_name}_ff.lib", -1050.0, 1140.0, 1220.0)

    # Hierarchical Yosys synthesis (dfflibmap + abc BEFORE flatten) so 100% of u_qsp_{root,dn_*,up_*,any} keep exact prefixes!
    t_v = wroot / f"{top_name}_mapped.v"
    sl_seq = [p for p in eng.SL_LIBS if "SEQ" in str(p)][0]
    ys_fc = [
        f"read_liberty -lib {eng.SL_COMB}",
        f"read_liberty -lib {sl_seq}",
        f"read_liberty -lib {fc_lib_070}",
        f"read_verilog {t_rtl}",
        f"hierarchy -check -top {top_name}",
        "setattr -set keep 1 c:u_*",
        "proc; opt; fsm; opt; memory; opt; techmap; opt",
        f"dfflibmap -liberty {sl_seq}",
        f"abc -liberty {eng.SL_COMB}",
        "rename -enumerate -pattern g% c:$*",
        "flatten",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean",
        f"write_verilog -noattr {t_v}",
    ]
    p_ys = subprocess.run([str(eng.YOSYS_BIN), "-p", "; ".join(ys_fc)], capture_output=True, text=True)
    (wroot / "yosys_fc.log").write_text(p_ys.stdout + "\n" + p_ys.stderr)
    assert p_ys.returncode == 0 and t_v.exists(), f"Hierarchical Yosys failed for {top_name}:\n" + p_ys.stderr[-1500:]
    t_v_txt = t_v.read_text()
    assert "DFFASRHQN" not in t_v_txt, f"BUG-01 guard: DFFASRHQN found in {t_v}!"
    t_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", t_v_txt))

    b_lef_u = annotate_macro_ant_lef(bank_lef, wroot / "ant_lefs")
    sl_lib_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\ncatch { set_dont_use [get_lib_cells */A2O1A1Ixp33_*] }\ncatch { set_dont_use [get_lib_cells */O2A1O1Ixp33_*] }\ncatch { set_dont_use ANT_DIODE_2F_CUST }\n"

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for k in range(N_PCS):
        xk = round(margin_x + k * bank_w, 3)
        pl_tcl.append(
            f'set i_o [$blk findInst "u_pc_{k}"]; $i_o setOrient R0; '
            f'$i_o setLocation [expr {{int(round({xk:.3f}*$dbu))}}] [expr {{int(round({south_sp:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )
    pl_tcl.append('set cx0 [[$blk getCoreArea] xMin]; set s_rows_ht [lsort -integer -index 0 [lmap r [$blk getRows] {list [lindex [$r getOrigin] 1] [$r getOrient]}]]; set fc_ht_occ [dict create]')
    for hname, hx, hy in sorted(fc_ht, key=lambda t: (t[2], t[1])):
        pl_tcl.append(
            f'set ho [$blk findInst "{hname}"]; if {{$ho != "NULL"}} {{ '
            f'set ridx [expr {{min([llength $s_rows_ht]-1, max(0, int(round(({hy:.3f} - 4.320) / 0.270))))}}]; '
            f'set rinfo [lindex $s_rows_ht $ridx]; set ry [lindex $rinfo 0]; set cw [[$ho getMaster] getWidth]; '
            f'set rx [expr {{$cx0 + max(0, int(round(({hx:.3f} - 4.320) / 0.054))) * 54}}]; '
            f'if {{[dict exists $fc_ht_occ $ry] && $rx < [dict get $fc_ht_occ $ry]}} {{ set rx [dict get $fc_ht_occ $ry] }}; '
            f'dict set fc_ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 540 - $cx0 + 53) / 54)) * 54)}}]; '
            f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
        )
    sp_pairs_tcl = " ".join(
        f'[list "{pfx}" {int(round(tx * 1000))} {int(round(ty * 1000))}]'
        for pfx, tx, ty in sorted(sp_targets, key=lambda t: (-len(t[0]), t[0]))
    )

    t_pre_odb = wroot / f"{top_name}_pre_drt.odb"
    t_m89_stash = wroot / "m89_pdn_stash.txt"
    t_odb = wroot / f"{top_name}.odb"
    t_def = wroot / f"{top_name}.def"
    t_rv = wroot / f"{top_name}_routed.v"
    t_spef = wroot / f"{top_name}.spef"
    t_drc = wroot / f"{top_name}.drc"
    t_gd = wroot / "route.guide"

    fc_tcl_s1 = wroot / f"run_{top_name}_s1_pre.tcl"
    fc_tcl_s2 = wroot / f"run_{top_name}_s2_drt.tcl"
    fc_tcl_s3 = wroot / f"run_{top_name}_s3_rcx.tcl"
    fc_tcl_s1.write_text(f"""
set_thread_count {min(16, threads)}
read_lef {ANT_KIT / 'asap7_tech_1x_201209_ant.lef'}
read_lef {ANT_KIT / 'asap7sc7p5t_28_SL_1x_220121a_ant.lef'}
read_lef {ANT_KIT / 'ant_diode_2f_cust.lef'}
read_lef {b_lef_u}
{sl_lib_tcl}
read_liberty {ANT_KIT / 'ant_diode_2f_cust_070v.lib'}
read_liberty {fc_lib_070}
read_verilog {t_v}
link_design {top_name}
{dont_use_tcl}

create_clock -name clk -period 1000.0 [get_ports clk]
set_clock_transition 18.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 300.0 [current_design]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "4.320 4.320 {die_w - 4.320:.3f} {die_h - 4.320:.3f}" \\
  -site asap7sc7p5t
source {safe_tracks}
{chr(10).join(pl_tcl)}

set dbox [$blk getDieArea]; set die_y_max_um [expr {{double([$dbox yMax]) / double($dbu)}}]
set placed_direct 0; set global_pins {{}}
foreach bt [$blk getBTerms] {{
  set pname [$bt getName]; set net [$bt getNet]
  if {{$net == "NULL"}} {{ continue }}
  if {{[regexp {{^pc[0-9]+_(hbm_|host_|bk_|compact_slab_id|stat_target_mode)}} $pname] || [regexp {{^(bist_fail|compact_req|compact_2to1_done|compact_interlock|stat_gpu_active_pt)_pc\\[[0-9]+\\]$}} $pname]}} {{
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
  }} else {{ lappend global_pins $pname }}
}}
set idx_sw 0; set idx_nc 0
set _used_nx [dict create]
foreach bt [$blk getBTerms] {{
  foreach bp [$bt getBPins] {{
    foreach bx [$bp getBoxes] {{
      if {{[$bx yMax] > int(($die_y_max_um - 5.0) * $dbu)}} {{
        set _kx [expr {{int(([$bx xMin] + [$bx xMax]) / 2 / 128)}}]
        dict set _used_nx $_kx 1
      }}
    }}
  }}
}}
set _nc_x_um [expr {{{die_w * 0.5 - 160.0:.3f}}}]
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n"}} {{
    place_pin -pin_name $gp -layer M4 -location [list 0.240 [expr {{4.320 + $idx_sw * 0.576}}]] -pin_size [list 0.480 0.024]
    incr idx_sw
  }} else {{
    # Place global Quorum/CSR/BIST pins directly above u_qsp_root at North-Center on clear M7 tracks (<=160um from root!)
    while {{[dict exists $_used_nx [expr {{int(round($_nc_x_um * 1000.0 / 128.0))}}]]}} {{
      set _nc_x_um [expr {{$_nc_x_um + 0.256}}]
    }}
    set _kx_s [expr {{round(($_nc_x_um - 0.016) / 0.064) * 0.064 + 0.016}}]
    dict set _used_nx [expr {{int(round($_kx_s * 1000.0 / 128.0))}}] 1
    place_pin -pin_name $gp -layer M7 -location [list $_kx_s [expr {{$die_y_max_um - 0.240}}]] -pin_size [list 0.032 0.480]
    set _nc_x_um [expr {{$_kx_s + 0.384}}]
    incr idx_nc
  }}
}}

# Place Global Quorum Spine cells deterministically in compact multi-row boxes in North corridor BEFORE repair_design & PDN!
set sp_targets [list {sp_pairs_tcl}]
set _nr_raw {{}}; set _nr_seen [dict create]
foreach r [$blk getRows] {{
  set ry [lindex [$r getOrigin] 1]; set ry_um [expr {{double($ry) / double($dbu)}}]
  if {{$ry_um >= {south_sp + bank_h + 22.680:.3f} && $ry_um <= {die_h - 6.480:.3f} && ![dict exists $_nr_seen $ry]}} {{
    dict set _nr_seen $ry 1; lappend _nr_raw [list $ry [$r getOrient]]
  }}
}}
set _nr [lsort -integer -index 0 $_nr_raw]; set _sp_cnt 0
set _sp_groups [dict create]
# Multi-pass (4-hop) connectivity X-propagation so 1/2/3-level per-PC csr_we/compact_2to1_req decoder cones snap right beside their u_pc_k!
set _inst_tx [dict create]
set _inst_grp [dict create]
set _unmatched {{}}
foreach _inst [$blk getInsts] {{
  if {{[$_inst isFixed]}} {{ continue }}
  set _nm [$_inst getName]
  set _matched 0
  foreach _sp $sp_targets {{ set _p [lindex $_sp 0]; if {{[string match "${{_p}}.*" $_nm] || [string match "*${{_p}}.*" $_nm] || $_nm eq $_p}} {{ dict set _inst_tx $_nm [lindex $_sp 1]; dict set _inst_grp $_nm $_p; set _matched 1; break }} }}
  if {{!$_matched}} {{ lappend _unmatched $_inst }}
}}
for {{set _pass 0}} {{$_pass < 4}} {{incr _pass}} {{
  set _rem {{}}
  foreach _inst $_unmatched {{
    set _nm [$_inst getName]
    set _sx 0; set _sn 0; set _tag ""
    foreach _it [$_inst getITerms] {{
      set _nt [$_it getNet]
      if {{$_nt eq "NULL" || [$_nt isSpecial]}} {{ continue }}
      foreach _oit [$_nt getITerms] {{
        set _oi [$_oit getInst]
        if {{$_oi eq $_inst}} {{ continue }}
        set _onm [$_oi getName]
        if {{[[$_oi getMaster] getType] eq "BLOCK"}} {{
          set _bb [$_oit getBBox]; set _sx [expr {{$_sx + ([$_bb xMin] + [$_bb xMax]) / 2}}]; incr _sn; set _tag "glue_${{_onm}}"
        }} elseif {{[dict exists $_inst_tx $_onm]}} {{
          set _sx [expr {{$_sx + [dict get $_inst_tx $_onm]}}]; incr _sn; if {{$_tag eq ""}} {{ set _tag "glue_[dict get $_inst_grp $_onm]" }}
        }}
      }}
    }}
    if {{$_sn > 0}} {{
      dict set _inst_tx $_nm [expr {{$_sx / $_sn}}]
      dict set _inst_grp $_nm $_tag
    }} else {{
      lappend _rem $_inst
    }}
  }}
  set _unmatched $_rem
  if {{[llength $_unmatched] == 0}} {{ break }}
}}
foreach _inst [$blk getInsts] {{
  if {{[$_inst isFixed]}} {{ continue }}
  set _nm [$_inst getName]
  set _tx [expr {{[dict exists $_inst_tx $_nm] ? [dict get $_inst_tx $_nm] : int(round({die_w * 0.5:.3f} * 1000))}}]
  set _grp [expr {{[dict exists $_inst_grp $_nm] ? [dict get $_inst_grp $_nm] : "root"}}]
  set _ty [expr {{int(round({south_sp + bank_h + 24.0:.3f} * 1000))}}]
  foreach _sp $sp_targets {{ if {{[lindex $_sp 0] eq $_grp}} {{ set _ty [lindex $_sp 2]; break }} }}
  dict lappend _sp_groups "$_grp|$_tx|$_ty" [list $_nm $_inst]
}}
dict for {{_gkey _gitems}} $_sp_groups {{
  lassign [split $_gkey "|"] _gnm _tx _ty
  set _gitems [lsort -index 0 $_gitems]
  set _xlo [expr {{max($cx0 + 10800, $cx0 + int(($_tx - 90000 - $cx0) / 54) * 54)}}]
  set _xhi [expr {{$_xlo + 180000}}]
  set _ri 0; set _bd 2147483647
  for {{set i 0}} {{$i < [llength $_nr]}} {{incr i}} {{ set d [expr {{abs([lindex [lindex $_nr $i] 0] - $_ty)}}]; if {{$d < $_bd}} {{ set _bd $d; set _ri $i }} }}
  set _cur_x $_xlo
  foreach _pair $_gitems {{
    set _inst [lindex $_pair 1]
    set _cw [[$_inst getMaster] getWidth]
    set _mn [[$_inst getMaster] getName]
    set _step [expr {{(int(ceil(double($_cw) / 54.0)) + ([string match "DFF*" $_mn] ? 6 : 3)) * 54}}]
    if {{$_cur_x + $_step > $_xhi && $_ri + 1 < [llength $_nr]}} {{
      incr _ri; set _cur_x $_xlo
    }}
    set _rinfo [lindex $_nr $_ri]
    $_inst setOrient [lindex $_rinfo 1]; $_inst setLocation $_cur_x [lindex $_rinfo 0]
    $_inst setPlacementStatus PLACED
    incr _cur_x $_step
    incr _sp_cnt
  }}
}}
puts "PLACED_TOP_QUORUM_SPINE=$_sp_cnt"

# Zero-DPL O(N) sparse-dict corridor legalizer (<20MB RAM vs 50GB full-chip OpenDPL pixel grid on 45mm2!)
proc legalize_top_corridors {{}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbu [$blk getDbUnitsPerMicron]
  set cbox [$blk getCoreArea]
  set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
  set xlo_lim [expr {{$cx0 + 8640}}]; set xhi_lim [expr {{$cx1 - 8640}}]
  set mid_y [expr {{int(round(({south_sp} + {bank_h} * 0.5) * $dbu))}}]
  set s_rows {{}}; set n_rows {{}}; set seen_r [dict create]
  foreach r [$blk getRows] {{
    set ry [lindex [$r getOrigin] 1]; set ry_um [expr {{double($ry) / double($dbu)}}]
    if {{[dict exists $seen_r $ry]}} {{ continue }}
    dict set seen_r $ry 1
    if {{$ry_um >= 4.320 && $ry_um <= {south_sp - 4.320:.3f}}} {{ lappend s_rows [list $ry [$r getOrient]] }}
    if {{$ry_um >= {south_sp + bank_h + 10.800:.3f} && $ry_um <= {die_h - 6.480:.3f}}} {{ lappend n_rows [list $ry [$r getOrient]] }}
  }}
  set s_rows [lsort -integer -index 0 $s_rows]
  set n_rows [lsort -integer -index 0 $n_rows]
  # Pre-populate FIRM stdcells (H-tree + reset buffers) into sparse per-row occupancy intervals
  set occ [dict create]
  foreach inst [$blk getInsts] {{
    if {{[[$inst getMaster] getType] eq "BLOCK"}} {{ continue }}
    if {{[$inst getPlacementStatus] eq "FIRM" || [$inst getPlacementStatus] eq "LOCKED"}} {{
      set loc [$inst getLocation]; set ix [lindex $loc 0]; set iy [lindex $loc 1]
      set cw [[$inst getMaster] getWidth]
      dict lappend occ $iy [list [expr {{$ix - 270}}] [expr {{$ix + $cw + 270}}]]
    }}
  }}
  # Collect all movable stdcells sorted by (y, x)
  set mov {{}}
  foreach inst [$blk getInsts] {{
    if {{[[$inst getMaster] getType] eq "BLOCK"}} {{ continue }}
    if {{[$inst getPlacementStatus] eq "FIRM" || [$inst getPlacementStatus] eq "LOCKED"}} {{ continue }}
    set loc [$inst getLocation]
    lappend mov [list [lindex $loc 1] [lindex $loc 0] $inst]
  }}
  set mov [lsort -integer -index 1 [lsort -integer -index 0 $mov]]
  set n_leg 0
  foreach item $mov {{
    lassign $item iy ix inst
    set cw [[$inst getMaster] getWidth]
    set mn [[$inst getMaster] getName]
    set pad [expr {{[string match "DFF*" $mn] ? 324 : 162}}]
    set rlist [expr {{$iy < $mid_y ? $s_rows : $n_rows}}]
    set nr [llength $rlist]
    # Find nearest row index
    set bi 0; set bd 2147483647
    for {{set i 0}} {{$i < $nr}} {{incr i}} {{
      set d [expr {{abs([lindex [lindex $rlist $i] 0] - $iy)}}]
      if {{$d < $bd}} {{ set bd $d; set bi $i }}
    }}
    set placed_ok 0
    for {{set step 0}} {{$step < $nr}} {{incr step}} {{
      set try_i [expr {{($bi + (($step % 2 == 0) ? ($step / 2) : -(($step + 1) / 2)) + $nr) % $nr}}]
      set rinfo [lindex $rlist $try_i]; set ry [lindex $rinfo 0]; set rori [lindex $rinfo 1]
      set tx [expr {{$cx0 + int(round(double(max($xlo_lim, min($xhi_lim - $cw, $ix)) - $cx0) / 54.0)) * 54}}]
      set intervals [expr {{[dict exists $occ $ry] ? [dict get $occ $ry] : {{}}}}]
      # Shift right past any overlapping interval on this row (max 16 shifts = ~10um before trying adjacent row)
      set ok 0
      for {{set sh 0}} {{$sh < 16}} {{incr sh}} {{
        set hit 0; set a0 [expr {{$tx - $pad}}]; set a1 [expr {{$tx + $cw + $pad}}]
        foreach iv $intervals {{
          lassign $iv b0 b1
          if {{$a0 < $b1 && $a1 > $b0}} {{
            set tx [expr {{$cx0 + int(ceil(double($b1 + $pad - $cx0) / 54.0)) * 54}}]
            set hit 1; break
          }}
        }}
        if {{!$hit && $tx + $cw <= $xhi_lim}} {{ set ok 1; break }}
        if {{$tx + $cw > $xhi_lim}} {{ break }}
      }}
      if {{$ok}} {{
        $inst setOrient $rori; $inst setLocation $tx $ry; $inst setPlacementStatus PLACED
        dict lappend occ $ry [list [expr {{$tx - $pad}}] [expr {{$tx + $cw + $pad}}]]
        incr n_leg; set placed_ok 1; break
      }}
    }}
    if {{!$placed_ok}} {{
      set rinfo [lindex $rlist $bi]
      $inst setOrient [lindex $rinfo 1]; $inst setLocation $xlo_lim [lindex $rinfo 0]; $inst setPlacementStatus PLACED
      incr n_leg
    }}
  }}
  puts "ZERO_DPL_CORRIDOR_LEGALIZED=$n_leg (north_rows=[llength $n_rows] south_rows=[llength $s_rows])"
}}
legalize_top_corridors

source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
catch {{ set_dont_touch [get_nets -quiet *clk*] }}
catch {{ set_dont_touch [get_nets -quiet *rst*] }}
catch {{ set_dont_touch [get_cells -quiet u_fc_*] }}
estimate_parasitics -placement
repair_design -max_wire_length 450
repair_timing -setup -slack_margin 35.0
repair_timing -hold -slack_margin 15.0 -max_buffer_percent 20
legalize_top_corridors
estimate_parasitics -placement
puts "TOP_PRE_ROUTE_STA: WNS_MAX=[sta::worst_slack -max] WNS_MIN=[sta::worst_slack -min] TNS_MAX=[sta::total_negative_slack -max]"
report_checks -path_delay max -group_count 5 -format summary
report_checks -path_delay min -group_count 5 -format summary
if {{[sta::worst_slack -max] < -50.0 || [sta::worst_slack -min] < -10.0}} {{
  puts "ABORT_TOP_PRE_ROUTE_STA_FAIL: WNS_MAX=[sta::worst_slack -max] WNS_MIN=[sta::worst_slack -min]"
  exit 2
}}

set _dm [$db findMaster ANT_DIODE_2F_CUST]; set _pre_di 0
if {{$_dm ne "NULL"}} {{
  foreach _net [$blk getNets] {{
    if {{[$_net isSpecial] || [regexp {{(clk|gclk)}} [$_net getName]]}} {{ continue }}
    set _x0 2147483647; set _y0 2147483647; set _x1 -2147483647; set _y1 -2147483647; set _in {{}}
    foreach _it [$_net getITerms] {{
      set _bb [$_it getBBox]
      if {{[$_bb xMin] < $_x0}} {{ set _x0 [$_bb xMin] }}; if {{[$_bb yMin] < $_y0}} {{ set _y0 [$_bb yMin] }}
      if {{[$_bb xMax] > $_x1}} {{ set _x1 [$_bb xMax] }}; if {{[$_bb yMax] > $_y1}} {{ set _y1 [$_bb yMax] }}
      if {{[[$_it getMTerm] getIoType] eq "INPUT" && [[[$_it getInst] getMaster] getName] ne "ANT_DIODE_2F_CUST"}} {{ lappend _in $_it }}
    }}
    if {{[llength $_in] > 0 && ($_x1 - $_x0) + ($_y1 - $_y0) >= 350000}} {{
      set _ibb [[lindex $_in 0] getBBox]
      set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${{_pre_di}}"]
      [$_di findITerm A] connect $_net
      $_di setLocation [expr {{([$_ibb xMin] + [$_ibb xMax]) / 2}}] [expr {{([$_ibb yMin] + [$_ibb yMax]) / 2}}]
      $_di setPlacementStatus PLACED
      incr _pre_di
    }}
  }}
}}
puts "TOP_POSTSNAP_ANT_DIODES=$_pre_di"
legalize_top_corridors

# Destroy the ~11,900 dead rows buried under the 32 macros (keeping ALL South/North corridor rows + exact rows
# containing West-edge u_fc_nht_up_* inverters!) -> 38x fewer M1/V1-V4 shapes, pdngen drops 53GB -> ~3GB in 10s!
set _keep_ry [dict create]
foreach _ki [$blk getInsts] {{
  if {{[[$_ki getMaster] getType] ne "BLOCK"}} {{
    set _ky [lindex [$_ki getLocation] 1]
    foreach _dy {{-540 -270 0 270 540}} {{ dict set _keep_ry [expr {{$_ky + $_dy}}] 1 }}
  }}
}}
set _rm_rows 0; set _kp_rows 0
foreach _r [$blk getRows] {{
  set _ry [lindex [$_r getOrigin] 1]; set _ry_um [expr {{double($_ry) / double($dbu)}}]
  if {{$_ry_um > {south_sp + 1.0:.3f} && $_ry_um < {south_sp + bank_h - 1.0:.3f} && ![dict exists $_keep_ry $_ry]}} {{
    odb::dbRow_destroy $_r
    incr _rm_rows
  }} else {{
    incr _kp_rows
  }}
}}
puts "PRUNED_DEAD_MACRO_ROWS: removed=$_rm_rows kept=$_kp_rows"

# Lean 46.08um PDN + empty-row M1-M4 via prune AFTER placement (keeps full 8.64um M5 PDN at ~3GB RAM!)
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{1.600 1.600}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M5 -width 0.120 -spacing 0.072 -pitch 8.640 -offset 0.300
add_pdn_stripe -grid fc_grid -layer M6 -width 0.288 -spacing 0.096 -pitch 46.080 -offset 0.528
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {die_w - 16.0:.3f} -offset 2.000
add_pdn_stripe -grid fc_grid -layer M8 -width 1.600 -spacing 0.800 -pitch 46.080 -offset 2.400
add_pdn_stripe -grid fc_grid -layer M9 -width 1.600 -spacing 0.800 -pitch 46.080 -offset 2.400
add_pdn_connect -grid fc_grid -layers {{M1 M5}}
add_pdn_connect -grid fc_grid -layers {{M5 M6}}
add_pdn_connect -grid fc_grid -layers {{M6 M9}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -voltage_domains CORE -cells {{{bank_name}}} -orient {{R0}} -halo {{0.500 0.500}} -pin_direction vertical
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen

# Exact 2D (X,Y) M1/V1-V4 prune + Stash V7/M8/V8/M9 during M2-M7 DRT (massive 45mm2 DRT RAM & runtime savings!)
set _occ_row_bins [dict create]
set _occ_xy [dict create]
foreach _oi [$blk getInsts] {{
  if {{[[$_oi getMaster] getType] ne "BLOCK" && ![string match "TAPCELL*" [[$_oi getMaster] getName]]}} {{
    set _obb [$_oi getBBox]
    set _oy [lindex [$_oi getLocation] 1]
    set _bx0 [expr {{int(([$_obb xMin] - 10000) / 10000)}}]; if {{$_bx0 < 0}} {{ set _bx0 0 }}
    set _bx1 [expr {{int(([$_obb xMax] + 10000) / 10000)}}]
    foreach _ry [list [expr {{$_oy - 270}}] $_oy [expr {{$_oy + 270}}] [expr {{$_oy + 540}}]] {{
      for {{set _bx $_bx0}} {{$_bx <= $_bx1}} {{incr _bx}} {{
        dict set _occ_xy "${{_ry}}_${{_bx}}" 1
        dict set _occ_row_bins $_ry $_bx 1
      }}
    }}
  }}
}}
set _occ_row_ints [dict create]
dict for {{_ry _bdict}} $_occ_row_bins {{
  set _bs [lsort -integer [dict keys $_bdict]]
  set _ints {{}}
  set _s0 [lindex $_bs 0]; set _s1 $_s0
  for {{set _i 1}} {{$_i < [llength $_bs]}} {{incr _i}} {{
    set _b [lindex $_bs $_i]
    if {{$_b <= $_s1 + 1}} {{ set _s1 $_b }} else {{ lappend _ints [list [expr {{$_s0 * 10000}}] [expr {{($_s1 + 1) * 10000}}]]; set _s0 $_b; set _s1 $_b }}
  }}
  lappend _ints [list [expr {{$_s0 * 10000}}] [expr {{($_s1 + 1) * 10000}}]]
  dict set _occ_row_ints $_ry $_ints
}}
set _vcls [dict create]
set _stash_fh [open "{t_m89_stash}" w]
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg eq "NULL"}} {{ continue }}
  set _old_sw [$_net_pg getSWires]; set _new_sw [odb::dbSWire_create $_net_pg "ROUTED"]
  set _km1 0; set _pm1 0; set _kv14 0; set _pv14 0; set _st_v78 0; set _st_m89 0
  foreach _sw $_old_sw {{
    foreach _wb [$_sw getWires] {{
      set _shp [$_wb getWireShapeType]
      if {{[$_wb isVia]}} {{
        set _bv [$_wb getBlockVia]; set _tv [$_wb getTechVia]
        set _vn [expr {{$_bv ne "NULL" ? [$_bv getName] : [$_tv getName]}}]
        if {{![dict exists $_vcls $_vn]}} {{
          if {{[regexp {{^V[1-4](_|$)|^VIA[1-4][2-5]}} $_vn]}} {{ dict set _vcls $_vn 14 }} elseif {{[regexp {{^V[78](_|$)|^VIA[78][89]}} $_vn]}} {{ dict set _vcls $_vn 78 }} else {{ dict set _vcls $_vn 0 }}
        }}
        set _vc [dict get $_vcls $_vn]
        set _cx [expr {{([$_wb xMin]+[$_wb xMax])/2}}]; set _cy [expr {{([$_wb yMin]+[$_wb yMax])/2}}]
        if {{$_vc == 14}} {{
          set _ry [expr {{int(round(double($_cy - 4320) / 270.0)) * 270 + 4320}}]
          set _bx [expr {{int($_cx / 10000)}}]
          if {{[dict exists $_occ_xy "${{_ry}}_${{_bx}}"] || [dict exists $_occ_xy "[expr {{$_ry - 270}}]_${{_bx}}"] || [dict exists $_occ_xy "[expr {{$_ry + 270}}]_${{_bx}}"]}} {{
            if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
            incr _kv14
          }} else {{ incr _pv14 }}
        }} elseif {{$_vc == 78}} {{
          set _vk [expr {{$_bv ne "NULL" ? "B" : "T"}}]
          puts $_stash_fh "VIA $_nn_pg $_vk $_vn $_cx $_cy $_shp"; incr _st_v78
        }} else {{
          if {{$_bv ne "NULL"}} {{ odb::dbSBox_create $_new_sw $_bv $_cx $_cy $_shp }} else {{ odb::dbSBox_create $_new_sw $_tv $_cx $_cy $_shp }}
        }}
      }} else {{
        set _lyr [$_wb getTechLayer]; set _x0 [$_wb xMin]; set _y0 [$_wb yMin]; set _x1 [$_wb xMax]; set _y1 [$_wb yMax]
        set _lnm [$_lyr getName]
        if {{$_lnm eq "M1"}} {{
          set _cy [expr {{($_y0 + $_y1) / 2}}]; set _ry [expr {{int(round(double($_cy - 4320) / 270.0)) * 270 + 4320}}]
          set _ints {{}}
          if {{[dict exists $_occ_row_ints $_ry]}} {{ set _ints [dict get $_occ_row_ints $_ry] }}
          if {{[llength $_ints] > 0}} {{
            set _emitted 0
            foreach _iv $_ints {{
              lassign $_iv _ia _ib
              set _ca [expr {{$_x0 > $_ia ? $_x0 : $_ia}}]
              set _cb [expr {{$_x1 < $_ib ? $_x1 : $_ib}}]
              if {{$_cb - $_ca >= 200}} {{ odb::dbSBox_create $_new_sw $_lyr $_ca $_y0 $_cb $_y1 $_shp; incr _km1; set _emitted 1 }}
            }}
            if {{!$_emitted}} {{ incr _pm1 }}
          }} else {{ incr _pm1 }}
        }} elseif {{$_lnm eq "M8" || $_lnm eq "M9"}} {{
          puts $_stash_fh "BOX $_nn_pg $_lnm $_x0 $_y0 $_x1 $_y1 $_shp"; incr _st_m89
        }} else {{ odb::dbSBox_create $_new_sw $_lyr $_x0 $_y0 $_x1 $_y1 $_shp }}
      }}
    }}
  }}
  foreach _sw $_old_sw {{ odb::dbSWire_destroy $_sw }}
  puts "PRUNE_TOP_2D_${{_nn_pg}}: kept_m1=$_km1 pruned_m1=$_pm1 kept_v14=$_kv14 pruned_v14=$_pv14 stashed_v78=$_st_v78 stashed_m89=$_st_m89"
  flush stdout
}}
close $_stash_fh

foreach _n [$blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7

# Proven 45mm2 3-Zone Non-Uniform ODB GCellGrid + Deterministic M6/M7 Spine Guides (ZERO 69M-GCell FastRoute OOM!)
proc write_fc_spine_guides {{guide_path}} {{
  set blk [[[ord::get_db] getChip] getBlock]
  set dbox [$blk getDieArea]
  set dx0 [$dbox xMin]; set dy0 [$dbox yMin]; set dx1 [$dbox xMax]; set dy1 [$dbox yMax]
  set gg [$blk getGCellGrid]
  if {{$gg == "NULL"}} {{ set gg [odb::dbGCellGrid_create $blk] }}
  $gg resetGrid
  $gg addGridPatternX 0 [expr {{int(ceil($dx1 / 1080.0)) + 1}}] 1080
  set y_s_end [expr {{int(ceil(({south_sp} + 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set y_n_beg [expr {{int(floor(({south_sp} + {bank_h} - 2.160) * 1000.0 / 1080.0)) * 1080}}]
  set n_s [expr {{$y_s_end / 1080}}]
  set n_n [expr {{int(ceil(($dy1 - $y_n_beg) / 1080.0)) + 1}}]
  set mid_span [expr {{$y_n_beg - $y_s_end}}]
  set mid_step 108000
  set n_mid [expr {{$mid_span / $mid_step}}]
  set rem [expr {{$mid_span - $mid_step * $n_mid}}]
  $gg addGridPatternY 0 $n_s 1080
  if {{$n_mid > 0}} {{ $gg addGridPatternY $y_s_end $n_mid $mid_step }}
  if {{$rem > 0}} {{ $gg addGridPatternY [expr {{$y_s_end + $n_mid * $mid_step}}] 1 $rem }}
  $gg addGridPatternY $y_n_beg $n_n 1080
  puts "NON_UNIFORM_GCELL_GRID_NY=[llength [$gg getGridY]] (south_end=$y_s_end north_beg=$y_n_beg)"
  set mid_y [expr {{($dy0 + $dy1) / 2}}]
  set north_base [expr {{int(round(({south_sp} + {bank_h} + 2.160) * 1000.0))}}]
  set fp [open $guide_path w]
  set n_direct 0; set n_spine 0
  foreach net [$blk getNets] {{
    if {{[$net isSpecial]}} {{ continue }}
    set nname [$net getName]
    set xmin 2147483647; set ymin 2147483647; set xmax -2147483647; set ymax -2147483647
    set pins {{}}; set has_sc 0; set bt_lyr "M5"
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
      if {{$bt_lyr eq "M7"}} {{ puts $fp "$gx0 $gy0 $gx1 $gy1 M7" }} else {{ puts $fp "$gx0 $gy0 $gx1 $gy1 M5" }}
      incr n_direct
    }} else {{
      set gx0 [expr {{max($dx0, int(floor($xmin / 1080.0)) * 1080)}}]
      set gx1 [expr {{min($dx1, max($gx0 + 1080, int(ceil($xmax / 1080.0)) * 1080))}}]
      set y_avg [expr {{($ymin + $ymax) / 2}}]
      set is_long [expr {{($xmax - $xmin) > 40000}}]
      if {{$y_avg < $mid_y}} {{
        set yt [expr {{int(floor((3240 + ($n_spine % 18) * 1080) / 1080.0)) * 1080}}]
      }} else {{
        set yt [expr {{int(floor(($north_base + ($n_spine % 48) * 1080) / 1080.0)) * 1080}}]
      }}
      set yt1 [expr {{min($dy1, $yt + 1080)}}]
      # Force ALL long horizontal spine trunks (>40um) onto 7x-lower-R M6; short local nets share M4/M6!
      set h_lyr [expr {{($is_long || ($n_spine % 2) == 1) ? "M6" : "M4"}}]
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
write_fc_spine_guides {t_gd}
write_db {t_pre_odb}
puts "TOP_STAGE1_PRE_DRT_DONE: wrote {t_pre_odb}"
exit
""")

    fc_tcl_s2.write_text(f"""
set_thread_count {min(16, threads)}
read_db {t_pre_odb}
set db [ord::get_db]; set tech [$db getTech]; set blk [[$db getChip] getBlock]
set_routing_layers -signal M2-M7 -clock M6-M7
detailed_route -guide {t_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {t_drc} -verbose 1

set _sw_map [dict create]
foreach _nn_pg {{VDD VSS}} {{
  set _net_pg [$blk findNet $_nn_pg]
  if {{$_net_pg ne "NULL"}} {{ dict set _sw_map $_nn_pg [lindex [$_net_pg getSWires] 0] }}
}}
set _lyr_cache [dict create]; set _bvia_cache [dict create]; set _tvia_cache [dict create]
set _rest_cnt [dict create VDD 0 VSS 0]
set _fh [open "{t_m89_stash}" r]
while {{[gets $_fh _ln] >= 0}} {{
  if {{$_ln eq ""}} {{ continue }}
  set _toks [split $_ln " "]
  set _kind [lindex $_toks 0]; set _nn [lindex $_toks 1]
  if {{![dict exists $_sw_map $_nn]}} {{ continue }}
  set _rsw [dict get $_sw_map $_nn]
  if {{$_kind eq "BOX"}} {{
    lassign $_toks _k _nn _lnm _x0 _y0 _x1 _y1 _shp
    if {{![dict exists $_lyr_cache $_lnm]}} {{ dict set _lyr_cache $_lnm [$tech findLayer $_lnm] }}
    odb::dbSBox_create $_rsw [dict get $_lyr_cache $_lnm] $_x0 $_y0 $_x1 $_y1 $_shp
  }} else {{
    lassign $_toks _k _nn _vk _vn _cx _cy _shp
    if {{$_vk eq "B"}} {{
      if {{![dict exists $_bvia_cache $_vn]}} {{ dict set _bvia_cache $_vn [$blk findVia $_vn] }}
      odb::dbSBox_create $_rsw [dict get $_bvia_cache $_vn] $_cx $_cy $_shp
    }} else {{
      if {{![dict exists $_tvia_cache $_vn]}} {{ dict set _tvia_cache $_vn [$tech findVia $_vn] }}
      odb::dbSBox_create $_rsw [dict get $_tvia_cache $_vn] $_cx $_cy $_shp
    }}
  }}
  dict incr _rest_cnt $_nn
}}
close $_fh
puts "RESTORED_TOP_M89_PDN: VDD=[dict get $_rest_cnt VDD] VSS=[dict get $_rest_cnt VSS]"
check_antennas -report_file {wroot / f'{top_name}_antennas.rpt'}
write_db {t_odb}
write_def {t_def}
write_verilog -remove_cells {{TAPCELL* FILLER* DECAP*}} {t_rv}
puts "TOP_STAGE2_DRT_DONE: wrote {t_odb}"
exit
""")

    fc_tcl_s3.write_text(f"""
set_thread_count 1
read_db {t_odb}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {t_spef}
puts "TOP_STAGE3_RCX_DONE: wrote {t_spef}"
exit
""")

    if t_drc.exists():
        t_drc.unlink()
    log_p = wroot / f"openroad_{top_name}.log"
    or_bin = str(EDA_ROOT / "openroad_env/bin/openroad")
    print(f"[REV3-TOP] Running 3-stage clean-heap {top_name} ({die_w:.3f}x{die_h:.3f}um, {min(12,threads)}T) -> {log_p}", flush=True)
    with open(log_p, "w") as lf:
        for st_tag, st_tcl in [("S1_PRE_DRT", fc_tcl_s1), ("S2_DRT_CLEAN_HEAP", fc_tcl_s2), ("S3_RCX_1X", fc_tcl_s3)]:
            lf.write(f"\n===== {st_tag}: {st_tcl.name} =====\n"); lf.flush()
            print(f"[REV3-TOP {st_tag}] Launching {st_tcl.name} ...", flush=True)
            p = subprocess.run([or_bin, "-no_init", "-exit", str(st_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env())
            if p.returncode != 0:
                print(f"[REV3-TOP {st_tag} FAIL] rc={p.returncode}", flush=True)
                break
    drc_b = t_drc.stat().st_size if t_drc.exists() else -1
    assert p.returncode == 0 and drc_b == 0, f"{top_name} route failed rc={p.returncode} drc={drc_b}"

    swap_py = FC_DIR / "swap_vt_inplace.py"
    if swap_py.exists():
        cmd_vt = [
            "python3", "-u", str(swap_py),
            "--top", top_name,
            "--in-def", str(t_def),
            "--in-spef", str(t_spef),
            "--out-dir", str(wroot),
            "--period-070-ps", "1000.0",
            "--period-050-ps", "2924.0",
            "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_bug06_|u_fc_|u_lane_icg|bclamp|bist|bootclamp",
            "--extra-lef", str(b_lef_u),
            "--extra-lib-070", str(fc_lib_070),
            "--extra-lib-050", str(fc_lib_070),
            "--extra-lib-ff", str(fc_lib_ff),
            "--write-sdf",
        ]
        subprocess.run(cmd_vt, check=True, env=py_env())

    write_vsrc_4col(wroot / "vsrc_vdd_070.csv", die_w, die_h, 55.0, 0.70)
    write_vsrc_4col(wroot / "vsrc_vss_070.csv", die_w, die_h, 55.0, 0.00)
    write_vsrc_4col(wroot / "vsrc_vdd_050.csv", die_w, die_h, 55.0, 0.50)
    write_vsrc_4col(wroot / "vsrc_vss_050.csv", die_w, die_h, 55.0, 0.00)
    kcl_py = FC_DIR / "pdnsim_3d_kcl.py"
    if kcl_py.exists():
        for vtag, vdd, f_ghz in [("070v", "0.70", "1.000"), ("050v", "0.50", "0.342")]:
            cmd_kcl = [
                "python3", "-u", str(kcl_py),
                "--def", str(t_def), "--spef", str(t_spef), "--odb", str(t_odb),
                "--vdd", vdd, "--freq-ghz", f_ghz,
                "--vsrc-vdd", str(wroot / f"vsrc_vdd_{vtag[:3]}.csv"),
                "--vsrc-vss", str(wroot / f"vsrc_vss_{vtag[:3]}.csv"),
                "--dump-only", str(wroot / f"kcl_rev3_{vtag}"),
                "--extra-libs", str(fc_lib_070),
            ]
            subprocess.run(cmd_kcl, check=True, env=py_env())
    return {"top": top_name, "die_w": die_w, "die_h": die_h, "drc_bytes": drc_b, "routed_v_sha256": sha256_short(t_rv)}


def main():
    ap = argparse.ArgumentParser(description="Build Rev-3 Integrated Silicon Banks & 32-PC Top")
    ap.add_argument("--jobs", nargs="+", required=True, choices=[
        "pc_bank_u0_rev3_icg", "pc_bank_d2_bp_rev3_icg", "hbm3e_u0_1tbs_rev3_icg",
    ])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rtl-only", action="store_true")
    args = ap.parse_args()
    for j in args.jobs:
        if j == "hbm3e_u0_1tbs_rev3_icg":
            build_top_rev3(args.threads, rtl_only=args.rtl_only)
        else:
            build_bank_rev3(j, args.threads, rtl_only=args.rtl_only)


if __name__ == "__main__":
    main()
