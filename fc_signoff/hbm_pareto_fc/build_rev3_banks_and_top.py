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
        "n_io_stations": 2,   # Mid-bank + North-edge (max hop <= 1.05mm -> >1.6 GHz!)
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
        "bank_cols": 2,
        "lanes_per_tile": 4,
        "tile_data_bits": 64,
        "comp_4k": 57,
        "comp_512": 8,
        "n_io_stations": 6,   # 6 vertical stations across 8.6mm (max hop <= 1.25mm -> >1.3 GHz!)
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
    return env


def py_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    return env


def get_sz(lp: Path) -> tuple[float, float]:
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    assert m, f"SIZE not found in {lp}"
    return float(m.group(1)), float(m.group(2))


def sanitize_clean_lef(src: Path, dst: Path, inset_m45: float = 0.60, pg_pitch: float = 17.28) -> Path:
    """Strip bloated write_abstract_lef VIA dumps from PIN VDD/VSS, then synthesize clean on-track M7 PG stripes."""
    nopg = dst.parent / f"_{dst.stem}_nopg.lef"
    nopg.write_text(re.sub(r"  PIN (?:VDD|VSS)\b.*?  END (?:VDD|VSS)\s*\n", "", src.read_text(), flags=re.S))
    return eng.sanitize_lef(nopg, dst, inset_m45=inset_m45, pg_pitch=pg_pitch)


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
    return 185.0, 310.0, 410.0


REV3_HELPER_VERILOG = r"""
// Synthesizable Zero-Comb-Path Registered Ready/Valid Slice (100% sync-reset DFFHQN!)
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
  reg         main_v, skid_v;
  reg [W-1:0] main_d, skid_d;
  assign s_ready = !skid_v;
  assign m_valid = main_v;
  assign m_data  = main_d;
  always @(posedge clk) begin
    if (!rst_n) begin
      main_v <= 1'b0;
      skid_v <= 1'b0;
      main_d <= {W{1'b0}};
      skid_d <= {W{1'b0}};
    end else begin
      if (main_v && m_ready) begin
        if (skid_v) begin
          main_v <= 1'b1;
          main_d <= skid_d;
          skid_v <= 1'b0;
        end else if (s_valid) begin
          main_v <= 1'b1;
          main_d <= s_data;
        end else begin
          main_v <= 1'b0;
        end
      end else if (!main_v) begin
        if (s_valid) begin
          main_v <= 1'b1;
          main_d <= s_data;
        end
      end else if (s_valid && !skid_v) begin
        skid_v <= 1'b1;
        skid_d <= s_data;
      end
    end
  end
endmodule

// Synthesizable Synchronous-Reset Register Stage (100% DFFHQN!)
module pipe_reg_sync #(
  parameter integer W = 1
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire [W-1:0] d,
  output reg  [W-1:0] q
);
  always @(posedge clk) begin
    if (!rst_n) q <= {W{1'b0}};
    else        q <= d;
  end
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
  reg [7:0] sl_v;
  reg [7:0] sl_out_v;
  reg [7:0] sl_enc;
  reg [7:0] sl_m4k;
  reg [7:0] sl_byp;
  reg [7:0] sl_multi;
  reg [7:0] sl_in_cnt  [0:7];
  reg [7:0] sl_in_tot  [0:7];
  reg [7:0] sl_out_cnt [0:7];
  reg [7:0] sl_out_tot [0:7];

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

  assign lane_en_mask      = codec_clk_en ? (any_multi ? {N_LANES{1'b1}} : per_slot_mask) : {N_LANES{1'b0}};
  assign codec_cmd_ready   = !sl_v[codec_lane_id];
  assign codec_in_ready    = 1'b1;
  assign codec_out_valid   = |sl_out_v;
  assign codec_out_slot    = out_slot;
  assign codec_out_data    = lane_out_bus;
  assign codec_bypass_flag = sl_byp[out_slot];
  assign codec_out_bursts  = sl_out_tot[out_slot];
  assign codec_done        = codec_out_valid && codec_out_ready && (sl_out_cnt[out_slot] == (sl_out_tot[out_slot] - 8'd1));

  integer si;
  wire [7:0] in_raw_tot  = sl_m4k[in_slot] ? 8'd128 : 8'd16;
  wire [7:0] in_comp_tot = sl_m4k[in_slot] ? COMP_BURSTS_4K : COMP_BURSTS_512;
  wire       in_is_byp0  = sl_enc[in_slot] && (codec_in_data[255:252] == 4'hE);

  always @(posedge clk) begin
    if (!rst_n) begin
      sl_v     <= 8'd0;
      sl_out_v <= 8'd0;
      sl_enc   <= 8'd0;
      sl_m4k   <= 8'd0;
      sl_byp   <= 8'd0;
      sl_multi <= 8'd0;
      for (si = 0; si < 8; si = si + 1) begin
        sl_in_cnt[si]  <= 8'd0;
        sl_in_tot[si]  <= 8'd1;
        sl_out_cnt[si] <= 8'd0;
        sl_out_tot[si] <= 8'd1;
      end
    end else if (!codec_clk_en) begin
      sl_v     <= 8'd0;
      sl_out_v <= 8'd0;
      sl_multi <= 8'd0;
    end else begin
      if (codec_cmd_valid && !sl_v[codec_lane_id]) begin
        sl_v[codec_lane_id]       <= 1'b1;
        sl_out_v[codec_lane_id]   <= 1'b0;
        sl_enc[codec_lane_id]     <= codec_cmd_enc;
        sl_m4k[codec_lane_id]     <= codec_cmd_mode4k;
        sl_byp[codec_lane_id]     <= 1'b0;
        sl_multi[codec_lane_id]   <= cmd_is_multi;
        sl_in_cnt[codec_lane_id]  <= 8'd0;
        sl_in_tot[codec_lane_id]  <= (codec_in_bursts == 8'd0) ? 8'd1 : codec_in_bursts;
        sl_out_cnt[codec_lane_id] <= 8'd0;
      end
      if (codec_in_valid && sl_v[in_slot] && !sl_out_v[in_slot]) begin
        if (sl_in_cnt[in_slot] == 8'd0) sl_byp[in_slot] <= in_is_byp0;
        if (sl_in_cnt[in_slot] == (sl_in_tot[in_slot] - 8'd1)) begin
          sl_out_cnt[in_slot] <= 8'd0;
          if (sl_enc[in_slot]) begin
            if ((sl_in_cnt[in_slot] == 8'd0) ? in_is_byp0 : sl_byp[in_slot])
              sl_out_tot[in_slot] <= in_raw_tot;
            else
              sl_out_tot[in_slot] <= in_comp_tot;
          end else begin
            sl_out_tot[in_slot] <= in_raw_tot;
          end
          sl_out_v[in_slot] <= 1'b1;
        end else begin
          sl_in_cnt[in_slot] <= sl_in_cnt[in_slot] + 8'd1;
        end
      end
      if (codec_out_valid && codec_out_ready) begin
        if (sl_out_cnt[out_slot] == (sl_out_tot[out_slot] - 8'd1)) begin
          sl_v[out_slot]     <= 1'b0;
          sl_out_v[out_slot] <= 1'b0;
          sl_multi[out_slot] <= 1'b0;
        end else begin
          sl_out_cnt[out_slot] <= sl_out_cnt[out_slot] + 8'd1;
        end
      end
    end
  end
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
    y_c_lo = tile_xy[0][1] + tile_clk_off
    y_c_hi = tile_xy[-1][1] + tile_clk_off
    y_mid = round(0.5 * (y_c_lo + y_c_hi), 3)
    half_len = round(max(120.0, 0.5 * (y_c_hi - y_c_lo)), 3)
    n_half = max(4, int(math.ceil(max(half_len, y_mid - 30.0) / 240.0)))
    if n_half % 2 == 1:
        n_half += 1
    n_br_grid = n_half
    if bank_cols > 1:
        max_br_len = max(
            abs(y_mid - y_south),
            max(abs((tile_xy[ln][0] - 3.240) - 6.480) + abs((tile_xy[ln][1] + tile_clk_off) - y_mid) for ln in range(N_TILES)),
        )
        n_br_grid = max(n_half, int(math.ceil(max_br_len / 240.0)))
        if n_br_grid % 2 == 1:
            n_br_grid += 1

    # Station Y positions from u_ctrl (south_top) up to North edge (bank_h - 14um)
    station_ys = [
        round(south_top + 20.0 + (s + 1) * ((bank_h - 16.0) - (south_top + 20.0)) / n_st, 3)
        for s in range(n_st)
    ]
    station_y_targets: list[tuple[str, float]] = [
        ("u_pio_south", round(y_south - 14.0, 3)),
        ("u_codec_arb", round(south_top + 26.0, 3)),
    ]
    for s, sy in enumerate(station_ys):
        station_y_targets.append((f"u_pio_st{s}_", sy))
    for ln in range(N_TILES):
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

    # Symmetric Even-Count INVx13_ASAP7_75t_SL H-Tree + BUG-06 South SRAM Delay Chains
    ht_placements: list[tuple[str, float, float]] = []
    v.append("  // Zero-DCD Symmetric Even-Count INVx13_ASAP7_75t_SL Pair H-Tree + BUG-06 South SRAM Match!")
    v.append(f"  wire [0:{n_half}] clk_trk; assign clk_trk[0] = clk;")
    for s in range(n_half):
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_trk_{s} (.A(clk_trk[{s}]), .Y(clk_trk[{s+1}]));")
        ys_trk = round(30.0 + (s + 0.5) * (y_mid - 30.0) / n_half, 3)
        ht_placements.append((f"u_ht_trk_{s}", 6.480, ys_trk))
    v.append(f"  wire clk_mid = clk_trk[{n_half}];")

    endpoints = (
        [("south", y_south)]
        + [(f"t{ln}", tile_xy[ln][1] + tile_clk_off) for ln in range(N_TILES)]
        + [(f"st{s}", station_ys[s]) for s in range(n_st)]
    )
    for eidx, (ename, ytgt) in enumerate(endpoints):
        if ename == "south":
            n_br = max(2, (n_br_grid if bank_cols > 1 else n_half) - n_ctrl_early)
            if n_br % 2 == 1:
                n_br += 1
        else:
            n_br = n_br_grid if bank_cols > 1 else n_half
        y_start = y_mid
        if ename == "south":
            y_turn = ytgt; leg1 = abs(y_turn - y_start); leg2 = 0.0; xtgt = 10.800
        elif ename.startswith("st"):
            d_net = ytgt - y_mid
            extra = max(0.0, half_len - abs(d_net)) / 2.0
            y_turn = min(bank_h - 24.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
            leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn); xtgt = 10.800
        else:
            ln_i = int(ename[1:])
            xtgt = round(tile_xy[ln_i][0] - 3.240, 3)
            d_net = ytgt - y_mid
            extra = max(0.0, half_len - abs(d_net)) / 2.0
            y_turn = min(bank_h - 30.0, ytgt + extra) if d_net >= 0 else max(south_top + 6.480, ytgt - extra)
            leg1 = abs(y_turn - y_mid); leg2 = abs(ytgt - y_turn)
        v.append(f"  wire [0:{n_br}] clk_b_{ename}; assign clk_b_{ename}[0] = clk_mid;")
        if bank_cols > 1 and ename.startswith("t"):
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
            bx = 10.800 if ename == "south" else round(6.480 + (eidx % 4) * 2.160, 3)
            for s in range(n_br):
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_{ename}_{s} (.A(clk_b_{ename}[{s}]), .Y(clk_b_{ename}[{s+1}]));")
                dist = ((s + 0.5) / n_br) * tot_l
                ys = (y_start + (y_turn - y_start) * (dist / max(1.0, leg1))) if dist <= leg1 else (y_turn + (ytgt - y_turn) * ((dist - leg1) / max(1.0, leg2)))
                if ename != "south":
                    ys = max(south_top + 4.320, ys)
                ht_placements.append((f"u_ht_{ename}_{s}", bx, round(ys, 3)))

        if ename == "south":
            v.append("  wire clk_ctrl_pre, clk_ctrl;")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_0 (.A(clk_b_south[{n_br}]), .Y(clk_ctrl_pre));")
            v.append("  INVx13_ASAP7_75t_SL u_ht_lf_ctrl_1 (.A(clk_ctrl_pre), .Y(clk_ctrl));")
            x_clk_hub = round(x_ctrl + 140.0, 3)
            ht_placements.append(("u_ht_lf_ctrl_0", round(x_ctrl + 70.0, 3), round(y_south - 2.160, 3)))
            ht_placements.append(("u_ht_lf_ctrl_1", x_clk_hub, round(y_south - 2.160, 3)))
            y_ch_s = round(y_south - 28.080, 3)
            y_lf = round(south_top + 4.320, 3)
            south_domains = [
                ("mtc",   x_clk_hub, round(y_ch_s + 0.000, 3), "clk_ctrl", -1),
                ("dbc1",  x_clk_hub, round(y_ch_s + 1.620, 3), "clk_ctrl", -1),
                ("dbc0",  x_clk_hub, round(y_ch_s + 3.240, 3), "clk_ctrl", +1),
                ("buf",   x_clk_hub, round(y_ch_s + 4.860, 3), "clk_ctrl", +1),
                ("mbpf",  x_clk_hub, round(y_ch_s + 6.480, 3), "clk_ctrl", +1),
                ("arb",   120.0,     round(y_lf + 2.160, 3),   f"clk_b_south[{n_br}]", +1),
                ("sio",   x_clk_hub, round(y_ch_s + 8.100, 3), "clk_ctrl", -1),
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
        elif ename.startswith("st"):
            # Fan each pipe station into 8 balanced local INVx13 leaves (~300 FFs/station -> <=48 FFs/leaf!)
            for li in range(8):
                v.append(f"  wire clk_{ename}_l{li}_a, clk_{ename}_l{li};")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_l{li}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_l{li}_a));")
                v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_l{li}_1 (.A(clk_{ename}_l{li}_a), .Y(clk_{ename}_l{li}));")
                lx = round(24.0 + li * min(38.0, (PC_W - 48.0) / 8.0), 3)
                ht_placements.append((f"u_ht_lf_{ename}_l{li}_0", lx, round(ytgt - 1.080, 3)))
                ht_placements.append((f"u_ht_lf_{ename}_l{li}_1", round(lx + 2.160, 3), round(ytgt - 1.080, 3)))
        else:
            ln_i = int(ename[1:])
            v.append(f"  wire clk_{ename}_pre, clk_{ename}, clk_cp_{ename}_a, clk_cp_{ename};")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_{ename}_pre));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{ename}_1 (.A(clk_{ename}_pre), .Y(clk_{ename}));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_{ename}_0 (.A(clk_b_{ename}[{n_br}]), .Y(clk_cp_{ename}_a));")
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_cp_{ename}_1 (.A(clk_cp_{ename}_a), .Y(clk_cp_{ename}));")
            ht_placements.append((f"u_ht_lf_{ename}_0", round(tile_xy[ln_i][0] - 5.400, 3), round(ytgt, 3)))
            ht_placements.append((f"u_ht_lf_{ename}_1", round(tile_xy[ln_i][0] - 3.780, 3), round(ytgt, 3)))
            ht_placements.append((f"u_ht_lf_cp_{ename}_0", round(tile_xy[ln_i][0] + 10.0, 3), round(tile_xy[ln_i][1] - 6.480, 3)))
            ht_placements.append((f"u_ht_lf_cp_{ename}_1", round(tile_xy[ln_i][0] + 13.240, 3), round(tile_xy[ln_i][1] - 6.480, 3)))

    # =========================================================================
    # REGISTERED BANK I/O CHAINS (require_registered_bank_io: true!)
    # =========================================================================
    # 1) South HBM3E interface: 1 registered slice right below u_ctrl (clk_sio)
    v += [
        "  // South HBM3E Registered I/O Slices (ZERO comb South port-to-u_ctrl paths!)",
        "  wire c_hbm_cmd_v, c_hbm_cmd_r; wire [40:0] c_hbm_cmd_p;",
        "  wire c_hbm_wd_v,  c_hbm_wd_r;  wire [256:0] c_hbm_wd_p;",
        "  wire c_hbm_rd_v,  c_hbm_rd_r;  wire [261:0] c_hbm_rd_p;",
        "  wire [1:0] c_hbm_tag_q;",
        "  rv_reg_slice #(.W(41))  u_pio_south_hbm_cmd (.clk(clk_sio), .rst_n(rst_n), .s_valid(c_hbm_cmd_v), .s_ready(c_hbm_cmd_r), .s_data(c_hbm_cmd_p), .m_valid(hbm_cmd_valid), .m_ready(hbm_cmd_ready), .m_data({hbm_cmd_wr, hbm_cmd_is_tag, hbm_cmd_id, hbm_cmd_addr, hbm_cmd_bursts}));",
        "  rv_reg_slice #(.W(257)) u_pio_south_hbm_wd  (.clk(clk_sio), .rst_n(rst_n), .s_valid(c_hbm_wd_v),  .s_ready(c_hbm_wd_r),  .s_data(c_hbm_wd_p),  .m_valid(hbm_wdata_valid), .m_ready(hbm_wdata_ready), .m_data({hbm_wdata, hbm_wdata_last}));",
        "  rv_reg_slice #(.W(262)) u_pio_south_hbm_rd  (.clk(clk_sio), .rst_n(rst_n), .s_valid(hbm_rdata_valid), .s_ready(hbm_rdata_ready), .s_data({hbm_rdata, hbm_rdata_id}), .m_valid(c_hbm_rd_v), .m_ready(c_hbm_rd_r), .m_data(c_hbm_rd_p));",
        "  pipe_reg_sync #(.W(2))  u_pio_south_hbm_tag (.clk(clk_sio), .rst_n(rst_n), .d({hbm_inline_tag_hit, hbm_inline_dirty}), .q(c_hbm_tag_q));",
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
            f"  rv_reg_slice #(.W({HOST_REQ_W})) u_pio_st{s}_hreq (.clk(clk_st{s}_l0), .rst_n(rst_n), .s_valid(p_hreq_v[{s+1}]), .s_ready(p_hreq_r[{s+1}]), .s_data(p_hreq_d[{s+1}]), .m_valid(p_hreq_v[{s}]), .m_ready(p_hreq_r[{s}]), .m_data(p_hreq_d[{s}]));",
            f"  rv_reg_slice #(.W({HOST_WD_W}))  u_pio_st{s}_hwd  (.clk(clk_st{s}_l1), .rst_n(rst_n), .s_valid(p_hwd_v[{s+1}]),  .s_ready(p_hwd_r[{s+1}]),  .s_data(p_hwd_d[{s+1}]),  .m_valid(p_hwd_v[{s}]),  .m_ready(p_hwd_r[{s}]),  .m_data(p_hwd_d[{s}]));",
            f"  rv_reg_slice #(.W({HOST_RD_W}))  u_pio_st{s}_hrd  (.clk(clk_st{s}_l2), .rst_n(rst_n), .s_valid(p_hrd_v[{s}]),    .s_ready(p_hrd_r[{s}]),    .s_data(p_hrd_d[{s}]),    .m_valid(p_hrd_v[{s+1}]),.m_ready(p_hrd_r[{s+1}]),.m_data(p_hrd_d[{s+1}]));",
            f"  pipe_reg_sync #(.W({HOST_RESP_W})) u_pio_st{s}_hresp (.clk(clk_st{s}_l3), .rst_n(rst_n), .d(p_hresp_d[{s}]), .q(p_hresp_d[{s+1}]));",
            f"  rv_reg_slice #(.W({BK_CMD_W}))   u_pio_st{s}_bcmd (.clk(clk_st{s}_l4), .rst_n(rst_n), .s_valid(p_bcmd_v[{s}]),   .s_ready(p_bcmd_r[{s}]),   .s_data(p_bcmd_d[{s}]),   .m_valid(p_bcmd_v[{s+1}]),.m_ready(p_bcmd_r[{s+1}]),.m_data(p_bcmd_d[{s+1}]));",
            f"  rv_reg_slice #(.W({BK_WD_W}))    u_pio_st{s}_bwd  (.clk(clk_st{s}_l5), .rst_n(rst_n), .s_valid(p_bwd_v[{s}]),    .s_ready(p_bwd_r[{s}]),    .s_data(p_bwd_d[{s}]),    .m_valid(p_bwd_v[{s+1}]), .m_ready(p_bwd_r[{s+1}]), .m_data(p_bwd_d[{s+1}]));",
            f"  rv_reg_slice #(.W({BK_RD_W}))    u_pio_st{s}_brd  (.clk(clk_st{s}_l6), .rst_n(rst_n), .s_valid(p_brd_v[{s+1}]),  .s_ready(p_brd_r[{s+1}]),  .s_data(p_brd_d[{s+1}]),  .m_valid(p_brd_v[{s}]),   .m_ready(p_brd_r[{s}]),   .m_data(p_brd_d[{s}]));",
            f"  pipe_reg_sync #(.W({CFG_IN_W}))  u_pio_st{s}_cfg  (.clk(clk_st{s}_l7), .rst_n(rst_n), .d(p_cfg_d[{s+1}]), .q(p_cfg_d[{s}]));",
            f"  pipe_reg_sync #(.W({STAT_OUT_W})) u_pio_st{s}_stat (.clk(clk_st{s}_l3), .rst_n(rst_n), .d(p_stat_d[{s}]), .q(p_stat_d[{s+1}]));",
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
        "    .clk(clk_arb), .rst_n(rst_n), .codec_clk_en(codec_clk_en),",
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
    .clk(clk_ctrl), .rst_n(rst_n),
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

    # Per-lane registered codec bus repeaters (guarantees <=1.0-1.2mm R2R hops from u_ctrl <-> EVERY lane!)
    for ln in range(N_TILES):
        lo, hi = ln * TBITS, ln * TBITS + TBITS - 1
        en_w = LPT
        en_expr = f"lane_en_mask[{(ln+1)*LPT-1}:{ln*LPT}]" if LPT > 1 else f"lane_en_mask[{ln}]"
        v += [
            f"  wire [{TBITS-1}:0] l{ln}_in_q, l{ln}_out_raw, l{ln}_out_q;",
            f"  wire [{en_w-1}:0]  l{ln}_en_q;",
            f"  wire               l{ln}_enc_q, l{ln}_bcap_q, l{ln}_bcmp_q;",
            f"  wire [3:0]         l{ln}_sid_q;",
            f"  pipe_reg_sync #(.W({TBITS + en_w + 7})) u_cpipe_l{ln}_in (.clk(clk_cp_t{ln}), .rst_n(rst_n), .d({{codec_in_data[{hi}:{lo}], {en_expr}, codec_cmd_enc, codec_stream_id, c_bist_cap_ref, c_bist_cmp}}), .q({{l{ln}_in_q, l{ln}_en_q, l{ln}_enc_q, l{ln}_sid_q, l{ln}_bcap_q, l{ln}_bcmp_q}}));",
            f"  pipe_reg_sync #(.W({TBITS}))            u_cpipe_l{ln}_out (.clk(clk_cp_t{ln}), .rst_n(rst_n), .d(l{ln}_out_raw), .q(l{ln}_out_q));",
            f"  assign lane_out_bus[{hi}:{lo}] = l{ln}_out_q;",
            f"  {tile_name} u_lane_{ln} (.clk(clk_t{ln}), .rst_n(rst_n), .lane_en(l{ln}_en_q), .mode_enc(l{ln}_enc_q), .bist_cap_ref(l{ln}_bcap_q), .bist_cmp(l{ln}_bcmp_q), .stream_id(l{ln}_sid_q), .lane_in(l{ln}_in_q), .lane_out(l{ln}_out_raw), .bist_fail_any(lane_bist_fail[{ln}]));",
        ]

    # Registered BootClamp BIST fail reduction (1-bit FF at North station)
    v += [
        f"  pipe_reg_sync #(.W(1)) u_pio_st{n_st-1}_bfail (.clk(clk_st{n_st-1}_l3), .rst_n(rst_n), .d(|lane_bist_fail), .q(bist_fail_any));",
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

    # North-corridor Quorum/Broadcast Spine clock tree (runs up West margin_x=17.28um -> North corridor, 0 bank crossings!)
    N_HUBS = max(1, N_PCS // 4)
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
    p_lines.append(f"  wire fc_nclk_root = fc_nclk_trk[{n_fc_trk}];")
    for h in range(N_HUBS):
        xh = round(margin_x + (h * 4 + 2) * bank_w, 3)
        xm = round(0.5 * (x_center + xh), 3)
        n_hb = max(2, int(math.ceil(abs(xh - x_center) / 250.0)))
        if n_hb % 2 == 1:
            n_hb += 1
        p_lines.append(f"  wire [0:{n_hb}] fc_nclk_h{h}; assign fc_nclk_h{h}[0] = fc_nclk_root;")
        for s in range(n_hb):
            p_lines.append(f"  INVx13_ASAP7_75t_SL u_fc_nht_h{h}_{s} (.A(fc_nclk_h{h}[{s}]), .Y(fc_nclk_h{h}[{s+1}]));")
            xs = x_center + (xh - x_center) * ((s + 0.5) / n_hb)
            fc_ht_placements.append((f"u_fc_nht_h{h}_{s}", round(xs, 3), round(y_north_base - 2.160 + (h % 2) * 1.080, 3)))
        p_lines.append(f"  wire nclk_h{h} = fc_nclk_h{h}[{n_hb}];")
        p_lines.append(f"  wire nclk_m{h} = fc_nclk_h{h}[{n_hb // 2}];")

    # =========================================================================
    # REGISTERED GLOBAL STACK QUORUM & CFG/CSR/BIST BINARY SPINE (<=1.35mm R2R!)
    # =========================================================================
    BCAST_W = 254 + sel_bits  # Exact sum of cfg/csr/compact + bist + quorum_ovr + quorum_mode + csr_pc_sel
    p_lines += [
        f"  wire [1:0] pc_local_vote [0:{N_PCS-1}];",
        f"  wire [1:0] ldr_vote_h [0:{N_HUBS-1}];",
        f"  wire [{N_HUBS-1}:0] hub_bfail, hub_creq, hub_c21, hub_cint;",
        "  wire [1:0] gq_v0, gq_v1, gq_v2, gq_v3;",
        "  wire [2:0] gq_cnt0, gq_cnt1, gq_cnt2;",
        "  reg  [1:0] gq_mode_r;",
        "  reg        gq_ovr_r;",
        "  assign stat_global_quorum_mode = gq_mode_r;",
    ]
    # Collect votes from 4 distributed leaders (PCs 0, 8, 16, 24) via registered 2-hop relay to center!
    p_lines += [
        f"  wire [{BCAST_W-1}:0] bcast_root_d = {{cfg_gpu_flat_mode, cfg_dramcache_en, cfg_passthrough_all, cfg_btt_base_burst, cfg_slab_base_id, csr_we, csr_pc_sel, csr_idx, csr_base, csr_mask, csr_mode, csr_tier_b, csr_valid, csr_chunk_we, csr_chunk_id, csr_chunk_mode, csr_chunk_pin, cfg_roofline_win, cfg_hbm_bw_inv_q8, cfg_bk_bw_inv_q8, cfg_psel_hyst, cfg_rf_db_shift, cfg_dwell_thresh, cfg_drain_walk_max, cfg_mbpf_age_thresh, cfg_gpu_win, cfg_gpu_warmup_fills, gq_ovr_r, gq_mode_r, compact_2to1_req, compact_2to1_cls, compact_src_slab, compact_src_off, compact_dst_slab, compact_dst_off, bist_cap_ref, bist_cmp}};",
        f"  wire [{BCAST_W-1}:0] bcast_root_q;",
        f"  pipe_reg_sync #(.W({BCAST_W})) u_qsp_root (.clk(fc_nclk_root), .rst_n(rst_n), .d(bcast_root_d), .q(bcast_root_q));",
    ]
    spine_xy_targets.append(("u_qsp_root", x_center, round(y_north_base + 4.320, 3)))

    # 2-level registered broadcast to 8 hubs (each hop <= 1.65mm, midpoint-piped -> <= 0.85mm R2R!)
    for h in range(N_HUBS):
        xh = round(margin_x + (h * 4 + 2) * bank_w, 3)
        xm = round(0.5 * (x_center + xh), 3)
        p_lines += [
            f"  wire [{BCAST_W-1}:0] bcast_m{h}, bcast_h{h};",
            f"  pipe_reg_sync #(.W({BCAST_W})) u_qsp_bm{h} (.clk(nclk_m{h}), .rst_n(rst_n), .d(bcast_root_q), .q(bcast_m{h}));",
            f"  pipe_reg_sync #(.W({BCAST_W})) u_qsp_bh{h} (.clk(nclk_h{h}), .rst_n(rst_n), .d(bcast_m{h}),    .q(bcast_h{h}));",
            f"  wire [5:0] up_h{h}_q, up_m{h}_q;",
            f"  pipe_reg_sync #(.W(6)) u_qsp_uh{h} (.clk(nclk_h{h}), .rst_n(rst_n), .d({{pc_local_vote[{h*4}], |bist_fail_pc[{h*4+3}:{h*4}], |compact_req_pc[{h*4+3}:{h*4}], |compact_2to1_done_pc[{h*4+3}:{h*4}], |compact_interlock_pc[{h*4+3}:{h*4}]}}), .q(up_h{h}_q));",
            f"  pipe_reg_sync #(.W(6)) u_qsp_um{h} (.clk(nclk_m{h}), .rst_n(rst_n), .d(up_h{h}_q), .q(up_m{h}_q));",
            f"  assign ldr_vote_h[{h}] = up_m{h}_q[5:4];",
            f"  assign hub_bfail[{h}]  = up_m{h}_q[3];",
            f"  assign hub_creq[{h}]   = up_m{h}_q[2];",
            f"  assign hub_c21[{h}]    = up_m{h}_q[1];",
            f"  assign hub_cint[{h}]   = up_m{h}_q[0];",
        ]
        spine_xy_targets.append((f"u_qsp_bm{h}", xm, round(y_north_base + 12.960, 3)))
        spine_xy_targets.append((f"u_qsp_bh{h}", xh, round(y_north_base + 21.600, 3)))
        spine_xy_targets.append((f"u_qsp_uh{h}", xh, round(y_north_base + 30.240, 3)))
        spine_xy_targets.append((f"u_qsp_um{h}", xm, round(y_north_base + 38.880, 3)))

    # Global Stack Quorum 3-Mode Majority Voter at Center Hub (sync-reset DFFHQN!)
    if N_HUBS >= 8:
        p_lines += [
            "  assign gq_v0 = ldr_vote_h[0]; assign gq_v1 = ldr_vote_h[2]; assign gq_v2 = ldr_vote_h[4]; assign gq_v3 = ldr_vote_h[6];",
        ]
    else:
        p_lines += [
            "  assign gq_v0 = ldr_vote_h[0]; assign gq_v1 = ldr_vote_h[0]; assign gq_v2 = ldr_vote_h[0]; assign gq_v3 = ldr_vote_h[0];",
        ]
    p_lines += [
        "  assign gq_cnt0 = (gq_v0 == 2'd0) + (gq_v1 == 2'd0) + (gq_v2 == 2'd0) + (gq_v3 == 2'd0);",
        "  assign gq_cnt1 = (gq_v0 == 2'd1) + (gq_v1 == 2'd1) + (gq_v2 == 2'd1) + (gq_v3 == 2'd1);",
        "  assign gq_cnt2 = (gq_v0 == 2'd2) + (gq_v1 == 2'd2) + (gq_v2 == 2'd2) + (gq_v3 == 2'd2);",
        "  always @(posedge fc_nclk_root) begin",
        "    if (!rst_n) begin",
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
        "  pipe_reg_sync #(.W(4)) u_qsp_any (.clk(fc_nclk_root), .rst_n(rst_n), .d({|hub_bfail, |hub_creq, |hub_c21, |hub_cint}), .q({bist_fail_any, compact_req_any, compact_2to1_done_any, compact_interlock_any}));",
    ]
    spine_xy_targets.append(("u_qsp_any", x_center, round(y_north_base + 44.0, 3)))

    # Per-PC bank instantiations fed locally from their regional hub h = k // 4
    for k in range(N_PCS):
        h = k // 4
        is_ldr = "1'b1" if k in LEADER_PCS else "1'b0"
        p_lines += [
            f"  wire p{k}_gfm, p{k}_dce, p{k}_pta; wire [24:0] p{k}_btt; wire [13:0] p{k}_slb;",
            f"  wire p{k}_cwe; wire [{sel_bits-1}:0] p{k}_pcsel; wire [2:0] p{k}_cidx; wire [20:0] p{k}_cb, p{k}_cm; wire [1:0] p{k}_cmod; wire p{k}_ctb, p{k}_cv;",
            f"  wire p{k}_ccwe; wire [4:0] p{k}_ccid; wire [1:0] p{k}_ccmod; wire p{k}_ccpin;",
            f"  wire [5:0] p{k}_rfw; wire [7:0] p{k}_hbwi; wire [9:0] p{k}_bbwi; wire [7:0] p{k}_physt; wire [2:0] p{k}_rfdb;",
            f"  wire [15:0] p{k}_dwl; wire [7:0] p{k}_drw; wire [16:0] p{k}_mage; wire [9:0] p{k}_gwin; wire [6:0] p{k}_gwm;",
            f"  wire p{k}_qovr; wire [1:0] p{k}_qmod; wire p{k}_c21r; wire [3:0] p{k}_c21c; wire [13:0] p{k}_css, p{k}_cds; wire [10:0] p{k}_cso, p{k}_cdo; wire p{k}_bcap, p{k}_bcmp;",
            f"  assign {{p{k}_gfm, p{k}_dce, p{k}_pta, p{k}_btt, p{k}_slb, p{k}_cwe, p{k}_pcsel, p{k}_cidx, p{k}_cb, p{k}_cm, p{k}_cmod, p{k}_ctb, p{k}_cv, p{k}_ccwe, p{k}_ccid, p{k}_ccmod, p{k}_ccpin, p{k}_rfw, p{k}_hbwi, p{k}_bbwi, p{k}_physt, p{k}_rfdb, p{k}_dwl, p{k}_drw, p{k}_mage, p{k}_gwin, p{k}_gwm, p{k}_qovr, p{k}_qmod, p{k}_c21r, p{k}_c21c, p{k}_css, p{k}_cso, p{k}_cds, p{k}_cdo, p{k}_bcap, p{k}_bcmp}} = bcast_h{h};",
            f"  wire p{k}_sel = (p{k}_pcsel == {sel_bits}'d{k});",
            f"  {bank_name} u_pc_{k} (.clk(pc_clk_{k}), .rst_n(rst_n), "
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
    sanitize_clean_lef(tile_lef_src, q_lef, inset_m45=0.60, pg_pitch=17.28)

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
    x_tile = 25.920 if bank_cols == 1 else 34.560
    col_pitch = eng.snap(tile_w + 34.560, 8.640)
    PC_W = eng.snap(x_tile + (bank_cols - 1) * col_pitch + tile_w + 17.280, 8.640)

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
    y_south = eng.snap(y_r1 + max(dbc_h, buf_h) + 34.560, 2.160)
    x_ctrl = eng.snap(max(17.280, 0.5 * (PC_W - ctrl_w)), 1.728) if bank_cols == 1 else x_base
    if x_ctrl + ctrl_w > PC_W - 4.320:
        x_ctrl = eng.snap(PC_W - 4.320 - ctrl_w, 1.728)
    south_top = round(y_south + ctrl_h, 3)

    chan_gap = 51.840 if tile_h > 1000.0 else 34.560
    LANE_PITCH_Y = eng.snap(tile_h + chan_gap, 8.640)
    y_lane_start = eng.snap(south_top + 69.120, 8.640)
    bank_h = eng.snap(y_lane_start + n_rows * LANE_PITCH_Y + 34.560, 8.640)
    tile_xy = [
        (round(x_tile + (ln % bank_cols) * col_pitch, 3), round(y_lane_start + (ln // bank_cols) * LANE_PITCH_Y, 3))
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

    eng.yosys_synth_glue(b_rtl, bank_yosys_lib, bank_name, b_v, wroot / "yosys_bank.log")
    b_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", b_v.read_text()))

    # 4. Macro timing libs for OpenROAD
    ctrl_lib_real = next(
        (p for p in [CTRL_DIR / f"{CTRL_NAME}_070v_tt.lib", CTRL_DIR / f"{CTRL_NAME}_070v_slvt_tt.lib"] if p.exists()),
        None,
    )
    or_synth_cells = [(tile_name, tile_w * tile_h, eng.parse_lef_signal_pins(q_lef), spec["tile_e070"], spec["tile_lk070"])]
    if ctrl_lib_real is None:
        or_synth_cells.append((CTRL_NAME, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), 15.0, 2.0))
    bank_or_lib = wroot / f"{bank_name}_tiles_070v.lib"
    eng.write_macro_lib(bank_or_lib, f"{bank_name}_tiles_070v", or_synth_cells, vdd_v=0.70, temp_c=25.0)

    # 5. Build OpenROAD P&R + OOM-safe PDN + deterministic station FIRM snap + lean diodes + M2-M7 route TCL
    b_ant_lefs = wroot / "ant_lefs"
    q_lef_u = annotate_macro_ant_lef(q_lef, b_ant_lefs)
    ctrl_lef_u = annotate_macro_ant_lef(ctrl_lef, b_ant_lefs)
    sram_lef_tcl = "\n".join(f"read_lef {annotate_macro_ant_lef(south_lefs[m], b_ant_lefs)}" for m, *_ in SOUTH_8T_SRAMS)
    sram_lib_tcl = "\n".join(f"read_liberty {south_libs_070[m]}" for m, *_ in SOUTH_8T_SRAMS)
    sl_lib_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    ctrl_lib_tcl = f"read_liberty {ctrl_lib_real}" if ctrl_lib_real else ""
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\ncatch { set_dont_use ANT_DIODE_2F_CUST }\n"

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
            f'set rinfo [lindex $all_rows $ridx]; set ry [lindex $rinfo 0]; '
            f'set rx [expr {{$cx0 + max(0, int(round(({hx:.3f} - 2.160) / 0.054))) * 54}}]; '
            f'if {{[dict exists $ht_occ $ry] && $rx < [dict get $ht_occ $ry]}} {{ set rx [dict get $ht_occ $ry] }}; '
            f'dict set ht_occ $ry [expr {{$cx0 + ((int(($rx + $cw + 810 - $cx0 + 53) / 54)) * 54)}}]; '
            f'$ho setOrient [lindex $rinfo 1]; $ho setLocation $rx $ry; $ho setPlacementStatus FIRM }}'
        )

    bank_area_mm2 = PC_W * bank_h / 1e6
    b_m5_p = 8.640 if bank_area_mm2 > 3.0 else 5.760
    b_m6_p = 23.040 if bank_area_mm2 > 3.0 else 11.520
    b_m89_p = 23.040 if bank_area_mm2 > 3.0 else 11.520
    max_wl = 350 if bank_area_mm2 <= 3.0 else 450
    diode_hpwl_dbu = 180000 if bank_area_mm2 <= 3.0 else 220000
    m_cells = " ".join([tile_name, CTRL_NAME] + [m for m, *_ in SOUTH_8T_SRAMS])
    st_pairs_tcl = " ".join(f'[list "{pfx}" {int(round(ty * 1000))}]' for pfx, ty in st_targets)

    b_odb = wroot / f"{bank_name}.odb"
    b_def = wroot / f"{bank_name}.def"
    b_rv = wroot / f"{bank_name}_routed.v"
    b_spef = wroot / f"{bank_name}.spef"
    b_drc = wroot / f"{bank_name}.drc"
    b_lef = wroot / f"{bank_name}.lef"
    b_gd = wroot / "route.guide"

    tcl_p = wroot / f"run_{bank_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {min(8, threads)}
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
set_max_transition 220.0 [current_design]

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
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* bk_* csr_* cfg_* compact_* stat_* bist_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

tapcell -halo_width_x 1.0 -halo_width_y 1.0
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

# Build exact macro-free + M5-PDN-free + FIRM-free 2D open_segs, place ALL registered pipe stations at their target Y, lock FFs FIRM, THEN run repair_design!
set _mboxes {{}}
foreach _mi [$blk getInsts] {{
  if {{[[$_mi getMaster] getType] eq "BLOCK"}} {{
    set _bb [$_mi getBBox]
    lappend _mboxes [list [expr {{[$_bb xMin] - 1080}}] [expr {{[$_bb yMin] - 1080}}] [expr {{[$_bb xMax] + 1080}}] [expr {{[$_bb yMax] + 1080}}]]
  }} elseif {{[$_mi getPlacementStatus] eq "FIRM"}} {{
    set _bb [$_mi getBBox]
    lappend _mboxes [list [expr {{[$_bb xMin] - 270}}] [$_bb yMin] [expr {{[$_bb xMax] + 270}}] [$_bb yMax]]
  }}
}}
set _m5x {{}}
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
        lappend _m5x [list [expr {{[$_pwb xMin] - 270}}] [expr {{[$_pwb xMax] + 270}}]]
      }}
    }}
  }}
}}
set _m5x [lsort -integer -index 0 $_m5x]; set _m5m {{}}
foreach _iv $_m5x {{
  if {{[llength $_m5m] == 0}} {{ lappend _m5m $_iv }} else {{
    set _l [lindex $_m5m end]
    if {{[lindex $_iv 0] <= [lindex $_l 1] + 270}} {{ lset _m5m end [list [lindex $_l 0] [expr {{max([lindex $_l 1], [lindex $_iv 1])}}]] }} else {{ lappend _m5m $_iv }}
  }}
}}
set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
set open_segs {{}}; set _seen_ry [dict create]
foreach row [$blk getRows] {{
  set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]
  if {{[dict exists $_seen_ry $ry]}} {{ continue }}
  dict set _seen_ry $ry 1
  set segs [list [list [expr {{$cx0 + 16200}}] [expr {{$cx1 - 4320}}]]]
  foreach mb $_mboxes {{
    if {{$ry + 270 > [lindex $mb 1] && $ry < [lindex $mb 3]}} {{
      set ns {{}}
      foreach sg $segs {{
        set a [lindex $sg 0]; set b [lindex $sg 1]; set x0 [lindex $mb 0]; set x1 [lindex $mb 2]
        if {{$x1 <= $a || $x0 >= $b}} {{ lappend ns $sg }} else {{
          if {{$x0 - $a >= 540}} {{ lappend ns [list $a $x0] }}
          if {{$b - $x1 >= 540}} {{ lappend ns [list $x1 $b] }}
        }}
      }}
      set segs $ns
    }}
  }}
  foreach _iv $_m5m {{
    set ns {{}}; set x0 [lindex $_iv 0]; set x1 [lindex $_iv 1]
    foreach sg $segs {{
      set a [lindex $sg 0]; set b [lindex $sg 1]
      if {{$x1 <= $a || $x0 >= $b}} {{ lappend ns $sg }} else {{
        if {{$x0 - $a >= 540}} {{ lappend ns [list $a $x0] }}
        if {{$b - $x1 >= 540}} {{ lappend ns [list $x1 $b] }}
      }}
    }}
    set segs $ns
  }}
  foreach sg $segs {{
    set _sa [lindex $sg 0]; set _sb [lindex $sg 1]
    while {{$_sb - $_sa > 2700}} {{ lappend open_segs [list $ry $rori $_sa [expr {{$_sa + 2700}}]]; set _sa [expr {{$_sa + 2700}}] }}
    if {{$_sb - $_sa >= 540}} {{ lappend open_segs [list $ry $rori $_sa $_sb] }}
  }}
}}
set open_segs [lsort -integer -index 0 $open_segs]; set nseg [llength $open_segs]
set seg_cur [lmap sg $open_segs {{ lindex $sg 2 }}]

proc snap_inst_2d {{inst want_x want_y pad lock_firm}} {{
  upvar 1 open_segs open_segs seg_cur seg_cur nseg nseg cx0 cx0
  set cw [[$inst getMaster] getWidth]
  set best -1; set bdist 2147483647
  foreach ywin {{12000 40000 120000}} {{
    set ylo [expr {{$want_y - $ywin}}]; set yhi [expr {{$want_y + $ywin}}]
    set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{ set mid [expr {{($lo + $hi) / 2}}]; if {{[lindex [lindex $open_segs $mid] 0] < $ylo}} {{ set lo [expr {{$mid + 1}}] }} else {{ set hi $mid }} }}
    set s0 $lo; set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{ set mid [expr {{($lo + $hi + 1) / 2}}]; if {{[lindex [lindex $open_segs $mid] 0] > $yhi}} {{ set hi [expr {{$mid - 1}}] }} else {{ set lo $mid }} }}
    set s1 $lo
    for {{set i $s0}} {{$i <= $s1}} {{incr i}} {{
      set sg [lindex $open_segs $i]; set curx [lindex $seg_cur $i]; set se [lindex $sg 3]
      if {{$curx + $cw <= $se}} {{
        set wx [expr {{min($se - $cw, max($curx, $want_x))}}]
        set d [expr {{abs([lindex $sg 0] - $want_y) + abs($wx - $want_x)}}]
        if {{$d < $bdist}} {{ set bdist $d; set best $i }}
      }}
    }}
    if {{$best >= 0}} {{ break }}
  }}
  if {{$best < 0}} {{
    for {{set i 0}} {{$i < $nseg}} {{incr i}} {{
      set sg [lindex $open_segs $i]; set curx [lindex $seg_cur $i]; set se [lindex $sg 3]
      if {{$curx + $cw <= $se}} {{
        set wx [expr {{min($se - $cw, max($curx, $want_x))}}]
        set d [expr {{abs([lindex $sg 0] - $want_y) + abs($wx - $want_x)}}]
        if {{$d < $bdist}} {{ set bdist $d; set best $i }}
      }}
    }}
  }}
  if {{$best >= 0}} {{
    set sg [lindex $open_segs $best]; set curx [lindex $seg_cur $best]; set se [lindex $sg 3]
    set wx [expr {{min($se - $cw, max($curx, $want_x))}}]
    set rx [expr {{$cx0 + ((int(($wx - $cx0 + 53) / 54)) * 54)}}]
    if {{$rx + $cw > $se}} {{ set rx [expr {{$cx0 + ((int(($curx - $cx0 + 53) / 54)) * 54)}}] }}
    $inst setOrient [lindex $sg 1]; $inst setLocation $rx [lindex $sg 0]
    $inst setPlacementStatus [expr {{$lock_firm ? "FIRM" : "PLACED"}}]
    if {{$rx + $cw + $pad > $curx}} {{ lset seg_cur $best [expr {{$rx + $cw + $pad}}] }}
    return 1
  }}
  return 0
}}

set st_targets [list {st_pairs_tcl}]
set _st_placed 0
foreach _inst [$blk getInsts] {{
  if {{[[$_inst getMaster] getType] eq "BLOCK" || [$_inst getPlacementStatus] eq "FIRM"}} {{ continue }}
  set _nm [$_inst getName]; set _ty [expr {{int(round(({south_top} + 26.0) * 1000))}}]; set _tx [expr {{int(round(({PC_W} * 0.5) * 1000))}}]
  foreach _sp $st_targets {{
    if {{[string match "*[lindex $_sp 0]*" $_nm]}} {{ set _ty [lindex $_sp 1]; break }}
  }}
  set _is_ff [string match "DFF*" [[$_inst getMaster] getName]]
  if {{[snap_inst_2d $_inst $_tx $_ty 540 $_is_ff]}} {{ incr _st_placed }}
}}
puts "PLACED_REV3_STATION_CELLS=$_st_placed open_segs=$nseg"

source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
catch {{ set_dont_touch [get_nets -quiet *clk*] }}
catch {{ set_dont_touch [get_cells -quiet u_ht_*] }}
catch {{ set_dont_touch [get_cells -quiet u_bug06_*] }}
estimate_parasitics -placement
repair_design -max_wire_length {max_wl}

set _rsz_moved 0
foreach _inst [$blk getInsts] {{
  if {{[[$_inst getMaster] getType] eq "BLOCK" || [$_inst getPlacementStatus] eq "FIRM"}} {{ continue }}
  set _loc [$_inst getLocation]
  if {{[snap_inst_2d $_inst [lindex $_loc 0] [lindex $_loc 1] 540 0]}} {{ incr _rsz_moved }}
}}
puts "SNAPPED_POST_RSZ=$_rsz_moved"

# Lean non-clock post-snap antenna diodes (HPWL >= {diode_hpwl_dbu/1000:.0f}um)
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
      snap_inst_2d $_di [expr {{([$_ibb xMin] + [$_ibb xMax]) / 2}}] [expr {{([$_ibb yMin] + [$_ibb yMax]) / 2}}] 216 0
      incr _pre_di
    }}
  }}
}}
puts "BANK_POSTSNAP_ANT_DIODES=$_pre_di"

foreach _n [$blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
global_route -guide_file {b_gd} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {b_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 45 -output_drc {b_drc} -verbose 1
check_antennas -report_file {wroot / f'{bank_name}_antennas.rpt'}

extract_parasitics -ext_model_file {eng.ASAP7_RCX}
write_spef {b_spef}
write_db {b_odb}
write_def {b_def}
write_verilog {b_rv}
write_abstract_lef {b_lef}
exit
""")

    log_p = wroot / f"openroad_{bank_name}.log"
    print(f"[REV3-BANK] Running {bank_name} ({PC_W:.3f}x{bank_h:.3f}um = {bank_area_mm2:.4f}mm2, {min(8,threads)}T) -> {log_p}", flush=True)
    with open(log_p, "w") as lf:
        p = subprocess.run([str(EDA_ROOT / "openroad_env/bin/openroad"), "-no_init", "-exit", str(tcl_p)], stdout=lf, stderr=subprocess.STDOUT, env=or_env())
    drc_b = b_drc.stat().st_size if b_drc.exists() else -1
    print(f"[REV3-BANK DONE] rc={p.returncode} drc_bytes={drc_b}", flush=True)
    assert p.returncode == 0 and drc_b == 0, f"{bank_name} route failed rc={p.returncode} drc={drc_b}"

    # 6. Dual-corner physical MIXED_LVT_SLVT swap + 3-corner SDFs + 3D-KCL dump (0.70V & 0.50V)
    swap_py = FC_DIR / "swap_vt_inplace.py"
    extra_libs = [str(south_libs_070[m]) for m, *_ in SOUTH_8T_SRAMS] + [str(bank_or_lib)]
    if ctrl_lib_real:
        extra_libs.append(str(ctrl_lib_real))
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
        for lb in extra_libs:
            cmd_vt += ["--extra-lib-070", lb, "--extra-lib-050", lb, "--extra-lib-ff", lb]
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
        sanitize_clean_lef(bank_lef_src, bank_lef, inset_m45=0.60, pg_pitch=23.04)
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
    t_v = wroot / f"{top_name}_mapped.v"
    eng.yosys_synth_glue(t_rtl, fc_lib_070, top_name, t_v, wroot / "yosys_fc.log")
    t_v.write_text(re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", t_v.read_text()))

    b_lef_u = annotate_macro_ant_lef(bank_lef, wroot / "ant_lefs")
    sl_lib_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\ncatch { set_dont_use ANT_DIODE_2F_CUST }\n"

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
    sp_pairs_tcl = " ".join(f'[list "{pfx}" {int(round(tx * 1000))} {int(round(ty * 1000))}]' for pfx, tx, ty in sp_targets)

    t_odb = wroot / f"{top_name}.odb"
    t_def = wroot / f"{top_name}.def"
    t_rv = wroot / f"{top_name}_routed.v"
    t_spef = wroot / f"{top_name}.spef"
    t_drc = wroot / f"{top_name}.drc"
    t_gd = wroot / "route.guide"

    fc_tcl = wroot / f"run_{top_name}.tcl"
    fc_tcl.write_text(f"""
set_thread_count {min(8, threads)}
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
set idx_sw 0; set idx_nw 0
foreach gp $global_pins {{
  if {{$gp == "clk" || $gp == "rst_n"}} {{
    place_pin -pin_name $gp -layer M4 -location [list 0.240 [expr {{4.320 + $idx_sw * 0.576}}]] -pin_size [list 0.480 0.024]
    incr idx_sw
  }} else {{
    set yp [expr {{{south_sp + bank_h + 2.160:.3f} + ($idx_nw % 200) * 0.288}}]
    set lyr [expr {{($idx_nw / 200) == 0 ? "M4" : "M6"}}]; set pw [expr {{$lyr == "M6" ? 0.032 : 0.024}}]
    place_pin -pin_name $gp -layer $lyr -location [list 0.240 $yp] -pin_size [list 0.480 $pw]
    incr idx_nw
  }}
}}

tapcell -halo_width_x 1.0 -halo_width_y 1.0
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name fc_grid -voltage_domains CORE
add_pdn_ring -grid fc_grid -layers {{M8 M9}} -widths {{1.600 1.600}} -spacings {{0.480 0.480}} -core_offsets {{0.960 0.960}}
add_pdn_stripe -grid fc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid fc_grid -layer M5 -width 0.120 -spacing 0.072 -pitch 8.640 -offset 0.300
add_pdn_stripe -grid fc_grid -layer M6 -width 0.288 -spacing 0.096 -pitch 17.280 -offset 0.528
add_pdn_stripe -grid fc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {die_w - 16.0:.3f} -offset 2.000
add_pdn_stripe -grid fc_grid -layer M8 -width 1.600 -spacing 0.800 -pitch 17.280 -offset 2.400
add_pdn_stripe -grid fc_grid -layer M9 -width 1.600 -spacing 0.800 -pitch 17.280 -offset 2.400
add_pdn_connect -grid fc_grid -layers {{M1 M5}}
add_pdn_connect -grid fc_grid -layers {{M5 M6}}
add_pdn_connect -grid fc_grid -layers {{M6 M9}}
add_pdn_connect -grid fc_grid -layers {{M7 M8}}
add_pdn_connect -grid fc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name fc_macro_grid -voltage_domains CORE -cells {{{bank_name}}} -orient {{R0}} -halo {{0.500 0.500}} -pin_direction vertical
add_pdn_connect -grid fc_macro_grid -layers {{M7 M8}}
pdngen

# Place Global Quorum Spine cells deterministically in North corridor BEFORE repair_design!
set sp_targets [list {sp_pairs_tcl}]
set _nr_raw {{}}; set _nr_seen [dict create]
foreach r [$blk getRows] {{
  set ry [lindex [$r getOrigin] 1]; set ry_um [expr {{double($ry) / double($dbu)}}]
  if {{$ry_um >= {south_sp + bank_h + 4.320:.3f} && $ry_um <= {die_h - 6.480:.3f} && ![dict exists $_nr_seen $ry]}} {{
    dict set _nr_seen $ry 1; lappend _nr_raw [list $ry [$r getOrient]]
  }}
}}
set _nr [lsort -integer -index 0 $_nr_raw]; set _sp_occ [dict create]; set _sp_cnt 0
foreach _inst [$blk getInsts] {{
  if {{[[$_inst getMaster] getType] eq "BLOCK" || [$_inst getPlacementStatus] eq "FIRM"}} {{ continue }}
  set _nm [$_inst getName]; set _tx [expr {{int(round({die_w * 0.5:.3f} * 1000))}}]; set _ty [expr {{int(round({south_sp + bank_h + 24.0:.3f} * 1000))}}]
  foreach _sp $sp_targets {{ if {{[string match "*[lindex $_sp 0]*" $_nm]}} {{ set _tx [lindex $_sp 1]; set _ty [lindex $_sp 2]; break }} }}
  set _cw [[$_inst getMaster] getWidth]
  set _ri 0; set _bd 2147483647
  for {{set i 0}} {{$i < [llength $_nr]}} {{incr i}} {{ set d [expr {{abs([lindex [lindex $_nr $i] 0] - $_ty)}}]; if {{$d < $_bd}} {{ set _bd $d; set _ri $i }} }}
  set _rinfo [lindex $_nr $_ri]; set _ry [lindex $_rinfo 0]; set _bk [expr {{$_tx / 20000}}]; set _key "$_ry,$_bk"
  set _rx [expr {{[dict exists $_sp_occ $_key] ? [dict get $_sp_occ $_key] : ($cx0 + (int(($_tx - $cx0 + 53) / 54)) * 54)}}]
  $_inst setOrient [lindex $_rinfo 1]; $_inst setLocation $_rx $_ry
  $_inst setPlacementStatus [expr {{[string match "DFF*" [[$_inst getMaster] getName]] ? "FIRM" : "PLACED"}}]
  dict set _sp_occ $_key [expr {{$cx0 + ((int(($_rx + $_cw + 540 - $cx0 + 53) / 54)) * 54)}}]
  incr _sp_cnt
}}
puts "PLACED_TOP_QUORUM_SPINE=$_sp_cnt"

source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
catch {{ set_dont_touch [get_nets -quiet *clk*] }}
catch {{ set_dont_touch [get_cells -quiet u_fc_*] }}
estimate_parasitics -placement
repair_design -max_wire_length 450

foreach _n [$blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
global_route -guide_file {t_gd} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {t_gd} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 45 -output_drc {t_drc} -verbose 1
check_antennas -report_file {wroot / f'{top_name}_antennas.rpt'}

extract_parasitics -ext_model_file {eng.ASAP7_RCX}
write_spef {t_spef}
write_db {t_odb}
write_def {t_def}
write_verilog {t_rv}
exit
""")
    log_p = wroot / f"openroad_{top_name}.log"
    with open(log_p, "w") as lf:
        p = subprocess.run([str(EDA_ROOT / "openroad_env/bin/openroad"), "-no_init", "-exit", str(fc_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env())
    drc_b = t_drc.stat().st_size if t_drc.exists() else -1
    assert p.returncode == 0 and drc_b == 0, f"{top_name} route failed rc={p.returncode} drc={drc_b}"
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
