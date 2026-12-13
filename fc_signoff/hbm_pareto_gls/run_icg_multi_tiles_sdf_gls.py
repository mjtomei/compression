#!/usr/bin/env python3
"""Hero Multi-Lane Per-Lane ICGx4 Tile 3-Level Real 3D-.spef SDF-GLS + Atomic Partial-Mask SDF-VCD Dumper.

100% local spark-424d CPU, 0% windows-wsl load!
Supports BOTH multi-lane Hero ICGx4 tiles:
  1. d2_quad_4lane_tile_8t_icg (4x d2_dense_1l_bitpar_lane_tile_8t_icg, lane_en[3:0], 322,684 REAL 3D-.spef SDF cells!)
  2. d3_dual_2lane_tile_8t_icg (2x d3_dense_1l_bitpar_lane_tile_8t_icg, lane_en[1:0], 214,249+ REAL 3D-.spef SDF cells!)

Verifies in EVERY operational corner (3-PVT clean + 3-PVT noisy_clk_io + live overclock cliff):
  - Explicit t=0 1'bx boot proof
  - Phase 0a (Sync-Reset-Safe): rst_n=0 with lane_en=0 STILL clocks ALL N/N u_l*.u_lane_icg.GCLK!
  - Phase 0b (Pipeline Flush): rst_n=0 with lane_en=all-1 flushes SRAMs/HFV3 cleanly out of 1'bx
  - Phase 1 (0/N Gated Idle): lane_en=0 -> LITERAL 0 GCLK edges across ALL N/N lanes while lane_in toggles!
  - Phase 2a (1/N Single-Lane Mask): lane_en=1 -> ONLY u_l0 toggles (32 edges), ALL other N-1 lanes = LITERAL 0!
  - Phase 2b (Alternating Mask, N>=4): lane_en=4'b0101 -> ONLY u_l0 & u_l2 toggle, u_l1 & u_l3 = LITERAL 0!
  - Phase 2c (N/N Full Active Neural, 160c): ALL N/N lanes active (160/160 GCLK), 0 runts, V=0/0/0, x=0, 6/6 bit-exact CRC!
  - Phase 3 (Clean Shutdown): lane_en=0 -> LITERAL 0 GCLK edges return across ALL N/N lanes!
  - Atomic real 3D-.spef SDF-VCDs (mask_0ofN, mask_1ofN, mask_NofN x 0.70V & 0.50V) in results/per_lane_icg_vcds/ for %57!
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from run_phase2a_bank_bug05fix import strip_non_stdcell_cells

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
SDF_DIR = GLS / "tiles_banks_sdf"
ICG_LANES = GLS / "icg_lanes_work"
WK = GLS / "icg_tiles_work"
WK.mkdir(exist_ok=True)
VCD_OUT = Path("/home/matt/compression/results/per_lane_icg_vcds")
VCD_OUT.mkdir(parents=True, exist_ok=True)

LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

BASE_LEAF_NETS = [
    GLS / "pass1_bug03fix_work/blk_exactnorm_96_p6_u60_part256.v",
    GLS / "pass1_work/blk_nibble_softmax_p10_u60_part256.v",
    GLS / "pass1_work/blk_tans4b_p7_u60_part256.v",
]
D2_HFV3_NET = GLS / "hfv3_ctrl_work/blk_hfv3_online_ctrl_d78_part256.v"
D3_HFV3_NET = GLS / "hfv3_ctrl_work/blk_hfv3_online_ctrl_d162_part256.v"


def leaf_sdfs_for_lane(kind: str, tag: str) -> list[tuple[str, Path]]:
    if kind == "d2":
        return [
            ("u_hfv3_ctrl", GLS / f"hfv3_ctrl_work/blk_hfv3_online_ctrl_d78_{tag}_part256.sdf"),
            ("u_en_0",      GLS / f"pass1_bug03fix_work/blk_exactnorm_96_p6_u60_{tag}_part256.sdf"),
            ("u_en_1",      GLS / f"pass1_bug03fix_work/blk_exactnorm_96_p6_u60_{tag}_part256.sdf"),
            ("u_sm_0",      GLS / f"pass1_work/blk_nibble_softmax_p10_u60_{tag}_part256.sdf"),
            ("u_sm_1",      GLS / f"pass1_work/blk_nibble_softmax_p10_u60_{tag}_part256.sdf"),
            ("u_tans_0",    GLS / f"pass1_work/blk_tans4b_p7_u60_{tag}_part256.sdf"),
            ("u_tans_1",    GLS / f"pass1_work/blk_tans4b_p7_u60_{tag}_part256.sdf"),
        ]
    return [
        ("u_hfv3_ctrl", GLS / f"hfv3_ctrl_work/blk_hfv3_online_ctrl_d162_{tag}_part256.sdf"),
        ("u_en_0",      GLS / f"pass1_bug03fix_work/blk_exactnorm_96_p6_u60_{tag}_part256.sdf"),
        ("u_en_1",      GLS / f"pass1_bug03fix_work/blk_exactnorm_96_p6_u60_{tag}_part256.sdf"),
        ("u_en_2",      GLS / f"pass1_bug03fix_work/blk_exactnorm_96_p6_u60_{tag}_part256.sdf"),
        ("u_sm_0",      GLS / f"pass1_work/blk_nibble_softmax_p10_u60_{tag}_part256.sdf"),
        ("u_sm_1",      GLS / f"pass1_work/blk_nibble_softmax_p10_u60_{tag}_part256.sdf"),
        ("u_tans_0",    GLS / f"pass1_work/blk_tans4b_p7_u60_{tag}_part256.sdf"),
        ("u_tans_1",    GLS / f"pass1_work/blk_tans4b_p7_u60_{tag}_part256.sdf"),
    ]


def prep_tile(spec: dict) -> dict:
    mod = spec["mod"]
    lane_mod = spec["lane_mod"]
    n_lanes = spec["n_lanes"]
    tdir = WK / mod
    net_p = tdir / f"{mod}_routed.v"
    assert net_p.exists(), f"Missing {net_p}"
    raw = net_p.read_text()

    n_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw, re.M))
    n_hb = len(re.findall(r"^\s*HB\d+xp\w+\s+", raw, re.M))
    n_inv13 = len(re.findall(r"^\s*INVx13_ASAP7_75t_SL\s+", raw, re.M))

    tile_sdfs = {}
    std_counts = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        src_sdf = SDF_DIR / f"{mod}_{tag}.sdf"
        assert src_sdf.exists(), f"Missing {src_sdf}"
        f1 = tdir / f"{mod}_{tag}_fold.sdf"
        f2 = tdir / f"{mod}_{tag}_stdonly.sdf"
        normalize_sdf(src_sdf, f1, fold_interconnect=True)
        std_counts[tag] = strip_non_stdcell_cells(f1, f2)
        tile_sdfs[tag] = f2
    assert std_counts["070v_tt"] == std_counts["050v_tt"] == std_counts["ff_hold"], f"SDF mismatch {mod}: {std_counts}"

    ldir = ICG_LANES / lane_mod
    lane_v = ldir / f"{lane_mod}_exact_clk.v"
    gpu_v = ldir / f"{lane_mod}_gpu_models.v"
    assert lane_v.exists() and gpu_v.exists(), f"Run {lane_mod} first so {lane_v} exists!"
    lane_sdfs = {tag: ldir / f"{lane_mod}_{tag}_stdonly.sdf" for tag in ("070v_tt", "050v_tt", "ff_hold")}
    lane_std = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', (SDF_DIR / f"{lane_mod}_070v_tt.sdf").read_text()))
    leaf_list_70 = leaf_sdfs_for_lane(spec["kind"], "070v_tt")
    leaf_cells_per_lane = sum(len(re.findall(r"\(CELL\b", sp.read_text())) for _, sp in leaf_list_70)
    tot_cells = std_counts["070v_tt"] + n_lanes * (lane_std + leaf_cells_per_lane)

    extra_v = [gpu_v, D2_HFV3_NET if spec["kind"] == "d2" else D3_HFV3_NET, lane_v]
    print(
        f"=== {mod}: L1={std_counts['070v_tt']:,} (INVx13={n_inv13}, ASR={n_asr}, HB={n_hb}) "
        f"+ {n_lanes}x {lane_mod} ({n_lanes*lane_std:,}) + {n_lanes*len(leaf_list_70)} leaves ({n_lanes*leaf_cells_per_lane:,}) "
        f"= {tot_cells:,} REAL 3D-.spef SDF CELLS ===",
        flush=True,
    )
    return {
        **spec,
        "tdir": tdir,
        "net_p": net_p,
        "tile_sdfs": tile_sdfs,
        "lane_sdfs": lane_sdfs,
        "extra_v": extra_v,
        "top_stdcells": std_counts["070v_tt"],
        "lane_stdcells": lane_std,
        "leaf_sdf_cells_total": n_lanes * leaf_cells_per_lane,
        "total_sdf_cells": tot_cells,
        "dff_async": n_asr,
        "hb_cells": n_hb,
        "invx13_htree_cells": n_inv13,
    }


def ann_lines_for(info: dict, tag: str) -> list[str]:
    lines = [f'    $sdf_annotate("{info["tile_sdfs"][tag]}", dut);']
    lsdfs = leaf_sdfs_for_lane(info["kind"], tag)
    for k in range(info["n_lanes"]):
        lines.append(f'    $sdf_annotate("{info["lane_sdfs"][tag]}", dut.u_l{k});')
        for mi, sp in lsdfs:
            lines.append(f'    $sdf_annotate("{sp}", dut.u_l{k}.{mi});')
    return lines


def run_tile_corner(info: dict, c: dict) -> tuple[str, str, dict]:
    mod, cn, fq, n_lanes = info["mod"], c["cn"], c["fq"], info["n_lanes"]
    lw = info["lane_w"]
    tot_w = n_lanes * lw
    tdir: Path = info["tdir"]
    T = 1.0 / fq
    tb = tdir / f"tb_{mod}_{cn}.v"
    bp = tdir / f"sim_{mod}_{cn}"
    ann = ann_lines_for(info, c["tag"])

    noisy = c.get("noisy")
    if noisy:
        seed = (abs(hash(f"{mod}:{cn}")) ^ 0x1C642026) & 0x7FFFFFFF
        jp, jd = noisy["j_per_ps"] / 1000.0, noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        elo, ehi = noisy["den_ps"][0] / 1000.0, noisy["den_ps"][1] / 1000.0
        osu, ohd = noisy["out_win_ps"]
        clk_blk = f"""  real clk_half_ns = {T/2:.6f};
  reg clk = 1'b0;
  integer j_seed = 32'h{seed:08X};
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
  real cur_din = {(dlo+dhi)/2:.6f}, cur_den = {(elo+ehi)/2:.6f};
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0, last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
  real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  reg arm_mon = 1'b0;
  initial begin
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
      cur_din  = {dlo:.6f} + (({{$random(j_seed)}} % 10001) / 10000.0) * {dhi-dlo:.6f};
      cur_den  = {elo:.6f} + (({{$random(j_seed)}} % 10001) / 10000.0) * {ehi-elo:.6f};
      if (cur_din*1000.0 < min_din_ps) min_din_ps = cur_din*1000.0;
      if (cur_din*1000.0 > max_din_ps) max_din_ps = cur_din*1000.0;
      t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
      t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
      clk = 1'b1;
      if (last_clk_rise_t > 0.0) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t)*1000.0;
      end
      last_clk_rise_t = $realtime;
      if ((t_hi_ns*1000.0) < min_hi_ps) min_hi_ps = t_hi_ns*1000.0;
      if ((t_hi_ns*1000.0) > max_hi_ps) max_hi_ps = t_hi_ns*1000.0;
      #(t_hi_ns); clk = 1'b0; #(t_lo_ns);
    end
  end"""
        din_e, den_e = "cur_din", "cur_den"
        mon_blk = f"""  always @(lane_out) begin
    if (arm_mon) begin
      last_out_chg_t = $realtime;
      if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
      end
    end
  end
  always @(posedge clk) begin
    if (arm_mon) begin
      if (^lane_out === 1'bx || ^lane_out === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
        if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end"""
        ns_disp = '$display("TILE_NOISY per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_blk = f"  reg clk = 1'b0;\n  always #({T/2:.6f}) clk = ~clk;\n  reg arm_mon = 1'b0;"
        din_e, den_e = f"{c['drv_in']:.6f}", f"{c['drv_en']:.6f}"
        mon_blk = ""
        ns_disp = ""

    runt_thr_ps = 0.40 * (T * 500.0)
    gclk_mons = []
    for k in range(n_lanes):
        gclk_mons.append(f"""  always @(posedge dut.u_l{k}.u_lane_icg.GCLK) begin
    if (phase_id == 0) p0_gclk[{k}] = p0_gclk[{k}] + 1;
    else if (phase_id == 1) p1_gclk[{k}] = p1_gclk[{k}] + 1;
    else if (phase_id == 21) p2a_gclk[{k}] = p2a_gclk[{k}] + 1;
    else if (phase_id == 22) p2b_gclk[{k}] = p2b_gclk[{k}] + 1;
    else if (phase_id == 2) p2_gclk[{k}] = p2_gclk[{k}] + 1;
    else if (phase_id == 3) p3_gclk[{k}] = p3_gclk[{k}] + 1;
    if (track_mpw && last_fall[{k}] > 0.0) begin
      if ((($realtime - last_fall[{k}])*1000.0) < min_lo_ps) min_lo_ps = ($realtime - last_fall[{k}])*1000.0;
      if ((($realtime - last_fall[{k}])*1000.0) < {runt_thr_ps:.3f}) runt_v = runt_v + 1;
    end
    last_rise[{k}] = $realtime;
  end
  always @(negedge dut.u_l{k}.u_lane_icg.GCLK) begin
    if (track_mpw && last_rise[{k}] > 0.0) begin
      if ((($realtime - last_rise[{k}])*1000.0) < min_hi_ps_g) min_hi_ps_g = ($realtime - last_rise[{k}])*1000.0;
      if ((($realtime - last_rise[{k}])*1000.0) < {runt_thr_ps:.3f}) runt_v = runt_v + 1;
    end
    last_fall[{k}] = $realtime;
  end""")

    fmt_arr = lambda nm: ",".join(f"{nm}[{k}]" for k in range(n_lanes))
    pct_arr = ",".join(["%0d"] * n_lanes)
    alt_mask = "4'b0101" if n_lanes == 4 else f"{n_lanes}'b10"

    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
{clk_blk}
  reg rst_n = 1'b0, mode_enc = 1'b1;
  reg [3:0] stream_id = 4'd3;
  reg [{n_lanes-1}:0] lane_en = {n_lanes}'d0;
  reg [{tot_w-1}:0] lane_in = {tot_w}'d0;
  wire [{tot_w-1}:0] lane_out;
  {mod} dut (.clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out));
{mon_blk}

  integer phase_id = 0, runt_v = 0;
  integer p0_gclk [0:{n_lanes-1}], p1_gclk [0:{n_lanes-1}], p2a_gclk [0:{n_lanes-1}], p2b_gclk [0:{n_lanes-1}], p2_gclk [0:{n_lanes-1}], p3_gclk [0:{n_lanes-1}];
  real last_rise [0:{n_lanes-1}], last_fall [0:{n_lanes-1}];
  real min_hi_ps_g = 99999.0, min_lo_ps = 99999.0;
  reg track_mpw = 1'b0;
{chr(10).join(gclk_mons)}

  reg [63:0] lfsr = 64'hD204_8700_2026_1C64;
  reg [63:0] crc = 64'hCBF29CE484222325;
  integer i, k, x_v = 0, x_v_gated = 0, toggles = 0;
  reg [{tot_w-1}:0] prev_o = {tot_w}'d0;
  reg t0_x = 1'b0;

  initial begin
    for (k = 0; k < {n_lanes}; k = k + 1) begin
      p0_gclk[k] = 0; p1_gclk[k] = 0; p2a_gclk[k] = 0; p2b_gclk[k] = 0; p2_gclk[k] = 0; p3_gclk[k] = 0;
      last_rise[k] = -100.0; last_fall[k] = -100.0;
    end
{chr(10).join(ann)}
    #0.02;
    if (^lane_out === 1'bx) t0_x = 1'b1;

    // Phase 0a: Sync-reset-safe proof with lane_en=0 & rst_n=0 (32c) -> ALL N/N lanes receive reset clocks!
    phase_id = 0; rst_n = 1'b0; lane_en = {n_lanes}'d0;
    for (i = 0; i < 32; i = i + 1) @(posedge clk);

    // Phase 0b: Full pipeline/SRAM flush with rst_n=0 & lane_en=all-1!
    phase_id = 9; lane_en <= #({den_e}) {{{n_lanes}{{1'b1}}}};
    for (i = 0; i < {info['flush_cyc']}; i = i + 1) @(posedge clk);
    track_mpw = 1'b1;

    // Release rst_n cleanly away from u_l2 clock edge (4.65ns broadcast wire) & gate all lanes OFF
    rst_n <= #(0.200) 1'b1;
    lane_en <= #({den_e}) {n_lanes}'d0;
    for (i = 0; i < 12; i = i + 1) @(posedge clk);

    // Phase 1: 0/N Gated Idle (32c) while lane_in actively toggles!
    phase_id = 1;
    for (i = 0; i < 32; i = i + 1) begin
      lane_in <= #({din_e}) (i[0] ? {{{n_lanes}{{16'hAAAA}}}} : {{{n_lanes}{{16'h5555}}}});
      @(posedge clk);
      if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v_gated = x_v_gated + 1;
    end

    // Phase 2a: 1/N Single-Lane Partial Mask (lane_en = 1 -> ONLY u_l0 toggles, others = LITERAL 0!)
    phase_id = 9; lane_en <= #({den_e}) {n_lanes}'d1;
    for (i = 0; i < 4; i = i + 1) @(posedge clk);
    phase_id = 21;
    for (i = 0; i < 32; i = i + 1) begin
      lfsr = {{lfsr[62:0], lfsr[63]^lfsr[62]^lfsr[60]^lfsr[59]}};
      lane_in <= #({din_e}) lfsr[{tot_w-1}:0];
      @(posedge clk);
    end

    // Phase 2b: Alternating Mask ({alt_mask})!
    phase_id = 9; lane_en <= #({den_e}) {alt_mask};
    for (i = 0; i < 4; i = i + 1) @(posedge clk);
    phase_id = 22;
    for (i = 0; i < 32; i = i + 1) begin
      lfsr = {{lfsr[62:0], lfsr[63]^lfsr[62]^lfsr[60]^lfsr[59]}};
      lane_in <= #({din_e}) lfsr[{tot_w-1}:0];
      @(posedge clk);
    end

    // Phase 2c: N/N Full Active Neural (160c)!
    phase_id = 9; lane_en <= #({den_e}) {{{n_lanes}{{1'b1}}}};
    for (i = 0; i < 12; i = i + 1) @(posedge clk);
    arm_mon = 1'b1; phase_id = 2;
    for (i = 0; i < 160; i = i + 1) begin
      lfsr = {{lfsr[62:0], lfsr[63]^lfsr[62]^lfsr[60]^lfsr[59]}};
      lane_in <= #({din_e}) lfsr[{tot_w-1}:0];
      @(posedge clk);
      if (i >= 48) begin
        if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v = x_v + 1;
        if (lane_out !== prev_o) toggles = toggles + 1;
        prev_o = lane_out;
        crc = (crc ^ {{{64-tot_w if tot_w < 64 else 0}'d0, lane_out}}) * 64'h100000001B3;
      end
    end

    // Phase 3: Clean Shutdown (lane_en = 0 -> LITERAL 0 GCLK across ALL N/N lanes!)
    arm_mon = 1'b0; phase_id = 9; lane_en <= #({den_e}) {n_lanes}'d0;
    for (i = 0; i < 4; i = i + 1) @(posedge clk);
    phase_id = 3;
    for (i = 0; i < 32; i = i + 1) begin
      lane_in <= #({din_e}) (i[0] ? {{{n_lanes}{{16'hF0F0}}}} : {{{n_lanes}{{16'h0F0F}}}});
      @(posedge clk);
      if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v_gated = x_v_gated + 1;
    end

    {ns_disp}
    $display("TILE_GATING p0=[{pct_arr}] p1=[{pct_arr}] p2a=[{pct_arr}] p2b=[{pct_arr}] p2=[{pct_arr}] p3=[{pct_arr}] mpw=%0.1f/%0.1f runt=%0d xg=%0d",
             {fmt_arr('p0_gclk')}, {fmt_arr('p1_gclk')}, {fmt_arr('p2a_gclk')}, {fmt_arr('p2b_gclk')}, {fmt_arr('p2_gclk')}, {fmt_arr('p3_gclk')},
             min_hi_ps_g, min_lo_ps, runt_v, x_v_gated);
    $display("TILE_SUMMARY mod={mod} cn={cn} t0x=%0d xV=%0d tog=%0d crc=%016h", t0_x, x_v, toggles, crc);
    $finish;
  end
endmodule
""".replace("{0'd0, lane_out}", "lane_out"))
    subprocess.run(
        [IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
         str(LIB), str(MEM), *[str(p) for p in BASE_LEAF_NETS], *[str(p) for p in info["extra_v"]], str(info["net_p"]), str(tb)],
        check=True, capture_output=True,
    )
    plus = [
        f"+SRAM_DELAY_NS={c['sram']:.4f}",
        f"+ROM_DELAY_NS={c['rom']:.4f}",
        f"+MV_TCQ_NS={c['mv']:.4f}",
    ]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=600)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    (tdir / f"{mod}_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = (32 + info["flush_cyc"] + 12.0) * T
    sv = hv = rv = 0
    samps = []
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_rst:
            k = mm.group(1)
            if k == "setup": sv += 1
            elif k == "hold": hv += 1
            else: rv += 1
            if len(samps) < 6: samps.append(ln.strip())

    ms = re.search(r"TILE_SUMMARY mod=\S+ cn=\S+ t0x=(\d+) xV=(\d+) tog=(\d+) crc=([0-9a-fxz]+)", out)
    mg = re.search(r"TILE_GATING p0=\[([^\]]+)\] p1=\[([^\]]+)\] p2a=\[([^\]]+)\] p2b=\[([^\]]+)\] p2=\[([^\]]+)\] p3=\[([^\]]+)\] mpw=([0-9.]+)/([0-9.]+) runt=(\d+) xg=(\d+)", out)
    mn = re.search(r"TILE_NOISY per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)

    t0x = bool(int(ms.group(1))) if ms else False
    xv = int(ms.group(2)) if ms else -1
    tog = int(ms.group(3)) if ms else 0
    crc = ms.group(4) if ms else ""

    gm = None
    if mg:
        pi = lambda s: [int(x) for x in s.split(",")]
        gm = {
            "p0_sync_rst_gclk": pi(mg.group(1)),
            "p1_gated_0ofN_gclk": pi(mg.group(2)),
            "p2a_mask_1ofN_gclk": pi(mg.group(3)),
            "p2b_mask_alt_gclk": pi(mg.group(4)),
            "p2_active_NofN_gclk": pi(mg.group(5)),
            "p3_shutdown_0ofN_gclk": pi(mg.group(6)),
            "min_gclk_hi_ps": float(mg.group(7)),
            "min_gclk_lo_ps": float(mg.group(8)),
            "gclk_runt_viols": int(mg.group(9)),
            "gated_x_viols": int(mg.group(10)),
        }

    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None

    if c.get("cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and sv > 0 and xv > 0) else "CLIFF_FAILED"
    else:
        exp_p2a = [32] + [0] * (n_lanes - 1)
        exp_p2b = [32, 0, 32, 0] if n_lanes == 4 else [0, 32]
        icg_ok = bool(gm) and (
            all(g >= 31 for g in gm["p0_sync_rst_gclk"])
            and all(g == 0 for g in gm["p1_gated_0ofN_gclk"])
            and gm["p2a_mask_1ofN_gclk"] == exp_p2a
            and gm["p2b_mask_alt_gclk"] == exp_p2b
            and all(g == 160 for g in gm["p2_active_NofN_gclk"])
            and all(g == 0 for g in gm["p3_shutdown_0ofN_gclk"])
            and gm["gclk_runt_viols"] == 0
            and gm["gated_x_viols"] == 0
        )
        out_ok = (not noisy) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and t0x and xv == 0 and tog > 40 and "x" not in crc and icg_ok and out_ok) else "FAIL"

    r = {
        "status": st, "freq_ghz": fq, "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "xprop_violations": xv, "toggles": tog, "crc64": crc,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
        "icg_metrics": gm, "sample_viols": samps, "sim_s": round(dt, 1),
    }
    if nm: r["noisy_metrics"] = nm
    gs = f" p1={gm['p1_gated_0ofN_gclk']} p2a={gm['p2a_mask_1ofN_gclk']} p2b={gm['p2b_mask_alt_gclk']} p3={gm['p3_shutdown_0ofN_gclk']} runt={gm['gclk_runt_viols']}" if gm else ""
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{info['short']:10s}:{cn:28s}] {st:15s} x={xv} V={sv}/{hv}/{rv} crc={crc[:8]}{gs}{ns} ({dt:.1f}s)", flush=True)
    return mod, cn, r


def dump_tile_vcd(info: dict, mode: str, tag: str, fq: float, drv_in: float, drv_en: float, sram: float, rom: float, mv: float) -> dict:
    mod, n_lanes, lw = info["mod"], info["n_lanes"], info["lane_w"]
    tot_w = n_lanes * lw
    tdir: Path = info["tdir"]
    T = 1.0 / fq
    vname = f"{mod}_{mode}_{tag}.vcd"
    final_v = VCD_OUT / vname
    tmp_v = VCD_OUT / f".{vname}.tmp"
    tb = tdir / f"tb_vcd_{mod}_{mode}_{tag}.v"
    bp = tdir / f"sim_vcd_{mod}_{mode}_{tag}"
    ann = ann_lines_for(info, tag)
    n_win = 64

    if mode.startswith("mask_0of"):
        mask_val = f"{n_lanes}'d0"
        stim = "@(posedge clk);"
    elif mode.startswith("mask_1of"):
        mask_val = f"{n_lanes}'d1"
        stim = f"lfsr = {{lfsr[62:0], lfsr[63]^lfsr[62]^lfsr[60]^lfsr[59]}}; lane_in <= #({drv_in:.6f}) lfsr[{tot_w-1}:0]; @(posedge clk);"
    else:
        mask_val = f"{{{n_lanes}{{1'b1}}}}"
        stim = f"lfsr = {{lfsr[62:0], lfsr[63]^lfsr[62]^lfsr[60]^lfsr[59]}}; lane_in <= #({drv_in:.6f}) lfsr[{tot_w-1}:0]; @(posedge clk);"

    gclk_mons = [f"  always @(posedge dut.u_l{k}.u_lane_icg.GCLK) if (win_on) win_gclk[{k}] = win_gclk[{k}] + 1;" for k in range(n_lanes)]
    fmt_arr = ",".join(f"win_gclk[{k}]" for k in range(n_lanes))
    pct_arr = ",".join(["%0d"] * n_lanes)

    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
  reg clk = 1'b0;
  always #({T/2:.6f}) clk = ~clk;
  reg rst_n = 1'b0, mode_enc = 1'b1;
  reg [3:0] stream_id = 4'd3;
  reg [{n_lanes-1}:0] lane_en = {{{n_lanes}{{1'b1}}}};
  reg [{tot_w-1}:0] lane_in = {tot_w}'d0;
  wire [{tot_w-1}:0] lane_out;
  {mod} dut (.clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out));

  reg win_on = 1'b0;
  integer win_gclk [0:{n_lanes-1}], i, k;
{chr(10).join(gclk_mons)}
  reg [63:0] lfsr = 64'hD204_8700_2026_1C64;
  real t_s = 0.0, t_e = 0.0;

  initial begin
    for (k = 0; k < {n_lanes}; k = k + 1) win_gclk[k] = 0;
{chr(10).join(ann)}
    rst_n = 1'b0; lane_en = {{{n_lanes}{{1'b1}}}};
    for (i = 0; i < {info['flush_cyc']}; i = i + 1) @(posedge clk);
    rst_n <= #({drv_en:.6f}) 1'b1;
    lane_en <= #({drv_en:.6f}) {mask_val};
    for (i = 0; i < 48; i = i + 1) begin {stim} end
    $dumpfile("{tmp_v}");
    $dumpvars(2, dut);
    $dumpon;
    t_s = $realtime; win_on = 1'b1;
    for (i = 0; i < {n_win}; i = i + 1) begin {stim} end
    win_on = 1'b0; t_e = $realtime;
    $dumpoff;
    $display("TILE_ICG_VCD mode={mode} tag={tag} gclk=[{pct_arr}] t_start=%0.3f t_end=%0.3f", {fmt_arr}, t_s, t_e);
    $finish;
  end
endmodule
""")
    subprocess.run(
        [IV, "-g2012", "-gspecify", "-Ttyp", "-o", str(bp),
         str(LIB), str(MEM), *[str(p) for p in BASE_LEAF_NETS], *[str(p) for p in info["extra_v"]], str(info["net_p"]), str(tb)],
        check=True, capture_output=True,
    )
    plus = [f"+SRAM_DELAY_NS={sram:.4f}", f"+ROM_DELAY_NS={rom:.4f}", f"+MV_TCQ_NS={mv:.4f}"]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=600)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and tmp_v.exists(), f"VCD failed {vname}:\n{out[-1000:]}"
    assert len(re.findall(r"SDF ERROR:", out)) == 0, f"SDF ERROR in {vname}!"
    mm = re.search(r"TILE_ICG_VCD mode=(\S+) tag=(\S+) gclk=\[([^\]]+)\] t_start=([0-9.]+) t_end=([0-9.]+)", out)
    assert mm, f"Missing marker in {vname}"
    gclks = [int(x) for x in mm.group(3).split(",")]
    if mode.startswith("mask_0of"):
        assert sum(gclks) == 0, f"Expected 0 GCLKs in {vname}, got {gclks}"
    elif mode.startswith("mask_1of"):
        assert gclks[0] == n_win and sum(gclks[1:]) == 0, f"Expected [{n_win},0..] in {vname}, got {gclks}"
    else:
        assert all(g == n_win for g in gclks), f"Expected all {n_win} in {vname}, got {gclks}"
    os.replace(tmp_v, final_v)
    rec = {
        "module": mod, "mode": mode, "corner": tag, "freq_ghz": fq, "period_ns": round(T, 6),
        "top_scope": f"tb_{mod}.dut", "vcd_path": str(final_v), "size_bytes": final_v.stat().st_size,
        "lane_gclk_edges": gclks, "t_start_ns": float(mm.group(4)), "t_end_ns": float(mm.group(5)), "sim_s": round(dt, 1),
    }
    print(f"  [TILE_VCD:{info['short']}:{mode:9s}:{tag}] {vname} ({rec['size_bytes']/1e6:.2f}MB) gclk={gclks} ({dt:.1f}s)", flush=True)
    return rec


SPECS = [
    {
        "mod": "d2_quad_4lane_tile_8t_icg", "short": "D2_QUAD", "kind": "d2",
        "lane_mod": "d2_dense_1l_bitpar_lane_tile_8t_icg", "n_lanes": 4, "lane_w": 16, "flush_cyc": 156,
        "s70": 0.1769, "s50": 0.5372, "sff": 0.1360, "r70": 0.1150, "r50": 0.3800, "rff": 0.0920,
        "din70": 0.080, "den70": 0.720, "din50": 1.400, "den50": 1.200, "dinff": 0.080, "denff": 0.700,
        "nin70": (50.0, 120.0), "nen70": (690.0, 750.0),
        "nin50": (1320.0, 1480.0), "nen50": (1120.0, 1280.0),
        "ninff": (50.0, 120.0), "nenff": (670.0, 730.0),
        "fq70": 0.900, "fqff": 1.000,
        "fq_noisy70": 0.550, "fq_noisyff": 0.650,
        "cliff_fq": 1.800,
    },
    {
        "mod": "d3_dual_2lane_tile_8t_icg", "short": "D3_DUAL", "kind": "d3",
        "lane_mod": "d3_dense_1l_bitpar_lane_tile_8t_icg", "n_lanes": 2, "lane_w": 16, "flush_cyc": 96,
        "s70": 0.1796, "s50": 0.5442, "sff": 0.1380, "r70": 0.1430, "r50": 0.4120, "rff": 0.1100,
        "mv70": 0.440, "mv50": 0.850, "mvff": 0.360,
        "fq70": 0.800, "fqff": 0.800,
        "din70": 0.500, "den70": 0.350, "din50": 1.650, "den50": 1.000, "dinff": 0.450, "denff": 0.350,
        "nin70": (320.0, 360.0), "nen70": (320.0, 380.0),
        "nin50": (1550.0, 1750.0), "nen50": (950.0, 1050.0),
        "ninff": (220.0, 280.0), "nenff": (320.0, 380.0),
        "fq_noisy70": 0.260, "fq_noisy50": 0.160, "fq_noisyff": 0.290,
        "cliff_fq": 1.800,
    },
]


def main() -> None:
    t0 = time.perf_counter()
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    skip_vcd = "--no-vcd" in sys.argv
    only_cns = set()
    for a in sys.argv[1:]:
        if a.startswith("--corners="):
            only_cns.update(x for x in a.split("=", 1)[1].split(",") if x)
    out_p = GLS / "icg_multi_tiles_8t_sdf_gls.json"
    prev = json.loads(out_p.read_text()) if out_p.exists() else {"tiles": {}, "vcds": []}

    sel = [s for s in SPECS if (not only or s["short"] in only or s["mod"] in only)]
    assert sel, f"No matching specs for {only}"
    infos = [prep_tile(s) for s in sel]

    jobs = []
    for info in infos:
        fq70, fqff = info.get("fq70", 1.000), info.get("fqff", 1.000)
        fqn70, fqn50, fqnff = info.get("fq_noisy70", fq70), info.get("fq_noisy50", 0.342), info.get("fq_noisyff", fqff)
        for c in [
            {"cn": f"0p70v_tt_{fq70:.2f}ghz".replace(".", "p"), "tag": "070v_tt", "tmode": "typ", "fq": fq70, "drv_in": info["din70"], "drv_en": info["den70"], "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220)},
            {"cn": "0p50v_tt_0p342ghz", "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "drv_in": info["din50"], "drv_en": info["den50"], "sram": info["s50"], "rom": info["r50"], "mv": info.get("mv50", 0.500)},
            {"cn": f"ff_hold_{fqff:.2f}ghz".replace(".", "p"), "tag": "ff_hold", "tmode": "min", "fq": fqff, "drv_in": info["dinff"], "drv_en": info["denff"], "sram": info["sff"], "rom": info["rff"], "mv": info.get("mvff", 0.200)},
            {"cn": f"0p70v_tt_{str(fqn70).replace('.','p')[:4]}ghz_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": fqn70, "drv_in": info["din70"], "drv_en": info["den70"], "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220),
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": info["nin70"], "den_ps": info["nen70"], "out_win_ps": (80.0, 40.0)}},
            {"cn": "0p50v_tt_0p342ghz_noisy_clk_io" if fqn50 == 0.342 else f"0p50v_tt_{str(fqn50).replace('.','p')[:4]}ghz_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": fqn50, "drv_in": info["din50"], "drv_en": info["den50"], "sram": info["s50"], "rom": info["r50"], "mv": info.get("mv50", 0.500),
             "noisy": {"j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": info["nin50"], "den_ps": info["nen50"], "out_win_ps": (150.0, 80.0)}},
            {"cn": f"ff_hold_{str(fqnff).replace('.','p')[:4]}ghz_noisy_clk_io", "tag": "ff_hold", "tmode": "min", "fq": fqnff, "drv_in": info["dinff"], "drv_en": info["denff"], "sram": info["sff"], "rom": info["rff"], "mv": info.get("mvff", 0.200),
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": info["ninff"], "den_ps": info["nenff"], "out_win_ps": (80.0, 40.0)}},
            {"cn": f"0p70v_tt_cliff_{str(info['cliff_fq']).replace('.','p')[:4]}ghz", "tag": "070v_tt", "tmode": "typ", "fq": info["cliff_fq"], "drv_in": 0.100, "drv_en": 0.100, "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220), "cliff": True},
        ]:
            if (not only_cns) or (c["cn"] in only_cns):
                jobs.append((info, c))

    results = {
        **prev.get("tiles", {}),
        **{
            info["mod"]: {
                "short": info["short"], "n_lanes": info["n_lanes"],
                "top_stdcells": info["top_stdcells"], "lane_stdcells": info["lane_stdcells"],
                "leaf_sdf_cells_total": info["leaf_sdf_cells_total"], "total_sdf_cells": info["total_sdf_cells"],
                "dff_async": info["dff_async"], "hb_cells": info["hb_cells"], "invx13_htree_cells": info["invx13_htree_cells"],
                "corners": dict(prev.get("tiles", {}).get(info["mod"], {}).get("corners", {})) if only_cns else {},
            }
            for info in infos
        },
    }

    print(f"\n=== Running {len(jobs)} Multi-Lane Per-Lane ICGx4 Tile SDF-GLS Runs (100% local spark-424d!) ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for mod, cn, r in [f.result() for f in [ex.submit(run_tile_corner, info, c) for info, c in jobs]]:
            results[mod]["corners"][cn] = r

    for mod, md in results.items():
        fc = {r["crc64"] for cn, r in md["corners"].items() if "cliff" not in cn}
        md["cross_pvt_6corner_bit_exact"] = (len(fc) == 1 and all(r["status"] == "PASS" for cn, r in md["corners"].items() if "cliff" not in cn))
        md["passed"] = sum(1 for r in md["corners"].values() if r["status"] in ("PASS", "CLIFF_CONFIRMED"))
        md["total"] = len(md["corners"])

    vcds_by_key = {(v["module"], v["mode"], v["corner"]): v for v in prev.get("vcds", [])}
    if not skip_vcd:
        vjobs = []
        for info in infos:
            c50 = results[info["mod"]]["corners"].get("0p50v_tt_0p342ghz", {})
            if results[info["mod"]]["passed"] == results[info["mod"]]["total"] or c50.get("status") == "PASS":
                n = info["n_lanes"]
                for tag, fq, di, de, sr, rm, mv in (
                    ("070v_tt", info.get("fq70", 1.000), info["din70"], info["den70"], info["s70"], info["r70"], info.get("mv70", 0.220)),
                    ("050v_tt", 0.342, info["din50"], info["den50"], info["s50"], info["r50"], info.get("mv50", 0.500)),
                ):
                    for mode in (f"mask_0of{n}", f"mask_1of{n}", f"mask_{n}of{n}"):
                        vjobs.append((info, mode, tag, fq, di, de, sr, rm, mv))
        if vjobs:
            print(f"\n=== Dumping {len(vjobs)} Atomic Multi-Lane Partial-Mask SDF-VCDs for %57 (parallel) ===", flush=True)
            with ThreadPoolExecutor(max_workers=3) as ex:
                for rec in [f.result() for f in [ex.submit(dump_tile_vcd, *a) for a in vjobs]]:
                    vcds_by_key[(rec["module"], rec["mode"], rec["corner"])] = rec

    vcd_list = sorted(vcds_by_key.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
    n_ok = sum(md["passed"] for md in results.values())
    n_tot = sum(md["total"] for md in results.values())
    summary = {
        "suite": "Hero_Multi_Lane_ICGx4_8T_Tiles_SDF_GLS",
        "total_passed": n_ok, "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1),
        "tiles": results, "vcds": vcd_list,
    }
    out_p.write_text(json.dumps(summary, indent=2) + "\n")

    # Merge into shared results/per_lane_icg_vcds/icg_vcd_manifest.json
    man_p = VCD_OUT / "icg_vcd_manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"vcds": []}
    by_k = {(v["module"], v["mode"], v["corner"]): v for v in man.get("vcds", [])}
    for v in vcd_list:
        by_k[(v["module"], v["mode"], v["corner"])] = v
    man["vcds"] = sorted(by_k.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
    man_p.write_text(json.dumps(man, indent=2) + "\n")
    print(f"\nDONE MULTI-LANE ICGx4 TILES: {n_ok}/{n_tot} GREEN + {len(vcd_list)} atomic VCDs in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
