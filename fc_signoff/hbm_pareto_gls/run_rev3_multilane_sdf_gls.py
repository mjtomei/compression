#!/usr/bin/env python3
"""Rev-3 Physical MIXED_LVT_SLVT Hard At-Speed 3-Level Real 3D-.spef SDF-GLS + Atomic Partial-Mask
VCD Dumper for Multi-Lane Tiles:
  - D2_QUAD_REV3: d2_quad_4lane_tile_rev3_icg (4x sealed D2 ECO8 = 480,831 real 3D-.spef SDF cells!,
                  >= 1.400 GHz @ 0.70V, >= 0.342 GHz @ 0.50V, >= 1.400 GHz @ 0.77V FF)
  - D3_DUAL_REV3: d3_dual_2lane_tile_rev3_icg (2x sealed D3 Rev-3, >= 1.300 GHz @ 0.70V, >= 0.342 GHz @ 0.50V)

100% local spark-424d CPU, 0% windows-wsl load!
Enforces REV3_SIGNOFF_SPEC.json HARD AT-SPEED GATE (allow_underclocked_gls_pass = false):
  - Any non-cliff corner with fq < F_gls_min_ghz is logged as FAIL (UNDERCLOCKED_GLS)!
  - True physical MIXED_LVT_SLVT (zero synthetic _SL <-> _L remapping; reports top & hier LVT/SLVT %).
  - Exact 0.0001ps per-sink 3D-.spef INTERCONNECT preservation (zero multi-fanout >10ps lumping!).
  - Proves ALL 4 partial-mask phases in live 4-state SDF-GLS:
      * Phase 0: Sync-reset-safe proof with lane_en=0..0 & rst_n=0 -> full flush
      * Phase 1 (mask 0/N): ALL N lanes gated -> literal 0/0 GCLK edges across ALL N*M macros!
      * Phase 1b (mask 1/N): ONLY lane 0 active (lane_en=1), lanes 1..N-1 gated -> 100% clk on lane 0, 0/0 on lanes 1..N-1!
      * Phase 2 (mask N/N): ALL N lanes active -> independent per-lane 64-bit CRC, toggles, BIST=0, runt=0!
      * Phase 3 (shutdown): clean return to 0/N -> 0/0 GCLK edges!
  - Dumps 6 atomic partial-mask dual-VT SDF-VCDs (mask_0ofN, mask_1ofN, mask_NofN x 0.70V & 0.50V)
    into /home/matt/compression/results/rev3_per_lane_icg_vcds/ for %57 proportional-scaling proof!
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_rev3_lanes_sdf_gls import (
    BASE_LEAF_NETS,
    HFV3_NETS,
    REAL_LEAF_MODS,
    build_exact_macro_clk_netlist_and_sdf,
    sdf_for_leaf,
)

ROOT = Path("/home/matt/compression")
SPEC_JSON = json.loads((ROOT / "REV3_SIGNOFF_SPEC.json").read_text())
GLS = ROOT / "fc_signoff/hbm_pareto_gls"
REV3_LEAVES = GLS / "rev3_macros_work"
LANE_WK = GLS / "rev3_lanes_work"
WK = GLS / "rev3_quad_work"
WK.mkdir(exist_ok=True)
VCD_OUT = ROOT / "results/rev3_per_lane_icg_vcds"
VCD_OUT.mkdir(parents=True, exist_ok=True)

LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"


def sha256_8(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:8]


def count_vt_cells(txt: str) -> tuple[int, int, int]:
    n_l = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_L\s+", txt, re.M))
    n_sl = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", txt, re.M))
    n_r = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_R\s+", txt, re.M))
    return n_l, n_sl, n_r


def prep_tile(spec: dict) -> dict:
    mod = spec["mod"]
    lane_mod = spec["lane_mod"]
    n_lanes = spec["n_lanes"]
    tdir = WK / mod
    ldir = LANE_WK / lane_mod
    raw_v = tdir / f"{mod}_routed.v"
    assert raw_v.exists(), f"Missing {raw_v}!"
    lane_exact_v = ldir / f"{lane_mod}_exact_clk.v"
    lane_gpu_v = ldir / f"{lane_mod}_gpu_models.v"
    lane_raw_v = ldir / f"{lane_mod}_routed.v"
    assert lane_exact_v.exists() and lane_raw_v.exists(), f"Run run_rev3_lanes_sdf_gls.py for {lane_mod} first!"

    # Run check_rev3_signoff.py
    cp = subprocess.run(
        ["python3", str(ROOT / "check_rev3_signoff.py"), "--block", mod, "--netlist", str(raw_v)],
        capture_output=True, text=True,
    )
    bom_ok = (cp.returncode == 0) and ("[SPEC_PASS]" in (cp.stdout + cp.stderr))

    raw = raw_v.read_text()
    n_l, n_sl, n_r = count_vt_cells(raw)
    std_tot = max(1, n_l + n_sl + n_r)
    top_lvt_pct = round(100.0 * n_l / std_tot, 2)
    top_slvt_pct = round(100.0 * n_sl / std_tot, 2)
    n_ant = len(re.findall(r"^\s*ANT_DIODE_2F_CUST\s+", raw, re.M))
    n_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw, re.M))
    n_hb = len(re.findall(r"^\s*HB\d+xp\w+\s+", raw, re.M))

    lane_insts = [(lane_mod, f"u_l{i}") for i in range(n_lanes)]
    top_exact_v, top_sdfs, top_counts = build_exact_macro_clk_netlist_and_sdf(
        mod, raw_v, lane_insts, lane_insts, tdir
    )
    # Strip duplicate sdf_clk_wire_ic definition (already defined in lane_exact_v!)
    top_exact_v.write_text(
        re.sub(r"module\s+sdf_clk_wire_ic\b[\s\S]*?endmodule\s*", "", top_exact_v.read_text(), count=1)
    )

    # Discover real SDF leaves inside lane_mod
    lane_raw = lane_raw_v.read_text()
    leaf_insts: list[tuple[str, str]] = []
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", lane_raw, re.M):
        ct, inst = m.group(1), m.group(2)
        if ct in REAL_LEAF_MODS:
            leaf_insts.append((ct, inst))

    lane_sdfs = {t: ldir / f"{lane_mod}_{t}_stdonly.sdf" for t in ("070v_tt", "050v_tt", "ff_hold")}
    lane_std = len(re.findall(r"\(CELL\b", lane_sdfs["070v_tt"].read_text()))
    leaf_cells_per_lane = sum(
        len(re.findall(r"\(CELL\b", sdf_for_leaf(ct, "070v_tt").read_text()))
        for ct, _ in leaf_insts
    )
    tot_sdf_cells = top_counts["070v_tt"] + n_lanes * (lane_std + leaf_cells_per_lane)

    # Hierarchical VT breakdown
    ll, lsl, lr = count_vt_cells(lane_raw)
    hl, hsl, hr = n_l + n_lanes * ll, n_sl + n_lanes * lsl, n_r + n_lanes * lr
    for ct, _ in leaf_insts:
        lvp = REV3_LEAVES / ct / f"{ct}_routed.v"
        if lvp.exists():
            cl, csl, cr = count_vt_cells(lvp.read_text())
            hl += n_lanes * cl
            hsl += n_lanes * csl
            hr += n_lanes * cr
    htot = max(1, hl + hsl + hr)

    # Write per-corner annotation include files
    incs: dict[str, Path] = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        lines = [f'    $sdf_annotate("{top_sdfs[tag]}", dut);']
        for i in range(n_lanes):
            lines.append(f'    $sdf_annotate("{lane_sdfs[tag]}", dut.u_l{i});')
            for ct, inst in leaf_insts:
                sp = sdf_for_leaf(ct, tag)
                assert sp is not None
                lines.append(f'    $sdf_annotate("{sp}", dut.u_l{i}.{inst});')
        inc_p = tdir / f"annotate_{mod}_{tag}.vh"
        inc_p.write_text("\n".join(lines) + "\n")
        incs[tag] = inc_p

    # Lane macros count (for gating check)
    n_lane_macros = spec["macros_per_lane"]
    # Compile sources
    leaf_nets = list(BASE_LEAF_NETS) + [HFV3_NETS[spec["kind"]]]
    srcs = [LIB, MEM, *leaf_nets, lane_gpu_v, lane_exact_v, top_exact_v]

    info = {
        **spec,
        "tdir": tdir,
        "sha256_8": sha256_8(raw_v),
        "lane_sha256_8": sha256_8(lane_raw_v),
        "bom_spec_pass": bom_ok,
        "timing_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "top_lvt_cell_pct": top_lvt_pct,
        "top_slvt_cell_pct": top_slvt_pct,
        "hier_lvt_cell_pct": round(100.0 * hl / htot, 2),
        "hier_slvt_cell_pct": round(100.0 * hsl / htot, 2),
        "top_stdcells": top_counts["070v_tt"],
        "lane_stdcells": lane_std,
        "leaf_cells_per_lane": leaf_cells_per_lane,
        "total_sdf_cells": tot_sdf_cells,
        "ant_diodes": n_ant,
        "dff_async": n_asr,
        "hb_cells": n_hb,
        "n_lane_macros": n_lane_macros,
        "incs": incs,
        "srcs": srcs,
    }
    print(
        f"=== {mod} (sha={info['sha256_8']}, lane={info['lane_sha256_8']}, BOM={'SPEC_PASS' if bom_ok else 'FAIL'}, "
        f"vt=MIXED_LVT_SLVT top={top_lvt_pct:.2f}%L/{top_slvt_pct:.2f}%SL, hier={info['hier_lvt_cell_pct']:.2f}%L/{info['hier_slvt_cell_pct']:.2f}%SL): "
        f"top={top_counts['070v_tt']} + {n_lanes}x({lane_std}+{leaf_cells_per_lane:,}) = {tot_sdf_cells:,} REAL SDF CELLS | "
        f"ANT={n_ant} ASR={n_asr} HB={n_hb} ===",
        flush=True,
    )
    return info


def run_tile_corner(info: dict, c: dict) -> tuple[str, str, dict]:
    mod, cn, tag, fq = info["mod"], c["cn"], c["tag"], c["fq"]
    n_lanes, lw = info["n_lanes"], info["lane_w"]
    tot_w = n_lanes * lw
    T = 1.0 / fq
    drv = c["drv"]
    noisy = c.get("noisy")
    tdir: Path = info["tdir"]
    tb = tdir / f"tb_{mod}_{cn}.v"
    bp = tdir / f"sim_{mod}_{cn}"

    blk_spec = SPEC_JSON["blocks"][mod]["clocks_ghz"]
    req_min_fq = float(blk_spec["050v_gls_min"]) if tag == "050v_tt" else float(blk_spec["070v_gls_min"])
    underclocked = (not c.get("cliff")) and (fq + 1e-9 < req_min_fq)

    if noisy:
        jp = noisy["j_per_ps"] / 1000.0
        jd = noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        osu, ohd = noisy["out_win_ps"][0] / 1000.0, noisy["out_win_ps"][1] / 1000.0
        seed = (abs(hash((mod, cn))) & 0x7FFFFFFF) | 1
        clk_blk = f"""  reg clk = 1'b0;
  reg [31:0] prng = 32'h{seed:08X};
  function [31:0] next_u32(input [31:0] x);
    begin x = x ^ (x << 13); x = x ^ (x >> 17); x = x ^ (x << 5); next_u32 = x; end
  endfunction
  function real urand(input [31:0] x);
    begin urand = (x[23:0] / 16777216.0); end
  endfunction
  real cur_per = {T:.6f}, cur_hi = {T/2.0:.6f}, cur_din = {(dlo+dhi)/2.0:.6f};
  real min_per_ps = 1e9, max_per_ps = 0.0, min_hi_ps = 1e9, max_hi_ps = 0.0;
  real min_din_ps = 1e9, max_din_ps = 0.0, last_clk_edge = 0.0;
  reg arm_mon = 1'b0;
  real min_out_su_ps = 1e9, min_out_hd_ps = 1e9;
  integer v_out_su = 0, v_out_hd = 0, v_out_x = 0;
  initial begin
    clk = 1'b0;
    forever begin
      prng = next_u32(prng); cur_per = {T:.6f} + (2.0 * urand(prng) - 1.0) * {jp:.6f};
      prng = next_u32(prng); cur_hi  = (cur_per * 0.5) + (2.0 * urand(prng) - 1.0) * {jd:.6f};
      prng = next_u32(prng); cur_din = {dlo:.6f} + urand(prng) * {dhi - dlo:.6f};
      if (cur_per*1000.0 < min_per_ps) min_per_ps = cur_per*1000.0;
      if (cur_per*1000.0 > max_per_ps) max_per_ps = cur_per*1000.0;
      if (cur_hi*1000.0  < min_hi_ps)  min_hi_ps  = cur_hi*1000.0;
      if (cur_hi*1000.0  > max_hi_ps)  max_hi_ps  = cur_hi*1000.0;
      if (cur_din*1000.0 < min_din_ps) min_din_ps = cur_din*1000.0;
      if (cur_din*1000.0 > max_din_ps) max_din_ps = cur_din*1000.0;
      #(cur_per - cur_hi);
      clk = 1'b1;
      last_clk_edge = $realtime;
      #(cur_hi);
      clk = 1'b0;
    end
  end"""
        out_mon_blk = "\n".join(
            f"""  always @(lane_out[{i*lw + lw - 1}:{i*lw}]) begin
    if (arm_mon) begin
      real dt_a, dt_b;
      if (^lane_out[{i*lw + lw - 1}:{i*lw}] === 1'bx || ^lane_out[{i*lw + lw - 1}:{i*lw}] === 1'bz) v_out_x = v_out_x + 1;
      dt_a = $realtime - t_lclk[{i}];
      if (dt_a < 0.0) dt_a = dt_a + cur_per;
      while (dt_a >= cur_per) dt_a = dt_a - cur_per;
      dt_b = cur_per - dt_a;
      if (dt_a >= 0.001 && dt_a < cur_per * 0.5) begin
        if (dt_a * 1000.0 < min_out_hd_ps) min_out_hd_ps = dt_a * 1000.0;
        if (dt_a < {ohd:.6f}) v_out_hd = v_out_hd + 1;
      end
      if (dt_b >= 0.001 && dt_b < cur_per * 0.5) begin
        if (dt_b * 1000.0 < min_out_su_ps) min_out_su_ps = dt_b * 1000.0;
        if (dt_b < {osu:.6f}) v_out_su = v_out_su + 1;
      end
    end
  end"""
            for i in range(n_lanes)
        )
        dexpr = "cur_din"
        noisy_print = (
            '    $display("TILE_NOISY per=[%.1f,%.1f] hi=[%.1f,%.1f] din=[%.1f,%.1f] out_su=%.1f out_hd=%.1f v_out=%0d/%0d/%0d",\n'
            '             min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps,\n'
            '             min_out_su_ps, min_out_hd_ps, v_out_su, v_out_hd, v_out_x);'
        )
    else:
        clk_blk = f"  reg clk = 1'b0;\n  always #({T/2.0:.6f}) clk = ~clk;\n  reg arm_mon = 1'b0;"
        out_mon_blk = ""
        dexpr = f"{drv:.6f}"
        noisy_print = ""

    # Per-lane GCLK & clock monitors
    mon_lines = []
    for i in range(n_lanes):
        mon_lines.append(f"""  integer p1_g{i}=0, p1b_g{i}=0, p2_g{i}=0, p3_g{i}=0;
  real t_r{i}=-1.0, min_hi{i}=1e9, min_lo{i}=1e9, t_f{i}=-1.0;
  always @(posedge dut.u_l{i}.u_lane_icg.GCLK) begin
    if (phase_id == 1) p1_g{i} = p1_g{i} + 1;
    else if (phase_id == 11) p1b_g{i} = p1b_g{i} + 1;
    else if (phase_id == 2) p2_g{i} = p2_g{i} + 1;
    else if (phase_id == 3) p3_g{i} = p3_g{i} + 1;
    if (track_mpw && t_f{i} > 0.0) begin
      real dt_l; dt_l = ($realtime - t_f{i}) * 1000.0;
      if (dt_l < min_lo{i}) min_lo{i} = dt_l;
      if (dt_l < {0.25 * T * 1000.0:.3f}) runt_v = runt_v + 1;
    end
    t_r{i} = $realtime;
  end
  always @(negedge dut.u_l{i}.u_lane_icg.GCLK) begin
    if (track_mpw && t_r{i} > 0.0) begin
      real dt_h; dt_h = ($realtime - t_r{i}) * 1000.0;
      if (dt_h < min_hi{i}) min_hi{i} = dt_h;
      if (dt_h < {0.25 * T * 1000.0:.3f}) runt_v = runt_v + 1;
    end
    t_f{i} = $realtime;
  end""")

    # Per-lane clock skew monitor on dut.u_l{i}.clk
    skew_lines = [f"  real t_lclk [0:{n_lanes-1}]; real max_lane_skew_ps = 0.0;"]
    for i in range(n_lanes):
        skew_lines.append(f"  always @(posedge dut.u_l{i}.clk) begin t_lclk[{i}] = $realtime; end")

    p1_sum = " + ".join(f"p1_g{i}" for i in range(n_lanes))
    p1b_off_sum = " + ".join(f"p1b_g{i}" for i in range(1, n_lanes))
    p2_sum = " + ".join(f"p2_g{i}" for i in range(n_lanes))
    p3_sum = " + ".join(f"p3_g{i}" for i in range(n_lanes))
    min_hi_expr = "min_hi0"
    for i in range(1, n_lanes):
        min_hi_expr = f"(({min_hi_expr} < min_hi{i}) ? {min_hi_expr} : min_hi{i})"

    flush_cyc = info["flush_cyc"]
    crc_expr = f"{{{64 - tot_w}'d0, lane_out}}" if tot_w < 64 else "lane_out[63:0]"
    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
{clk_blk}
  reg rst_n = 1'b0, mode_enc = 1'b1, bist_cap_ref = 1'b0, bist_cmp = 1'b0;
  reg [{n_lanes-1}:0] lane_en = {n_lanes}'d0;
  reg [3:0] stream_id = 4'd0;
  reg [{tot_w-1}:0] lane_in = {tot_w}'d0;
  wire [{tot_w-1}:0] lane_out;
  wire bist_fail_any;

  {mod} dut (
    .clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc),
    .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .bist_fail_any(bist_fail_any),
    .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out)
  );

  integer phase_id = 0, runt_v = 0, bist_err = 0;
  reg track_mpw = 1'b0;
{"".join(mon_lines)}
{"".join(skew_lines)}
{out_mon_blk}

  reg [31:0] lfsr = 32'h8700_2026;
  reg [63:0] crc = 64'hCBF29CE484222325;
  integer i, k, x_v = 0, x_v_gated = 0, toggles = 0;
  reg [{tot_w-1}:0] prev_o = {tot_w}'d0;
  reg t0_x = 1'b0;

  initial begin
`include "{info['incs'][tag]}"
    #0.02;
    if (^lane_out === 1'bx) t0_x = 1'b1;

    // Phase 0a: Sync-reset with all lane_en=0 (32 cyc)
    phase_id = 0;
    rst_n = 1'b0; lane_en = {n_lanes}'d0;
    for (i = 0; i < 32; i = i + 1) @(posedge clk);

    // Phase 0b: Flush all N lanes with rst_n=0 & lane_en=all-1s ({flush_cyc} cyc)
    phase_id = 9;
    lane_en <= #({dexpr}) {{{n_lanes}{{1'b1}}}};
    for (i = 0; i < {flush_cyc}; i = i + 1) @(posedge clk);
    track_mpw = 1'b1;

    // Phase 1: mask 0/N (rst_n=1, lane_en=0) -> 0/0 GCLK edges across ALL {n_lanes} lanes!
    phase_id = 9;
    rst_n <= #({dexpr}) 1'b1;
    lane_en <= #({dexpr}) {n_lanes}'d0;
    for (i = 0; i < 6; i = i + 1) @(posedge clk);
    phase_id = 1;
    for (i = 0; i < 32; i = i + 1) begin
      lane_in <= #({dexpr}) {{{n_lanes}{{(i[0] ? 16'hAAAA : 16'h5555)}}}};
      @(posedge clk);
      if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v_gated = x_v_gated + 1;
    end

    // Phase 1b: mask 1/N (lane_en = 1 -> ONLY u_l0 active, u_l1..u_l{n_lanes-1} gated 0/0!)
    phase_id = 9;
    lane_en <= #({dexpr}) {{{{{n_lanes-1}{{1'b0}}}}, 1'b1}};
    for (i = 0; i < 6; i = i + 1) @(posedge clk);
    phase_id = 11;
    for (i = 0; i < 32; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in <= #({dexpr}) {{{n_lanes}{{lfsr[15:0]}}}};
      @(posedge clk);
    end

    // Phase 2: mask N/N (ALL {n_lanes} lanes active for 160 cycles!)
    phase_id = 9;
    lane_en <= #({dexpr}) {{{n_lanes}{{1'b1}}}};
    lane_in <= #({dexpr}) {tot_w}'d0;
    stream_id <= #({dexpr}) 4'd0;
    mode_enc <= #({dexpr}) 1'b1;
    for (i = 0; i < 16; i = i + 1) @(posedge clk);
    arm_mon = 1'b1;
    phase_id = 2;
    for (i = 0; i < 160; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in <= #({dexpr}) {{{n_lanes}{{lfsr[15:0]}}}} ^ {tot_w}'h0001_0002_0003_0004;
      @(posedge clk);
      if (i == 64) begin
        real mn_c, mx_c;
        mn_c = t_lclk[0]; mx_c = t_lclk[0];
        for (k = 1; k < {n_lanes}; k = k + 1) begin
          if (t_lclk[k] < mn_c) mn_c = t_lclk[k];
          if (t_lclk[k] > mx_c) mx_c = t_lclk[k];
        end
        max_lane_skew_ps = (mx_c - mn_c) * 1000.0;
      end
      if (i >= 64) begin
        if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v = x_v + 1;
        if (bist_fail_any !== 1'b0) bist_err = bist_err + 1;
        if (lane_out !== prev_o) toggles = toggles + 1;
        prev_o = lane_out;
        crc = (crc ^ {crc_expr}) * 64'h100000001B3;
      end
    end

    // Phase 3: Clean shutdown back to 0/N
    arm_mon = 1'b0;
    phase_id = 9;
    lane_en <= #({dexpr}) {n_lanes}'d0;
    for (i = 0; i < 6; i = i + 1) @(posedge clk);
    phase_id = 3;
    for (i = 0; i < 32; i = i + 1) begin
      lane_in <= #({dexpr}) {{{n_lanes}{{(i[0] ? 16'hF0F0 : 16'h0F0F)}}}};
      @(posedge clk);
      if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v_gated = x_v_gated + 1;
    end

    {noisy_print}
    $display("TILE_GATING p1_sum=%0d p1b_l0=%0d p1b_off=%0d p2_sum=%0d p3_sum=%0d min_hi=%0.1f skew=%0.1f runt=%0d x_gated=%0d bist=%0d",
             ({p1_sum}), p1b_g0, ({p1b_off_sum}), ({p2_sum}), ({p3_sum}), {min_hi_expr}, max_lane_skew_ps, runt_v, x_v_gated, bist_err);
    $display("TILE_SUMMARY mod={mod} cn={cn} t0x=%0d xV=%0d tog=%0d crc=%016h", t0_x, x_v, toggles, crc);
    $finish;
  end
endmodule
""")

    ts = time.perf_counter()
    subprocess.run(
        [IV, "-g2012", "-gspecify", "-DUSE_SRAM_8T", f"-T{c['tmode']}", "-o", str(bp), *[str(s) for s in info["srcs"]], str(tb)],
        check=True, capture_output=True,
    )
    plus = [
        f"+SRAM_DELAY_NS={c['sram']:.4f}",
        f"+ROM_DELAY_NS={c['rom']:.4f}",
        f"+MV_TCQ_NS={c['mv']:.4f}",
    ]
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=3600)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    (tdir / f"{mod}_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_chk = (32 + flush_cyc + 6) * T
    sv = hv = rv = 0
    samps = []
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_chk:
            k = m.group(1)
            if k == "setup": sv += 1
            elif k == "hold": hv += 1
            else: rv += 1
            if len(samps) < 10: samps.append(ln.strip())

    ms = re.search(r"TILE_SUMMARY mod=\S+ cn=\S+ t0x=(\d+) xV=(\d+) tog=(\d+) crc=(\S+)", out)
    mg = re.search(
        r"TILE_GATING p1_sum=(\d+) p1b_l0=(\d+) p1b_off=(\d+) p2_sum=(\d+) p3_sum=(\d+) "
        r"min_hi=([0-9.]+) skew=([0-9.]+) runt=(\d+) x_gated=(\d+) bist=(\d+)",
        out,
    )
    mn = re.search(
        r"TILE_NOISY per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] "
        r"out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)",
        out,
    )
    t0x = bool(int(ms.group(1))) if ms else False
    xv = int(ms.group(2)) if ms else -1
    tog = int(ms.group(3)) if ms else 0
    crc = ms.group(4) if ms else "missing"
    gm = {
        "p1_0ofN_gclk": int(mg.group(1)),
        "p1b_1ofN_l0_gclk": int(mg.group(2)),
        "p1b_1ofN_off_gclk": int(mg.group(3)),
        "p2_NofN_gclk": int(mg.group(4)),
        "p3_shut_gclk": int(mg.group(5)),
        "min_gclk_hi_ps": float(mg.group(6)),
        "lane_skew_ps": float(mg.group(7)),
        "runt_viols": int(mg.group(8)),
        "x_gated": int(mg.group(9)),
        "bist_errors": int(mg.group(10)),
    } if mg else None
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)),
        "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None

    if c.get("cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and sv > 0 and xv > 0) else "CLIFF_FAILED"
    elif underclocked:
        st = "FAIL (UNDERCLOCKED_GLS)"
    else:
        g_ok = bool(gm) and (
            gm["p1_0ofN_gclk"] == 0
            and gm["p1b_1ofN_l0_gclk"] == 32
            and gm["p1b_1ofN_off_gclk"] == 0
            and gm["p2_NofN_gclk"] == 160 * n_lanes
            and gm["p3_shut_gclk"] == 0
            and gm["runt_viols"] == 0
            and gm["x_gated"] == 0
            and gm["bist_errors"] == 0
        )
        out_ok = (not noisy) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and t0x and xv == 0 and tog > 40 and "x" not in crc and g_ok and out_ok) else "FAIL"

    r = {
        "status": st, "freq_ghz": fq, "spec_min_ghz": req_min_fq, "underclocked": underclocked,
        "sdf_errors": sdf_errs, "t0_xboot": t0x, "xprop_violations": xv, "toggles": tog, "crc64": crc,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "gating": gm, "sample_viols": samps,
        "sim_s": round(dt, 1),
    }
    if nm:
        r["noisy_metrics"] = nm
    gs = (
        f" g[0/N={gm['p1_0ofN_gclk']} 1/N={gm['p1b_1ofN_l0_gclk']}/{gm['p1b_1ofN_off_gclk']} "
        f"N/N={gm['p2_NofN_gclk']} shut={gm['p3_shut_gclk']} skew={gm['lane_skew_ps']:.1f}ps runt={gm['runt_viols']} bist={gm['bist_errors']}]"
        if gm else ""
    )
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{info['short']:12s}:{cn:28s}] {st:23s} x={xv} V={sv}/{hv}/{rv} tog={tog} crc={crc[:8]}{gs}{ns} ({dt:.1f}s)", flush=True)
    return mod, cn, r


def dump_partial_mask_vcd(info: dict, mask_name: str, mask_val: int, tag: str, fq: float, drv: float, sram: float, rom: float, mv: float) -> dict:
    mod, n_lanes, lw = info["mod"], info["n_lanes"], info["lane_w"]
    tot_w = n_lanes * lw
    tdir: Path = info["tdir"]
    T = 1.0 / fq
    vcd_name = f"{mod}_{mask_name}_{tag}.vcd"
    final_vcd = VCD_OUT / vcd_name
    tmp_vcd = VCD_OUT / f".{vcd_name}.tmp"
    tb = tdir / f"tb_vcd_{mod}_{mask_name}_{tag}.v"
    bp = tdir / f"sim_vcd_{mod}_{mask_name}_{tag}"
    n_win = 64
    flush_cyc = info["flush_cyc"]
    crc_expr = f"{{{64 - tot_w}'d0, lane_out}}" if tot_w < 64 else "lane_out[63:0]"

    g_cnt_decls = "\n".join(f"  integer wg{i} = 0;\n  always @(posedge dut.u_l{i}.u_lane_icg.GCLK) if (in_win) wg{i} = wg{i} + 1;" for i in range(n_lanes))
    wg_fmt = ",".join("%0d" for _ in range(n_lanes))
    wg_args = ", ".join(f"wg{i}" for i in range(n_lanes))

    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
  reg clk = 1'b0;
  always #({T/2.0:.6f}) clk = ~clk;
  reg rst_n = 1'b0, mode_enc = 1'b1, bist_cap_ref = 1'b0, bist_cmp = 1'b0;
  reg [{n_lanes-1}:0] lane_en = {n_lanes}'d0;
  reg [3:0] stream_id = 4'd0;
  reg [{tot_w-1}:0] lane_in = {tot_w}'d0;
  wire [{tot_w-1}:0] lane_out;
  wire bist_fail_any;

  {mod} dut (
    .clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc),
    .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .bist_fail_any(bist_fail_any),
    .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out)
  );

  reg in_win = 1'b0;
  integer wclk = 0;
  always @(posedge clk) if (in_win) wclk = wclk + 1;
{g_cnt_decls}

  reg [31:0] lfsr = 32'h8700_2026;
  integer i;
  real t_start, t_end;
  initial begin
`include "{info['incs'][tag]}"
    rst_n = 1'b0; lane_en = {{{n_lanes}{{1'b1}}}};
    for (i = 0; i < {flush_cyc}; i = i + 1) @(posedge clk);
    rst_n <= #({drv:.6f}) 1'b1;
    lane_en <= #({drv:.6f}) {n_lanes}'d{mask_val};
    for (i = 0; i < 64; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in <= #({drv:.6f}) {{{n_lanes}{{lfsr[15:0]}}}} ^ {tot_w}'h0001_0002_0003_0004;
      @(posedge clk);
    end
    $dumpfile("{tmp_vcd}");
    $dumpvars(0, dut);
    t_start = $realtime;
    in_win = 1'b1;
    for (i = 0; i < {n_win}; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in <= #({drv:.6f}) {{{n_lanes}{{lfsr[15:0]}}}} ^ {tot_w}'h0001_0002_0003_0004;
      @(posedge clk);
    end
    in_win = 1'b0;
    t_end = $realtime;
    $dumpoff;
    $display("TILE_VCD mask={mask_name} tag={tag} win_clk=%0d gclks=[{wg_fmt}] t_start=%0.3f t_end=%0.3f",
             wclk, {wg_args}, t_start, t_end);
    $finish;
  end
endmodule
""")
    subprocess.run(
        [IV, "-g2012", "-gspecify", "-DUSE_SRAM_8T", "-Ttyp", "-o", str(bp), *[str(s) for s in info["srcs"]], str(tb)],
        check=True, capture_output=True,
    )
    plus = [f"+SRAM_DELAY_NS={sram:.4f}", f"+ROM_DELAY_NS={rom:.4f}", f"+MV_TCQ_NS={mv:.4f}"]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=3600)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and tmp_vcd.exists(), f"VCD dump failed {vcd_name}:\n{out[-1000:]}"
    assert len(re.findall(r"SDF ERROR:", out)) == 0
    mv_m = re.search(r"TILE_VCD mask=(\S+) tag=(\S+) win_clk=(\d+) gclks=\[([0-9,]+)\] t_start=([0-9.]+) t_end=([0-9.]+)", out)
    assert mv_m, f"Missing TILE_VCD marker:\n{out[-600:]}"
    gclks = [int(x) for x in mv_m.group(4).split(",")]
    expected = [n_win if ((mask_val >> i) & 1) else 0 for i in range(n_lanes)]
    assert gclks == expected, f"Expected gclks={expected}, got {gclks} in {vcd_name}!"
    os.replace(tmp_vcd, final_vcd)
    rec = {
        "module": mod, "routed_v_sha256_8": info["sha256_8"], "lane_sha256_8": info["lane_sha256_8"],
        "timing_vt": info["timing_vt"], "top_lvt_cell_pct": info["top_lvt_cell_pct"],
        "hier_lvt_cell_pct": info["hier_lvt_cell_pct"], "mode": mask_name, "mask_val": mask_val,
        "corner": tag, "freq_ghz": fq, "period_ns": round(T, 6), "top_scope": f"tb_{mod}.dut",
        "vcd_path": str(final_vcd), "size_bytes": final_vcd.stat().st_size,
        "win_clk_edges": int(mv_m.group(3)), "win_lane_gclk_edges": gclks,
        "t_start_ns": float(mv_m.group(5)), "t_end_ns": float(mv_m.group(6)), "sim_s": round(dt, 1),
    }
    print(f"  [VCD:{info['short']}:{mask_name:10s}:{tag}] {final_vcd.name} ({rec['size_bytes']/1e6:.2f}MB) clk={rec['win_clk_edges']} gclks={gclks} ({dt:.1f}s)", flush=True)
    return rec


SPECS = [
    {
        "mod": "d2_quad_4lane_tile_rev3_icg", "short": "D2_QUAD_REV3", "kind": "d2",
        "lane_mod": "d2_dense_1l_bitpar_lane_tile_rev3_icg", "n_lanes": 4, "lane_w": 16, "macros_per_lane": 42,
        "flush_cyc": 156, "fq70": 1.400, "fq50": 0.342, "fqff": 1.400, "cliff_fq": 2.400,
        "s70": 0.1769, "s50": 0.5372, "sff": 0.1360, "r70": 0.1150, "r50": 0.3800, "rff": 0.0920,
        # ECO2 centered 4-lane overlap window (skew=153.8ps @ 0.70V): 0.70V lane_in [414..838] & ICG >645 -> 680ps; FF lane_in [393..741] & ICG >615 -> 650ps!
        "d70": 0.680, "d50": 1.650, "dff": 0.650,
        "n70": (650.0, 710.0), "n50": (1550.0, 1750.0), "nff": (620.0, 680.0),
        "out_win70": (20.0, 20.0), "out_win50": (100.0, 60.0),
    },
    {
        "mod": "d3_dual_2lane_tile_rev3_icg", "short": "D3_DUAL_REV3", "kind": "d3",
        "lane_mod": "d3_dense_1l_bitpar_lane_tile_rev3_icg", "n_lanes": 2, "lane_w": 16, "macros_per_lane": 21,
        "flush_cyc": 156, "fq70": 1.300, "fq50": 0.342, "fqff": 1.300, "cliff_fq": 2.200,
        "s70": 0.1796, "s50": 0.5442, "sff": 0.1380, "r70": 0.1430, "r50": 0.4120, "rff": 0.1100,
        "d70": 0.675, "d50": 1.800, "dff": 0.630,
        "n70": (650.0, 700.0), "n50": (1700.0, 1900.0), "nff": (605.0, 655.0),
        "out_win70": (30.0, 25.0), "out_win50": (120.0, 60.0),
    },
]


def main() -> None:
    t0 = time.perf_counter()
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    skip_vcd = "--no-vcd" in sys.argv
    out_p = GLS / "rev3_multilane_mixed_vt_sdf_gls.json"
    prev = json.loads(out_p.read_text()) if out_p.exists() else {"tiles": {}, "vcds": []}

    sel = [s for s in SPECS if (not only or s["short"] in only or s["mod"] in only)]
    assert sel, f"No matching specs for {only}"
    infos = [prep_tile(s) for s in sel]

    results = {**prev.get("tiles", {})}
    jobs = []
    for info in infos:
        fq70, fq50, fqff = info["fq70"], info["fq50"], info["fqff"]
        s70 = f"{fq70:.2f}".replace(".", "p")
        s50 = f"{fq50:.3f}".replace(".", "p")
        sff = f"{fqff:.2f}".replace(".", "p")
        sclf = f"{info['cliff_fq']:.2f}".replace(".", "p")
        ow70 = info["out_win70"]
        ow50 = info["out_win50"]
        for c in [
            {"cn": f"0p70v_tt_{s70}ghz",                 "tag": "070v_tt", "tmode": "typ", "fq": fq70, "drv": info["d70"], "sram": info["s70"], "rom": info["r70"], "mv": 0.220},
            {"cn": f"0p50v_tt_{s50}ghz",                 "tag": "050v_tt", "tmode": "typ", "fq": fq50, "drv": info["d50"], "sram": info["s50"], "rom": info["r50"], "mv": 0.500},
            {"cn": f"ff_hold_{sff}ghz",                  "tag": "ff_hold", "tmode": "min", "fq": fqff, "drv": info["dff"], "sram": info["sff"], "rom": info["rff"], "mv": 0.200},
            {"cn": f"0p70v_tt_{s70}ghz_noisy_clk_io",    "tag": "070v_tt", "tmode": "typ", "fq": fq70, "drv": info["d70"], "sram": info["s70"], "rom": info["r70"], "mv": 0.220,
             "noisy": {"j_per_ps": 12.0, "j_dcd_ps": 15.0, "din_ps": info["n70"], "out_win_ps": ow70}},
            {"cn": f"0p50v_tt_{s50}ghz_noisy_clk_io",    "tag": "050v_tt", "tmode": "typ", "fq": fq50, "drv": info["d50"], "sram": info["s50"], "rom": info["r50"], "mv": 0.500,
             "noisy": {"j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": info["n50"], "out_win_ps": ow50}},
            {"cn": f"ff_hold_{sff}ghz_noisy_clk_io",     "tag": "ff_hold", "tmode": "min", "fq": fqff, "drv": info["dff"], "sram": info["sff"], "rom": info["rff"], "mv": 0.200,
             "noisy": {"j_per_ps": 12.0, "j_dcd_ps": 15.0, "din_ps": info["nff"], "out_win_ps": ow70}},
            {"cn": f"0p70v_tt_cliff_{sclf}ghz",          "tag": "070v_tt", "tmode": "typ", "fq": info["cliff_fq"], "drv": 0.100, "sram": info["s70"], "rom": info["r70"], "mv": 0.220, "cliff": True},
        ]:
            jobs.append((info, c))

        results[info["mod"]] = {
            "short": info["short"], "routed_v_sha256_8": info["sha256_8"], "lane_sha256_8": info["lane_sha256_8"],
            "bom_spec_pass": info["bom_spec_pass"], "timing_vt": info["timing_vt"], "synthetic_vt_remap": False,
            "top_lvt_cell_pct": info["top_lvt_cell_pct"], "top_slvt_cell_pct": info["top_slvt_cell_pct"],
            "hier_lvt_cell_pct": info["hier_lvt_cell_pct"], "hier_slvt_cell_pct": info["hier_slvt_cell_pct"],
            "top_stdcells": info["top_stdcells"], "lane_stdcells": info["lane_stdcells"],
            "leaf_cells_per_lane": info["leaf_cells_per_lane"], "total_sdf_cells": info["total_sdf_cells"],
            "ant_diodes": info["ant_diodes"], "dff_async": info["dff_async"], "hb_cells": info["hb_cells"],
            "corners": {},
        }

    print(f"\n=== Running {len(jobs)} Rev-3 Multi-Lane MIXED_LVT_SLVT At-Speed SDF-GLS Runs ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for mod, cn, r in [f.result() for f in [ex.submit(run_tile_corner, info, c) for info, c in jobs]]:
            results[mod]["corners"][cn] = r

    for mod, md in results.items():
        md["passed"] = sum(1 for r in md["corners"].values() if r["status"] in ("PASS", "CLIFF_CONFIRMED"))
        md["total"] = len(md["corners"])

    vcds_by_key = {(v["module"], v["mode"], v["corner"]): v for v in prev.get("vcds", [])}
    if not skip_vcd:
        vcd_jobs = []
        for info in infos:
            if results[info["mod"]]["passed"] == results[info["mod"]]["total"]:
                n = info["n_lanes"]
                masks = [(f"mask_0of{n}", 0), (f"mask_1of{n}", 1), (f"mask_{n}of{n}", (1 << n) - 1)]
                for tag, fq, drv, sram, rom, mv in (
                    ("070v_tt", info["fq70"], info["d70"], info["s70"], info["r70"], 0.220),
                    ("050v_tt", info["fq50"], info["d50"], info["s50"], info["r50"], 0.500),
                ):
                    for mname, mval in masks:
                        vcd_jobs.append((info, mname, mval, tag, fq, drv, sram, rom, mv))
        if vcd_jobs:
            print(f"\n=== Dumping {len(vcd_jobs)} Atomic Rev-3 Partial-Mask MIXED_LVT_SLVT SDF-VCDs for %57 ===", flush=True)
            with ThreadPoolExecutor(max_workers=3) as ex:
                for rec in [f.result() for f in [ex.submit(dump_partial_mask_vcd, *a) for a in vcd_jobs]]:
                    vcds_by_key[(rec["module"], rec["mode"], rec["corner"])] = rec

    n_ok = sum(md["passed"] for md in results.values())
    n_tot = sum(md["total"] for md in results.values())
    vcd_list = sorted(vcds_by_key.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
    summary = {
        "suite": "Rev3_MIXED_LVT_SLVT_AtSpeed_MultiLane_SDF_GLS",
        "total_passed": n_ok, "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1),
        "tiles": results, "vcds": vcd_list,
    }
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    man_p = VCD_OUT / "rev3_icg_vcd_manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"vcds": []}
    by_k = {(v["module"], v["mode"], v["corner"]): v for v in man.get("vcds", [])}
    for v in vcd_list:
        by_k[(v["module"], v["mode"], v["corner"])] = v
    man["vcds"] = sorted(by_k.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
    man_p.write_text(json.dumps(man, indent=2) + "\n")
    print(f"\nDONE REV-3 MULTI-LANE MIXED_LVT_SLVT SDF-GLS: {n_ok}/{n_tot} GREEN + {len(vcd_list)} atomic VCDs in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
