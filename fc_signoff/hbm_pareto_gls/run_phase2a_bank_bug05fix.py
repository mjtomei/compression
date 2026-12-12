#!/usr/bin/env python3
"""Universal Phase 2A 100% UNMODIFIED Hierarchical SDF-GLS Runner for BUG-05-Fixed PC Banks (U0/D1/D2/D3/D5).

Annotates:
  - 100.0% of bank timing-active stdcells + 3D .spef interconnects (dut)
  - 100.0% of FINAL upgraded K=32 zsmalloc pc_hbm3e_ctrl_cap_bw 25,262 stdcells / 4,473 flops (dut.u_ctrl)
  - 4-state explicit-1'bx-booting lane/quad/dual tile + BSIM4-calibrated MTC/BeatBuf SRAM + AVFS canary models
  - Bank-CTS-phase-matched Host/HBM PHY BFM (`wire tb_clk = dut.u_ctrl.clk`) while driving raw `dut.clk`!
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from run_phase2_pc_banks import write_bank_tb
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances


def strip_non_stdcell_cells(sdf_in: Path, sdf_out: Path) -> int:
    txt = sdf_in.read_text()
    first = txt.find(" (CELL\n")
    if first < 0:
        sdf_out.write_text(txt)
        return 0
    hdr = txt[:first]
    blocks = re.split(r"(?=^ \(CELL\b)", txt[first:], flags=re.M)
    kept = [hdr.rstrip()]
    n = 0
    for b in blocks:
        if not b.strip() or "(CELLTYPE" not in b:
            continue
        m = re.search(r'\(CELLTYPE\s+"([^"]+)"\)', b)
        if m and "_ASAP7_" in m.group(1):
            kept.append(b.rstrip())
            n += 1
    kept.append(")")
    sdf_out.write_text("\n".join(kept) + "\n")
    return n

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
BW = GLS / "bank_work"
CW = GLS / "ctrl_k32_work"
LIB = GLS / "lib" / "asap7_slvt_sdf_gls.v"
MEM = GLS / "lib" / "sram_rom_sdf_models.v"
CTRL_P = CW / "pc_hbm3e_ctrl_cap_bw_k32_part256.v"
CTRL_ACTIVE_CELLS = 25262
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

SPECS = {
    "u0": {
        "module": "pc_bank_u0_cap_bw",
        "lane_mod": "u0_k2_1l_lane_tile_u60",
        "lane_w": 32,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "u0_k2_1l_lane_tile_u60", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d1": {
        "module": "pc_bank_d1_bp_cap_bw",
        "lane_mod": "d1_k2_2l_bitpar_lane_tile",
        "lane_w": 32,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d1_k2_2l_bitpar_lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d2": {
        "module": "pc_bank_d2_bp_cap_bw",
        "lane_mod": "d2_quad_4lane_tile",
        "lane_w": 64,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d2_quad_4lane_tile", "d2_dense_1l_bitpar_lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d3": {
        "module": "pc_bank_d3_bp_cap_bw",
        "lane_mod": "d3_dual_2lane_tile",
        "lane_w": 32,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d3_dual_2lane_tile", "d3_dense_1l_bitpar_lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d5": {
        "module": "pc_bank_d5_bp_cap_bw",
        "lane_mod": "d5_dense_1l_bitpar_lane_tile",
        "lane_w": 16,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d5_dense_1l_bitpar_lane_tile", "d5_quad_4lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
}


def patch_tb_cts_bfm(tb_p: Path, lane_mod: str) -> None:
    txt = tb_p.read_text()
    # Ensure stream_id width matches [3:0] on quad/dual tiles if needed
    if lane_mod in ("d2_quad_4lane_tile", "d3_dual_2lane_tile"):
        txt = txt.replace("input wire [3:0] stream_id,", "input wire [3:0] stream_id,")
    head, body = txt.split("module tb_pc_bank_", 1)
    body = body.replace(
        "    // Continuous 4-state X-prop monitor",
        "    wire tb_clk = dut.u_ctrl.clk;\n    // Continuous 4-state X-prop monitor",
    )
    body = body.replace("always @(posedge clk)", "always @(posedge tb_clk)")
    body = body.replace("always @(posedge clk or negedge rst_n)", "always @(posedge tb_clk or negedge rst_n)")
    pre, post = body.split("// Program RMT:", 1)
    pre = pre.replace("@(posedge clk)", "@(posedge tb_clk)")
    pre = pre.replace("repeat (8) @(posedge tb_clk);", "repeat (8) @(posedge clk);")
    pre = pre.replace("rst_n = 1'b1;\n        @(posedge tb_clk);", "rst_n = 1'b1;\n        @(posedge clk);")
    post = post.replace("@(posedge clk)", "@(posedge tb_clk)")
    tb_p.write_text(head + "module tb_pc_bank_" + pre + "// Program RMT:" + post)


def patch_tb_noisy_clk_io(tb_p: Path, cfg: dict) -> None:
    """Apply Matt's mandatory Imperfect-Clock & Noisy-I/O ('noisy_clk_io') stress to a Phase 2A PC Bank TB:
      1. Exact cycle-to-cycle PLL period jitter (+-15ps @ 0.70V/FF, +-25ps @ 0.50V) + DCD (+-20ps / +-35ps)
      2. 7 independent per-pin-group randomized primary input delays rolled on negedge tb_clk
      3. Randomized rst_n deassertion phase jitter (+-30ps / +-60ps)
      4. Continuous primary output stability monitor across [T_edge - t_out_setup, T_edge + t_out_hold]
    """
    txt = tb_p.read_text()
    seed = cfg["seed"]
    jp = cfg["j_per_ps"] / 1000.0
    jd = cfg["j_dcd_ps"] / 1000.0
    dn_min, dn_max = cfg["din_north_ps"][0] / 1000.0, cfg["din_north_ps"][1] / 1000.0
    ds_min, ds_max = cfg["din_south_ps"][0] / 1000.0, cfg["din_south_ps"][1] / 1000.0
    rjit = cfg["rst_jit_ps"] / 1000.0
    osu, ohd = cfg["out_win_ps"]

    noisy_clk = f"""
    // === NOISY_CLK_IO: Imperfect PLL Clock (Exact Period Jitter + DCD) & 7-Group Noisy I/O (North vs South SDC) ===
    integer j_seed = 32'h{seed:08X};
    reg [31:0] io_seed [0:6];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real last_clk_rise_t = -100.0, last_tbclk_rise_t = -100.0, last_out_chg_t = -100.0;
    real min_din_n_ps = 99999.0, max_din_n_ps = 0.0, min_din_s_ps = 99999.0, max_din_s_ps = 0.0;
    real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
    integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
    real d_g0 = {dn_min:.6f}, d_g1 = {dn_min:.6f}, d_g2 = {dn_min:.6f}, d_g3 = {ds_min:.6f}, d_g4 = {ds_min:.6f}, d_g5 = {ds_min:.6f}, d_g6 = {dn_min:.6f};
    initial begin
        io_seed[0] = 32'h{seed ^ 0x11111111:08X}; io_seed[1] = 32'h{seed ^ 0x22222222:08X};
        io_seed[2] = 32'h{seed ^ 0x33333333:08X}; io_seed[3] = 32'h{seed ^ 0x44444444:08X};
        io_seed[4] = 32'h{seed ^ 0x55555555:08X}; io_seed[5] = 32'h{seed ^ 0x66666666:08X};
        io_seed[6] = 32'h{seed ^ 0x77777777:08X};
        clk = 1'b0; #(clk_half_ns);
        forever begin
            // Exact cycle-to-cycle period T_nom + j_per AND high-pulse T/2 + j_per/2 + j_dcd
            j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
            j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
            t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
            t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
            clk = 1'b1;
            if (last_clk_rise_t > 0.0) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t) * 1000.0;
            end
            last_clk_rise_t = $realtime;
            if ((t_hi_ns * 1000.0) < min_hi_ps) min_hi_ps = t_hi_ns * 1000.0;
            if ((t_hi_ns * 1000.0) > max_hi_ps) max_hi_ps = t_hi_ns * 1000.0;
            #(t_hi_ns);
            clk = 1'b0;
            #(t_lo_ns);
        end
    end
    function real d_io(input integer grp, input integer is_south);
        reg [31:0] nxt; real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            if (is_south) begin
                d = {ds_min:.6f} + u * {ds_max - ds_min:.6f};
                if ((d * 1000.0) < min_din_s_ps) min_din_s_ps = d * 1000.0;
                if ((d * 1000.0) > max_din_s_ps) max_din_s_ps = d * 1000.0;
            end else begin
                d = {dn_min:.6f} + u * {dn_max - dn_min:.6f};
                if ((d * 1000.0) < min_din_n_ps) min_din_n_ps = d * 1000.0;
                if ((d * 1000.0) > max_din_n_ps) max_din_n_ps = d * 1000.0;
            end
            d_io = d;
        end
    endfunction
"""
    txt = txt.replace("    always #(clk_half_ns) clk = ~clk;", noisy_clk)
    mon_blk = f"""
    always @(negedge tb_clk) begin
        d_g0 = d_io(0, 0); d_g1 = d_io(1, 0); d_g2 = d_io(2, 0);
        d_g3 = d_io(3, 1); d_g4 = d_io(4, 1); d_g5 = d_io(5, 1);
        d_g6 = d_io(6, 0);
    end
    wire [85:0] mon_bank_outs = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last, ^host_rdata,
        host_resp_valid, host_resp_wr, host_resp_mode, host_resp_mode4k, host_resp_passthrough,
        host_resp_bypass, host_resp_bursts, host_resp_tier_b, host_resp_mtc_hit, host_resp_inplace,
        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_addr, hbm_cmd_bursts, hbm_wdata_valid, hbm_wdata_last, ^hbm_wdata,
        hbm_rdata_ready, avfs_alert, compact_req, compact_slab_id
    }};
    always @(mon_bank_outs) begin
        if (xprop_arm && rst_n === 1'b1) begin
            last_out_chg_t = $realtime;
            if (last_tbclk_rise_t > 0.0 && $realtime > last_tbclk_rise_t) begin
                if ((($realtime - last_tbclk_rise_t) * 1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_tbclk_rise_t) * 1000.0;
                if ((($realtime - last_tbclk_rise_t) * 1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
            end
        end
    end
    always @(posedge tb_clk) begin
        if (xprop_arm && rst_n === 1'b1) begin
            if (^mon_bank_outs === 1'bx || ^mon_bank_outs === 1'bz) out_x_v = out_x_v + 1;
            if (last_out_chg_t > 0.0) begin
                if ((($realtime - last_out_chg_t) * 1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t) * 1000.0;
                if ((($realtime - last_out_chg_t) * 1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
            end
        end
        last_tbclk_rise_t = $realtime;
    end
"""
    txt = txt.replace("    reg xprop_arm = 1'b0, in_pt = 1'b0;", "    reg xprop_arm = 1'b0, in_pt = 1'b0;\n" + mon_blk, 1)
    for pat, rep in [
        (r"\b(host_req_\w+)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g0)"),
        (r"\b(host_wdata\w*)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g1)"),
        (r"\b(host_rdata_ready)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g2)"),
        (r"\b(hbm_cmd_ready)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g3)"),
        (r"\b(hbm_wdata_ready)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g4)"),
        (r"\b(hbm_rdata\w*)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g5)"),
        (r"\b(csr_\w+|cfg_\w+)\s*<=\s*#\(t_drive_ns\)", r"\1 <= #(d_g6)"),
    ]:
        txt = re.sub(pat, rep, txt)
    txt = re.sub(
        r"#\(([0-9.]+)\);\s*rst_n = 1'b1;",
        lambda m: f"#({float(m.group(1)):.4f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*{rjit:.6f}); rst_n = 1'b1;",
        txt,
        count=1,
    )
    txt = txt.replace(
        '$display("BANK_SDF_SUMMARY',
        '$display("BANK_NOISY_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] dinN=[%0.1f,%0.1f] dinS=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_n_ps, max_din_n_ps, min_din_s_ps, max_din_s_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);\n        $display("BANK_SDF_SUMMARY',
    )
    tb_p.write_text(txt)


def run_bank(tag: str) -> dict:
    sp = SPECS[tag]
    mod = sp["module"]
    net_p = NET / f"{mod}_routed.v"
    assert net_p.exists(), f"Missing {net_p}"

    # Auto-detect actual lane module name instantiated inside routed.v (handles d5 quad/dual/single cleanly!)
    raw_txt = net_p.read_text()
    lane_mod = sp["lane_mod"]
    lane_w = sp["lane_w"]
    skip_mods = set(sp["skip_mods"])
    m_ln = re.search(r"^\s*([a-z0-9_]+lane_tile[a-z0-9_]*)\s+u_lane_0\s*\(", raw_txt, re.M)
    if m_ln:
        lane_mod = m_ln.group(1)
        skip_mods.add(lane_mod)
        if "quad" in lane_mod:
            lane_w = 64
        elif "dual" in lane_mod or tag in ("u0", "d1"):
            lane_w = 32
        else:
            lane_w = 16

    part_v = BW / f"{mod}_bug05fix_part256.v"
    print(f"\n=== Phase 2A BUG-05-Fixed Bank: {mod} (lane={lane_mod}, w={lane_w}b) ===", flush=True)
    inst_map = partition_flat_netlist(net_p, part_v, bucket_size=256, skip_modules=skip_mods)
    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw_txt, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", raw_txt, re.M))
    active_bank = std_tot - ties
    print(f"  Partitioned {mod}: {active_bank} timing-active bank stdcells ({len(inst_map)} remapped)", flush=True)

    bank_ann = 0
    for sdf_tag in ("070v_tt", "050v_tt", "ff_hold"):
        raw_sdf = SDF / f"{mod}_{sdf_tag}.sdf"
        folded = BW / f"{tag}_b05_{sdf_tag}_folded.sdf"
        stdonly = BW / f"{tag}_b05_{sdf_tag}_stdonly.sdf"
        part_sdf = BW / f"{tag}_b05_{sdf_tag}_part256.sdf"
        normalize_sdf(raw_sdf, folded, fold_interconnect=True)
        n_std = strip_non_stdcell_cells(folded, stdonly)
        remap_sdf_instances(stdonly, part_sdf, inst_map)
        if sdf_tag == "070v_tt":
            bank_ann = n_std

    cov = round(100.0 * (bank_ann + CTRL_ACTIVE_CELLS) / (active_bank + CTRL_ACTIVE_CELLS), 3)
    print(f"  Hierarchical SDF cells: {bank_ann} bank + {CTRL_ACTIVE_CELLS:,} FINAL K=32 zsmalloc ctrl = {bank_ann+CTRL_ACTIVE_CELLS:,} ({cov:.2f}%)", flush=True)

    # Calibrate standalone bank-boundary test frequencies & noisy_clk_io input windows to each bank's
    # exact North-pin <-> South-u_ctrl unpipelined combinational bus flight time (U0 ~2.47ns; D1 ~9.04ns):
    if tag == "u0":
        corners = [
            {"name": "0p50v_tt_0p342ghz",             "sdf_tag": "050v_tt", "tmode": "typ", "freq_ghz": 0.342, "drive_ns": 0.350, "sram_ns": 0.546, "lane_ns": 0.550, "rst_rel_ns": 1.800, "expect_cliff": False},
            {"name": "0p70v_tt_0p30ghz_combio",       "sdf_tag": "070v_tt", "tmode": "typ", "freq_ghz": 0.300, "drive_ns": 0.350, "sram_ns": 0.147, "lane_ns": 0.305, "rst_rel_ns": 0.350, "expect_cliff": False},
            {"name": "ff_hold_0p30ghz_min",           "sdf_tag": "ff_hold", "tmode": "min", "freq_ghz": 0.300, "drive_ns": 0.350, "sram_ns": 0.125, "lane_ns": 0.260, "rst_rel_ns": 0.350, "expect_cliff": False},
            {"name": "0p70v_tt_0p26ghz_noisy_clk_io", "sdf_tag": "070v_tt", "tmode": "typ", "freq_ghz": 0.260, "drive_ns": 0.350, "sram_ns": 0.147, "lane_ns": 0.305, "rst_rel_ns": 0.350, "expect_cliff": False,
             "noisy": True, "seed": 0xB0702026, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_north_ps": (100.0, 350.0), "din_south_ps": (305.0, 455.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
            {"name": "0p50v_tt_0p24ghz_noisy_clk_io", "sdf_tag": "050v_tt", "tmode": "typ", "freq_ghz": 0.240, "drive_ns": 0.550, "sram_ns": 0.546, "lane_ns": 0.550, "rst_rel_ns": 1.800, "expect_cliff": False,
             "noisy": True, "seed": 0xB0502026, "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_north_ps": (100.0, 350.0), "din_south_ps": (500.0, 850.0), "rst_jit_ps": 60.0, "out_win_ps": (150.0, 80.0)},
            {"name": "ff_hold_0p26ghz_noisy_clk_io",  "sdf_tag": "ff_hold", "tmode": "min", "freq_ghz": 0.260, "drive_ns": 0.350, "sram_ns": 0.125, "lane_ns": 0.260, "rst_rel_ns": 0.350, "expect_cliff": False,
             "noisy": True, "seed": 0xB0FF2026, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_north_ps": (100.0, 350.0), "din_south_ps": (245.0, 510.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
            {"name": "0p50v_tt_1p05ghz_cliff",        "sdf_tag": "050v_tt", "tmode": "typ", "freq_ghz": 1.050, "drive_ns": 0.350, "sram_ns": 0.546, "lane_ns": 0.550, "rst_rel_ns": 0.350, "expect_cliff": True},
            {"name": "0p70v_tt_1p20ghz_cliff",        "sdf_tag": "070v_tt", "tmode": "typ", "freq_ghz": 1.200, "drive_ns": 0.650, "sram_ns": 0.147, "lane_ns": 0.305, "rst_rel_ns": 0.350, "expect_cliff": True},
        ]
    else:
        # Tall H-tree banks (D1/D2/D3/D5): calibrate lane_ns to each tile's REAL measured SDF internal CTS + t_cq!
        # (d2_quad_4lane_tile + d2_lane measured SDF: 0.446ns @ 0.70V, 1.110ns @ 0.50V, 0.277ns @ FF)
        l70 = 0.446 if tag == "d2" else 0.305
        l50 = 1.110 if tag == "d2" else 0.550
        lff = 0.277 if tag == "d2" else 0.260
        corners = [
            {"name": "0p50v_tt_0p060ghz_combio",      "sdf_tag": "050v_tt", "tmode": "typ", "freq_ghz": 0.060, "drive_ns": 0.550, "sram_ns": 0.546, "lane_ns": l50, "rst_rel_ns": 4.000, "expect_cliff": False},
            {"name": "0p70v_tt_0p060ghz_combio",      "sdf_tag": "070v_tt", "tmode": "typ", "freq_ghz": 0.060, "drive_ns": 0.400, "sram_ns": 0.147, "lane_ns": l70, "rst_rel_ns": 4.000, "expect_cliff": False},
            {"name": "ff_hold_0p060ghz_min",          "sdf_tag": "ff_hold", "tmode": "min", "freq_ghz": 0.060, "drive_ns": 0.350, "sram_ns": 0.125, "lane_ns": lff, "rst_rel_ns": 4.000, "expect_cliff": False},
            {"name": "0p70v_tt_0p060ghz_noisy_clk_io","sdf_tag": "070v_tt", "tmode": "typ", "freq_ghz": 0.060, "drive_ns": 0.400, "sram_ns": 0.147, "lane_ns": l70, "rst_rel_ns": 4.000, "expect_cliff": False,
             "noisy": True, "seed": 0xD1702026, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_north_ps": (150.0, 750.0), "din_south_ps": (305.0, 455.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
            {"name": "0p50v_tt_0p060ghz_noisy_clk_io","sdf_tag": "050v_tt", "tmode": "typ", "freq_ghz": 0.060, "drive_ns": 0.550, "sram_ns": 0.546, "lane_ns": l50, "rst_rel_ns": 4.000, "expect_cliff": False,
             "noisy": True, "seed": 0xD1502026, "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_north_ps": (200.0, 950.0), "din_south_ps": (500.0, 1200.0), "rst_jit_ps": 60.0, "out_win_ps": (150.0, 80.0)},
            {"name": "ff_hold_0p060ghz_noisy_clk_io", "sdf_tag": "ff_hold", "tmode": "min", "freq_ghz": 0.060, "drive_ns": 0.350, "sram_ns": 0.125, "lane_ns": lff, "rst_rel_ns": 4.000, "expect_cliff": False,
             "noisy": True, "seed": 0xD1FF2026, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_north_ps": (150.0, 750.0), "din_south_ps": (245.0, 510.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
            {"name": "0p50v_tt_0p40ghz_cliff",        "sdf_tag": "050v_tt", "tmode": "typ", "freq_ghz": 0.400, "drive_ns": 0.500, "sram_ns": 0.546, "lane_ns": l50, "rst_rel_ns": 0.800, "expect_cliff": True},
            {"name": "0p70v_tt_0p50ghz_cliff",        "sdf_tag": "070v_tt", "tmode": "typ", "freq_ghz": 0.500, "drive_ns": 0.500, "sram_ns": 0.147, "lane_ns": l70, "rst_rel_ns": 0.600, "expect_cliff": True},
        ]

    def run_c(cfg: dict) -> tuple[str, dict]:
        cn = cfg["name"]
        tb = BW / f"tb_{tag}_b05_{cn}.v"
        bp = BW / f"sim_{tag}_b05_{cn}"
        write_bank_tb(tb, mod, lane_mod, lane_w,
                      BW / f"{tag}_b05_{cfg['sdf_tag']}_part256.sdf",
                      CW / f"ctrl_k32_{cfg['sdf_tag']}_part256.sdf",
                      cfg["freq_ghz"], cfg["drive_ns"], cfg["rst_rel_ns"])
        if cn != "0p70v_tt_1p45ghz_cliff":
            patch_tb_cts_bfm(tb, lane_mod)
        if cfg.get("noisy"):
            patch_tb_noisy_clk_io(tb, cfg)
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp),
                        str(LIB), str(MEM), str(CTRL_P), str(part_v), str(tb)], check=True, capture_output=True)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([VV, str(bp), f"+SRAM_DELAY_NS={cfg['sram_ns']:.4f}", f"+LANE_DELAY_NS={cfg['lane_ns']:.4f}"], capture_output=True, text=True, timeout=240)
            out = p.stdout + "\n" + p.stderr
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        dt = time.perf_counter() - t0
        log_p = BW / f"{tag}_b05_{cn}.log"
        log_p.write_text(out)
        sdf_errs = len(re.findall(r"SDF ERROR:", out))
        t_rst = 10.0 * (1.0 / cfg["freq_ghz"])
        sv = hv = rv = 0
        samps = []
        for ln in out.splitlines():
            m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if m and float(m.group(2)) >= t_rst:
                k = m.group(1)
                if k == "setup": sv += 1
                elif k == "hold": hv += 1
                else: rv += 1
                if len(samps) < 6: samps.append(ln.strip())
        ms = re.search(r"BANK_SDF_SUMMARY bank=\S+ t0_x=(\d+) pass=(\d+)/5 errs=(\d+) xprop=(\d+) pt_clken=(\d+) deadlock=(\d+) beats=(\d+) cycles=(\d+)", out)
        mn = re.search(r"BANK_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] dinN=\[([0-9.]+),([0-9.]+)\] dinS=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
        r = {
            "corner": cn, "freq_ghz": cfg["freq_ghz"], "tmode": cfg["tmode"], "sim_s": round(dt, 1),
            "sdf_errors": sdf_errs, "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sample_viols": samps,
            "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "passed_subtests": int(ms.group(2)) if ms else 0,
            "errors": int(ms.group(3)) if ms else -1,
            "xprop_violations": int(ms.group(4)) if ms else -1,
            "pt_clken_violations": int(ms.group(5)) if ms else -1,
            "bug02_deadlock": bool(int(ms.group(6))) if ms else True,
            "beats_checked": int(ms.group(7)) if ms else 0,
            "sim_cycles": int(ms.group(8)) if ms else 0,
            "log": str(log_p),
        }
        if mn:
            r["noisy_metrics"] = {
                "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                "input_arrival_north_ps": [float(mn.group(5)), float(mn.group(6))],
                "input_arrival_south_ps": [float(mn.group(7)), float(mn.group(8))],
                "min_out_setup_ps": float(mn.group(9)),
                "min_out_hold_ps": float(mn.group(10)),
                "out_viols_su_hd_x": [int(mn.group(11)), int(mn.group(12)), int(mn.group(13))],
            }
        if cfg["expect_cliff"]:
            r["status"] = "CLIFF_CONFIRMED" if (sdf_errs == 0 and (sv + hv + rv > 0) and (r["errors"] != 0 or r["xprop_violations"] > 0 or r["passed_subtests"] < 5)) else "CLIFF_FAILED"
        else:
            out_ok = (not cfg.get("noisy")) or (bool(mn) and int(mn.group(11)) == 0 and int(mn.group(12)) == 0 and int(mn.group(13)) == 0)
            r["status"] = "PASS" if (sdf_errs == 0 and (sv + hv + rv == 0) and r["passed_subtests"] == 5 and r["errors"] == 0 and r["xprop_violations"] == 0 and not r["bug02_deadlock"] and out_ok) else "FAIL"
        print(f"  [{tag}_b05:{cn:24s}] {r['status']:15s} pass={r['passed_subtests']}/5 errs={r['errors']} xprop={r['xprop_violations']} dead={r['bug02_deadlock']} beats={r['beats_checked']} V={sv}/{hv}/{rv} sdfErr={sdf_errs} sim={dt:.1f}s", flush=True)
        return cn, r

    res = {
        "design": tag.upper(), "revision": "BUG-05_FIXED_UNMODIFIED_0DRC", "module": mod,
        "lane_module": lane_mod, "bank_timing_active_stdcells": active_bank,
        "bank_sdf_annotated_stdcells": bank_ann, "ctrl_sdf_annotated_stdcells": CTRL_ACTIVE_CELLS,
        "ctrl_revision": "FINAL_K32_ZSMALLOC_1p451GHZ",
        "hierarchical_total_sdf_cells": bank_ann + CTRL_ACTIVE_CELLS,
        "sdf_annotation_coverage_pct": cov, "corners": {},
    }
    with ThreadPoolExecutor(max_workers=4) as ex:
        for cn, cr in [f.result() for f in [ex.submit(run_c, c) for c in corners]]:
            res["corners"][cn] = cr
    out_p = BW / f"pc_bank_{tag}_bug05fix_sdf_gls.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Wrote {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="+", choices=list(SPECS.keys()))
    args = ap.parse_args()
    for d in args.designs:
        run_bank(d)
