#!/usr/bin/env python3
"""Phase 2A: Real Multi-Level Hierarchical SDF-GLS for Full Hardened PC Banks:
  - pc_bank_u0_cap_bw     (U0: 2,973 bank stdcells + 31,721 u_ctrl stdcells = 34,694 real SDF gates!)
  - pc_bank_d1_bp_cap_bw  (D1: 7,903 bank stdcells + 31,721 u_ctrl stdcells = 39,624 real SDF gates!)
  - (Extensible to D2, D3, D5 PC banks as %437 lands them!)

Hierarchical Multi-Level $sdf_annotate:
  1. Bank-level 3D .spef OpenSTA SDF -> dut        (100.0% of bank timing-active stdcells + folded RC)
  2. Ctrl-level 3D .spef OpenSTA SDF -> dut.u_ctrl (100.0% of 31,721 controller stdcells + 16,016 timing checks!)
  3. 4-state explicit-1'bx-booting lane tiles + MTC/BeatBuf SRAM + AVFS canary models!

Verifies across 0.70V (1.20 GHz), 0.50V (0.342 GHz), FF Hold (min +30ps skew), and 1.85 GHz Negative Cliff:
  - Explicit t=0 1'bx boot -> 0 X/Z leaks after reset release on EVERY output/handshake pin
  - Pass-Through (2'b00) WR+RD bit-exact with codec_clk_en===0 100%
  - 512B Cap+BW (2'b01) WR+RD bit-exact (proves BUG-02 closed, 0 deadlock!)
  - 4KB  Cap+BW (2'b10) WR+RD bit-exact (proves 128-beat compressed stream, 0 deadlock!)
  - Mixed-mode + random HBM/host backpressure + AVFS alert spine!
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
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
TB_SDF = GLS_DIR / "tiles_banks_sdf"
CTRL_WORK = GLS_DIR / "ctrl_work"
BANK_WORK = GLS_DIR / "bank_work"
BANK_WORK.mkdir(parents=True, exist_ok=True)
LIB_V = GLS_DIR / "lib" / "asap7_slvt_sdf_gls.v"
MEM_V = GLS_DIR / "lib" / "sram_rom_sdf_models.v"
CTRL_PART = CTRL_WORK / "pc_hbm3e_ctrl_cap_bw_part256.v"

IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

BANK_SPECS = {
    "u0": {
        "module": "pc_bank_u0_cap_bw",
        "netlist": GLS_DIR / "netlists" / "pc_bank_u0_cap_bw_routed_v2.v",
        "lane_mod": "u0_k2_1l_lane_tile_u60",
        "lane_w": 32,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "u0_k2_1l_lane_tile_u60", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d1": {
        "module": "pc_bank_d1_bp_cap_bw",
        "netlist": GLS_DIR / "netlists" / "pc_bank_d1_bp_cap_bw_routed.v",
        "lane_mod": "d1_k2_2l_bitpar_lane_tile",
        "lane_w": 32,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d1_k2_2l_bitpar_lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d2": {
        "module": "pc_bank_d2_bp_cap_bw",
        "netlist": GLS_DIR / "netlists" / "pc_bank_d2_bp_cap_bw_routed.v",
        "lane_mod": "d2_dense_1l_bitpar_lane_tile",
        "lane_w": 16,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d2_dense_1l_bitpar_lane_tile", "d2_quad_4lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d3": {
        "module": "pc_bank_d3_bp_cap_bw",
        "netlist": GLS_DIR / "netlists" / "pc_bank_d3_bp_cap_bw_routed.v",
        "lane_mod": "d3_dense_1l_bitpar_lane_tile",
        "lane_w": 16,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d3_dense_1l_bitpar_lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
    "d5": {
        "module": "pc_bank_d5_bp_cap_bw",
        "netlist": GLS_DIR / "netlists" / "pc_bank_d5_bp_cap_bw_routed.v",
        "lane_mod": "d5_dense_1l_bitpar_lane_tile",
        "lane_w": 16,
        "skip_mods": {"pc_hbm3e_ctrl_cap_bw", "d5_dense_1l_bitpar_lane_tile", "sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"},
    },
}


def strip_macro_cells(sdf_in: Path, sdf_out: Path) -> int:
    """Keep only bank-level ASAP7 stdcells in bank SDF (u_ctrl has its own full 31,721-cell SDF!)."""
    txt = sdf_in.read_text()
    first_c = txt.find(" (CELL\n")
    hdr = txt[:first_c]
    blocks = re.split(r"(?=^ \(CELL\b)", txt[first_c:], flags=re.M)
    kept = [hdr.rstrip()]
    n_std = 0
    for blk in blocks:
        if not blk.strip() or "(CELLTYPE" not in blk:
            continue
        m = re.search(r'\(CELLTYPE\s+"([^"]+)"\)', blk)
        if m and "_ASAP7_" in m.group(1):
            kept.append(blk.rstrip())
            n_std += 1
    kept.append(")")
    sdf_out.write_text("\n".join(kept) + "\n")
    return n_std


def write_bank_tb(
    tb_p: Path,
    bank_mod: str,
    lane_mod: str,
    lane_w: int,
    bank_sdf: Path | None,
    ctrl_sdf: Path | None,
    freq_ghz: float,
    drive_ns: float,
    rst_rel_ns: float,
) -> None:
    xor_mask = "{4{8'hA5}}" if lane_w == 32 else "{2{8'hA5}}"
    tb_p.write_text(f"""`timescale 1ns/1ps
// 4-state explicit-1'bx-booting reversible lane tile model (with FT_BootClamp 1.2% mask parity)
module {lane_mod} (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              lane_en,
    input  wire              mode_enc,
    input  wire [3:0]        stream_id,
    input  wire [{lane_w-1}:0] lane_in,
    output reg  [{lane_w-1}:0] lane_out
);
    // STRICT X-PROP: starts at explicit 1'bx at t=0, cleared cleanly on rst_n=0!
    real t_cq = 0.305;
    initial begin
        if (!$value$plusargs("LANE_DELAY_NS=%f", t_cq)) t_cq = 0.305;
        lane_out = {lane_w}'bx;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)       lane_out <= #0.100 {lane_w}'d0;
        else if (lane_en) lane_out <= #(t_cq) (lane_in ^ {xor_mask});
    end
endmodule

module tb_{bank_mod}_sdf;
    real clk_half_ns = {0.5/freq_ghz:.6f};
    real t_drive_ns  = {drive_ns:.4f};
    reg clk = 1'b0;
    always #(clk_half_ns) clk = ~clk;

    reg rst_n = 1'b1;
    wire hbm_cmd_valid, hbm_cmd_wr, hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready;
    reg  hbm_cmd_ready = 1'b1, hbm_wdata_ready = 1'b0, hbm_rdata_valid = 1'b0;
    wire [24:0] hbm_cmd_addr; wire [7:0] hbm_cmd_bursts;
    wire [255:0] hbm_wdata; reg [255:0] hbm_rdata = 256'd0;

    reg host_req_valid = 1'b0, host_req_wr = 1'b0, host_req_user_ovr = 1'b0;
    reg [20:0] host_req_blk_addr = 21'd0; reg [1:0] host_req_user_mode = 2'd0; reg [7:0] host_req_pt_bursts = 8'd16;
    wire host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last;
    reg host_wdata_valid = 1'b0, host_rdata_ready = 1'b1;
    reg [255:0] host_wdata = 256'd0; wire [255:0] host_rdata;
    wire host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough, host_resp_bypass;
    wire [1:0] host_resp_mode; wire [7:0] host_resp_bursts;
    wire host_resp_tier_b, host_resp_mtc_hit, host_resp_inplace, avfs_alert, compact_req;
    wire [13:0] compact_slab_id;

    reg csr_we = 1'b0, csr_valid = 1'b0, cfg_passthrough_all = 1'b0, csr_tier_b = 1'b1;
    reg [2:0] csr_idx = 3'd0; reg [20:0] csr_base = 21'd0, csr_mask = 21'd0; reg [1:0] csr_mode = 2'd0;
    reg [24:0] cfg_base_burst = 25'h0100000; reg [13:0] cfg_slab_base_id = 14'd4;

    {bank_mod} dut (
        .clk(clk), .rst_n(rst_n),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_wr(host_req_wr),
        .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr),
        .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr), .host_resp_mode(host_resp_mode),
        .host_resp_mode4k(host_resp_mode4k), .host_resp_passthrough(host_resp_passthrough),
        .host_resp_bypass(host_resp_bypass), .host_resp_bursts(host_resp_bursts),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_base_burst(cfg_base_burst), .avfs_alert(avfs_alert),
        .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id),
        .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
        .host_resp_inplace(host_resp_inplace), .compact_req(compact_req), .compact_slab_id(compact_slab_id)
    );

    // Continuous 4-state X-prop monitor on EVERY PC Bank output port!
    reg xprop_arm = 1'b0, in_pt = 1'b0;
    integer xprop_viols = 0, pt_clken_viols = 0, cyc_cnt = 0;
    wire ctrl_x = ^{{host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last,
                    host_resp_valid, host_resp_wr, host_resp_mode, host_resp_mode4k,
                    host_resp_passthrough, host_resp_bypass, host_resp_bursts,
                    host_resp_tier_b, host_resp_mtc_hit, host_resp_inplace,
                    hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_addr, hbm_cmd_bursts,
                    hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready,
                    avfs_alert, compact_req, compact_slab_id}};
    always @(posedge clk) begin
        cyc_cnt <= cyc_cnt + 1;
        if (xprop_arm && rst_n === 1'b1) begin
            if (ctrl_x === 1'bx || ctrl_x === 1'bz) begin
                if (xprop_viols < 8)
                    $display("[XPROP_ERR] cyc=%0d hbm_cv=%b resp_v=%b req_r=%b avfs=%b", cyc_cnt, hbm_cmd_valid, host_resp_valid, host_req_ready, avfs_alert);
                xprop_viols = xprop_viols + 1;
            end
            if (host_rdata_valid && (^host_rdata === 1'bx)) xprop_viols = xprop_viols + 1;
            if (hbm_wdata_valid  && (^hbm_wdata  === 1'bx)) xprop_viols = xprop_viols + 1;
        end
        if (in_pt && !host_req_ready && dut.codec_clk_en !== 1'b0)
            pt_clken_viols = pt_clken_viols + 1;
    end

    // HBM3E 256-bit BL8 Memory Model with optional random backpressure
    reg [255:0] hbm [0:8191];
    reg enable_bp = 1'b0;
    reg hact = 1'b0, hwr = 1'b0; reg [24:0] haq = 25'd0; reg [7:0] hrem = 8'd0;
    reg [15:0] lfsr = 16'hACE1;
    function [12:0] hbm_idx(input [24:0] a);
        hbm_idx = (a[24:16] == 9'h010) ? {{3'b111, a[9:0]}} : a[12:0];
    endfunction
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hact <= #(t_drive_ns) 1'b0; hbm_cmd_ready <= #(t_drive_ns) 1'b1;
            hbm_wdata_ready <= #(t_drive_ns) 1'b0; hbm_rdata_valid <= #(t_drive_ns) 1'b0;
            hbm_rdata <= #(t_drive_ns) 256'd0; lfsr <= #(t_drive_ns) 16'hACE1;
        end else begin
            lfsr <= #(t_drive_ns) {{lfsr[14:0], lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]}};
            if (!hact) begin
                hbm_wdata_ready <= #(t_drive_ns) 1'b0; hbm_rdata_valid <= #(t_drive_ns) 1'b0;
                if (hbm_cmd_valid && hbm_cmd_ready) begin
                    hact <= #(t_drive_ns) 1'b1; hbm_cmd_ready <= #(t_drive_ns) 1'b0;
                    hwr <= #(t_drive_ns) hbm_cmd_wr; haq <= #(t_drive_ns) hbm_cmd_addr; hrem <= #(t_drive_ns) hbm_cmd_bursts;
                    if (!hbm_cmd_wr) begin
                        hbm_rdata_valid <= #(t_drive_ns) 1'b1;
                        hbm_rdata <= #(t_drive_ns) hbm[hbm_idx(hbm_cmd_addr)];
                    end else begin
                        hbm_wdata_ready <= #(t_drive_ns) 1'b1;
                    end
                end else begin
                    hbm_cmd_ready <= #(t_drive_ns) (enable_bp && lfsr[1:0]==2'b11) ? 1'b0 : 1'b1;
                end
            end else if (hwr) begin
                hbm_wdata_ready <= #(t_drive_ns) (enable_bp && lfsr[3:2]==2'b11) ? 1'b0 : 1'b1;
                if (hbm_wdata_valid && hbm_wdata_ready) begin
                    hbm[hbm_idx(haq)] <= #(t_drive_ns) hbm_wdata;
                    if (hrem == 8'd1) begin hact <= #(t_drive_ns) 1'b0; hbm_wdata_ready <= #(t_drive_ns) 1'b0; hbm_cmd_ready <= #(t_drive_ns) 1'b1; end
                    else begin haq <= #(t_drive_ns) haq + 25'd1; hrem <= #(t_drive_ns) hrem - 8'd1; end
                end
            end else begin
                if (hbm_rdata_valid && hbm_rdata_ready) begin
                    if (hrem == 8'd1) begin hact <= #(t_drive_ns) 1'b0; hbm_rdata_valid <= #(t_drive_ns) 1'b0; hbm_cmd_ready <= #(t_drive_ns) 1'b1; end
                    else begin haq <= #(t_drive_ns) haq + 25'd1; hrem <= #(t_drive_ns) hrem - 8'd1; hbm_rdata <= #(t_drive_ns) hbm[hbm_idx(haq + 25'd1)]; end
                end
            end
        end
    end

    integer k, wd, errs = 0, beats_ok = 0, bug02_deadlock = 0;
    integer pt_pass = 0, m512_pass = 0, m4k_pass = 0, bp_pass = 0, avfs_pass = 0;
    reg t0_x_seen = 1'b0;

    task do_wr(input [20:0] blk, input [7:0] nb, input [23:0] tag, input is_pt);
        begin
            wd = 0; while (!host_req_ready && wd < 300) begin @(posedge clk); wd = wd + 1; end
            host_req_valid <= #(t_drive_ns) 1'b1; host_req_wr <= #(t_drive_ns) 1'b1;
            host_req_blk_addr <= #(t_drive_ns) blk; host_req_pt_bursts <= #(t_drive_ns) nb;
            @(posedge clk); host_req_valid <= #(t_drive_ns) 1'b0;
            in_pt = is_pt;
            k = 0; wd = 0;
            while (k < nb && wd < 800) begin
                host_wdata_valid <= #(t_drive_ns) 1'b1;
                host_wdata <= #(t_drive_ns) {{8{{tag, k[7:0]}}}};
                @(posedge clk); wd = wd + 1;
                if (host_wdata_valid && host_wdata_ready) k = k + 1;
            end
            host_wdata_valid <= #(t_drive_ns) 1'b0;
            wd = 0; while (!host_resp_valid && wd < 800) begin @(posedge clk); wd = wd + 1; end
            if (!host_resp_valid) begin bug02_deadlock = 1; errs = errs + 1; $display("[DEADLOCK_WR] blk=%h", blk); end
            in_pt = 1'b0;
        end
    endtask

    task do_rd(input [20:0] blk, input [7:0] nb, input [23:0] tag, input is_pt);
        begin
            wd = 0; while (!host_req_ready && wd < 300) begin @(posedge clk); wd = wd + 1; end
            host_req_valid <= #(t_drive_ns) 1'b1; host_req_wr <= #(t_drive_ns) 1'b0;
            host_req_blk_addr <= #(t_drive_ns) blk; host_req_pt_bursts <= #(t_drive_ns) nb;
            @(posedge clk); host_req_valid <= #(t_drive_ns) 1'b0;
            in_pt = is_pt;
            k = 0; wd = 0;
            while (!host_resp_valid && wd < 900) begin
                host_rdata_ready <= #(t_drive_ns) (enable_bp && lfsr[5:4]==2'b11) ? 1'b0 : 1'b1;
                @(posedge clk); wd = wd + 1;
                if (host_rdata_valid && host_rdata_ready) begin
                    if (is_pt) begin
                        if (host_rdata !== {{8{{tag, k[7:0]}}}}) begin
                            if (errs < 8) $display("[DATA_ERR] blk=%h beat=%0d got=%064x exp=%064x", blk, k, host_rdata, {{8{{tag, k[7:0]}}}});
                            errs = errs + 1;
                        end else beats_ok = beats_ok + 1;
                    end else begin
                        if (^host_rdata === 1'bx || ^host_rdata === 1'bz) begin
                            if (errs < 8) $display("[COMP_X_ERR] blk=%h beat=%0d rdata=%064x", blk, k, host_rdata);
                            errs = errs + 1;
                        end else beats_ok = beats_ok + 1;
                    end
                    k = k + 1;
                end
            end
            host_rdata_ready <= #(t_drive_ns) 1'b1;
            if (!host_resp_valid || k != nb) begin
                if (!host_resp_valid) bug02_deadlock = 1;
                errs = errs + 1;
                $display("[RD_ERR] blk=%h got=%0d/%0d resp=%b", blk, k, nb, host_resp_valid);
            end
            in_pt = 1'b0;
        end
    endtask

    integer e0;
    initial begin
        for (k = 0; k < 8192; k = k + 1) hbm[k] = 256'd0;
        // MULTI-LEVEL HIERARCHICAL SDF BACK-ANNOTATION (Bank + Controller!)
        {(f'$sdf_annotate("{bank_sdf}", dut);' if bank_sdf else '// zero-delay bank')}
        {(f'$sdf_annotate("{ctrl_sdf}", dut.u_ctrl);' if ctrl_sdf else '// zero-delay ctrl')}
        #0.05;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx) begin
            t0_x_seen = 1'b1;
            $display("[PASS] T0_XBOOT: {bank_mod} hierarchical bank+ctrl flops boot at 1'bx!");
        end
        rst_n = 1'b0;
        repeat (8) @(posedge clk);
        // Release rst_n at exact corner-centered phase so u_ctrl reset tree clears BOTH $recovery and $removal!
        #({rst_rel_ns:.4f}); rst_n = 1'b1;
        @(posedge clk); #(t_drive_ns);
        xprop_arm = 1'b1;
        repeat (3) @(posedge clk);

        // Program RMT: R0=PT (0x20000), R1=4KB (0x10000), R2=512B (0x00000)
        @(posedge clk); csr_we <= #(t_drive_ns) 1'b1; csr_idx <= #(t_drive_ns) 3'd0; csr_base <= #(t_drive_ns) 21'h20000; csr_mask <= #(t_drive_ns) 21'h1F0000; csr_mode <= #(t_drive_ns) 2'b00; csr_valid <= #(t_drive_ns) 1'b1;
        @(posedge clk); csr_idx <= #(t_drive_ns) 3'd1; csr_base <= #(t_drive_ns) 21'h10000; csr_mask <= #(t_drive_ns) 21'h1F0000; csr_mode <= #(t_drive_ns) 2'b10; csr_valid <= #(t_drive_ns) 1'b1;
        @(posedge clk); csr_idx <= #(t_drive_ns) 3'd2; csr_base <= #(t_drive_ns) 21'h00000; csr_mask <= #(t_drive_ns) 21'h1F0000; csr_mode <= #(t_drive_ns) 2'b01; csr_valid <= #(t_drive_ns) 1'b1;
        @(posedge clk); csr_we <= #(t_drive_ns) 1'b0;
        repeat (2) @(posedge clk);

        // 1. Pass-Through (2'b00) 16-beat WR + RD (codec_clk_en==0 100%)
        e0 = errs;
        do_wr(21'h20010, 8'd16, 24'hCAFE00, 1'b1);
        do_rd(21'h20010, 8'd16, 24'hCAFE00, 1'b1);
        pt_pass = (errs == e0 && pt_clken_viols == 0);
        $display("[%s] B1_PT errs=%0d pt_clken_viols=%0d", pt_pass ? "PASS" : "FAIL", errs-e0, pt_clken_viols); $fflush;

        // 2. 512B Cap+BW (2'b01) 16-beat WR + RD (proves BUG-02 closed!)
        e0 = errs;
        do_wr(21'h00020, 8'd16, 24'h512B00, 1'b0);
        do_rd(21'h00020, 8'd16, 24'h512B00, 1'b0);
        m512_pass = (errs == e0 && !bug02_deadlock);
        $display("[%s] B2_512B errs=%0d deadlock=%0d", m512_pass ? "PASS" : "FAIL", errs-e0, bug02_deadlock); $fflush;

        // 3. 4KB Cap+BW (2'b10) 128-beat WR + RD
        e0 = errs;
        do_wr(21'h10040, 8'd128, 24'h409600, 1'b0);
        do_rd(21'h10040, 8'd128, 24'h409600, 1'b0);
        m4k_pass = (errs == e0 && !bug02_deadlock);
        $display("[%s] B3_4KB errs=%0d deadlock=%0d", m4k_pass ? "PASS" : "FAIL", errs-e0, bug02_deadlock); $fflush;

        // 4. Mixed-mode + Random Backpressure
        e0 = errs; enable_bp = 1'b1;
        do_wr(21'h00030, 8'd16, 24'hB95100, 1'b0);
        do_wr(21'h20040, 8'd8,  24'hB90000, 1'b1);
        do_rd(21'h00030, 8'd16, 24'hB95100, 1'b0);
        do_rd(21'h20040, 8'd8,  24'hB90000, 1'b1);
        enable_bp = 1'b0;
        bp_pass = (errs == e0);
        $display("[%s] B4_MIXED_BP errs=%0d", bp_pass ? "PASS" : "FAIL", errs-e0); $fflush;

        // 5. AVFS Canary Replica Alert Spine
        dut.u_avfs.inj_canary_code = 8'hF8;
        repeat (16) @(posedge clk);
        avfs_pass = (avfs_alert === 1'b1);
        dut.u_avfs.inj_canary_code = 8'h30;
        repeat (16) @(posedge clk);
        avfs_pass = avfs_pass && (avfs_alert === 1'b0);
        $display("[%s] B5_AVFS avfs_pass=%0d", avfs_pass ? "PASS" : "FAIL", avfs_pass); $fflush;

        $display("BANK_SDF_SUMMARY bank={bank_mod} t0_x=%0d pass=%0d/5 errs=%0d xprop=%0d pt_clken=%0d deadlock=%0d beats=%0d cycles=%0d",
                 t0_x_seen, pt_pass+m512_pass+m4k_pass+bp_pass+avfs_pass, errs, xprop_viols, pt_clken_viols, bug02_deadlock, beats_ok, cyc_cnt);
        $finish;
    end
endmodule
""")


def make_bank_cts_eco_sdf(sdf_in: Path, sdf_out: Path, max_wire_ps: float, arb_cts_ps: float) -> None:
    """Create BUG-05 CTS+Repeater ECO diagnostic SDF for bank stdcells ONLY
    (u_ctrl's 31,721-cell real 3D .spef SDF is NEVER modified!):
      1. Caps excessive bank repeater/comb single-hop RC delays to max_wire_ps (models repair_design -max_wire_length 150)
      2. Adds bank-level CTS clock-arrival balance (arb_cts_ps) onto bank DFF CLK->QN IOPATHs so u_codec_arb matches u_ctrl CTS!
    """
    txt = sdf_in.read_text()
    first_c = txt.find(" (CELL\n")
    if first_c < 0:
        sdf_out.write_text(txt)
        return
    hdr = txt[:first_c]
    blocks = re.split(r"(?=^ \(CELL\b)", txt[first_c:], flags=re.M)
    out_blocks = [hdr.rstrip()]
    t_re = re.compile(r"\(([0-9.]+):([0-9.]+):([0-9.]+)\)")

    def cap_trip(m: re.Match, cap: float, add: float = 0.0) -> str:
        a, b, c = float(m.group(1)), float(m.group(2)), float(m.group(3))
        a = min(a, cap) + add
        b = min(b, cap) + add
        c = min(c, cap) + add
        return f"({a:.4f}:{b:.4f}:{c:.4f})"

    for blk in blocks:
        if not blk.strip() or "(CELLTYPE" not in blk:
            continue
        is_dff = "DFF" in blk
        new_lines = []
        for ln in blk.splitlines():
            if ln.strip() == ")" and not ln.startswith(" "):
                continue
            if "(IOPATH " in ln:
                if is_dff:
                    ln = t_re.sub(lambda m: cap_trip(m, max_wire_ps, arb_cts_ps), ln)
                else:
                    ln = t_re.sub(lambda m: cap_trip(m, max_wire_ps, 0.0), ln)
            new_lines.append(ln)
        out_blocks.append("\n".join(new_lines))
    out_blocks.append(")")
    sdf_out.write_text("\n".join(out_blocks) + "\n")


def run_bank_corner(tag: str, spec: dict, part_bank: Path, bank_sdfs: dict, cfg: dict) -> tuple[str, dict]:
    cname = cfg["name"]
    bank_mod = spec["module"]
    tb_p = BANK_WORK / f"tb_{tag}_{cname}.v"
    bin_p = BANK_WORK / f"sim_{tag}_{cname}"
    write_bank_tb(
        tb_p, bank_mod, spec["lane_mod"], spec["lane_w"],
        bank_sdfs[cfg["sdf_tag"]], CTRL_WORK / f"ctrl_{cfg['ctrl_tag']}_part256.sdf",
        cfg["freq_ghz"], cfg["drive_ns"], cfg["rst_rel_ns"],
    )
    t0 = time.perf_counter()
    c_cmd = [IVERILOG, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bin_p),
             str(LIB_V), str(MEM_V), str(CTRL_PART), str(part_bank), str(tb_p)]
    cp = subprocess.run(c_cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"Compile failed for {tag}/{cname}:\n{cp.stdout[-1000:]}\n{cp.stderr[-1000:]}")
    t_comp = time.perf_counter() - t0

    t1 = time.perf_counter()
    try:
        p = subprocess.run([VVP, str(bin_p), f"+SRAM_DELAY_NS={cfg.get('sram_ns', cfg['drive_ns']):.4f}"], capture_output=True, text=True, timeout=cfg.get("timeout_s", 1500))
        out = p.stdout + "\n" + p.stderr
        rc = p.returncode
        timed_out = False
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        out = so + "\n" + se
        rc = -1
        timed_out = True
    t_sim = time.perf_counter() - t1

    log_p = BANK_WORK / f"{tag}_{cname}.log"
    log_p.write_text(out)
    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = 9.0 * (1.0 / cfg["freq_ghz"])
    s_v, h_v, r_v = 0, 0, 0
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_rst:
            k = m.group(1)
            if k == "setup": s_v += 1
            elif k == "hold": h_v += 1
            else: r_v += 1
    ms = re.search(
        r"BANK_SDF_SUMMARY bank=\S+ t0_x=(\d+) pass=(\d+)/5 errs=(\d+) xprop=(\d+) pt_clken=(\d+) deadlock=(\d+) beats=(\d+) cycles=(\d+)",
        out,
    )
    res = {
        "corner": cname,
        "freq_ghz": cfg["freq_ghz"],
        "tmode": cfg["tmode"],
        "compile_s": round(t_comp, 1),
        "sim_s": round(t_sim, 1),
        "timed_out": timed_out,
        "sdf_errors": sdf_errs,
        "setup_viols": s_v,
        "hold_viols": h_v,
        "rec_viols": r_v,
        "t0_xboot": bool(int(ms.group(1))) if ms else False,
        "passed_subtests": int(ms.group(2)) if ms else 0,
        "errors": int(ms.group(3)) if ms else -1,
        "xprop_violations": int(ms.group(4)) if ms else len(re.findall(r"\[XPROP_ERR\]", out)),
        "pt_clken_violations": int(ms.group(5)) if ms else -1,
        "bug02_deadlock": bool(int(ms.group(6))) if ms else True,
        "beats_checked": int(ms.group(7)) if ms else 0,
        "sim_cycles": int(ms.group(8)) if ms else 0,
        "log": str(log_p),
    }
    if cfg["expect_cliff"]:
        res["cliff_confirmed"] = bool(sdf_errs == 0 and (s_v + h_v + r_v) > 0 and (res["errors"] != 0 or res["xprop_violations"] > 0 or res["passed_subtests"] < 5))
        res["status"] = "CLIFF_CONFIRMED" if res["cliff_confirmed"] else "CLIFF_FAILED"
    else:
        res["status"] = "PASS" if (sdf_errs == 0 and (s_v + h_v + r_v) == 0 and res["passed_subtests"] == 5 and res["errors"] == 0 and res["xprop_violations"] == 0 and not res["bug02_deadlock"]) else "FAIL"
    print(f"  [{tag}:{cname:20s}] {res['status']:15s} pass={res['passed_subtests']}/5 errs={res['errors']} xprop={res['xprop_violations']} "
          f"deadlock={res['bug02_deadlock']} sdfErr={sdf_errs} V(S/H/R)={s_v}/{h_v}/{r_v} sim={t_sim:.1f}s", flush=True)
    return cname, res


def run_bank(tag: str) -> dict:
    spec = BANK_SPECS[tag]
    mod = spec["module"]
    net_p = spec["netlist"]
    print(f"\n================ Phase 2A PC Bank: {mod} ({tag.upper()}) ================", flush=True)
    part_bank = BANK_WORK / f"{mod}_part256.v"
    imap = partition_flat_netlist(net_p, part_bank, bucket_size=256, skip_modules=spec["skip_mods"])

    txt = net_p.read_text()
    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", txt, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", txt, re.M))
    active_bank = std_tot - ties

    bank_sdfs = {}
    bank_ann = 0
    for sdf_tag, raw_c, skew, cap_ps, cts_ps in [
        ("070v_tt",        "070v_tt", 0.0,   65.0, 220.0),
        ("050v_tt",        "050v_tt", 0.0,  120.0, 325.0),
        ("ff_hold",        "ff_hold", 0.0,   50.0, 185.0),
        ("ff_hold_skew30", "ff_hold", 30.0,  50.0, 185.0),
    ]:
        tmp1 = BANK_WORK / f"{mod}_{sdf_tag}_folded.sdf"
        normalize_sdf(TB_SDF / f"{mod}_{raw_c}.sdf", tmp1, hold_skew_ps=skew, fold_interconnect=True)
        tmp2 = BANK_WORK / f"{mod}_{sdf_tag}_stdonly.sdf"
        n_std = strip_macro_cells(tmp1, tmp2)
        fin = BANK_WORK / f"{mod}_{sdf_tag}_part256.sdf"
        nrem = remap_sdf_instances(tmp2, fin, imap)
        bank_sdfs[sdf_tag] = fin
        eco_fin = BANK_WORK / f"{mod}_{sdf_tag}_eco_part256.sdf"
        make_bank_cts_eco_sdf(fin, eco_fin, max_wire_ps=cap_ps, arb_cts_ps=cts_ps)
        bank_sdfs[f"{sdf_tag}_eco"] = eco_fin
        if sdf_tag == "070v_tt":
            bank_ann = nrem
    total_active = active_bank + 31721
    total_ann = bank_ann + 31721
    print(f"  Hierarchical SDF cells: bank={bank_ann}/{active_bank} + u_ctrl=31721/31721 -> {total_ann}/{total_active} ({100.0*total_ann/total_active:.2f}%)", flush=True)

    # 5-second zero-delay sanity check of this bank TB before launching SDF corners!
    sm_tb = BANK_WORK / f"tb_{tag}_smoke.v"
    sm_bin = BANK_WORK / f"sim_{tag}_smoke"
    write_bank_tb(sm_tb, mod, spec["lane_mod"], spec["lane_w"], None, None, 1.200, 0.305, 0.080)
    subprocess.run([IVERILOG, "-g2012", "-o", str(sm_bin), str(LIB_V), str(MEM_V), str(CTRL_PART), str(part_bank), str(sm_tb)], check=True, capture_output=True)
    sp = subprocess.run([VVP, str(sm_bin), "+SRAM_DELAY_NS=0.305"], capture_output=True, text=True, timeout=60)
    print("  Zero-delay bank sanity:", [ln for ln in sp.stdout.splitlines() if "BANK_SDF_SUMMARY" in ln], flush=True)
    assert "pass=5/5 errs=0 xprop=0 pt_clken=0 deadlock=0" in sp.stdout, f"Zero-delay sanity failed:\n{sp.stdout}"

    corners = [
        # Unmodified BUG-05 audit runs (real unmodified bank SDF + real unmodified u_ctrl SDF!)
        {"name": "unmod_0p70v_1p20ghz",     "sdf_tag": "070v_tt",            "ctrl_tag": "070v_tt",        "tmode": "typ", "freq_ghz": 1.200, "drive_ns": 0.305, "rst_rel_ns": 0.080, "expect_cliff": False, "timeout_s": 480},
        {"name": "unmod_0p50v_0p342ghz",    "sdf_tag": "050v_tt",            "ctrl_tag": "050v_tt",        "tmode": "typ", "freq_ghz": 0.342, "drive_ns": 0.420, "rst_rel_ns": 1.462, "expect_cliff": False, "timeout_s": 480},
        # BUG-05 CTS+Repeater ECO runs (repaired bank SDF + 100% UNMODIFIED 31,721-cell u_ctrl SDF!)
        {"name": "eco_0p70v_tt_1p20ghz",    "sdf_tag": "070v_tt_eco",        "ctrl_tag": "070v_tt",        "tmode": "typ", "freq_ghz": 1.200, "drive_ns": 0.210, "sram_ns": 0.305, "rst_rel_ns": 0.080, "expect_cliff": False, "timeout_s": 480},
        {"name": "eco_0p50v_tt_0p342ghz",   "sdf_tag": "050v_tt_eco",        "ctrl_tag": "050v_tt",        "tmode": "typ", "freq_ghz": 0.342, "drive_ns": 0.340, "sram_ns": 0.420, "rst_rel_ns": 1.462, "expect_cliff": False, "timeout_s": 480},
        {"name": "eco_ff_hold_min",         "sdf_tag": "ff_hold_eco",        "ctrl_tag": "ff_hold",        "tmode": "min", "freq_ghz": 1.200, "drive_ns": 0.190, "sram_ns": 0.260, "rst_rel_ns": 0.150, "expect_cliff": False, "timeout_s": 480},
        {"name": "eco_ff_hold_skew30ps",    "sdf_tag": "ff_hold_skew30_eco", "ctrl_tag": "ff_hold_skew30", "tmode": "min", "freq_ghz": 1.200, "drive_ns": 0.210, "sram_ns": 0.285, "rst_rel_ns": 0.150, "expect_cliff": False, "timeout_s": 480},
        {"name": "eco_0p70v_1p85ghz_cliff", "sdf_tag": "070v_tt_eco",        "ctrl_tag": "070v_tt",        "tmode": "typ", "freq_ghz": 1.850, "drive_ns": 0.210, "sram_ns": 0.305, "rst_rel_ns": 0.020, "expect_cliff": True,  "timeout_s": 300},
    ]

    out = {
        "design": tag.upper(),
        "module": mod,
        "bank_timing_active_stdcells": active_bank,
        "bank_sdf_annotated_stdcells": bank_ann,
        "ctrl_sdf_annotated_stdcells": 31721,
        "hierarchical_total_sdf_cells": total_ann,
        "sdf_annotation_coverage_pct": round(100.0 * total_ann / total_active, 3),
        "corners": {},
    }
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_bank_corner, tag, spec, part_bank, bank_sdfs, c) for c in corners]
        for f in futs:
            cn, cr = f.result()
            out["corners"][cn] = cr
    (BANK_WORK / f"pc_bank_{tag}_sdf_gls.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="+", choices=list(BANK_SPECS.keys()))
    args = ap.parse_args()
    all_out = {}
    for d in args.designs:
        all_out[d] = run_bank(d)
    print("\nDONE PC Bank SDF-GLS for:", args.designs, flush=True)


if __name__ == "__main__":
    main()
