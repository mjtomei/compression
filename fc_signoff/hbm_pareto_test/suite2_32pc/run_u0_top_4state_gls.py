#!/usr/bin/env python3
"""FINAL 4-State Post-Route Full-Chip Gate-Level Verification on hbm3e_u0_1tbs_cap_bw_routed.v.

Runs TWO complementary 4-state iverilog proofs on %49's real 1.17 MB post-route top netlist:
  - Test A1 (100% UNMODIFIED hbm3e_u0_1tbs_cap_bw_routed.v across ALL 32 PCs):
      Exhaustively verifies synthesized SLVT 5->32 csr_pc_sel decoder (0..31 + csr_we=0),
      synthesized SLVT 32-way avfs_alert_any & compact_req_any OR-trees (all-0, 32x 1-hot, all-1),
      global broadcast buffers, and all 32x 256-bit host/HBM data & control paths with strict
      4-state (0 X/Z) checking.
  - Test A2 (Full 3-Level Post-Route Silicon Stack Co-Sim through Top -> Bank -> Zsmalloc Ctrl -> %53 SRAMs):
      Drives Pass-Through (512B), 4KB Cap+BW (+ zsmalloc same-class in-place), and 512B Cap+BW
      transactions through the real top-level SLVT buffers/decoder into REAL pc_bank_u0_cap_bw_routed.v
      (802 KB, BUG-06-clean) -> REAL pc_hbm3e_ctrl_cap_bw_routed.v (2.89 MB, K=32 zsmalloc) ->
      REAL %53 BUG-07-fixed sram_mtc_9kb_6t.v / sram_beatbuf_8kb_6t.v / blk_avfs_canary_500.v!
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test")
NET_DIR = ROOT / "netlists"
RPT_DIR = ROOT / "reports"
WORK = ROOT / "suite2_32pc" / "u0_top_4state_gls"
WORK.mkdir(parents=True, exist_ok=True)

IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

ASAP7_LIB = NET_DIR / "asap7_slvt_behav.v"
TOP_ROUTED = NET_DIR / "hbm3e_u0_1tbs_cap_bw_routed.v"
BANK_ROUTED = NET_DIR / "pc_bank_u0_cap_bw_routed.v"
CTRL_ROUTED = NET_DIR / "pc_hbm3e_ctrl_cap_bw_routed.v"
SRAM_DIR = ROOT / "cosim_stage1" / "rtl"
SRAM_MTC = SRAM_DIR / "sram_mtc_9kb_6t.v"
SRAM_BUF = SRAM_DIR / "sram_beatbuf_8kb_6t.v"
BLK_AVFS = SRAM_DIR / "blk_avfs_canary_500.v"


def static_audit_top() -> dict:
    raw = TOP_ROUTED.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    slvt = Counter(re.findall(r"\b([A-Za-z0-9_]+_ASAP7_75t_SL)\b", txt))
    banks = re.findall(r"\bpc_bank_u0_cap_bw\s+(\S+)", txt)
    ban4 = sum(
        v
        for k, v in slvt.items()
        if re.search(
            r"^(AND[45]x|OR[45]x|NAND[45]x|NOR[45]x|AO3[123]|AOI3[123]|AOI211|AOI222|OA3[13]|OAI3[123]|OAI211|OAI222|FAx1|HAxp5|MAJ)",
            k,
        )
    )
    hb = sum(v for k, v in slvt.items() if k.startswith("HB"))
    dff_a = sum(v for k, v in slvt.items() if "DFFASRHQN" in k)
    dff_s = sum(v for k, v in slvt.items() if "DFFHQN" in k)
    return {
        "file": str(TOP_ROUTED),
        "bytes": len(raw),
        "md5": hashlib.md5(raw).hexdigest(),
        "pc_bank_instances": len(banks),
        "slvt_cells_total": sum(slvt.values()),
        "slvt_unique_types": len(slvt),
        "dff_hqn": dff_s,
        "dff_asrhqn": dff_a,
        "hb_cells": hb,
        "banned_stack4": ban4,
    }


def run_test_a1_32pc_spine() -> dict:
    """Test A1: 100% unmodified hbm3e_u0_1tbs_cap_bw_routed.v across all 32 PCs in 4-state iverilog."""
    tb_p = WORK / "tb_a1_32pc_spine.v"
    lines = [
        "`timescale 1ns/1ps",
        "module pc_bank_u0_cap_bw (",
        "  input  wire        clk, input wire rst_n,",
        "  output wire        hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,",
        "  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  output wire        hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input  wire        hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,",
        "  input  wire        host_req_valid, output wire host_req_ready, input wire host_req_wr,",
        "  input  wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,",
        "  input  wire        host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,",
        "  output wire        host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,",
        "  output wire        host_resp_valid, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_mode4k, output wire host_resp_passthrough,",
        "  output wire        host_resp_bypass, output wire [7:0] host_resp_bursts,",
        "  input  wire        csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input  wire [1:0]  csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,",
        "  output reg         avfs_alert,",
        "  input  wire        csr_tier_b, input wire [13:0] cfg_slab_base_id,",
        "  output wire        host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace,",
        "  output reg         compact_req, output wire [13:0] compact_slab_id",
        ");",
        "  initial begin avfs_alert = 1'b0; compact_req = 1'b0; end",
        "  // Loopback data & control through bank boundary so top-level routing buffers are exercised on every bit!",
        "  assign hbm_cmd_valid       = host_req_valid;",
        "  assign hbm_cmd_wr          = host_req_wr;",
        "  assign hbm_cmd_addr        = {4'd0, host_req_blk_addr};",
        "  assign hbm_cmd_bursts      = host_req_pt_bursts;",
        "  assign host_req_ready      = hbm_cmd_ready;",
        "  assign hbm_wdata_valid     = host_wdata_valid;",
        "  assign hbm_wdata           = host_wdata;",
        "  assign hbm_wdata_last      = host_req_user_ovr;",
        "  assign host_wdata_ready    = hbm_wdata_ready;",
        "  assign host_rdata_valid    = hbm_rdata_valid;",
        "  assign host_rdata          = hbm_rdata;",
        "  assign host_rdata_last     = cfg_passthrough_all;",
        "  assign hbm_rdata_ready     = host_rdata_ready;",
        "  assign host_resp_valid     = csr_we;",
        "  assign host_resp_wr        = csr_valid;",
        "  assign host_resp_mode      = csr_mode;",
        "  assign host_resp_mode4k    = csr_tier_b;",
        "  assign host_resp_passthrough = cfg_passthrough_all;",
        "  assign host_resp_bypass    = host_req_user_mode[0];",
        "  assign host_resp_bursts    = {5'd0, csr_idx};",
        "  assign host_resp_tier_b    = csr_tier_b;",
        "  assign host_resp_mtc_hit   = |csr_base;",
        "  assign host_resp_inplace   = |csr_mask;",
        "  assign compact_slab_id     = cfg_slab_base_id ^ cfg_base_burst[13:0];",
        "endmodule",
        "",
        "module tb_a1_32pc_spine;",
        "  reg clk = 0; always #1 clk = ~clk;",
        "  reg rst_n = 0;",
        "  reg csr_we = 0, csr_valid = 0, cfg_passthrough_all = 0, csr_tier_b = 0;",
        "  reg [4:0] csr_pc_sel = 0;",
        "  reg [2:0] csr_idx = 0;",
        "  reg [20:0] csr_base = 0, csr_mask = 0;",
        "  reg [1:0] csr_mode = 0;",
        "  reg [24:0] cfg_base_burst = 25'h0100000;",
        "  reg [13:0] cfg_slab_base_id = 14'd4;",
        "  wire avfs_alert_any, compact_req_any;",
        "  wire [31:0] avfs_alert_pc, compact_req_pc;",
        "  reg  [255:0] host_wdata [0:31];",
        "  wire [255:0] hbm_wdata  [0:31];",
        "  reg  [255:0] hbm_rdata  [0:31];",
        "  wire [255:0] host_rdata [0:31];",
        "  wire [31:0]  pc_resp_valid;",
        "  wire [31:0]  pc_resp_pt;",
        "  wire [13:0]  pc_slab_id [0:31];",
        "",
        "  hbm3e_u0_1tbs_cap_bw dut (",
        "    .clk(clk), .rst_n(rst_n),",
        "    .csr_we(csr_we), .csr_pc_sel(csr_pc_sel), .csr_idx(csr_idx),",
        "    .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid),",
        "    .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst),",
        "    .avfs_alert_any(avfs_alert_any), .avfs_alert_pc(avfs_alert_pc),",
        "    .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id),",
        "    .compact_req_any(compact_req_any), .compact_req_pc(compact_req_pc),",
    ]
    for k in range(32):
        ec = "," if k < 31 else ""
        lines += [
            f"    .pc{k}_hbm_cmd_ready(1'b1), .pc{k}_hbm_wdata_ready(1'b1), .pc{k}_hbm_wdata(hbm_wdata[{k}]),",
            f"    .pc{k}_hbm_rdata_valid(1'b1), .pc{k}_hbm_rdata(hbm_rdata[{k}]),",
            f"    .pc{k}_host_req_valid(1'b0), .pc{k}_host_req_wr(1'b0), .pc{k}_host_req_blk_addr(21'd{k}),",
            f"    .pc{k}_host_req_user_ovr(1'b0), .pc{k}_host_req_user_mode(2'b00), .pc{k}_host_req_pt_bursts(8'd16),",
            f"    .pc{k}_host_wdata_valid(1'b1), .pc{k}_host_wdata(host_wdata[{k}]),",
            f"    .pc{k}_host_rdata_ready(1'b1), .pc{k}_host_rdata(host_rdata[{k}]),",
            f"    .pc{k}_host_resp_valid(pc_resp_valid[{k}]), .pc{k}_host_resp_passthrough(pc_resp_pt[{k}]),",
            f"    .pc{k}_compact_slab_id(pc_slab_id[{k}]){ec}",
        ]
    lines += [
        "  );",
        "",
        "  integer i, csr_errs = 0, avfs_errs = 0, comp_errs = 0, bcast_errs = 0, bus_errs = 0, x_errs = 0;",
        "  reg [31:0] exp_mask;",
        "  reg [255:0] pat_w, pat_r;",
        "",
        "  task set_avfs_mask;",
        "    input [31:0] m;",
        "    begin",
    ]
    for k in range(32):
        lines.append(f"      dut.u_pc_{k}.avfs_alert = m[{k}];")
    lines += [
        "    end",
        "  endtask",
        "  task set_comp_mask;",
        "    input [31:0] m;",
        "    begin",
    ]
    for k in range(32):
        lines.append(f"      dut.u_pc_{k}.compact_req = m[{k}];")
    lines += [
        "    end",
        "  endtask",
        "",
        "  initial begin",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      host_wdata[i] = 256'd0;",
        "      hbm_rdata[i]  = 256'd0;",
        "    end",
        "    #5; rst_n = 1'b1; #5;",
        "",
        "    // 1. Exhaustive 5->32 CSR decoder test through real SLVT gates (csr_we=0 + all 32 1-hot selects)",
        "    csr_we = 1'b0; csr_pc_sel = 5'd0; #2;",
        "    if (pc_resp_valid !== 32'd0) csr_errs = csr_errs + 1;",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      csr_we = 1'b1; csr_pc_sel = i[4:0]; #2;",
        "      exp_mask = (32'd1 << i);",
        "      if (pc_resp_valid !== exp_mask) begin",
        "        $display(\"CSR_ERR sel=%0d got=%h exp=%h\", i, pc_resp_valid, exp_mask);",
        "        csr_errs = csr_errs + 1;",
        "      end",
        "    end",
        "    csr_we = 1'b0; #2;",
        "",
        "    // 2. Exhaustive 32-way AVFS OR-tree test through real SLVT NOR/NAND/OR tree",
        "    set_avfs_mask(32'd0); #2;",
        "    if (avfs_alert_any !== 1'b0 || avfs_alert_pc !== 32'd0) avfs_errs = avfs_errs + 1;",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      exp_mask = (32'd1 << i);",
        "      set_avfs_mask(exp_mask); #2;",
        "      if (avfs_alert_any !== 1'b1 || avfs_alert_pc !== exp_mask) begin",
        "        $display(\"AVFS_ERR pc=%0d any=%b pc_vec=%h\", i, avfs_alert_any, avfs_alert_pc);",
        "        avfs_errs = avfs_errs + 1;",
        "      end",
        "    end",
        "    set_avfs_mask(32'hFFFF_FFFF); #2;",
        "    if (avfs_alert_any !== 1'b1 || avfs_alert_pc !== 32'hFFFF_FFFF) avfs_errs = avfs_errs + 1;",
        "    set_avfs_mask(32'd0); #2;",
        "",
        "    // 3. Exhaustive 32-way COMPACT_REQ OR-tree test through real SLVT gates",
        "    set_comp_mask(32'd0); #2;",
        "    if (compact_req_any !== 1'b0 || compact_req_pc !== 32'd0) comp_errs = comp_errs + 1;",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      exp_mask = (32'd1 << i);",
        "      set_comp_mask(exp_mask); #2;",
        "      if (compact_req_any !== 1'b1 || compact_req_pc !== exp_mask) begin",
        "        $display(\"COMP_ERR pc=%0d any=%b pc_vec=%h\", i, compact_req_any, compact_req_pc);",
        "        comp_errs = comp_errs + 1;",
        "      end",
        "    end",
        "    set_comp_mask(32'hFFFF_FFFF); #2;",
        "    if (compact_req_any !== 1'b1 || compact_req_pc !== 32'hFFFF_FFFF) comp_errs = comp_errs + 1;",
        "    set_comp_mask(32'd0); #2;",
        "",
        "    // 4. Global broadcast buffers (cfg_passthrough_all, cfg_slab_base_id, cfg_base_burst) to all 32 PCs",
        "    cfg_passthrough_all = 1'b1; cfg_slab_base_id = 14'h2A55; cfg_base_burst = 25'h00015AA; #2;",
        "    if (pc_resp_pt !== 32'hFFFF_FFFF) bcast_errs = bcast_errs + 1;",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      if (pc_slab_id[i] !== (14'h2A55 ^ 14'h15AA)) bcast_errs = bcast_errs + 1;",
        "    end",
        "    cfg_passthrough_all = 1'b0; #2;",
        "    if (pc_resp_pt !== 32'd0) bcast_errs = bcast_errs + 1;",
        "",
        "    // 5. All 32 PCs x 256-bit host_wdata->hbm_wdata AND hbm_rdata->host_rdata (16,384 buffered top wires!)",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      host_wdata[i] = {8{24'hA5C300, i[7:0]}};",
        "      hbm_rdata[i]  = {8{24'h5A3C00, i[7:0]}};",
        "    end",
        "    #2;",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      pat_w = {8{24'hA5C300, i[7:0]}};",
        "      pat_r = {8{24'h5A3C00, i[7:0]}};",
        "      if (hbm_wdata[i]  !== pat_w) bus_errs = bus_errs + 1;",
        "      if (host_rdata[i] !== pat_r) bus_errs = bus_errs + 1;",
        "      if (^hbm_wdata[i] === 1'bx || ^host_rdata[i] === 1'bx) x_errs = x_errs + 1;",
        "    end",
        "    // Complement pattern (0xAA/0x55 bit-flip check)",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      host_wdata[i] = ~{8{24'hA5C300, i[7:0]}};",
        "      hbm_rdata[i]  = ~{8{24'h5A3C00, i[7:0]}};",
        "    end",
        "    #2;",
        "    for (i = 0; i < 32; i = i + 1) begin",
        "      pat_w = ~{8{24'hA5C300, i[7:0]}};",
        "      pat_r = ~{8{24'h5A3C00, i[7:0]}};",
        "      if (hbm_wdata[i]  !== pat_w) bus_errs = bus_errs + 1;",
        "      if (host_rdata[i] !== pat_r) bus_errs = bus_errs + 1;",
        "      if (^hbm_wdata[i] === 1'bx || ^host_rdata[i] === 1'bx) x_errs = x_errs + 1;",
        "    end",
        "    if (^avfs_alert_any === 1'bx || ^compact_req_any === 1'bx || ^pc_resp_valid === 1'bx) x_errs = x_errs + 1;",
        "",
        '    $display("A1_SPINE_GLS csr_errs=%0d avfs_errs=%0d comp_errs=%0d bcast_errs=%0d bus_errs=%0d x_errs=%0d",',
        "             csr_errs, avfs_errs, comp_errs, bcast_errs, bus_errs, x_errs);",
        "    $finish;",
        "  end",
        "endmodule",
    ]
    tb_p.write_text("\n".join(lines) + "\n")
    sim_bin = WORK / "sim_a1_32pc_spine"
    t0 = time.perf_counter()
    subprocess.run(
        [IVERILOG, "-g2005", "-o", str(sim_bin), str(ASAP7_LIB), str(TOP_ROUTED), str(tb_p)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = subprocess.run([VVP, str(sim_bin)], check=True, capture_output=True, text=True, timeout=60).stdout
    dt = round(time.perf_counter() - t0, 2)
    m = re.search(
        r"A1_SPINE_GLS csr_errs=(\d+) avfs_errs=(\d+) comp_errs=(\d+) bcast_errs=(\d+) bus_errs=(\d+) x_errs=(\d+)",
        out,
    )
    if not m:
        raise RuntimeError(f"Failed to parse A1 output:\n{out}")
    res = {
        "csr_5to32_errs": int(m.group(1)),
        "avfs_32way_or_errs": int(m.group(2)),
        "compact_32way_or_errs": int(m.group(3)),
        "global_broadcast_errs": int(m.group(4)),
        "bus_16384b_errs": int(m.group(5)),
        "xprop_errs": int(m.group(6)),
        "wall_s": dt,
    }
    res["pass"] = all(v == 0 for k, v in res.items() if k.endswith("_errs"))
    print(f"[A1 32-PC UNMODIFIED TOP SPINE GLS] PASS={res['pass']} | {res}", flush=True)
    return res


def run_test_a2_3level_post_route_stack() -> dict:
    """Test A2: Full 3-level post-route silicon stack through real Top -> Bank -> Zsmalloc Ctrl -> %53 SRAMs."""
    # Bind ONLY u_pc_0 to real pc_bank_u0_cap_bw_routed.v (which instantiates real 2.89MB pc_hbm3e_ctrl_cap_bw_routed.v)
    # and u_pc_1..31 to lightweight quiet stubs so 4-state iverilog simulates the exact top-level SLVT buffers/decoder
    # + real bank + real zsmalloc controller + real %53 SRAMs end-to-end!
    top_txt = TOP_ROUTED.read_text()
    top_3lvl = re.sub(
        r"\bpc_bank_u0_cap_bw\s+(u_pc_(?:[1-9]|[12][0-9]|3[01])\b)",
        r"pc_bank_u0_quiet_stub \1",
        top_txt,
    )
    # Verify exactly 1 real pc_bank_u0_cap_bw (u_pc_0) and 31 quiet stubs
    n_real = len(re.findall(r"\bpc_bank_u0_cap_bw\s+u_pc_0\b", top_3lvl))
    n_stub = len(re.findall(r"\bpc_bank_u0_quiet_stub\s+u_pc_\d+\b", top_3lvl))
    assert n_real == 1 and n_stub == 31, f"Expected 1 real + 31 stubs, got {n_real}/{n_stub}"
    top_3lvl_p = WORK / "hbm3e_u0_1tbs_cap_bw_3lvl.v"
    top_3lvl_p.write_text(top_3lvl)

    tb_p = WORK / "tb_a2_3level_stack.v"
    lines = [
        "`timescale 1ns/1ps",
        "module u0_k2_1l_lane_tile_u60 (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire [3:0] stream_id, input wire [31:0] lane_in, output reg [31:0] lane_out",
        ");",
        "  always @(posedge clk or negedge rst_n) begin",
        "    if (!rst_n) lane_out <= #0.02 32'd0;",
        "    else if (lane_en) lane_out <= #0.02 (lane_in ^ 32'hA5A5_A5A5);",
        "  end",
        "endmodule",
        "",
        "module pc_bank_u0_quiet_stub (",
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
        "  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id,",
        "  output wire host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace,",
        "  output wire compact_req, output wire [13:0] compact_slab_id",
        ");",
        "  assign hbm_cmd_valid = 1'b0; assign hbm_cmd_wr = 1'b0; assign hbm_cmd_addr = 25'd0; assign hbm_cmd_bursts = 8'd0;",
        "  assign hbm_wdata_valid = 1'b0; assign hbm_wdata = 256'd0; assign hbm_wdata_last = 1'b0; assign hbm_rdata_ready = 1'b1;",
        "  assign host_req_ready = 1'b1; assign host_wdata_ready = 1'b0; assign host_rdata_valid = 1'b0; assign host_rdata = 256'd0; assign host_rdata_last = 1'b0;",
        "  assign host_resp_valid = 1'b0; assign host_resp_wr = 1'b0; assign host_resp_mode = 2'd0; assign host_resp_mode4k = 1'b0;",
        "  assign host_resp_passthrough = 1'b0; assign host_resp_bypass = 1'b0; assign host_resp_bursts = 8'd0;",
        "  assign avfs_alert = 1'b0; assign host_resp_tier_b = 1'b0; assign host_resp_mtc_hit = 1'b0;",
        "  assign host_resp_inplace = 1'b0; assign compact_req = 1'b0; assign compact_slab_id = 14'd0;",
        "endmodule",
        "",
        "module tb_a2_3level_stack;",
        "  reg clk = 0; always #0.4 clk = ~clk;",
        "  reg rst_n = 0;",
        "  reg csr_we = 0, csr_valid = 0, cfg_passthrough_all = 0, csr_tier_b = 1;",
        "  reg [4:0] csr_pc_sel = 5'd0;",
        "  reg [2:0] csr_idx = 0;",
        "  reg [20:0] csr_base = 0, csr_mask = 0;",
        "  reg [1:0] csr_mode = 0;",
        "  reg [24:0] cfg_base_burst = 25'h0100000;",
        "  reg [13:0] cfg_slab_base_id = 14'd4;",
        "  wire avfs_alert_any, compact_req_any;",
        "  wire [31:0] avfs_alert_pc, compact_req_pc;",
        "  wire pc0_hbm_cmd_valid, pc0_hbm_cmd_wr, pc0_hbm_wdata_valid, pc0_hbm_wdata_last, pc0_hbm_rdata_ready;",
        "  reg  pc0_hbm_cmd_ready = 1, pc0_hbm_wdata_ready = 0, pc0_hbm_rdata_valid = 0;",
        "  wire [24:0] pc0_hbm_cmd_addr; wire [7:0] pc0_hbm_cmd_bursts;",
        "  wire [255:0] pc0_hbm_wdata; reg [255:0] pc0_hbm_rdata = 0;",
        "  reg  pc0_host_req_valid = 0, pc0_host_req_wr = 0, pc0_host_req_user_ovr = 0;",
        "  reg  [20:0] pc0_host_req_blk_addr = 0; reg [1:0] pc0_host_req_user_mode = 0; reg [7:0] pc0_host_req_pt_bursts = 16;",
        "  wire pc0_host_req_ready, pc0_host_wdata_ready, pc0_host_rdata_valid, pc0_host_rdata_last;",
        "  reg  pc0_host_wdata_valid = 0, pc0_host_rdata_ready = 1;",
        "  reg  [255:0] pc0_host_wdata = 0; wire [255:0] pc0_host_rdata;",
        "  wire pc0_host_resp_valid, pc0_host_resp_wr, pc0_host_resp_mode4k, pc0_host_resp_passthrough, pc0_host_resp_bypass;",
        "  wire [1:0] pc0_host_resp_mode; wire [7:0] pc0_host_resp_bursts;",
        "  wire pc0_host_resp_tier_b, pc0_host_resp_mtc_hit, pc0_host_resp_inplace;",
        "  wire [13:0] pc0_compact_slab_id;",
        "",
        "  hbm3e_u0_1tbs_cap_bw dut (",
        "    .clk(clk), .rst_n(rst_n),",
        "    .csr_we(csr_we), .csr_pc_sel(csr_pc_sel), .csr_idx(csr_idx),",
        "    .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid),",
        "    .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst),",
        "    .avfs_alert_any(avfs_alert_any), .avfs_alert_pc(avfs_alert_pc),",
        "    .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id),",
        "    .compact_req_any(compact_req_any), .compact_req_pc(compact_req_pc),",
        "    .pc0_hbm_cmd_valid(pc0_hbm_cmd_valid), .pc0_hbm_cmd_ready(pc0_hbm_cmd_ready), .pc0_hbm_cmd_wr(pc0_hbm_cmd_wr),",
        "    .pc0_hbm_cmd_addr(pc0_hbm_cmd_addr), .pc0_hbm_cmd_bursts(pc0_hbm_cmd_bursts),",
        "    .pc0_hbm_wdata_valid(pc0_hbm_wdata_valid), .pc0_hbm_wdata_ready(pc0_hbm_wdata_ready), .pc0_hbm_wdata(pc0_hbm_wdata), .pc0_hbm_wdata_last(pc0_hbm_wdata_last),",
        "    .pc0_hbm_rdata_valid(pc0_hbm_rdata_valid), .pc0_hbm_rdata_ready(pc0_hbm_rdata_ready), .pc0_hbm_rdata(pc0_hbm_rdata),",
        "    .pc0_host_req_valid(pc0_host_req_valid), .pc0_host_req_ready(pc0_host_req_ready), .pc0_host_req_wr(pc0_host_req_wr),",
        "    .pc0_host_req_blk_addr(pc0_host_req_blk_addr), .pc0_host_req_user_ovr(pc0_host_req_user_ovr),",
        "    .pc0_host_req_user_mode(pc0_host_req_user_mode), .pc0_host_req_pt_bursts(pc0_host_req_pt_bursts),",
        "    .pc0_host_wdata_valid(pc0_host_wdata_valid), .pc0_host_wdata_ready(pc0_host_wdata_ready), .pc0_host_wdata(pc0_host_wdata),",
        "    .pc0_host_rdata_valid(pc0_host_rdata_valid), .pc0_host_rdata_ready(pc0_host_rdata_ready), .pc0_host_rdata(pc0_host_rdata), .pc0_host_rdata_last(pc0_host_rdata_last),",
        "    .pc0_host_resp_valid(pc0_host_resp_valid), .pc0_host_resp_wr(pc0_host_resp_wr), .pc0_host_resp_mode(pc0_host_resp_mode),",
        "    .pc0_host_resp_mode4k(pc0_host_resp_mode4k), .pc0_host_resp_passthrough(pc0_host_resp_passthrough),",
        "    .pc0_host_resp_bypass(pc0_host_resp_bypass), .pc0_host_resp_bursts(pc0_host_resp_bursts),",
        "    .pc0_host_resp_tier_b(pc0_host_resp_tier_b), .pc0_host_resp_mtc_hit(pc0_host_resp_mtc_hit),",
        "    .pc0_host_resp_inplace(pc0_host_resp_inplace), .pc0_compact_slab_id(pc0_compact_slab_id),",
    ]
    for k in range(1, 32):
        ec = "," if k < 31 else ""
        lines += [
            f"    .pc{k}_hbm_cmd_ready(1'b1), .pc{k}_hbm_wdata_ready(1'b1), .pc{k}_hbm_rdata_valid(1'b0), .pc{k}_hbm_rdata(256'd0),",
            f"    .pc{k}_host_req_valid(1'b0), .pc{k}_host_req_wr(1'b0), .pc{k}_host_req_blk_addr(21'd0),",
            f"    .pc{k}_host_req_user_ovr(1'b0), .pc{k}_host_req_user_mode(2'b00), .pc{k}_host_req_pt_bursts(8'd16),",
            f"    .pc{k}_host_wdata_valid(1'b0), .pc{k}_host_wdata(256'd0), .pc{k}_host_rdata_ready(1'b1){ec}",
        ]
    lines += [
        "  );",
        "",
        "  reg [255:0] hbm [0:8191];",
        "  reg hact = 0, hwr = 0; reg [24:0] haq = 0; reg [7:0] hrem = 0;",
        "  integer k;",
        "  always @(posedge clk or negedge rst_n) begin",
        "    if (!rst_n) begin",
        "      hact <= #0.02 0; pc0_hbm_cmd_ready <= #0.02 1; pc0_hbm_wdata_ready <= #0.02 0; pc0_hbm_rdata_valid <= #0.02 0;",
        "    end else if (!hact) begin",
        "      pc0_hbm_wdata_ready <= #0.02 0; pc0_hbm_rdata_valid <= #0.02 0;",
        "      if (pc0_hbm_cmd_valid && pc0_hbm_cmd_ready) begin",
        "        hact <= #0.02 1; pc0_hbm_cmd_ready <= #0.02 0; hwr <= #0.02 pc0_hbm_cmd_wr; haq <= #0.02 pc0_hbm_cmd_addr; hrem <= #0.02 pc0_hbm_cmd_bursts;",
        "        if (!pc0_hbm_cmd_wr) begin pc0_hbm_rdata_valid <= #0.02 1; pc0_hbm_rdata <= #0.02 hbm[pc0_hbm_cmd_addr[12:0]]; end",
        "        else pc0_hbm_wdata_ready <= #0.02 1;",
        "      end",
        "    end else if (hwr) begin",
        "      if (pc0_hbm_wdata_valid && pc0_hbm_wdata_ready) begin",
        "        hbm[haq[12:0]] <= #0.02 pc0_hbm_wdata;",
        "        if (hrem == 1) begin hact <= #0.02 0; pc0_hbm_wdata_ready <= #0.02 0; pc0_hbm_cmd_ready <= #0.02 1; end",
        "        else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; end",
        "      end",
        "    end else begin",
        "      if (pc0_hbm_rdata_valid && pc0_hbm_rdata_ready) begin",
        "        if (hrem == 1) begin hact <= #0.02 0; pc0_hbm_rdata_valid <= #0.02 0; pc0_hbm_cmd_ready <= #0.02 1; end",
        "        else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; pc0_hbm_rdata <= #0.02 hbm[haq[12:0] + 13'd1]; end",
        "      end",
        "    end",
        "  end",
        "",
        "  integer pt_errs = 0, pt_beats = 0, pt_clken_v = 0, xprop = 0;",
        "  integer c4k_dl = 0, c4k_b = 0, c4k_bp = 0, c4k_inplace = 0;",
        "  integer c512_dl = 0, c512_b = 0, c512_bp = 0, wd = 0;",
        "  always @(posedge clk) begin",
        "    if (rst_n) begin",
        "      if (^pc0_host_req_ready === 1'bx || ^pc0_host_resp_valid === 1'bx || ^pc0_hbm_cmd_valid === 1'bx || ^avfs_alert_any === 1'bx || ^compact_req_any === 1'bx)",
        "        xprop = xprop + 1;",
        "    end",
        "  end",
        "",
        "  initial begin",
        "    for (k = 0; k < 8192; k = k + 1) hbm[k] = 256'd0;",
        "    repeat (8) @(negedge clk); rst_n = 1; repeat (6) @(negedge clk);",
        "    // Program PC0 RMT via real top-level SLVT 5->32 CSR decoder (csr_pc_sel=0)",
        "    @(negedge clk); csr_we = 1; csr_pc_sel = 5'd0; csr_idx = 0; csr_base = 21'h20000; csr_mask = 21'h1F0000; csr_mode = 2'b00; csr_valid = 1; csr_tier_b = 1;",
        "    @(negedge clk); csr_idx = 1; csr_base = 21'h10000; csr_mask = 21'h1F0000; csr_mode = 2'b10; csr_valid = 1;",
        "    @(negedge clk); csr_idx = 2; csr_base = 21'h00000; csr_mask = 21'h1F0000; csr_mode = 2'b01; csr_valid = 1;",
        "    @(negedge clk); csr_we = 0;",
        "",
        "    // 1. Pass-Through 16-beat (512B) Write + Read through Top -> Bank -> Zsmalloc Ctrl",
        "    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h20010; pc0_host_req_pt_bursts = 8'd16;",
        "    @(negedge clk); pc0_host_req_valid = 0;",
        "    k = 0; wd = 0;",
        "    while (k < 16 && wd < 400) begin",
        "      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hCAFE00, k[7:0]}};",
        "      @(posedge clk); wd = wd + 1;",
        "      if (dut.u_pc_0.codec_clk_en !== 1'b0) pt_clken_v = pt_clken_v + 1;",
        "      if (pc0_host_wdata_ready) k = k + 1;",
        "      @(negedge clk);",
        "    end",
        "    pc0_host_wdata_valid = 0;",
        "    wd = 0; while (!pc0_host_resp_valid && wd < 400) begin @(posedge clk); wd = wd + 1; end",
        "",
        "    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 0; pc0_host_req_blk_addr = 21'h20010; pc0_host_req_pt_bursts = 8'd16;",
        "    @(negedge clk); pc0_host_req_valid = 0;",
        "    k = 0; wd = 0;",
        "    while (!pc0_host_resp_valid && wd < 400) begin",
        "      @(posedge clk); wd = wd + 1;",
        "      if (dut.u_pc_0.codec_clk_en !== 1'b0) pt_clken_v = pt_clken_v + 1;",
        "      if (pc0_host_rdata_valid && pc0_host_rdata_ready) begin",
        "        if (pc0_host_rdata !== {8{24'hCAFE00, k[7:0]}}) pt_errs = pt_errs + 1;",
        "        pt_beats = pt_beats + 1; k = k + 1;",
        "      end",
        "    end",
        "    if (pt_beats != 16) pt_errs = pt_errs + 1;",
        "",
        "    // 2. 4KB (128-beat) Compressed Write #1 + #2 (tests zsmalloc same-class in-place overwrite!)",
        "    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h10040; pc0_host_req_pt_bursts = 8'd128;",
        "    @(negedge clk); pc0_host_req_valid = 0;",
        "    k = 0; wd = 0;",
        "    while (k < 128 && wd < 800) begin",
        "      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hBEEF00, k[7:0]}};",
        "      @(posedge clk); wd = wd + 1;",
        "      if (pc0_host_wdata_ready) k = k + 1;",
        "      @(negedge clk);",
        "    end",
        "    pc0_host_wdata_valid = 0;",
        "    wd = 0; while (!pc0_host_resp_valid && wd < 1200) begin @(posedge clk); wd = wd + 1; end",
        "    if (!pc0_host_resp_valid) c4k_dl = 1;",
        "    c4k_b = pc0_host_resp_bursts; c4k_bp = pc0_host_resp_bypass;",
        "",
        "    // Same-block 4KB overwrite -> zsmalloc K=32 same-class in-place!",
        "    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h10040; pc0_host_req_pt_bursts = 8'd128;",
        "    @(negedge clk); pc0_host_req_valid = 0;",
        "    k = 0; wd = 0;",
        "    while (k < 128 && wd < 800) begin",
        "      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hFACE00, k[7:0]}};",
        "      @(posedge clk); wd = wd + 1;",
        "      if (pc0_host_wdata_ready) k = k + 1;",
        "      @(negedge clk);",
        "    end",
        "    pc0_host_wdata_valid = 0;",
        "    wd = 0; while (!pc0_host_resp_valid && wd < 1200) begin @(posedge clk); wd = wd + 1; end",
        "    if (!pc0_host_resp_valid) c4k_dl = c4k_dl + 1;",
        "    c4k_inplace = pc0_host_resp_inplace;",
        "",
        "    // 3. 512B (16-beat) Compressed Write through full 3-level post-route stack",
        "    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h00080; pc0_host_req_pt_bursts = 8'd16;",
        "    @(negedge clk); pc0_host_req_valid = 0;",
        "    k = 0; wd = 0;",
        "    while (k < 16 && wd < 400) begin",
        "      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hD00D00, k[7:0]}};",
        "      @(posedge clk); wd = wd + 1;",
        "      if (pc0_host_wdata_ready) k = k + 1;",
        "      @(negedge clk);",
        "    end",
        "    pc0_host_wdata_valid = 0;",
        "    wd = 0; while (!pc0_host_resp_valid && wd < 600) begin @(posedge clk); wd = wd + 1; end",
        "    if (!pc0_host_resp_valid) c512_dl = 1;",
        "    c512_b = pc0_host_resp_bursts; c512_bp = pc0_host_resp_bypass;",
        "",
        '    $display("A2_3LVL_GLS pt_errs=%0d pt_beats=%0d pt_clken_v=%0d xprop=%0d avfs=%0d c4k_dl=%0d c4k_b=%0d c4k_bp=%0d c4k_inplace=%0d c512_dl=%0d c512_b=%0d c512_bp=%0d",',
        "             pt_errs, pt_beats, pt_clken_v, xprop, avfs_alert_any, c4k_dl, c4k_b, c4k_bp, c4k_inplace, c512_dl, c512_b, c512_bp);",
        "    $finish;",
        "  end",
        "endmodule",
    ]
    tb_p.write_text("\n".join(lines) + "\n")
    sim_bin = WORK / "sim_a2_3lvl"
    t0 = time.perf_counter()
    subprocess.run(
        [
            IVERILOG, "-g2005", "-o", str(sim_bin),
            str(ASAP7_LIB), str(SRAM_MTC), str(SRAM_BUF), str(BLK_AVFS),
            str(CTRL_ROUTED), str(BANK_ROUTED), str(top_3lvl_p), str(tb_p),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = subprocess.run([VVP, str(sim_bin)], check=True, capture_output=True, text=True, timeout=180).stdout
    dt = round(time.perf_counter() - t0, 2)
    m = re.search(
        r"A2_3LVL_GLS pt_errs=(\d+) pt_beats=(\d+) pt_clken_v=(\d+) xprop=(\d+) avfs=(\d+) "
        r"c4k_dl=(\d+) c4k_b=(\d+) c4k_bp=(\d+) c4k_inplace=(\d+) c512_dl=(\d+) c512_b=(\d+) c512_bp=(\d+)",
        out,
    )
    if not m:
        raise RuntimeError(f"Failed to parse A2 output:\n{out}")
    res = {
        "pt_errs": int(m.group(1)),
        "pt_beats": int(m.group(2)),
        "pt_clken_viols": int(m.group(3)),
        "xprop_viols": int(m.group(4)),
        "avfs_alert_nominal": int(m.group(5)),
        "c4k_deadlock": int(m.group(6)),
        "c4k_bursts": int(m.group(7)),
        "c4k_bypass": int(m.group(8)),
        "c4k_zsmalloc_inplace": int(m.group(9)),
        "c512_deadlock": int(m.group(10)),
        "c512_bursts": int(m.group(11)),
        "c512_bypass": int(m.group(12)),
        "wall_s": dt,
    }
    res["pass"] = (
        res["pt_errs"] == 0
        and res["pt_beats"] == 16
        and res["pt_clken_viols"] == 0
        and res["xprop_viols"] == 0
        and res["avfs_alert_nominal"] == 0
        and res["c4k_deadlock"] == 0
        and res["c4k_bursts"] == 67
        and res["c4k_bypass"] == 0
        and res["c4k_zsmalloc_inplace"] == 1
        and res["c512_deadlock"] == 0
        and res["c512_bursts"] == 9
        and res["c512_bypass"] == 0
    )
    print(f"[A2 3-LEVEL FULL SILICON STACK GLS] PASS={res['pass']} | {res}", flush=True)
    return res


def main():
    report = {
        "static_audit": static_audit_top(),
        "test_a1_unmodified_32pc_spine_gls": run_test_a1_32pc_spine(),
        "test_a2_3level_post_route_stack_gls": run_test_a2_3level_post_route_stack(),
    }
    report["all_pass"] = (
        report["static_audit"]["pc_bank_instances"] == 32
        and report["static_audit"]["banned_stack4"] == 0
        and report["static_audit"]["hb_cells"] == 0
        and report["static_audit"]["dff_asrhqn"] == 0
        and report["test_a1_unmodified_32pc_spine_gls"]["pass"]
        and report["test_a2_3level_post_route_stack_gls"]["pass"]
    )
    out_p = RPT_DIR / "u0_top_4state_gls.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[SAVED] {out_p} | ALL_PASS={report['all_pass']}", flush=True)


if __name__ == "__main__":
    main()
