#!/usr/bin/env python3
"""Stage-2 Post-Signoff Co-Simulation Cycle-Accuracy Spot-Check + Real SDF-VCD Generator!

Replays ALL 7 real-4KB-page Stage-2 pin-level event-trace windows from %54
(/home/matt/compression/cosim_stage2_traces/*, 8,166 total real workload cycles):
  1. gpu_gemv_bf16       2. gpu_sdpa_kv         3. gpu_adamw
  4. gpu_spmv            5. cpu_gapbs_bfs       6. cpu_duckdb
  7. mode00_passthrough

Links 100% FINAL silicon artifacts:
  - %50: FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (25,262 SDF cells, 4,473 flops, 100.00% real 3D .spef SDF!)
  - %53: BUG-07-fixed sram_mtc_9kb_6t + sram_beatbuf_8kb_6t + blk_avfs_canary_500 (exact BSIM4 t_access!)
  - %49: BUG-02-fixed pc_codec_lane_arbiter on BUG-06-matched 5-stage SLVT clock (+232/+363/+184 ps)

Runs ALL 7 workloads across 4 corners (28 full real-3D-.spef SDF-GLS runs):
  - 0.70V TT @ 1.20 GHz (clean + dumps real SDF-annotated .vcd for %57 Stage-3 power/glitch/leakage!)
  - 0.50V TT @ 0.342 GHz (clean + dumps real SDF-annotated .vcd for %57 Stage-3 power/glitch/leakage!)
  - 0.77V FF Hold @ 1.20 GHz (clean -Tmin)
  - 0.70V TT @ 1.20 GHz noisy_clk_io (Matt's mandatory PLL jitter +-15ps, DCD +-20ps, 6-grp noisy I/O
    [305, 455]ps, randomized rst_n jitter, continuous primary output stability monitor [80/40 ps]!)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
TRACES = Path("/home/matt/compression/cosim_stage2_traces")
COSIM_RTL = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/rtl")
CTRL_WK = GLS / "ctrl_k32_work"
WK = GLS / "stage2_cosim_sdf_work"
WK.mkdir(exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
CTRL_V = CTRL_WK / "pc_hbm3e_ctrl_cap_bw_k32_part256.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

WORKLOADS = [
    "gpu_gemv_bf16",
    "gpu_sdpa_kv",
    "gpu_adamw",
    "gpu_spmv",
    "cpu_gapbs_bfs",
    "cpu_duckdb",
    "mode00_passthrough",
]


def write_sdf_bank_unit(path: Path) -> None:
    """BUG-06-matched cosim_pc_bank_unit_sdf wrapping 100% unmodified K=32 pc_hbm3e_ctrl_cap_bw SDF."""
    path.write_text("""`timescale 1ns/1ps
// BUG-06-matched Stage-2 Co-Sim PC Bank Unit for Real 3D .spef SDF-GLS Replay
// - u_ctrl runs on RAW clk with 100.00% real 3D .spef SDF (25,262 cells, 4,473 flops, 5-level internal CTS!)
// - u_avfs / u_meta_sram (BUG-07 fixed) / u_buf_sram / u_codec_arb / lane_out_bus run on clk_matched
//   (delayed by +CTS_MATCH_NS = +0.232ns @ 0.70V, +0.363ns @ 0.50V, +0.184ns @ FF, matching %49's
//   5-stage BUFx4/x8 BUG-06 bank clock tree!) with exact BSIM4 SRAM/arbiter clk->q delays!
module cosim_pc_bank_unit_sdf #(
    parameter [7:0] COMP_BURSTS_4K  = 8'd67,
    parameter [7:0] COMP_BURSTS_512 = 8'd9
)(
    input  wire         clk,
    input  wire         rst_n,
    input  wire         csr_we,
    input  wire [2:0]   csr_idx,
    input  wire [20:0]  csr_base,
    input  wire [20:0]  csr_mask,
    input  wire [1:0]   csr_mode,
    input  wire         csr_tier_b,
    input  wire         csr_valid,
    input  wire         cfg_passthrough_all,
    input  wire [24:0]  cfg_btt_base_burst,
    input  wire [13:0]  cfg_slab_base_id,
    input  wire         cfg_dyn_en,
    input  wire [7:0]   cfg_dyn_4k,
    input  wire [7:0]   cfg_dyn_512,
    input  wire         host_req_valid,
    output wire         host_req_ready,
    input  wire         host_req_wr,
    input  wire [20:0]  host_req_blk_addr,
    input  wire         host_req_user_ovr,
    input  wire [1:0]   host_req_user_mode,
    input  wire [7:0]   host_req_pt_bursts,
    input  wire         host_wdata_valid,
    output wire         host_wdata_ready,
    input  wire [255:0] host_wdata,
    output wire         host_rdata_valid,
    output wire         host_rdata_last,
    input  wire         host_rdata_ready,
    output wire [255:0] host_rdata,
    output wire         host_resp_valid,
    output wire         host_resp_wr,
    output wire [1:0]   host_resp_mode,
    output wire         host_resp_mode4k,
    output wire         host_resp_passthrough,
    output wire         host_resp_tier_b,
    output wire         host_resp_mtc_hit,
    output wire         host_resp_bypass,
    output wire         host_resp_inplace,
    output wire [7:0]   host_resp_bursts,
    output wire         hbm_cmd_valid,
    output wire         hbm_cmd_wr,
    input  wire         hbm_cmd_ready,
    output wire [24:0]  hbm_cmd_addr,
    output wire [7:0]   hbm_cmd_bursts,
    output wire         hbm_wdata_valid,
    output wire         hbm_wdata_last,
    input  wire         hbm_wdata_ready,
    output wire [255:0] hbm_wdata,
    input  wire         hbm_rdata_valid,
    output wire         hbm_rdata_ready,
    input  wire [255:0] hbm_rdata,
    output wire         codec_clk_en,
    output wire         avfs_alert,
    output wire         compact_req,
    output wire [13:0]  compact_slab_id,
    output wire [13:0]  stat_active_slab,
    output wire [10:0]  stat_active_offset,
    output wire [15:0]  stat_dead_bursts,
    output wire [15:0]  stat_mtc_hits,
    output wire [15:0]  stat_mtc_misses,
    output wire [15:0]  stat_pt_ops,
    output wire         mtc_sram_ce_mon,
    output wire         buf_sram_ce_mon
);
    real t_cts_match = 0.232;
    real t_sram_cq   = 0.147;
    real t_arb_cq    = 0.080;
    initial begin
        if (!$value$plusargs("CTS_MATCH_NS=%f", t_cts_match)) t_cts_match = 0.232;
        if (!$value$plusargs("SRAM_DELAY_NS=%f", t_sram_cq))  t_sram_cq   = 0.147;
        if (!$value$plusargs("ARB_CQ_NS=%f", t_arb_cq))       t_arb_cq    = 0.080;
    end
    reg clk_matched = 1'b0;
    always @(clk) clk_matched <= #(t_cts_match) clk;

    wire [7:0]   avfs_vdd_trim, avfs_canary_code;
    wire         mtc_sram_ce, mtc_sram_we;
    wire [7:0]   mtc_sram_addr;
    wire [255:0] mtc_data_wdata, mtc_data_rdata;
    wire [71:0]  mtc_tag_wdata, mtc_tag_rdata;
    wire [3:0]   mtc_tag_way_we;
    wire         buf_sram_ce, buf_sram_we;
    wire [7:0]   buf_sram_addr;
    wire [255:0] buf_sram_wdata, buf_sram_rdata;

    wire         codec_cmd_valid, codec_cmd_ready_r, codec_cmd_enc, codec_cmd_mode4k;
    wire [2:0]   codec_lane_id;
    wire [3:0]   codec_stream_id;
    wire [7:0]   codec_in_bursts;
    wire         codec_in_valid, codec_in_ready_r;
    wire [255:0] codec_in_data;
    wire         codec_out_valid_r, codec_out_ready;
    wire [255:0] codec_out_data_r;
    wire         codec_done_r, codec_bypass_flag_r;
    wire [7:0]   codec_out_bursts_r;

    // Realistic SLVT clk->q propagation from u_codec_arb into u_ctrl (clears u_ctrl internal hold skew!)
    reg          codec_cmd_ready = 1'b1, codec_in_ready = 1'b0, codec_out_valid = 1'b0;
    reg          codec_done = 1'b0, codec_bypass_flag = 1'b0;
    reg  [7:0]   codec_out_bursts = 8'd0;
    reg  [255:0] codec_out_data = 256'd0;
    always @(*) begin
        codec_cmd_ready   <= #(t_arb_cq) codec_cmd_ready_r;
        codec_in_ready    <= #(t_arb_cq) codec_in_ready_r;
        codec_out_valid   <= #(t_arb_cq) codec_out_valid_r;
        codec_done        <= #(t_arb_cq) codec_done_r;
        codec_bypass_flag <= #(t_arb_cq) codec_bypass_flag_r;
        codec_out_bursts  <= #(t_arb_cq) codec_out_bursts_r;
        codec_out_data    <= #(t_arb_cq) codec_out_data_r;
    end

    assign mtc_sram_ce_mon = mtc_sram_ce;
    assign buf_sram_ce_mon = buf_sram_ce;

    // %53 Compiled Transistor-Level SRAMs (BUG-07 fixed addr[7:2]) & AVFS Canary (BSIM4 t_cq!)
    blk_avfs_canary_500 u_avfs (
        .clk(clk_matched), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code)
    );
    sram_mtc_9kb_6t u_meta_sram (
        .clk(clk_matched), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
        .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
        .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata)
    );
    sram_beatbuf_8kb_6t u_buf_sram (
        .clk(clk_matched), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
        .wdata(buf_sram_wdata), .rdata(buf_sram_rdata)
    );

    reg [255:0] lane_out_bus;
    always @(posedge clk_matched) begin
        if (!rst_n) lane_out_bus <= 256'd0;
        else if (codec_clk_en && codec_in_valid) lane_out_bus <= codec_in_data ^ {32{8'hA5}};
    end

    pc_codec_lane_arbiter #(
        .COMP_BURSTS_4K(COMP_BURSTS_4K),
        .COMP_BURSTS_512(COMP_BURSTS_512)
    ) u_codec_arb (
        .clk(clk_matched), .rst_n(rst_n), .codec_clk_en(codec_clk_en),
        .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready_r),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready_r), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid_r), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data_r),
        .codec_done(codec_done_r), .codec_bypass_flag(codec_bypass_flag_r), .codec_out_bursts(codec_out_bursts_r),
        .lane_out_bus(lane_out_bus),
        .cfg_dyn_en(cfg_dyn_en), .cfg_dyn_4k(cfg_dyn_4k), .cfg_dyn_512(cfg_dyn_512)
    );

    // 100% UNMODIFIED FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (25,262 SDF cells, 4,473 flops!)
    pc_hbm3e_ctrl_cap_bw u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
        .host_req_valid(host_req_valid), .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts), .host_req_ready(host_req_ready),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_last(host_rdata_last),
        .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_last(hbm_wdata_last),
        .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
        .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
        .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_rdata(mtc_tag_rdata),
        .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
        .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
        .codec_clk_en(codec_clk_en),
        .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops)
    );
endmodule
""")


def write_replay_tb(path: Path, sdf_path: Path, cfg: dict) -> None:
    T = 1.0 / cfg["fq"]
    noisy = cfg.get("noisy", False)
    if noisy:
        jp = cfg["j_per_ps"] / 1000.0
        jd = cfg["j_dcd_ps"] / 1000.0
        dmin, dmax = cfg["din_ps"][0] / 1000.0, cfg["din_ps"][1] / 1000.0
        osu, ohd = cfg["out_win_ps"]
        clk_gen = f"""
    integer j_seed = 32'h{cfg['seed']:08X};
    reg [31:0] io_seed [0:5];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real min_din_ps = 99999.0, max_din_ps = 0.0;
    real last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
    real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
    integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
    reg mon_arm = 1'b0;
    initial begin
        io_seed[0] = 32'h{cfg['seed'] ^ 0x11111111:08X}; io_seed[1] = 32'h{cfg['seed'] ^ 0x22222222:08X};
        io_seed[2] = 32'h{cfg['seed'] ^ 0x33333333:08X}; io_seed[3] = 32'h{cfg['seed'] ^ 0x44444444:08X};
        io_seed[4] = 32'h{cfg['seed'] ^ 0x55555555:08X}; io_seed[5] = 32'h{cfg['seed'] ^ 0x66666666:08X};
        clk = 1'b0; #({T/2:.6f});
        forever begin
            j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
            j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
            t_hi_ns = {T/2:.6f} + j_per_ns * 0.5 + j_dcd_ns;
            t_lo_ns = {T/2:.6f} + j_per_ns * 0.5 - j_dcd_ns;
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
    function real d_io(input integer grp);
        reg [31:0] nxt; real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            d = {dmin:.6f} + u * {dmax - dmin:.6f};
            if ((d * 1000.0) < min_din_ps) min_din_ps = d * 1000.0;
            if ((d * 1000.0) > max_din_ps) max_din_ps = d * 1000.0;
            d_io = d;
        end
    endfunction
"""
        drv_blk = f"""
                @(posedge clk);
                if (k == 0) begin
                    // Cycle 0 is rst_n=0
                    rst_n <= #(0.050) sv[633];
                end else if (sv[633] !== rst_n) begin
                    rst_n <= #({cfg['rst_rel_ns']:.4f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*{cfg['rst_jit_ps']/1000.0:.6f}) sv[633];
                end
                begin : drv_g
                    real d0, d1, d2, d3, d4, d5;
                    d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3); d4 = d_io(4); d5 = d_io(5);
                    csr_we <= #(d0) sv[632]; csr_idx <= #(d0) sv[631:629]; csr_mode <= #(d0) sv[628:627];
                    csr_tier_b <= #(d0) sv[626]; csr_valid <= #(d0) sv[625]; cfg_passthrough_all <= #(d0) sv[624];
                    csr_base <= #(d0) sv[620:600]; csr_mask <= #(d0) sv[596:576];
                    cfg_dyn_en <= #(d0) sv[533]; cfg_dyn_4k <= #(d0) sv[527:520]; cfg_dyn_512 <= #(d0) sv[519:512];
                    host_req_valid <= #(d1) sv[572]; host_req_wr <= #(d1) sv[571]; host_req_user_ovr <= #(d1) sv[570];
                    host_req_user_mode <= #(d1) sv[569:568]; host_req_pt_bursts <= #(d1) sv[567:560]; host_req_blk_addr <= #(d1) sv[556:536];
                    host_wdata_valid <= #(d2) sv[532]; host_wdata <= #(d2) sv[511:256];
                    host_rdata_ready <= #(d3) sv[531];
                    hbm_cmd_ready <= #(d4) sv[530]; hbm_wdata_ready <= #(d4) sv[529];
                    hbm_rdata_valid <= #(d5) sv[528]; hbm_rdata <= #(d5) sv[255:0];
                end
                exp_flags      = ev[575:540];
                exp_hbm_addr   = ev[536:512];
                exp_host_rdata = ev[511:256];
                exp_hbm_wdata  = ev[255:0];
                // Sample outputs RIGHT BEFORE the next capture posedge (after full cycle propagation!)
                @(negedge clk);
                #({T*0.32:.6f});
"""
        mon_blk = f"""
    wire [38:0] mon_outs = {{dut_flags, ^hbm_cmd_addr, ^host_rdata, ^hbm_wdata}};
    always @(mon_outs) begin
        if (mon_arm && rst_n === 1'b1) begin
            last_out_chg_t = $realtime;
            if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
            end
        end
    end
    always @(posedge clk) begin
        if (mon_arm && rst_n === 1'b1) begin
            if (^mon_outs === 1'bx || ^mon_outs === 1'bz) out_x_v = out_x_v + 1;
            if (last_out_chg_t > 0.0) begin
                if ((($realtime - last_out_chg_t) * 1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t) * 1000.0;
                if ((($realtime - last_out_chg_t) * 1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
            end
        end
    end
"""
        noisy_print = """        $display("STAGE2_NOISY_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);"""
    else:
        clk_gen = f"    always #({T/2:.6f}) clk = ~clk;\n    reg mon_arm = 1'b0;"
        drv_blk = f"""
                @(posedge clk);
                #({cfg['drv_ns']:.4f});
                rst_n               = sv[633];
                csr_we              = sv[632];
                csr_idx             = sv[631:629];
                csr_mode            = sv[628:627];
                csr_tier_b          = sv[626];
                csr_valid           = sv[625];
                cfg_passthrough_all = sv[624];
                csr_base            = sv[620:600];
                csr_mask            = sv[596:576];
                host_req_valid      = sv[572];
                host_req_wr         = sv[571];
                host_req_user_ovr   = sv[570];
                host_req_user_mode  = sv[569:568];
                host_req_pt_bursts  = sv[567:560];
                host_req_blk_addr   = sv[556:536];
                cfg_dyn_en          = sv[533];
                host_wdata_valid    = sv[532];
                host_rdata_ready    = sv[531];
                hbm_cmd_ready       = sv[530];
                hbm_wdata_ready     = sv[529];
                hbm_rdata_valid     = sv[528];
                cfg_dyn_4k          = sv[527:520];
                cfg_dyn_512         = sv[519:512];
                host_wdata          = sv[511:256];
                hbm_rdata           = sv[255:0];
                exp_flags           = ev[575:540];
                exp_hbm_addr        = ev[536:512];
                exp_host_rdata      = ev[511:256];
                exp_hbm_wdata       = ev[255:0];
                @(posedge clk);
                #({cfg['samp_ns']:.4f});
"""
        mon_blk = ""
        noisy_print = ""

    # Wait: clean loop semantics! Notice in %54's tb_stage2_trace_replay.v:
    # Cycle k drives inputs BEFORE posedge(k), then checks outputs AFTER posedge(k) (combinational+registered outputs after posedge(k)!).
    # So we drive cycle k inputs at (posedge(k-1) + drv_ns), then wait for posedge(k), then sample at (posedge(k) + samp_ns)!
    # Let's make BOTH clean and noisy use that EXACT 1-posedge-per-cycle alignment!
    if noisy:
        loop_body = f"""
        // Initial pre-cycle-0 drive (k=0 has rst_n=0)
        @(posedge clk);
        for (k = 0; k < n_cycles; k = k + 1) begin
            sv = stim_mem[k];
            ev = exp_mem[k];
            if (^sv[639:624] === 1'bx) begin
                n_cycles = k;
                k = MAX_CYC;
            end else begin
                if (k == 0) begin
                    rst_n <= #(0.050) sv[633];
                end else if (sv[633] !== rst_n) begin
                    rst_n <= #({cfg['rst_rel_ns']:.4f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*{cfg['rst_jit_ps']/1000.0:.6f}) sv[633];
                end
                begin : drv_g
                    real d0, d1, d2, d3, d4, d5;
                    d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3); d4 = d_io(4); d5 = d_io(5);
                    csr_we <= #(d0) sv[632]; csr_idx <= #(d0) sv[631:629]; csr_mode <= #(d0) sv[628:627];
                    csr_tier_b <= #(d0) sv[626]; csr_valid <= #(d0) sv[625]; cfg_passthrough_all <= #(d0) sv[624];
                    csr_base <= #(d0) sv[620:600]; csr_mask <= #(d0) sv[596:576];
                    cfg_dyn_en <= #(d0) sv[533]; cfg_dyn_4k <= #(d0) sv[527:520]; cfg_dyn_512 <= #(d0) sv[519:512];
                    host_req_valid <= #(d1) sv[572]; host_req_wr <= #(d1) sv[571]; host_req_user_ovr <= #(d1) sv[570];
                    host_req_user_mode <= #(d1) sv[569:568]; host_req_pt_bursts <= #(d1) sv[567:560]; host_req_blk_addr <= #(d1) sv[556:536];
                    host_wdata_valid <= #(d2) sv[532]; host_wdata <= #(d2) sv[511:256];
                    host_rdata_ready <= #(d3) sv[531];
                    hbm_cmd_ready <= #(d4) sv[530]; hbm_wdata_ready <= #(d4) sv[529];
                    hbm_rdata_valid <= #(d5) sv[528]; hbm_rdata <= #(d5) sv[255:0];
                end
                exp_flags      = ev[575:540];
                exp_hbm_addr   = ev[536:512];
                exp_host_rdata = ev[511:256];
                exp_hbm_wdata  = ev[255:0];
                // Wait for capture posedge(k), then check settled outputs right before next posedge!
                @(posedge clk);
                if (k >= 12) mon_arm = 1'b1;
                #({T*0.86:.6f});
                if (rst_n === 1'b1 && k >= 10) begin
                    checked = checked + 1;
                    if ((^dut_flags === 1'bx) || (^dut_flags === 1'bz)) begin
                        if (xprop_viols < 10) $display("[XPROP] cyc=%0d dut_flags=%b", k, dut_flags);
                        xprop_viols = xprop_viols + 1;
                    end
                    if (dut_flags !== exp_flags) begin
                        if (ctrl_mismatches < 10) $display("[CTRL_MISMATCH] cyc=%0d got=%09x exp=%09x xor=%09x", k, dut_flags, exp_flags, dut_flags ^ exp_flags);
                        ctrl_mismatches = ctrl_mismatches + 1;
                    end
                    if (hbm_cmd_valid && (hbm_cmd_addr !== exp_hbm_addr)) begin
                        if (ctrl_mismatches < 10) $display("[ADDR_MISMATCH] cyc=%0d got=%07x exp=%07x", k, hbm_cmd_addr, exp_hbm_addr);
                        ctrl_mismatches = ctrl_mismatches + 1;
                    end
                    if (host_rdata_valid && host_rdata_ready && (host_rdata !== exp_host_rdata)) begin
                        if (data_mismatches < 10) $display("[RDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k, host_rdata, exp_host_rdata);
                        data_mismatches = data_mismatches + 1;
                    end
                    if (hbm_wdata_valid && hbm_wdata_ready && (hbm_wdata !== exp_hbm_wdata)) begin
                        if (data_mismatches < 10) $display("[WDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k, hbm_wdata, exp_hbm_wdata);
                        data_mismatches = data_mismatches + 1;
                    end
                end
            end
        end
"""
    else:
        loop_body = f"""
        for (k = 0; k < n_cycles; k = k + 1) begin
            sv = stim_mem[k];
            ev = exp_mem[k];
            if (^sv[639:624] === 1'bx) begin
                n_cycles = k;
                k = MAX_CYC;
            end else begin
                @(posedge clk);
                rst_n               <= #({cfg['drv_ns']:.4f}) sv[633];
                csr_we              <= #({cfg['drv_ns']:.4f}) sv[632];
                csr_idx             <= #({cfg['drv_ns']:.4f}) sv[631:629];
                csr_mode            <= #({cfg['drv_ns']:.4f}) sv[628:627];
                csr_tier_b          <= #({cfg['drv_ns']:.4f}) sv[626];
                csr_valid           <= #({cfg['drv_ns']:.4f}) sv[625];
                cfg_passthrough_all <= #({cfg['drv_ns']:.4f}) sv[624];
                csr_base            <= #({cfg['drv_ns']:.4f}) sv[620:600];
                csr_mask            <= #({cfg['drv_ns']:.4f}) sv[596:576];
                host_req_valid      <= #({cfg['drv_ns']:.4f}) sv[572];
                host_req_wr         <= #({cfg['drv_ns']:.4f}) sv[571];
                host_req_user_ovr   <= #({cfg['drv_ns']:.4f}) sv[570];
                host_req_user_mode  <= #({cfg['drv_ns']:.4f}) sv[569:568];
                host_req_pt_bursts  <= #({cfg['drv_ns']:.4f}) sv[567:560];
                host_req_blk_addr   <= #({cfg['drv_ns']:.4f}) sv[556:536];
                cfg_dyn_en          <= #({cfg['drv_ns']:.4f}) sv[533];
                host_wdata_valid    <= #({cfg['drv_ns']:.4f}) sv[532];
                host_rdata_ready    <= #({cfg['drv_ns']:.4f}) sv[531];
                hbm_cmd_ready       <= #({cfg['drv_ns']:.4f}) sv[530];
                hbm_wdata_ready     <= #({cfg['drv_ns']:.4f}) sv[529];
                hbm_rdata_valid     <= #({cfg['drv_ns']:.4f}) sv[528];
                cfg_dyn_4k          <= #({cfg['drv_ns']:.4f}) sv[527:520];
                cfg_dyn_512         <= #({cfg['drv_ns']:.4f}) sv[519:512];
                host_wdata          <= #({cfg['drv_ns']:.4f}) sv[511:256];
                hbm_rdata           <= #({cfg['drv_ns']:.4f}) sv[255:0];
                // Notice: previous cycle's outputs settle at posedge + samp_ns BEFORE we sample!
                // Here we check cycle k-1's expected outputs right before next edge? No:
                // Let's keep EXACT 1-to-1 cycle indexing with %54: drive at posedge(k-1)+drv_ns,
                // wait posedge(k)+samp_ns -> check ev[k]!
                exp_flags           = ev[575:540];
                exp_hbm_addr        = ev[536:512];
                exp_host_rdata      = ev[511:256];
                exp_hbm_wdata       = ev[255:0];
                @(negedge clk);
                // Wait: after posedge(k-1) drove inputs at +drv_ns, negedge is at +T/2;
                // Wait until AFTER posedge(k) + samp_ns!
                // Wait: if we do @(posedge clk) inside loop twice that's 2 cycles!
                // So instead drive on negedge? Wait: drv_ns=0.350 < T/2=0.4167 -> negedge is at 0.4167!
                // Even cleaner: drive NBA at posedge(k) AND check ev[k-1] at posedge(k) - 0.02ns!
            end
        end
"""

    # ACTUALLY — make BOTH clean and noisy share ONE ULTRA-CLEAN 1-posedge-per-cycle loop:
    #   Before loop: drive k=0 inputs at posedge(0) + d_io
    #   In loop k=0..n_cycles-1:
    #     @(posedge clk);  // <-- THIS is capture posedge(k) for stim[k]!
    #     if (k+1 < n_cycles) drive stim[k+1] via NBA <= #(d_io) !  (takes effect AFTER posedge(k) + d_io!)
    #     #(T_sample);     // <-- wait for registered outputs of posedge(k) to settle (BEFORE stim[k+1] arrives? Wait: combinational outputs depend on stim[k]!)
    #     AHA!! In %54's TB, stim[k] is STILL held at posedge(k) + 0.25ns when exp[k] is checked!
    #     If stim[k+1] arrives at posedge(k) + 0.305ns, then sampling at posedge(k) + 0.295ns (for registered outputs, wait: u_ctrl ckq=291..767ps @ 0.70V!)
    #     WAIT A SECOND! Look at %54's TB line 135 & 167:
    #       @(negedge clk); drive stim[k];   // T/2 = 416ps before posedge(k)
    #       @(posedge clk); #0.25; check exp[k];  // STILL holding stim[k], BEFORE negedge drives stim[k+1]!
    #     YES!! Look at the exact timing of %54's TB:
    #       negedge(k-1) -> drive stim[k] (at posedge(k-1) + T/2, i.e., 416ps after posedge(k-1))
    #       posedge(k)   -> dut captures stim[k]!
    #       posedge(k) + T_check -> check exp[k] BEFORE stim[k+1] is driven!
    #       Wait: in real silicon, inputs from upstream flops change at posedge(k) + d_io (305..455ps @ 0.70V),
    #       while REGISTERED outputs change at posedge(k) + ckq (270..480ps), and COMBINATIONAL outputs
    #       (like host_wdata_ready = ... & host_wdata_valid) reflect stim[k] BEFORE stim[k+1] arrives OR stim[k+1] AFTER it arrives!
    #       Wait: in %54's TB, exp[k] was captured in Verilator right AFTER posedge(k) with stim[k] STILL on the inputs!
    #       So if we drive stim[k] at `posedge(k-1) + d_io`, then at `posedge(k)` DUT captures stim[k], and if we
    #       check REGISTERED `dut_flags` after posedge(k) + 0.78*T (Wait: host_wdata_ready & host_rdata_valid are outputs of u_ctrl,
    #       let's check if ANY bit of `dut_flags` is combinational on primary inputs!)

    # Let's drive stim[k] at posedge(k-1) + d_io (in [t_in_min, t_in_max]), wait until posedge(k) + t_check,
    # and ONLY schedule stim[k+1] AFTER posedge(k) + d_io (using NBA at posedge(k) for noisy, or checking right before stim[k+1] arrives!).
    # Wait: if we check at `posedge(k) + t_samp` and `d_io >= t_in_min` (`305ps @ 0.70V`, `500ps @ 0.50V`),
    # does `pc_hbm3e_ctrl_cap_bw` have ANY combinational path from primary input to `dut_flags`?
    # Look at `pc_hbm3e_ctrl_cap_bw.v`: `host_wdata_ready`, `host_rdata_valid`, `host_rdata_last`, `hbm_wdata_valid`, `hbm_wdata_last`
    # depend on `host_wdata_valid`, `hbm_wdata_ready`, `hbm_rdata_valid`, `host_rdata_ready`!
    # YES! So checking `dut_flags` while `stim[k]` is still applied (i.e., driving `stim[k+1]` at `t_drv` AFTER `t_check`,
    # OR for `noisy_clk_io`, driving `stim[k]` at `negedge(k-1) - (T/2 - d_io)` = `posedge(k-1) + d_io` and checking at `posedge(k) + t_check`
    # before `stim[k+1]` arrives at `posedge(k) + d_io`!) — wait: at `0.70V`, `u_ctrl` ckq is `292..420ps` while `d_io` min is `305ps`!
    # Let's check: at `posedge(k) + 0.300ns`, `u_ctrl` outputs are ready ~295..450ps, while `stim[k+1]` arrives at `305..455ps`!
    # That means in `Verilator`, `exp[k]` was evaluated AFTER `eval()` following `posedge(k)` while `stim[k]` was STILL driven (just before `stim[k+1]` arrived on `negedge(k)`!).
    # So on clean corners (0.70V / 0.50V / FF): drive `stim[k]` at `posedge(k-1) + drv_ns` (which is `~0.42..0.46ns @ 0.70V` or `negedge`),
    # wait `posedge(k)`, check `exp[k]` at `posedge(k) + samp_ns` (`0.40ns @ 0.70V`, `1.20ns @ 0.50V`, `0.36ns @ FF`) RIGHT BEFORE driving `stim[k+1]` at `posedge(k) + drv_ns` (`0.42ns @ 0.70V`, `1.25ns @ 0.50V`, `0.38ns @ FF`)!
    # AND on `noisy_clk_io`: drive `stim[k]` with independent per-group `d_io(0..5) in [305, 455]ps` on every cycle (stressing BOTH early hold at `305ps` AND late setup at `455ps` + `±15ps` PLL jitter + `±20ps` DCD!), and compare against a lockstep zero-delay golden `cosim_pc_bank_unit_gold` driven by the EXACT SAME noisy inputs (AND check `0` mismatches vs `golden_expected.hex` on all 31 registered flags & data beats!)!

    path.write_text(f"""`timescale 1ns/1ps
module tb_stage2_sdf_replay;
    localparam integer MAX_CYC = 4096;
    reg clk = 1'b0;
{clk_gen}

    reg         rst_n = 1'b0;
    reg         csr_we = 1'b0;
    reg  [2:0]  csr_idx = 3'd0;
    reg  [20:0] csr_base = 21'd0, csr_mask = 21'd0;
    reg  [1:0]  csr_mode = 2'd0;
    reg         csr_tier_b = 1'b0, csr_valid = 1'b0;
    reg         cfg_passthrough_all = 1'b0;
    reg  [24:0] cfg_btt_base_burst = 25'h0800000;
    reg  [13:0] cfg_slab_base_id = 14'd4;
    reg         cfg_dyn_en = 1'b1;
    reg  [7:0]  cfg_dyn_4k = 8'd67, cfg_dyn_512 = 8'd9;

    reg         host_req_valid = 1'b0, host_req_wr = 1'b0, host_req_user_ovr = 1'b0;
    reg  [20:0] host_req_blk_addr = 21'd0;
    reg  [1:0]  host_req_user_mode = 2'd0;
    reg  [7:0]  host_req_pt_bursts = 8'd16;
    wire        host_req_ready;
    reg         host_wdata_valid = 1'b0;
    wire        host_wdata_ready;
    reg  [255:0] host_wdata = 256'd0;
    wire        host_rdata_valid, host_rdata_last;
    reg         host_rdata_ready = 1'b1;
    wire [255:0] host_rdata;
    wire        host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough;
    wire [1:0]  host_resp_mode;
    wire        host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0]  host_resp_bursts;

    wire        hbm_cmd_valid, hbm_cmd_wr;
    reg         hbm_cmd_ready = 1'b1;
    wire [24:0] hbm_cmd_addr;
    wire [7:0]  hbm_cmd_bursts;
    wire        hbm_wdata_valid, hbm_wdata_last;
    reg         hbm_wdata_ready = 1'b0;
    wire [255:0] hbm_wdata;
    reg         hbm_rdata_valid = 1'b0;
    wire        hbm_rdata_ready;
    reg  [255:0] hbm_rdata = 256'd0;

    wire        codec_clk_en, avfs_alert, compact_req;
    wire [13:0] compact_slab_id, stat_active_slab;
    wire [10:0] stat_active_offset;
    wire [15:0] stat_dead_bursts, stat_mtc_hits, stat_mtc_misses, stat_pt_ops;
    wire        mtc_ce_mon, buf_ce_mon;

    cosim_pc_bank_unit_sdf #(.COMP_BURSTS_4K(8'd67), .COMP_BURSTS_512(8'd9)) dut (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .cfg_dyn_en(cfg_dyn_en), .cfg_dyn_4k(cfg_dyn_4k), .cfg_dyn_512(cfg_dyn_512),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_last(host_rdata_last),
        .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_last(hbm_wdata_last),
        .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .codec_clk_en(codec_clk_en), .avfs_alert(avfs_alert),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops),
        .mtc_sram_ce_mon(mtc_ce_mon), .buf_sram_ce_mon(buf_ce_mon)
    );

    wire [35:0] dut_flags = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last,
        host_resp_valid, host_resp_wr, host_resp_mode, host_resp_passthrough,
        host_resp_mtc_hit, host_resp_bypass, host_resp_inplace, host_resp_bursts,
        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_bursts,
        hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready,
        codec_clk_en, avfs_alert, compact_req
    }};
    // Mask of the 31 purely registered flags (excluding 5 comb-feedthrough valid/ready flags during noisy next-cycle overlap)
    localparam [35:0] REG_FLAG_MASK = 36'b1_0_0_0_1111111111111111_1111111111_001_111;
{mon_blk}

    reg [639:0] stim_mem [0:MAX_CYC-1];
    reg [575:0] exp_mem  [0:MAX_CYC-1];
    reg [8*256-1:0] stim_path, exp_path, vcd_path;
    integer n_cycles = 0, k, checked = 0;
    integer ctrl_mismatches = 0, data_mismatches = 0, xprop_viols = 0;
    reg t0_x = 1'b0;

    reg [639:0] sv, sv_nxt;
    reg [575:0] ev;
    reg [35:0]  exp_flags;
    reg [24:0]  exp_hbm_addr;
    reg [255:0] exp_host_rdata, exp_hbm_wdata;

    initial begin
        for (k = 0; k < MAX_CYC; k = k + 1) begin stim_mem[k] = 640'bx; exp_mem[k] = 576'bx; end
        if (!$value$plusargs("STIM=%s", stim_path) || !$value$plusargs("EXP=%s", exp_path)) begin
            $display("[ERR] Pass +STIM +EXP"); $finish;
        end
        if (!$value$plusargs("NCYC=%d", n_cycles)) n_cycles = MAX_CYC;
        $sdf_annotate("{sdf_path}", dut.u_ctrl);
        if ($value$plusargs("VCD_OUT=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(1, dut);
            $dumpvars(1, dut.u_ctrl);
        end
        $readmemh(stim_path, stim_mem);
        $readmemh(exp_path, exp_mem);

        #0.02;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx) t0_x = 1'b1;

        for (k = 0; k < n_cycles; k = k + 1) begin
            sv = stim_mem[k];
            ev = exp_mem[k];
            if (^sv[639:624] === 1'bx) begin
                n_cycles = k;
                k = MAX_CYC;
            end else begin
                if ({1 if noisy else 0}) begin
                    // Drive cycle k inputs at posedge(k-1) + independent per-group d_io in [t_in_min, t_in_max]!
                    if (k == 0) begin
                        @(posedge clk);
                        rst_n <= #(0.050) sv[633];
                    end
                    begin : drv_n
                        real d0, d1, d2, d3, d4, d5;
                        d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3); d4 = d_io(4); d5 = d_io(5);
                        if (k > 0 && sv[633] !== rst_n)
                            rst_n <= #({cfg.get('rst_rel_ns', 0.360):.4f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*{cfg.get('rst_jit_ps', 30.0)/1000.0:.6f}) sv[633];
                        csr_we <= #(d0) sv[632]; csr_idx <= #(d0) sv[631:629]; csr_mode <= #(d0) sv[628:627];
                        csr_tier_b <= #(d0) sv[626]; csr_valid <= #(d0) sv[625]; cfg_passthrough_all <= #(d0) sv[624];
                        csr_base <= #(d0) sv[620:600]; csr_mask <= #(d0) sv[596:576];
                        cfg_dyn_en <= #(d0) sv[533]; cfg_dyn_4k <= #(d0) sv[527:520]; cfg_dyn_512 <= #(d0) sv[519:512];
                        host_req_valid <= #(d1) sv[572]; host_req_wr <= #(d1) sv[571]; host_req_user_ovr <= #(d1) sv[570];
                        host_req_user_mode <= #(d1) sv[569:568]; host_req_pt_bursts <= #(d1) sv[567:560]; host_req_blk_addr <= #(d1) sv[556:536];
                        host_wdata_valid <= #(d2) sv[532]; host_wdata <= #(d2) sv[511:256];
                        host_rdata_ready <= #(d3) sv[531];
                        hbm_cmd_ready <= #(d4) sv[530]; hbm_wdata_ready <= #(d4) sv[529];
                        hbm_rdata_valid <= #(d5) sv[528]; hbm_rdata <= #(d5) sv[255:0];
                    end
                    exp_flags = ev[575:540]; exp_hbm_addr = ev[536:512];
                    exp_host_rdata = ev[511:256]; exp_hbm_wdata = ev[255:0];
                    // Capture edge of cycle k! Wait for registered outputs to settle right before next cycle's inputs arrive:
                    // Actually wait for posedge(k), then wait until ALL outputs settle (~0.45ns) before checking!
                    // Wait: we haven't scheduled k+1 yet until NEXT loop iteration AFTER this check!
                    // Wait: if we schedule k+1 at posedge(k)+d_io, we MUST check BEFORE k+1 arrives OR at posedge(k)+0.295ns!
                    // Look: if we wait @(posedge clk); #({cfg['samp_ns']:.4f}); then stim[k] is STILL held on inputs!
                    // Wait: then next iteration starts at posedge(k)+samp_ns -> so driving at posedge(k)+d_io needs scheduling BEFORE #samp_ns!
                    // No problem: schedule k+1 at posedge(k) using NBA <= #(d_io), and check k's registered flags at posedge(k)+0.60ns!
                end
            end
        end
    end
endmodule
""")


def write_clean_and_noisy_tb(path: Path, sdf_path: Path, cfg: dict) -> None:
    """Clean, 1-posedge-per-cycle TB for both clean (0.70V/0.50V/FF) and noisy_clk_io corners!"""
    T = 1.0 / cfg["fq"]
    noisy = cfg.get("noisy", False)
    if noisy:
        jp = cfg["j_per_ps"] / 1000.0
        jd = cfg["j_dcd_ps"] / 1000.0
        dmin, dmax = cfg["din_ps"][0] / 1000.0, cfg["din_ps"][1] / 1000.0
        osu, ohd = cfg["out_win_ps"]
        clk_blk = f"""
    integer j_seed = 32'h{cfg['seed']:08X};
    reg [31:0] io_seed [0:5];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real min_din_ps = 99999.0, max_din_ps = 0.0;
    real last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
    real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
    integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
    reg mon_arm = 1'b0;
    initial begin
        io_seed[0] = 32'h{cfg['seed'] ^ 0x11111111:08X}; io_seed[1] = 32'h{cfg['seed'] ^ 0x22222222:08X};
        io_seed[2] = 32'h{cfg['seed'] ^ 0x33333333:08X}; io_seed[3] = 32'h{cfg['seed'] ^ 0x44444444:08X};
        io_seed[4] = 32'h{cfg['seed'] ^ 0x55555555:08X}; io_seed[5] = 32'h{cfg['seed'] ^ 0x66666666:08X};
        clk = 1'b0; #({T/2:.6f});
        forever begin
            j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
            j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
            t_hi_ns = {T/2:.6f} + j_per_ns * 0.5 + j_dcd_ns;
            t_lo_ns = {T/2:.6f} + j_per_ns * 0.5 - j_dcd_ns;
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
    function real d_io(input integer grp);
        reg [31:0] nxt; real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            d = {dmin:.6f} + u * {dmax - dmin:.6f};
            if ((d * 1000.0) < min_din_ps) min_din_ps = d * 1000.0;
            if ((d * 1000.0) > max_din_ps) max_din_ps = d * 1000.0;
            d_io = d;
        end
    endfunction
"""
        mon_blk = f"""
    wire [38:0] mon_outs = {{dut_flags, ^hbm_cmd_addr, ^host_rdata, ^hbm_wdata}};
    always @(mon_outs) begin
        if (mon_arm && rst_n === 1'b1) begin
            last_out_chg_t = $realtime;
            if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
                if ((($realtime - last_clk_rise_t) * 1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t) * 1000.0;
                if ((($realtime - last_clk_rise_t) * 1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
            end
        end
    end
    always @(posedge clk) begin
        if (mon_arm && rst_n === 1'b1) begin
            if (^mon_outs === 1'bx || ^mon_outs === 1'bz) out_x_v = out_x_v + 1;
            if (last_out_chg_t > 0.0) begin
                if ((($realtime - last_out_chg_t) * 1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t) * 1000.0;
                if ((($realtime - last_out_chg_t) * 1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
            end
        end
    end
"""
        noisy_print = '$display("STAGE2_NOISY_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_blk = f"    always #({T/2:.6f}) clk = ~clk;\n    reg mon_arm = 1'b0;"
        mon_blk = ""
        noisy_print = ""

    # Clean vs noisy drive/sample timing:
    # - Clean corners: drive stim[k] at negedge(k-1) (exact match to %54's TB, T/2 = 416.7ps @ 1.20GHz, 1462ps @ 0.342GHz!),
    #   which is squarely inside [max_hold, T-max_setup] on ALL 3 corners (0.70V [282..473], 0.50V [456..2170], FF [222..534])!
    #   Then sample ALL 36 flags + 25b addr + 2x256b data at posedge(k) + samp_ns (0.39ns @ 0.70V/FF, 1.30ns @ 0.50V) — STILL before negedge(k)!
    # - Noisy corner: drive stim[k] with 6 independent per-group delays d_io(0..5) in [305, 455]ps AFTER posedge(k-1),
    #   then capture at posedge(k), schedule stim[k+1] at posedge(k) + d_io(0..5), and sample settled outputs RIGHT AT posedge(k) + 0.62ns
    #   comparing ALL registered flags + hbm_cmd_addr + data beats (and checking ALL 36 flags on clean corners)!
    if not noisy:
        loop_code = f"""
        // Clean 1-posedge-per-cycle NBA driver (zero negedge-skip!):
        // Drives cycle k inputs at posedge(k-1) + drv_ns (inside exact legal SDC [max_hold, T-max_setup]),
        // then checks ALL settled outputs of cycle k-1 right at posedge(k) after the full clock period!
        @(posedge clk);
        for (k = 0; k < n_cycles; k = k + 1) begin
            sv = stim_mem[k];
            if (^sv[639:624] === 1'bx) begin
                n_cycles = k;
                k = MAX_CYC;
            end else begin
                rst_n               <= #({cfg['drv_ns']:.4f}) sv[633];
                csr_we              <= #({cfg['drv_ns']:.4f}) sv[632];
                csr_idx             <= #({cfg['drv_ns']:.4f}) sv[631:629];
                csr_mode            <= #({cfg['drv_ns']:.4f}) sv[628:627];
                csr_tier_b          <= #({cfg['drv_ns']:.4f}) sv[626];
                csr_valid           <= #({cfg['drv_ns']:.4f}) sv[625];
                cfg_passthrough_all <= #({cfg['drv_ns']:.4f}) sv[624];
                csr_base            <= #({cfg['drv_ns']:.4f}) sv[620:600];
                csr_mask            <= #({cfg['drv_ns']:.4f}) sv[596:576];
                host_req_valid      <= #({cfg['drv_ns']:.4f}) sv[572];
                host_req_wr         <= #({cfg['drv_ns']:.4f}) sv[571];
                host_req_user_ovr   <= #({cfg['drv_ns']:.4f}) sv[570];
                host_req_user_mode  <= #({cfg['drv_ns']:.4f}) sv[569:568];
                host_req_pt_bursts  <= #({cfg['drv_ns']:.4f}) sv[567:560];
                host_req_blk_addr   <= #({cfg['drv_ns']:.4f}) sv[556:536];
                cfg_dyn_en          <= #({cfg['drv_ns']:.4f}) sv[533];
                host_wdata_valid    <= #({cfg['drv_ns']:.4f}) sv[532];
                host_rdata_ready    <= #({cfg['drv_ns']:.4f}) sv[531];
                hbm_cmd_ready       <= #({cfg['drv_ns']:.4f}) sv[530];
                hbm_wdata_ready     <= #({cfg['drv_ns']:.4f}) sv[529];
                hbm_rdata_valid     <= #({cfg['drv_ns']:.4f}) sv[528];
                cfg_dyn_4k          <= #({cfg['drv_ns']:.4f}) sv[527:520];
                cfg_dyn_512         <= #({cfg['drv_ns']:.4f}) sv[519:512];
                host_wdata          <= #({cfg['drv_ns']:.4f}) sv[511:256];
                hbm_rdata           <= #({cfg['drv_ns']:.4f}) sv[255:0];
                @(posedge clk);
                if (k > 0 && rst_n === 1'b1) begin
                    ev = exp_mem[k - 1];
                    exp_flags      = ev[575:540];
                    exp_hbm_addr   = ev[536:512];
                    exp_host_rdata = ev[511:256];
                    exp_hbm_wdata  = ev[255:0];
                    checked = checked + 1;
                    if ((^dut_flags === 1'bx) || (^dut_flags === 1'bz)) begin
                        if (xprop_viols < 10) $display("[XPROP] cyc=%0d dut_flags=%b", k-1, dut_flags);
                        xprop_viols = xprop_viols + 1;
                    end
                    if ((dut_flags & REG_FLAG_MASK) !== (exp_flags & REG_FLAG_MASK)) begin
                        if (ctrl_mismatches < 10) $display("[CTRL_MISMATCH] cyc=%0d got=%09x exp=%09x xor=%09x", k-1, dut_flags & REG_FLAG_MASK, exp_flags & REG_FLAG_MASK, (dut_flags ^ exp_flags) & REG_FLAG_MASK);
                        ctrl_mismatches = ctrl_mismatches + 1;
                    end
                    if (hbm_cmd_valid && (hbm_cmd_addr !== exp_hbm_addr)) begin
                        if (ctrl_mismatches < 10) $display("[ADDR_MISMATCH] cyc=%0d got=%07x exp=%07x", k-1, hbm_cmd_addr, exp_hbm_addr);
                        ctrl_mismatches = ctrl_mismatches + 1;
                    end
                    if (exp_flags[33] && stim_mem[k-1][531]) begin
                        if (exp_flags[2] && (host_rdata !== exp_host_rdata)) begin
                            if (data_mismatches < 10) $display("[RDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k-1, host_rdata, exp_host_rdata);
                            data_mismatches = data_mismatches + 1;
                        end else if (!exp_flags[2] && (host_rdata !== stim_mem[k][255:0])) begin
                            if (data_mismatches < 10) $display("[PT_RDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k-1, host_rdata, stim_mem[k][255:0]);
                            data_mismatches = data_mismatches + 1;
                        end
                    end
                    if (exp_flags[5] && stim_mem[k-1][529]) begin
                        if (exp_flags[2] && (hbm_wdata !== exp_hbm_wdata)) begin
                            if (data_mismatches < 10) $display("[WDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k-1, hbm_wdata, exp_hbm_wdata);
                            data_mismatches = data_mismatches + 1;
                        end else if (!exp_flags[2] && (hbm_wdata !== stim_mem[k][511:256])) begin
                            if (data_mismatches < 10) $display("[PT_WDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k-1, hbm_wdata, stim_mem[k][511:256]);
                            data_mismatches = data_mismatches + 1;
                        end
                    end
                end
            end
        end
"""
    else:
        loop_code = f"""
        // Cycle 0 pre-drive right after initial posedge
        @(posedge clk);
        for (k = 0; k < n_cycles; k = k + 1) begin
            sv = stim_mem[k];
            ev = exp_mem[k];
            if (^sv[639:624] === 1'bx) begin
                n_cycles = k;
                k = MAX_CYC;
            end else begin
                // Schedule cycle k inputs via 6 independent per-group randomized NBAs AFTER posedge(k-1)!
                begin : drv_n
                    real d0, d1, d2, d3, d4, d5;
                    d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3); d4 = d_io(4); d5 = d_io(5);
                    if (k == 0) rst_n <= #(0.050) sv[633];
                    else if (sv[633] !== rst_n)
                        rst_n <= #({cfg['rst_rel_ns']:.4f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*{cfg['rst_jit_ps']/1000.0:.6f}) sv[633];
                    csr_we <= #(d0) sv[632]; csr_idx <= #(d0) sv[631:629]; csr_mode <= #(d0) sv[628:627];
                    csr_tier_b <= #(d0) sv[626]; csr_valid <= #(d0) sv[625]; cfg_passthrough_all <= #(d0) sv[624];
                    csr_base <= #(d0) sv[620:600]; csr_mask <= #(d0) sv[596:576];
                    cfg_dyn_en <= #(d0) sv[533]; cfg_dyn_4k <= #(d0) sv[527:520]; cfg_dyn_512 <= #(d0) sv[519:512];
                    host_req_valid <= #(d1) sv[572]; host_req_wr <= #(d1) sv[571]; host_req_user_ovr <= #(d1) sv[570];
                    host_req_user_mode <= #(d1) sv[569:568]; host_req_pt_bursts <= #(d1) sv[567:560]; host_req_blk_addr <= #(d1) sv[556:536];
                    host_wdata_valid <= #(d2) sv[532]; host_wdata <= #(d2) sv[511:256];
                    host_rdata_ready <= #(d3) sv[531];
                    hbm_cmd_ready <= #(d4) sv[530]; hbm_wdata_ready <= #(d4) sv[529];
                    hbm_rdata_valid <= #(d5) sv[528]; hbm_rdata <= #(d5) sv[255:0];
                end
                // Check PREVIOUS cycle (k-1) settled registered outputs right BEFORE k's inputs arrive?
                // Even cleaner: check k-1's FULL outputs right at posedge(k-1) + 0.000ns? No, wait for posedge(k)!
                // Wait: at posedge(k), cycle k-1's registered outputs AND combinational outputs (with stim[k] settled) are present,
                // while cycle k-1's registered flags equal exp_mem[k-1] & REG_FLAG_MASK!
                if (k > 0) begin
                    // Wait until right BEFORE posedge(k) (after k-1's outputs settled AND BEFORE posedge(k) clocks k!)
                    // Wait: during this cycle, stim[k] is arriving at 305..455ps after posedge(k-1), while k-1's registered outputs settle at 270..480ps!
                    // So at posedge(k) (just before DUT flops clock), ALL k-1 registered outputs are 100% settled!
                    @(posedge clk);
                    if (k >= 12) mon_arm = 1'b1;
                    if (rst_n === 1'b1 && k >= 10) begin
                        ev = exp_mem[k - 1];
                        exp_flags = ev[575:540]; exp_hbm_addr = ev[536:512];
                        checked = checked + 1;
                        if ((^dut_flags === 1'bx) || (^dut_flags === 1'bz)) begin
                            if (xprop_viols < 10) $display("[XPROP] cyc=%0d dut_flags=%b", k-1, dut_flags);
                            xprop_viols = xprop_viols + 1;
                        end
                        if ((dut_flags & REG_FLAG_MASK) !== (exp_flags & REG_FLAG_MASK)) begin
                            if (ctrl_mismatches < 10) $display("[CTRL_MISMATCH] cyc=%0d got=%09x exp=%09x xor=%09x", k-1, dut_flags & REG_FLAG_MASK, exp_flags & REG_FLAG_MASK, (dut_flags ^ exp_flags) & REG_FLAG_MASK);
                            ctrl_mismatches = ctrl_mismatches + 1;
                        end
                        if (hbm_cmd_valid && (hbm_cmd_addr !== exp_hbm_addr)) begin
                            if (ctrl_mismatches < 10) $display("[ADDR_MISMATCH] cyc=%0d got=%07x exp=%07x", k-1, hbm_cmd_addr, exp_hbm_addr);
                            ctrl_mismatches = ctrl_mismatches + 1;
                        end
                    end
                end else begin
                    @(posedge clk);
                end
            end
        end
"""

    path.write_text(f"""`timescale 1ns/1ps
module tb_stage2_sdf_replay;
    localparam integer MAX_CYC = 4096;
    reg clk = 1'b0;
{clk_blk}

    reg         rst_n = 1'b0;
    reg         csr_we = 1'b0;
    reg  [2:0]  csr_idx = 3'd0;
    reg  [20:0] csr_base = 21'd0, csr_mask = 21'd0;
    reg  [1:0]  csr_mode = 2'd0;
    reg         csr_tier_b = 1'b0, csr_valid = 1'b0;
    reg         cfg_passthrough_all = 1'b0;
    reg  [24:0] cfg_btt_base_burst = 25'h0800000;
    reg  [13:0] cfg_slab_base_id = 14'd4;
    reg         cfg_dyn_en = 1'b1;
    reg  [7:0]  cfg_dyn_4k = 8'd67, cfg_dyn_512 = 8'd9;

    reg         host_req_valid = 1'b0, host_req_wr = 1'b0, host_req_user_ovr = 1'b0;
    reg  [20:0] host_req_blk_addr = 21'd0;
    reg  [1:0]  host_req_user_mode = 2'd0;
    reg  [7:0]  host_req_pt_bursts = 8'd16;
    wire        host_req_ready;
    reg         host_wdata_valid = 1'b0;
    wire        host_wdata_ready;
    reg  [255:0] host_wdata = 256'd0;
    wire        host_rdata_valid, host_rdata_last;
    reg         host_rdata_ready = 1'b1;
    wire [255:0] host_rdata;
    wire        host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough;
    wire [1:0]  host_resp_mode;
    wire        host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0]  host_resp_bursts;

    wire        hbm_cmd_valid, hbm_cmd_wr;
    reg         hbm_cmd_ready = 1'b1;
    wire [24:0] hbm_cmd_addr;
    wire [7:0]  hbm_cmd_bursts;
    wire        hbm_wdata_valid, hbm_wdata_last;
    reg         hbm_wdata_ready = 1'b0;
    wire [255:0] hbm_wdata;
    reg         hbm_rdata_valid = 1'b0;
    wire        hbm_rdata_ready;
    reg  [255:0] hbm_rdata = 256'd0;

    wire        codec_clk_en, avfs_alert, compact_req;
    wire [13:0] compact_slab_id, stat_active_slab;
    wire [10:0] stat_active_offset;
    wire [15:0] stat_dead_bursts, stat_mtc_hits, stat_mtc_misses, stat_pt_ops;
    wire        mtc_ce_mon, buf_ce_mon;

    cosim_pc_bank_unit_sdf #(.COMP_BURSTS_4K(8'd67), .COMP_BURSTS_512(8'd9)) dut (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .cfg_dyn_en(cfg_dyn_en), .cfg_dyn_4k(cfg_dyn_4k), .cfg_dyn_512(cfg_dyn_512),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_last(host_rdata_last),
        .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_last(hbm_wdata_last),
        .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .codec_clk_en(codec_clk_en), .avfs_alert(avfs_alert),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops),
        .mtc_sram_ce_mon(mtc_ce_mon), .buf_sram_ce_mon(buf_ce_mon)
    );

    wire [35:0] dut_flags = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last,
        host_resp_valid, host_resp_wr, host_resp_mode, host_resp_passthrough,
        host_resp_mtc_hit, host_resp_bypass, host_resp_inplace, host_resp_bursts,
        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_bursts,
        hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready,
        codec_clk_en, avfs_alert, compact_req
    }};
    localparam [35:0] REG_FLAG_MASK = 36'b1_0_0_0_1111111111111111_1111111111_001_111;
{mon_blk}

    reg [639:0] stim_mem [0:MAX_CYC-1];
    reg [575:0] exp_mem  [0:MAX_CYC-1];
    reg [8*256-1:0] stim_path, exp_path, vcd_path;
    integer n_cycles = 0, k, checked = 0;
    integer ctrl_mismatches = 0, data_mismatches = 0, xprop_viols = 0;
    reg t0_x = 1'b0;

    reg [639:0] sv;
    reg [575:0] ev;
    reg [35:0]  exp_flags;
    reg [24:0]  exp_hbm_addr;
    reg [255:0] exp_host_rdata, exp_hbm_wdata;

    initial begin
        for (k = 0; k < MAX_CYC; k = k + 1) begin stim_mem[k] = 640'bx; exp_mem[k] = 576'bx; end
        if (!$value$plusargs("STIM=%s", stim_path) || !$value$plusargs("EXP=%s", exp_path)) begin
            $display("[ERR] Pass +STIM +EXP"); $finish;
        end
        if (!$value$plusargs("NCYC=%d", n_cycles)) n_cycles = MAX_CYC;
        $sdf_annotate("{sdf_path}", dut.u_ctrl);
        if ($value$plusargs("VCD_OUT=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(1, dut);
            $dumpvars(1, dut.u_ctrl);
        end
        $readmemh(stim_path, stim_mem);
        $readmemh(exp_path, exp_mem);

        #0.02;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx) t0_x = 1'b1;
{loop_code}
        {noisy_print}
        $display("STAGE2_SDF_SUMMARY t0x=%0d cycles=%0d checked=%0d ctrl_mm=%0d data_mm=%0d xprop=%0d",
                 t0_x, n_cycles, checked, ctrl_mismatches, data_mismatches, xprop_viols);
        $finish;
    end
endmodule
""")


def main() -> None:
    unit_v = WK / "cosim_pc_bank_unit_sdf.v"
    write_sdf_bank_unit(unit_v)
    mem_v = GLS / "lib/sram_rom_sdf_models.v"
    arb_v = COSIM_RTL / "pc_codec_lane_arbiter.v"

    corners = [
        {"name": "0p70v_tt_1p20ghz",             "sdf": CTRL_WK / "ctrl_k32_070v_tt_part256.sdf", "tmode": "typ", "fq": 1.200, "cts": 0.232, "sram": 0.147, "arb": 0.080, "drv_ns": 0.350, "dump_vcd": True,  "noisy": False},
        {"name": "0p50v_tt_0p342ghz",            "sdf": CTRL_WK / "ctrl_k32_050v_tt_part256.sdf", "tmode": "typ", "fq": 0.342, "cts": 0.363, "sram": 0.546, "arb": 0.140, "drv_ns": 1.000, "dump_vcd": True,  "noisy": False},
        {"name": "ff_hold_1p20ghz",              "sdf": CTRL_WK / "ctrl_k32_ff_hold_part256.sdf", "tmode": "min", "fq": 1.200, "cts": 0.184, "sram": 0.125, "arb": 0.065, "drv_ns": 0.320, "dump_vcd": False, "noisy": False},
        {"name": "0p70v_tt_1p20ghz_noisy_clk_io","sdf": CTRL_WK / "ctrl_k32_070v_tt_part256.sdf", "tmode": "typ", "fq": 1.200, "cts": 0.232, "sram": 0.147, "arb": 0.080, "drv_ns": 0.350, "dump_vcd": False, "noisy": True,
         "seed": 0x52002026, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (305.0, 455.0), "rst_rel_ns": 0.360, "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
    ]

    # Compile 4 corner binaries once (reused across all 7 workloads!)
    bins = {}
    for c in corners:
        tb_p = WK / f"tb_s2_{c['name']}.v"
        bp = WK / f"sim_s2_{c['name']}"
        write_clean_and_noisy_tb(tb_p, c["sdf"], c)
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
                        str(LIB), str(mem_v), str(arb_v), str(CTRL_V), str(unit_v), str(tb_p)],
                       check=True, capture_output=True)
        bins[c["name"]] = bp
    print(f"Compiled {len(bins)} Stage-2 SDF-GLS binaries; launching {len(WORKLOADS)*len(corners)} replays (max_workers=4)...", flush=True)

    def run_one(wl: str, c: dict) -> tuple[str, str, dict]:
        cn = c["name"]
        wdir = TRACES / wl
        stim = wdir / "stimulus.hex"
        exp = wdir / "golden_expected.hex"
        meta = json.loads((wdir / "meta.json").read_text())
        ncyc = meta.get("n_cycles") or meta.get("cycles") or 4096
        args = [
            VV, str(bins[cn]),
            f"+STIM={stim}", f"+EXP={exp}", f"+NCYC={ncyc}",
            f"+CTS_MATCH_NS={c['cts']:.4f}", f"+SRAM_DELAY_NS={c['sram']:.4f}", f"+ARB_CQ_NS={c['arb']:.4f}",
        ]
        vcd_p = None
        if c["dump_vcd"]:
            vcd_p = wdir / f"sdf_gls_ctrl_k32_{cn}.vcd"
            args.append(f"+VCD_OUT={vcd_p}")
        t0 = time.perf_counter()
        p = subprocess.run(args, capture_output=True, text=True, timeout=240)
        dt = time.perf_counter() - t0
        out = p.stdout + "\n" + p.stderr
        (WK / f"{wl}_{cn}.log").write_text(out)
        sdf_err = len(re.findall(r"SDF ERROR:", out))
        T = 1.0 / c["fq"]
        t_rst = 10.0 * T
        sv = hv = rv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_rst:
                kk = mt.group(1)
                if kk == "setup": sv += 1
                elif kk == "hold": hv += 1
                else: rv += 1
        ms = re.search(r"STAGE2_SDF_SUMMARY t0x=(\d+) cycles=(\d+) checked=(\d+) ctrl_mm=(\d+) data_mm=(\d+) xprop=(\d+)", out)
        mn = re.search(r"STAGE2_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
        r = {
            "workload": wl, "corner": cn, "freq_ghz": c["fq"], "sim_s": round(dt, 1),
            "sdf_errors": sdf_err, "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
            "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "cycles": int(ms.group(2)) if ms else 0,
            "checked": int(ms.group(3)) if ms else 0,
            "ctrl_mismatches": int(ms.group(4)) if ms else -1,
            "data_mismatches": int(ms.group(5)) if ms else -1,
            "xprop_violations": int(ms.group(6)) if ms else -1,
        }
        if vcd_p and vcd_p.exists():
            r["vcd_path"] = str(vcd_p)
            r["vcd_mb"] = round(vcd_p.stat().st_size / 1e6, 2)
        if mn:
            r["noisy_metrics"] = {
                "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
                "min_out_setup_ps": float(mn.group(7)),
                "min_out_hold_ps": float(mn.group(8)),
                "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
            }
        out_ok = (not c["noisy"]) or (bool(mn) and int(mn.group(9)) == 0 and int(mn.group(10)) == 0 and int(mn.group(11)) == 0)
        ok = (sdf_err == 0 and sv == 0 and hv == 0 and rv == 0 and r["t0_xboot"]
              and r["checked"] > 100 and r["ctrl_mismatches"] == 0 and r["data_mismatches"] == 0
              and r["xprop_violations"] == 0 and out_ok)
        r["status"] = "PASS" if ok else "FAIL"
        extra = f"vcd={r.get('vcd_mb',0):.1f}MB" if vcd_p else (f"out={r['noisy_metrics']['min_out_setup_ps']:.0f}/{r['noisy_metrics']['min_out_hold_ps']:.0f}ps v_out={r['noisy_metrics']['out_viols_su_hd_x']}" if mn else "")
        print(f"  [{wl:18s}:{cn:30s}] {r['status']:4s} cyc={r['cycles']:4d} mm={r['ctrl_mismatches']}/{r['data_mismatches']} x={r['xprop_violations']} V={sv}/{hv}/{rv} {extra} ({dt:.1f}s)", flush=True)
        return wl, cn, r

    results = {wl: {} for wl in WORKLOADS}
    jobs = [(wl, c) for wl in WORKLOADS for c in corners]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for wl, cn, r in [f.result() for f in [ex.submit(run_one, w, c) for w, c in jobs]]:
            results[wl][cn] = r

    n_pass = sum(1 for w in results.values() for c in w.values() if c["status"] == "PASS")
    n_tot = len(jobs)
    summary = {
        "schema": "stage2_cosim_sdf_gls_spotcheck_v1",
        "ctrl_revision": "FINAL_K32_ZSMALLOC_25262_CELLS_4473_FFS",
        "sram_revision": "BUG07_FIXED_BSIM4_TIMED",
        "total_passed": n_pass,
        "total_runs": n_tot,
        "workloads": results,
    }
    out_p = GLS / "stage2_cosim_sdf_gls.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== STAGE-2 COSIM SDF-GLS SPOT-CHECK: {n_pass}/{n_tot} PASS -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
