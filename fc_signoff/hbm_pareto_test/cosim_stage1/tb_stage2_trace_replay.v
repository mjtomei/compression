`timescale 1ns/1ps
//==============================================================================
// Stage-2 $readmemh Pin-Level Event-Trace Replay & 0-Cycle/0-Bit Spot-Check TB
//
// Directly loads fixed-width `stimulus.hex` (640b) & `golden_expected.hex` (576b)
// via native Verilog `$readmemh` (zero parser overhead — ready for %55's
// `iverilog -gspecify` + `.sdf` + `noisy_clk_io` + `$dumpfile` VCD dump for %57!).
//==============================================================================

module tb_stage2_trace_replay;
    localparam integer MAX_CYC = 4096;

    reg clk = 1'b0;
    always #0.4 clk = ~clk;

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

    cosim_pc_bank_unit #(.COMP_BURSTS_4K(8'd67), .COMP_BURSTS_512(8'd9)) dut (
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

    wire [35:0] dut_flags = {
        host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last,
        host_resp_valid, host_resp_wr, host_resp_mode, host_resp_passthrough,
        host_resp_mtc_hit, host_resp_bypass, host_resp_inplace, host_resp_bursts,
        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_bursts,
        hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready,
        codec_clk_en, avfs_alert, compact_req
    };

    reg [639:0] stim_mem [0:MAX_CYC-1];
    reg [575:0] exp_mem  [0:MAX_CYC-1];
    reg [8*256-1:0] stim_path, exp_path, vcd_path;
    integer n_cycles = 0, k;
    integer ctrl_mismatches = 0, data_mismatches = 0, xprop_viols = 0;

    reg [639:0] sv;
    reg [575:0] ev;
    reg [35:0]  exp_flags;
    reg [24:0]  exp_hbm_addr;
    reg [255:0] exp_host_rdata, exp_hbm_wdata;

    initial begin
        for (k = 0; k < MAX_CYC; k = k + 1) begin stim_mem[k] = 640'bx; exp_mem[k] = 576'bx; end
        if (!$value$plusargs("STIM=%s", stim_path) || !$value$plusargs("EXP=%s", exp_path)) begin
            $display("[ERR] Pass +STIM=<stimulus.hex> +EXP=<golden_expected.hex> [+NCYC=<N>] [+VCD_OUT=<out.vcd>]");
            $finish;
        end
        if (!$value$plusargs("NCYC=%d", n_cycles)) n_cycles = MAX_CYC;
        if ($value$plusargs("VCD_OUT=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(0, dut);
        end
        $readmemh(stim_path, stim_mem);
        $readmemh(exp_path, exp_mem);

        for (k = 0; k < n_cycles; k = k + 1) begin
            sv = stim_mem[k];
            ev = exp_mem[k];
            if (^sv[639:624] === 1'bx) begin
                n_cycles = k;
                k = MAX_CYC; // end of file
            end else begin
                @(negedge clk);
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
                #0.25;
                if (rst_n === 1'b1) begin
                    if ((^dut_flags === 1'bx) || (^dut_flags === 1'bz)) begin
                        if (xprop_viols < 10) $display("[XPROP] cyc=%0d dut_flags=%b", k, dut_flags);
                        xprop_viols = xprop_viols + 1;
                    end
                    if (dut_flags !== exp_flags) begin
                        if (ctrl_mismatches < 10)
                            $display("[CTRL_MISMATCH] cyc=%0d got=%09x exp=%09x xor=%09x",
                                     k, dut_flags, exp_flags, dut_flags ^ exp_flags);
                        ctrl_mismatches = ctrl_mismatches + 1;
                    end
                    if (hbm_cmd_valid && (hbm_cmd_addr !== exp_hbm_addr)) begin
                        if (ctrl_mismatches < 10)
                            $display("[ADDR_MISMATCH] cyc=%0d got=%07x exp=%07x", k, hbm_cmd_addr, exp_hbm_addr);
                        ctrl_mismatches = ctrl_mismatches + 1;
                    end
                    if (host_rdata_valid && host_rdata_ready && (host_rdata !== exp_host_rdata)) begin
                        if (data_mismatches < 10)
                            $display("[RDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k, host_rdata, exp_host_rdata);
                        data_mismatches = data_mismatches + 1;
                    end
                    if (hbm_wdata_valid && hbm_wdata_ready && (hbm_wdata !== exp_hbm_wdata)) begin
                        if (data_mismatches < 10)
                            $display("[WDATA_MISMATCH] cyc=%0d got=%064x exp=%064x", k, hbm_wdata, exp_hbm_wdata);
                        data_mismatches = data_mismatches + 1;
                    end
                end
            end
        end
        $display("STAGE2_REPLAY_SUMMARY cycles=%0d ctrl_mismatches=%0d data_mismatches=%0d xprop_viols=%0d",
                 n_cycles, ctrl_mismatches, data_mismatches, xprop_viols);
        $finish;
    end
endmodule
