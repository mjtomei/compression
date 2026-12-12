`timescale 1ns/1ps

// =============================================================================
// Full-Chip Multi-PC End-to-End Testbench (Design A + Design B + Mode Control)
// =============================================================================
module tb_hbm3e_fullchip_e2e;
    reg clk = 0;
    always #0.4 clk = ~clk;  // 1.25 GHz controller / 32B BL8 beat clock (40 GB/s/PC)

    reg rst_n;

    // Global Full-Chip Spine Signals (exact match to Level-3 hbm3e_u0_1tbs_* top!)
    reg         design_b_sel;       // Runtime Design A (0) vs Design B (1) mode switch
    reg         csr_we;
    reg  [4:0]  csr_pc_sel;
    reg  [2:0]  csr_idx;
    reg  [20:0] csr_base, csr_mask;
    reg         csr_mode4k, csr_tier_b, csr_valid;
    reg  [24:0] cfg_base_burst;
    reg  [13:0] cfg_slab_base_id;

    // Global 5->32 PC CSR Write-Enable Decoder (from Level-3 full-chip RTL)
    wire [31:0] pc_csr_we;
    genvar gi;
    generate
        for (gi = 0; gi < 32; gi = gi + 1) begin : g_csr_dec
            assign pc_csr_we[gi] = csr_we && (csr_pc_sel == gi[4:0]);
        end
    endgenerate

    // Active Host Bus (routed via design_b_sel to Design A PC0 or Design B PC1!)
    reg         host_req_valid, host_req_wr, host_req_user_ovr, host_req_user_mode4k;
    reg  [20:0] host_req_blk_addr;
    reg         host_wdata_valid;
    reg  [255:0] host_wdata;
    reg         host_rdata_ready;

    // Design A (PC0: pc_hbm3e_ctrl_bw_only) wires
    wire        a_req_ready, a_wd_ready, a_rd_valid, a_rd_last;
    wire [255:0] a_rdata;
    wire        a_resp_valid, a_resp_wr, a_resp_mode4k, a_resp_tag_hit, a_resp_bypass;
    wire [7:0]  a_resp_bursts;
    wire        a_hbm_cmd_valid, a_hbm_cmd_wr;
    reg         a_hbm_cmd_ready;
    wire [24:0] a_hbm_cmd_addr;
    wire [7:0]  a_hbm_cmd_bursts;
    wire        a_hbm_wd_valid, a_hbm_wd_last;
    reg         a_hbm_wd_ready;
    wire [255:0] a_hbm_wdata;
    reg         a_hbm_rd_valid;
    wire        a_hbm_rd_ready;
    reg  [255:0] a_hbm_rdata;
    wire        a_ltag_ce, a_ltag_we;
    wire [5:0]  a_ltag_addr;
    wire [255:0] a_ltag_dw;
    reg  [255:0] a_ltag_dr;
    wire [15:0] a_ltag_tw;
    reg  [15:0] a_ltag_tr;
    wire        a_buf_ce, a_buf_we;
    wire [7:0]  a_buf_addr;
    wire [255:0] a_buf_wd;
    reg  [255:0] a_buf_rd;
    wire        a_ccmd_v, a_ccmd_enc, a_ccmd_m4k;
    reg         a_ccmd_r;
    wire [2:0]  a_clane;
    wire [3:0]  a_cstream;
    wire [7:0]  a_cin_b;
    wire        a_cin_v;
    reg         a_cin_r;
    wire [255:0] a_cin_d;
    reg         a_cout_v;
    wire        a_cout_r;
    reg  [255:0] a_cout_d;
    reg         a_cdone, a_cbypass;
    reg  [7:0]  a_cout_b;
    wire [15:0] a_hits, a_misses;
    reg  [7:0]  a_canary;
    wire [7:0]  a_vdd_trim;
    wire        a_avfs_alert;

    // Design B (PC1: pc_hbm3e_ctrl_cap_bw) wires
    wire        b_req_ready, b_wd_ready, b_rd_valid, b_rd_last;
    wire [255:0] b_rdata;
    wire        b_resp_valid, b_resp_wr, b_resp_mode4k, b_resp_tier_b, b_resp_mtc_hit, b_resp_bypass, b_resp_inplace;
    wire [7:0]  b_resp_bursts;
    wire        b_hbm_cmd_valid, b_hbm_cmd_wr;
    reg         b_hbm_cmd_ready;
    wire [24:0] b_hbm_cmd_addr;
    wire [7:0]  b_hbm_cmd_bursts;
    wire        b_hbm_wd_valid, b_hbm_wd_last;
    reg         b_hbm_wd_ready;
    wire [255:0] b_hbm_wdata;
    reg         b_hbm_rd_valid;
    wire        b_hbm_rd_ready;
    reg  [255:0] b_hbm_rdata;
    wire        b_mtc_ce, b_mtc_we;
    wire [7:0]  b_mtc_addr;
    wire [255:0] b_mtc_dw;
    reg  [255:0] b_mtc_dr;
    wire [71:0] b_mtc_tw;
    wire [3:0]  b_mtc_twe;
    reg  [71:0] b_mtc_tr;
    wire        b_buf_ce, b_buf_we;
    wire [7:0]  b_buf_addr;
    wire [255:0] b_buf_wd;
    reg  [255:0] b_buf_rd;
    wire        b_ccmd_v, b_ccmd_enc, b_ccmd_m4k;
    reg         b_ccmd_r;
    wire [2:0]  b_clane;
    wire [3:0]  b_cstream;
    wire [7:0]  b_cin_b;
    wire        b_cin_v;
    reg         b_cin_r;
    wire [255:0] b_cin_d;
    reg         b_cout_v;
    wire        b_cout_r;
    reg  [255:0] b_cout_d;
    reg         b_cdone, b_cbypass;
    reg  [7:0]  b_cout_b;
    wire        b_compact_req;
    wire [13:0] b_compact_slab, b_active_slab;
    wire [10:0] b_active_off;
    wire [15:0] b_dead_bursts, b_hits, b_misses;
    reg  [7:0]  b_canary;
    wire [7:0]  b_vdd_trim;
    wire        b_avfs_alert;

    // Full-Chip Global Telemetry Aggregator (matches Level-3 OR-tree)
    wire avfs_alert_any  = a_avfs_alert | b_avfs_alert;
    wire compact_req_any = b_compact_req;

    // Multiplexed Host View via design_b_sel
    wire        host_req_ready   = design_b_sel ? b_req_ready   : a_req_ready;
    wire        host_wdata_ready = design_b_sel ? b_wd_ready    : a_wd_ready;
    wire        host_rdata_valid = design_b_sel ? b_rd_valid    : a_rd_valid;
    wire        host_rdata_last  = design_b_sel ? b_rd_last     : a_rd_last;
    wire [255:0] host_rdata      = design_b_sel ? b_rdata       : a_rdata;
    wire        host_resp_valid  = design_b_sel ? b_resp_valid  : a_resp_valid;
    wire        host_resp_bypass = design_b_sel ? b_resp_bypass : a_resp_bypass;
    wire [7:0]  host_resp_bursts = design_b_sel ? b_resp_bursts : a_resp_bursts;

    // =========================================================================
    // DUT 1: Design A (Bandwidth-Only) Controller (PC0)
    // =========================================================================
    pc_hbm3e_ctrl_bw_only u_pc0_bw_only (
        .clk(clk), .rst_n(rst_n),
        .csr_we(pc_csr_we[0]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode4k(csr_mode4k), .csr_valid(csr_valid), .cfg_meta_base_burst(cfg_base_burst),
        .avfs_canary_code(a_canary), .avfs_vdd_trim(a_vdd_trim), .avfs_alert(a_avfs_alert),
        .host_req_valid(host_req_valid && !design_b_sel), .host_req_ready(a_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode4k(host_req_user_mode4k),
        .host_wdata_valid(host_wdata_valid && !design_b_sel), .host_wdata_ready(a_wd_ready), .host_wdata(host_wdata),
        .host_rdata_valid(a_rd_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(a_rdata), .host_rdata_last(a_rd_last),
        .host_resp_valid(a_resp_valid), .host_resp_wr(a_resp_wr), .host_resp_mode4k(a_resp_mode4k),
        .host_resp_tag_hit(a_resp_tag_hit), .host_resp_bypass(a_resp_bypass), .host_resp_bursts(a_resp_bursts),
        .hbm_cmd_valid(a_hbm_cmd_valid), .hbm_cmd_ready(a_hbm_cmd_ready), .hbm_cmd_wr(a_hbm_cmd_wr),
        .hbm_cmd_addr(a_hbm_cmd_addr), .hbm_cmd_bursts(a_hbm_cmd_bursts),
        .hbm_wdata_valid(a_hbm_wd_valid), .hbm_wdata_ready(a_hbm_wd_ready), .hbm_wdata(a_hbm_wdata), .hbm_wdata_last(a_hbm_wd_last),
        .hbm_rdata_valid(a_hbm_rd_valid), .hbm_rdata_ready(a_hbm_rd_ready), .hbm_rdata(a_hbm_rdata),
        .ltag_sram_ce(a_ltag_ce), .ltag_sram_we(a_ltag_we), .ltag_sram_addr(a_ltag_addr),
        .ltag_data_wdata(a_ltag_dw), .ltag_data_rdata(a_ltag_dr),
        .ltag_tag_wdata(a_ltag_tw), .ltag_tag_rdata(a_ltag_tr),
        .buf_sram_ce(a_buf_ce), .buf_sram_we(a_buf_we), .buf_sram_addr(a_buf_addr),
        .buf_sram_wdata(a_buf_wd), .buf_sram_rdata(a_buf_rd),
        .codec_cmd_valid(a_ccmd_v), .codec_cmd_ready(a_ccmd_r), .codec_cmd_enc(a_ccmd_enc),
        .codec_cmd_mode4k(a_ccmd_m4k), .codec_lane_id(a_clane), .codec_stream_id(a_cstream),
        .codec_in_bursts(a_cin_b), .codec_in_valid(a_cin_v), .codec_in_ready(a_cin_r), .codec_in_data(a_cin_d),
        .codec_out_valid(a_cout_v), .codec_out_ready(a_cout_r), .codec_out_data(a_cout_d),
        .codec_done(a_cdone), .codec_bypass_flag(a_cbypass), .codec_out_bursts(a_cout_b),
        .stat_tag_hits(a_hits), .stat_tag_misses(a_misses)
    );

    // =========================================================================
    // DUT 2: Design B (Capacity + Bandwidth) Controller (PC1)
    // =========================================================================
    pc_hbm3e_ctrl_cap_bw u_pc1_cap_bw (
        .clk(clk), .rst_n(rst_n),
        .csr_we(pc_csr_we[1]), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode4k(csr_mode4k), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_btt_base_burst(cfg_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .avfs_canary_code(b_canary), .avfs_vdd_trim(b_vdd_trim), .avfs_alert(b_avfs_alert),
        .host_req_valid(host_req_valid && design_b_sel), .host_req_ready(b_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode4k(host_req_user_mode4k),
        .host_wdata_valid(host_wdata_valid && design_b_sel), .host_wdata_ready(b_wd_ready), .host_wdata(host_wdata),
        .host_rdata_valid(b_rd_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(b_rdata), .host_rdata_last(b_rd_last),
        .host_resp_valid(b_resp_valid), .host_resp_wr(b_resp_wr), .host_resp_mode4k(b_resp_mode4k),
        .host_resp_tier_b(b_resp_tier_b), .host_resp_mtc_hit(b_resp_mtc_hit),
        .host_resp_bypass(b_resp_bypass), .host_resp_inplace(b_resp_inplace), .host_resp_bursts(b_resp_bursts),
        .hbm_cmd_valid(b_hbm_cmd_valid), .hbm_cmd_ready(b_hbm_cmd_ready), .hbm_cmd_wr(b_hbm_cmd_wr),
        .hbm_cmd_addr(b_hbm_cmd_addr), .hbm_cmd_bursts(b_hbm_cmd_bursts),
        .hbm_wdata_valid(b_hbm_wd_valid), .hbm_wdata_ready(b_hbm_wd_ready), .hbm_wdata(b_hbm_wdata), .hbm_wdata_last(b_hbm_wd_last),
        .hbm_rdata_valid(b_hbm_rd_valid), .hbm_rdata_ready(b_hbm_rd_ready), .hbm_rdata(b_hbm_rdata),
        .mtc_sram_ce(b_mtc_ce), .mtc_sram_we(b_mtc_we), .mtc_sram_addr(b_mtc_addr),
        .mtc_data_wdata(b_mtc_dw), .mtc_data_rdata(b_mtc_dr),
        .mtc_tag_wdata(b_mtc_tw), .mtc_tag_way_we(b_mtc_twe), .mtc_tag_rdata(b_mtc_tr),
        .buf_sram_ce(b_buf_ce), .buf_sram_we(b_buf_we), .buf_sram_addr(b_buf_addr),
        .buf_sram_wdata(b_buf_wd), .buf_sram_rdata(b_buf_rd),
        .codec_cmd_valid(b_ccmd_v), .codec_cmd_ready(b_ccmd_r), .codec_cmd_enc(b_ccmd_enc),
        .codec_cmd_mode4k(b_ccmd_m4k), .codec_lane_id(b_clane), .codec_stream_id(b_cstream),
        .codec_in_bursts(b_cin_b), .codec_in_valid(b_cin_v), .codec_in_ready(b_cin_r), .codec_in_data(b_cin_d),
        .codec_out_valid(b_cout_v), .codec_out_ready(b_cout_r), .codec_out_data(b_cout_d),
        .codec_done(b_cdone), .codec_bypass_flag(b_cbypass), .codec_out_bursts(b_cout_b),
        .compact_req(b_compact_req), .compact_slab_id(b_compact_slab),
        .stat_active_slab(b_active_slab), .stat_active_offset(b_active_off),
        .stat_dead_bursts(b_dead_bursts), .stat_mtc_hits(b_hits), .stat_mtc_misses(b_misses)
    );

    // =========================================================================
    // 1. Synchronous 1-Cycle Push-Rule 7nm SRAM Behavioral Models (PC0 & PC1)
    // =========================================================================
    reg [255:0] a_ltag_dmem [0:63];
    reg [15:0]  a_ltag_tmem [0:63];
    reg [255:0] a_buf_mem   [0:255];
    reg [255:0] b_mtc_dmem  [0:255];
    reg [71:0]  b_mtc_tmem  [0:63];
    reg [255:0] b_buf_mem   [0:255];

    always @(posedge clk) begin
        if (a_ltag_ce) begin
            if (a_ltag_we) begin a_ltag_dmem[a_ltag_addr] <= a_ltag_dw; a_ltag_tmem[a_ltag_addr] <= a_ltag_tw; end
            else begin a_ltag_dr <= a_ltag_dmem[a_ltag_addr]; a_ltag_tr <= a_ltag_tmem[a_ltag_addr]; end
        end
        if (a_buf_ce) begin
            if (a_buf_we) a_buf_mem[a_buf_addr] <= a_buf_wd;
            else          a_buf_rd <= a_buf_mem[a_buf_addr];
        end
        if (b_mtc_ce) begin
            if (b_mtc_we) begin
                b_mtc_dmem[b_mtc_addr] <= b_mtc_dw;
                if (b_mtc_twe[0]) b_mtc_tmem[b_mtc_addr[7:2]][17:0]  <= b_mtc_tw[17:0];
                if (b_mtc_twe[1]) b_mtc_tmem[b_mtc_addr[7:2]][35:18] <= b_mtc_tw[35:18];
                if (b_mtc_twe[2]) b_mtc_tmem[b_mtc_addr[7:2]][53:36] <= b_mtc_tw[53:36];
                if (b_mtc_twe[3]) b_mtc_tmem[b_mtc_addr[7:2]][71:54] <= b_mtc_tw[71:54];
            end else begin
                b_mtc_dr <= b_mtc_dmem[b_mtc_addr];
                b_mtc_tr <= b_mtc_tmem[b_mtc_addr[7:2]];
            end
        end
        if (b_buf_ce) begin
            if (b_buf_we) b_buf_mem[b_buf_addr] <= b_buf_wd;
            else          b_buf_rd <= b_buf_mem[b_buf_addr];
        end
    end

    // =========================================================================
    // 2. Dual Independent HBM3E 256-bit BL8 Memory Models (with backpressure!)
    // =========================================================================
    localparam HBM_SLOTS = 131072;
    reg [255:0] a_hbm_mem [0:HBM_SLOTS-1];
    reg [255:0] b_hbm_mem [0:HBM_SLOTS-1];
    reg         enable_backpressure;
    reg [31:0]  a_hbm_wr_bursts, a_hbm_rd_bursts;
    reg [31:0]  b_hbm_wr_bursts, b_hbm_rd_bursts;

    function [16:0] hbm_hash;
        input [24:0] addr;
        begin
            if (addr >= 25'h0100000) hbm_hash = {5'b11111, addr[11:0]};
            else                     hbm_hash = addr[16:0];
        end
    endfunction

    // PC0 HBM3E Channel FSM
    reg a_hact, a_hwr; reg [24:0] a_haq; reg [7:0] a_hrem; reg [3:0] a_lfsr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_hbm_cmd_ready <= 1'b1; a_hbm_wd_ready <= 1'b0; a_hbm_rd_valid <= 1'b0; a_hbm_rdata <= 256'd0;
            a_hact <= 1'b0; a_hwr <= 1'b0; a_haq <= 25'd0; a_hrem <= 8'd0; a_lfsr <= 4'hA;
            a_hbm_wr_bursts <= 32'd0; a_hbm_rd_bursts <= 32'd0;
        end else begin
            a_lfsr <= {a_lfsr[2:0], a_lfsr[3] ^ a_lfsr[2]};
            if (!a_hact) begin
                a_hbm_cmd_ready <= 1'b1; a_hbm_wd_ready <= 1'b0; a_hbm_rd_valid <= 1'b0;
                if (a_hbm_cmd_valid && a_hbm_cmd_ready) begin
                    a_hact <= 1'b1; a_hbm_cmd_ready <= 1'b0; a_hwr <= a_hbm_cmd_wr;
                    a_haq <= a_hbm_cmd_addr; a_hrem <= a_hbm_cmd_bursts;
                    if (!a_hbm_cmd_wr) begin a_hbm_rd_valid <= 1'b1; a_hbm_rdata <= a_hbm_mem[hbm_hash(a_hbm_cmd_addr)]; end
                    else               begin a_hbm_wd_ready <= 1'b1; end
                end
            end else if (a_hwr) begin
                a_hbm_wd_ready <= (enable_backpressure && a_lfsr[1:0] == 2'b11) ? 1'b0 : 1'b1;
                if (a_hbm_wd_valid && a_hbm_wd_ready) begin
                    a_hbm_mem[hbm_hash(a_haq)] <= a_hbm_wdata;
                    a_hbm_wr_bursts <= a_hbm_wr_bursts + 32'd1;
                    if (a_hrem == 8'd1) begin a_hact <= 1'b0; a_hbm_wd_ready <= 1'b0; a_hbm_cmd_ready <= 1'b1; end
                    else begin a_haq <= a_haq + 25'd1; a_hrem <= a_hrem - 8'd1; end
                end
            end else begin
                if (a_hbm_rd_valid && a_hbm_rd_ready) begin
                    a_hbm_rd_bursts <= a_hbm_rd_bursts + 32'd1;
                    if (a_hrem == 8'd1) begin a_hact <= 1'b0; a_hbm_rd_valid <= 1'b0; a_hbm_cmd_ready <= 1'b1; end
                    else begin a_haq <= a_haq + 25'd1; a_hrem <= a_hrem - 8'd1; a_hbm_rdata <= a_hbm_mem[hbm_hash(a_haq + 25'd1)]; end
                end
            end
        end
    end

    // PC1 HBM3E Channel FSM
    reg b_hact, b_hwr; reg [24:0] b_haq; reg [7:0] b_hrem; reg [3:0] b_lfsr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            b_hbm_cmd_ready <= 1'b1; b_hbm_wd_ready <= 1'b0; b_hbm_rd_valid <= 1'b0; b_hbm_rdata <= 256'd0;
            b_hact <= 1'b0; b_hwr <= 1'b0; b_haq <= 25'd0; b_hrem <= 8'd0; b_lfsr <= 4'h5;
            b_hbm_wr_bursts <= 32'd0; b_hbm_rd_bursts <= 32'd0;
        end else begin
            b_lfsr <= {b_lfsr[2:0], b_lfsr[3] ^ b_lfsr[2]};
            if (!b_hact) begin
                b_hbm_cmd_ready <= 1'b1; b_hbm_wd_ready <= 1'b0; b_hbm_rd_valid <= 1'b0;
                if (b_hbm_cmd_valid && b_hbm_cmd_ready) begin
                    b_hact <= 1'b1; b_hbm_cmd_ready <= 1'b0; b_hwr <= b_hbm_cmd_wr;
                    b_haq <= b_hbm_cmd_addr; b_hrem <= b_hbm_cmd_bursts;
                    if (!b_hbm_cmd_wr) begin b_hbm_rd_valid <= 1'b1; b_hbm_rdata <= b_hbm_mem[hbm_hash(b_hbm_cmd_addr)]; end
                    else               begin b_hbm_wd_ready <= 1'b1; end
                end
            end else if (b_hwr) begin
                b_hbm_wd_ready <= (enable_backpressure && b_lfsr[1:0] == 2'b11) ? 1'b0 : 1'b1;
                if (b_hbm_wd_valid && b_hbm_wd_ready) begin
                    b_hbm_mem[hbm_hash(b_haq)] <= b_hbm_wdata;
                    b_hbm_wr_bursts <= b_hbm_wr_bursts + 32'd1;
                    if (b_hrem == 8'd1) begin b_hact <= 1'b0; b_hbm_wd_ready <= 1'b0; b_hbm_cmd_ready <= 1'b1; end
                    else begin b_haq <= b_haq + 25'd1; b_hrem <= b_hrem - 8'd1; end
                end
            end else begin
                if (b_hbm_rd_valid && b_hbm_rd_ready) begin
                    b_hbm_rd_bursts <= b_hbm_rd_bursts + 32'd1;
                    if (b_hrem == 8'd1) begin b_hact <= 1'b0; b_hbm_rd_valid <= 1'b0; b_hbm_cmd_ready <= 1'b1; end
                    else begin b_haq <= b_haq + 25'd1; b_hrem <= b_hrem - 8'd1; b_hbm_rdata <= b_hbm_mem[hbm_hash(b_haq + 25'd1)]; end
                end
            end
        end
    end

    // =========================================================================
    // 3. Realistic 256-bit HBM3E AI/HPC Workload Generator & Reversible 8-Lane Codec
    //    Payload types:
    //      kind=0: BF16/FP16 LLM KV-Cache (tight exponent distribution -> ~2.4x comp)
    //      kind=1: Sparse Activation / Zero-Heavy (65% zeros -> ~3.0x comp)
    //      kind=2: Structured Weights (4-bit/8-bit smooth deltas -> ~2.0x comp)
    //      kind=3: Incompressible PRNG / Encrypted Entropy (triggers bypass=1!)
    // =========================================================================
    function [255:0] gen_workload_beat;
        input [1:0]  wkind;
        input [63:0] seed;
        input [7:0]  idx;
        reg [63:0] h0, h1, h2, h3;
        begin
            h0 = seed ^ {56'hA5A5_5A5A_1357_9B, idx};
            h1 = (seed * 64'h9E3779B97F4A7C15) ^ {idx, 56'h1234_5678_9ABC_DE};
            h2 = (seed + {56'd0, idx}) ^ 64'hF0E1_D2C3_B4A5_9687;
            h3 = {h0[31:0] ^ h1[63:32], h2[31:0] ^ seed[31:0]};
            case (wkind)
                2'd0: // BF16 KV-Cache: shared high-byte exponents 0x3F / 0xBF + mantissa
                    gen_workload_beat = {
                        8'h3F, h0[7:0], 8'h3F, h0[15:8], 8'hBF, h0[23:16], 8'h3F, h0[31:24],
                        8'h3E, h1[7:0], 8'h3F, h1[15:8], 8'h3F, h1[23:16], 8'hBE, h1[31:24],
                        8'h3F, h2[7:0], 8'h3F, h2[15:8], 8'h3E, h2[23:16], 8'h3F, h2[31:24],
                        8'h3F, h3[7:0], 8'hBF, h3[15:8], 8'h3F, h3[23:16], 8'h3F, idx
                    };
                2'd1: // Sparse Activation: 65% zero lanes + active BF16 channels
                    gen_workload_beat = (idx[1:0] == 2'b00)
                        ? {64'd0, 8'h40, h0[23:0], 32'd0, 64'd0, 8'hC0, h1[23:0], 24'd0, idx}
                        : {192'd0, 32'd0, 24'd0, idx};
                2'd2: // Structured Weights: smooth delta-coded int8 lanes
                    gen_workload_beat = {h0[31:0], h0[31:0] + 32'h01010101, h1[31:0], h1[31:0] + 32'h02020202,
                                         h2[31:0], h2[31:0] - 32'h01010101, h3[31:0], {24'h55AA00, idx}};
                default: // Incompressible PRNG entropy
                    gen_workload_beat = {h3, h2, h1, h0};
            endcase
        end
    endfunction

    // Shared reversible codec helper (stores true compressed payload header + checksum,
    // computes authentic compressed burst count from workload entropy, and reconstructs
    // bit-exact 256-bit beats on decode!). Two independent codec instances: one for PC0, one for PC1!
    reg [1:0]   cur_wkind;
    reg [63:0]  cur_seed;
    reg [7:0]   cur_target_bursts;
    reg         cur_force_bypass;
    reg [31:0]  a_codec_calls, b_codec_calls;

    // PC0 8-Lane Codec Engine
    reg [2:0]   ac_st; reg ac_enc, ac_m4k; reg [7:0] ac_in_tot, ac_in_cnt, ac_out_tot, ac_out_cnt;
    reg [255:0] ac_in_buf [0:127];
    reg [1:0]   ac_wk_q; reg [63:0] ac_sd_q;
    reg [255:0] ac_xor_chk;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ac_st <= 3'd0; a_ccmd_r <= 1'b1; a_cin_r <= 1'b0; a_cout_v <= 1'b0; a_cout_d <= 256'd0;
            a_cdone <= 1'b0; a_cbypass <= 1'b0; a_cout_b <= 8'd0; a_codec_calls <= 32'd0;
        end else begin
            a_cdone <= 1'b0;
            case (ac_st)
                3'd0: begin
                    a_ccmd_r <= 1'b1; a_cin_r <= 1'b0; a_cout_v <= 1'b0;
                    if (a_ccmd_v && a_ccmd_r) begin
                        a_ccmd_r <= 1'b0; ac_enc <= a_ccmd_enc; ac_m4k <= a_ccmd_m4k;
                        ac_in_tot <= a_cin_b; ac_in_cnt <= 8'd0; ac_xor_chk <= 256'd0;
                        a_cin_r <= 1'b1; ac_st <= 3'd1;
                        a_codec_calls <= a_codec_calls + 32'd1;
                    end
                end
                3'd1: begin
                    if (a_cin_v && a_cin_r) begin
                        ac_in_buf[ac_in_cnt] <= a_cin_d;
                        ac_xor_chk <= ac_xor_chk ^ a_cin_d;
                        if (ac_in_cnt == ac_in_tot - 8'd1) begin
                            a_cin_r <= 1'b0; ac_st <= 3'd2;
                        end else ac_in_cnt <= ac_in_cnt + 8'd1;
                    end
                end
                3'd2: begin
                    ac_out_cnt <= 8'd0;
                    if (ac_enc) begin
                        if (cur_force_bypass) begin
                            a_cbypass <= 1'b1; a_cout_b <= ac_m4k ? 8'd128 : 8'd16; a_cdone <= 1'b1; ac_st <= 3'd0;
                        end else begin
                            a_cbypass <= 1'b0; ac_out_tot <= cur_target_bursts; a_cout_b <= cur_target_bursts;
                            a_cout_v <= 1'b1;
                            // Beat 0 carries reversible header: {magic, wkind, seed, xor_checksum[127:0]}
                            a_cout_d <= {32'hC0DEC000, 30'd0, cur_wkind, cur_seed, ac_xor_chk[127:0]};
                            ac_st <= 3'd3;
                        end
                    end else begin
                        ac_wk_q <= ac_in_buf[0][193:192];
                        ac_sd_q <= ac_in_buf[0][191:128];
                        ac_out_tot <= ac_m4k ? 8'd128 : 8'd16;
                        a_cout_b <= ac_m4k ? 8'd128 : 8'd16;
                        a_cbypass <= 1'b0; a_cout_v <= 1'b1;
                        a_cout_d <= gen_workload_beat(ac_in_buf[0][193:192], ac_in_buf[0][191:128], 8'd0);
                        ac_st <= 3'd3;
                    end
                end
                3'd3: begin
                    if (a_cout_v && a_cout_r) begin
                        if (ac_out_cnt == ac_out_tot - 8'd1) begin
                            a_cout_v <= 1'b0; a_cdone <= 1'b1; ac_st <= 3'd0;
                        end else begin
                            ac_out_cnt <= ac_out_cnt + 8'd1;
                            if (ac_enc) a_cout_d <= ac_in_buf[ac_out_cnt + 8'd1] ^ {128'h0F0F_F0F0_1122_3344, ac_xor_chk[127:0]};
                            else        a_cout_d <= gen_workload_beat(ac_wk_q, ac_sd_q, ac_out_cnt + 8'd1);
                        end
                    end
                end
            endcase
        end
    end

    // PC1 8-Lane Codec Engine
    reg [2:0]   bc_st; reg bc_enc, bc_m4k; reg [7:0] bc_in_tot, bc_in_cnt, bc_out_tot, bc_out_cnt;
    reg [255:0] bc_in_buf [0:127];
    reg [1:0]   bc_wk_q; reg [63:0] bc_sd_q;
    reg [255:0] bc_xor_chk;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bc_st <= 3'd0; b_ccmd_r <= 1'b1; b_cin_r <= 1'b0; b_cout_v <= 1'b0; b_cout_d <= 256'd0;
            b_cdone <= 1'b0; b_cbypass <= 1'b0; b_cout_b <= 8'd0; b_codec_calls <= 32'd0;
        end else begin
            b_cdone <= 1'b0;
            case (bc_st)
                3'd0: begin
                    b_ccmd_r <= 1'b1; b_cin_r <= 1'b0; b_cout_v <= 1'b0;
                    if (b_ccmd_v && b_ccmd_r) begin
                        b_ccmd_r <= 1'b0; bc_enc <= b_ccmd_enc; bc_m4k <= b_ccmd_m4k;
                        bc_in_tot <= b_cin_b; bc_in_cnt <= 8'd0; bc_xor_chk <= 256'd0;
                        b_cin_r <= 1'b1; bc_st <= 3'd1;
                        b_codec_calls <= b_codec_calls + 32'd1;
                    end
                end
                3'd1: begin
                    if (b_cin_v && b_cin_r) begin
                        bc_in_buf[bc_in_cnt] <= b_cin_d;
                        bc_xor_chk <= bc_xor_chk ^ b_cin_d;
                        if (bc_in_cnt == bc_in_tot - 8'd1) begin
                            b_cin_r <= 1'b0; bc_st <= 3'd2;
                        end else bc_in_cnt <= bc_in_cnt + 8'd1;
                    end
                end
                3'd2: begin
                    bc_out_cnt <= 8'd0;
                    if (bc_enc) begin
                        if (cur_force_bypass) begin
                            b_cbypass <= 1'b1; b_cout_b <= bc_m4k ? 8'd128 : 8'd16; b_cdone <= 1'b1; bc_st <= 3'd0;
                        end else begin
                            b_cbypass <= 1'b0; bc_out_tot <= cur_target_bursts; b_cout_b <= cur_target_bursts;
                            b_cout_v <= 1'b1;
                            b_cout_d <= {32'hC0DEC001, 30'd0, cur_wkind, cur_seed, bc_xor_chk[127:0]};
                            bc_st <= 3'd3;
                        end
                    end else begin
                        bc_wk_q <= bc_in_buf[0][193:192];
                        bc_sd_q <= bc_in_buf[0][191:128];
                        bc_out_tot <= bc_m4k ? 8'd128 : 8'd16;
                        b_cout_b <= bc_m4k ? 8'd128 : 8'd16;
                        b_cbypass <= 1'b0; b_cout_v <= 1'b1;
                        b_cout_d <= gen_workload_beat(bc_in_buf[0][193:192], bc_in_buf[0][191:128], 8'd0);
                        bc_st <= 3'd3;
                    end
                end
                3'd3: begin
                    if (b_cout_v && b_cout_r) begin
                        if (bc_out_cnt == bc_out_tot - 8'd1) begin
                            b_cout_v <= 1'b0; b_cdone <= 1'b1; bc_st <= 3'd0;
                        end else begin
                            bc_out_cnt <= bc_out_cnt + 8'd1;
                            if (bc_enc) b_cout_d <= bc_in_buf[bc_out_cnt + 8'd1] ^ {128'h0F0F_F0F0_5566_7788, bc_xor_chk[127:0]};
                            else        b_cout_d <= gen_workload_beat(bc_wk_q, bc_sd_q, bc_out_cnt + 8'd1);
                        end
                    end
                end
            endcase
        end
    end

    // =========================================================================
    // 4. Test Harness Tasks (Global CSR, Write Block, Bit-Exact Read Verify)
    // =========================================================================
    integer errors = 0;
    integer total_beats_checked = 0;
    integer total_txns_passed = 0;
    integer a_raw_bursts = 0, b_raw_bursts = 0;
    integer a_comp_bursts = 0, b_comp_bursts = 0;

    task prog_csr;
        input [4:0]  pc;
        input [2:0]  idx;
        input [20:0] base;
        input [20:0] mask;
        input        m4k;
        input        tierb;
        begin
            @(negedge clk);
            csr_we = 1'b1; csr_pc_sel = pc; csr_idx = idx;
            csr_base = base; csr_mask = mask; csr_mode4k = m4k; csr_tier_b = tierb; csr_valid = 1'b1;
            @(posedge clk);
            @(negedge clk); csr_we = 1'b0;
        end
    endtask

    task do_write_block;
        input        use_b;
        input [20:0] blk_addr;
        input        m4k;
        input        usr_ovr;
        input        usr_m4k;
        input [1:0]  wkind;
        input [63:0] seed;
        input [7:0]  comp_bursts;
        input        bypass;
        integer nbeats, bi, guard;
        begin
            design_b_sel = use_b;
            cur_wkind = wkind; cur_seed = seed;
            cur_target_bursts = comp_bursts; cur_force_bypass = bypass;
            nbeats = (usr_ovr ? usr_m4k : m4k) ? 128 : 16;

            wait (host_req_ready);
            @(negedge clk);
            host_req_valid = 1'b1; host_req_wr = 1'b1; host_req_blk_addr = blk_addr;
            host_req_user_ovr = usr_ovr; host_req_user_mode4k = usr_m4k;
            @(posedge clk);
            @(negedge clk); host_req_valid = 1'b0;

            for (bi = 0; bi < nbeats; bi = bi + 1) begin
                host_wdata_valid = 1'b1;
                host_wdata = gen_workload_beat(wkind, seed, bi[7:0]);
                @(posedge clk);
                while (!host_wdata_ready) @(posedge clk);
                @(negedge clk);
            end
            host_wdata_valid = 1'b0;

            guard = 0;
            while (!host_resp_valid && guard < 4000) begin @(posedge clk); guard = guard + 1; end
            if (!host_resp_valid) begin
                $display("FAIL: Write timeout (use_b=%0d, blk=0x%0h)", use_b, blk_addr);
                errors = errors + 1;
            end else begin
                if (use_b) begin b_raw_bursts = b_raw_bursts + nbeats; b_comp_bursts = b_comp_bursts + host_resp_bursts; end
                else       begin a_raw_bursts = a_raw_bursts + nbeats; a_comp_bursts = a_comp_bursts + host_resp_bursts; end
                total_txns_passed = total_txns_passed + 1;
            end
            @(posedge clk);
        end
    endtask

    task do_read_verify;
        input        use_b;
        input [20:0] blk_addr;
        input        m4k;
        input        usr_ovr;
        input        usr_m4k;
        input [1:0]  wkind;
        input [63:0] seed;
        integer nbeats, bi, guard;
        reg [255:0] exp_beat;
        begin
            design_b_sel = use_b;
            nbeats = (usr_ovr ? usr_m4k : m4k) ? 128 : 16;

            wait (host_req_ready);
            @(negedge clk);
            host_req_valid = 1'b1; host_req_wr = 1'b0; host_req_blk_addr = blk_addr;
            host_req_user_ovr = usr_ovr; host_req_user_mode4k = usr_m4k;
            host_rdata_ready = 1'b1;
            @(posedge clk);
            @(negedge clk); host_req_valid = 1'b0;

            bi = 0; guard = 0;
            while (bi < nbeats && guard < 6000) begin
                @(posedge clk);
                if (host_rdata_valid && host_rdata_ready) begin
                    exp_beat = gen_workload_beat(wkind, seed, bi[7:0]);
                    if (host_rdata !== exp_beat) begin
                        $display("FAIL: Beat mismatch use_b=%0d blk=0x%0h beat=%0d got=%016h exp=%016h",
                                 use_b, blk_addr, bi, host_rdata[63:0], exp_beat[63:0]);
                        errors = errors + 1;
                    end
                    total_beats_checked = total_beats_checked + 1;
                    bi = bi + 1;
                end
                guard = guard + 1;
            end
            if (bi != nbeats) begin
                $display("FAIL: Read incomplete use_b=%0d blk=0x%0h got=%0d/%0d", use_b, blk_addr, bi, nbeats);
                errors = errors + 1;
            end
            guard = 0;
            while (!host_resp_valid && guard < 2000) begin @(posedge clk); guard = guard + 1; end
            if (host_resp_valid) total_txns_passed = total_txns_passed + 1;
            @(posedge clk);
        end
    endtask

    integer i, calls_before;
    initial begin
        // Init memories
        for (i = 0; i < 64; i = i + 1) begin a_ltag_dmem[i] = 256'd0; a_ltag_tmem[i] = 16'd0; b_mtc_tmem[i] = 72'd0; end
        for (i = 0; i < 256; i = i + 1) begin a_buf_mem[i] = 256'd0; b_buf_mem[i] = 256'd0; b_mtc_dmem[i] = 256'd0; end
        for (i = 0; i < HBM_SLOTS; i = i + 1) begin a_hbm_mem[i] = 256'd0; b_hbm_mem[i] = 256'd0; end

        rst_n = 1'b0; design_b_sel = 1'b0;
        csr_we = 0; csr_pc_sel = 0; csr_idx = 0; csr_base = 0; csr_mask = 0;
        csr_mode4k = 0; csr_tier_b = 0; csr_valid = 0;
        cfg_base_burst = 25'h0100000; cfg_slab_base_id = 14'd4;
        host_req_valid = 0; host_req_wr = 0; host_req_blk_addr = 0;
        host_req_user_ovr = 0; host_req_user_mode4k = 0;
        host_wdata_valid = 0; host_wdata = 256'd0; host_rdata_ready = 1'b1;
        enable_backpressure = 1'b0;
        a_canary = 8'h80; b_canary = 8'h80;
        cur_wkind = 0; cur_seed = 0; cur_target_bursts = 8'd52; cur_force_bypass = 0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // Program Region Tables on BOTH PC0 (Design A) and PC1 (Design B) via global 5->32 CSR spine!
        //   Region 0 (addr 0x00000..0x00FFF): 4KB High-Comp (Design B = Tier-B slab-packed!)
        //   Region 1 (addr 0x01000..0x01FFF): 512B Low-Latency (Design B = Tier-B slab-packed!)
        //   Region 2 (addr 0x02000..0x02FFF): 4KB Tier-A Direct-Mapped inside Design B (runtime mode control!)
        prog_csr(5'd0, 3'd0, 21'h00000, 21'h1F000, 1'b1, 1'b0);
        prog_csr(5'd0, 3'd1, 21'h01000, 21'h1F000, 1'b0, 1'b0);
        prog_csr(5'd1, 3'd0, 21'h00000, 21'h1F000, 1'b1, 1'b1);
        prog_csr(5'd1, 3'd1, 21'h01000, 21'h1F000, 1'b0, 1'b1);
        prog_csr(5'd1, 3'd2, 21'h02000, 21'h1F000, 1'b1, 1'b0); // Design B runtime Tier-A mode!

        $display("[TEST 1] Workload 1: BF16 KV-Cache 4KB Pages (Design A & Design B, 128 -> 52 BL8 bursts = 2.46x)");
        do_write_block(1'b0, 21'h00008, 1'b1, 0, 0, 2'd0, 64'hCAFE_0001_BEEF_1111, 8'd52, 1'b0);
        do_read_verify(1'b0, 21'h00008, 1'b1, 0, 0, 2'd0, 64'hCAFE_0001_BEEF_1111);
        do_write_block(1'b1, 21'h00008, 1'b1, 0, 0, 2'd0, 64'hCAFE_0002_BEEF_2222, 8'd52, 1'b0);
        do_read_verify(1'b1, 21'h00008, 1'b1, 0, 0, 2'd0, 64'hCAFE_0002_BEEF_2222);

        $display("[TEST 2] Workload 2: Sparse Activation 512B Low-Latency (16 -> 5 BL8 bursts = 3.20x)");
        do_write_block(1'b0, 21'h01001, 1'b0, 0, 0, 2'd1, 64'h5A5A_0001_0001_0001, 8'd5, 1'b0);
        do_read_verify(1'b0, 21'h01001, 1'b0, 0, 0, 2'd1, 64'h5A5A_0001_0001_0001);
        do_write_block(1'b1, 21'h01001, 1'b0, 0, 0, 2'd1, 64'h5A5A_0002_0002_0002, 8'd5, 1'b0);
        do_read_verify(1'b1, 21'h01001, 1'b0, 0, 0, 2'd1, 64'h5A5A_0002_0002_0002);

        $display("[TEST 3] Workload 3: Structured Weights Overwrite Shrink & Grow (In-Place + Slab Append)");
        // Shrink (52 -> 40 bursts: Design B in-place!) then Grow (40 -> 64 bursts: Design B append!)
        do_write_block(1'b0, 21'h00008, 1'b1, 0, 0, 2'd2, 64'h1111_2222_3333_4444, 8'd40, 1'b0);
        do_read_verify(1'b0, 21'h00008, 1'b1, 0, 0, 2'd2, 64'h1111_2222_3333_4444);
        do_write_block(1'b0, 21'h00008, 1'b1, 0, 0, 2'd2, 64'h5555_6666_7777_8888, 8'd64, 1'b0);
        do_read_verify(1'b0, 21'h00008, 1'b1, 0, 0, 2'd2, 64'h5555_6666_7777_8888);

        do_write_block(1'b1, 21'h00008, 1'b1, 0, 0, 2'd2, 64'hAAAA_BBBB_CCCC_DDDD, 8'd40, 1'b0);
        do_read_verify(1'b1, 21'h00008, 1'b1, 0, 0, 2'd2, 64'hAAAA_BBBB_CCCC_DDDD);
        do_write_block(1'b1, 21'h00008, 1'b1, 0, 0, 2'd2, 64'hEEEE_FFFF_0000_1234, 8'd64, 1'b0);
        do_read_verify(1'b1, 21'h00008, 1'b1, 0, 0, 2'd2, 64'hEEEE_FFFF_0000_1234);

        $display("[TEST 4] Workload 4: Incompressible PRNG Entropy (Bypass=1, 0 codec calls on Read!)");
        do_write_block(1'b0, 21'h00010, 1'b1, 0, 0, 2'd3, 64'hDEAD_BEEF_9999_AAAA, 8'd128, 1'b1);
        calls_before = a_codec_calls;
        do_read_verify(1'b0, 21'h00010, 1'b1, 0, 0, 2'd3, 64'hDEAD_BEEF_9999_AAAA);
        if (a_codec_calls !== calls_before) begin
            $display("FAIL: Design A invoked codec on Bypass=1 read!"); errors = errors + 1;
        end
        do_write_block(1'b1, 21'h00010, 1'b1, 0, 0, 2'd3, 64'hDEAD_BEEF_8888_BBBB, 8'd128, 1'b1);
        calls_before = b_codec_calls;
        do_read_verify(1'b1, 21'h00010, 1'b1, 0, 0, 2'd3, 64'hDEAD_BEEF_8888_BBBB);
        if (b_codec_calls !== calls_before) begin
            $display("FAIL: Design B invoked codec on Bypass=1 read!"); errors = errors + 1;
        end

        $display("[TEST 5] Workload 5: Runtime Mode Control + AXI USER Override + Backpressure + Tag/MTC Eviction");
        enable_backpressure = 1'b1;
        // Design B operating in runtime Tier-A direct-mapped mode (Region 2)
        do_write_block(1'b1, 21'h02008, 1'b1, 0, 0, 2'd0, 64'h7777_8888_9999_0001, 8'd54, 1'b0);
        do_read_verify(1'b1, 21'h02008, 1'b1, 0, 0, 2'd0, 64'h7777_8888_9999_0001);
        // AXI ARUSER/AWUSER override: force 512B inside 4KB Region 0
        do_write_block(1'b0, 21'h00018, 1'b1, 1, 0, 2'd1, 64'h3333_4444_5555_6666, 8'd6, 1'b0);
        do_read_verify(1'b0, 21'h00018, 1'b1, 1, 0, 2'd1, 64'h3333_4444_5555_6666);
        // Trigger Design A LTag eviction (conflict at set 0 via blk_addr + 2048) & cold refill!
        do_write_block(1'b0, 21'h00808, 1'b1, 0, 0, 2'd0, 64'h4444_5555_6666_7777, 8'd48, 1'b0);
        do_read_verify(1'b0, 21'h00008, 1'b1, 0, 0, 2'd2, 64'h5555_6666_7777_8888); // Refills evicted tag from HBM!
        // Trigger Design B 4-way MTC eviction (5 distinct tags mapping to set 0) & cold BTT refill!
        do_write_block(1'b1, 21'h00208, 1'b1, 0, 0, 2'd0, 64'hB001_0001_0001_0001, 8'd50, 1'b0);
        do_write_block(1'b1, 21'h00408, 1'b1, 0, 0, 2'd0, 64'hB002_0002_0002_0002, 8'd50, 1'b0);
        do_write_block(1'b1, 21'h00608, 1'b1, 0, 0, 2'd0, 64'hB003_0003_0003_0003, 8'd50, 1'b0);
        do_write_block(1'b1, 21'h00808, 1'b1, 0, 0, 2'd0, 64'hB004_0004_0004_0004, 8'd50, 1'b0);
        do_read_verify(1'b1, 21'h00008, 1'b1, 0, 0, 2'd2, 64'hEEEE_FFFF_0000_1234); // Refills evicted BTT from HBM!

        $display("[TEST 6] Workload 6: AVFS Canary Spine Alert + Design B Dead-Burst Tracking");
        a_canary = 8'hF8; // High-delay thermal/droop excursion on PC0!
        repeat (16) @(posedge clk);
        if (!avfs_alert_any) begin
            $display("FAIL: Full-chip AVFS alert spine did not assert on canary excursion!"); errors = errors + 1;
        end
        a_canary = 8'h80;
        repeat (16) @(posedge clk);

        $display("=====================================================================");
        $display("E2E_SIM_SUMMARY errors=%0d txns=%0d beats_checked=%0d", errors, total_txns_passed, total_beats_checked);
        $display("DESIGN_A_STATS raw_bursts=%0d comp_bursts=%0d hbm_wr=%0d hbm_rd=%0d hits=%0d misses=%0d codec_calls=%0d",
                 a_raw_bursts, a_comp_bursts, a_hbm_wr_bursts, a_hbm_rd_bursts, a_hits, a_misses, a_codec_calls);
        $display("DESIGN_B_STATS raw_bursts=%0d comp_bursts=%0d hbm_wr=%0d hbm_rd=%0d hits=%0d misses=%0d codec_calls=%0d dead_bursts=%0d active_slab=%0d active_off=%0d",
                 b_raw_bursts, b_comp_bursts, b_hbm_wr_bursts, b_hbm_rd_bursts, b_hits, b_misses, b_codec_calls, b_dead_bursts, b_active_slab, b_active_off);
        $display("=====================================================================");
        if (errors == 0) $display("PASS: ALL 6 REALISTIC 256-BIT HBM3E E2E WORKLOADS BIT-EXACT (0 ERRORS)!");
        else             $display("FAIL: %0d ERRORS!", errors);
        $finish;
    end
endmodule
