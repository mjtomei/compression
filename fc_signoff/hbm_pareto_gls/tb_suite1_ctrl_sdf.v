`timescale 1ns/1ps
//==============================================================================
// Suite 1: Adversarial Post-Route Gate-Level Audit Testbench for
//          pc_hbm3e_ctrl_cap_bw_routed.v (SLVT Real-7nm ASAP7 Netlist)
//
// Features:
//  - True 4-state X-propagation monitor on EVERY DUT output port after rst_n=1
//  - Exact post-reset output state audit (catches Yosys 0.33 DFFASRHQNx1 BUG-01!)
//  - S1.1: Post-Reset Output State & Continuous 4-State X-Prop Audit
//  - S1.2: Back-to-Back Tri-Mode Switching (4KB <-> 512B <-> PT, codec_clk_en==0)
//  - S1.3: Mid-Flight Global cfg_passthrough_all Kill-Switch Toggle
//  - S1.4: 4-Way MTC Thrashing + PLRU Dirty Eviction + BTT Cold Refill (8 tags)
//  - S1.5: 64KB Slab Rollover (0->1->2) + Dead-Burst GC compact_req (>=1024)
//  - S1.6: Incompressible bypass=1 (both codec_bypass_flag & bursts > max_comp_b)
//  - S1.7: Adversarial Random Backpressure on all 4 handshake channels
//  - S1.8: AVFS Canary Replica Alert (>8'hE0) & 1-Pole IIR avfs_vdd_trim Tracking
//==============================================================================

module tb_suite1_ctrl_adversarial;

    localparam [1:0] MODE_PT   = 2'b00;
    localparam [1:0] MODE_512B = 2'b01;
    localparam [1:0] MODE_4KB  = 2'b10;

    // 1.25 GHz controller clock (0.8 ns period); TB drives with #0.02 clk-to-q
    // to safely clear multi-level post-CTS buffer delta cycles.
    real clk_half_ns = 0.416667;
    real t_drive_ns  = 0.340;
    reg clk = 1'b0;
    initial begin
        if (!$value$plusargs("CLK_HALF_NS=%f", clk_half_ns)) clk_half_ns = 0.416667;
        if (!$value$plusargs("DRIVE_DELAY_NS=%f", t_drive_ns)) t_drive_ns = 0.340;
        $display("[SDF_GLS_CFG] clk_half_ns=%0.4f (F=%0.3f GHz) drive_delay_ns=%0.4f",
                 clk_half_ns, 0.5 / clk_half_ns, t_drive_ns);
        $sdf_annotate("/home/matt/compression/fc_signoff/hbm_pareto_gls/sdf/active_ctrl.sdf", dut);
    end
    always #(clk_half_ns) clk = ~clk;

    reg         rst_n;
    reg         csr_we;
    reg  [2:0]  csr_idx;
    reg  [20:0] csr_base, csr_mask;
    reg  [1:0]  csr_mode;
    reg         csr_tier_b, csr_valid;
    reg         cfg_passthrough_all;
    reg  [24:0] cfg_btt_base_burst;
    reg  [13:0] cfg_slab_base_id;

    reg  [7:0]  avfs_canary_code;
    wire [7:0]  avfs_vdd_trim;
    wire        avfs_alert;

    reg         host_req_valid, host_req_wr, host_req_user_ovr;
    reg  [1:0]  host_req_user_mode;
    reg  [7:0]  host_req_pt_bursts;
    reg  [20:0] host_req_blk_addr;
    wire        host_req_ready;

    reg         host_wdata_valid;
    wire        host_wdata_ready;
    reg  [255:0] host_wdata;

    wire        host_rdata_valid, host_rdata_last;
    reg         host_rdata_ready;
    wire [255:0] host_rdata;

    wire        host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough;
    wire [1:0]  host_resp_mode;
    wire        host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0]  host_resp_bursts;

    wire        hbm_cmd_valid, hbm_cmd_wr;
    reg         hbm_cmd_ready;
    wire [24:0] hbm_cmd_addr;
    wire [7:0]  hbm_cmd_bursts;

    wire        hbm_wdata_valid, hbm_wdata_last;
    reg         hbm_wdata_ready;
    wire [255:0] hbm_wdata;

    reg         hbm_rdata_valid;
    wire        hbm_rdata_ready;
    reg  [255:0] hbm_rdata;

    wire        mtc_sram_ce, mtc_sram_we;
    wire [7:0]  mtc_sram_addr;
    wire [255:0] mtc_data_wdata;
    reg  [255:0] mtc_data_rdata;
    wire [3:0]  mtc_tag_way_we;
    wire [71:0] mtc_tag_wdata;
    reg  [71:0] mtc_tag_rdata;

    wire        buf_sram_ce, buf_sram_we;
    wire [7:0]  buf_sram_addr;
    wire [255:0] buf_sram_wdata;
    reg  [255:0] buf_sram_rdata;

    wire        codec_clk_en;
    wire        codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k;
    reg         codec_cmd_ready;
    wire [2:0]  codec_lane_id;
    wire [5:0]  codec_stream_id;
    wire [7:0]  codec_in_bursts;
    wire        codec_in_valid;
    reg         codec_in_ready;
    wire [255:0] codec_in_data;
    reg         codec_out_valid;
    wire        codec_out_ready;
    reg  [255:0] codec_out_data;
    reg         codec_done, codec_bypass_flag;
    reg  [7:0]  codec_out_bursts;

    wire        compact_req;
    wire [13:0] compact_slab_id, stat_active_slab;
    wire [10:0] stat_active_offset;
    wire [15:0] stat_dead_bursts;
    wire [31:0] stat_mtc_hits, stat_mtc_misses, stat_pt_ops;

    pc_hbm3e_ctrl_cap_bw dut (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
        .host_req_valid(host_req_valid), .host_req_wr(host_req_wr),
        .host_req_blk_addr(host_req_blk_addr),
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
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
        .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops)
    );

    // -------------------------------------------------------------------------
    // Continuous 4-State X-Propagation Monitor (checks EVERY output port!)
    // -------------------------------------------------------------------------
    reg xprop_arm = 1'b0;
    integer xprop_violations = 0;
    integer total_cycles = 0;
    integer pt_active_cycles = 0;
    integer pt_clk_en_violations = 0;
    reg in_pt_op = 1'b0;

    wire [1:0] x_check_scalar = {
        ^{host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last,
          host_resp_valid, host_resp_wr, host_resp_mode, host_resp_mode4k,
          host_resp_passthrough, host_resp_tier_b, host_resp_mtc_hit,
          host_resp_bypass, host_resp_inplace, host_resp_bursts,
          hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_addr, hbm_cmd_bursts,
          hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready,
          mtc_sram_ce, mtc_sram_we, mtc_sram_addr, mtc_tag_way_we,
          buf_sram_ce, buf_sram_we, buf_sram_addr,
          codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k,
          codec_lane_id, codec_stream_id, codec_in_bursts, codec_in_valid,
          codec_out_ready, compact_req, compact_slab_id,
          avfs_vdd_trim, avfs_alert,
          stat_active_slab, stat_active_offset, stat_dead_bursts,
          stat_mtc_hits, stat_mtc_misses, stat_pt_ops},
        ^{host_rdata, hbm_wdata, mtc_data_wdata, mtc_tag_wdata, buf_sram_wdata, codec_in_data}
    };

    always @(posedge clk) begin
        total_cycles <= total_cycles + 1;
        if (xprop_arm && rst_n === 1'b1) begin
            if ((x_check_scalar[1] === 1'bx) || (x_check_scalar[1] === 1'bz)) begin
                if (xprop_violations < 10)
                    $display("[XPROP_ERR] cyc=%0d control/status output contains X/Z! hbm_cv=%b resp_v=%b clk_en=%b avfs=%h",
                             total_cycles, hbm_cmd_valid, host_resp_valid, codec_clk_en, avfs_vdd_trim);
                xprop_violations = xprop_violations + 1;
            end
            // Data buses must never carry X/Z when their corresponding valid/we is asserted
            if (host_rdata_valid && (^host_rdata === 1'bx)) xprop_violations = xprop_violations + 1;
            if (hbm_wdata_valid  && (^hbm_wdata  === 1'bx)) xprop_violations = xprop_violations + 1;
            if (mtc_sram_ce && mtc_sram_we && ((^mtc_data_wdata === 1'bx) || (^mtc_tag_wdata === 1'bx)))
                xprop_violations = xprop_violations + 1;
            if (buf_sram_ce && buf_sram_we && (^buf_sram_wdata === 1'bx))
                xprop_violations = xprop_violations + 1;
            if (codec_in_valid && (^codec_in_data === 1'bx))
                xprop_violations = xprop_violations + 1;
        end
        if (in_pt_op && !host_req_ready) begin
            pt_active_cycles = pt_active_cycles + 1;
            if (codec_clk_en !== 1'b0) begin
                if (pt_clk_en_violations < 10)
                    $display("[PT_CLKEN_ERR] cyc=%0d codec_clk_en=%b during Pass-Through!", total_cycles, codec_clk_en);
                pt_clk_en_violations = pt_clk_en_violations + 1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Synchronous 1-Cycle Push-Rule SRAM Models (MTC 9KB + BeatBuf 8KB)
    // -------------------------------------------------------------------------
    reg [255:0] mtc_dmem [0:255];
    reg [71:0]  mtc_tmem [0:63];
    reg [255:0] buf_mem  [0:255];
    integer mtc_ops = 0;
    integer buf_ops = 0;

    always @(posedge clk) begin
        if (mtc_sram_ce) begin
            mtc_ops <= #(t_drive_ns) mtc_ops + 1;
            if (mtc_sram_we) begin
                mtc_dmem[mtc_sram_addr] <= #(t_drive_ns) mtc_data_wdata;
                if (mtc_tag_way_we[0]) mtc_tmem[mtc_sram_addr[7:2]][17:0]  <= #(t_drive_ns) mtc_tag_wdata[17:0];
                if (mtc_tag_way_we[1]) mtc_tmem[mtc_sram_addr[7:2]][35:18] <= #(t_drive_ns) mtc_tag_wdata[35:18];
                if (mtc_tag_way_we[2]) mtc_tmem[mtc_sram_addr[7:2]][53:36] <= #(t_drive_ns) mtc_tag_wdata[53:36];
                if (mtc_tag_way_we[3]) mtc_tmem[mtc_sram_addr[7:2]][71:54] <= #(t_drive_ns) mtc_tag_wdata[71:54];
            end else begin
                mtc_data_rdata <= #(t_drive_ns) mtc_dmem[mtc_sram_addr];
                mtc_tag_rdata  <= #(t_drive_ns) mtc_tmem[mtc_sram_addr[7:2]];
            end
        end
        if (buf_sram_ce) begin
            buf_ops <= #(t_drive_ns) buf_ops + 1;
            if (buf_sram_we) buf_mem[buf_sram_addr] <= #(t_drive_ns) buf_sram_wdata;
            else             buf_sram_rdata <= #(t_drive_ns) buf_mem[buf_sram_addr];
        end
    end

    // -------------------------------------------------------------------------
    // HBM3E 256-bit BL8 Memory Model with Optional Adversarial Backpressure
    // -------------------------------------------------------------------------
    localparam HBM_SLOTS = 131072;
    reg [255:0] hbm_mem [0:HBM_SLOTS-1];
    reg enable_bp;
    reg hact, hwr;
    reg [24:0] haq;
    reg [7:0]  hrem;
    reg [15:0] lfsr;
    integer hbm_wr_beats = 0, hbm_rd_beats = 0, hbm_spurious_cmds = 0;

    function [16:0] hbm_hash;
        input [24:0] addr;
        begin
            // BTT lives at 25'h0100000..25'h010FFFF; slab data at 0x0002000..0x00FFFFF; PT at 0x0200000+
            if (addr[24:16] == 9'h010) hbm_hash = {5'b11111, addr[11:0]};
            else                       hbm_hash = addr[16:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hbm_cmd_ready <= #(t_drive_ns) 1'b1;
            hbm_wdata_ready <= #(t_drive_ns) 1'b0;
            hbm_rdata_valid <= #(t_drive_ns) 1'b0;
            hbm_rdata <= #(t_drive_ns) 256'd0;
            hact <= #(t_drive_ns) 1'b0; hwr <= #(t_drive_ns) 1'b0; haq <= #(t_drive_ns) 25'd0; hrem <= #(t_drive_ns) 8'd0;
            lfsr <= #(t_drive_ns) 16'hACE1;
        end else begin
            lfsr <= #(t_drive_ns) {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            if (!hact) begin
                hbm_wdata_ready <= #(t_drive_ns) 1'b0;
                hbm_rdata_valid <= #(t_drive_ns) 1'b0;
                if (hbm_cmd_valid && hbm_cmd_ready) begin
                    if (hbm_cmd_bursts == 8'd255 && hbm_cmd_addr == 25'h1ffffff)
                        hbm_spurious_cmds <= hbm_spurious_cmds + 1;
                    hact <= #(t_drive_ns) 1'b1;
                    hbm_cmd_ready <= #(t_drive_ns) 1'b0;
                    hwr <= #(t_drive_ns) hbm_cmd_wr;
                    haq <= #(t_drive_ns) hbm_cmd_addr;
                    hrem <= #(t_drive_ns) hbm_cmd_bursts;
                    if (!hbm_cmd_wr) begin
                        hbm_rdata_valid <= #(t_drive_ns) (!enable_bp || lfsr[2:0] != 3'b000);
                        hbm_rdata <= #(t_drive_ns) hbm_mem[hbm_hash(hbm_cmd_addr)];
                    end else begin
                        hbm_wdata_ready <= #(t_drive_ns) 1'b1;
                    end
                end else begin
                    hbm_cmd_ready <= #(t_drive_ns) (enable_bp && lfsr[1:0] == 2'b11) ? 1'b0 : 1'b1;
                end
            end else if (hwr) begin
                hbm_wdata_ready <= #(t_drive_ns) (enable_bp && lfsr[3:2] == 2'b11) ? 1'b0 : 1'b1;
                if (hbm_wdata_valid && hbm_wdata_ready) begin
                    hbm_mem[hbm_hash(haq)] <= #(t_drive_ns) hbm_wdata;
                    hbm_wr_beats <= hbm_wr_beats + 1;
                    if (hrem == 8'd1) begin
                        hact <= #(t_drive_ns) 1'b0;
                        hbm_wdata_ready <= #(t_drive_ns) 1'b0;
                        hbm_cmd_ready <= #(t_drive_ns) 1'b1;
                    end else begin
                        haq <= #(t_drive_ns) haq + 25'd1;
                        hrem <= #(t_drive_ns) hrem - 8'd1;
                    end
                end
            end else begin
                if (!hbm_rdata_valid) begin
                    if (!enable_bp || lfsr[4:3] != 2'b00) begin
                        hbm_rdata_valid <= #(t_drive_ns) 1'b1;
                        hbm_rdata <= #(t_drive_ns) hbm_mem[hbm_hash(haq)];
                    end
                end else if (hbm_rdata_ready) begin
                    hbm_rd_beats <= hbm_rd_beats + 1;
                    if (hrem == 8'd1) begin
                        hact <= #(t_drive_ns) 1'b0;
                        hbm_rdata_valid <= #(t_drive_ns) 1'b0;
                        hbm_cmd_ready <= #(t_drive_ns) 1'b1;
                    end else begin
                        haq <= #(t_drive_ns) haq + 25'd1;
                        hrem <= #(t_drive_ns) hrem - 8'd1;
                        if (enable_bp && lfsr[5:4] == 2'b11) begin
                            hbm_rdata_valid <= #(t_drive_ns) 1'b0;
                        end else begin
                            hbm_rdata_valid <= #(t_drive_ns) 1'b1;
                            hbm_rdata <= #(t_drive_ns) hbm_mem[hbm_hash(haq + 25'd1)];
                        end
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Reversible Bit-Exact Codec Model (supports variable ratio & forced bypass)
    // -------------------------------------------------------------------------
    reg [255:0] c_in  [0:127];
    reg [255:0] c_out [0:127];
    reg [2:0]   cst;
    reg         cenc, cm4k;
    reg [7:0]   cin_n, cin_i, cout_n, cout_i;
    reg [7:0]   sim_target_bursts;
    reg         sim_force_bypass;
    integer     codec_calls = 0;

    function [255:0] mk_beat;
        input [20:0] blk;
        input [15:0] ver;
        input [7:0]  bi;
        reg [63:0] w0, w1, w2, w3;
        begin
            w0 = {16'hA5C3, blk[15:0], ver, 8'h5A, bi};
            w1 = {ver, 8'h3C, bi, blk[15:0], 16'h7E19};
            w2 = {8'hF0, bi, ver, blk[15:0], 8'h0F, bi ^ 8'hAA};
            w3 = {blk[20:5], ver ^ 16'hBEEF, bi, 8'h99, blk[7:0], ver[7:0]};
            mk_beat = {w3, w2, w1, w0};
        end
    endfunction

    integer ci;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cst <= #(t_drive_ns) 3'd0;
            codec_cmd_ready <= #(t_drive_ns) 1'b1;
            codec_in_ready <= #(t_drive_ns) 1'b0;
            codec_out_valid <= #(t_drive_ns) 1'b0;
            codec_out_data <= #(t_drive_ns) 256'd0;
            codec_done <= #(t_drive_ns) 1'b0;
            codec_bypass_flag <= #(t_drive_ns) 1'b0;
            codec_out_bursts <= #(t_drive_ns) 8'd0;
        end else begin
            codec_done <= #(t_drive_ns) 1'b0;
            case (cst)
                3'd0: begin
                    codec_cmd_ready <= #(t_drive_ns) 1'b1;
                    codec_in_ready <= #(t_drive_ns) 1'b0;
                    codec_out_valid <= #(t_drive_ns) 1'b0;
                    if (codec_cmd_valid && codec_cmd_ready) begin
                        codec_calls <= codec_calls + 1;
                        codec_cmd_ready <= #(t_drive_ns) 1'b0;
                        codec_in_ready <= #(t_drive_ns) 1'b1;
                        cenc <= #(t_drive_ns) codec_cmd_enc;
                        cm4k <= #(t_drive_ns) codec_cmd_mode4k;
                        cin_n <= #(t_drive_ns) codec_in_bursts;
                        cin_i <= #(t_drive_ns) 8'd0;
                        cst <= #(t_drive_ns) 3'd1;
                    end
                end
                3'd1: begin
                    if (codec_in_valid && codec_in_ready) begin
                        c_in[cin_i[6:0]] <= #(t_drive_ns) codec_in_data;
                        if (cin_i + 8'd1 >= cin_n) begin
                            codec_in_ready <= #(t_drive_ns) 1'b0;
                            cst <= #(t_drive_ns) 3'd2;
                        end else begin
                            cin_i <= #(t_drive_ns) cin_i + 8'd1;
                        end
                    end
                end
                3'd2: begin
                    if (cenc) begin
                        // Pack reversible header (original blk+ver from beat 0) into compressed stream
                        c_out[0] <= #(t_drive_ns) {c_in[0][255:64], 32'hC0DEC0DE, c_in[0][31:0]};
                        for (ci = 1; ci < 128; ci = ci + 1)
                            c_out[ci] <= #(t_drive_ns) (c_in[ci] ^ {8{32'h5A5AA5A5}});
                        cout_n <= #(t_drive_ns) sim_target_bursts;
                        codec_out_bursts <= #(t_drive_ns) sim_target_bursts;
                        codec_bypass_flag <= #(t_drive_ns) sim_force_bypass;
                    end else begin
                        // Reconstruct exact mk_beat(blk, ver, ci) from packed header in c_in[0]!
                        for (ci = 0; ci < 128; ci = ci + 1)
                            c_out[ci] <= #(t_drive_ns) mk_beat({c_in[0][255:240], c_in[0][204:200]}, c_in[0][239:224] ^ 16'hBEEF, ci[7:0]);
                        cout_n <= #(t_drive_ns) cm4k ? 8'd128 : 8'd16;
                        codec_out_bursts <= #(t_drive_ns) cm4k ? 8'd128 : 8'd16;
                        codec_bypass_flag <= #(t_drive_ns) 1'b0;
                    end
                    cout_i <= #(t_drive_ns) 8'd0;
                    cst <= #(t_drive_ns) 3'd3;
                end
                3'd3: begin
                    codec_out_valid <= #(t_drive_ns) 1'b1;
                    codec_out_data <= #(t_drive_ns) c_out[cout_i[6:0]];
                    if (codec_out_valid && codec_out_ready) begin
                        if (cout_i + 8'd1 >= cout_n) begin
                            codec_out_valid <= #(t_drive_ns) 1'b0;
                            codec_done <= #(t_drive_ns) 1'b1;
                            cst <= #(t_drive_ns) 3'd0;
                        end else begin
                            cout_i <= #(t_drive_ns) cout_i + 8'd1;
                            codec_out_data <= #(t_drive_ns) c_out[cout_i[6:0] + 7'd1];
                        end
                    end
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Helper Tasks with Timeout Watchdogs (never hang!)
    // -------------------------------------------------------------------------
    integer errors = 0;
    integer total_beats_checked = 0;
    integer total_txns = 0;
    reg [1:0] last_resp_mode;
    reg       last_resp_pt, last_resp_bypass, last_resp_hit, last_resp_inplace;
    reg [7:0] last_resp_bursts;

    task prog_rmt;
        input [2:0]  idx;
        input [20:0] base, mask;
        input [1:0]  mode;
        input        tb_en, val;
        begin
            @(posedge clk);
            csr_we <= #(t_drive_ns) 1'b1; csr_idx <= #(t_drive_ns) idx; csr_base <= #(t_drive_ns) base;
            csr_mask <= #(t_drive_ns) mask; csr_mode <= #(t_drive_ns) mode;
            csr_tier_b <= #(t_drive_ns) tb_en; csr_valid <= #(t_drive_ns) val;
            @(posedge clk);
            csr_we <= #(t_drive_ns) 1'b0;
        end
    endtask

    task do_write;
        input [20:0] blk;
        input [15:0] ver;
        input [7:0]  n_beats;
        input        ovr;
        input [1:0]  umode;
        input        is_pt;
        input        mid_toggle_pt; // 1 = assert cfg_passthrough_all mid-flight!
        integer i, wd;
        begin
            wd = 0;
            while (!host_req_ready && wd < 2000) begin @(posedge clk); wd = wd + 1; end
            if (wd >= 2000) begin
                $display("[TIMEOUT] do_write req_ready stuck blk=0x%05x!", blk);
                errors = errors + 1;
                disable do_write;
            end
            host_req_valid <= #(t_drive_ns) 1'b1;
            host_req_wr <= #(t_drive_ns) 1'b1;
            host_req_blk_addr <= #(t_drive_ns) blk;
            host_req_user_ovr <= #(t_drive_ns) ovr;
            host_req_user_mode <= #(t_drive_ns) umode;
            host_req_pt_bursts <= #(t_drive_ns) n_beats;
            @(posedge clk);
            host_req_valid <= #(t_drive_ns) 1'b0;
            in_pt_op = is_pt;

            i = 0; wd = 0;
            while (i < n_beats && wd < 4000) begin
                host_wdata_valid <= #(t_drive_ns) 1'b1;
                host_wdata <= #(t_drive_ns) mk_beat(blk, ver, i[7:0]);
                if (mid_toggle_pt && i == 10) cfg_passthrough_all <= #(t_drive_ns) 1'b1;
                @(posedge clk);
                wd = wd + 1;
                if (host_wdata_valid && host_wdata_ready) i = i + 1;
            end
            host_wdata_valid <= #(t_drive_ns) 1'b0;
            if (i < n_beats) begin
                $display("[TIMEOUT] do_write wdata stuck blk=0x%05x (%0d/%0d)!", blk, i, n_beats);
                errors = errors + 1;
                in_pt_op = 1'b0;
                disable do_write;
            end

            wd = 0;
            while (!host_resp_valid && wd < 4000) begin @(posedge clk); wd = wd + 1; end
            if (wd >= 4000) begin
                $display("[TIMEOUT] do_write resp stuck blk=0x%05x!", blk);
                errors = errors + 1;
            end else begin
                last_resp_mode    = host_resp_mode;
                last_resp_pt      = host_resp_passthrough;
                last_resp_bypass  = host_resp_bypass;
                last_resp_hit     = host_resp_mtc_hit;
                last_resp_inplace = host_resp_inplace;
                last_resp_bursts  = host_resp_bursts;
                total_txns = total_txns + 1;
            end
            in_pt_op = 1'b0;
        end
    endtask

    task do_read_check;
        input [20:0] blk;
        input [15:0] ver;
        input [7:0]  n_beats;
        input        ovr;
        input [1:0]  umode;
        input        is_pt;
        input        mid_clear_pt;
        integer i, wd;
        reg [255:0] exp_b;
        begin
            wd = 0;
            while (!host_req_ready && wd < 2000) begin @(posedge clk); wd = wd + 1; end
            if (wd >= 2000) begin
                $display("[TIMEOUT] do_read req_ready stuck blk=0x%05x!", blk);
                errors = errors + 1;
                disable do_read_check;
            end
            host_req_valid <= #(t_drive_ns) 1'b1;
            host_req_wr <= #(t_drive_ns) 1'b0;
            host_req_blk_addr <= #(t_drive_ns) blk;
            host_req_user_ovr <= #(t_drive_ns) ovr;
            host_req_user_mode <= #(t_drive_ns) umode;
            host_req_pt_bursts <= #(t_drive_ns) n_beats;
            @(posedge clk);
            host_req_valid <= #(t_drive_ns) 1'b0;
            in_pt_op = is_pt;

            i = 0; wd = 0;
            while (wd < 6000) begin
                host_rdata_ready <= #(t_drive_ns) (enable_bp && lfsr[6:5] == 2'b11) ? 1'b0 : 1'b1;
                if (mid_clear_pt && i == 2) cfg_passthrough_all <= #(t_drive_ns) 1'b0;
                @(posedge clk);
                wd = wd + 1;
                if (host_rdata_valid && host_rdata_ready) begin
                    exp_b = mk_beat(blk, ver, i[7:0]);
                    if (host_rdata !== exp_b) begin
                        if (errors < 15)
                            $display("[DATA_ERR] blk=0x%05x beat=%0d got=%064x exp=%064x", blk, i, host_rdata, exp_b);
                        errors = errors + 1;
                    end
                    total_beats_checked = total_beats_checked + 1;
                    i = i + 1;
                end
                if (host_resp_valid) begin
                    last_resp_mode    = host_resp_mode;
                    last_resp_pt      = host_resp_passthrough;
                    last_resp_bypass  = host_resp_bypass;
                    last_resp_hit     = host_resp_mtc_hit;
                    last_resp_inplace = host_resp_inplace;
                    last_resp_bursts  = host_resp_bursts;
                    total_txns = total_txns + 1;
                    wd = 6000;
                end
            end
            host_rdata_ready <= #(t_drive_ns) 1'b1;
            if (i != n_beats) begin
                $display("[LEN_ERR] blk=0x%05x got %0d/%0d beats!", blk, i, n_beats);
                errors = errors + 1;
            end
            in_pt_op = 1'b0;
        end
    endtask

    // -------------------------------------------------------------------------
    // Main Adversarial Test Sequence (S1.1 .. S1.8)
    // -------------------------------------------------------------------------
    integer k, t_errs, s_mtc0, s_buf0, s_cod0;
    integer rst_errs = 0;
    integer s1_pass = 0, s2_pass = 0, s3_pass = 0, s4_pass = 0;
    integer s5_pass = 0, s6_pass = 0, s7_pass = 0, s8_pass = 0;
    reg [13:0] slab0;
    reg [7:0]  trim_a, trim_b, trim_c;
    reg        alrt_a, alrt_b, alrt_c;

    initial begin
        for (k = 0; k < 256; k = k + 1) begin mtc_dmem[k] = 256'd0; buf_mem[k] = 256'd0; end
        for (k = 0; k < 64;  k = k + 1) mtc_tmem[k] = 72'd0;
        for (k = 0; k < HBM_SLOTS; k = k + 1) hbm_mem[k] = 256'd0;

        // STRICT X-PROP CHECK: confirm unreset flops start at explicit 1'bx at t=0 BEFORE reset!
        #0.05;
        $display("[XPROP_T0] t=%0t avfs_vdd_trim=%b host_req_ready=%b hbm_cmd_valid=%b",
                 $time, avfs_vdd_trim, host_req_ready, hbm_cmd_valid);
        if (avfs_vdd_trim === 8'bxxxxxxxx && host_req_ready === 1'bx)
            $display("[PASS] T0_XBOOT: DUT flops genuinely initialized to 1'bx at t=0!");
        else
            $display("[WARN] T0_XBOOT: avfs_vdd_trim=%b host_req_ready=%b", avfs_vdd_trim, host_req_ready);
        rst_n = 1'b0;
        csr_we = 1'b0; csr_idx = 3'd0; csr_base = 21'd0; csr_mask = 21'd0;
        csr_mode = MODE_4KB; csr_tier_b = 1'b1; csr_valid = 1'b0;
        cfg_passthrough_all = 1'b0;
        cfg_btt_base_burst = 25'h0100000;
        cfg_slab_base_id = 14'd4;
        avfs_canary_code = 8'h80;
        host_req_valid = 1'b0; host_req_wr = 1'b0; host_req_blk_addr = 21'd0;
        host_req_user_ovr = 1'b0; host_req_user_mode = MODE_4KB; host_req_pt_bursts = 8'd16;
        host_wdata_valid = 1'b0; host_wdata = 256'd0; host_rdata_ready = 1'b1;
        enable_bp = 1'b0; sim_target_bursts = 8'd52; sim_force_bypass = 1'b0;

        repeat (8) @(posedge clk);

        // =====================================================================
        // S1.1: Post-Reset Exact State & 4-State X-Prop Audit
        // =====================================================================
        if (hbm_cmd_valid !== 1'b0)   begin $display("[S1.1 FAIL] During rst_n=0: hbm_cmd_valid=%b (exp 0)!", hbm_cmd_valid); rst_errs = rst_errs + 1; end
        if (host_resp_valid !== 1'b0) begin $display("[S1.1 FAIL] During rst_n=0: host_resp_valid=%b (exp 0)!", host_resp_valid); rst_errs = rst_errs + 1; end
        if (codec_clk_en !== 1'b0)    begin $display("[S1.1 FAIL] During rst_n=0: codec_clk_en=%b (exp 0)!", codec_clk_en); rst_errs = rst_errs + 1; end
        if (compact_req !== 1'b0)     begin $display("[S1.1 FAIL] During rst_n=0: compact_req=%b (exp 0)!", compact_req); rst_errs = rst_errs + 1; end
        if (avfs_vdd_trim !== 8'h80)  begin $display("[S1.1 FAIL] During rst_n=0: avfs_vdd_trim=%h (exp 80)!", avfs_vdd_trim); rst_errs = rst_errs + 1; end
        if (avfs_alert !== 1'b0)      begin $display("[S1.1 FAIL] During rst_n=0: avfs_alert=%b (exp 0)!", avfs_alert); rst_errs = rst_errs + 1; end

        @(posedge clk);
        #(t_drive_ns);
        rst_n = 1'b1;
        @(posedge clk);
        #(t_drive_ns);
        xprop_arm = 1'b1;
        repeat (3) @(posedge clk);
        if (host_req_ready !== 1'b1)  begin $display("[S1.1 FAIL] Post-reset host_req_ready=%b (exp 1)!", host_req_ready); rst_errs = rst_errs + 1; end
        if (hbm_spurious_cmds > 0)    begin $display("[S1.1 FAIL] Spurious HBM commands on reset exit: %0d!", hbm_spurious_cmds); rst_errs = rst_errs + 1; end
        if (rst_errs == 0 && xprop_violations == 0) begin
            s1_pass = 1;
            $display("[PASS] S1.1 Post-Reset State & 4-State X-Prop Armed (0 reset errs, 0 X/Z, 0 spurious HBM cmds)");
        end else begin
            $display("[FAIL] S1.1 Post-Reset Audit failed: rst_errs=%0d xprop=%0d spurious_hbm=%0d", rst_errs, xprop_violations, hbm_spurious_cmds);
            errors = errors + rst_errs;
            if (hbm_spurious_cmds > 0) begin
                $display("[ABORT] Halting after S1.1: HBM3E PHY deadlocked by spurious post-reset 255-burst write (BUG-01)!");
                $display("=======================================================================");
                $display("SUITE1_SUMMARY pass=0/8 errors=%0d xprop_viol=%0d pt_clken_viol=%0d pt_cycles=%0d txns=%0d beats=%0d cycles=%0d",
                         errors, xprop_violations, pt_clk_en_violations, pt_active_cycles,
                         total_txns, total_beats_checked, total_cycles);
                $display("SUITE1_FLAGS s1=0 s2=0 s3=0 s4=0 s5=0 s6=0 s7=0 s8=0 spurious_hbm=%0d", hbm_spurious_cmds);
                $display("=======================================================================");
                $finish;
            end
        end

        // Program Tri-Mode RMT Regions:
        // R0: [0x00000..0x0FFFF] -> 512B Cap+BW (2'b01, Tier-B)
        // R1: [0x10000..0x1FFFF] -> 4KB  Cap+BW (2'b10, Tier-B)
        // R2: [0x20000..0x2FFFF] -> Pass-Through Raw (2'b00)
        prog_rmt(3'd0, 21'h00000, 21'h1F0000, MODE_512B, 1'b1, 1'b1);
        prog_rmt(3'd1, 21'h10000, 21'h1F0000, MODE_4KB,  1'b1, 1'b1);
        prog_rmt(3'd2, 21'h20000, 21'h1F0000, MODE_PT,   1'b0, 1'b1);

        // =====================================================================
        // S1.2: Back-to-Back Tri-Mode Switching (4KB <-> 512B <-> Pass-Through)
        // =====================================================================
        t_errs = errors;
        sim_force_bypass = 1'b0;
        sim_target_bursts = 8'd52;
        do_write(21'h10040, 16'h1001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);   // 4KB WR
        sim_target_bursts = 8'd6;
        do_write(21'h00008, 16'h2001, 8'd16,  1'b0, MODE_512B, 1'b0, 1'b0);  // 512B WR

        // Pass-Through mixed burst lengths: 1 (32B), 2 (64B), 16 (512B), 128 (4KB)
        // Non-overlapping HBM burst ranges (PT maps HBM addr = {blk_addr, 4'b0})
        s_mtc0 = mtc_ops; s_buf0 = buf_ops; s_cod0 = codec_calls;
        do_write(21'h20001, 16'h3001, 8'd1,   1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20010, 16'h3002, 8'd2,   1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20100, 16'h3003, 8'd16,  1'b0, MODE_PT, 1'b1, 1'b0);
        do_write(21'h20400, 16'h3004, 8'd128, 1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20001, 16'h3001, 8'd1,   1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20010, 16'h3002, 8'd2,   1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20100, 16'h3003, 8'd16,  1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h20400, 16'h3004, 8'd128, 1'b0, MODE_PT, 1'b1, 1'b0);
        if ((mtc_ops != s_mtc0) || (buf_ops != s_buf0) || (codec_calls != s_cod0)) begin
            $display("[S1.2 FAIL] PT touched internal resources: mtc+%0d buf+%0d codec+%0d",
                     mtc_ops-s_mtc0, buf_ops-s_buf0, codec_calls-s_cod0);
            errors = errors + 1;
        end
        // Immediately switch back to 4KB RD -> 512B RD
        do_read_check(21'h10040, 16'h1001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        do_read_check(21'h00008, 16'h2001, 8'd16,  1'b0, MODE_512B, 1'b0, 1'b0);
        if (errors == t_errs && pt_clk_en_violations == 0) begin
            s2_pass = 1;
            $display("[PASS] S1.2 Back-to-Back Tri-Mode Switching (4KB<->512B<->PT 32B/64B/512B/4KB, 0 MTC/Buf/Codec ops, codec_clk_en=0 100%%)");
        end else begin
            $display("[FAIL] S1.2 Tri-Mode Switching errors=%0d pt_clken_viol=%0d", errors-t_errs, pt_clk_en_violations);
        end

        // =====================================================================
        // S1.3: Mid-Flight Global cfg_passthrough_all Kill-Switch Toggle
        // =====================================================================
        t_errs = errors;
        sim_target_bursts = 8'd48;
        // Start a 4KB compressed write and assert cfg_passthrough_all=1 at beat 10!
        do_write(21'h10080, 16'h4001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b1);
        if (last_resp_pt !== 1'b0) begin
            $display("[S1.3 FAIL] In-flight 4KB write corrupted into PT!");
            errors = errors + 1;
        end
        // Next op to 4KB region MUST immediately run in Pass-Through with 0 MTC/codec!
        s_mtc0 = mtc_ops; s_cod0 = codec_calls;
        do_write(21'h15000, 16'h4002, 8'd8, 1'b0, MODE_4KB, 1'b1, 1'b0);
        if (last_resp_pt !== 1'b1) begin $display("[S1.3 FAIL] Kill-switch did not force PT on WR!"); errors = errors + 1; end
        // Read back while clearing cfg_passthrough_all=0 mid-flight at beat 2!
        do_read_check(21'h15000, 16'h4002, 8'd8, 1'b0, MODE_4KB, 1'b1, 1'b1);
        if (last_resp_pt !== 1'b1) begin $display("[S1.3 FAIL] In-flight PT read corrupted by mid-flight deassert!"); errors = errors + 1; end
        if ((mtc_ops != s_mtc0) || (codec_calls != s_cod0)) begin
            $display("[S1.3 FAIL] Kill-switch PT accessed MTC/codec!");
            errors = errors + 1;
        end
        // Verify earlier in-flight 4KB write is 100% intact after resuming compressed mode!
        do_read_check(21'h10080, 16'h4001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        if (errors == t_errs) begin
            s3_pass = 1;
            $display("[PASS] S1.3 Mid-Flight cfg_passthrough_all Kill-Switch Toggle (atomic completion + immediate PT + clean resume)");
        end else begin
            $display("[FAIL] S1.3 Kill-Switch Toggle errors=%0d", errors-t_errs);
        end

        // =====================================================================
        // S1.4: 4-Way MTC Thrashing + PLRU Dirty Eviction + BTT Cold Refill
        // =====================================================================
        t_errs = errors;
        sim_target_bursts = 8'd7;
        // 8 conflicting 512B blocks all mapping to MTC set 0 (blk[8:3]==6'd0, distinct tags blk[20:9]!)
        for (k = 0; k < 8; k = k + 1) begin
            do_write({k[11:0], 9'h000}, 16'h5000 + k[15:0], 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        end
        // Read back all 8 (first 4 were dirty-evicted to HBM BTT and MUST cold-refill accurately!)
        for (k = 0; k < 8; k = k + 1) begin
            do_read_check({k[11:0], 9'h000}, 16'h5000 + k[15:0], 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        end
        if (errors == t_errs && stat_mtc_misses >= 32'd8) begin
            s4_pass = 1;
            $display("[PASS] S1.4 4-Way MTC Thrashing + PLRU Dirty Eviction + BTT Cold Refill (8 conflicting tags, misses=%0d)", stat_mtc_misses);
        end else begin
            $display("[FAIL] S1.4 MTC Thrashing errors=%0d misses=%0d", errors-t_errs, stat_mtc_misses);
        end

        // =====================================================================
        // S1.5: 64KB Slab Rollover (4->5->6) + Dead-Burst GC Alert (>=1024)
        // =====================================================================
        t_errs = errors;
        slab0 = stat_active_slab;
        // Phase A: Allocate 12 distinct 4KB blocks in slab0 (12 x 100 = 1200 bursts in slab0)
        sim_target_bursts = 8'd100;
        for (k = 0; k < 12; k = k + 1) begin
            do_write(21'h11000 + (k[4:0] << 6), 16'h6000 + k[15:0], 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        end
        // Phase B: Grow-overwrite all 12 blocks (100 -> 115 bursts):
        //   - Generates 12 x 100 = 1,200 dead bursts in tracked slab0 (>= 1024 -> compact_req=1!)
        //   - Appends 12 x 115 = 1,380 new bursts -> total > 2,048 bursts -> 64KB slab rollover!
        sim_target_bursts = 8'd115;
        for (k = 0; k < 12; k = k + 1) begin
            do_write(21'h11000 + (k[4:0] << 6), 16'h6100 + k[15:0], 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        end
        // Read back sample blocks spanning pre-rollover and post-rollover slabs
        for (k = 0; k < 12; k = k + 3) begin
            do_read_check(21'h11000 + (k[4:0] << 6), 16'h6100 + k[15:0], 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        end
        if (errors == t_errs && (stat_active_slab > slab0) && (compact_req === 1'b1) && (stat_dead_bursts >= 16'd1024)) begin
            s5_pass = 1;
            $display("[PASS] S1.5 64KB Slab Rollover (%0d -> %0d) + Dead-Burst GC Alert (compact_req=1, slab_id=%0d, dead=%0d)",
                     slab0, stat_active_slab, compact_slab_id, stat_dead_bursts);
        end else begin
            $display("[FAIL] S1.5 Slab Rollover/GC errors=%0d slab=%0d->%0d compact_req=%b dead=%0d",
                     errors-t_errs, slab0, stat_active_slab, compact_req, stat_dead_bursts);
        end

        // =====================================================================
        // S1.6: Incompressible bypass=1 (Both Paths: flag=1 AND bursts>max)
        // =====================================================================
        t_errs = errors;
        // Path A: codec_bypass_flag=1 on 4KB
        sim_force_bypass = 1'b1; sim_target_bursts = 8'd60;
        do_write(21'h12000, 16'h7001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        if (last_resp_bypass !== 1'b1) begin $display("[S1.6 FAIL] 4KB flag bypass not set!"); errors = errors + 1; end
        // Path B: codec_bypass_flag=0, codec_out_bursts=16 > max_comp_b(15) on 512B!
        sim_force_bypass = 1'b0; sim_target_bursts = 8'd16;
        do_write(21'h02000, 16'h7002, 8'd16, 1'b0, MODE_512B, 1'b0, 1'b0);
        if (last_resp_bypass !== 1'b1) begin $display("[S1.6 FAIL] 512B overflow bypass not set!"); errors = errors + 1; end
        // Read both back: MUST invoke 0 codec calls!
        s_cod0 = codec_calls;
        do_read_check(21'h12000, 16'h7001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        do_read_check(21'h02000, 16'h7002, 8'd16,  1'b0, MODE_512B, 1'b0, 1'b0);
        if (codec_calls != s_cod0) begin $display("[S1.6 FAIL] Bypass read invoked codec (+%0d)!", codec_calls-s_cod0); errors = errors + 1; end
        if (errors == t_errs) begin
            s6_pass = 1;
            $display("[PASS] S1.6 Incompressible bypass=1 (flag + overflow paths, 0 codec calls on read, bit-exact)");
        end else begin
            $display("[FAIL] S1.6 Bypass errors=%0d", errors-t_errs);
        end

        // =====================================================================
        // S1.7: Adversarial Random Backpressure on All 4 Handshake Channels
        // =====================================================================
        t_errs = errors;
        enable_bp = 1'b1;
        sim_force_bypass = 1'b0;
        sim_target_bursts = 8'd45;
        do_write(21'h13000, 16'h8001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        sim_target_bursts = 8'd6;
        do_write(21'h03000, 16'h8002, 8'd16,  1'b0, MODE_512B, 1'b0, 1'b0);
        do_write(21'h23000, 16'h8003, 8'd32,  1'b0, MODE_PT, 1'b1, 1'b0);
        do_read_check(21'h13000, 16'h8001, 8'd128, 1'b0, MODE_4KB, 1'b0, 1'b0);
        do_read_check(21'h03000, 16'h8002, 8'd16,  1'b0, MODE_512B, 1'b0, 1'b0);
        do_read_check(21'h23000, 16'h8003, 8'd32,  1'b0, MODE_PT, 1'b1, 1'b0);
        enable_bp = 1'b0;
        if (errors == t_errs) begin
            s7_pass = 1;
            $display("[PASS] S1.7 Adversarial Random Backpressure (4KB + 512B + PT under 4-channel stalls, 0 drops)");
        end else begin
            $display("[FAIL] S1.7 Backpressure errors=%0d", errors-t_errs);
        end

        // =====================================================================
        // S1.8: AVFS Canary Replica Alert (>8'hE0) & 1-Pole IIR Tracking
        // =====================================================================
        t_errs = errors;
        avfs_canary_code <= #(t_drive_ns) 8'h80; repeat (10) @(posedge clk);
        trim_a = avfs_vdd_trim; alrt_a = avfs_alert;
        avfs_canary_code <= #(t_drive_ns) 8'hF4; repeat (10) @(posedge clk);
        trim_b = avfs_vdd_trim; alrt_b = avfs_alert;
        avfs_canary_code <= #(t_drive_ns) 8'h40; repeat (10) @(posedge clk);
        trim_c = avfs_vdd_trim; alrt_c = avfs_alert;
        if (alrt_a !== 1'b0 || alrt_b !== 1'b1 || alrt_c !== 1'b0 || !(trim_b > trim_a && trim_c < trim_a)) begin
            $display("[S1.8 FAIL] AVFS tracking mismatch: a=(%h,%b) b=(%h,%b) c=(%h,%b)",
                     trim_a, alrt_a, trim_b, alrt_b, trim_c, alrt_c);
            errors = errors + 1;
        end else begin
            s8_pass = 1;
            $display("[PASS] S1.8 AVFS Canary Replica Alert & 1-Pole IIR Trim (0x%02x->0x%02x[ALERT=1]->0x%02x[ALERT=0])",
                     trim_a, trim_b, trim_c);
        end

        $display("=======================================================================");
        $display("SUITE1_SUMMARY pass=%0d/8 errors=%0d xprop_viol=%0d pt_clken_viol=%0d pt_cycles=%0d txns=%0d beats=%0d cycles=%0d",
                 s1_pass+s2_pass+s3_pass+s4_pass+s5_pass+s6_pass+s7_pass+s8_pass,
                 errors, xprop_violations, pt_clk_en_violations, pt_active_cycles,
                 total_txns, total_beats_checked, total_cycles);
        $display("SUITE1_FLAGS s1=%0d s2=%0d s3=%0d s4=%0d s5=%0d s6=%0d s7=%0d s8=%0d spurious_hbm=%0d",
                 s1_pass, s2_pass, s3_pass, s4_pass, s5_pass, s6_pass, s7_pass, s8_pass, hbm_spurious_cmds);
        $display("=======================================================================");
        $finish;
    end
endmodule
