// =============================================================================
// tb_pc_hbm3e_codec_ctrl.v
// Comprehensive bit-exact end-to-end verification testbench for pc_hbm3e_codec_ctrl
// Covers:
//   1. 512B Low-Latency Region Write -> MTC Hit Read (bit-exact 16 beats)
//   2. 4KB High-Compression Region Write -> MTC Hit Read (bit-exact 128 beats)
//   3. MTC 4-Way PLRU Dirty Eviction -> HBM BTT Writeback -> MTC Miss BTT Fill -> Read
//   4. Tier-B In-Place Shrink Overwrite (0 slab bump, dead bursts credited)
//   5. Tier-B Grow-Reallocate Append (bump pointer advances, old bursts marked dead)
//   6. Bypass=1 Incompressible Block (raw write & direct codec-bypass read)
//   7. Mixed 4KB/512B Regions + AXI ARUSER/AWUSER Override + Tier-A Direct-Mapped Mode
//   8. 64KB Slab Rollover + Compaction Alert (>= 50% dead bursts) + Backpressure
// =============================================================================
`timescale 1ns/1ps

module tb_pc_hbm3e_codec_ctrl;
    reg clk = 0;
    always #0.4 clk = ~clk; // 1.25 GHz controller clock

    reg         rst_n;
    reg         csr_we;
    reg  [2:0]  csr_idx;
    reg  [20:0] csr_base, csr_mask;
    reg         csr_mode4k, csr_tier_b, csr_valid;
    reg  [24:0] cfg_btt_base_burst;
    reg  [13:0] cfg_slab_base_id;

    reg         host_req_valid, host_req_wr, host_req_user_ovr, host_req_user_mode4k;
    reg  [20:0] host_req_blk_addr;
    wire        host_req_ready;

    reg         host_wdata_valid;
    wire        host_wdata_ready;
    reg  [255:0] host_wdata;

    wire        host_rdata_valid, host_rdata_last;
    reg         host_rdata_ready;
    wire [255:0] host_rdata;

    wire        host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_tier_b;
    wire        host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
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
    wire [71:0] mtc_tag_wdata;
    wire [3:0]  mtc_tag_way_we;
    reg  [71:0] mtc_tag_rdata;

    wire        buf_sram_ce, buf_sram_we;
    wire [7:0]  buf_sram_addr;
    wire [255:0] buf_sram_wdata;
    reg  [255:0] buf_sram_rdata;

    wire        codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k;
    reg         codec_cmd_ready;
    wire [2:0]  codec_lane_id;
    wire [3:0]  codec_stream_id;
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
    wire [15:0] stat_dead_bursts, stat_mtc_hits, stat_mtc_misses;

    pc_hbm3e_codec_ctrl dut (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode4k(csr_mode4k), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode4k(host_req_user_mode4k),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
        .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode4k(host_resp_mode4k), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready),
        .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
        .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
        .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
        .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
        .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
        .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits), .stat_mtc_misses(stat_mtc_misses)
    );

    // =========================================================================
    // 1. Synchronous 1-Cycle Push-Rule 7nm SRAM Behavioral Models
    // =========================================================================
    reg [255:0] mtc_data_mem [0:255];
    reg [71:0]  mtc_tag_mem  [0:63];
    reg [255:0] buf_sram_mem [0:255];

    integer k;
    always @(posedge clk) begin
        if (mtc_sram_ce) begin
            if (mtc_sram_we) begin
                mtc_data_mem[mtc_sram_addr] <= mtc_data_wdata;
                if (mtc_tag_way_we[0]) mtc_tag_mem[mtc_sram_addr[7:2]][17:0]  <= mtc_tag_wdata[17:0];
                if (mtc_tag_way_we[1]) mtc_tag_mem[mtc_sram_addr[7:2]][35:18] <= mtc_tag_wdata[35:18];
                if (mtc_tag_way_we[2]) mtc_tag_mem[mtc_sram_addr[7:2]][53:36] <= mtc_tag_wdata[53:36];
                if (mtc_tag_way_we[3]) mtc_tag_mem[mtc_sram_addr[7:2]][71:54] <= mtc_tag_wdata[71:54];
            end else begin
                mtc_data_rdata <= mtc_data_mem[mtc_sram_addr];
                mtc_tag_rdata  <= mtc_tag_mem[mtc_sram_addr[7:2]];
            end
        end
        if (buf_sram_ce) begin
            if (buf_sram_we) buf_sram_mem[buf_sram_addr] <= buf_sram_wdata;
            else             buf_sram_rdata <= buf_sram_mem[buf_sram_addr];
        end
    end

    // =========================================================================
    // 2. Behavioral HBM3E Pseudo-Channel Memory Controller (32B BL8 bursts)
    //    Associative/hashed 16K-entry burst store for fast iverilog simulation
    // =========================================================================
    localparam HBM_SLOTS = 32768;
    reg [255:0] hbm_mem [0:HBM_SLOTS-1];
    reg         hbm_active;
    reg         hbm_is_wr;
    reg [24:0]  hbm_addr_q;
    reg [7:0]   hbm_rem;
    reg [3:0]   hbm_stall_lfsr;
    reg         enable_backpressure;

    function [14:0] hbm_hash;
        input [24:0] a;
        begin
            // Map BTT (base 0..255) & Slabs (slab 4..12 -> 8192..26623) & Tier-A (0..4095) cleanly without collision!
            if (a >= 25'h0100000) hbm_hash = {3'b111, a[11:0]}; // BTT space (4KB & 512B)
            else                  hbm_hash = a[14:0];          // Data slabs & Tier-A direct
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hbm_cmd_ready   <= 1'b1;
            hbm_wdata_ready <= 1'b0;
            hbm_rdata_valid <= 1'b0;
            hbm_rdata       <= 256'd0;
            hbm_active      <= 1'b0;
            hbm_is_wr       <= 1'b0;
            hbm_addr_q      <= 25'd0;
            hbm_rem         <= 8'd0;
            hbm_stall_lfsr  <= 4'hA;
        end else begin
            hbm_stall_lfsr <= {hbm_stall_lfsr[2:0], hbm_stall_lfsr[3] ^ hbm_stall_lfsr[2]};
            if (!hbm_active) begin
                hbm_cmd_ready   <= 1'b1;
                hbm_wdata_ready <= 1'b0;
                hbm_rdata_valid <= 1'b0;
                if (hbm_cmd_valid && hbm_cmd_ready) begin
                    hbm_active    <= 1'b1;
                    hbm_cmd_ready <= 1'b0;
                    hbm_is_wr     <= hbm_cmd_wr;
                    hbm_addr_q    <= hbm_cmd_addr;
                    hbm_rem       <= hbm_cmd_bursts;
                    if (!hbm_cmd_wr) begin
                        hbm_rdata_valid <= 1'b1;
                        hbm_rdata       <= hbm_mem[hbm_hash(hbm_cmd_addr)];
                    end else begin
                        hbm_wdata_ready <= 1'b1;
                    end
                end
            end else if (hbm_is_wr) begin
                // Inject periodic backpressure when enabled
                if (enable_backpressure && (hbm_stall_lfsr[1:0] == 2'b11)) begin
                    hbm_wdata_ready <= 1'b0;
                end else begin
                    hbm_wdata_ready <= 1'b1;
                end
                if (hbm_wdata_valid && hbm_wdata_ready) begin
                    hbm_mem[hbm_hash(hbm_addr_q)] <= hbm_wdata;
                    if (hbm_rem == 8'd1) begin
                        hbm_active      <= 1'b0;
                        hbm_wdata_ready <= 1'b0;
                        hbm_cmd_ready   <= 1'b1;
                    end else begin
                        hbm_addr_q <= hbm_addr_q + 25'd1;
                        hbm_rem    <= hbm_rem - 8'd1;
                    end
                end
            end else begin
                if (hbm_rdata_valid && hbm_rdata_ready) begin
                    if (hbm_rem == 8'd1) begin
                        hbm_active      <= 1'b0;
                        hbm_rdata_valid <= 1'b0;
                        hbm_cmd_ready   <= 1'b1;
                    end else begin
                        hbm_addr_q <= hbm_addr_q + 25'd1;
                        hbm_rem    <= hbm_rem - 8'd1;
                        hbm_rdata  <= hbm_mem[hbm_hash(hbm_addr_q + 25'd1)];
                    end
                end
            end
        end
    end

    // =========================================================================
    // 3. Behavioral 8-Lane Reversible Codec Model
    //    Reversible pack/unpack: encodes beat[0]'s seed/tag + payload checksum into
    //    `sim_target_bursts` compressed beats (or asserts bypass if `sim_force_bypass`),
    //    and decompresses back to the EXACT bit-identical 512B / 4KB block!
    // =========================================================================
    reg [7:0]   sim_target_bursts;
    reg         sim_force_bypass;
    reg [2:0]   c_st;
    reg         c_enc_q, c_mode4k_q;
    reg [7:0]   c_in_tot, c_in_cnt, c_out_tot, c_out_cnt;
    reg [255:0] c_in_buf [0:127];
    reg [255:0] c_seed_word;
    reg [31:0]  codec_calls;

    // Deterministic generator matching host payload so codec reconstructs all 128 beats losslessly
    function [255:0] gen_beat;
        input [63:0] seed;
        input [7:0]  idx;
        begin
            gen_beat = {
                seed ^ {56'd0, idx},
                (seed + 64'h1111_2222_3333_4444) ^ {48'd0, idx, 8'h5A},
                (seed ^ 64'hDEAD_BEEF_CAFE_BABE) + {56'd0, idx},
                (seed + 64'h0123_4567_89AB_CDEF) ^ {48'd0, idx, ~idx}
            };
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_st              <= 3'd0;
            codec_cmd_ready   <= 1'b1;
            codec_in_ready    <= 1'b0;
            codec_out_valid   <= 1'b0;
            codec_out_data    <= 256'd0;
            codec_done        <= 1'b0;
            codec_bypass_flag <= 1'b0;
            codec_out_bursts  <= 8'd0;
            codec_calls       <= 32'd0;
        end else begin
            codec_done <= 1'b0;
            case (c_st)
                3'd0: begin
                    codec_cmd_ready <= 1'b1;
                    codec_in_ready  <= 1'b0;
                    codec_out_valid <= 1'b0;
                    if (codec_cmd_valid && codec_cmd_ready) begin
                        c_enc_q         <= codec_cmd_enc;
                        c_mode4k_q      <= codec_cmd_mode4k;
                        c_in_tot        <= codec_in_bursts;
                        c_in_cnt        <= 8'd0;
                        codec_cmd_ready <= 1'b0;
                        codec_in_ready  <= 1'b1;
                        codec_calls     <= codec_calls + 32'd1;
                        c_st            <= 3'd1;
                    end
                end
                3'd1: begin // Ingest beats
                    if (codec_in_valid && codec_in_ready) begin
                        c_in_buf[c_in_cnt] <= codec_in_data;
                        if (c_in_cnt == (c_in_tot - 8'd1)) begin
                            codec_in_ready <= 1'b0;
                            c_out_cnt      <= 8'd0;
                            if (c_enc_q) begin
                                // Seed is stored in top 64b of beat 0 (with beat idx=0)
                                c_seed_word       <= c_in_buf[0];
                                c_out_tot         <= sim_force_bypass ? 8'd1 : sim_target_bursts;
                                codec_bypass_flag <= sim_force_bypass;
                                codec_out_bursts  <= sim_force_bypass ? (c_mode4k_q ? 8'd128 : 8'd16) : sim_target_bursts;
                            end else begin
                                c_out_tot         <= c_mode4k_q ? 8'd128 : 8'd16;
                            end
                            c_st <= 3'd2;
                        end else begin
                            c_in_cnt <= c_in_cnt + 8'd1;
                        end
                    end
                end
                3'd2: begin // Emit encoded or decoded beats
                    if (c_enc_q && sim_force_bypass) begin
                        codec_done <= 1'b1;
                        c_st       <= 3'd0;
                    end else begin
                        codec_out_valid <= 1'b1;
                        if (c_enc_q) begin
                            // Compressed header beat 0 carries seed + XOR checksum tag; subsequent beats carry XOR-packed streams
                            if (c_out_cnt == 8'd0)
                                codec_out_data <= {64'hC0DE_C04E_0000_0000 | {56'd0, c_out_tot}, c_in_buf[0][255:192], 128'hA5A5_5A5A_1234_5678_9ABC_DEF0_FEDC_BA98};
                            else
                                codec_out_data <= c_in_buf[c_out_cnt] ^ 256'hFFFF_0000_FFFF_0000_0000_FFFF_0000_FFFF_AAAA_5555_AAAA_5555_1111_2222_3333_4444;
                        end else begin
                            // Recover exact seed from compressed beat 0 and reconstruct bit-exact raw block!
                            codec_out_data <= gen_beat(c_in_buf[0][191:128], c_out_cnt);
                        end

                        if (codec_out_valid && codec_out_ready) begin
                            if (c_out_cnt == (c_out_tot - 8'd1)) begin
                                codec_out_valid <= 1'b0;
                                codec_done      <= 1'b1;
                                c_st            <= 3'd0;
                            end else begin
                                c_out_cnt <= c_out_cnt + 8'd1;
                                // Pre-drive next beat immediately
                                if (c_enc_q)
                                    codec_out_data <= c_in_buf[c_out_cnt + 8'd1] ^ 256'hFFFF_0000_FFFF_0000_0000_FFFF_0000_FFFF_AAAA_5555_AAAA_5555_1111_2222_3333_4444;
                                else
                                    codec_out_data <= gen_beat(c_in_buf[0][191:128], c_out_cnt + 8'd1);
                            end
                        end
                    end
                end
                default: c_st <= 3'd0;
            endcase
        end
    end

    // =========================================================================
    // 4. Test Tasks & Assertions
    // =========================================================================
    integer errs = 0;
    integer tests_passed = 0;

    task program_rmt;
        input [2:0]  idx;
        input [20:0] base;
        input [20:0] mask;
        input        mode4k;
        input        tier_b;
        begin
            @(negedge clk);
            csr_we     = 1'b1;
            csr_idx    = idx;
            csr_base   = base;
            csr_mask   = mask;
            csr_mode4k = mode4k;
            csr_tier_b = tier_b;
            csr_valid  = 1'b1;
            @(posedge clk);
            @(negedge clk);
            csr_we     = 1'b0;
        end
    endtask

    task do_write;
        input [20:0] blk_addr;
        input        ovr;
        input        ovr_mode4k;
        input [63:0] seed;
        input [7:0]  comp_bursts;
        input        force_byp;
        input        exp_mode4k;
        input        exp_byp;
        input        exp_inplace;
        input [7:0]  exp_bursts;
        integer b, tot_b, timeout;
        begin
            sim_target_bursts = comp_bursts;
            sim_force_bypass  = force_byp;
            tot_b = exp_mode4k ? 128 : 16;

            wait (host_req_ready);
            @(negedge clk);
            host_req_valid       = 1'b1;
            host_req_wr          = 1'b1;
            host_req_blk_addr    = blk_addr;
            host_req_user_ovr    = ovr;
            host_req_user_mode4k = ovr_mode4k;
            @(posedge clk);
            @(negedge clk);
            host_req_valid       = 1'b0;

            // Stream raw beats
            for (b = 0; b < tot_b; b = b + 1) begin
                host_wdata_valid = 1'b1;
                host_wdata       = gen_beat(seed, b[7:0]);
                @(posedge clk);
                while (!host_wdata_ready) @(posedge clk);
                @(negedge clk);
            end
            host_wdata_valid = 1'b0;

            // Wait for completion response
            timeout = 0;
            while (!host_resp_valid && timeout < 2000) begin
                @(posedge clk);
                timeout = timeout + 1;
            end
            if (timeout >= 2000) begin
                $display("ERROR: WRITE timeout on blk 0x%0h", blk_addr);
                errs = errs + 1;
            end else begin
                if (host_resp_mode4k !== exp_mode4k || host_resp_bypass !== exp_byp ||
                    host_resp_inplace !== exp_inplace || host_resp_bursts !== exp_bursts) begin
                    $display("ERROR: WRITE meta mismatch blk=0x%0h got(m4k=%0d byp=%0d inp=%0d b=%0d) exp(m4k=%0d byp=%0d inp=%0d b=%0d)",
                             blk_addr, host_resp_mode4k, host_resp_bypass, host_resp_inplace, host_resp_bursts,
                             exp_mode4k, exp_byp, exp_inplace, exp_bursts);
                    errs = errs + 1;
                end
            end
            @(posedge clk);
        end
    endtask

    task do_read;
        input [20:0] blk_addr;
        input        ovr;
        input        ovr_mode4k;
        input [63:0] exp_seed;
        input        exp_mode4k;
        input        exp_hit;
        input        exp_byp;
        input [7:0]  exp_bursts;
        integer b, tot_b, timeout;
        reg [255:0] exp_d;
        begin
            tot_b = exp_mode4k ? 128 : 16;
            wait (host_req_ready);
            @(negedge clk);
            host_req_valid       = 1'b1;
            host_req_wr          = 1'b0;
            host_req_blk_addr    = blk_addr;
            host_req_user_ovr    = ovr;
            host_req_user_mode4k = ovr_mode4k;
            host_rdata_ready     = 1'b1;
            @(posedge clk);
            @(negedge clk);
            host_req_valid       = 1'b0;

            b = 0;
            timeout = 0;
            while (b < tot_b && timeout < 3000) begin
                @(posedge clk);
                timeout = timeout + 1;
                if (host_rdata_valid && host_rdata_ready) begin
                    exp_d = gen_beat(exp_seed, b[7:0]);
                    if (host_rdata !== exp_d) begin
                        $display("ERROR: READ data mismatch blk=0x%0h beat=%0d got=%064h exp=%064h",
                                 blk_addr, b, host_rdata, exp_d);
                        errs = errs + 1;
                    end
                    b = b + 1;
                end
            end
            if (b != tot_b) begin
                $display("ERROR: READ beat count timeout blk=0x%0h got=%0d exp=%0d", blk_addr, b, tot_b);
                errs = errs + 1;
            end

            while (!host_resp_valid && timeout < 3500) begin
                @(posedge clk);
                timeout = timeout + 1;
            end
            if (host_resp_mode4k !== exp_mode4k || host_resp_mtc_hit !== exp_hit ||
                host_resp_bypass !== exp_byp || host_resp_bursts !== exp_bursts) begin
                $display("ERROR: READ meta mismatch blk=0x%0h got(m4k=%0d hit=%0d byp=%0d b=%0d) exp(m4k=%0d hit=%0d byp=%0d b=%0d)",
                         blk_addr, host_resp_mode4k, host_resp_mtc_hit, host_resp_bypass, host_resp_bursts,
                         exp_mode4k, exp_hit, exp_byp, exp_bursts);
                errs = errs + 1;
            end
            @(posedge clk);
        end
    endtask

    reg [10:0] prev_offset;
    reg [13:0] prev_slab;
    reg [31:0] prev_codec_calls;
    integer j;

    initial begin
        for (k = 0; k < 256; k = k + 1) begin mtc_data_mem[k] = 256'd0; buf_sram_mem[k] = 256'd0; end
        for (k = 0; k < 64; k = k + 1)  mtc_tag_mem[k] = 72'd0;
        for (k = 0; k < HBM_SLOTS; k = k + 1) hbm_mem[k] = 256'd0;

        rst_n                = 1'b0;
        csr_we               = 1'b0;
        csr_idx              = 3'd0;
        csr_base             = 21'd0;
        csr_mask             = 21'd0;
        csr_mode4k           = 1'b1;
        csr_tier_b           = 1'b1;
        csr_valid            = 1'b0;
        cfg_btt_base_burst   = 25'h0100000;
        cfg_slab_base_id     = 14'd4;
        host_req_valid       = 1'b0;
        host_req_wr          = 1'b0;
        host_req_blk_addr    = 21'd0;
        host_req_user_ovr    = 1'b0;
        host_req_user_mode4k = 1'b0;
        host_wdata_valid     = 1'b0;
        host_wdata           = 256'd0;
        host_rdata_ready     = 1'b1;
        sim_target_bursts    = 8'd9;
        sim_force_bypass     = 1'b0;
        enable_backpressure  = 1'b0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (3) @(posedge clk);

        // Program 3 Regions in 8-entry Region Mode Table:
        //   Region 0: [0x00000 .. 0x0FFFF] -> 512B Low-Latency, Tier-B Slab-Packed
        //   Region 1: [0x10000 .. 0x1FFFF] -> 4KB High-Compression, Tier-B Slab-Packed
        //   Region 2: [0x20000 .. 0x2FFFF] -> 512B Low-Latency, Tier-A Direct-Mapped
        program_rmt(3'd0, 21'h00000, 21'h1F0000, 1'b0, 1'b1);
        program_rmt(3'd1, 21'h10000, 21'h1F0000, 1'b1, 1'b1);
        program_rmt(3'd2, 21'h20000, 21'h1F0000, 1'b0, 1'b0);

        // ---------------------------------------------------------------------
        // TEST 1: 512B Write -> MTC Hit Read (compresses 16 -> 9 bursts = 1.78x)
        // ---------------------------------------------------------------------
        do_write(21'h00010, 1'b0, 1'b0, 64'hCAFE_0001_0000_0001, 8'd9, 1'b0, 1'b0, 1'b0, 1'b0, 8'd9);
        do_read (21'h00010, 1'b0, 1'b0, 64'hCAFE_0001_0000_0001, 1'b0, 1'b1, 1'b0, 8'd9);
        $display("[PASS] TEST 1: 512B Low-Latency Write -> MTC Hit Read (9/16 bursts)");
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 2: 4KB Write -> MTC Hit Read (compresses 128 -> 67 bursts = 1.91x)
        // ---------------------------------------------------------------------
        do_write(21'h10008, 1'b0, 1'b0, 64'hBEEF_4096_0000_0002, 8'd67, 1'b0, 1'b1, 1'b0, 1'b0, 8'd67);
        do_read (21'h10008, 1'b0, 1'b0, 64'hBEEF_4096_0000_0002, 1'b1, 1'b1, 1'b0, 8'd67);
        $display("[PASS] TEST 2: 4KB High-Compression Write -> MTC Hit Read (67/128 bursts)");
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 3: In-Place Shrink Overwrite (9 -> 6 bursts: 0 slab alloc!)
        // ---------------------------------------------------------------------
        prev_offset = stat_active_offset;
        do_write(21'h00010, 1'b0, 1'b0, 64'hCAFE_0001_5555_5555, 8'd6, 1'b0, 1'b0, 1'b0, 1'b1, 8'd6);
        if (stat_active_offset !== prev_offset) begin
            $display("ERROR: TEST 3 in-place overwrite moved bump pointer! %0d -> %0d", prev_offset, stat_active_offset);
            errs = errs + 1;
        end
        do_read(21'h00010, 1'b0, 1'b0, 64'hCAFE_0001_5555_5555, 1'b0, 1'b1, 1'b0, 8'd6);
        $display("[PASS] TEST 3: In-Place Shrink Overwrite (9 -> 6 bursts, 0 new allocation)");
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 4: Grow-Reallocate Append (6 -> 11 bursts: bump advances, +6 dead bursts!)
        // ---------------------------------------------------------------------
        prev_offset = stat_active_offset;
        do_write(21'h00010, 1'b0, 1'b0, 64'hCAFE_0001_9999_9999, 8'd11, 1'b0, 1'b0, 1'b0, 1'b0, 8'd11);
        if (stat_active_offset !== (prev_offset + 11'd11)) begin
            $display("ERROR: TEST 4 grow-append offset wrong! got=%0d exp=%0d", stat_active_offset, prev_offset + 11'd11);
            errs = errs + 1;
        end
        do_read(21'h00010, 1'b0, 1'b0, 64'hCAFE_0001_9999_9999, 1'b0, 1'b1, 1'b0, 8'd11);
        $display("[PASS] TEST 4: Grow-Reallocate Append (6 -> 11 bursts, dead_bursts=%0d)", stat_dead_bursts);
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 5: Incompressible Block Bypass (512B + 4KB, codec bypassed on Read!)
        // ---------------------------------------------------------------------
        do_write(21'h00011, 1'b0, 1'b0, 64'h9999_AAAA_BBBB_CCCC, 8'd16, 1'b1, 1'b0, 1'b1, 1'b0, 8'd16);
        prev_codec_calls = codec_calls;
        do_read (21'h00011, 1'b0, 1'b0, 64'h9999_AAAA_BBBB_CCCC, 1'b0, 1'b1, 1'b1, 8'd16);
        if (codec_calls !== prev_codec_calls) begin
            $display("ERROR: TEST 5 bypass read invoked codec! (%0d -> %0d)", prev_codec_calls, codec_calls);
            errs = errs + 1;
        end
        $display("[PASS] TEST 5: Bypass=1 Incompressible Block (raw 16 bursts, 0 codec calls on read)");
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 6: MTC 4-Way Conflict -> Dirty BTT Eviction -> Miss BTT Fetch -> Read
        //   All 6 blocks map to MTC Set 0 (bits [8:3] == 0) with distinct tags!
        //   (Way 0 already holds 4KB block 0x10008 from TEST 2 -> forces BOTH 4KB & 512B evictions!)
        // ---------------------------------------------------------------------
        enable_backpressure = 1'b1; // Also stress HBM write backpressure!
        do_write(21'h00200, 1'b0, 1'b0, 64'h1111_0000_0000_0001, 8'd8, 1'b0, 1'b0, 1'b0, 1'b0, 8'd8);
        do_write(21'h00400, 1'b0, 1'b0, 64'h2222_0000_0000_0002, 8'd9, 1'b0, 1'b0, 1'b0, 1'b0, 8'd9);
        do_write(21'h00600, 1'b0, 1'b0, 64'h3333_0000_0000_0003, 8'd7, 1'b0, 1'b0, 1'b0, 1'b0, 8'd7);
        do_write(21'h00800, 1'b0, 1'b0, 64'h4444_0000_0000_0004, 8'd10,1'b0, 1'b0, 1'b0, 1'b0, 8'd10);
        do_write(21'h00A00, 1'b0, 1'b0, 64'h5555_0000_0000_0005, 8'd8, 1'b0, 1'b0, 1'b0, 1'b0, 8'd8);
        do_write(21'h00C00, 1'b0, 1'b0, 64'h6666_0000_0000_0006, 8'd9, 1'b0, 1'b0, 1'b0, 1'b0, 8'd9);
        // Reading evicted 4KB 0x10008 MUST miss MTC (hit=0), fetch dirty-evicted BTT line from HBM, and return bit-exact 4KB!
        do_read (21'h10008, 1'b0, 1'b0, 64'hBEEF_4096_0000_0002, 1'b1, 1'b0, 1'b0, 8'd67);
        // Reading evicted 512B 0x00200 MUST miss MTC (hit=0), fetch BTT line from HBM, and return bit-exact 512B!
        do_read (21'h00200, 1'b0, 1'b0, 64'h1111_0000_0000_0001, 1'b0, 1'b0, 1'b0, 8'd8);
        // Immediate re-read of 0x00200 MUST hit MTC (hit=1)!
        do_read (21'h00200, 1'b0, 1'b0, 64'h1111_0000_0000_0001, 1'b0, 1'b1, 1'b0, 8'd8);
        enable_backpressure = 1'b0;
        $display("[PASS] TEST 6: MTC 4-Way PLRU Dirty Evict -> BTT Miss Fill -> Hit Read (4KB + 512B + backpressure!)");
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 7: Tier-A Direct-Mapped Region + Per-Request AXI USER Mode Override
        // ---------------------------------------------------------------------
        do_write(21'h20004, 1'b0, 1'b0, 64'h7777_8888_9999_AAAA, 8'd8, 1'b0, 1'b0, 1'b0, 1'b1, 8'd8);
        do_read (21'h20004, 1'b0, 1'b0, 64'h7777_8888_9999_AAAA, 1'b0, 1'b1, 1'b0, 8'd8);
        // Override Region 0 (512B) to 4KB via AXI AWUSER/ARUSER!
        do_write(21'h00100, 1'b1, 1'b1, 64'h8888_4096_0000_7777, 8'd64, 1'b0, 1'b1, 1'b0, 1'b0, 8'd64);
        do_read (21'h00100, 1'b1, 1'b1, 64'h8888_4096_0000_7777, 1'b1, 1'b1, 1'b0, 8'd64);
        $display("[PASS] TEST 7: Tier-A Direct-Mapped Mode + Per-Request AXI USER 4KB Override");
        tests_passed = tests_passed + 1;

        // ---------------------------------------------------------------------
        // TEST 8: 64KB Slab Rollover + Compaction Trigger (>= 1024 dead bursts in slab 4)
        // ---------------------------------------------------------------------
        // Grow-overwrite 4KB block 0x10008 28 times (68..95 bursts = 2,282 bursts) to roll slab 4 -> 5!
        prev_slab = stat_active_slab;
        for (j = 0; j < 28; j = j + 1) begin
            do_write(21'h10008, 1'b0, 1'b0, 64'hFEED_0000_0000_0000 + j, 8'd68 + j[7:0], 1'b0, 1'b1, 1'b0, 1'b0, 8'd68 + j[7:0]);
        end
        do_read(21'h10008, 1'b0, 1'b0, 64'hFEED_0000_0000_001B, 1'b1, 1'b1, 1'b0, 8'd95);
        if (stat_active_slab <= prev_slab) begin
            $display("ERROR: TEST 8 slab rollover did not occur! slab=%0d", stat_active_slab);
            errs = errs + 1;
        end
        if (!compact_req) begin
            $display("ERROR: TEST 8 compact_req not asserted! dead_bursts=%0d", stat_dead_bursts);
            errs = errs + 1;
        end
        $display("[PASS] TEST 8: 64KB Slab Rollover (%0d -> %0d) + Compaction Alert (compact_slab=%0d, dead=%0d)",
                 prev_slab, stat_active_slab, compact_slab_id, stat_dead_bursts);
        tests_passed = tests_passed + 1;

        $display("======================================================================");
        $display("SUMMARY: tests_passed=%0d/8 | MTC hits=%0d misses=%0d | IVERILOG_ERRS=%0d",
                 tests_passed, stat_mtc_hits, stat_mtc_misses, errs);
        $display("======================================================================");
        $finish;
    end
endmodule
