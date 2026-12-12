// =============================================================================
// pc_hbm3e_ctrl_bw_only.v  (Design A: Tier-A Direct-Mapped Bandwidth-Only)
//
// Zero slab allocator, zero BTT relocation/GC, zero 4-way 8KB MTC!
// Logical block stays at its natural aligned HBM3E physical address.
// Minimal 1-byte/block {bypass[0], len_32B[6:0]} tag cache (2 KB direct-mapped
// SRAM: 64 lines x 32 B -> 32 block tags per 32B HBM metadata burst = 2,048 blocks
// cached per PC = 8 MB coverage @ 4KB, 1 MB @ 512B!) + 8-entry Dual-Mode (4KB/512B)
// Region Mode Table + zero-latency bypass mux + 8-lane/16-stream codec arbiter +
// per-PC AVFS/Canary Replica monitor hook (~500 um2 physical block).
//
// Target: Stock ASAP7 7nm SLVT @ >= 1.25 GHz (256b = 32B BL8 -> 40 GB/s)
// =============================================================================
`timescale 1ns/1ps

module pc_hbm3e_ctrl_bw_only (
    input  wire         clk,
    input  wire         rst_n,

    // 1. CSR Programming Port (8-Entry Dual-Mode 4KB/512B Region Table)
    input  wire         csr_we,
    input  wire [2:0]   csr_idx,
    input  wire [20:0]  csr_base,
    input  wire [20:0]  csr_mask,
    input  wire         csr_mode4k,         // 0 = 512B Low-Latency, 1 = 4KB High-Comp
    input  wire         csr_valid,
    input  wire [24:0]  cfg_meta_base_burst,// Base 32B burst addr of 1B/blk meta table in HBM

    // 2. Per-PC AVFS / Canary Replica Calibration Hook (kills global rho=0.7-0.9!)
    input  wire [7:0]   avfs_canary_code,   // Sampled delay code from on-PC wide canary replica
    output reg  [7:0]   avfs_vdd_trim,      // Filtered AVFS voltage/freq trim for this PC
    output reg          avfs_alert,

    // 3. Host / NoC AXI4-like 256-bit (32B BL8) Interface (North)
    input  wire         host_req_valid,
    output wire         host_req_ready,
    input  wire         host_req_wr,
    input  wire [20:0]  host_req_blk_addr,  // Logical 512B block index (4KB uses [20:3])
    input  wire         host_req_user_ovr,
    input  wire         host_req_user_mode4k,

    input  wire         host_wdata_valid,
    output wire         host_wdata_ready,
    input  wire [255:0] host_wdata,

    output wire         host_rdata_valid,
    input  wire         host_rdata_ready,
    output wire [255:0] host_rdata,
    output wire         host_rdata_last,

    output reg          host_resp_valid,
    output reg          host_resp_wr,
    output reg          host_resp_mode4k,
    output reg          host_resp_tag_hit,
    output reg          host_resp_bypass,
    output reg  [7:0]   host_resp_bursts,

    // 4. HBM3E MC 256-bit (32B BL8) Burst Interface (South Shoreline)
    output reg          hbm_cmd_valid,
    input  wire         hbm_cmd_ready,
    output reg          hbm_cmd_wr,
    output reg  [24:0]  hbm_cmd_addr,
    output reg  [7:0]   hbm_cmd_bursts,

    output wire         hbm_wdata_valid,
    input  wire         hbm_wdata_ready,
    output wire [255:0] hbm_wdata,
    output wire         hbm_wdata_last,

    input  wire         hbm_rdata_valid,
    output wire         hbm_rdata_ready,
    input  wire [255:0] hbm_rdata,

    // 5. Minimal 1-Byte/Block Direct-Mapped Tag Cache SRAM (64 lines x 256b = 2 KB)
    //    Each 32B line holds 32 x 1B tags ({bypass[7], len_32B[6:0]})!
    output reg          ltag_sram_ce,
    output reg          ltag_sram_we,
    output reg  [5:0]   ltag_sram_addr,
    output reg  [255:0] ltag_data_wdata,
    input  wire [255:0] ltag_data_rdata,
    output reg  [15:0]  ltag_tag_wdata,     // {valid[15], dirty[14], mode4k[13], tag[12:0]}
    input  wire [15:0]  ltag_tag_rdata,

    // 6. External 256-bit Beat Buffer SRAM (256 x 256b = 8 KB for raw/comp write buffering)
    output reg          buf_sram_ce,
    output reg          buf_sram_we,
    output reg  [7:0]   buf_sram_addr,
    output reg  [255:0] buf_sram_wdata,
    input  wire [255:0] buf_sram_rdata,

    // 7. 8-Lane U0_K2_1L Codec Bank Dispatch & Stream Interface
    output reg          codec_cmd_valid,
    input  wire         codec_cmd_ready,
    output reg          codec_cmd_enc,
    output reg          codec_cmd_mode4k,
    output reg  [2:0]   codec_lane_id,
    output reg  [3:0]   codec_stream_id,
    output reg  [7:0]   codec_in_bursts,

    output wire         codec_in_valid,
    input  wire         codec_in_ready,
    output wire [255:0] codec_in_data,

    input  wire         codec_out_valid,
    output wire         codec_out_ready,
    input  wire [255:0] codec_out_data,

    input  wire         codec_done,
    input  wire         codec_bypass_flag,
    input  wire [7:0]   codec_out_bursts,

    // 8. Telemetry
    output reg  [15:0]  stat_tag_hits,
    output reg  [15:0]  stat_tag_misses
);

    localparam [7:0] TAG_INVALID = 8'h00;

    localparam [3:0] ST_IDLE          = 4'd0;
    localparam [3:0] ST_TAG_WAIT      = 4'd1;
    localparam [3:0] ST_TAG_CHECK     = 4'd2;
    localparam [3:0] ST_EVICT_DAT     = 4'd3;
    localparam [3:0] ST_META_FETCH_CMD= 4'd4;
    localparam [3:0] ST_META_FETCH_DAT= 4'd5;
    localparam [3:0] ST_WR_INGRESS    = 4'd6;
    localparam [3:0] ST_WR_CODEC_WAIT = 4'd7;
    localparam [3:0] ST_WR_HBM_CMD    = 4'd8;
    localparam [3:0] ST_WR_HBM_PRE    = 4'd9;
    localparam [3:0] ST_WR_HBM_DATA   = 4'd10;
    localparam [3:0] ST_RD_HBM_CMD    = 4'd11;
    localparam [3:0] ST_RD_STREAM     = 4'd12;
    localparam [3:0] ST_RD_CODEC_OUT  = 4'd13;
    localparam [3:0] ST_COMPLETE      = 4'd14;

    reg [3:0] state;

    // =========================================================================
    // 8-Entry Dual-Mode (4KB / 512B) Region Mode Table
    // =========================================================================
    reg [20:0] rmt_base   [0:7];
    reg [20:0] rmt_mask   [0:7];
    reg        rmt_mode4k [0:7];
    reg        rmt_valid  [0:7];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < 8; i = i + 1) begin
                rmt_base[i]   <= 21'd0;
                rmt_mask[i]   <= 21'd0;
                rmt_mode4k[i] <= 1'b1;
                rmt_valid[i]  <= 1'b0;
            end
        end else if (csr_we) begin
            rmt_base[csr_idx]   <= csr_base;
            rmt_mask[csr_idx]   <= csr_mask;
            rmt_mode4k[csr_idx] <= csr_mode4k;
            rmt_valid[csr_idx]  <= csr_valid;
        end
    end

    reg rmt_hit_mode4k;
    always @(*) begin
        rmt_hit_mode4k = 1'b1;
        for (i = 7; i >= 0; i = i - 1) begin
            if (rmt_valid[i] && ((host_req_blk_addr & rmt_mask[i]) == rmt_base[i]))
                rmt_hit_mode4k = rmt_mode4k[i];
        end
    end

    wire       eff_mode4k = host_req_user_ovr ? host_req_user_mode4k : rmt_hit_mode4k;
    // 32 block tags per 32B metadata burst -> byte_idx = blk_id[4:0], line_id = blk_id[20:5], set = line_id[5:0]
    wire [5:0] eff_lset   = eff_mode4k ? host_req_blk_addr[13:8] : host_req_blk_addr[10:5];

    // =========================================================================
    // Per-PC AVFS / Canary Replica Filter (kills global D2D rho=0.7-0.9!)
    // =========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            avfs_vdd_trim <= 8'h80;
            avfs_alert    <= 1'b0;
        end else begin
            // Simple 1-pole digital filter on canary delay code
            avfs_vdd_trim <= ({1'b0, avfs_vdd_trim} + {1'b0, avfs_canary_code}) >> 1;
            avfs_alert    <= (avfs_canary_code > 8'hE0);
        end
    end

    // =========================================================================
    // Latched Request & Direct-Mapped Physical Address Calculation (NO BTT/SLAB!)
    // =========================================================================
    reg        req_wr_q;
    reg [20:0] req_blk_q;
    reg        req_mode4k_q;
    reg        req_tag_hit_q;
    reg        req_bypass_q;

    wire [20:0] blk_id        = req_mode4k_q ? {3'b000, req_blk_q[20:3]} : req_blk_q;
    wire [4:0]  tag_byte_idx  = blk_id[4:0];      // 0..31 within 32B metadata burst
    wire [15:0] meta_line_id  = blk_id[20:5];     // 32B metadata burst index
    wire [5:0]  ltag_set      = meta_line_id[5:0];
    wire [12:0] ltag_tag      = {3'b000, meta_line_id[15:6]};
    wire [24:0] meta_hbm_addr = cfg_meta_base_burst + {8'd0, req_mode4k_q, meta_line_id};

    // Direct-mapped natural aligned HBM3E physical address (ZERO translation/relocation!)
    wire [24:0] direct_hbm_addr = req_mode4k_q ? {blk_id[17:0], 7'd0} : {blk_id[20:0], 4'd0};

    wire [7:0]  raw_bursts    = req_mode4k_q ? 8'd128 : 8'd16;
    wire [7:0]  max_comp_b    = req_mode4k_q ? 8'd126 : 8'd15;

    wire        ltag_hit      = ltag_tag_rdata[15] && (ltag_tag_rdata[13] == req_mode4k_q) && (ltag_tag_rdata[12:0] == ltag_tag);
    wire        ltag_dirty    = ltag_tag_rdata[15] && ltag_tag_rdata[14];

    reg [255:0] meta_line_buf;
    reg [7:0]   new_tag_byte;
    wire [7:0]  cur_tag_byte  = meta_line_buf[tag_byte_idx * 8 +: 8];
    wire        cur_valid     = (cur_tag_byte != TAG_INVALID);
    wire        cur_bypass    = cur_tag_byte[7];
    wire [7:0]  cur_bursts    = cur_bypass ? raw_bursts : {1'b0, cur_tag_byte[6:0]};

    reg [255:0] updated_meta_line;
    always @(*) begin
        updated_meta_line = meta_line_buf;
        updated_meta_line[tag_byte_idx * 8 +: 8] = new_tag_byte;
    end

    // 8-Lane Round-Robin Arbiter & 16-Stream Context Counter
    reg [2:0] rr_lane_ptr;
    reg [3:0] lane_stream_ptr [0:7];

    // Streaming counters & 1-beat skid buffer
    reg [7:0]   beat_cnt;
    reg [7:0]   xfer_bursts;
    reg [7:0]   buf_rd_idx;
    reg         hbm_skid_valid;
    reg [255:0] hbm_skid_data;
    reg         wr_meta_updated;

    assign host_req_ready   = (state == ST_IDLE);
    assign host_wdata_ready = (state == ST_WR_INGRESS) && codec_in_ready;
    assign codec_in_valid   = ((state == ST_WR_INGRESS) && host_wdata_valid) ||
                              ((state == ST_RD_STREAM) && !req_bypass_q && hbm_rdata_valid);
    assign codec_in_data    = (state == ST_WR_INGRESS) ? host_wdata : hbm_rdata;
    assign codec_out_ready  = (state == ST_WR_CODEC_WAIT) ||
                              ((state == ST_RD_CODEC_OUT) && host_rdata_ready);

    wire hbm_evict_phase    = (state == ST_EVICT_DAT);
    wire hbm_wr_phase       = (state == ST_WR_HBM_DATA);
    assign hbm_wdata_valid  = hbm_evict_phase || hbm_wr_phase;
    assign hbm_wdata        = hbm_evict_phase ? meta_line_buf :
                              (hbm_skid_valid ? hbm_skid_data : buf_sram_rdata);
    assign hbm_wdata_last   = hbm_evict_phase ? 1'b1 : (beat_cnt == (xfer_bursts - 8'd1));

    assign hbm_rdata_ready  = (state == ST_META_FETCH_DAT) ||
                              ((state == ST_RD_STREAM) && (req_bypass_q ? host_rdata_ready : codec_in_ready));

    assign host_rdata_valid = ((state == ST_RD_STREAM) && req_bypass_q && hbm_rdata_valid) ||
                              ((state == ST_RD_CODEC_OUT) && codec_out_valid);
    assign host_rdata       = ((state == ST_RD_STREAM) && req_bypass_q) ? hbm_rdata : codec_out_data;
    assign host_rdata_last  = (beat_cnt == (raw_bursts - 8'd1));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            req_wr_q          <= 1'b0;
            req_blk_q         <= 21'd0;
            req_mode4k_q      <= 1'b1;
            req_tag_hit_q     <= 1'b0;
            req_bypass_q      <= 1'b0;
            meta_line_buf     <= 256'd0;
            new_tag_byte      <= 8'd0;
            rr_lane_ptr       <= 3'd0;
            for (i = 0; i < 8; i = i + 1) lane_stream_ptr[i] <= 4'd0;
            beat_cnt          <= 8'd0;
            xfer_bursts       <= 8'd0;
            buf_rd_idx        <= 8'd0;
            hbm_skid_valid    <= 1'b0;
            hbm_skid_data     <= 256'd0;
            wr_meta_updated   <= 1'b0;

            host_resp_valid   <= 1'b0;
            host_resp_wr      <= 1'b0;
            host_resp_mode4k  <= 1'b0;
            host_resp_tag_hit <= 1'b0;
            host_resp_bypass  <= 1'b0;
            host_resp_bursts  <= 8'd0;

            hbm_cmd_valid     <= 1'b0;
            hbm_cmd_wr        <= 1'b0;
            hbm_cmd_addr      <= 25'd0;
            hbm_cmd_bursts    <= 8'd0;

            ltag_sram_ce      <= 1'b0;
            ltag_sram_we      <= 1'b0;
            ltag_sram_addr    <= 6'd0;
            ltag_data_wdata   <= 256'd0;
            ltag_tag_wdata    <= 16'd0;

            buf_sram_ce       <= 1'b0;
            buf_sram_we       <= 1'b0;
            buf_sram_addr     <= 8'd0;
            buf_sram_wdata    <= 256'd0;

            codec_cmd_valid   <= 1'b0;
            codec_cmd_enc     <= 1'b0;
            codec_cmd_mode4k  <= 1'b0;
            codec_lane_id     <= 3'd0;
            codec_stream_id   <= 4'd0;
            codec_in_bursts   <= 8'd0;

            stat_tag_hits     <= 16'd0;
            stat_tag_misses   <= 16'd0;
        end else begin
            host_resp_valid <= 1'b0;
            ltag_sram_ce    <= 1'b0;
            ltag_sram_we    <= 1'b0;
            buf_sram_ce     <= 1'b0;
            buf_sram_we     <= 1'b0;
            if (hbm_cmd_valid && hbm_cmd_ready)     hbm_cmd_valid   <= 1'b0;
            if (codec_cmd_valid && codec_cmd_ready) codec_cmd_valid <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (host_req_valid) begin
                        req_wr_q       <= host_req_wr;
                        req_blk_q      <= host_req_blk_addr;
                        req_mode4k_q   <= eff_mode4k;
                        req_bypass_q   <= 1'b0;
                        beat_cnt       <= 8'd0;

                        // Single direct-mapped 2KB tag+data SRAM read (parallel tag & data!)
                        ltag_sram_ce   <= 1'b1;
                        ltag_sram_we   <= 1'b0;
                        ltag_sram_addr <= eff_lset;
                        state          <= ST_TAG_WAIT;
                    end
                end

                ST_TAG_WAIT: begin
                    state <= ST_TAG_CHECK;
                end

                ST_TAG_CHECK: begin
                    meta_line_buf <= ltag_data_rdata;
                    if (ltag_hit) begin
                        req_tag_hit_q <= 1'b1;
                        stat_tag_hits <= stat_tag_hits + 16'd1;
                        if (req_wr_q) begin
                            codec_cmd_valid  <= 1'b1;
                            codec_cmd_enc    <= 1'b1;
                            codec_cmd_mode4k <= req_mode4k_q;
                            codec_lane_id    <= rr_lane_ptr;
                            codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                            codec_in_bursts  <= raw_bursts;
                            rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                            lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                            state            <= ST_WR_INGRESS;
                        end else begin
                            state <= ST_RD_HBM_CMD;
                        end
                    end else begin
                        req_tag_hit_q   <= 1'b0;
                        stat_tag_misses <= stat_tag_misses + 16'd1;
                        if (ltag_dirty) begin
                            hbm_cmd_valid  <= 1'b1;
                            hbm_cmd_wr     <= 1'b1;
                            hbm_cmd_addr   <= cfg_meta_base_burst + {8'd0, ltag_tag_rdata[13], ltag_tag_rdata[9:0], ltag_set};
                            hbm_cmd_bursts <= 8'd1;
                            state          <= ST_EVICT_DAT;
                        end else begin
                            hbm_cmd_valid  <= 1'b1;
                            hbm_cmd_wr     <= 1'b0;
                            hbm_cmd_addr   <= meta_hbm_addr;
                            hbm_cmd_bursts <= 8'd1;
                            state          <= ST_META_FETCH_CMD;
                        end
                    end
                end

                ST_EVICT_DAT: begin
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b0;
                        hbm_cmd_addr   <= meta_hbm_addr;
                        hbm_cmd_bursts <= 8'd1;
                        state          <= ST_META_FETCH_CMD;
                    end
                end

                ST_META_FETCH_CMD: begin
                    if (!hbm_cmd_valid) state <= ST_META_FETCH_DAT;
                end

                ST_META_FETCH_DAT: begin
                    if (hbm_rdata_valid) begin
                        meta_line_buf   <= hbm_rdata;
                        ltag_sram_ce    <= 1'b1;
                        ltag_sram_we    <= 1'b1;
                        ltag_sram_addr  <= ltag_set;
                        ltag_data_wdata <= hbm_rdata;
                        ltag_tag_wdata  <= {1'b1, 1'b0, req_mode4k_q, ltag_tag};
                        if (req_wr_q) begin
                            codec_cmd_valid  <= 1'b1;
                            codec_cmd_enc    <= 1'b1;
                            codec_cmd_mode4k <= req_mode4k_q;
                            codec_lane_id    <= rr_lane_ptr;
                            codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                            codec_in_bursts  <= raw_bursts;
                            rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                            lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                            state            <= ST_WR_INGRESS;
                        end else begin
                            state <= ST_RD_HBM_CMD;
                        end
                    end
                end

                ST_WR_INGRESS: begin
                    if (host_wdata_valid && codec_in_ready) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {1'b1, beat_cnt[6:0]};
                        buf_sram_wdata <= host_wdata;
                        if (beat_cnt == (raw_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            state    <= ST_WR_CODEC_WAIT;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_WR_CODEC_WAIT: begin
                    if (codec_out_valid) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {1'b0, beat_cnt[6:0]};
                        buf_sram_wdata <= codec_out_data;
                        beat_cnt       <= beat_cnt + 8'd1;
                    end
                    if (codec_done) begin
                        if (codec_bypass_flag || (codec_out_bursts > max_comp_b)) begin
                            req_bypass_q <= 1'b1;
                            xfer_bursts  <= raw_bursts;
                            new_tag_byte <= {1'b1, 7'd127};
                        end else begin
                            req_bypass_q <= 1'b0;
                            xfer_bursts  <= (codec_out_bursts == 8'd0) ? 8'd1 : codec_out_bursts;
                            new_tag_byte <= {1'b0, (codec_out_bursts == 8'd0) ? 7'd1 : codec_out_bursts[6:0]};
                        end
                        state <= ST_WR_HBM_CMD;
                    end
                end

                // Direct-Mapped Write: natural HBM physical address, ZERO allocator!
                ST_WR_HBM_CMD: begin
                    hbm_cmd_valid   <= 1'b1;
                    hbm_cmd_wr      <= 1'b1;
                    hbm_cmd_addr    <= direct_hbm_addr;
                    hbm_cmd_bursts  <= xfer_bursts;

                    buf_sram_ce     <= 1'b1;
                    buf_sram_we     <= 1'b0;
                    buf_sram_addr   <= {req_bypass_q, 7'd0};
                    beat_cnt        <= 8'd0;
                    buf_rd_idx      <= 8'd1;
                    wr_meta_updated <= 1'b0;
                    hbm_skid_valid  <= 1'b0;
                    state           <= ST_WR_HBM_PRE;
                end

                ST_WR_HBM_PRE: begin
                    if (!wr_meta_updated) begin
                        meta_line_buf   <= updated_meta_line;
                        ltag_sram_ce    <= 1'b1;
                        ltag_sram_we    <= 1'b1;
                        ltag_sram_addr  <= ltag_set;
                        ltag_data_wdata <= updated_meta_line;
                        ltag_tag_wdata  <= {1'b1, 1'b1, req_mode4k_q, ltag_tag};
                        wr_meta_updated <= 1'b1;
                    end
                    if (xfer_bursts > 8'd1) begin
                        buf_sram_ce   <= 1'b1;
                        buf_sram_we   <= 1'b0;
                        buf_sram_addr <= {req_bypass_q, 7'd1};
                        buf_rd_idx    <= 8'd2;
                    end
                    state <= ST_WR_HBM_DATA;
                end

                ST_WR_HBM_DATA: begin
                    if (hbm_wdata_ready) begin
                        hbm_skid_valid <= 1'b0;
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            state <= ST_COMPLETE;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                            if (buf_rd_idx < xfer_bursts) begin
                                buf_sram_ce   <= 1'b1;
                                buf_sram_we   <= 1'b0;
                                buf_sram_addr <= {req_bypass_q, buf_rd_idx[6:0]};
                                buf_rd_idx    <= buf_rd_idx + 8'd1;
                            end
                        end
                    end else if (!hbm_skid_valid) begin
                        hbm_skid_data  <= buf_sram_rdata;
                        hbm_skid_valid <= 1'b1;
                    end
                end

                ST_RD_HBM_CMD: begin
                    req_bypass_q   <= cur_bypass || !cur_valid;
                    xfer_bursts    <= cur_valid ? cur_bursts : raw_bursts;
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b0;
                    hbm_cmd_addr   <= direct_hbm_addr;
                    hbm_cmd_bursts <= cur_valid ? cur_bursts : raw_bursts;
                    beat_cnt       <= 8'd0;
                    if (!(cur_bypass || !cur_valid)) begin
                        codec_cmd_valid  <= 1'b1;
                        codec_cmd_enc    <= 1'b0;
                        codec_cmd_mode4k <= req_mode4k_q;
                        codec_lane_id    <= rr_lane_ptr;
                        codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                        codec_in_bursts  <= cur_bursts;
                        rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                        lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                    end
                    state <= ST_RD_STREAM;
                end

                ST_RD_STREAM: begin
                    if (hbm_rdata_valid && (req_bypass_q ? host_rdata_ready : codec_in_ready)) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            state    <= req_bypass_q ? ST_COMPLETE : ST_RD_CODEC_OUT;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_RD_CODEC_OUT: begin
                    if (codec_out_valid && host_rdata_ready) begin
                        if (beat_cnt == (raw_bursts - 8'd1)) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                ST_COMPLETE: begin
                    host_resp_valid   <= 1'b1;
                    host_resp_wr      <= req_wr_q;
                    host_resp_mode4k  <= req_mode4k_q;
                    host_resp_tag_hit <= req_tag_hit_q;
                    host_resp_bypass  <= req_bypass_q;
                    host_resp_bursts  <= xfer_bursts;
                    state             <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
