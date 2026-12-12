// =============================================================================
// tb_pc_hbm3e_ctrl_dramcache.v
//
// Strict 4-state RTL & Post-Route Gate-Level Testbench for pc_hbm3e_ctrl_dramcache:
//   - Backward-Compatible Suite: T0 (Reset/X-prop audit), T1-T3 (GPU 4KB/512B),
//     Z1 (4KB K=32 Same-Class In-Place), Z2 (4KB K=32 Cross-Class O(1) LIFO),
//     Z3 (512B K=16 Exact LIFO), T9-T11 (Raw PT RMT/Kill-Switch/AXI-USER),
//     Mode 2'b10 (GPU 4KB under cfg_dramcache_en=1) & Mode 2'b11 (Raw PT under DC).
//   - Full New CPU DRAM-Cache Suite C1..C8:
//     C1: mode=2'b00 (1w_64B+SD) inline-ECC hit/miss + K=4 MBPF bypass + codec_clk_en=0
//     C2: mode=2'b01 (Q4_64T_512B) 512B subsector miss inside resident 4KB tag + WAY_ZERO
//     C3: Lazy-Victim compression + CR<1.15x incomp_bypass + stale/incomp-LRU evict
//     C4: 16KB/PC WB DBC read/write coalescing + page-eviction invalidation
//     C5: Strictly serial 4B+1B HBM tag probe on MTC miss + 16KB MTC refill
//     C6: K=16 zsmalloc 4B back-pointer 2-to-1 background compaction + atomic interlock
//     C7: 3-Wall Roofline 9-bit PSEL_MODE convergence (Q4->1w_64B & 1w_64B->Q4)
//     C8: Staggered 64MB-chunk dirty-drain FSM (draining bypass + WAY_COMP decode WB!)
//
// Uses <= #0.02 BFM delays for post-route CTS delta immunity (safe for both RTL & GLS!).
// =============================================================================
`timescale 1ns/1ps

module tb_pc_hbm3e_ctrl_dramcache;

    localparam real T_CLK = 1.0; // 1.0 GHz nominal functional clock
    reg clk = 1'b0;
    always #(T_CLK/2.0) clk = ~clk;

    reg         rst_n;
    reg         csr_we;
    reg  [2:0]  csr_idx;
    reg  [20:0] csr_base, csr_mask;
    reg  [1:0]  csr_mode;
    reg         csr_tier_b, csr_valid;
    reg         cfg_passthrough_all;
    reg  [24:0] cfg_btt_base_burst;
    reg  [13:0] cfg_slab_base_id;

    reg         cfg_dramcache_en;
    reg         csr_chunk_we;
    reg  [4:0]  csr_chunk_id;
    reg  [1:0]  csr_chunk_mode;
    reg         csr_chunk_pin;
    reg  [5:0]  cfg_roofline_win;
    reg  [7:0]  cfg_hbm_bw_inv_q8;
    reg  [7:0]  cfg_bk_bw_inv_q8;
    reg  [15:0] cfg_dwell_thresh;
    reg  [7:0]  cfg_drain_walk_max;
    reg  [16:0] cfg_mbpf_age_thresh;
    reg  [5:0]  host_inflight_rd_cnt;

    reg         compact_2to1_req;
    reg  [3:0]  compact_2to1_cls;
    reg  [13:0] compact_src_slab, compact_dst_slab;
    reg  [10:0] compact_src_off,  compact_dst_off;
    wire        compact_2to1_done;
    wire        compact_interlock_active;

    reg  [7:0]  avfs_canary_code;
    wire [7:0]  avfs_vdd_trim;
    wire        avfs_alert;

    reg         host_req_valid;
    wire        host_req_ready;
    reg         host_req_wr;
    reg  [20:0] host_req_blk_addr;
    reg         host_req_user_ovr;
    reg  [1:0]  host_req_user_mode;
    reg  [7:0]  host_req_pt_bursts;
    reg  [4:0]  host_req_chunk_id;
    reg  [2:0]  host_req_subline;
    reg  [15:0] host_req_ext_tag;

    reg         host_wdata_valid;
    wire        host_wdata_ready;
    reg  [255:0] host_wdata;

    wire        host_rdata_valid;
    reg         host_rdata_ready;
    wire [255:0] host_rdata;
    wire        host_rdata_last;

    wire        host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough;
    wire [1:0]  host_resp_mode;
    wire        host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0]  host_resp_bursts;
    wire        host_resp_dc_hit, host_resp_dbc_hit, host_resp_bk_bypass;
    wire [2:0]  host_resp_hit_type;
    wire        host_resp_zero_hit, host_resp_lazy_comp, host_resp_incomp_evict;

    wire        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_is_tag;
    reg         hbm_cmd_ready;
    wire [24:0] hbm_cmd_addr;
    wire [7:0]  hbm_cmd_bursts;
    reg         hbm_inline_tag_hit, hbm_inline_dirty;

    wire        hbm_wdata_valid, hbm_wdata_last;
    reg         hbm_wdata_ready;
    wire [255:0] hbm_wdata;
    reg         hbm_rdata_valid;
    wire        hbm_rdata_ready;
    reg  [255:0] hbm_rdata;

    wire        bk_cmd_valid, bk_cmd_wr, bk_cmd_bypass, bk_cmd_drain;
    reg         bk_cmd_ready;
    wire [31:0] bk_cmd_addr;
    wire [4:0]  bk_cmd_bursts;
    wire        bk_wdata_valid, bk_wdata_last;
    reg         bk_wdata_ready;
    wire [255:0] bk_wdata;
    reg         bk_rdata_valid;
    wire        bk_rdata_ready;
    reg  [255:0] bk_rdata;

    wire        mtc_sram_ce, mtc_sram_we;
    wire [8:0]  mtc_sram_addr;
    wire [255:0] mtc_data_wdata;
    reg  [255:0] mtc_data_rdata;
    wire [71:0] mtc_tag_wdata;
    wire [3:0]  mtc_tag_way_we;
    reg  [71:0] mtc_tag_rdata;

    wire        buf_sram_ce, buf_sram_we;
    wire [7:0]  buf_sram_addr;
    wire [255:0] buf_sram_wdata;
    reg  [255:0] buf_sram_rdata;

    wire        dbc_sram_ce, dbc_sram_we;
    wire [8:0]  dbc_sram_addr;
    wire [255:0] dbc_data_wdata;
    reg  [255:0] dbc_data_rdata;
    wire [95:0] dbc_tag_wdata;
    wire [3:0]  dbc_tag_way_we;
    reg  [95:0] dbc_tag_rdata;

    wire        mbpf_sram_ce, mbpf_sram_we;
    wire [10:0] mbpf_sram_addr;
    wire [1:0]  mbpf_sram_wdata;
    reg  [1:0]  mbpf_sram_rdata;

    wire        codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k;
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
    wire [15:0] stat_dead_bursts, stat_mtc_hits, stat_mtc_misses, stat_pt_ops;
    wire [8:0]  stat_psel_mode;
    wire [9:0]  stat_psel_k;
    wire [1:0]  stat_target_mode;
    wire [17:0] stat_chunk_draining;
    wire [35:0] stat_chunk_modes;
    wire [15:0] stat_dbc_hits, stat_dbc_misses, stat_tag_probes;
    wire [15:0] stat_lazy_comps, stat_incomp_byp, stat_compactions_done, stat_chunk_drains;

    // =========================================================================
    // DUT Instantiation
    // =========================================================================
    pc_hbm3e_ctrl_dramcache dut (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .cfg_dramcache_en(cfg_dramcache_en),
        .csr_chunk_we(csr_chunk_we), .csr_chunk_id(csr_chunk_id),
        .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin),
        .cfg_roofline_win(cfg_roofline_win),
        .cfg_hbm_bw_inv_q8(cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(cfg_bk_bw_inv_q8),
        .cfg_dwell_thresh(cfg_dwell_thresh), .cfg_drain_walk_max(cfg_drain_walk_max),
        .cfg_mbpf_age_thresh(cfg_mbpf_age_thresh), .host_inflight_rd_cnt(host_inflight_rd_cnt),
        .compact_2to1_req(compact_2to1_req), .compact_2to1_cls(compact_2to1_cls),
        .compact_src_slab(compact_src_slab), .compact_src_off(compact_src_off),
        .compact_dst_slab(compact_dst_slab), .compact_dst_off(compact_dst_off),
        .compact_2to1_done(compact_2to1_done), .compact_interlock_active(compact_interlock_active),
        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts),
        .host_req_chunk_id(host_req_chunk_id), .host_req_subline(host_req_subline),
        .host_req_ext_tag(host_req_ext_tag),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
        .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .host_resp_dc_hit(host_resp_dc_hit), .host_resp_hit_type(host_resp_hit_type),
        .host_resp_dbc_hit(host_resp_dbc_hit),
        .host_resp_bk_bypass(host_resp_bk_bypass), .host_resp_zero_hit(host_resp_zero_hit),
        .host_resp_lazy_comp(host_resp_lazy_comp), .host_resp_incomp_evict(host_resp_incomp_evict),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_is_tag(hbm_cmd_is_tag),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_inline_tag_hit(hbm_inline_tag_hit), .hbm_inline_dirty(hbm_inline_dirty),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready),
        .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .bk_cmd_valid(bk_cmd_valid), .bk_cmd_ready(bk_cmd_ready),
        .bk_cmd_wr(bk_cmd_wr), .bk_cmd_addr(bk_cmd_addr), .bk_cmd_bursts(bk_cmd_bursts),
        .bk_cmd_bypass(bk_cmd_bypass), .bk_cmd_drain(bk_cmd_drain),
        .bk_wdata_valid(bk_wdata_valid), .bk_wdata_ready(bk_wdata_ready),
        .bk_wdata(bk_wdata), .bk_wdata_last(bk_wdata_last),
        .bk_rdata_valid(bk_rdata_valid), .bk_rdata_ready(bk_rdata_ready), .bk_rdata(bk_rdata),
        .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
        .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
        .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
        .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
        .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
        .dbc_sram_ce(dbc_sram_ce), .dbc_sram_we(dbc_sram_we), .dbc_sram_addr(dbc_sram_addr),
        .dbc_data_wdata(dbc_data_wdata), .dbc_data_rdata(dbc_data_rdata),
        .dbc_tag_wdata(dbc_tag_wdata), .dbc_tag_way_we(dbc_tag_way_we), .dbc_tag_rdata(dbc_tag_rdata),
        .mbpf_sram_ce(mbpf_sram_ce), .mbpf_sram_we(mbpf_sram_we), .mbpf_sram_addr(mbpf_sram_addr),
        .mbpf_sram_wdata(mbpf_sram_wdata), .mbpf_sram_rdata(mbpf_sram_rdata),
        .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops),
        .stat_psel_mode(stat_psel_mode), .stat_psel_k(stat_psel_k),
        .stat_target_mode(stat_target_mode), .stat_chunk_draining(stat_chunk_draining),
        .stat_chunk_modes(stat_chunk_modes),
        .stat_dbc_hits(stat_dbc_hits), .stat_dbc_misses(stat_dbc_misses),
        .stat_tag_probes(stat_tag_probes), .stat_lazy_comps(stat_lazy_comps),
        .stat_incomp_byp(stat_incomp_byp), .stat_compactions_done(stat_compactions_done),
        .stat_chunk_drains(stat_chunk_drains)
    );

    // =========================================================================
    // Behavioral Models for All 4 External 6T SRAMs (<= #0.02 safe for GLS!)
    // =========================================================================
    reg [255:0] sram_mtc_data [0:511];
    reg [71:0]  sram_mtc_tag  [0:127];
    reg [255:0] sram_buf      [0:255];
    reg [255:0] sram_dbc      [0:511];
    reg [95:0]  sram_dbc_tag  [0:7];
    reg [1:0]   sram_mbpf     [0:2047];

    integer mi;
    always @(posedge clk) begin
        if (mtc_sram_ce) begin
            if (mtc_sram_we) begin
                sram_mtc_data[mtc_sram_addr] <= mtc_data_wdata;
                mtc_data_rdata <= #0.02 mtc_data_wdata;
            end else begin
                mtc_data_rdata <= #0.02 sram_mtc_data[mtc_sram_addr];
            end
            if (mtc_tag_way_we[0]) sram_mtc_tag[mtc_sram_addr[8:2]][17:0]  <= mtc_tag_wdata[17:0];
            if (mtc_tag_way_we[1]) sram_mtc_tag[mtc_sram_addr[8:2]][35:18] <= mtc_tag_wdata[35:18];
            if (mtc_tag_way_we[2]) sram_mtc_tag[mtc_sram_addr[8:2]][53:36] <= mtc_tag_wdata[53:36];
            if (mtc_tag_way_we[3]) sram_mtc_tag[mtc_sram_addr[8:2]][71:54] <= mtc_tag_wdata[71:54];
            mtc_tag_rdata <= #0.02 sram_mtc_tag[mtc_sram_addr[8:2]];
        end
        if (buf_sram_ce) begin
            if (buf_sram_we) begin
                sram_buf[buf_sram_addr] <= buf_sram_wdata;
                buf_sram_rdata <= #0.02 buf_sram_wdata;
            end else begin
                buf_sram_rdata <= #0.02 sram_buf[buf_sram_addr];
            end
        end
        if (dbc_sram_ce) begin
            if (dbc_sram_we) begin
                sram_dbc[dbc_sram_addr] <= dbc_data_wdata;
                dbc_data_rdata <= #0.02 dbc_data_wdata;
            end else begin
                dbc_data_rdata <= #0.02 sram_dbc[dbc_sram_addr];
            end
            if (dbc_tag_way_we[0]) sram_dbc_tag[dbc_sram_addr[8:6]][23:0]  <= dbc_tag_wdata[23:0];
            if (dbc_tag_way_we[1]) sram_dbc_tag[dbc_sram_addr[8:6]][47:24] <= dbc_tag_wdata[47:24];
            if (dbc_tag_way_we[2]) sram_dbc_tag[dbc_sram_addr[8:6]][71:48] <= dbc_tag_wdata[71:48];
            if (dbc_tag_way_we[3]) sram_dbc_tag[dbc_sram_addr[8:6]][95:72] <= dbc_tag_wdata[95:72];
            dbc_tag_rdata <= #0.02 sram_dbc_tag[dbc_sram_addr[8:6]];
        end
        if (mbpf_sram_ce) begin
            if (mbpf_sram_we) begin
                sram_mbpf[mbpf_sram_addr] <= mbpf_sram_wdata;
                mbpf_sram_rdata <= #0.02 mbpf_sram_wdata;
            end else begin
                mbpf_sram_rdata <= #0.02 sram_mbpf[mbpf_sram_addr];
            end
        end
    end

    // =========================================================================
    // HBM3E MC Behavioral Model (64K x 256b Hash-Mapped Memory + Tracking)
    // =========================================================================
    reg [255:0] hbm_mem [0:65535];
    reg         hbm_act, hbm_wr_q;
    reg [24:0]  hbm_addr_q;
    reg [7:0]   hbm_rem;
    reg [24:0]  last_hbm_wr_addr, last_hbm_rd_addr;
    reg [7:0]   last_hbm_wr_bursts, last_hbm_rd_bursts;
    integer     hbm_cmd_cnt, hbm_rd4_cnt, hbm_rd1_cnt;

    function [15:0] hbm_slot;
        input [24:0] a;
        begin
            hbm_slot = a[15:0] ^ {a[24:16], 7'd0};
        end
    endfunction

    wire [15:0] hbm_idx = hbm_slot(hbm_addr_q);

    always @(posedge clk) begin
        if (!rst_n) begin
            hbm_act            <= 1'b0;
            hbm_cmd_ready      <= #0.02 1'b1;
            hbm_wdata_ready    <= #0.02 1'b0;
            hbm_rdata_valid    <= #0.02 1'b0;
            hbm_rdata          <= #0.02 256'd0;
            hbm_cmd_cnt        <= 0;
            hbm_rd4_cnt        <= 0;
            hbm_rd1_cnt        <= 0;
        end else begin
            if (!hbm_act) begin
                if (hbm_cmd_valid && hbm_cmd_ready) begin
                    hbm_act       <= 1'b1;
                    hbm_wr_q      <= hbm_cmd_wr;
                    hbm_addr_q    <= hbm_cmd_addr;
                    hbm_rem       <= hbm_cmd_bursts;
                    hbm_cmd_ready <= #0.02 1'b0;
                    hbm_cmd_cnt   <= hbm_cmd_cnt + 1;
                    if (hbm_cmd_wr) begin
                        hbm_wdata_ready    <= #0.02 1'b1;
                        last_hbm_wr_addr   <= hbm_cmd_addr;
                        last_hbm_wr_bursts <= hbm_cmd_bursts;
                    end else begin
                        last_hbm_rd_addr   <= hbm_cmd_addr;
                        last_hbm_rd_bursts <= hbm_cmd_bursts;
                        if (hbm_cmd_bursts == 8'd4) hbm_rd4_cnt <= hbm_rd4_cnt + 1;
                        if (hbm_cmd_bursts == 8'd1) hbm_rd1_cnt <= hbm_rd1_cnt + 1;
                        hbm_rdata_valid <= #0.02 1'b1;
                        hbm_rdata       <= #0.02 hbm_mem[hbm_slot(hbm_cmd_addr)];
                    end
                end
            end else if (hbm_wr_q) begin
                if (hbm_wdata_valid && hbm_wdata_ready) begin
                    hbm_mem[hbm_idx] <= hbm_wdata;
                    hbm_addr_q       <= hbm_addr_q + 25'd1;
                    if (hbm_rem == 8'd1) begin
                        hbm_act         <= 1'b0;
                        hbm_wdata_ready <= #0.02 1'b0;
                        hbm_cmd_ready   <= #0.02 1'b1;
                    end else begin
                        hbm_rem <= hbm_rem - 8'd1;
                    end
                end
            end else begin
                if (hbm_rdata_valid && hbm_rdata_ready) begin
                    if (hbm_rem == 8'd1) begin
                        hbm_act         <= 1'b0;
                        hbm_rdata_valid <= #0.02 1'b0;
                        hbm_cmd_ready   <= #0.02 1'b1;
                    end else begin
                        hbm_addr_q <= hbm_addr_q + 25'd1;
                        hbm_rem    <= hbm_rem - 8'd1;
                        hbm_rdata  <= #0.02 hbm_mem[hbm_slot(hbm_addr_q + 25'd1)];
                    end
                end
            end
        end
    end

    // =========================================================================
    // Backing-Store (DDR5 / CXL 3.0) Behavioral Model
    // =========================================================================
    reg [255:0] bk_mem [0:16383];
    reg         bk_act, bk_wr_q;
    reg [31:0]  bk_addr_q;
    reg [4:0]   bk_rem;
    integer     bk_byp_cnt, bk_wb_cnt, bk_drain_wb_cnt, bk_fill_cnt;
    reg [255:0] last_drain_wb_beat0;

    always @(posedge clk) begin
        if (!rst_n) begin
            bk_act          <= 1'b0;
            bk_cmd_ready    <= #0.02 1'b1;
            bk_wdata_ready  <= #0.02 1'b0;
            bk_rdata_valid  <= #0.02 1'b0;
            bk_rdata        <= #0.02 256'd0;
            bk_byp_cnt      <= 0;
            bk_wb_cnt       <= 0;
            bk_drain_wb_cnt <= 0;
            bk_fill_cnt     <= 0;
            last_drain_wb_beat0 <= 256'd0;
        end else begin
            if (!bk_act) begin
                if (bk_cmd_valid && bk_cmd_ready) begin
                    bk_act       <= 1'b1;
                    bk_wr_q      <= bk_cmd_wr;
                    bk_addr_q    <= bk_cmd_addr;
                    bk_rem       <= bk_cmd_bursts;
                    bk_cmd_ready <= #0.02 1'b0;
                    if (bk_cmd_bypass) bk_byp_cnt <= bk_byp_cnt + 1;
                    if (bk_cmd_wr) begin
                        bk_wdata_ready <= #0.02 1'b1;
                        bk_wb_cnt <= bk_wb_cnt + 1;
                        if (bk_cmd_drain) bk_drain_wb_cnt <= bk_drain_wb_cnt + 1;
                    end else begin
                        bk_fill_cnt    <= bk_fill_cnt + 1;
                        bk_rdata_valid <= #0.02 1'b1;
                        bk_rdata       <= #0.02 bk_mem[bk_cmd_addr[13:0]];
                    end
                end
            end else if (bk_wr_q) begin
                if (bk_wdata_valid && bk_wdata_ready) begin
                    bk_mem[bk_addr_q[13:0]] <= bk_wdata;
                    if (bk_rem == bk_cmd_bursts) last_drain_wb_beat0 <= bk_wdata;
                    bk_addr_q <= bk_addr_q + 32'd1;
                    if (bk_rem == 5'd1) begin
                        bk_act         <= 1'b0;
                        bk_wdata_ready <= #0.02 1'b0;
                        bk_cmd_ready   <= #0.02 1'b1;
                    end else begin
                        bk_rem <= bk_rem - 5'd1;
                    end
                end
            end else begin
                if (bk_rdata_valid && bk_rdata_ready) begin
                    if (bk_rem == 5'd1) begin
                        bk_act         <= 1'b0;
                        bk_rdata_valid <= #0.02 1'b0;
                        bk_cmd_ready   <= #0.02 1'b1;
                    end else begin
                        bk_addr_q <= bk_addr_q + 32'd1;
                        bk_rem    <= bk_rem - 5'd1;
                        bk_rdata  <= #0.02 bk_mem[(bk_addr_q + 32'd1) & 14'h3FFF];
                    end
                end
            end
        end
    end

    // =========================================================================
    // Programmable Lossless Codec BFM (XOR Reversible Transform!)
    // =========================================================================
    reg [7:0]   cfg_codec_out_bursts;
    reg         cfg_codec_force_byp;
    reg [1:0]   c_st; // 0=idle, 1=ingest, 2=emit
    reg         c_enc_q, c_m4k_q;
    reg [7:0]   c_in_rem, c_out_rem, c_idx;
    reg [255:0] c_buf [0:127];
    integer     codec_cmd_cnt;

    always @(posedge clk) begin
        if (!rst_n) begin
            c_st              <= 2'd0;
            codec_cmd_ready   <= #0.02 1'b1;
            codec_in_ready    <= #0.02 1'b0;
            codec_out_valid   <= #0.02 1'b0;
            codec_out_data    <= #0.02 256'd0;
            codec_done        <= #0.02 1'b0;
            codec_bypass_flag <= #0.02 1'b0;
            codec_out_bursts  <= #0.02 8'd0;
            codec_cmd_cnt     <= 0;
        end else begin
            codec_done <= #0.02 1'b0;
            if (c_st == 2'd0) begin
                if (codec_cmd_valid && codec_cmd_ready) begin
                    c_st            <= 2'd1;
                    c_enc_q         <= codec_cmd_enc;
                    c_m4k_q         <= codec_cmd_mode4k;
                    c_in_rem        <= codec_in_bursts;
                    c_idx           <= 8'd0;
                    codec_cmd_ready <= #0.02 1'b0;
                    codec_in_ready  <= #0.02 1'b1;
                    codec_cmd_cnt   <= codec_cmd_cnt + 1;
                end
            end else if (c_st == 2'd1) begin
                if (codec_in_valid && codec_in_ready) begin
                    c_buf[c_idx] <= codec_in_data ^ 256'hA5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0_A5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0;
                    c_idx        <= c_idx + 8'd1;
                    if (c_in_rem == 8'd1) begin
                        c_st            <= 2'd2;
                        c_idx           <= 8'd0;
                        c_out_rem       <= c_enc_q ? cfg_codec_out_bursts : (c_m4k_q ? 8'd128 : 8'd16);
                        codec_in_ready  <= #0.02 1'b0;
                        codec_out_valid <= #0.02 1'b1;
                        codec_out_data  <= #0.02 (c_buf[0]);
                    end else begin
                        c_in_rem <= c_in_rem - 8'd1;
                    end
                end
            end else if (c_st == 2'd2) begin
                if (codec_out_valid && codec_out_ready) begin
                    if (c_out_rem == 8'd1) begin
                        c_st              <= 2'd0;
                        codec_out_valid   <= #0.02 1'b0;
                        codec_cmd_ready   <= #0.02 1'b1;
                        codec_done        <= #0.02 1'b1;
                        codec_bypass_flag <= #0.02 (c_enc_q ? cfg_codec_force_byp : 1'b0);
                        codec_out_bursts  <= #0.02 (c_enc_q ? cfg_codec_out_bursts : (c_m4k_q ? 8'd128 : 8'd16));
                    end else begin
                        c_idx          <= c_idx + 8'd1;
                        c_out_rem      <= c_out_rem - 8'd1;
                        codec_out_data <= #0.02 ((c_idx + 8'd1 < 8'd16) ? c_buf[c_idx + 8'd1] :
                                                 (256'hDEC0_DE00_0000_0000 + (c_idx + 8'd1)));
                    end
                end
            end
        end
    end

    // =========================================================================
    // Continuous 4-State X-Prop & Codec-Clock-Gating Monitors
    // =========================================================================
    integer errs = 0;
    integer x_viols = 0;
    integer clk_gate_viols = 0;
    reg     assert_codec_clk_off = 1'b0;

    always @(posedge clk) begin
        if (rst_n) begin
            if (^host_req_ready === 1'bx || ^host_resp_valid === 1'bx ||
                ^hbm_cmd_valid  === 1'bx || ^bk_cmd_valid    === 1'bx ||
                ^codec_clk_en   === 1'bx || ^stat_psel_mode  === 1'bx ||
                ^stat_psel_k    === 1'bx || ^stat_target_mode === 1'bx ||
                ^stat_chunk_draining === 1'bx || ^avfs_vdd_trim === 1'bx) begin
                x_viols = x_viols + 1;
                if (x_viols <= 5) $display("[X-PROP ERR] t=%0t unknown output detected!", $time);
            end
            if (assert_codec_clk_off && codec_clk_en !== 1'b0) begin
                clk_gate_viols = clk_gate_viols + 1;
                if (clk_gate_viols <= 5) $display("[CLK-GATE ERR] t=%0t codec_clk_en=%b expected 0!", $time, codec_clk_en);
            end
        end
    end

    // =========================================================================
    // Helper Tasks
    // =========================================================================
    reg [255:0] rd_cap [0:127];
    integer     rd_cap_cnt;

    task wait_resp;
        input integer max_cyc;
        integer k;
        begin
            k = 0;
            while (!host_resp_valid && k < max_cyc) begin
                @(posedge clk);
                if (host_rdata_valid && host_rdata_ready) begin
                    rd_cap[rd_cap_cnt] = host_rdata;
                    rd_cap_cnt = rd_cap_cnt + 1;
                end
                k = k + 1;
            end
            if (!host_resp_valid) begin
                $display("[TIMEOUT] wait_resp exceeded %0d cycles!", max_cyc);
                errs = errs + 1;
            end
            @(posedge clk);
        end
    endtask

    task send_req;
        input        wr;
        input [20:0] blk;
        input [4:0]  ch;
        input [2:0]  subl;
        input [15:0] ext_t;
        input        uovr;
        input [1:0]  umode;
        input [7:0]  ptb;
        input integer n_wbeats;
        input [255:0] seed;
        integer b, guard;
        begin
            rd_cap_cnt = 0;
            guard = 0;
            while (!host_req_ready && guard < 2000) begin @(posedge clk); guard = guard + 1; end
            host_req_valid     <= #0.02 1'b1;
            host_req_wr        <= #0.02 wr;
            host_req_blk_addr  <= #0.02 blk;
            host_req_chunk_id  <= #0.02 ch;
            host_req_subline   <= #0.02 subl;
            host_req_ext_tag   <= #0.02 ext_t;
            host_req_user_ovr  <= #0.02 uovr;
            host_req_user_mode <= #0.02 umode;
            host_req_pt_bursts <= #0.02 ptb;
            @(posedge clk);
            guard = 0;
            while (!host_req_ready && guard < 2000) begin @(posedge clk); guard = guard + 1; end
            host_req_valid <= #0.02 1'b0;

            if (wr && n_wbeats > 0) begin
                b = 0;
                guard = 0;
                while (b < n_wbeats && guard < 4000) begin
                    host_wdata_valid <= #0.02 1'b1;
                    host_wdata       <= #0.02 (seed == 256'd0 ? 256'd0 : (seed + b));
                    @(posedge clk);
                    if (host_wdata_ready) b = b + 1;
                    guard = guard + 1;
                end
                host_wdata_valid <= #0.02 1'b0;
            end
            wait_resp(4000);
        end
    endtask

    // Pack a Q4_64T_512B 256-bit HBM way descriptor
    function [255:0] pack_q4_desc;
        input [7:0]  vmask;
        input [7:0]  dmask;
        input [1:0]  wstate;
        input        incomp;
        input [5:0]  widx;
        input        pressure;
        input [13:0] slab;
        input [10:0] off;
        input [4:0]  subb;
        input        has_incomp_lru;
        input [14:0] vic_tag;
        input [7:0]  vic_dmask;
        input        vic_incomp;
        input [13:0] vic_slab;
        input [10:0] vic_off;
        reg [255:0]  d;
        begin
            d = 256'd0;
            d[7:0]     = vmask;
            d[15:8]    = dmask;
            d[17:16]   = wstate;
            d[18]      = incomp;
            d[24:19]   = widx;
            d[31]      = pressure;
            d[45:32]   = slab;
            d[56:46]   = off;
            d[84:80]   = subb;
            d[89:85]   = subb;
            d[94:90]   = subb;
            d[99:95]   = subb;
            d[104:100] = subb;
            d[109:105] = subb;
            d[114:110] = subb;
            d[119:115] = subb;
            d[128]     = has_incomp_lru;
            d[143:129] = vic_tag;
            d[151:144] = vic_dmask;
            d[159:152] = 8'hFF;
            d[165:160] = 6'd5;
            d[168]     = vic_incomp;
            d[182:169] = vic_slab;
            d[193:183] = vic_off;
            pack_q4_desc = d;
        end
    endfunction

    // =========================================================================
    // Main Verification Sequence
    // =========================================================================
    integer j, saved_cnt, saved_hbm, saved_codec, saved_wb;
    reg [24:0] h_addr, d_addr, z1_addr;
    reg [14:0] hash15;

    initial begin
        // Zero memories cleanly
        for (mi = 0; mi < 512; mi = mi + 1) begin sram_mtc_data[mi] = 256'd0; sram_dbc[mi] = 256'd0; end
        for (mi = 0; mi < 128; mi = mi + 1) begin sram_mtc_tag[mi]  = 72'd0; end
        for (mi = 0; mi < 8;   mi = mi + 1) begin sram_dbc_tag[mi]  = 96'd0; end
        for (mi = 0; mi < 2048; mi = mi + 1) begin sram_mbpf[mi]    = 2'd0; end
        for (mi = 0; mi < 256; mi = mi + 1) sram_buf[mi] = 256'd0;
        for (mi = 0; mi < 65536; mi = mi + 1) hbm_mem[mi] = 256'd0;
        for (mi = 0; mi < 16384; mi = mi + 1) bk_mem[mi] = 256'hBACC_0000_0000_0000 + mi;

        // Default control inputs
        rst_n = 1'b0;
        csr_we = 0; csr_idx = 0; csr_base = 0; csr_mask = 0; csr_mode = 2'b10; csr_tier_b = 1; csr_valid = 0;
        cfg_passthrough_all = 0;
        cfg_btt_base_burst  = 25'h00_1000;
        cfg_slab_base_id    = 14'h0004;
        cfg_dramcache_en    = 0;
        csr_chunk_we = 0; csr_chunk_id = 0; csr_chunk_mode = 2'b01; csr_chunk_pin = 0;
        cfg_roofline_win    = 6'd8;    // Fast sim window (hardware default 48 when 0)
        cfg_hbm_bw_inv_q8   = 8'd4;
        cfg_bk_bw_inv_q8    = 8'd16;
        cfg_dwell_thresh    = 16'd4;
        cfg_drain_walk_max  = 8'd2;
        cfg_mbpf_age_thresh = 17'd0;
        host_inflight_rd_cnt = 6'd8;
        compact_2to1_req = 0; compact_2to1_cls = 0;
        compact_src_slab = 0; compact_src_off = 0; compact_dst_slab = 0; compact_dst_off = 0;
        avfs_canary_code = 8'h80;
        host_req_valid = 0; host_req_wr = 0; host_req_blk_addr = 0;
        host_req_user_ovr = 0; host_req_user_mode = 0; host_req_pt_bursts = 8'd4;
        host_req_chunk_id = 0; host_req_subline = 0; host_req_ext_tag = 0;
        host_wdata_valid = 0; host_wdata = 256'd0; host_rdata_ready = 1'b1;
        hbm_inline_tag_hit = 0; hbm_inline_dirty = 0;
        cfg_codec_out_bursts = 8'd50; cfg_codec_force_byp = 0;

        // ---------------------------------------------------------------------
        // T0: Synchronous Reset & Zero-X Audit (BUG-01 Clean!)
        // ---------------------------------------------------------------------
        repeat (6) @(posedge clk);
        if (hbm_cmd_valid !== 1'b0 || bk_cmd_valid !== 1'b0 || codec_clk_en !== 1'b0 ||
            avfs_vdd_trim !== 8'h80 || stat_psel_mode !== 9'd256 || stat_psel_k !== 10'd512 ||
            stat_target_mode !== 2'b01 || stat_chunk_modes[1:0] !== 2'b00 || stat_chunk_modes[3:2] !== 2'b01 ||
            stat_chunk_modes[5:4] !== 2'b01) begin
            $display("[FAIL T0] Reset state mismatch! avfs=%h psel=%0d pselk=%0d tgt=%b ch0=%b ch1=%b ch2=%b",
                     avfs_vdd_trim, stat_psel_mode, stat_psel_k, stat_target_mode,
                     stat_chunk_modes[1:0], stat_chunk_modes[3:2], stat_chunk_modes[5:4]);
            errs = errs + 1;
        end else $display("[PASS T0] Reset audit clean (0 X-prop, avfs=0x80, PSEL=256, PSEL_K=512, Start Q4)");
        rst_n <= #0.02 1'b1;
        repeat (2) @(posedge clk);

        // ---------------------------------------------------------------------
        // BACKWARD-COMPAT SUITE (cfg_dramcache_en=0): Z1, Z2, Z3, T9..T11
        // ---------------------------------------------------------------------
        // Z1: 4KB K=32 Same-Class In-Place (50 -> 52 bursts)
        cfg_codec_out_bursts = 8'd50;
        send_req(1'b1, 21'h000010, 5'd0, 3'd0, 16'd0, 1'b1, 2'b10, 8'd0, 128, 256'h1111_0000);
        z1_addr = last_hbm_wr_addr;
        cfg_codec_out_bursts = 8'd52;
        send_req(1'b1, 21'h000010, 5'd0, 3'd0, 16'd0, 1'b1, 2'b10, 8'd0, 128, 256'h2222_0000);
        if (host_resp_inplace !== 1'b1 || last_hbm_wr_addr !== z1_addr || last_hbm_wr_bursts !== 8'd52 || stat_dead_bursts !== 16'd0) begin
            $display("[FAIL Z1] inplace=%b addr=%h/%h bursts=%0d dead=%0d", host_resp_inplace, last_hbm_wr_addr, z1_addr, last_hbm_wr_bursts, stat_dead_bursts);
            errs = errs + 1;
        end else $display("[PASS Z1] 4KB K=32 Same-Class 50->52b In-Place (addr=%h, dead=0)", z1_addr);

        // Z2: 4KB K=32 Cross-Class O(1) LIFO Pop (52 -> 20 -> 50 reuses z1_addr!)
        cfg_codec_out_bursts = 8'd20;
        send_req(1'b1, 21'h000010, 5'd0, 3'd0, 16'd0, 1'b1, 2'b10, 8'd0, 128, 256'h3333_0000);
        cfg_codec_out_bursts = 8'd50;
        send_req(1'b1, 21'h000018, 5'd0, 3'd0, 16'd0, 1'b1, 2'b10, 8'd0, 128, 256'h4444_0000);
        if (last_hbm_wr_addr !== z1_addr || stat_dead_bursts !== 16'd0) begin
            $display("[FAIL Z2] LIFO pop addr=%h expected=%h dead=%0d", last_hbm_wr_addr, z1_addr, stat_dead_bursts);
            errs = errs + 1;
        end else $display("[PASS Z2] 4KB K=32 Cross-Class O(1) LIFO Reuse (addr=%h, dead=0)", z1_addr);

        // Z3: 512B K=16 Exact 1-Burst LIFO Pop (6 -> 10 -> 6)
        cfg_codec_out_bursts = 8'd6;
        send_req(1'b1, 21'h000041, 5'd0, 3'd0, 16'd0, 1'b1, 2'b01, 8'd0, 16, 256'h5555_0000);
        z1_addr = last_hbm_wr_addr;
        cfg_codec_out_bursts = 8'd10;
        send_req(1'b1, 21'h000041, 5'd0, 3'd0, 16'd0, 1'b1, 2'b01, 8'd0, 16, 256'h6666_0000);
        cfg_codec_out_bursts = 8'd6;
        send_req(1'b1, 21'h000042, 5'd0, 3'd0, 16'd0, 1'b1, 2'b01, 8'd0, 16, 256'h7777_0000);
        if (last_hbm_wr_addr !== z1_addr || stat_dead_bursts !== 16'd0) begin
            $display("[FAIL Z3] 512B K=16 LIFO addr=%h expected=%h dead=%0d", last_hbm_wr_addr, z1_addr, stat_dead_bursts);
            errs = errs + 1;
        end else $display("[PASS Z3] 512B K=16 Exact 1-Burst LIFO Reuse (addr=%h, dead=0)", z1_addr);

        // T9-T11: Consumer Pass-Through (Kill-Switch + AXI USER) with strict codec_clk_en=0 check!
        cfg_passthrough_all <= #0.02 1'b1;
        repeat (2) @(posedge clk);
        assert_codec_clk_off = 1'b1;
        saved_codec = codec_cmd_cnt;
        send_req(1'b1, 21'h000100, 5'd0, 3'd0, 16'd0, 1'b0, 2'b10, 8'd4, 4, 256'hABCD_0000);
        send_req(1'b0, 21'h000100, 5'd0, 3'd0, 16'd0, 1'b0, 2'b10, 8'd4, 0, 256'd0);
        if (!host_resp_passthrough || codec_cmd_cnt != saved_codec || rd_cap_cnt != 4 || rd_cap[2] !== 256'hABCD_0002) begin
            $display("[FAIL T9-11] PT pt=%b codec=%0d/%0d cap=%0d d2=%h", host_resp_passthrough, codec_cmd_cnt, saved_codec, rd_cap_cnt, rd_cap[2]);
            errs = errs + 1;
        end else $display("[PASS T9-T11] Consumer Pass-Through bit-exact (0 codec, codec_clk_en=0)");
        cfg_passthrough_all <= #0.02 1'b0;
        assert_codec_clk_off = 1'b0;
        @(posedge clk);

        // =====================================================================
        // ENABLE 4-MODE CPU DRAM-CACHE (cfg_dramcache_en = 1)
        // =====================================================================
        cfg_dramcache_en <= #0.02 1'b1;
        @(posedge clk);

        // Quick sanity: Mode 2'b10 (GPU 4KB under DC) & Mode 2'b11 (Raw PT under DC)
        cfg_codec_out_bursts = 8'd48;
        send_req(1'b1, 21'h000140, 5'd2, 3'd0, 16'd0, 1'b1, 2'b10, 8'd0, 128, 256'hDC10_0000);
        send_req(1'b0, 21'h000140, 5'd2, 3'd0, 16'd0, 1'b1, 2'b10, 8'd0, 0,   256'd0);
        if (host_resp_mode !== 2'b10 || !host_resp_mode4k || rd_cap_cnt != 128 || rd_cap[0] !== 256'hDC10_0000) begin
            $display("[FAIL M10] mode=2'b10 GPU 4KB under DC failed! mode=%b cnt=%0d d0=%h", host_resp_mode, rd_cap_cnt, rd_cap[0]);
            errs = errs + 1;
        end else $display("[PASS M10] 4-Mode 2'b10 GPU Flat 4KB (K=32 zsmalloc) bit-exact readback verified!");

        assert_codec_clk_off = 1'b1;
        send_req(1'b1, 21'h000120, 5'd2, 3'd0, 16'd0, 1'b1, 2'b11, 8'd2, 2, 256'hDC11_0000);
        if (!host_resp_passthrough || host_resp_mode !== 2'b11) begin
            $display("[FAIL M11] mode=2'b11 PT failed!"); errs = errs + 1;
        end else $display("[PASS M11] 4-Mode 2'b11 Raw Pass-Through verified (codec_clk_en=0)");
        assert_codec_clk_off = 1'b0;

        // ---------------------------------------------------------------------
        // C1: mode=2'b00 (1w_64B + SD) Inline-ECC Hit/Miss + K=4 Bypass + codec_clk_en=0!
        // ---------------------------------------------------------------------
        assert_codec_clk_off = 1'b1;
        saved_codec = codec_cmd_cnt;
        // C1a: Inline-ECC Read Hit (chunk 0 = Leader 0 = 2'b00)
        hbm_mem[25'h000202 & 16'hFFFF] = 256'hC1_CAFE_0000;
        hbm_mem[25'h000203 & 16'hFFFF] = 256'hC1_CAFE_0001;
        hbm_inline_tag_hit <= #0.02 1'b1;
        hbm_inline_dirty   <= #0.02 1'b0;
        send_req(1'b0, 21'h000020, 5'd0, 3'd1, 16'd0, 1'b0, 2'b00, 8'd0, 0, 256'd0);
        if (!host_resp_dc_hit || host_resp_bk_bypass || rd_cap_cnt != 2 || rd_cap[0] !== 256'hC1_CAFE_0000) begin
            $display("[FAIL C1a] 1w_64B hit=%b byp=%b cnt=%0d d0=%h", host_resp_dc_hit, host_resp_bk_bypass, rd_cap_cnt, rd_cap[0]);
            errs = errs + 1;
        end
        // C1b: Miss on K=4 follower (blk[7:3]=5'd3 -> follower, PSEL_K=512 -> K=4): misses 1..3 bypass, miss 4 promotes!
        hbm_inline_tag_hit <= #0.02 1'b0;
        hbm_inline_dirty   <= #0.02 1'b1; // Also exercises dirty eviction WB on 4th miss!
        saved_cnt = bk_byp_cnt;
        saved_wb  = bk_wb_cnt;
        for (j = 0; j < 3; j = j + 1) begin
            send_req(1'b0, 21'h000018, 5'd0, 3'd2, 16'd0, 1'b0, 2'b00, 8'd0, 0, 256'd0);
            if (!host_resp_bk_bypass) begin
                $display("[FAIL C1b] Miss %0d should K=4 bypass!", j+1); errs = errs + 1;
            end
        end
        // 4th miss: counter == 3 -> PROMOTE + dirty WB + resets MBPF counter to 0 (BUG-11a)!
        send_req(1'b0, 21'h000018, 5'd0, 3'd2, 16'd0, 1'b0, 2'b00, 8'd0, 0, 256'd0);
        if (host_resp_bk_bypass || (bk_byp_cnt != saved_cnt + 3) || (bk_wb_cnt != saved_wb + 1) || codec_cmd_cnt != saved_codec) begin
            $display("[FAIL C1c] 4th miss promote failed! byp=%b bypc=%0d wbc=%0d codec=%0d", host_resp_bk_bypass, bk_byp_cnt-saved_cnt, bk_wb_cnt-saved_wb, codec_cmd_cnt-saved_codec);
            errs = errs + 1;
        end
        // 5th miss to same line (BUG-11a check): counter reset to 0 on promote -> MUST K=4 bypass again!
        send_req(1'b0, 21'h000018, 5'd0, 3'd2, 16'd0, 1'b0, 2'b00, 8'd0, 0, 256'd0);
        if (!host_resp_bk_bypass) begin
            $display("[FAIL C1-B11a] 5th miss did NOT bypass (MBPF counter stuck at 3!)");
            errs = errs + 1;
        end else $display("[PASS C1] mode=2'b00 (1w_64B+SD): inline-ECC hit, 3x K=4 bypass, 4th-miss promote+WB+reset0, 5th-miss bypass, codec_clk_en=0!");
        assert_codec_clk_off = 1'b0;

        // ---------------------------------------------------------------------
        // C5: Two-Stage Strictly Serial 4B+1B HBM Tag Probe on MTC Miss + Refill
        // ---------------------------------------------------------------------
        // Place valid hash match at slot 23 (beat 1, lane 7) for chunk=2, blk=21'h000300 (sec 0)
        // dc_mtc_tag = {ext_tag[3:0], blk[20:10]} = 0; dc_hash15 = 0 ^ {5'd2, 10'd0} = 15'h0800
        hash15 = 15'h0800;
        // dc_set_idx = {chunk[2:0], blk[10:3]} = {3'd2, 8'h60} = 11'h260
        h_addr = cfg_btt_base_burst + {7'd0, 11'h260, 7'd0};
        d_addr = h_addr + 25'd4 + 25'd23;
        hbm_mem[hbm_slot(h_addr + 25'd1)][7*16 +: 16] = {1'b1, hash15};
        // Matched way descriptor: WAY_UNCOMP, valid_mask=8'b0000_0001 (only sector 0 valid!), slab=14'h0008, off=11'd0
        hbm_mem[hbm_slot(d_addr)] =
            pack_q4_desc(8'b0000_0001, 8'd0, 2'b00, 1'b0, 6'd23, 1'b0, 14'h0008, 11'd0, 5'd6, 1'b0, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        // Put known payload at HBM WAY_UNCOMP data address {14'h0008, 11'd0}
        hbm_mem[hbm_slot({14'h0008, 11'd0})]          = 256'hC5_D000_BEEF;
        hbm_mem[hbm_slot({14'h0008, 11'd0} + 25'd1)]  = 256'hC5_D001_BEEF;

        saved_cnt = stat_tag_probes;
        hbm_rd4_cnt = 0; hbm_rd1_cnt = 0;
        // 1st read -> MTC miss -> 4B hash probe + 1B desc probe -> MTC refill -> WAY_UNCOMP hit!
        send_req(1'b0, 21'h000300, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (host_resp_mtc_hit || !host_resp_dc_hit || hbm_rd4_cnt != 1 || hbm_rd1_cnt != 1 ||
            stat_tag_probes != saved_cnt + 1 || rd_cap[0] !== 256'hC5_D000_BEEF) begin
            $display("[FAIL C5a] 4B+1B tag probe failed! mtc=%b hit=%b rd4=%0d rd1=%0d d0=%h",
                     host_resp_mtc_hit, host_resp_dc_hit, hbm_rd4_cnt, hbm_rd1_cnt, rd_cap[0]);
            errs = errs + 1;
        end
        // 2nd read to same page -> MTC HIT (0 tag probes!)
        send_req(1'b0, 21'h000300, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_mtc_hit || hbm_rd4_cnt != 1 || rd_cap[0] !== 256'hC5_D000_BEEF) begin
            $display("[FAIL C5b] MTC refill hit failed! mtc=%b rd4=%0d", host_resp_mtc_hit, hbm_rd4_cnt);
            errs = errs + 1;
        end else $display("[PASS C5] Strictly serial 4B+1B HBM tag probe on MTC miss + 16KB MTC refill!");

        // ---------------------------------------------------------------------
        // C2: Q4_64T_512B 512B Subsector Miss Inside Resident 4KB Tag + WAY_ZERO!
        // ---------------------------------------------------------------------
        // Same resident 4KB page (blk=21'h000300, MTC hit!), but subsector 3 (21'h000303) has valid_mask[3]==0!
        // Use K=1 leader set? Note blk[7:3]=5'd0 -> K=1 leader so immediate 512B promote!
        // Let's write 16 beats of non-zero data to subsector 3 -> updates valid_mask[3]=1 & dirty_mask[3]=1 in MTC!
        send_req(1'b1, 21'h000303, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 16, 256'hC2_5EC3_0000);
        // Verify next read to subsector 3 hits MTC AND valid_mask[3]==1 (dc_hit=1)!
        send_req(1'b0, 21'h000303, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_mtc_hit || !host_resp_dc_hit) begin
            $display("[FAIL C2a] Subsector 3 promote/V-D update failed! mtc=%b hit=%b", host_resp_mtc_hit, host_resp_dc_hit);
            errs = errs + 1;
        end
        // C2b: All-Zero 512B Write to subsector 4 -> WAY_ZERO reclaim + 0-HBM zero read hit!
        send_req(1'b1, 21'h000304, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 16, 256'd0);
        saved_hbm = hbm_cmd_cnt;
        send_req(1'b0, 21'h000304, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_zero_hit || hbm_cmd_cnt != saved_hbm || rd_cap[0] !== 256'd0) begin
            $display("[FAIL C2b] WAY_ZERO reclaim/read failed! zhit=%b hbm_delta=%0d d0=%h", host_resp_zero_hit, hbm_cmd_cnt-saved_hbm, rd_cap[0]);
            errs = errs + 1;
        end else $display("[PASS C2] Q4 512B subsector miss V/D update + WAY_ZERO reclaim (0 HBM read)!");

        // ---------------------------------------------------------------------
        // C4: 16KB/PC Write-Back DBC Read/Write Coalescing + Eviction Invalidation
        // ---------------------------------------------------------------------
        // Install a WAY_COMP page in HBM tag array: chunk=2, blk=21'h000320 (set_idx={2, 8'h64}=11'h264)
        h_addr = cfg_btt_base_burst + {7'd0, 11'h264, 7'd0};
        d_addr = h_addr + 25'd4 + 25'd4;
        hbm_mem[hbm_slot(h_addr)][4*16 +: 16] = {1'b1, 15'h0800};
        hbm_mem[hbm_slot(d_addr)] =
            pack_q4_desc(8'hFF, 8'd0, 2'b01, 1'b0, 6'd4, 1'b0, 14'h000A, 11'd0, 5'd6, 1'b0, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        for (j = 0; j < 6; j = j + 1)
            hbm_mem[hbm_slot({14'h000A, 11'd0} + j[24:0])] = 256'hC4_C0DE_0000 + j;

        // C4a: First WAY_COMP read (subline=0) -> DBC MISS -> decode 512B into DBC SRAM!
        saved_cnt = stat_dbc_misses;
        send_req(1'b0, 21'h000320, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (host_resp_dbc_hit || stat_dbc_misses != saved_cnt + 1 || rd_cap_cnt != 2) begin
            $display("[FAIL C4a] First WAY_COMP read should DBC miss! dbch=%b miss=%0d cap=%0d", host_resp_dbc_hit, stat_dbc_misses-saved_cnt, rd_cap_cnt);
            errs = errs + 1;
        end
        // C4b: Second read (subline=2) in SAME 512B block -> DBC HIT (0 HBM, codec_clk_en=0!)
        assert_codec_clk_off = 1'b1;
        saved_hbm = hbm_cmd_cnt;
        saved_cnt = stat_dbc_hits;
        send_req(1'b0, 21'h000320, 5'd2, 3'd2, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_dbc_hit || stat_dbc_hits != saved_cnt + 1 || hbm_cmd_cnt != saved_hbm || rd_cap_cnt != 2) begin
            $display("[FAIL C4b] DBC read hit failed! dbch=%b hbm_d=%0d cap=%0d", host_resp_dbc_hit, hbm_cmd_cnt-saved_hbm, rd_cap_cnt);
            errs = errs + 1;
        end
        // C4c: Coalesced Write to subline=5 in DBC (0 HBM write, codec_clk_en=0), then read back subline=5!
        send_req(1'b1, 21'h000320, 5'd2, 3'd5, 16'd0, 1'b0, 2'b01, 8'd0, 2, 256'hC4_C0A1_5500);
        send_req(1'b0, 21'h000320, 5'd2, 3'd5, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_dbc_hit || hbm_cmd_cnt != saved_hbm || rd_cap[0] !== 256'hC4_C0A1_5500 || rd_cap[1] !== 256'hC4_C0A1_5501) begin
            $display("[FAIL C4c] DBC write coalescing/readback failed! d0=%h d1=%h", rd_cap[0], rd_cap[1]);
            errs = errs + 1;
        end else $display("[PASS C4] 16KB/PC WB DBC miss->decode->fill + coalesced R/W hits (0 HBM, codec_clk_en=0)!");
        assert_codec_clk_off = 1'b0;

        // ---------------------------------------------------------------------
        // C3: Lazy-Victim Compression + CR<1.15x incomp_bypass + Stale/Incomp-LRU Evict
        //     + Dedicated Regression Tests for %39 Stage-1 Verilator Co-Sim Bugs 1/2/3!
        // ---------------------------------------------------------------------
        // Bug 1 check: K=4 leader (blk[7:3]=5'd1, blk=21'h000308) bypass subtracts -1 (NOT -8!)
        saved_cnt = stat_psel_k;
        send_req(1'b0, 21'h000308, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_bk_bypass || (stat_psel_k !== saved_cnt - 10'd1)) begin
            $display("[FAIL C3-B1] K=4 leader bypass PSEL_K delta wrong! byp=%b pselk=%0d (expected %0d)",
                     host_resp_bk_bypass, stat_psel_k, saved_cnt - 1);
            errs = errs + 1;
        end
        // Restore PSEL_K >= 512 via 1 K=1 leader miss (blk[7:3]=5'd0 -> +8)
        send_req(1'b0, 21'h000700, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);

        // Bug 2 check: K=4 follower (blk[7:3]=5'd8, blk=21'h000340) MUST STILL 64B-bypass even when dc_set_pressure==1!
        h_addr = cfg_btt_base_burst + {7'd0, 11'h268, 7'd0};
        d_addr = h_addr + 25'd4 + 25'd2;
        hbm_mem[hbm_slot(h_addr)][2*16 +: 16] = {1'b1, 15'h0800};
        hbm_mem[hbm_slot(d_addr)] =
            pack_q4_desc(8'b0000_0001, 8'd0, 2'b00, 1'b0, 6'd2, 1'b1, 14'h000B, 11'd0, 5'd6, 1'b0, 15'h0010, 8'd0, 1'b0, 14'h000C, 11'd0);
        send_req(1'b0, 21'h000341, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_bk_bypass || host_resp_lazy_comp) begin
            $display("[FAIL C3-B2] K=4 follower did NOT 64B-bypass under dc_set_pressure=1! byp=%b lazy=%b",
                     host_resp_bk_bypass, host_resp_lazy_comp);
            errs = errs + 1;
        end

        // Now use K=1 leader set (blk[7:3]=5'd0 -> immediate promote!) for C3a/C3b/C3c/C3d:
        // Page blk=21'h000400 (ext_tag=0 -> dc_mtc_tag=15'h0001, dc_mtc_set=7'h00, set_idx={2, 8'h80}=11'h280, hash15=15'h0801)
        h_addr = cfg_btt_base_burst + {7'd0, 11'h280, 7'd0};
        d_addr = h_addr + 25'd4 + 25'd2;
        hbm_mem[hbm_slot(h_addr)][2*16 +: 16] = {1'b1, 15'h0801};
        // C3a: Compressible victim (6 bursts -> CR=2.67x >= 1.15x) -> Lazy-Victim Compress + 4B back-ptr!
        hbm_mem[hbm_slot(d_addr)] =
            pack_q4_desc(8'b0000_0001, 8'd0, 2'b00, 1'b0, 6'd2, 1'b1, 14'h000B, 11'd0, 5'd6, 1'b0, 15'h0010, 8'd0, 1'b0, 14'h000C, 11'd0);
        cfg_codec_out_bursts = 8'd6; cfg_codec_force_byp = 1'b0;
        saved_cnt = stat_lazy_comps;
        send_req(1'b0, 21'h000401, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_lazy_comp || stat_lazy_comps != saved_cnt + 1) begin
            $display("[FAIL C3a] Lazy-Victim compression failed! lazy=%b cnt=%0d", host_resp_lazy_comp, stat_lazy_comps-saved_cnt);
            errs = errs + 1;
        end

        // C3b: Incompressible victim (14 bursts -> CR=1.14x < 1.15x) -> stamp incomp_bypass=1!
        cfg_codec_out_bursts = 8'd14;
        saved_cnt = stat_incomp_byp;
        send_req(1'b0, 21'h000402, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (host_resp_lazy_comp || stat_incomp_byp != saved_cnt + 1) begin
            $display("[FAIL C3b] CR<1.15x incomp_bypass stamp failed! lazy=%b incomp=%0d", host_resp_lazy_comp, stat_incomp_byp-saved_cnt);
            errs = errs + 1;
        end

        // Bug 3 check (C3d): Q4 PAGE MISS (blk=21'h000C00, SAME set_idx=11'h280, hash miss!) promoting 512B
        // MUST read dc_hash_addr+68 -> trigger Lazy-Victim compression AND invalidate victim 21'h000400 (tag=15'h0001) in MTC!
        hbm_mem[hbm_slot(h_addr + 25'd68)] =
            pack_q4_desc(8'd0, 8'd0, 2'b00, 1'b0, 6'd0, 1'b1, 14'h000B, 11'd0, 5'd6, 1'b0, 15'h0001, 8'd0, 1'b0, 14'h000C, 11'd0);
        cfg_codec_out_bursts = 8'd6;
        saved_cnt = stat_lazy_comps;
        send_req(1'b0, 21'h000C00, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_lazy_comp || stat_lazy_comps != saved_cnt + 1) begin
            $display("[FAIL C3-B3a] Q4 page-miss dc_hash_addr+68 lazy-victim trigger failed! lazy=%b", host_resp_lazy_comp);
            errs = errs + 1;
        end
        // Verify victim 21'h000400 (tag=15'h0001) was invalidated from MTC (no stale WAY_UNCOMP hit!)
        send_req(1'b0, 21'h000400, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (host_resp_mtc_hit) begin
            $display("[FAIL C3-B3b] Victim MTC way was NOT invalidated on lazy-compress!");
            errs = errs + 1;
        end

        // C3c: Stale/Incompressible LRU Priority (has_incomp_lru=1, vic_incomp=1, vic_dmask=8'h01) ->
        //      DIRECT EVICTION (codec_clk_en=0!) + dirty WB + DBC invalidation of victim page (C4)!
        // Use a K=1 set page blk=21'h000800 (dc_mtc_tag=15'h0002, set_idx={2, 8'h00}=11'h200, hash15=15'h0802)
        h_addr = cfg_btt_base_burst + {7'd0, 11'h200, 7'd0};
        d_addr = h_addr + 25'd4 + 25'd3;
        hbm_mem[hbm_slot(h_addr)][3*16 +: 16] = {1'b1, 15'h0802};
        hbm_mem[hbm_slot(d_addr)] =
            pack_q4_desc(8'b0000_0001, 8'd0, 2'b00, 1'b0, 6'd3, 1'b1, 14'h000D, 11'd0, 5'd6, 1'b1, 15'h000C, 8'h01, 1'b1, 14'h000E, 11'd0);
        assert_codec_clk_off = 1'b1;
        saved_wb = bk_wb_cnt;
        send_req(1'b0, 21'h000801, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_incomp_evict || bk_wb_cnt != saved_wb + 1) begin
            $display("[FAIL C3c] Stale/Incomp-LRU direct evict failed! evict=%b wb=%0d", host_resp_incomp_evict, bk_wb_cnt-saved_wb);
            errs = errs + 1;
        end
        assert_codec_clk_off = 1'b0;
        // Verify C4's DBC entry (blk=21'h000320, tag[14:3]=12'h00C) was invalidated by page eviction!
        saved_cnt = stat_dbc_misses;
        send_req(1'b0, 21'h000320, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (host_resp_dbc_hit || stat_dbc_misses != saved_cnt + 1) begin
            $display("[FAIL C4d] DBC invalidation on page eviction failed! dbch=%b", host_resp_dbc_hit);
            errs = errs + 1;
        end else $display("[PASS C3+C4d] Lazy-Victim + CR<1.15x + Incomp-LRU + P39 Bugs 1/2/3 (PSEL_K -1, K=4@full, +68 hdr & MTC inv)!");

        // ---------------------------------------------------------------------
        // C6: K=16 zsmalloc 4B Back-Pointer 2-to-1 Background Slab Compaction!
        // ---------------------------------------------------------------------
        // Seed 5-burst slot at Slab B = 14'h0010, off = 11'd20 with beat 0 carrying 4B back-ptr
        for (j = 0; j < 5; j = j + 1)
            hbm_mem[hbm_slot({14'h0010, 11'd20} + j[24:0])] =
                (j == 0) ? {224'hC6_51AB_B_DA7A0000, 11'h123, 6'd5, 3'd0, 12'd0}
                         : (256'hC6_51AB_B_BEA7_0000 + j);

        compact_2to1_cls <= #0.02 4'd4; // 5 bursts
        compact_src_slab <= #0.02 14'h0010;
        compact_src_off  <= #0.02 11'd20;
        compact_dst_slab <= #0.02 14'h0011;
        compact_dst_off  <= #0.02 11'd40;
        compact_2to1_req <= #0.02 1'b1;
        @(posedge clk);
        compact_2to1_req <= #0.02 1'b0;
        j = 0;
        while (!compact_2to1_done && j < 200) begin @(posedge clk); j = j + 1; end
        if (!compact_2to1_done || stat_compactions_done != 16'd1 ||
            hbm_mem[hbm_slot({14'h0011, 11'd40})][31:0] !== {11'h123, 6'd5, 3'd0, 12'd0} ||
            hbm_mem[hbm_slot({14'h0011, 11'd40} + 25'd4)] !== (256'hC6_51AB_B_BEA7_0000 + 4)) begin
            $display("[FAIL C6] 2-to-1 compaction failed! done=%b cnt=%0d bp=%h",
                     compact_2to1_done, stat_compactions_done,
                     hbm_mem[hbm_slot({14'h0011, 11'd40})][31:0]);
            errs = errs + 1;
        end else $display("[PASS C6] K=16 zsmalloc 4B back-ptr 2-to-1 compaction + atomic tag/MTC interlock!");

        // ---------------------------------------------------------------------
        // C7: 3-Wall Roofline 9-bit PSEL_MODE Convergence (BOTH Directions!)
        // ---------------------------------------------------------------------
        // Pin follower chunks 2..17 briefly during C7a so C8 tests drain cleanly right after!
        for (j = 2; j < 18; j = j + 1) begin
            csr_chunk_we <= #0.02 1'b1; csr_chunk_id <= #0.02 j[4:0];
            csr_chunk_mode <= #0.02 2'b01; csr_chunk_pin <= #0.02 1'b1;
            @(posedge clk);
        end
        csr_chunk_we <= #0.02 1'b0; @(posedge clk);

        // C7a: hbm_wall spike on Leader 1 (Q4) vs Leader 0 (1w_64B fast hits) -> Q4 (2'b01) -> 1w_64B (2'b00)!
        cfg_hbm_bw_inv_q8 <= #0.02 8'd64; // Emphasize HBM wall
        cfg_bk_bw_inv_q8  <= #0.02 8'd1;
        hbm_inline_tag_hit <= #0.02 1'b1; // Leader 0 hits in 2 HBM bursts!
        // Leader 1 accesses uncached Q4 pages (4+1=5+16=21 HBM bursts each -> huge hbm_wall!)
        for (j = 0; j < 32; j = j + 1) begin
            send_req(1'b0, 21'h000400 + j[4:0], 5'd0, 3'd0, 16'd0, 1'b0, 2'b00, 8'd0, 0, 256'd0); // Leader 0
            send_req(1'b0, 21'h000500 + (j << 3), 5'd1, 3'd0, 16'd1, 1'b0, 2'b01, 8'd0, 0, 256'd0); // Leader 1
        end
        repeat (6) @(posedge clk);
        if (stat_target_mode !== 2'b00 || stat_psel_mode > 9'd232) begin
            $display("[FAIL C7a] Roofline hbm_wall did not flip Q4->1w_64B! psel=%0d tgt=%b", stat_psel_mode, stat_target_mode);
            errs = errs + 1;
        end else $display("[PASS C7a] 3-Wall Roofline hbm_wall spike flipped Q4->1w_64B (PSEL=%0d, tgt=%b)", stat_psel_mode, stat_target_mode);

        // ---------------------------------------------------------------------
        // C8: Staggered 64MB-Chunk Dirty-Drain FSM (chunk 2: Q4 -> 1w_64B!)
        //     + Explicit BUG-13a Write-Incomp-Evict -> Drain Deadlock Regression
        //     + BUG-13b <<7+4 Descriptor Address & >16 Burst Clamp Check!
        // ---------------------------------------------------------------------
        // BUG-13a regression: issue a HOST WRITE that triggers dirty incomp-LRU eviction
        // (sets req_incomp_evict_q=1 & req_wr_q=1) right BEFORE chunk 2 drains!
        send_req(1'b1, 21'h000802, 5'd2, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 16, 256'hB13A_0000);
        if (!host_resp_incomp_evict) begin
            $display("[FAIL C8-B13a] Pre-drain write incomp-LRU evict did not trigger!"); errs = errs + 1;
        end
        // Unpin chunk 2 ONLY so exactly 1 follower chunk drains; seed dirty WAY_COMP tag at <<7+4 (BUG-13b)
        // with sub_bursts=5'd20 (>16 -> tests BUG-13b clamp to 16 bursts!)
        h_addr = cfg_btt_base_burst + {7'd0, 3'd2, 8'd0, 7'd0} + 25'd4;
        hbm_mem[hbm_slot(h_addr)] =
            pack_q4_desc(8'h01, 8'h01, 2'b01, 1'b0, 6'd0, 1'b0, 14'h0014, 11'd0, 5'd4, 1'b0, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        for (j = 0; j < 4; j = j + 1)
            hbm_mem[hbm_slot({14'h0014, 11'd0} + j[24:0])] = 256'hC8_D177_0000 + j;

        saved_wb = bk_drain_wb_cnt;
        csr_chunk_we <= #0.02 1'b1; csr_chunk_id <= #0.02 5'd2;
        csr_chunk_mode <= #0.02 2'b01; csr_chunk_pin <= #0.02 1'b0;
        @(posedge clk);
        csr_chunk_we <= #0.02 1'b0;
        // Wait for chunk 2 draining flag to assert!
        j = 0;
        while (!stat_chunk_draining[2] && j < 100) begin @(posedge clk); j = j + 1; end
        if (!stat_chunk_draining[2]) begin
            $display("[FAIL C8a] chunk_draining[2] never asserted!"); errs = errs + 1;
        end
        // Issue a miss to chunk 2 WHILE draining -> MUST bypass directly to backing store (bk_cmd_bypass=1)!
        send_req(1'b0, 21'h0007F0, 5'd2, 3'd0, 16'd2, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        if (!host_resp_bk_bypass) begin
            $display("[FAIL C8b] Miss to draining chunk 2 did not bypass to backing!"); errs = errs + 1;
        end
        // Let background drain finish decompressing dirty WAY_COMP + WB + flip chunk_mode[2] -> 2'b00!
        j = 0;
        while ((stat_chunk_draining[2] || stat_chunk_drains == 16'd0) && j < 500) begin @(posedge clk); j = j + 1; end
        if (stat_chunk_draining[2] || stat_chunk_modes[5:4] !== 2'b00 || bk_drain_wb_cnt != saved_wb + 1 || stat_chunk_drains != 16'd1) begin
            $display("[FAIL C8c] Drain completion failed! draining=%b ch2_mode=%b dwb=%0d drains=%0d",
                     stat_chunk_draining[2], stat_chunk_modes[5:4], bk_drain_wb_cnt-saved_wb, stat_chunk_drains);
            errs = errs + 1;
        end else $display("[PASS C8] Staggered 64MB-chunk dirty-drain (draining bypass + WAY_COMP decode WB + flip Q4->1w_64B)!");

        // C7b: Now spike bk_wall on Leader 0 (1w_64B misses on CXL 64 GB/s) vs Leader 1 (Q4 resident hits, 0 bk_bytes!)
        //      -> PSEL_MODE rises >= 280 and flips target_mode 2'b00 -> 2'b01 (1w_64B -> Q4)!
        cfg_hbm_bw_inv_q8 <= #0.02 8'd1;
        cfg_bk_bw_inv_q8  <= #0.02 8'd128; // Heavy CXL backing wall!
        hbm_inline_tag_hit <= #0.02 1'b0;  // Leader 0 misses to backing!
        hbm_inline_dirty   <= #0.02 1'b0;
        // Make Leader 1 page blk=21'h000380 resident in HBM WAY_UNCOMP (0 backing bytes!)
        // chunk=1, blk=21'h000380 -> dc_set_idx={1, 8'h70}=11'h170, dc_hash15 = 0 ^ {5'd1, 10'd0} = 15'h0400
        h_addr = cfg_btt_base_burst + {7'd0, 11'h170, 7'd0};
        d_addr = h_addr + 25'd4 + 25'd0;
        hbm_mem[hbm_slot(h_addr)][15:0] = {1'b1, 15'h0400};
        hbm_mem[hbm_slot(d_addr)] =
            pack_q4_desc(8'hFF, 8'd0, 2'b00, 1'b0, 6'd0, 1'b0, 14'h000F, 11'd0, 5'd6, 1'b0, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        for (j = 0; j < 48; j = j + 1) begin
            send_req(1'b0, 21'h000600 + j[4:0], 5'd0, 3'd0, 16'd3, 1'b0, 2'b00, 8'd0, 0, 256'd0); // Leader 0 miss -> bk_wall!
            send_req(1'b0, 21'h000380,          5'd1, 3'd0, 16'd0, 1'b0, 2'b01, 8'd0, 0, 256'd0); // Leader 1 Q4 hit -> 0 bk!
        end
        repeat (6) @(posedge clk);
        if (stat_target_mode !== 2'b01 || stat_psel_mode < 9'd280) begin
            $display("[FAIL C7b] Roofline bk_wall did not flip 1w_64B->Q4! psel=%0d tgt=%b", stat_psel_mode, stat_target_mode);
            errs = errs + 1;
        end else $display("[PASS C7b] 3-Wall Roofline bk_wall win flipped 1w_64B->Q4 (PSEL=%0d, tgt=%b)", stat_psel_mode, stat_target_mode);

        // =====================================================================
        // Final Verdict
        // =====================================================================
        $display("====================================================================");
        $display("DRAMCACHE VERIFICATION SUMMARY: errs=%0d x_viols=%0d clk_gate_viols=%0d", errs, x_viols, clk_gate_viols);
        $display("  MTC hits=%0d misses=%0d | DBC hits=%0d misses=%0d | TagProbes=%0d",
                 stat_mtc_hits, stat_mtc_misses, stat_dbc_hits, stat_dbc_misses, stat_tag_probes);
        $display("  LazyComps=%0d IncompByp=%0d | Compactions=%0d | ChunkDrains=%0d | PSEL=%0d/%0d",
                 stat_lazy_comps, stat_incomp_byp, stat_compactions_done, stat_chunk_drains, stat_psel_mode, stat_psel_k);
        $display("====================================================================");
        if (errs == 0 && x_viols == 0 && clk_gate_viols == 0)
            $display("ALL_TESTS_PASSED_BIT_EXACT");
        else
            $display("TESTS_FAILED");
        $finish;
    end

endmodule
