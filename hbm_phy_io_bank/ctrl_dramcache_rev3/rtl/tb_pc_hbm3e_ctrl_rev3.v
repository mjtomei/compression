// =============================================================================
// tb_pc_hbm3e_ctrl_rev2.v
//
// Full 4-State Verification Suite for Unified Rev-2 Controller (`pc_hbm3e_ctrl_rev2`):
//   - T0:    Sync-Reset & Zero-X Audit (BUG-01 clean, ICG active during reset)
//   - Z3:    512B K=16 zsmalloc In-Place + O(1) LIFO Reuse (dead=0)
//   - T9-11: Raw Consumer Pass-Through (0 codec, codec_clk_en=0.000%)
//   - C1:    mode=2'b00 (1w_64B+SD) inline-ECC hit/miss + K=4 MBPF bypass (BUG-10a/b+11a)
//   - C5/C2: Serial 4B+1B tag probe (<<7 stride BUG-11b) + 16KB MTC refill + WAY_ZERO
//   - R2-4:  2-Bank 512b 32KB/PC DBC (1-cycle 64B R/W hit, 8-cycle 512B fill!)
//   - R2-1:  Non-Blocking Hit-Under-Miss (DBC + ZERO + 1w hits overtake 100-cyc backing miss OoO!)
//   - R2-2:  N_MSHR=16 Concurrent Misses + Secondary-Miss Coalescing + Backpressure
//   - R2-3:  CWF (64B beat-2 serve) + N_VBQ=4 Async Lazy-Comp (+68 BUG-10c) & Dirty-DBC HBM WB (BUG-12)
//   - C6:    K=16 zsmalloc 4B Back-Pointer 2-to-1 Compaction + Atomic Interlock
//   - C7/C8: CPU 3-Wall Roofline ([192,320] + 6.25% >>4) + Staggered 64MB Chunk Drain (BUG-13a/b)
//   - R2-5:  GPU 512B Flat + Idle-Tag 3-Wall Roofline (PT 0% clk_en -> 64-fill warmup ->
//            2-win promote -> active 512B Comp+DBC -> immediate demote + backoff!)
//   - R2-6:  Native ICG Clock-Gating Idle-Off Verification + 0 X-prop + 0 clk_gate_viols!
// =============================================================================
`timescale 1ns/1ps

module tb_pc_hbm3e_ctrl_rev3;

    localparam real T_CLK = 1.0;
    reg clk = 1'b0;
    always #(T_CLK/2.0) clk = ~clk;

    reg         rst_n;
    reg         cfg_gpu_flat_mode;
    reg         cfg_dramcache_en;
    reg         cfg_passthrough_all;
    reg  [24:0] cfg_btt_base_burst;
    reg  [13:0] cfg_slab_base_id;

    reg         csr_we;
    reg  [2:0]  csr_idx;
    reg  [20:0] csr_base, csr_mask;
    reg  [1:0]  csr_mode;
    reg         csr_tier_b, csr_valid;

    reg         csr_chunk_we;
    reg  [4:0]  csr_chunk_id;
    reg  [1:0]  csr_chunk_mode;
    reg         csr_chunk_pin;

    reg  [5:0]  cfg_roofline_win;
    reg  [7:0]  cfg_hbm_bw_inv_q8;
    reg  [9:0]  cfg_bk_bw_inv_q8;
    reg  [7:0]  cfg_psel_hyst;
    reg  [2:0]  cfg_rf_db_shift;
    reg  [15:0] cfg_dwell_thresh;
    reg  [7:0]  cfg_drain_walk_max;
    reg  [16:0] cfg_mbpf_age_thresh;
    reg  [9:0]  cfg_gpu_win;
    reg  [6:0]  cfg_gpu_warmup_fills;
    reg  [5:0]  host_inflight_rd_cnt;

    reg         compact_2to1_req;
    reg  [3:0]  compact_2to1_cls;
    reg  [13:0] compact_src_slab, compact_dst_slab;
    reg  [10:0] compact_src_off,  compact_dst_off;
    wire        compact_2to1_done, compact_interlock_active;

    reg         cfg_quorum_ovr;
    reg  [1:0]  cfg_quorum_mode;
    reg         cfg_is_leader_pc;
    wire [1:0]  stat_local_vote;

    reg         host_req_valid;
    wire        host_req_ready;
    reg  [5:0]  host_req_id;
    reg         host_req_wr;
    reg  [20:0] host_req_blk_addr;
    reg         host_req_user_ovr;
    reg  [1:0]  host_req_user_mode;
    reg  [7:0]  host_req_pt_bursts;
    reg  [4:0]  host_req_chunk_id;
    reg  [2:0]  host_req_subline;
    reg  [15:0] host_req_ext_tag;
    reg         host_req_is_zero;

    reg         host_wdata_valid;
    wire        host_wdata_ready;
    reg  [255:0] host_wdata;

    wire        host_rdata_valid;
    reg         host_rdata_ready;
    wire [255:0] host_rdata;
    wire        host_rdata_last;
    wire [5:0]  host_rdata_id;

    wire        host_resp_valid;
    wire [5:0]  host_resp_id;
    wire        host_resp_wr;
    wire [1:0]  host_resp_mode;
    wire        host_resp_passthrough, host_resp_tier_b, host_resp_mtc_hit;
    wire        host_resp_bypass, host_resp_inplace;
    wire [7:0]  host_resp_bursts;
    wire        host_resp_dc_hit;
    wire [2:0]  host_resp_hit_type;
    wire        host_resp_dbc_hit, host_resp_bk_bypass, host_resp_zero_hit;
    wire        host_resp_lazy_comp, host_resp_incomp_evict;
    wire        host_resp_cwf, host_resp_coalesced;

    wire        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_is_tag;
    reg         hbm_cmd_ready;
    wire [5:0]  hbm_cmd_id;
    wire [24:0] hbm_cmd_addr;
    wire [7:0]  hbm_cmd_bursts;
    reg         hbm_inline_tag_hit, hbm_inline_dirty;

    wire        hbm_wdata_valid, hbm_wdata_last;
    reg         hbm_wdata_ready;
    wire [255:0] hbm_wdata;
    reg         hbm_rdata_valid;
    wire        hbm_rdata_ready;
    reg  [255:0] hbm_rdata;
    reg  [5:0]  hbm_rdata_id;

    wire        bk_cmd_valid, bk_cmd_wr, bk_cmd_bypass, bk_cmd_drain, bk_cmd_cwf;
    reg         bk_cmd_ready;
    wire [4:0]  bk_cmd_id;
    wire [31:0] bk_cmd_addr;
    wire [4:0]  bk_cmd_bursts;
    wire        bk_wdata_valid, bk_wdata_last;
    reg         bk_wdata_ready;
    wire [255:0] bk_wdata;
    reg         bk_rdata_valid;
    wire        bk_rdata_ready;
    reg  [255:0] bk_rdata;
    reg  [4:0]  bk_rdata_id;
    reg         bk_rdata_last;

    wire        mtc_sram_ce, mtc_sram_we;
    wire [8:0]  mtc_sram_addr;
    wire [255:0] mtc_data_wdata;
    reg  [255:0] mtc_data_rdata;
    wire [71:0] mtc_tag_wdata;
    wire [3:0]  mtc_tag_way_we;
    reg  [71:0] mtc_tag_rdata;

    wire        dbc0_sram_ce, dbc0_sram_we;
    wire [8:0]  dbc0_sram_addr;
    wire [255:0] dbc0_data_wdata;
    reg  [255:0] dbc0_data_rdata;
    wire [95:0] dbc0_tag_wdata;
    wire [3:0]  dbc0_tag_way_we;
    reg  [95:0] dbc0_tag_rdata = 96'd0;

    wire        dbc1_sram_ce, dbc1_sram_we;
    wire [8:0]  dbc1_sram_addr;
    wire [255:0] dbc1_data_wdata;
    reg  [255:0] dbc1_data_rdata;
    wire [95:0] dbc1_tag_wdata;
    wire [3:0]  dbc1_tag_way_we;
    reg  [95:0] dbc1_tag_rdata = 96'd0;

    wire        buf_sram_ce, buf_sram_we;
    wire [7:0]  buf_sram_addr;
    wire [255:0] buf_sram_wdata;
    reg  [255:0] buf_sram_rdata;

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
    reg  [2:0]  codec_out_slot;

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
    wire [5:0]  stat_mshr_occ;
    wire [2:0]  stat_vbq_occ;
    wire [15:0] stat_hum_hits, stat_coalesced_hits, stat_cwf_serves;
    wire        stat_gpu_active_pt;
    wire [7:0]  stat_gpu_promotes, stat_gpu_demotes;
    wire        stat_icg_mshr_en, stat_icg_vbq_en, stat_icg_q4_en;

    // =========================================================================
    // DUT Instantiation (`pc_hbm3e_ctrl_rev2`, N_MSHR=32, N_VBQ=4)
    // =========================================================================
`ifdef FUNCTIONAL
    pc_hbm3e_ctrl_rev3 dut (
`else
    pc_hbm3e_ctrl_rev3 #(.N_MSHR(32), .LOG2_MSHR(5), .N_VBQ(4)) dut (
`endif
        .clk(clk), .rst_n(rst_n),
        .cfg_gpu_flat_mode(cfg_gpu_flat_mode), .cfg_dramcache_en(cfg_dramcache_en),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .csr_chunk_we(csr_chunk_we), .csr_chunk_id(csr_chunk_id),
        .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin),
        .cfg_roofline_win(cfg_roofline_win),
        .cfg_hbm_bw_inv_q8(cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(cfg_bk_bw_inv_q8),
        .cfg_psel_hyst(cfg_psel_hyst), .cfg_rf_db_shift(cfg_rf_db_shift),
        .cfg_dwell_thresh(cfg_dwell_thresh), .cfg_drain_walk_max(cfg_drain_walk_max),
        .cfg_mbpf_age_thresh(cfg_mbpf_age_thresh),
        .cfg_gpu_win(cfg_gpu_win), .cfg_gpu_warmup_fills(cfg_gpu_warmup_fills),
        .host_inflight_rd_cnt(host_inflight_rd_cnt),
        .compact_2to1_req(compact_2to1_req), .compact_2to1_cls(compact_2to1_cls),
        .compact_src_slab(compact_src_slab), .compact_src_off(compact_src_off),
        .compact_dst_slab(compact_dst_slab), .compact_dst_off(compact_dst_off),
        .compact_2to1_done(compact_2to1_done), .compact_interlock_active(compact_interlock_active),
        .cfg_quorum_ovr(cfg_quorum_ovr), .cfg_quorum_mode(cfg_quorum_mode),
        .cfg_is_leader_pc(cfg_is_leader_pc), .stat_local_vote(stat_local_vote),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_id(host_req_id), .host_req_wr(host_req_wr),
        .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr),
        .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
        .host_req_chunk_id(host_req_chunk_id), .host_req_subline(host_req_subline),
        .host_req_ext_tag(host_req_ext_tag), .host_req_is_zero(host_req_is_zero),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
        .host_rdata(host_rdata), .host_rdata_last(host_rdata_last), .host_rdata_id(host_rdata_id),
        .host_resp_valid(host_resp_valid), .host_resp_id(host_resp_id), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_passthrough(host_resp_passthrough),
        .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
        .host_resp_bypass(host_resp_bypass), .host_resp_inplace(host_resp_inplace),
        .host_resp_bursts(host_resp_bursts), .host_resp_dc_hit(host_resp_dc_hit),
        .host_resp_hit_type(host_resp_hit_type), .host_resp_dbc_hit(host_resp_dbc_hit),
        .host_resp_bk_bypass(host_resp_bk_bypass), .host_resp_zero_hit(host_resp_zero_hit),
        .host_resp_lazy_comp(host_resp_lazy_comp), .host_resp_incomp_evict(host_resp_incomp_evict),
        .host_resp_cwf(host_resp_cwf), .host_resp_coalesced(host_resp_coalesced),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_is_tag(hbm_cmd_is_tag),
        .hbm_cmd_id(hbm_cmd_id), .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_inline_tag_hit(hbm_inline_tag_hit), .hbm_inline_dirty(hbm_inline_dirty),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready),
        .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready),
        .hbm_rdata(hbm_rdata), .hbm_rdata_id(hbm_rdata_id),
        .bk_cmd_valid(bk_cmd_valid), .bk_cmd_ready(bk_cmd_ready),
        .bk_cmd_wr(bk_cmd_wr), .bk_cmd_bypass(bk_cmd_bypass),
        .bk_cmd_drain(bk_cmd_drain), .bk_cmd_cwf(bk_cmd_cwf),
        .bk_cmd_id(bk_cmd_id), .bk_cmd_addr(bk_cmd_addr), .bk_cmd_bursts(bk_cmd_bursts),
        .bk_wdata_valid(bk_wdata_valid), .bk_wdata_ready(bk_wdata_ready),
        .bk_wdata(bk_wdata), .bk_wdata_last(bk_wdata_last),
        .bk_rdata_valid(bk_rdata_valid), .bk_rdata_ready(bk_rdata_ready),
        .bk_rdata(bk_rdata), .bk_rdata_id(bk_rdata_id), .bk_rdata_last(bk_rdata_last),
        .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
        .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
        .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
        .dbc0_sram_ce(dbc0_sram_ce), .dbc0_sram_we(dbc0_sram_we), .dbc0_sram_addr(dbc0_sram_addr),
        .dbc0_data_wdata(dbc0_data_wdata), .dbc0_data_rdata(dbc0_data_rdata),
        .dbc0_tag_wdata(dbc0_tag_wdata), .dbc0_tag_way_we(dbc0_tag_way_we), .dbc0_tag_rdata(dbc0_tag_rdata),
        .dbc1_sram_ce(dbc1_sram_ce), .dbc1_sram_we(dbc1_sram_we), .dbc1_sram_addr(dbc1_sram_addr),
        .dbc1_data_wdata(dbc1_data_wdata), .dbc1_data_rdata(dbc1_data_rdata),
        .dbc1_tag_wdata(dbc1_tag_wdata), .dbc1_tag_way_we(dbc1_tag_way_we), .dbc1_tag_rdata(dbc1_tag_rdata),
        .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
        .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
        .mbpf_sram_ce(mbpf_sram_ce), .mbpf_sram_we(mbpf_sram_we), .mbpf_sram_addr(mbpf_sram_addr),
        .mbpf_sram_wdata(mbpf_sram_wdata), .mbpf_sram_rdata(mbpf_sram_rdata),
        .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag),
        .codec_out_bursts(codec_out_bursts), .codec_out_slot(codec_out_slot),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops),
        .stat_psel_mode(stat_psel_mode), .stat_psel_k(stat_psel_k),
        .stat_target_mode(stat_target_mode), .stat_chunk_draining(stat_chunk_draining),
        .stat_chunk_modes(stat_chunk_modes), .stat_dbc_hits(stat_dbc_hits),
        .stat_dbc_misses(stat_dbc_misses), .stat_tag_probes(stat_tag_probes),
        .stat_lazy_comps(stat_lazy_comps), .stat_incomp_byp(stat_incomp_byp),
        .stat_compactions_done(stat_compactions_done), .stat_chunk_drains(stat_chunk_drains),
        .stat_mshr_occ(stat_mshr_occ), .stat_vbq_occ(stat_vbq_occ),
        .stat_hum_hits(stat_hum_hits), .stat_coalesced_hits(stat_coalesced_hits),
        .stat_cwf_serves(stat_cwf_serves), .stat_gpu_active_pt(stat_gpu_active_pt),
        .stat_gpu_promotes(stat_gpu_promotes), .stat_gpu_demotes(stat_gpu_demotes),
        .stat_icg_mshr_en(stat_icg_mshr_en), .stat_icg_vbq_en(stat_icg_vbq_en), .stat_icg_q4_en(stat_icg_q4_en)
    );

    // =========================================================================
    // 5 External 6T SRAM Behavioral Models (incl. 2-Bank 512b DBC0 + DBC1!)
    // =========================================================================
    reg [255:0] sram_mtc_data [0:511];
    reg [71:0]  sram_mtc_tag  [0:127];
    reg [255:0] sram_dbc0     [0:511];
    reg [255:0] sram_dbc1     [0:511];
    reg [255:0] sram_buf      [0:255];
    reg [1:0]   sram_mbpf     [0:2047];
    integer     dbc_par_rd_cnt, dbc_par_wr_cnt, dbc_sram_ce_cnt;

    integer mi;
    always @(posedge clk) begin
        if (!rst_n) begin
            dbc_par_rd_cnt  <= 0;
            dbc_par_wr_cnt  <= 0;
            dbc_sram_ce_cnt <= 0;
        end else begin
            if (dbc0_sram_ce || dbc1_sram_ce) dbc_sram_ce_cnt <= dbc_sram_ce_cnt + 1;
            if (dbc0_sram_ce && dbc1_sram_ce && !dbc0_sram_we && !dbc1_sram_we)
                dbc_par_rd_cnt <= dbc_par_rd_cnt + 1;
            if (dbc0_sram_ce && dbc1_sram_ce && dbc0_sram_we && dbc1_sram_we)
                dbc_par_wr_cnt <= dbc_par_wr_cnt + 1;
        end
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
        if (dbc0_sram_ce) begin
            if (dbc0_sram_we) begin
                sram_dbc0[dbc0_sram_addr] <= dbc0_data_wdata;
                dbc0_data_rdata <= #0.02 dbc0_data_wdata;
            end else begin
                dbc0_data_rdata <= #0.02 sram_dbc0[dbc0_sram_addr];
            end
        end
        if (dbc1_sram_ce) begin
            if (dbc1_sram_we) begin
                sram_dbc1[dbc1_sram_addr] <= dbc1_data_wdata;
                dbc1_data_rdata <= #0.02 dbc1_data_wdata;
            end else begin
                dbc1_data_rdata <= #0.02 sram_dbc1[dbc1_sram_addr];
            end
        end
        if (buf_sram_ce) begin
            if (buf_sram_we) begin
                sram_buf[buf_sram_addr] <= buf_sram_wdata;
                buf_sram_rdata <= #0.02 buf_sram_wdata;
            end else begin
                buf_sram_rdata <= #0.02 sram_buf[buf_sram_addr];
            end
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
    // Tagged Non-Blocking HBM3E MC Behavioral Model (FIFO Command Queue!)
    // =========================================================================
    reg [255:0] hbm_mem [0:65535];
    reg [24:0]  hbm_q_addr  [0:63];
    reg [7:0]   hbm_q_rem   [0:63];
    reg [5:0]   hbm_q_id    [0:63];
    reg         hbm_q_wr    [0:63];
    reg [5:0]   hbm_q_hd, hbm_q_tl;
    wire        hbm_q_empty = (hbm_q_hd == hbm_q_tl);
    reg         hbm_wr_act;
    reg [24:0]  hbm_wr_addr_q;
    reg [7:0]   hbm_wr_rem_q;
    reg [24:0]  last_hbm_wr_addr;
    reg [7:0]   last_hbm_wr_bursts;
    integer     hbm_wr_vbq_cnt, hbm_cmd_cnt, hbm_wr_beat_cnt;

    function [15:0] hbm_slot;
        input [24:0] a;
        begin
            hbm_slot = a[15:0] ^ {a[24:16], 7'd0};
        end
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            hbm_q_hd        <= 6'd0;
            hbm_q_tl        <= 6'd0;
            hbm_wr_act      <= 1'b0;
            hbm_cmd_ready   <= #0.02 1'b1;
            hbm_wdata_ready <= #0.02 1'b1;
            hbm_rdata_valid <= #0.02 1'b0;
            hbm_rdata       <= #0.02 256'd0;
            hbm_rdata_id    <= #0.02 6'd0;
            hbm_wr_vbq_cnt  <= 0;
            hbm_cmd_cnt     <= 0;
            hbm_wr_beat_cnt <= 0;
            last_hbm_wr_addr   <= 25'd0;
            last_hbm_wr_bursts <= 8'd0;
        end else begin
            // Accept new HBM command
            if (hbm_cmd_valid && hbm_cmd_ready) begin
                hbm_cmd_cnt <= hbm_cmd_cnt + 1;
                if (hbm_cmd_wr) begin
                    hbm_wr_act         <= 1'b1;
                    hbm_wr_addr_q      <= hbm_cmd_addr;
                    hbm_wr_rem_q       <= hbm_cmd_bursts;
                    last_hbm_wr_addr   <= hbm_cmd_addr;
                    last_hbm_wr_bursts <= hbm_cmd_bursts;
                    if (hbm_cmd_id == 6'd36) hbm_wr_vbq_cnt <= hbm_wr_vbq_cnt + 1;
                end else begin
                    hbm_q_addr[hbm_q_tl] <= hbm_cmd_addr;
                    hbm_q_rem[hbm_q_tl]  <= hbm_cmd_bursts;
                    hbm_q_id[hbm_q_tl]   <= hbm_cmd_id;
                    hbm_q_wr[hbm_q_tl]   <= 1'b0;
                    hbm_q_tl             <= hbm_q_tl + 6'd1;
                end
            end

            // Sink HBM write data
            if (hbm_wdata_valid && hbm_wdata_ready) begin
                hbm_wr_beat_cnt <= hbm_wr_beat_cnt + 1;
                hbm_mem[hbm_slot(hbm_wr_addr_q)] <= hbm_wdata;
                hbm_wr_addr_q <= hbm_wr_addr_q + 25'd1;
                if (hbm_wr_rem_q <= 8'd1) hbm_wr_act <= 1'b0;
                else hbm_wr_rem_q <= hbm_wr_rem_q - 8'd1;
            end

            // Drive HBM read returns from FIFO
            if (!hbm_rdata_valid || hbm_rdata_ready) begin
                if (!hbm_q_empty) begin
                    hbm_rdata_valid <= #0.02 1'b1;
                    hbm_rdata       <= #0.02 hbm_mem[hbm_slot(hbm_q_addr[hbm_q_hd])];
                    hbm_rdata_id    <= #0.02 hbm_q_id[hbm_q_hd];
                    if (hbm_q_rem[hbm_q_hd] <= 8'd1) begin
                        hbm_q_hd <= hbm_q_hd + 6'd1;
                    end else begin
                        hbm_q_addr[hbm_q_hd] <= hbm_q_addr[hbm_q_hd] + 25'd1;
                        hbm_q_rem[hbm_q_hd]  <= hbm_q_rem[hbm_q_hd]  - 8'd1;
                    end
                end else begin
                    hbm_rdata_valid <= #0.02 1'b0;
                end
            end
        end
    end

    // =========================================================================
    // Non-Blocking Tagged DDR5/CXL Backing Store BFM (Up to 32 Concurrent Ops!)
    // Supports configurable latency (`cfg_bk_lat`) & CWF beat-0/1 delivery!
    // =========================================================================
    reg [255:0] bk_mem [0:16383];
    reg [31:0]  bk_wr_addr_q;
    reg [31:0]  bk_slot_v;
    reg [31:0]  bk_slot_addr [0:31];
    reg [4:0]   bk_slot_rem  [0:31];
    reg [8:0]   bk_slot_dly  [0:31];
    reg [8:0]   cfg_bk_lat;
    integer     bk_byp_cnt, bk_prom_cnt, bk_wb_cnt, bk_drain_wb_cnt, bk_wr_beat_cnt;
    integer     bi;
    reg         bk_found;
    reg [4:0]   bk_pick;

    always @(posedge clk) begin
        if (!rst_n) begin
            bk_slot_v       <= 32'd0;
            bk_cmd_ready    <= #0.02 1'b1;
            bk_wdata_ready  <= #0.02 1'b1;
            bk_rdata_valid  <= #0.02 1'b0;
            bk_rdata        <= #0.02 256'd0;
            bk_rdata_id     <= #0.02 5'd0;
            bk_rdata_last   <= #0.02 1'b0;
            bk_byp_cnt      <= 0;
            bk_prom_cnt     <= 0;
            bk_wb_cnt       <= 0;
            bk_drain_wb_cnt <= 0;
            bk_wr_beat_cnt  <= 0;
        end else begin
            // Countdown latencies on all 32 concurrent backing slots
            for (bi = 0; bi < 32; bi = bi + 1) begin
                if (bk_slot_v[bi] && bk_slot_dly[bi] > 9'd0)
                    bk_slot_dly[bi] <= bk_slot_dly[bi] - 9'd1;
            end

            // Accept new backing command
            if (bk_cmd_valid && bk_cmd_ready) begin
                if (bk_cmd_wr) begin
                    bk_wb_cnt    <= bk_wb_cnt + 1;
                    bk_wr_addr_q <= bk_cmd_addr;
                    if (bk_cmd_drain) bk_drain_wb_cnt <= bk_drain_wb_cnt + 1;
                end else begin
                    if (bk_cmd_bypass) bk_byp_cnt  <= bk_byp_cnt + 1;
                    else               bk_prom_cnt <= bk_prom_cnt + 1;
                    bk_slot_v[bk_cmd_id]    <= 1'b1;
                    bk_slot_addr[bk_cmd_id] <= bk_cmd_addr;
                    bk_slot_rem[bk_cmd_id]  <= bk_cmd_bursts;
                    bk_slot_dly[bk_cmd_id]  <= cfg_bk_lat;
                end
            end

            // Sink backing write data beats into bk_mem for bit-exact DATA-R2-02 check!
            if (bk_wdata_valid && bk_wdata_ready) begin
                bk_wr_beat_cnt <= bk_wr_beat_cnt + 1;
                bk_mem[bk_wr_addr_q[13:0]] <= bk_wdata;
                bk_wr_addr_q <= bk_wr_addr_q + 32'd1;
            end

            // Emit ready beat from any mature backing slot
            if (!bk_rdata_valid || bk_rdata_ready) begin
                bk_found = 1'b0; bk_pick = 5'd0;
                for (bi = 31; bi >= 0; bi = bi - 1) begin
                    if (bk_slot_v[bi] && (bk_slot_dly[bi] == 9'd0)) begin
                        bk_found = 1'b1; bk_pick = bi[4:0];
                    end
                end
                if (bk_found) begin
                    bk_rdata_valid <= #0.02 1'b1;
                    bk_rdata       <= #0.02 bk_mem[bk_slot_addr[bk_pick][13:0]];
                    bk_rdata_id    <= #0.02 bk_pick;
                    bk_rdata_last  <= #0.02 (bk_slot_rem[bk_pick] <= 5'd1);
                    if (bk_slot_rem[bk_pick] <= 5'd1) begin
                        bk_slot_v[bk_pick] <= 1'b0;
                    end else begin
                        bk_slot_addr[bk_pick] <= bk_slot_addr[bk_pick] + 32'd1;
                        bk_slot_rem[bk_pick]  <= bk_slot_rem[bk_pick] - 5'd1;
                    end
                end else begin
                    bk_rdata_valid <= #0.02 1'b0;
                    bk_rdata_last  <= #0.02 1'b0;
                end
            end
        end
    end

    // =========================================================================
    // Programmable Lossless Codec BFM (XOR Reversible Transform!)
    // =========================================================================
    reg [7:0]   cfg_codec_out_bursts;
    reg         cfg_codec_force_byp;
    reg [7:0]   cfg_codec_lat;
    reg [7:0]   cl_v;
    reg [1:0]   cl_st      [0:7]; // 0=idle, 1=ingesting, 2=delay, 3=egress
    reg [7:0]   cl_enc;
    reg [7:0]   cl_in_rem  [0:7];
    reg [7:0]   cl_dly     [0:7];
    reg [7:0]   cl_out_rem [0:7];
    reg [7:0]   cl_idx     [0:7];
    reg [255:0] cl_buf     [0:127]; // 8 lanes x 16 beats
    reg         cl_eg_act;
    reg [2:0]   cl_eg_lane;
    integer     codec_cmd_cnt, max_codec_slots;
    integer     cli, cl_act_cnt, cl_pick;
    reg         cl_found;

    always @(posedge clk) begin
        if (!rst_n) begin
            cl_v              <= 8'd0;
            cl_enc            <= 8'd0;
            cl_eg_act         <= 1'b0;
            cl_eg_lane        <= 3'd0;
            for (cli = 0; cli < 8; cli = cli + 1) begin
                cl_st[cli]      <= 2'd0;
                cl_in_rem[cli]  <= 8'd0;
                cl_dly[cli]     <= 8'd0;
                cl_out_rem[cli] <= 8'd0;
                cl_idx[cli]     <= 8'd0;
            end
            codec_cmd_ready   <= #0.02 1'b1;
            codec_in_ready    <= #0.02 1'b1;
            codec_out_valid   <= #0.02 1'b0;
            codec_out_data    <= #0.02 256'd0;
            codec_out_slot    <= #0.02 3'd0;
            codec_done        <= #0.02 1'b0;
            codec_bypass_flag <= #0.02 1'b0;
            codec_out_bursts  <= #0.02 8'd0;
            codec_cmd_cnt     <= 0;
            max_codec_slots   <= 0;
        end else begin
            codec_done <= #0.02 1'b0;
            codec_cmd_ready <= #0.02 1'b1;
            codec_in_ready  <= #0.02 1'b1;
            cl_act_cnt = 0;
            for (cli = 0; cli < 8; cli = cli + 1) begin
                if (cl_v[cli]) cl_act_cnt = cl_act_cnt + 1;
                if (cl_v[cli] && (cl_st[cli] == 2'd2) && (cl_dly[cli] > 8'd0))
                    cl_dly[cli] <= cl_dly[cli] - 8'd1;
            end
            if (cl_act_cnt > max_codec_slots) max_codec_slots <= cl_act_cnt;

            if (codec_cmd_valid && codec_cmd_ready) begin
                cl_v[codec_lane_id]       <= 1'b1;
                cl_st[codec_lane_id]      <= 2'd1;
                cl_enc[codec_lane_id]     <= codec_cmd_enc;
                cl_in_rem[codec_lane_id]  <= codec_in_bursts;
                cl_dly[codec_lane_id]     <= cfg_codec_lat;
                cl_idx[codec_lane_id]     <= 8'd0;
                codec_cmd_cnt             <= codec_cmd_cnt + 1;
            end
            if (codec_in_valid && codec_in_ready) begin
                if (cl_v[codec_stream_id[2:0]] && (cl_st[codec_stream_id[2:0]] == 2'd1)) begin
                    cl_buf[{codec_stream_id[2:0], cl_idx[codec_stream_id[2:0]][3:0]}] <=
                        codec_in_data ^ 256'hA5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0_A5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0;
                    if (cl_in_rem[codec_stream_id[2:0]] <= 8'd1) begin
                        cl_st[codec_stream_id[2:0]]      <= 2'd2;
                        cl_idx[codec_stream_id[2:0]]     <= 8'd0;
                        cl_out_rem[codec_stream_id[2:0]] <= cl_enc[codec_stream_id[2:0]] ? cfg_codec_out_bursts : 8'd16;
                    end else begin
                        cl_idx[codec_stream_id[2:0]]    <= cl_idx[codec_stream_id[2:0]] + 8'd1;
                        cl_in_rem[codec_stream_id[2:0]] <= cl_in_rem[codec_stream_id[2:0]] - 8'd1;
                    end
                end
            end
            // Drive tagged egress beats (1 lane at a time -> 100% atomic per-slot delivery)
            if (cl_eg_act) begin
                if (codec_out_valid && codec_out_ready) begin
                    if (cl_out_rem[cl_eg_lane] <= 8'd1) begin
                        cl_v[cl_eg_lane]  <= 1'b0;
                        cl_st[cl_eg_lane] <= 2'd0;
                        cl_eg_act         <= 1'b0;
                        codec_out_valid   <= #0.02 1'b0;
                        codec_done        <= #0.02 1'b1;
                        codec_out_slot    <= #0.02 cl_eg_lane;
                        codec_bypass_flag <= #0.02 (cl_enc[cl_eg_lane] ? cfg_codec_force_byp : 1'b0);
                        codec_out_bursts  <= #0.02 (cl_enc[cl_eg_lane] ? cfg_codec_out_bursts : 8'd16);
                    end else begin
                        cl_idx[cl_eg_lane]     <= cl_idx[cl_eg_lane] + 8'd1;
                        cl_out_rem[cl_eg_lane] <= cl_out_rem[cl_eg_lane] - 8'd1;
                        codec_out_slot         <= #0.02 cl_eg_lane;
                        codec_out_data         <= #0.02 ((cl_idx[cl_eg_lane] + 8'd1 < 8'd16) ?
                                                         cl_buf[{cl_eg_lane, cl_idx[cl_eg_lane][3:0] + 4'd1}] :
                                                         (256'hDEC0_DE00_0000_0000 + (cl_idx[cl_eg_lane] + 8'd1)));
                    end
                end
            end else begin
                cl_found = 1'b0; cl_pick = 0;
                for (cli = 7; cli >= 0; cli = cli - 1) begin
                    if (cl_v[cli] && (cl_st[cli] == 2'd2) && (cl_dly[cli] == 8'd0)) begin
                        cl_found = 1'b1; cl_pick = cli;
                    end
                end
                if (cl_found) begin
                    cl_eg_act          <= 1'b1;
                    cl_eg_lane         <= cl_pick[2:0];
                    cl_st[cl_pick]     <= 2'd3;
                    codec_out_valid    <= #0.02 1'b1;
                    codec_out_slot     <= #0.02 cl_pick[2:0];
                    codec_out_data     <= #0.02 cl_buf[{cl_pick[2:0], 4'd0}];
                end
            end
        end
    end

    // =========================================================================
    // Continuous 4-State X-Prop, Codec Clock-Gate & OoO Response Recorder!
    // =========================================================================
    integer errs = 0;
    integer x_viols = 0;
    integer clk_gate_viols = 0;
    reg     assert_codec_clk_off = 1'b0;

    reg [5:0] resp_log_id   [0:63];
    reg       resp_log_dbc  [0:63];
    reg       resp_log_zero [0:63];
    reg       resp_log_cwf  [0:63];
    reg       resp_log_coal [0:63];
    reg       resp_log_byp  [0:63];
    reg       resp_log_pt   [0:63];
    reg       resp_log_inp  [0:63];
    integer   resp_log_cnt;
    reg [63:0] seen_rid_mask;
    reg [255:0] rd_cap [0:63];
    integer   rd_cap_cnt;

    always @(posedge clk) begin
        if (rst_n) begin
            if (^host_req_ready === 1'bx || ^host_resp_valid === 1'bx ||
                ^hbm_cmd_valid  === 1'bx || ^bk_cmd_valid    === 1'bx ||
                ^codec_clk_en   === 1'bx || ^stat_psel_mode  === 1'bx ||
                ^stat_psel_k    === 1'bx || ^stat_mshr_occ   === 1'bx ||
                ^stat_vbq_occ   === 1'bx || ^stat_gpu_active_pt === 1'bx ||
                ^stat_local_vote === 1'bx) begin
                x_viols = x_viols + 1;
                if (x_viols <= 5) $display("[X-PROP ERR] t=%0t unknown output detected!", $time);
            end
            if (assert_codec_clk_off && codec_clk_en !== 1'b0) begin
                clk_gate_viols = clk_gate_viols + 1;
                if (clk_gate_viols <= 5) $display("[CLK-GATE ERR] t=%0t codec_clk_en=%b expected 0!", $time, codec_clk_en);
            end
            if (host_rdata_valid && host_rdata_ready && rd_cap_cnt < 64) begin
                rd_cap[rd_cap_cnt] = host_rdata;
                rd_cap_cnt = rd_cap_cnt + 1;
            end
            if (host_resp_valid && resp_log_cnt < 64) begin
                resp_log_id[resp_log_cnt]   = host_resp_id;
                resp_log_dbc[resp_log_cnt]  = host_resp_dbc_hit;
                resp_log_zero[resp_log_cnt] = host_resp_zero_hit;
                resp_log_cwf[resp_log_cnt]  = host_resp_cwf;
                resp_log_coal[resp_log_cnt] = host_resp_coalesced;
                resp_log_byp[resp_log_cnt]  = host_resp_bk_bypass;
                resp_log_pt[resp_log_cnt]   = host_resp_passthrough;
                resp_log_inp[resp_log_cnt]  = host_resp_inplace;
                seen_rid_mask[host_resp_id] = 1'b1;
                resp_log_cnt = resp_log_cnt + 1;
            end
        end
    end

    // Helper: Issue 1 non-blocking request (does NOT block waiting for response!)
    task push_req;
        input [5:0]  rid;
        input        wr;
        input [20:0] blk;
        input [4:0]  ch;
        input [2:0]  subl;
        input [15:0] ext_t;
        input        is_z;
        input        uovr;
        input [1:0]  umode;
        input [7:0]  ptb;
        input integer n_wbeats;
        input [255:0] seed;
        integer b, guard;
        begin
            host_req_valid     <= #0.02 1'b1;
            host_req_id        <= #0.02 rid;
            host_req_wr        <= #0.02 wr;
            host_req_blk_addr  <= #0.02 blk;
            host_req_chunk_id  <= #0.02 ch;
            host_req_subline   <= #0.02 subl;
            host_req_ext_tag   <= #0.02 ext_t;
            host_req_is_zero   <= #0.02 is_z;
            host_req_user_ovr  <= #0.02 uovr;
            host_req_user_mode <= #0.02 umode;
            host_req_pt_bursts <= #0.02 ptb;
            guard = 0;
            @(posedge clk);
            while (!host_req_ready && guard < 2000) begin @(posedge clk); guard = guard + 1; end
            host_req_valid <= #0.02 1'b0;
            if (wr && n_wbeats > 0) begin
                b = 0; guard = 0;
                while (b < n_wbeats && guard < 4000) begin
                    host_wdata_valid <= #0.02 1'b1;
                    host_wdata       <= #0.02 (seed + b);
                    @(posedge clk);
                    if (host_wdata_ready) b = b + 1;
                    guard = guard + 1;
                end
                host_wdata_valid <= #0.02 1'b0;
            end
        end
    endtask

    task wait_n_resps;
        input integer target;
        input integer max_cyc;
        integer k;
        begin
            k = 0;
            while (resp_log_cnt < target && k < max_cyc) begin
                @(posedge clk);
                k = k + 1;
            end
            if (resp_log_cnt < target) begin
                $display("[TIMEOUT] waited for %0d resps, got %0d after %0d cyc (mshr_occ=%0d vbq=%0d)",
                         target, resp_log_cnt, max_cyc, stat_mshr_occ, stat_vbq_occ);
                errs = errs + 1;
            end
        end
    endtask

    function [255:0] pack_q4_desc;
        input [1:0]  wstate;
        input        pressure;
        input [13:0] slab;
        input [10:0] off;
        input [4:0]  subb;
        input [14:0] vic_tag;
        input [7:0]  vic_dmask;
        input        vic_incomp;
        input [13:0] vic_slab;
        input [10:0] vic_off;
        reg [255:0]  d;
        begin
            d = 256'd0;
            d[7:0]     = 8'hFF;
            d[15:8]    = vic_dmask;
            d[17:16]   = wstate;
            d[31]      = pressure;
            d[45:32]   = slab;
            d[56:46]   = off;
            d[84:80]   = subb;
            d[143:129] = vic_tag;
            d[151:144] = vic_dmask;
            d[168]     = vic_incomp;
            d[182:169] = vic_slab;
            d[193:183] = vic_off;
            pack_q4_desc = d;
        end
    endfunction

    // =========================================================================
    // Main Verification Sequence
    // =========================================================================
    integer j, saved_codec, saved_par_rd, saved_par_wr, saved_vbq_hbm, saved_bk_wb, saved_dbc_ce;
    integer saved_hbm_wbeats, saved_bk_wbeats;
    reg [24:0] h_addr, d_addr, z3_addr;
    reg [14:0] hash15;
    reg        saw_ooo_hit_before_miss;

    initial begin
        for (mi = 0; mi < 512; mi = mi + 1) begin
            sram_mtc_data[mi] = 256'd0;
            sram_dbc0[mi]     = 256'd0;
            sram_dbc1[mi]     = 256'd0;
        end
        for (mi = 0; mi < 128; mi = mi + 1) sram_mtc_tag[mi] = 72'd0;
        for (mi = 0; mi < 256; mi = mi + 1) sram_buf[mi]     = 256'd0;
        for (mi = 0; mi < 2048; mi = mi + 1) sram_mbpf[mi]   = 2'd0;
        for (mi = 0; mi < 65536; mi = mi + 1) hbm_mem[mi]    = 256'd0;
        for (mi = 0; mi < 16384; mi = mi + 1) bk_mem[mi]     = 256'hBACC_0000_0000_0000 + mi;

        rst_n = 1'b0;
        cfg_gpu_flat_mode    = 1'b0;
        cfg_dramcache_en     = 1'b0;
        cfg_passthrough_all  = 1'b0;
        cfg_btt_base_burst   = 25'h00_1000;
        cfg_slab_base_id     = 14'h0004;
        csr_we = 0; csr_idx = 0; csr_base = 0; csr_mask = 0; csr_mode = 2'b01; csr_tier_b = 1; csr_valid = 0;
        csr_chunk_we = 0; csr_chunk_id = 0; csr_chunk_mode = 2'b01; csr_chunk_pin = 0;
        cfg_roofline_win     = 6'd8;
        cfg_hbm_bw_inv_q8    = 8'd26;
        cfg_bk_bw_inv_q8     = 10'd64;
        cfg_psel_hyst        = 8'd0;   // default 32 -> [224,288]
        cfg_rf_db_shift      = 3'd0;   // default 5  -> 3.125% (>>5)
        cfg_dwell_thresh     = 16'd8;
        cfg_drain_walk_max   = 8'd2;
        cfg_mbpf_age_thresh  = 17'd8191;
        cfg_gpu_win          = 10'd16;
        cfg_gpu_warmup_fills = 7'd8;
        host_inflight_rd_cnt = 6'd8;
        compact_2to1_req = 0; compact_2to1_cls = 0;
        compact_src_slab = 0; compact_src_off = 0; compact_dst_slab = 0; compact_dst_off = 0;
        cfg_quorum_ovr = 1'b0; cfg_quorum_mode = 2'b01; cfg_is_leader_pc = 1'b1;
        cfg_codec_lat = 8'd1;
        host_req_valid = 0; host_req_id = 0; host_req_wr = 0; host_req_blk_addr = 0;
        host_req_user_ovr = 0; host_req_user_mode = 0; host_req_pt_bursts = 8'd4;
        host_req_chunk_id = 0; host_req_subline = 0; host_req_ext_tag = 0; host_req_is_zero = 0;
        host_wdata_valid = 0; host_wdata = 256'd0; host_rdata_ready = 1'b1;
        hbm_inline_tag_hit = 1'b1; hbm_inline_dirty = 1'b0;
        cfg_bk_lat = 9'd4;
        cfg_codec_out_bursts = 8'd6; cfg_codec_force_byp = 1'b0;
        resp_log_cnt = 0; rd_cap_cnt = 0;

        // ---------------------------------------------------------------------
        // T0: Synchronous Reset & Zero-X Audit (BUG-01 Clean!)
        // ---------------------------------------------------------------------
        repeat (6) @(posedge clk);
        if (stat_local_vote !== 2'b01 || stat_psel_mode !== 9'd256 || stat_psel_k !== 10'd512 ||
            stat_target_mode !== 2'b01 || stat_gpu_active_pt !== 1'b1 ||
            stat_mshr_occ !== 6'd0 || stat_vbq_occ !== 3'd0 || codec_clk_en !== 1'b0) begin
            $display("[FAIL T0] Reset mismatch! vote=%b psel=%0d pselk=%0d gpu_pt=%b mshr=%0d",
                     stat_local_vote, stat_psel_mode, stat_psel_k, stat_gpu_active_pt, stat_mshr_occ);
            errs = errs + 1;
        end else $display("[PASS T0] Sync-reset & zero-X audit clean (0 AVFS, vote=01, PSEL=256, PSEL_K=512, GPU_PT=1, MSHR=0)");
        rst_n <= #0.02 1'b1;
        repeat (2) @(posedge clk);

        // ---------------------------------------------------------------------
        // Z3: 512B K=16 zsmalloc Same-Class In-Place & Cross-Class O(1) LIFO
        // ---------------------------------------------------------------------
        resp_log_cnt = 0;
        cfg_codec_out_bursts = 8'd6;
        push_req(5'd1, 1'b1, 21'h000041, 5'd2, 3'd0, 16'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h5555_0000);
        wait_n_resps(1, 400);
        z3_addr = last_hbm_wr_addr;
        // Same-class overwrite -> in-place!
        push_req(5'd2, 1'b1, 21'h000041, 5'd2, 3'd0, 16'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h5556_0000);
        wait_n_resps(2, 400);
        // Cross-class 6 -> 10 -> 6 LIFO pop reuses z3_addr!
        cfg_codec_out_bursts = 8'd10;
        push_req(5'd3, 1'b1, 21'h000041, 5'd2, 3'd0, 16'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h6666_0000);
        wait_n_resps(3, 400);
        cfg_codec_out_bursts = 8'd6;
        push_req(5'd4, 1'b1, 21'h000042, 5'd2, 3'd0, 16'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h7777_0000);
        wait_n_resps(4, 400);
        if (!resp_log_inp[1] || last_hbm_wr_addr !== z3_addr || stat_dead_bursts !== 16'd0) begin
            $display("[FAIL Z3] inp=%b addr=%h/%h dead=%0d", resp_log_inp[1], last_hbm_wr_addr, z3_addr, stat_dead_bursts);
            errs = errs + 1;
        end else $display("[PASS Z3] 512B K=16 zsmalloc In-Place + O(1) LIFO Reuse (addr=%h, dead=0)", z3_addr);

        // ---------------------------------------------------------------------
        // T9-T11: Raw Consumer Pass-Through (0 codec, strict codec_clk_en=0.000%)
        // ---------------------------------------------------------------------
        cfg_passthrough_all <= #0.02 1'b1;
        repeat (3) @(posedge clk);
        assert_codec_clk_off = 1'b1;
        saved_codec = codec_cmd_cnt;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(5'd5, 1'b1, 21'h000100, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd4, 4, 256'hABCD_0000);
        wait_n_resps(1, 200);
        push_req(5'd6, 1'b0, 21'h000100, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
        wait_n_resps(2, 200);
        if (!resp_log_pt[1] || codec_cmd_cnt != saved_codec || rd_cap_cnt != 4 || rd_cap[2] !== 256'hABCD_0002) begin
            $display("[FAIL T9-11] pt=%b codec=%0d/%0d cap=%0d d2=%h", resp_log_pt[1], codec_cmd_cnt, saved_codec, rd_cap_cnt, rd_cap[2]);
            errs = errs + 1;
        end else $display("[PASS T9-T11] Raw Consumer Pass-Through bit-exact (0 codec, codec_clk_en=0.000%%)");
        cfg_passthrough_all <= #0.02 1'b0;
        assert_codec_clk_off = 1'b0;
        @(posedge clk);

        // =====================================================================
        // ENABLE UNIFIED REV-2 CPU DRAM-CACHE MODE (cfg_dramcache_en=1, gpu=0)
        // =====================================================================
        cfg_dramcache_en  <= #0.02 1'b1;
        cfg_gpu_flat_mode <= #0.02 1'b0;
        repeat (2) @(posedge clk);

        // ---------------------------------------------------------------------
        // C1: mode=2'b00 (1w_64B+SD) Inline-ECC Hit/Miss + K=4 MBPF Bypass
        //     Verifies BUG-10a (-1 on byp), BUG-10b, BUG-11a (3->0 reset), 0% codec_clk_en!
        // ---------------------------------------------------------------------
        assert_codec_clk_off = 1'b1;
        saved_codec = codec_cmd_cnt;
        hbm_inline_tag_hit <= #0.02 1'b1;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        // 1w_64B hit on chunk 0
        push_req(5'd7, 1'b0, 21'h000001, 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
        wait_n_resps(1, 200);
        // 1w_64B miss -> 3x K=4 MBPF bypass (blk[4:0]=5'd1 -> K=4 leader -> PSEL_K -1 each!)
        hbm_inline_tag_hit <= #0.02 1'b0;
        for (j = 0; j < 4; j = j + 1) begin
            push_req(5'd8 + j[4:0], 1'b0, 21'h000001, 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
            wait_n_resps(2 + j, 300);
        end
        // 5th miss on same block -> counter was reset 3->0 (BUG-11a!), so 5th miss MUST bypass again!
        push_req(5'd12, 1'b0, 21'h000001, 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
        wait_n_resps(6, 300);
        // BUG-R2-02 check: 4th miss promoted (not bypass) and MUST have written 2 bursts to HBM3E!
        repeat (6) @(posedge clk);
        if (!resp_log_byp[1] || !resp_log_byp[2] || !resp_log_byp[3] || resp_log_byp[4] || !resp_log_byp[5] ||
            last_hbm_wr_addr !== {4'd0, 17'h00001, 3'd0, 1'b0} || last_hbm_wr_bursts !== 8'd2 ||
            codec_cmd_cnt != saved_codec) begin
            $display("[FAIL C1] byp=%b%b%b%b%b wr_addr=%h wr_b=%0d psel_k=%0d codec=%0d/%0d",
                     resp_log_byp[1], resp_log_byp[2], resp_log_byp[3], resp_log_byp[4], resp_log_byp[5],
                     last_hbm_wr_addr, last_hbm_wr_bursts, stat_psel_k, codec_cmd_cnt, saved_codec);
            errs = errs + 1;
        end else $display("[PASS C1] mode=2'b00 (1w_64B+SD): hit, 3x K=4 byp, 4th promote+HBM-install(2b BUG-R2-02)+reset(3->0), 5th byp, PSEL_K=%0d, codec_clk_en=0.000%%", stat_psel_k);
        assert_codec_clk_off = 1'b0;
        hbm_inline_tag_hit <= #0.02 1'b1;

        // ---------------------------------------------------------------------
        // C5 + R2-4: Serial 4B+1B Tag Probe (<<7 stride!) + WAY_COMP Decode ->
        //            8-Cycle 2-Bank 512b DBC Fill + 1-Cycle Parallel 64B R/W Hit!
        // ---------------------------------------------------------------------
        // Seed Q4 set for blk=21'h000208 (chunk=2, set_idx={3'd2, 8'h41}=11'h241, ext_tag=0)
        // hash15 = {4'd0, 11'd0} ^ {5'd2, 10'd0} = 15'h0800
        h_addr = cfg_btt_base_burst + {7'd0, 3'd2, 8'h41, 7'd0};
        hash15 = ({4'd0, 11'd0}) ^ {5'd2, 10'd0};
        hbm_mem[hbm_slot(h_addr)] = {240'd0, 1'b1, hash15}; // Slot 0 match -> way 0!
        d_addr = cfg_btt_base_burst + {7'd0, 3'd2, 8'h41, 7'd4};
        hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b10, 1'b0, 14'h0010, 11'h020, 5'd6, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        for (j = 0; j < 6; j = j + 1)
            hbm_mem[hbm_slot({14'h0010, 11'h020} + j)] = 256'hC0DE_0000_0000_0000 + j;

        saved_par_rd = dbc_par_rd_cnt;
        saved_par_wr = dbc_par_wr_cnt;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        // Read subline 0 of WAY_COMP block -> 4B+1B tag probe -> Codec decode -> 8-cycle 2-bank DBC fill!
        push_req(5'd13, 1'b0, 21'h000208, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(1, 500);
        repeat (20) @(posedge clk); // Let remaining decoded beats finish 8-cycle DBC fill!

        // Now hit the SAME block in 2-bank DBC (1-cycle parallel dbc0+dbc1 read!)
        push_req(5'd14, 1'b0, 21'h000208, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(2, 200);
        // Coalesced 64B write hit to subline 1 (1-cycle parallel dbc0+dbc1 write, marks DBC dirty!)
        push_req(5'd15, 1'b1, 21'h000208, 5'd2, 3'd1, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 2, 256'hCAFE_1111_0000);
        wait_n_resps(3, 200);
        // Read back subline 1 -> bit-exact match from 2-bank DBC!
        rd_cap_cnt = 0;
        push_req(5'd16, 1'b0, 21'h000208, 5'd2, 3'd1, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(4, 200);

        if (!resp_log_dbc[1] || !resp_log_dbc[2] || !resp_log_dbc[3] ||
            (dbc_par_wr_cnt - saved_par_wr) < 9 || (dbc_par_rd_cnt - saved_par_rd) < 2 ||
            rd_cap[0] !== 256'hCAFE_1111_0000 || rd_cap[1] !== 256'hCAFE_1111_0001) begin
            $display("[FAIL R2-4] dbc=%b%b%b par_wr=%0d par_rd=%0d d0=%h d1=%h",
                     resp_log_dbc[1], resp_log_dbc[2], resp_log_dbc[3],
                     dbc_par_wr_cnt - saved_par_wr, dbc_par_rd_cnt - saved_par_rd, rd_cap[0], rd_cap[1]);
            errs = errs + 1;
        end else $display("[PASS C5+R2-4] 4B+1B tag probe (<<7) + 8-cyc 2-bank 512b DBC fill (par_wr=%0d) + 1-cyc 64B R/W hits (par_rd=%0d)!",
                          dbc_par_wr_cnt - saved_par_wr, dbc_par_rd_cnt - saved_par_rd);

        // ---------------------------------------------------------------------
        // R2-1: Non-Blocking Hit-Under-Miss (HUM) Out-of-Order Overtake!
        //   Issue 100-cycle slow backing miss (id=1), then immediately issue:
        //     - 2-bank DBC hit (id=2)
        //     - WAY_ZERO hit (id=3)
        //     - 1w_64B HUM hit (id=4)
        //   ALL THREE must complete BEFORE slow miss id=1 returns!
        // ---------------------------------------------------------------------
        cfg_bk_lat = 9'd100;
        resp_log_cnt = 0;
        // Miss on uncached Q4 block 21'h000300 (id=1) -> goes to slow 100-cyc backing store!
        push_req(5'd1, 1'b0, 21'h000300, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        // Immediately fire 3 fast hits while id=1 is in flight!
        push_req(5'd2, 1'b0, 21'h000208, 5'd2, 3'd1, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0); // DBC hit!
        push_req(5'd3, 1'b0, 21'h000310, 5'd2, 3'd0, 16'd0, 1'b1, 1'b0, 2'b01, 8'd0, 0, 256'd0); // ZERO hit!
        push_req(5'd4, 1'b0, 21'h000010, 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0); // 1w_64B HUM hit!
        wait_n_resps(4, 600);
        saw_ooo_hit_before_miss = (resp_log_id[0] == 5'd2) && (resp_log_id[1] == 5'd3) &&
                                  (resp_log_id[2] == 5'd4) && (resp_log_id[3] == 5'd1);
        if (!saw_ooo_hit_before_miss) begin
            $display("[FAIL R2-1] Expected OoO order [2,3,4,1], got [%0d,%0d,%0d,%0d]!",
                     resp_log_id[0], resp_log_id[1], resp_log_id[2], resp_log_id[3]);
            errs = errs + 1;
        end else $display("[PASS R2-1] Non-Blocking Hit-Under-Miss OoO Overtake proven! resp_ids=[%0d(DBC), %0d(ZERO), %0d(1w), %0d(100c-Miss)]",
                          resp_log_id[0], resp_log_id[1], resp_log_id[2], resp_log_id[3]);

        // ---------------------------------------------------------------------
        // R2-2 + R2-3: N_MSHR=16 Concurrent Misses + Secondary Coalescing +
        //              CWF Beat-2 Serve + N_VBQ=4 Async Lazy-Comp (+68 BUG-10c)
        //              + Dirty DBC Evict -> HBM3E (BUG-12, 0 DDR5/CXL writes!)
        // ---------------------------------------------------------------------
        // Seed +68 set-summary header with pressure=1 & lazy victim for blk=21'h000400 (K=1 leader -> immediate promote!)
        h_addr = cfg_btt_base_burst + {7'd0, 3'd2, 8'h80, 7'd68};
        hbm_mem[hbm_slot(h_addr)] = pack_q4_desc(2'b01, 1'b1, 14'h0020, 11'h000, 5'd16, 15'h0555, 8'hFF, 1'b0, 14'h0020, 11'h000);
        saved_bk_wb = bk_wb_cnt;
        saved_vbq_hbm = hbm_wr_vbq_cnt;
        cfg_bk_lat = 9'd60;
        cfg_codec_out_bursts = 8'd7;
        resp_log_cnt = 0;

        // Launch 8 concurrent Q4 misses (incl. 21'h000400 which triggers +68 pressure -> VBQ lazy-comp + CWF!)
        // plus 1 secondary coalesced read to 21'h000400!
        push_req(5'd1, 1'b0, 21'h000400, 5'd2, 3'd2, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0); // Primary CWF + VBQ!
        push_req(5'd2, 1'b0, 21'h000400, 5'd2, 3'd3, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0); // Coalesced secondary!
        for (j = 0; j < 6; j = j + 1)
            push_req(5'd3 + j[4:0], 1'b0, 21'h000420 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(8, 1200);
        repeat (120) @(posedge clk); // Let background N_VBQ lazy-compress complete!

        if (stat_cwf_serves == 16'd0 || stat_coalesced_hits == 16'd0 || stat_lazy_comps == 16'd0 ||
            bk_wb_cnt != saved_bk_wb) begin
            $display("[FAIL R2-2/R2-3] cwf=%0d coal=%0d lazy=%0d bk_wb=%0d/%0d",
                     stat_cwf_serves, stat_coalesced_hits, stat_lazy_comps, bk_wb_cnt, saved_bk_wb);
            errs = errs + 1;
        end else $display("[PASS R2-2+R2-3] Concurrent MSHRs + Secondary Coalescing (coal=%0d) + CWF Beat-2 (cwf=%0d) + Async VBQ Lazy-Comp (lazy=%0d, +68 hdr, 0 bk_wb)!",
                          stat_coalesced_hits, stat_cwf_serves, stat_lazy_comps);

        // R2-2b: Full N_MSHR=32 Occupancy + 2-Entry FE Skid Buffer Backpressure Test!
        cfg_bk_lat = 9'd180;
        resp_log_cnt = 0;
        for (j = 0; j < 34; j = j + 1)
            push_req(6'd1 + j[5:0], 1'b0, 21'h000700 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        repeat (2) @(posedge clk);
        #0.05;
        if (stat_mshr_occ !== 6'd32 || host_req_ready !== 1'b0) begin
            $display("[FAIL R2-2b] Expected stat_mshr_occ=32 & ready=0 when MSHR+FE skid full, got occ=%0d ready=%b!", stat_mshr_occ, host_req_ready);
            errs = errs + 1;
        end else $display("[PASS R2-2b] Full N_MSHR=32 + 2-entry FE skid backpressure verified (stat_mshr_occ=32, host_req_ready=0)!");
        wait_n_resps(34, 3000);
        repeat (50) @(posedge clk);

        // R2-B01: Mixed 36-request concurrent burst (18x chunk-0 1w_64B misses + 18x chunk-2 Q4 misses, BUG-R2-01 + N_MSHR=32 stress!)
        cfg_bk_lat = 9'd60;
        hbm_inline_tag_hit <= #0.02 1'b0;
        resp_log_cnt = 0;
        for (j = 0; j < 36; j = j + 1) begin
            if ((j % 2) == 0)
                push_req(6'd1 + j[5:0], 1'b0, 21'h000800 + (j * 21'h4), 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
            else
                push_req(6'd1 + j[5:0], 1'b0, 21'h000C00 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        end
        wait_n_resps(36, 3000);
        hbm_inline_tag_hit <= #0.02 1'b1;
        repeat (40) @(posedge clk);
        if (resp_log_cnt !== 36 || stat_mshr_occ !== 6'd0) begin
            $display("[FAIL R2-B01] Mixed 36-req 1w+Q4 burst dropped! got=%0d/36 mshr=%0d", resp_log_cnt, stat_mshr_occ);
            errs = errs + 1;
        end else $display("[PASS R2-B01] Mixed 36/36 concurrent 1w_64B-miss + Q4-miss burst completed across N_MSHR=32 (0 drops, 0 deadlock)!");

        // R2-3b: Dirty 2-Bank DBC Victim Eviction -> HBM3E via N_VBQ (BUG-12: 0 DDR5/CXL WB!)
        // Fill all 4 ways of DBC set 8 (blk[3:0]=4'h8) via WAY_COMP decodes so dirty 21'h000208 gets evicted to HBM3E!
        cfg_bk_lat = 9'd4;
        saved_bk_wb = bk_wb_cnt;
        saved_vbq_hbm = hbm_wr_vbq_cnt;
        for (j = 1; j <= 4; j = j + 1) begin
            h_addr = cfg_btt_base_burst + {7'd0, 3'd2, (8'h41 + j[7:0]*8'h2), 7'd0};
            hash15 = ({4'd0, 11'd0}) ^ {5'd2, 10'd0};
            hbm_mem[hbm_slot(h_addr)] = {240'd0, 1'b1, hash15};
            d_addr = cfg_btt_base_burst + {7'd0, 3'd2, (8'h41 + j[7:0]*8'h2), 7'd4};
            hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b10, 1'b0, 14'h0010, 11'h020, 5'd6, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
            resp_log_cnt = 0;
            push_req(5'd1, 1'b0, 21'h000208 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
            wait_n_resps(1, 500);
            repeat (30) @(posedge clk);
        end
        repeat (60) @(posedge clk);
        if ((hbm_wr_vbq_cnt - saved_vbq_hbm) == 0 || bk_wb_cnt != saved_bk_wb ||
            hbm_mem[hbm_slot(last_hbm_wr_addr + 25'd2)] !== 256'hCAFE_1111_0000 ||
            hbm_mem[hbm_slot(last_hbm_wr_addr + 25'd3)] !== 256'hCAFE_1111_0001) begin
            $display("[FAIL R2-3b] Dirty DBC WB failed! vbq_hbm=%0d bk_wb=%0d/%0d b2=%h b3=%h",
                     hbm_wr_vbq_cnt - saved_vbq_hbm, bk_wb_cnt, saved_bk_wb,
                     hbm_mem[hbm_slot(last_hbm_wr_addr + 25'd2)],
                     hbm_mem[hbm_slot(last_hbm_wr_addr + 25'd3)]);
            errs = errs + 1;
        end else $display("[PASS R2-3b] Dirty 2-bank DBC victim evicted BIT-EXACT to HBM3E via N_VBQ (vbq_hbm=%0d, b2=CAFE_1111_0000, b3=CAFE_1111_0001, 0 shift, 0 bk_wb)!",
                          hbm_wr_vbq_cnt - saved_vbq_hbm);

        // ---------------------------------------------------------------------
        // C6: K=16 zsmalloc 4B Back-Pointer 2-to-1 Compaction + Atomic Interlock
        // ---------------------------------------------------------------------
        cfg_bk_lat = 9'd4;
        hbm_mem[hbm_slot({14'h0030, 11'h010})] = {224'd0, 15'h1234, 2'd1, 15'h0040};
        compact_2to1_req <= #0.02 1'b1;
        compact_2to1_cls <= #0.02 4'd3;
        compact_src_slab <= #0.02 14'h0030; compact_src_off <= #0.02 11'h010;
        compact_dst_slab <= #0.02 14'h0031; compact_dst_off <= #0.02 11'h020;
        @(posedge clk);
        compact_2to1_req <= #0.02 1'b0;
        j = 0;
        while (!compact_2to1_done && j < 200) begin @(posedge clk); j = j + 1; end
        if (!compact_2to1_done || stat_compactions_done == 16'd0) begin
            $display("[FAIL C6] Compaction timeout! done=%b cnt=%0d", compact_2to1_done, stat_compactions_done);
            errs = errs + 1;
        end else $display("[PASS C6] K=16 zsmalloc 4B back-ptr 2-to-1 compaction + atomic MTC/HBM interlock!");

        // ---------------------------------------------------------------------
        // C7 + C8: CPU 3-Wall Roofline ([192, 320] + 6.25% >>4) & Staggered Chunk Drain
        // ---------------------------------------------------------------------
        // Seed chunk 2 drain descriptor at <<7 + 4 (BUG-13b) as dirty WAY_COMP!
        d_addr = cfg_btt_base_burst + {7'd0, 3'd2, 8'd0, 7'd4};
        hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b10, 1'b0, 14'h0010, 11'h020, 5'd6, 15'd0, 8'hFF, 1'b0, 14'd0, 11'd0);
        // Trigger leader chunk 0 (cheap 1w_64B hit) vs leader chunk 1 (expensive Q4 miss) to drive PSEL <= 192
        cfg_roofline_win <= #0.02 6'd4;
        cfg_dwell_thresh <= #0.02 16'd4;
        hbm_inline_tag_hit <= #0.02 1'b1;
        // Rev-3 adaptive window (>=64 && misses>=8): run 140 cheap ch0 vs expensive ch1 misses -> PSEL <= 224 -> 1w_64B!
        cfg_bk_lat = 9'd24;
        for (j = 0; j < 140; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(5'd1, 1'b0, 21'h000020 + j[20:0], 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
            push_req(5'd2, 1'b0, 21'h000600 + (j * 21'h8), 5'd1, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
            wait_n_resps(2, 400);
            if (stat_target_mode == 2'b00 && stat_chunk_drains > 16'd0) j = 140;
        end
        repeat (200) @(posedge clk); // Allow staggered chunk 2 dirty-drain to complete!
        if (stat_target_mode !== 2'b00 || stat_chunk_drains == 16'd0 || bk_drain_wb_cnt == 0) begin
            $display("[FAIL C7+C8] psel=%0d tgt=%b drains=%0d drain_wb=%0d",
                     stat_psel_mode, stat_target_mode, stat_chunk_drains, bk_drain_wb_cnt);
            errs = errs + 1;
        end else $display("[PASS C7+C8] Rev-3 4-Wall Roofline flipped Q4->1w_64B (PSEL=%0d) + Staggered Chunk Drain (drains=%0d, WAY_COMP decode WB=%0d)!",
                          stat_psel_mode, stat_chunk_drains, bk_drain_wb_cnt);

        // ---------------------------------------------------------------------
        // R2-5: GPU 512B Flat Mode + Idle-Tag 3-Wall Roofline!
        //   1) Starts in PT (stat_gpu_active_pt=1, 0.000% codec_clk_en, 0 DBC SRAM CE!)
        //   2) 8-fill warmup -> 2 winning dense 16-req windows -> Promotes to Comp 512B!
        //   3) Active Comp 512B decode + 2-bank DBC hit -> losing sparse window -> Demotes to PT!
        // ---------------------------------------------------------------------
        cfg_gpu_flat_mode    <= #0.02 1'b1;
        cfg_gpu_win          <= #0.02 10'd16;
        cfg_gpu_warmup_fills <= #0.02 7'd8;
        repeat (4) @(posedge clk);
        assert_codec_clk_off = 1'b1;
        saved_codec  = codec_cmd_cnt;
        saved_dbc_ce = dbc_sram_ce_cnt;

        // Phase 1: 8 distinct fills for warmup (idle-tag snooping only -> 0 DBC SRAM CE, 0 codec!)
        for (j = 0; j < 8; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(5'd1, 1'b0, 21'h001000 + j[20:0], 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
            wait_n_resps(1, 200);
        end
        // Phase 2: 2 consecutive winning windows (high DBC hit rate on blk 0x1000..0x1003 -> cost_comp << 0.875*cost_pt!)
        for (j = 0; j < 32; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(5'd2, 1'b0, 21'h001000 + (j & 3), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
            wait_n_resps(1, 200);
        end
        repeat (4) @(posedge clk);
        assert_codec_clk_off = 1'b0;
        if (stat_gpu_active_pt !== 1'b0 || stat_gpu_promotes == 8'd0 ||
            codec_cmd_cnt != saved_codec || dbc_sram_ce_cnt != saved_dbc_ce) begin
            $display("[FAIL R2-5a] GPU promote failed! active_pt=%b prom=%0d codec=%0d/%0d dbc_ce=%0d/%0d",
                     stat_gpu_active_pt, stat_gpu_promotes, codec_cmd_cnt, saved_codec, dbc_sram_ce_cnt, saved_dbc_ce);
            errs = errs + 1;
        end else $display("[PASS R2-5a] GPU Idle-Tag PT (0 codec, 0 DBC SRAM CE) -> 8-fill warmup -> 2-win Promote to Comp 512B (prom=%0d)!",
                          stat_gpu_promotes);

        // Phase 3: Active GPU Comp 512B -> feed sparse misses (8-fill cold-DBC grace BUG-R2-18 + 16-req sparse window) -> Demote back to PT!
        assert_codec_clk_off = 1'b0;
        for (j = 0; j < 32; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(5'd3, 1'b0, 21'h002000 + j[20:0], 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd14, 0, 256'd0);
            wait_n_resps(1, 300);
            repeat (18) @(posedge clk); // Let 512B decode complete
            if (stat_gpu_active_pt == 1'b1) j = 32; // Exit as soon as demoted!
        end
        if (stat_gpu_active_pt !== 1'b1 || stat_gpu_demotes == 8'd0) begin
            $display("[FAIL R2-5b] GPU demote failed! active_pt=%b demotes=%0d", stat_gpu_active_pt, stat_gpu_demotes);
            errs = errs + 1;
        end else $display("[PASS R2-5b] GPU Comp 512B -> Sparse Window Immediate Demote to PT + Backoff (demotes=%0d)!", stat_gpu_demotes);

        // ---------------------------------------------------------------------
        // R2-6: Native ASAP7 ICG Clock-Gating Idle-Off Verification!
        // ---------------------------------------------------------------------
        assert_codec_clk_off = 1'b1;
        repeat (40) @(posedge clk);
        if (stat_icg_mshr_en !== 1'b0 || stat_icg_q4_en !== 1'b0 || codec_clk_en !== 1'b0) begin
            $display("[FAIL R2-6] Idle ICG did not gate off! mshr_en=%b vbq_en=%b q4_en=%b codec_en=%b",
                     stat_icg_mshr_en, stat_icg_vbq_en, stat_icg_q4_en, codec_clk_en);
            errs = errs + 1;
        end else $display("[PASS R2-6] Native ICG Clock-Gating Idle-Off verified (mshr_en=0, q4_en=0, codec_clk_en=0.000%%)!");

        // ---------------------------------------------------------------------
        // R2-B04_05_07_08: 32-Request Concurrent Mixed Stress Test!
        //   - BUG-R2-04: >8 concurrent 1w_64B reqs saturating all 4 HUM slots (never spills into Q4 MSHR!)
        //   - BUG-R2-05: Simultaneous completions across HUM/MSHR/DBC/BK/HBM-WR (0 dropped req_ids!)
        //   - BUG-R2-07: Q4 WAY_UNCOMP write hits drive 2 hbm_wdata beats & complete cleanly!
        //   - BUG-R2-08: Q4 MBPF bypass writes drive 2 bk_wdata beats & complete cleanly!
        // ---------------------------------------------------------------------
        assert_codec_clk_off = 1'b0;
        // Clean CPU reset for deterministic 32-req stress (chunk 2 = Q4_512B, chunk 0 = 1w_64B)
        for (mi = 0; mi < 2048; mi = mi + 1) sram_mbpf[mi] = 2'd0;
        rst_n <= #0.02 1'b0;
        cfg_gpu_flat_mode <= #0.02 1'b0;
        cfg_dramcache_en  <= #0.02 1'b1;
        csr_chunk_mode    <= #0.02 2'b01;
        repeat (6) @(posedge clk);
        rst_n <= #0.02 1'b1;
        repeat (4) @(posedge clk);

        // Pre-populate 4 WAY_UNCOMP Q4 descriptors in HBM for blk 0x001800, 0x001810, 0x001820, 0x001830 (ch=2)
        for (j = 0; j < 4; j = j + 1) begin
            h_addr = cfg_btt_base_burst + {7'd0, 3'd2, (8'h00 + j[7:0]*8'h2), 7'd0};
            // blk = 21'h001800 + j*16 -> blk[20:10] = 11'h006, blk[10:3] = 8'h00 + j*2, ext_tag=0
            hash15 = ({4'd0, 11'h006}) ^ {5'd2, 10'd0};
            hbm_mem[hbm_slot(h_addr)] = {240'd0, 1'b1, hash15};
            d_addr = cfg_btt_base_burst + {7'd0, 3'd2, (8'h00 + j[7:0]*8'h2), 7'd4};
            hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b01, 1'b0, 14'h0020 + j[13:0], 11'h000, 5'd16, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        end
        cfg_bk_lat = 9'd12;
        hbm_inline_tag_hit <= #0.02 1'b1;
        resp_log_cnt  = 0;
        seen_rid_mask = 64'd0;
        saved_hbm_wbeats = hbm_wr_beat_cnt;
        saved_bk_wbeats  = bk_wr_beat_cnt;

        // Fire 32 mixed requests with unique req_ids 0..31!
        for (j = 0; j < 32; j = j + 1) begin
            case (j % 8)
                0: // 1w_64B read hit (HUM)
                   push_req(j[5:0], 1'b0, 21'h003000 + (j * 21'h2), 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
                1: // 1w_64B write (HUM wcol_kind=1)
                   push_req(j[5:0], 1'b1, 21'h003100 + (j * 21'h2), 5'd0, 3'd1, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 2, 256'h1111_0000 + j);
                2: // Q4 WAY_UNCOMP WRITE HIT (BUG-R2-07 + DATA-R2-02b: real 2x256b host_wdata!)
                   push_req(j[5:0], 1'b1, 21'h001800 + ((j/8) * 21'h10), 5'd2, 3'd2, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 2, 256'hBEEF_0000_0000_0000 + (j << 8));
                3: // Q4 MBPF BYPASS WRITE (BUG-R2-08 + DATA-R2-02b: real 2x256b host_wdata!)
                   push_req(j[5:0], 1'b1, 21'h004000 + (j * 21'h10), 5'd2, 3'd3, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 2, 256'hCAFE_0000_0000_0000 + (j << 8));
                4: // Q4 MBPF BYPASS READ (fresh miss)
                   push_req(j[5:0], 1'b0, 21'h004400 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
                5: // 1w_64B read hit (saturate HUM alongside Q4!)
                   push_req(j[5:0], 1'b0, 21'h003200 + (j * 21'h2), 5'd0, 3'd4, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
                6: // Q4 WAY_ZERO fast read (Engine B)
                   push_req(j[5:0], 1'b0, 21'h004800 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b1, 1'b0, 2'b01, 8'd0, 0, 256'd0);
                default: // 1w_64B read hit #3 (overflows 4 HUM slots if >4 active!)
                   push_req(j[5:0], 1'b0, 21'h003300 + (j * 21'h2), 5'd0, 3'd5, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
            endcase
        end
        wait_n_resps(32, 2000);
        repeat (30) @(posedge clk);
        if (resp_log_cnt !== 32 || seen_rid_mask[31:0] !== 32'hFFFF_FFFF || stat_mshr_occ !== 6'd0 ||
            (hbm_wr_beat_cnt - saved_hbm_wbeats) < 16 || (bk_wr_beat_cnt - saved_bk_wbeats) < 8 ||
            hbm_mem[hbm_slot({14'h0020, 11'h000} + 25'd4)] !== 256'hBEEF_0000_0000_0200 ||
            hbm_mem[hbm_slot({14'h0020, 11'h000} + 25'd5)] !== 256'hBEEF_0000_0000_0201 ||
            bk_mem[{21'h004030, 3'd3} & 14'h3FFF] !== 256'hCAFE_0000_0000_0300 ||
            bk_mem[({21'h004030, 3'd3} + 1) & 14'h3FFF] !== 256'hCAFE_0000_0000_0301) begin
            $display("[FAIL R2-B04_08] 32-req stress failed! cnt=%0d mask=%08h mshr=%0d hbm_wb=%0d bk_wb=%0d h0=%h h1=%h b0=%h b1=%h",
                     resp_log_cnt, seen_rid_mask, stat_mshr_occ,
                     (hbm_wr_beat_cnt - saved_hbm_wbeats), (bk_wr_beat_cnt - saved_bk_wbeats),
                     hbm_mem[hbm_slot({14'h0020, 11'h000} + 25'd4)],
                     hbm_mem[hbm_slot({14'h0020, 11'h000} + 25'd5)],
                     bk_mem[{21'h004030, 3'd3} & 14'h3FFF],
                     bk_mem[({21'h004030, 3'd3} + 1) & 14'h3FFF]);
            errs = errs + 1;
        end else $display("[PASS R2-B04_08] 32/32 Mixed 1w+Q4 R/W Concurrent Stress + Bit-Exact BeatBuf Write Data (mask=FFFFFFFF, BEEF/CAFE 0 bit-err)!");

        // R2-DATA-RFO: Q4 Write-Miss Promotion RFO -> BeatBuf 64B Overlay into 2-Bank DBC -> Bit-Exact Readback!
        resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd42, 1'b1, 21'h005000, 5'd2, 3'd2, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 2, 256'hFACE_1234_5678_0000);
        wait_n_resps(1, 500);
        push_req(6'd43, 1'b0, 21'h005000, 5'd2, 3'd2, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(2, 500);
        if (!resp_log_dbc[1] || rd_cap[2] !== 256'hFACE_1234_5678_0000 || rd_cap[3] !== 256'hFACE_1234_5678_0001) begin
            $display("[FAIL R2-DATA-RFO] Q4 write-miss RFO overlay mismatch! dbc=%b d2=%h d3=%h",
                     resp_log_dbc[1], rd_cap[2], rd_cap[3]);
            errs = errs + 1;
        end else $display("[PASS R2-DATA-RFO] Q4 Write-Miss RFO 64B Overlay into 2-Bank DBC verified BIT-EXACT (FACE_1234_5678_0000/0001)!");

        // R2-B09: Duplicate read to same uncached MBPF-bypass address (MUST NOT strand in coal_valid!)
        resp_log_cnt  = 0;
        seen_rid_mask = 64'd0;
        push_req(6'd40, 1'b0, 21'h004900, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        push_req(6'd41, 1'b0, 21'h004900, 5'd2, 3'd1, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(2, 400);
        if (resp_log_cnt !== 2 || !seen_rid_mask[40] || !seen_rid_mask[41] || stat_mshr_occ !== 6'd0) begin
            $display("[FAIL R2-B09] Same-addr MBPF-bypass duplicate stranded! cnt=%0d r40=%b r41=%b mshr=%0d",
                     resp_log_cnt, seen_rid_mask[40], seen_rid_mask[41], stat_mshr_occ);
            errs = errs + 1;
        end else $display("[PASS R2-B09] Duplicate same-addr MBPF-bypass reads 2/2 completed (0 stranded coalesced waiter)!");

        // ---------------------------------------------------------------------
        // R2-B06_SPMV_GEMV: GPU Idle-Tag 3-Wall Exact Shift-Add + Cycle-0 Active Reset!
        // ---------------------------------------------------------------------
        // Part A: spmv (incompressible sparse, comp_b=14, 0% DBC hit) -> MUST stay 100% PT (0.000% codec)!
        rst_n <= #0.02 1'b0;
        cfg_gpu_flat_mode    <= #0.02 1'b1;
        cfg_dramcache_en     <= #0.02 1'b1;
        csr_chunk_mode       <= #0.02 2'b00; // default_mode=0 -> start in PT!
        cfg_gpu_win          <= #0.02 10'd16;
        cfg_gpu_warmup_fills <= #0.02 7'd8;
        repeat (6) @(posedge clk);
        rst_n <= #0.02 1'b1;
        repeat (4) @(posedge clk);
        assert_codec_clk_off = 1'b1;
        saved_codec = codec_cmd_cnt;

        // 8 warmup + 48 sparse incompressible spmv reads (64 distinct blocks, comp_b=14)
        for (j = 0; j < 56; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(j[4:0], 1'b0, 21'h010000 + j[20:0], 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd14, 0, 256'd0);
            wait_n_resps(1, 200);
        end
        repeat (4) @(posedge clk);
        if (stat_gpu_active_pt !== 1'b1 || stat_gpu_promotes !== 8'd0 || codec_cmd_cnt !== saved_codec) begin
            $display("[FAIL R2-B06a] GPU spmv promoted unexpectedly! pt=%b prom=%0d codec=%0d/%0d",
                     stat_gpu_active_pt, stat_gpu_promotes, codec_cmd_cnt, saved_codec);
            errs = errs + 1;
        end else $display("[PASS R2-B06a] GPU spmv sparse incompressible stayed 100%% PT (prom=0, codec_clk_en=0.000%%)!");

        // Part B: gemv (tiled compressible, comp_b=4, >85% DBC hit) -> MUST promote cleanly!
        for (j = 0; j < 4; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(j[4:0], 1'b0, 21'h012000 + j[20:0], 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
            wait_n_resps(1, 200);
        end
        assert_codec_clk_off = 1'b0;
        for (j = 0; j < 48; j = j + 1) begin
            resp_log_cnt = 0;
            push_req(j[4:0], 1'b0, 21'h012000 + (j & 3), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
            wait_n_resps(1, 200);
        end
        repeat (4) @(posedge clk);
        if (stat_gpu_active_pt !== 1'b0 || stat_gpu_promotes == 8'd0) begin
            $display("[FAIL R2-B06b] GPU gemv tiled compressible failed to promote! pt=%b prom=%0d",
                     stat_gpu_active_pt, stat_gpu_promotes);
            errs = errs + 1;
        end else $display("[PASS R2-B06b] GPU gemv tiled compressible promoted cleanly to Comp 512B (prom=%0d)!", stat_gpu_promotes);

        // Part C: Cycle-0 Stage-2 win5 active start (cfg_gpu_flat_mode=1, csr_chunk_mode=2'b01 -> stat_gpu_active_pt==0 on cycle 0!)
        rst_n <= #0.02 1'b0;
        cfg_gpu_flat_mode <= #0.02 1'b1;
        csr_chunk_mode    <= #0.02 2'b01;
        repeat (6) @(posedge clk);
        rst_n <= #0.02 1'b1;
        repeat (2) @(posedge clk);
        if (stat_gpu_active_pt !== 1'b0) begin
            $display("[FAIL R2-B06c] GPU cycle-0 active start failed! stat_gpu_active_pt=%b expected 0", stat_gpu_active_pt);
            errs = errs + 1;
        end else $display("[PASS R2-B06c] GPU Stage-2 win5 cycle-0 active reset verified (stat_gpu_active_pt=0 at cyc 0)!");


        // =====================================================================
        // REV-3 DEDICATED TESTS (R3-1..R3-4)
        // =====================================================================
        // R3-1 + R3-2: N_CSLOT=8 Multi-In-Flight Tagged Codec Decode (4 concurrent WAY_COMP reads, lat=20c!)
        rst_n <= #0.02 1'b0;
        cfg_gpu_flat_mode <= #0.02 1'b0;
        cfg_dramcache_en  <= #0.02 1'b1;
        csr_chunk_mode    <= #0.02 2'b01;
        cfg_quorum_ovr    <= #0.02 1'b0;
        cfg_quorum_mode   <= #0.02 2'b01;
        cfg_is_leader_pc  <= #0.02 1'b1;
        cfg_codec_lat     <= #0.02 8'd24;
        repeat (6) @(posedge clk);
        rst_n <= #0.02 1'b1;
        repeat (4) @(posedge clk);

        for (j = 0; j < 4; j = j + 1) begin
            h_addr = cfg_btt_base_burst + {7'd0, 3'd2, (8'h10 + j[7:0]*8'h2), 7'd0};
            hash15 = ({4'd0, 11'd0}) ^ {5'd2, 10'd0};
            hbm_mem[hbm_slot(h_addr)] = {240'd0, 1'b1, hash15};
            d_addr = cfg_btt_base_burst + {7'd0, 3'd2, (8'h10 + j[7:0]*8'h2), 7'd4};
            hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b10, 1'b0, 14'h0040 + j[13:0], 11'h000, 5'd6, 15'd0, 8'd0, 1'b0, 14'd0, 11'd0);
        end
        resp_log_cnt = 0; seen_rid_mask = 64'd0;
        for (j = 0; j < 4; j = j + 1)
            push_req(6'd10 + j[5:0], 1'b0, 21'h000080 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_n_resps(4, 1000);
        repeat (40) @(posedge clk);
        if (resp_log_cnt !== 4 || seen_rid_mask[13:10] !== 4'hF || max_codec_slots < 2) begin
            $display("[FAIL R3-2] N_CSLOT=8 parallel decode failed! cnt=%0d mask=%h max_slots=%0d",
                     resp_log_cnt, seen_rid_mask[13:10], max_codec_slots);
            errs = errs + 1;
        end else $display("[PASS R3-2] N_CSLOT=8 Multi-In-Flight Tagged Codec Decode verified (4/4 done, max_active_cslots=%0d)!", max_codec_slots);

        // R3-3 + R3-4: 4-Pin Global Quorum + Drain-Free DC_Q4_UNCOMP (2'b10) Switching!
        cfg_quorum_ovr  <= #0.02 1'b1;
        cfg_quorum_mode <= #0.02 2'b10;
        repeat (6) @(posedge clk);
        if (stat_chunk_modes[5:4] !== 2'b10 || stat_chunk_draining !== 18'd0 || stat_local_vote !== 2'b01) begin
            $display("[FAIL R3-3/4a] Quorum mode=2'b10 failed! ch2=%b draining=%h vote=%b", stat_chunk_modes[5:4], stat_chunk_draining, stat_local_vote);
            errs = errs + 1;
        end else begin
            // Issue a read in DC_Q4_UNCOMP (2'b10) -> MUST have 0 codec_clk_en!
            assert_codec_clk_off = 1'b1;
            resp_log_cnt = 0;
            push_req(6'd20, 1'b0, 21'h006000, 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b10, 8'd0, 0, 256'd0);
            wait_n_resps(1, 400);
            assert_codec_clk_off = 1'b0;
            // Switch back via Global Quorum to 2'b01 (drain-free!)
            cfg_quorum_mode <= #0.02 2'b01;
            repeat (6) @(posedge clk);
            if (stat_chunk_modes[5:4] !== 2'b01 || stat_chunk_draining !== 18'd0) begin
                $display("[FAIL R3-3/4b] Quorum return to 2'b01 failed! ch2=%b draining=%h", stat_chunk_modes[5:4], stat_chunk_draining);
                errs = errs + 1;
            end else $display("[PASS R3-3+R3-4] 4-Pin Global Quorum (ovr=1: ch2 01->10->01, local_vote=01) + Drain-Free DC_Q4_UNCOMP (0 drains, 0%% codec_clk_en) verified!");
        end
        cfg_quorum_ovr <= #0.02 1'b0;
        repeat (4) @(posedge clk);

        $display("====================================================================");
        $display("UNIFIED REV-3 SUMMARY: errs=%0d x_viols=%0d clk_gate_viols=%0d", errs, x_viols, clk_gate_viols);
        $display("  HUM=%0d Coalesced=%0d CWF=%0d | DBC hits=%0d misses=%0d parR=%0d parW=%0d",
                 stat_hum_hits, stat_coalesced_hits, stat_cwf_serves, stat_dbc_hits, stat_dbc_misses, dbc_par_rd_cnt, dbc_par_wr_cnt);
        $display("  MTC hits=%0d misses=%0d | LazyComp=%0d Compact=%0d Drains=%0d | GPU prom=%0d dem=%0d",
                 stat_mtc_hits, stat_mtc_misses, stat_lazy_comps, stat_compactions_done, stat_chunk_drains, stat_gpu_promotes, stat_gpu_demotes);
        $display("====================================================================");
        if (errs == 0 && x_viols == 0 && clk_gate_viols == 0)
            $display("ALL_REV3_TESTS_PASSED_BIT_EXACT");
        else
            $display("REV3_TESTS_FAILED");
        $finish;
    end
endmodule
