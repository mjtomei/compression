`timescale 1ns/1ps
// =============================================================================
// rev2_stage1_top.v
//
// Zero-Black-Box Stage-1 Verilator 5.055 Hardware Wrapper for Unified Rev-2:
//   - UNMODIFIED %50 pc_hbm3e_ctrl_rev2.v (N_MSHR=16, N_VBQ=4, 512B-only CPU+GPU)
//   - REAL %53 BSIM4-compiled SRAM & AVFS models:
//       * 1x sram_mtc_16kb_6t   (16 KB/PC 4-way MTC)
//       * 2x sram_dbc_16kb_6t   (32 KB/PC 2-bank 512b-wide WB DBC: b0=even, b1=odd!)
//       * 1x sram_mbpf_512b_6t  (512 B/PC 2048x2b Counting Miss-Bypass Filter)
//       * 1x sram_beatbuf_8kb_6t(8 KB/PC 256x256b Beat Buffer)
//       * 1x blk_avfs_canary_500(Nominal-bounded AVFS Canary)
// =============================================================================

module rev2_stage1_top #(
    parameter integer N_MSHR    = 32,
    parameter integer LOG2_MSHR = 5,
    parameter integer N_VBQ     = 4
)(
    input  wire         clk,
    input  wire         rst_n,

    // Mode, RMT, Chunk & Adaptive Roofline CSRs
    input  wire         cfg_gpu_flat_mode,
    input  wire         cfg_dramcache_en,
    input  wire         cfg_passthrough_all,
    input  wire [24:0]  cfg_btt_base_burst,
    input  wire [13:0]  cfg_slab_base_id,

    input  wire         csr_we,
    input  wire [2:0]   csr_idx,
    input  wire [20:0]  csr_base,
    input  wire [20:0]  csr_mask,
    input  wire [1:0]   csr_mode,
    input  wire         csr_tier_b,
    input  wire         csr_valid,

    input  wire         csr_chunk_we,
    input  wire [4:0]   csr_chunk_id,
    input  wire [1:0]   csr_chunk_mode,
    input  wire         csr_chunk_pin,

    input  wire [5:0]   cfg_roofline_win,
    input  wire [7:0]   cfg_hbm_bw_inv_q8,
    input  wire [9:0]   cfg_bk_bw_inv_q8,
    input  wire [7:0]   cfg_psel_hyst,
    input  wire [2:0]   cfg_rf_db_shift,
    input  wire [15:0]  cfg_dwell_thresh,
    input  wire [7:0]   cfg_drain_walk_max,
    input  wire [16:0]  cfg_mbpf_age_thresh,
    input  wire [9:0]   cfg_gpu_win,
    input  wire [6:0]   cfg_gpu_warmup_fills,
    input  wire [5:0]   host_inflight_rd_cnt,

    // K=16 zsmalloc 2-to-1 Compaction
    input  wire         compact_2to1_req,
    input  wire [3:0]   compact_2to1_cls,
    input  wire [13:0]  compact_src_slab,
    input  wire [10:0]  compact_src_off,
    input  wire [13:0]  compact_dst_slab,
    input  wire [10:0]  compact_dst_off,
    output wire         compact_2to1_done,
    output wire         compact_interlock_active,

    // AVFS telemetry
    output wire [7:0]   avfs_vdd_trim,
    output wire         avfs_alert,

    // Host OoO Interface
    input  wire         host_req_valid,
    output wire         host_req_ready,
    input  wire [5:0]   host_req_id,
    input  wire         host_req_wr,
    input  wire [20:0]  host_req_blk_addr,
    input  wire         host_req_user_ovr,
    input  wire [1:0]   host_req_user_mode,
    input  wire [7:0]   host_req_pt_bursts,
    input  wire [4:0]   host_req_chunk_id,
    input  wire [2:0]   host_req_subline,
    input  wire [15:0]  host_req_ext_tag,
    input  wire         host_req_is_zero,

    input  wire         host_wdata_valid,
    output wire         host_wdata_ready,
    input  wire [255:0] host_wdata,

    output wire         host_rdata_valid,
    input  wire         host_rdata_ready,
    output wire [255:0] host_rdata,
    output wire         host_rdata_last,
    output wire [5:0]   host_rdata_id,

    output wire         host_resp_valid,
    output wire [5:0]   host_resp_id,
    output wire         host_resp_wr,
    output wire [1:0]   host_resp_mode,
    output wire         host_resp_passthrough,
    output wire         host_resp_tier_b,
    output wire         host_resp_mtc_hit,
    output wire         host_resp_bypass,
    output wire         host_resp_inplace,
    output wire [7:0]   host_resp_bursts,
    output wire         host_resp_dc_hit,
    output wire [2:0]   host_resp_hit_type,
    output wire         host_resp_dbc_hit,
    output wire         host_resp_bk_bypass,
    output wire         host_resp_zero_hit,
    output wire         host_resp_lazy_comp,
    output wire         host_resp_incomp_evict,
    output wire         host_resp_cwf,
    output wire         host_resp_coalesced,

    // Tagged Non-Blocking HBM3E Interface
    output wire         hbm_cmd_valid,
    input  wire         hbm_cmd_ready,
    output wire         hbm_cmd_wr,
    output wire         hbm_cmd_is_tag,
    output wire [5:0]   hbm_cmd_id,
    output wire [24:0]  hbm_cmd_addr,
    output wire [7:0]   hbm_cmd_bursts,
    input  wire         hbm_inline_tag_hit,
    input  wire         hbm_inline_dirty,
    output wire         hbm_wdata_valid,
    input  wire         hbm_wdata_ready,
    output wire [255:0] hbm_wdata,
    output wire         hbm_wdata_last,
    input  wire         hbm_rdata_valid,
    output wire         hbm_rdata_ready,
    input  wire [255:0] hbm_rdata,
    input  wire [5:0]   hbm_rdata_id,

    // Tagged Non-Blocking Backing Interface (DDR5 / CXL 3.0)
    output wire         bk_cmd_valid,
    input  wire         bk_cmd_ready,
    output wire         bk_cmd_wr,
    output wire         bk_cmd_bypass,
    output wire         bk_cmd_drain,
    output wire         bk_cmd_cwf,
    output wire [4:0]   bk_cmd_id,
    output wire [31:0]  bk_cmd_addr,
    output wire [4:0]   bk_cmd_bursts,
    output wire         bk_wdata_valid,
    input  wire         bk_wdata_ready,
    output wire [255:0] bk_wdata,
    output wire         bk_wdata_last,
    input  wire         bk_rdata_valid,
    output wire         bk_rdata_ready,
    input  wire [255:0] bk_rdata,
    input  wire [4:0]   bk_rdata_id,
    input  wire         bk_rdata_last,

    // Codec Interface
    output wire         codec_clk_en,
    output wire         codec_cmd_valid,
    input  wire         codec_cmd_ready,
    output wire         codec_cmd_enc,
    output wire         codec_cmd_mode4k,
    output wire [2:0]   codec_lane_id,
    output wire [3:0]   codec_stream_id,
    output wire [7:0]   codec_in_bursts,
    output wire         codec_in_valid,
    input  wire         codec_in_ready,
    output wire [255:0] codec_in_data,
    input  wire         codec_out_valid,
    output wire         codec_out_ready,
    input  wire [255:0] codec_out_data,
    input  wire         codec_done,
    input  wire         codec_bypass_flag,
    input  wire [7:0]   codec_out_bursts,

    // Status & Telemetry
    output wire         compact_req,
    output wire [13:0]  compact_slab_id,
    output wire [13:0]  stat_active_slab,
    output wire [10:0]  stat_active_offset,
    output wire [15:0]  stat_dead_bursts,
    output wire [15:0]  stat_mtc_hits,
    output wire [15:0]  stat_mtc_misses,
    output wire [15:0]  stat_pt_ops,
    output wire [8:0]   stat_psel_mode,
    output wire [9:0]   stat_psel_k,
    output wire [1:0]   stat_target_mode,
    output wire [17:0]  stat_chunk_draining,
    output wire [35:0]  stat_chunk_modes,
    output wire [15:0]  stat_dbc_hits,
    output wire [15:0]  stat_dbc_misses,
    output wire [15:0]  stat_tag_probes,
    output wire [15:0]  stat_lazy_comps,
    output wire [15:0]  stat_incomp_byp,
    output wire [15:0]  stat_compactions_done,
    output wire [15:0]  stat_chunk_drains,
    output wire [5:0]   stat_mshr_occ,
    output wire [2:0]   stat_vbq_occ,
    output wire [15:0]  stat_hum_hits,
    output wire [15:0]  stat_coalesced_hits,
    output wire [15:0]  stat_cwf_serves,
    output wire         stat_gpu_active_pt,
    output wire [7:0]   stat_gpu_promotes,
    output wire [7:0]   stat_gpu_demotes,
    output wire         stat_icg_mshr_en,
    output wire         stat_icg_vbq_en,
    output wire         stat_icg_q4_en,

    // SRAM CE observability
    output wire         obs_mtc_ce,
    output wire         obs_dbc0_ce,
    output wire         obs_dbc1_ce,
    output wire         obs_mbpf_ce,
    output wire         obs_buf_ce
);
    wire [7:0]   avfs_canary_code;

    wire         mtc_sram_ce, mtc_sram_we;
    wire [8:0]   mtc_sram_addr;
    wire [255:0] mtc_data_wdata, mtc_data_rdata;
    wire [71:0]  mtc_tag_wdata, mtc_tag_rdata;
    wire [3:0]   mtc_tag_way_we;

    wire         dbc0_sram_ce, dbc0_sram_we;
    wire [8:0]   dbc0_sram_addr;
    wire [255:0] dbc0_data_wdata, dbc0_data_rdata;
    wire [95:0]  dbc0_tag_wdata, dbc0_tag_rdata;
    wire [3:0]   dbc0_tag_way_we;

    wire         dbc1_sram_ce, dbc1_sram_we;
    wire [8:0]   dbc1_sram_addr;
    wire [255:0] dbc1_data_wdata, dbc1_data_rdata;
    wire [95:0]  dbc1_tag_wdata, dbc1_tag_rdata;
    wire [3:0]   dbc1_tag_way_we;

    wire         buf_sram_ce, buf_sram_we;
    wire [7:0]   buf_sram_addr;
    wire [255:0] buf_sram_wdata, buf_sram_rdata;

    wire         mbpf_sram_ce, mbpf_sram_we;
    wire [10:0]  mbpf_sram_addr;
    wire [1:0]   mbpf_sram_wdata, mbpf_sram_rdata;

    assign obs_mtc_ce  = mtc_sram_ce;
    assign obs_dbc0_ce = dbc0_sram_ce;
    assign obs_dbc1_ce = dbc1_sram_ce;
    assign obs_mbpf_ce = mbpf_sram_ce;
    assign obs_buf_ce  = buf_sram_ce;

    // 1. REAL %53 AVFS Canary Replica
    blk_avfs_canary_500 u_avfs (
        .clk(clk), .rst_n(rst_n),
        .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code)
    );

    // 2. REAL %53 16 KB/PC 4-Way MTC SRAM (6T default, or B11 8T with -DUSE_SRAM_8T)
`ifdef USE_SRAM_8T
    sram_mtc_16kb_8t u_mtc (
`else
    sram_mtc_16kb_6t u_mtc (
`endif
        .clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
        .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
        .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata)
    );

    // 3. REAL %53 32 KB/PC 2-Bank 512b-Wide DBC (2x sram_dbc_16kb_{6t,8t}: b0=even, b1=odd!)
`ifdef USE_SRAM_8T
    sram_dbc_16kb_8t u_dbc0 (
`else
    sram_dbc_16kb_6t u_dbc0 (
`endif
        .clk(clk), .ce(dbc0_sram_ce), .we(dbc0_sram_we), .addr(dbc0_sram_addr),
        .data_wdata(dbc0_data_wdata), .data_rdata(dbc0_data_rdata),
        .tag_wdata(dbc0_tag_wdata), .tag_way_we(dbc0_tag_way_we), .tag_rdata(dbc0_tag_rdata)
    );
`ifdef USE_SRAM_8T
    sram_dbc_16kb_8t u_dbc1 (
`else
    sram_dbc_16kb_6t u_dbc1 (
`endif
        .clk(clk), .ce(dbc1_sram_ce), .we(dbc1_sram_we), .addr(dbc1_sram_addr),
        .data_wdata(dbc1_data_wdata), .data_rdata(dbc1_data_rdata),
        .tag_wdata(dbc1_tag_wdata), .tag_way_we(dbc1_tag_way_we), .tag_rdata(dbc1_tag_rdata)
    );

    // 4. REAL %53 8 KB/PC Beat Buffer SRAM
`ifdef USE_SRAM_8T
    sram_beatbuf_8kb_8t u_buf (
`else
    sram_beatbuf_8kb_6t u_buf (
`endif
        .clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
        .wdata(buf_sram_wdata), .rdata(buf_sram_rdata)
    );

    // 5. REAL %53 512 B/PC Miss-Bypass Filter SRAM
`ifdef USE_SRAM_8T
    sram_mbpf_512b_8t u_mbpf (
`else
    sram_mbpf_512b_6t u_mbpf (
`endif
        .clk(clk), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
        .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata)
    );

    // 6. UNMODIFIED %50 pc_hbm3e_ctrl_rev2 (parameterless inst -> works identically for RTL & Post-Route GLS!)
    pc_hbm3e_ctrl_rev2 u_ctrl (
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
        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_id(host_req_id),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts),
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
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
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
endmodule
