`timescale 1ns/1ps
// =============================================================================
// whole_bank_u0_m1024_top.v
//
// Whole-Bank 1-PC Real Silicon Verilator 5.055 Top Module (ZERO Black Boxes!):
//   1. Locked Unified Rev-2 Controller (`pc_hbm3e_ctrl_rev2`, sha256 e8afff89)
//      + ALL 5 %53 Compact-v2 8T Bank SRAMs (1x sram_mtc_16kb_8t, 2x sram_dbc_16kb_8t,
//        1x sram_mbpf_512b_8t, 1x sram_beatbuf_8kb_8t) + blk_avfs_canary_500
//        via rev2_stage1_top (-DUSE_SRAM_8T).
//   2. %53 Compact-v2 8T Lane Copy SRAM (`sram_copy_24kb_8t`) + Via-ROM (`rom_lean_4p75kb`,
//      loaded with calibrated U0_K2_1L GPU ROM image `rom_lean_u0_d2.hex`).
//   3. %33 REAL POST-ROUTE REPAIRED M=1024 + BootClamp U0 Silicon Lane (154,321 real
//      7nm ASAP7 SLVT + custom cells!):
//        - u0_gpu_w1_r0_c0_bootclamp        (15,756 cells, live 96-row Dual-Speed BIST!)
//        - blk_exactnorm_96_p7_u60          (24,483 cells, 7-stage ExactNorm)
//        - u0_gpu_head_0 + u0_gpu_head_1    (15,493 cells, baked U0_K2_1L_gpu_sp65)
//        - 4x blk_nibble_softmax_p11_m1024  (78,532 cells, 11-stage M=1024 softmax)
//        - 4x blk_tans4b_p8_m1024           (21,168 cells, 8-stage M=1024 16b rANS)
// =============================================================================

module whole_bank_u0_m1024_top (
    input  wire         clk,
    input  wire         rst_n,

    // --- Rev-2 Controller Bank Interface (passed directly to rev2_stage1_top) ---
    input  wire         cfg_gpu_flat_mode,
    input  wire         cfg_dramcache_en,
    input  wire         cfg_passthrough_all,
    input  wire [24:0]  cfg_btt_base_burst,
    input  wire [13:0]  cfg_slab_base_id,
    input  wire         csr_chunk_we,
    input  wire [4:0]   csr_chunk_id,
    input  wire [1:0]   csr_chunk_mode,
    input  wire         csr_chunk_pin,
    input  wire [5:0]   host_inflight_rd_cnt,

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
    output wire         host_resp_dc_hit,
    output wire [2:0]   host_resp_hit_type,
    output wire         host_resp_dbc_hit,
    output wire         host_resp_bk_bypass,
    output wire [7:0]   host_resp_bursts,

    // HBM3E MC Tagged Non-Blocking Interface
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

    // Backing Store Interface
    output wire         bk_cmd_valid,
    input  wire         bk_cmd_ready,
    output wire         bk_cmd_wr,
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

    // Controller <-> Lane Codec Streaming Interface
    output wire         codec_clk_en,
    output wire         codec_cmd_valid,
    input  wire         codec_cmd_ready,
    output wire         codec_cmd_enc,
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

    // Controller Telemetry
    output wire [15:0]  stat_dbc_hits,
    output wire [15:0]  stat_lazy_comps,
    output wire [5:0]   stat_mshr_occ,
    output wire [2:0]   stat_vbq_occ,
    output wire         stat_icg_mshr_en,
    output wire         stat_icg_vbq_en,
    output wire         stat_icg_q4_en,

    // --- Real Repaired M=1024 + BootClamp U0 Silicon Lane Pins ---
    input  wire         lane_en_nn,
    input  wire         lane_en_sm,
    input  wire         lane_en_tans,

    // Live Dual-Speed Boot-BIST pins on real u0_gpu_w1_r0_c0_bootclamp
    input  wire         w1_rst_n,
    input  wire         w1_bist_cap_ref,
    input  wire         w1_bist_cmp,
    input  wire [191:0] w1_x_in,
    output wire [383:0] w1_y_out,
    output wire         w1_bist_fail_any,
    output wire [311:0] h0_y_out,
    output wire [311:0] h1_y_out,

    // Real %53 sram_copy_24kb_8t & rom_lean_4p75kb pins
    input  wire         cp_ce,
    input  wire         cp_we,
    input  wire [10:0]  cp_addr,
    input  wire [63:0]  cp_wdata,
    output wire [63:0]  cp_rdata,

    input  wire         rm_ce,
    input  wire [9:0]   rm_addr,
    output wire [47:0]  rm_rdata,

    // Real 4x blk_nibble_softmax_p11_m1024 pins (16x6b -> 16x10b freq & cdf)
    input  wire [95:0]  sm_lg0, sm_lg1, sm_lg2, sm_lg3,
    output wire [159:0] sm_f0,  sm_c0,  sm_f1,  sm_c1,
    output wire [159:0] sm_f2,  sm_c2,  sm_f3,  sm_c3,

    // Real 4x blk_tans4b_p8_m1024 pins (16b state [1024..65535], 0..2x 6b renorm)
    input  wire         tans_rst_n,
    input  wire         tans_mode_dec,
    input  wire [3:0]   tans_sid_hi,
    input  wire [3:0]   tans_sid_lo,
    input  wire [3:0]   tans_sym0, tans_sym1, tans_sym2, tans_sym3,
    input  wire [11:0]  tans_ib0,  tans_ib1,  tans_ib2,  tans_ib3,
    input  wire [159:0] tans_f0,   tans_c0,   tans_f1,   tans_c1,
    input  wire [159:0] tans_f2,   tans_c2,   tans_f3,   tans_c3,
    output wire [3:0]   tans_so0,  tans_so1,  tans_so2,  tans_so3,
    output wire [11:0]  tans_ob0,  tans_ob1,  tans_ob2,  tans_ob3,
    output wire [1:0]   tans_oc0,  tans_oc1,  tans_oc2,  tans_oc3,
    output wire [1:0]   tans_nc0,  tans_nc1,  tans_nc2,  tans_nc3,
    output wire [15:0]  tans_st0,  tans_st1,  tans_st2,  tans_st3
);

    // =========================================================================
    // 1. Locked pc_hbm3e_ctrl_rev2 (e8afff89) + ALL 5 %53 Compact-v2 8T Bank SRAMs
    // =========================================================================
    rev2_stage1_top u_ctrl_bank (
        .clk(clk), .rst_n(rst_n),
        .cfg_gpu_flat_mode(cfg_gpu_flat_mode),
        .cfg_dramcache_en(cfg_dramcache_en),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst),
        .cfg_slab_base_id(cfg_slab_base_id),
        .csr_we(1'b0), .csr_idx(3'd0), .csr_base(21'd0), .csr_mask(21'd0),
        .csr_mode(2'd1), .csr_tier_b(1'b1), .csr_valid(1'b0),
        .csr_chunk_we(csr_chunk_we), .csr_chunk_id(csr_chunk_id),
        .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin),
        .cfg_roofline_win(6'd48),
        .cfg_hbm_bw_inv_q8(8'd26),
        .cfg_bk_bw_inv_q8(10'd64),
        .cfg_psel_hyst(8'd0),
        .cfg_rf_db_shift(3'd0),
        .cfg_dwell_thresh(16'd0),
        .cfg_drain_walk_max(8'd4),
        .cfg_mbpf_age_thresh(17'd8191),
        .cfg_gpu_win(10'd384),
        .cfg_gpu_warmup_fills(7'd64),
        .host_inflight_rd_cnt(host_inflight_rd_cnt),
        .compact_2to1_req(1'b0), .compact_2to1_cls(4'd0),
        .compact_src_slab(14'd0), .compact_src_off(11'd0),
        .compact_dst_slab(14'd0), .compact_dst_off(11'd0),
        .compact_2to1_done(), .compact_interlock_active(),
        .avfs_vdd_trim(), .avfs_alert(),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_id(host_req_id), .host_req_wr(host_req_wr),
        .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts),
        .host_req_chunk_id(host_req_chunk_id), .host_req_subline(host_req_subline),
        .host_req_ext_tag(host_req_ext_tag), .host_req_is_zero(host_req_is_zero),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready),
        .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
        .host_rdata(host_rdata), .host_rdata_last(host_rdata_last), .host_rdata_id(host_rdata_id),
        .host_resp_valid(host_resp_valid), .host_resp_id(host_resp_id),
        .host_resp_wr(host_resp_wr), .host_resp_mode(host_resp_mode),
        .host_resp_passthrough(), .host_resp_tier_b(), .host_resp_mtc_hit(),
        .host_resp_bypass(), .host_resp_inplace(), .host_resp_bursts(host_resp_bursts),
        .host_resp_dc_hit(host_resp_dc_hit), .host_resp_hit_type(host_resp_hit_type),
        .host_resp_dbc_hit(host_resp_dbc_hit), .host_resp_bk_bypass(host_resp_bk_bypass),
        .host_resp_zero_hit(), .host_resp_lazy_comp(), .host_resp_incomp_evict(),
        .host_resp_cwf(), .host_resp_coalesced(),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_is_tag(hbm_cmd_is_tag),
        .hbm_cmd_id(hbm_cmd_id), .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_inline_tag_hit(hbm_inline_tag_hit), .hbm_inline_dirty(hbm_inline_dirty),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready),
        .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready),
        .hbm_rdata(hbm_rdata), .hbm_rdata_id(hbm_rdata_id),
        .bk_cmd_valid(bk_cmd_valid), .bk_cmd_ready(bk_cmd_ready),
        .bk_cmd_wr(bk_cmd_wr), .bk_cmd_bypass(), .bk_cmd_drain(), .bk_cmd_cwf(),
        .bk_cmd_id(bk_cmd_id), .bk_cmd_addr(bk_cmd_addr), .bk_cmd_bursts(bk_cmd_bursts),
        .bk_wdata_valid(bk_wdata_valid), .bk_wdata_ready(bk_wdata_ready),
        .bk_wdata(bk_wdata), .bk_wdata_last(bk_wdata_last),
        .bk_rdata_valid(bk_rdata_valid), .bk_rdata_ready(bk_rdata_ready),
        .bk_rdata(bk_rdata), .bk_rdata_id(bk_rdata_id), .bk_rdata_last(bk_rdata_last),
        .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(),
        .codec_lane_id(), .codec_stream_id(), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(), .compact_slab_id(),
        .stat_active_slab(), .stat_active_offset(), .stat_dead_bursts(),
        .stat_mtc_hits(), .stat_mtc_misses(), .stat_pt_ops(),
        .stat_psel_mode(), .stat_psel_k(), .stat_target_mode(),
        .stat_chunk_draining(), .stat_chunk_modes(),
        .stat_dbc_hits(stat_dbc_hits), .stat_dbc_misses(), .stat_tag_probes(),
        .stat_lazy_comps(stat_lazy_comps), .stat_incomp_byp(),
        .stat_compactions_done(), .stat_chunk_drains(),
        .stat_mshr_occ(stat_mshr_occ), .stat_vbq_occ(stat_vbq_occ),
        .stat_hum_hits(), .stat_coalesced_hits(), .stat_cwf_serves(),
        .stat_gpu_active_pt(), .stat_gpu_promotes(), .stat_gpu_demotes(),
        .stat_icg_mshr_en(stat_icg_mshr_en), .stat_icg_vbq_en(stat_icg_vbq_en), .stat_icg_q4_en(stat_icg_q4_en),
        .obs_mtc_ce(), .obs_dbc0_ce(), .obs_dbc1_ce(), .obs_mbpf_ce(), .obs_buf_ce()
    );

    // =========================================================================
    // 2. Glitch-Free Lane Clock Gates (ICG-gated when controller is idle/bypass)
    // =========================================================================
    wire clk_nn, clk_sm, clk_tans;
    dramcache_rev2_icg u_icg_nn   (.clk(clk), .en(lane_en_nn),   .gclk(clk_nn));
    dramcache_rev2_icg u_icg_sm   (.clk(clk), .en(lane_en_sm),   .gclk(clk_sm));
    dramcache_rev2_icg u_icg_tans (.clk(clk), .en(lane_en_tans), .gclk(clk_tans));

    // =========================================================================
    // 3. Real %53 Compact-v2 8T Copy SRAM + Calibrated 4.75KB Via-ROM
    // =========================================================================
    sram_copy_24kb_8t u_copy_sram (
        .clk(clk), .ce(cp_ce), .we(cp_we), .addr(cp_addr), .wdata(cp_wdata), .rdata(cp_rdata)
    );

    rom_lean_4p75kb u_lean_rom (
        .clk(clk), .ce(rm_ce), .addr(rm_addr), .rdata(rm_rdata)
    );
    initial begin
        $readmemh("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip/rom_lean_u0_d2.hex", u_lean_rom.rom);
    end

    // =========================================================================
    // 4. REAL POST-ROUTE REPAIRED M=1024 + BootClamp U0 Silicon Macros
    // =========================================================================
    // 4a. u0_gpu_w1_r0_c0_bootclamp (15,756 cells, 4 stages, live Dual-Speed BIST!)
    u0_gpu_w1_r0_c0_bootclamp u_w1 (
        .clk(clk_nn),
        .rst_n(w1_rst_n),
        .x_in(w1_x_in),
        .bist_cap_ref(w1_bist_cap_ref),
        .bist_cmp(w1_bist_cmp),
        .y_out(w1_y_out),
        .bist_fail_any(w1_bist_fail_any)
    );

    // 0-gate wire shift (w1_y >> 1) prevents signed-4b wrap on unsigned relu2={9,12}
    wire [383:0] en_x_in;
    genvar gi;
    generate
        for (gi = 0; gi < 96; gi = gi + 1) begin : gen_sh1
            assign en_x_in[gi*4 +: 4] = {1'b0, w1_y_out[gi*4+3 : gi*4+1]};
        end
    endgenerate

    // 4b. blk_exactnorm_96_p7_u60 (24,483 cells, 7 stages)
    wire [383:0] en_y_out;
    blk_exactnorm_96_p7_u60 u_exactnorm (
        .clk(clk_nn), .x_in(en_x_in), .y_out(en_y_out)
    );

    // Positive 3-bit unsigned [0..7] -> u0_gpu_head_{0,1}
    wire [287:0] head_x_in;
    generate
        for (gi = 0; gi < 96; gi = gi + 1) begin : gen_u3
            assign head_x_in[gi*3 +: 3] = en_y_out[gi*4+3] ? 3'd0 : en_y_out[gi*4 +: 3];
        end
    endgenerate

    // 4c. u0_gpu_head_0 & u0_gpu_head_1 (15,493 cells, 4 stages each)
    u0_gpu_head_0 u_head0 (.clk(clk_nn), .x_in(head_x_in), .y_out(h0_y_out));
    u0_gpu_head_1 u_head1 (.clk(clk_nn), .x_in(head_x_in), .y_out(h1_y_out));

    // 4d. 4x blk_nibble_softmax_p11_m1024 (78,532 cells, 11 stages, M=1024!)
    blk_nibble_softmax_p11_m1024 u_sm0 (.clk(clk_sm), .logits_in(sm_lg0), .freq_out(sm_f0), .cdf_out(sm_c0));
    blk_nibble_softmax_p11_m1024 u_sm1 (.clk(clk_sm), .logits_in(sm_lg1), .freq_out(sm_f1), .cdf_out(sm_c1));
    blk_nibble_softmax_p11_m1024 u_sm2 (.clk(clk_sm), .logits_in(sm_lg2), .freq_out(sm_f2), .cdf_out(sm_c2));
    blk_nibble_softmax_p11_m1024 u_sm3 (.clk(clk_sm), .logits_in(sm_lg3), .freq_out(sm_f3), .cdf_out(sm_c3));

    // 4e. 4x blk_tans4b_p8_m1024 (21,168 cells, 8 stages, M=1024 16b rANS!)
    blk_tans4b_p8_m1024 u_tans0 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_hi),
        .sym_in(tans_sym0), .in_bits(tans_ib0), .freq_in(tans_f0), .cdf_in(tans_c0),
        .sym_out(tans_so0), .out_bits(tans_ob0), .out_nchunks(tans_oc0), .need_nchunks(tans_nc0), .state_out(tans_st0)
    );
    blk_tans4b_p8_m1024 u_tans1 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_lo),
        .sym_in(tans_sym1), .in_bits(tans_ib1), .freq_in(tans_f1), .cdf_in(tans_c1),
        .sym_out(tans_so1), .out_bits(tans_ob1), .out_nchunks(tans_oc1), .need_nchunks(tans_nc1), .state_out(tans_st1)
    );
    blk_tans4b_p8_m1024 u_tans2 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_hi),
        .sym_in(tans_sym2), .in_bits(tans_ib2), .freq_in(tans_f2), .cdf_in(tans_c2),
        .sym_out(tans_so2), .out_bits(tans_ob2), .out_nchunks(tans_oc2), .need_nchunks(tans_nc2), .state_out(tans_st2)
    );
    blk_tans4b_p8_m1024 u_tans3 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_lo),
        .sym_in(tans_sym3), .in_bits(tans_ib3), .freq_in(tans_f3), .cdf_in(tans_c3),
        .sym_out(tans_so3), .out_bits(tans_ob3), .out_nchunks(tans_oc3), .need_nchunks(tans_nc3), .state_out(tans_st3)
    );

endmodule
