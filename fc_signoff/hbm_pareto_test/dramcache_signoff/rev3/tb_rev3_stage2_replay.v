`timescale 1ns/1ps
// =============================================================================
// tb_rev3_stage2_replay.v
//
// Zero-Black-Box Open-Loop Stage-2 $readmemh Replay Testbench for
// rev3_stage1_top (pc_hbm3e_ctrl_rev3 + Compact-v2 8T SRAMs ONLY, ZERO AVFS).
//
// Replays full-width 1344-bit rev3_stage2_v1 stimulus.hex starting at cycle 0
// (rst_n=0) and asserts 0-ctrl / 0-data / 0-X-prop mismatch against 1216-bit
// golden.hex (including codec_out_slot[2:0] & 4-pin Global Quorum!).
// Supports +STIM=<path> +GOLD=<path> +N_CYC=<int> +VCD_OUT=<path>.
// =============================================================================

module tb_rev3_stage2_replay;
    parameter integer MAX_CYC = 16384;

    reg clk = 1'b0;
    always #0.5 clk = ~clk;

    reg [1343:0] stim_mem [0:MAX_CYC-1];
    reg [1215:0] gold_mem [0:MAX_CYC-1];

    reg [1343:0] sv;
    reg [1215:0] gv;

    // Unpack ALL 1344 stimulus bits (words 0..41)
    wire [255:0] host_wdata           = sv[255:0];
    wire [255:0] hbm_rdata            = sv[511:256];
    wire [255:0] bk_rdata             = sv[767:512];
    wire [255:0] codec_out_data       = sv[1023:768];

    // s[32] -> sv[1055:1024]
    wire         rst_n                = sv[1024];
    wire         cfg_dramcache_en     = sv[1025];
    wire         cfg_passthrough_all  = sv[1026];
    wire         host_req_valid       = sv[1027];
    wire         host_req_wr          = sv[1028];
    wire         host_req_user_ovr    = sv[1029];
    wire [1:0]   host_req_user_mode   = sv[1031:1030];
    wire [7:0]   host_req_pt_bursts   = sv[1039:1032];
    wire [4:0]   host_req_chunk_id    = sv[1044:1040];
    wire [2:0]   host_req_subline     = sv[1047:1045];
    wire         host_wdata_valid     = sv[1048];
    wire         host_rdata_ready     = sv[1049];
    wire         hbm_cmd_ready        = sv[1050];
    wire         hbm_wdata_ready      = sv[1051];
    wire         hbm_rdata_valid      = sv[1052];
    wire         hbm_inline_tag_hit   = sv[1053];
    wire         hbm_inline_dirty     = sv[1054];
    wire         bk_cmd_ready         = sv[1055];

    // s[33] -> sv[1087:1056]
    wire         bk_wdata_ready       = sv[1056];
    wire         bk_rdata_valid       = sv[1057];
    wire         codec_cmd_ready      = sv[1058];
    wire         codec_in_ready       = sv[1059];
    wire         codec_out_valid      = sv[1060];
    wire         codec_done           = sv[1061];
    wire         codec_bypass_flag    = sv[1062];
    wire [7:0]   codec_out_bursts     = sv[1070:1063];
    wire         csr_chunk_we         = sv[1071];
    wire [4:0]   csr_chunk_id         = sv[1076:1072];
    wire [1:0]   csr_chunk_mode       = sv[1078:1077];
    wire         csr_chunk_pin        = sv[1079];
    wire [5:0]   host_inflight_rd_cnt = sv[1085:1080];
    wire         csr_we               = sv[1086];
    wire         csr_valid            = sv[1087];

    // s[34] -> sv[1119:1088] + s[40][30] -> sv[1310]
    wire [20:0]  host_req_blk_addr    = sv[1108:1088];
    wire [5:0]   cfg_roofline_win     = sv[1114:1109];
    wire [5:0]   host_req_id          = {sv[1310], sv[1119:1115]};

    // s[35] -> sv[1151:1120] + s[40][18:17] -> sv[1298:1297]
    wire [15:0]  host_req_ext_tag     = sv[1135:1120];
    wire [7:0]   cfg_hbm_bw_inv_q8    = sv[1143:1136];
    wire [9:0]   cfg_bk_bw_inv_q8     = {sv[1298:1297], sv[1151:1144]};

    // s[36] -> sv[1183:1152]
    wire [15:0]  cfg_dwell_thresh     = sv[1167:1152];
    wire [7:0]   cfg_drain_walk_max   = sv[1175:1168];
    wire [2:0]   csr_idx              = sv[1178:1176];
    wire [1:0]   csr_mode             = sv[1180:1179];
    wire         csr_tier_b           = sv[1181];
    wire         compact_2to1_req     = sv[1182];
    wire         cfg_gpu_flat_mode    = sv[1183];

    // s[37] -> sv[1215:1184]
    wire [24:0]  cfg_btt_base_burst   = sv[1208:1184];
    wire [3:0]   compact_2to1_cls     = sv[1212:1209];
    wire         host_req_is_zero     = sv[1213];
    wire         bk_rdata_last        = sv[1214];

    // s[38] -> sv[1247:1216]
    wire [13:0]  cfg_slab_base_id     = sv[1229:1216];
    wire [16:0]  cfg_mbpf_age_thresh  = sv[1246:1230];

    // s[39] -> sv[1279:1248] + s[40][31], s[41][0]
    wire [20:0]  csr_base             = sv[1268:1248];
    wire [5:0]   hbm_rdata_id         = {sv[1311], sv[1273:1269]};
    wire [4:0]   bk_rdata_id          = {sv[1312], sv[1277:1274]};

    // s[40] -> sv[1311:1280]
    wire [9:0]   cfg_gpu_win          = sv[1289:1280];
    wire [6:0]   cfg_gpu_warmup_fills = sv[1296:1290];
    wire [7:0]   cfg_psel_hyst        = sv[1306:1299];
    wire [2:0]   cfg_rf_db_shift      = sv[1309:1307];

    // s[41] -> sv[1343:1312] (Rev-3 codec_out_slot + 4-pin Global Quorum!)
    wire [2:0]   codec_out_slot       = sv[1315:1313];
    wire         cfg_quorum_ovr       = sv[1316];
    wire [1:0]   cfg_quorum_mode      = sv[1318:1317];
    wire         cfg_is_leader_pc     = sv[1319];

    // DUT outputs
    wire [1:0]   stat_local_vote;
    wire         compact_2to1_done, compact_interlock_active;
    wire         host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last;
    wire [255:0] host_rdata;
    wire [5:0]   host_rdata_id;
    wire         host_resp_valid, host_resp_wr, host_resp_passthrough;
    wire [5:0]   host_resp_id;
    wire [1:0]   host_resp_mode;
    wire         host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0]   host_resp_bursts;
    wire         host_resp_dc_hit, host_resp_dbc_hit, host_resp_bk_bypass;
    wire [2:0]   host_resp_hit_type;
    wire         host_resp_zero_hit, host_resp_lazy_comp, host_resp_incomp_evict;
    wire         host_resp_cwf, host_resp_coalesced;
    wire         hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_is_tag;
    wire [5:0]   hbm_cmd_id;
    wire [24:0]  hbm_cmd_addr;
    wire [7:0]   hbm_cmd_bursts;
    wire         hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready;
    wire [255:0] hbm_wdata;
    wire         bk_cmd_valid, bk_cmd_wr, bk_cmd_bypass, bk_cmd_drain, bk_cmd_cwf;
    wire [4:0]   bk_cmd_id;
    wire [31:0]  bk_cmd_addr;
    wire [4:0]   bk_cmd_bursts;
    wire         bk_wdata_valid, bk_wdata_last, bk_rdata_ready;
    wire [255:0] bk_wdata;
    wire         codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k;
    wire [2:0]   codec_lane_id;
    wire [3:0]   codec_stream_id;
    wire [7:0]   codec_in_bursts;
    wire         codec_in_valid, codec_out_ready;
    wire [255:0] codec_in_data;
    wire         compact_req;
    wire [13:0]  compact_slab_id, stat_active_slab;
    wire [10:0]  stat_active_offset;
    wire [15:0]  stat_dead_bursts, stat_mtc_hits, stat_mtc_misses, stat_pt_ops;
    wire [8:0]   stat_psel_mode;
    wire [9:0]   stat_psel_k;
    wire [1:0]   stat_target_mode;
    wire [17:0]  stat_chunk_draining;
    wire [35:0]  stat_chunk_modes;
    wire [15:0]  stat_dbc_hits, stat_dbc_misses, stat_tag_probes;
    wire [15:0]  stat_lazy_comps, stat_incomp_byp, stat_compactions_done, stat_chunk_drains;
    wire [5:0]   stat_mshr_occ;
    wire [2:0]   stat_vbq_occ;
    wire [15:0]  stat_hum_hits, stat_coalesced_hits, stat_cwf_serves;
    wire         stat_gpu_active_pt;
    wire [7:0]   stat_gpu_promotes, stat_gpu_demotes;
    wire         stat_icg_mshr_en, stat_icg_vbq_en, stat_icg_q4_en;
    wire         obs_mtc_ce, obs_dbc0_ce, obs_dbc1_ce, obs_mbpf_ce, obs_buf_ce;

    rev3_stage1_top dut (
        .clk(clk), .rst_n(rst_n),
        .cfg_gpu_flat_mode(cfg_gpu_flat_mode),
        .cfg_dramcache_en(cfg_dramcache_en),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst),
        .cfg_slab_base_id(cfg_slab_base_id),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(21'd0),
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
        .cfg_quorum_ovr(cfg_quorum_ovr), .cfg_quorum_mode(cfg_quorum_mode),
        .cfg_is_leader_pc(cfg_is_leader_pc), .stat_local_vote(stat_local_vote),
        .compact_2to1_req(compact_2to1_req), .compact_2to1_cls(compact_2to1_cls),
        .compact_src_slab(14'd0), .compact_src_off(11'd0),
        .compact_dst_slab(14'd0), .compact_dst_off(11'd0),
        .compact_2to1_done(compact_2to1_done), .compact_interlock_active(compact_interlock_active),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready),
        .host_req_id(host_req_id), .host_req_wr(host_req_wr),
        .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts), .host_req_chunk_id(host_req_chunk_id),
        .host_req_subline(host_req_subline), .host_req_ext_tag(host_req_ext_tag),
        .host_req_is_zero(host_req_is_zero),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready),
        .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready),
        .host_rdata(host_rdata), .host_rdata_last(host_rdata_last), .host_rdata_id(host_rdata_id),
        .host_resp_valid(host_resp_valid), .host_resp_id(host_resp_id),
        .host_resp_wr(host_resp_wr), .host_resp_mode(host_resp_mode),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .host_resp_dc_hit(host_resp_dc_hit), .host_resp_hit_type(host_resp_hit_type),
        .host_resp_dbc_hit(host_resp_dbc_hit), .host_resp_bk_bypass(host_resp_bk_bypass),
        .host_resp_zero_hit(host_resp_zero_hit), .host_resp_lazy_comp(host_resp_lazy_comp),
        .host_resp_incomp_evict(host_resp_incomp_evict),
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
        .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid),
        .codec_cmd_ready(codec_cmd_ready), .codec_cmd_enc(codec_cmd_enc),
        .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id),
        .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready),
        .codec_in_data(codec_in_data), .codec_out_valid(codec_out_valid),
        .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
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
        .stat_icg_mshr_en(stat_icg_mshr_en), .stat_icg_vbq_en(stat_icg_vbq_en),
        .stat_icg_q4_en(stat_icg_q4_en),
        .obs_mtc_ce(obs_mtc_ce), .obs_dbc0_ce(obs_dbc0_ce), .obs_dbc1_ce(obs_dbc1_ce),
        .obs_mbpf_ce(obs_mbpf_ce), .obs_buf_ce(obs_buf_ce)
    );

    // Pack live DUT control outputs into exact 192-bit golden format (g[37]..g[32])
    wire [191:0] dut_ctrl = {
        // g[37] (32b): bits [24:23] = stat_local_vote
        7'd0, stat_local_vote, stat_mshr_occ[5], bk_cmd_id[4], hbm_cmd_id[5], host_rdata_id[5], host_resp_id[5],
        stat_gpu_demotes, stat_gpu_promotes, stat_icg_q4_en, stat_icg_vbq_en,
        // g[36] (32b)
        stat_icg_mshr_en, obs_mbpf_ce, stat_gpu_active_pt, stat_vbq_occ, stat_mshr_occ[4:0],
        bk_cmd_cwf, bk_cmd_id[3:0], hbm_cmd_id[4:0], host_resp_coalesced, host_rdata_id[4:0], host_resp_id[4:0],
        // g[35] (32b)
        obs_buf_ce, obs_dbc1_ce, obs_dbc0_ce, obs_mtc_ce, stat_chunk_draining, stat_psel_k,
        // g[34] (32b)
        stat_target_mode, stat_psel_mode, host_resp_bursts, bk_cmd_bursts, hbm_cmd_bursts,
        // g[33] (32b): bit 31 = 1'b0 (ZERO AVFS in Rev-3!)
        1'b0, bk_rdata_ready, bk_wdata_valid, bk_cmd_drain, bk_cmd_bypass,
        bk_cmd_wr, bk_cmd_valid, hbm_cmd_addr,
        // g[32] (32b)
        hbm_rdata_ready, hbm_wdata_valid, hbm_cmd_is_tag, hbm_cmd_wr, hbm_cmd_valid,
        codec_out_ready, codec_in_valid, codec_cmd_enc, codec_cmd_valid, codec_clk_en,
        host_resp_incomp_evict, host_resp_lazy_comp, host_resp_zero_hit, host_resp_bk_bypass,
        host_resp_dbc_hit, host_resp_hit_type, host_resp_dc_hit,
        host_resp_inplace, host_resp_bypass, host_resp_mtc_hit, host_resp_passthrough,
        host_resp_cwf, host_resp_mode, host_resp_wr, host_resp_valid,
        host_rdata_last, host_rdata_valid, host_wdata_ready, host_req_ready
    };

    reg [4095:0] stim_path, gold_path, vcd_path;
    integer n_cyc = 0, cyc = 0;
    integer ctrl_mism = 0, data_mism = 0, x_mism = 0;
    reg seen_rst_deassert = 0;

    initial begin
        if (!$value$plusargs("STIM=%s", stim_path)) stim_path = "smoke_rev3_stage2_stimulus.hex";
        if (!$value$plusargs("GOLD=%s", gold_path)) gold_path = "smoke_rev3_stage2_golden.hex";
        if (!$value$plusargs("N_CYC=%d", n_cyc)) n_cyc = 500;
        if ($value$plusargs("VCD_OUT=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(0, dut);
        end
        $readmemh(stim_path, stim_mem);
        $readmemh(gold_path, gold_mem);

        sv = stim_mem[0];
        gv = gold_mem[0];

        for (cyc = 0; cyc < n_cyc; cyc = cyc + 1) begin
            sv = stim_mem[cyc];
            gv = gold_mem[cyc];
            #0.4;
            if (rst_n === 1'b1) begin
                seen_rst_deassert = 1'b1;
                if (^dut_ctrl === 1'bx) begin
                    x_mism = x_mism + 1;
                    if (x_mism <= 5) $display("[X-MISM] cyc=%0d dut_ctrl=%h", cyc, dut_ctrl);
                end else if (dut_ctrl !== gv[1215:1024]) begin
                    ctrl_mism = ctrl_mism + 1;
                    if (ctrl_mism <= 8) $display("[CTRL-MISM] cyc=%0d got=%h exp=%h", cyc, dut_ctrl, gv[1215:1024]);
                end
                if (host_rdata_valid && (host_rdata !== gv[255:0])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[HOST-RDATA-MISM] cyc=%0d got=%h exp=%h", cyc, host_rdata, gv[255:0]);
                end
                if (hbm_wdata_valid && (hbm_wdata !== gv[511:256])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[HBM-WDATA-MISM] cyc=%0d got=%h exp=%h", cyc, hbm_wdata, gv[511:256]);
                end
                if (bk_wdata_valid && (bk_wdata !== gv[767:512])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[BK-WDATA-MISM] cyc=%0d got=%h exp=%h", cyc, bk_wdata, gv[767:512]);
                end
                if (codec_in_valid && (codec_in_data !== gv[1023:768])) begin
                    data_mism = data_mism + 1;
                    if (data_mism <= 5) $display("[CODEC-IN-MISM] cyc=%0d got=%h exp=%h", cyc, codec_in_data, gv[1023:768]);
                end
            end
            @(posedge clk);
            @(negedge clk);
        end

        $display("REV3_STAGE2_REPLAY cyc=%0d ctrl_mism=%0d data_mism=%0d x_mism=%0d",
                 n_cyc, ctrl_mism, data_mism, x_mism);
        if (seen_rst_deassert && ctrl_mism == 0 && data_mism == 0 && x_mism == 0)
            $display("REV3_STAGE2_REPLAY_PASS");
        else
            $display("REV3_STAGE2_REPLAY_FAIL");
        $finish;
    end
endmodule
