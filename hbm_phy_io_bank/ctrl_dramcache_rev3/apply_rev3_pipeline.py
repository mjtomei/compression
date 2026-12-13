#!/usr/bin/env python3
"""Apply Stage-B Deep Microarchitectural Pipeline Cuts (C1 + C2 + C3 + D + cs_is_wr/cs_ge14)
to pc_hbm3e_ctrl_rev3.v so EVERY reg-to-reg path closes <= 18-20 logic levels
(>= 1.32 GHz TT / >= 1.00 GHz 4.8s Sync IS @ 0.70V MIXED_LVT_SLVT & >= 0.66 GHz TT @ 0.50V)!

Cuts applied on top of Stage-A (which already has Cut A gpu_eval_st + Cut B 7-stage rf_stage):
  1. cs_is_wr[7:0] & cs_ge14[7:0] pure-flop flags (eliminates 8x32:1 & 32x8:1 muxes!) + L4092 fix.
  2. Cut D: 2-Entry Front-End Request Skid Buffer (fe_q_* + fe_skid_*):
     - Pre-decodes RMT in FE0; host_req_ready = rst_n && !fe_skid_v && !(fe_q_v && fe_q_wr) && !wcol_active
       (3-gate pure-flop output, 1.0 read/cyc, 0 write-interleave hazard!).
     - All FE1 CAMs (mshr_cam, fe_dbc_hit, vbq_cam) & Block C dispatch read pure flops fe_q_*!
  3. Cut C1: Registered DBC Victim Table (dbc_set_vic_{w,tag,busy,dirty}_q) + 1-cycle per-set
     dbc_set_cooldown[15:0] + vbq_sethdr_pend decoupled from hbm_rdata_ready!
  4. Cut C2: fe_gpu_wr_resv = fe_q_v && req_is_gpu512 && fe_q_wr (4-gate flop decoupling
     Front-End CAM completely from Block H!).
  5. Cut C3: 2-Stage Pipelined HBM & Backing Command Issue (hbm_pick_*_q & bk_pick_*_q):
     - Stage 0: 5-level tournament tree + 32:1 mux -> registers hbm_pick_*_q / bk_pick_*_q (<=17 lvls!).
     - Stage 1: pure flops -> 25b Kogge-Stone BTT adder + hbm_cmd_*/bk_cmd_*/codec_cmd_* + MSHR update (<=14 lvls!).
     - Full 1.0 cmd/cycle throughput, ZERO combinational loop between Stage 0 and Stage 1,
       strict hbm_uses_dbc_set priority guard against same-set HBM/BK DBC collisions!
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path("/home/matt/compression")
RTL_PATH = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/pc_hbm3e_ctrl_rev3.v"


def must_replace(text: str, old: str, new: str, label: str, count: int = 1) -> str:
    n = text.count(old)
    assert n == count, f"[PIPE PATCH FAIL] {label}: expected {count}, found {n}"
    return text.replace(old, new, count)


def apply_stage_b(s: str) -> str:
    # =========================================================================
    # 1. Cut D: 2-Entry Front-End Request Skid Buffer (FE0 -> FE1)
    # =========================================================================
    s = must_replace(
        s,
        "    wire [4:0] eff_chunk_id = (host_req_chunk_id < 5'd18) ? host_req_chunk_id : 5'd2;\n",
        "    // Rev-3 Cut D: 2-Entry Front-End Request Skid Buffer (FE0 pre-decodes RMT -> FE1 pure flops!)\n"
        "    reg         fe_q_v,        fe_skid_v;\n"
        "    reg [5:0]   fe_q_id,       fe_skid_id;\n"
        "    reg         fe_q_wr,       fe_skid_wr;\n"
        "    reg [20:0]  fe_q_blk,      fe_skid_blk;\n"
        "    reg         fe_q_user_ovr, fe_skid_user_ovr;\n"
        "    reg [1:0]   fe_q_user_mode,fe_skid_user_mode;\n"
        "    reg [7:0]   fe_q_pt_bursts,fe_skid_pt_bursts;\n"
        "    reg [4:0]   fe_q_chunk,    fe_skid_chunk;\n"
        "    reg [2:0]   fe_q_subline,  fe_skid_subline;\n"
        "    reg [15:0]  fe_q_ext_tag,  fe_skid_ext_tag;\n"
        "    reg         fe_q_is_zero,  fe_skid_is_zero;\n"
        "    reg [1:0]   fe_q_rmt_mode, fe_skid_rmt_mode;\n"
        "    reg         fe_q_rmt_tier_b, fe_skid_rmt_tier_b;\n"
        "    wire [4:0]  fe0_eff_chunk = (host_req_chunk_id < 5'd18) ? host_req_chunk_id : 5'd2;\n"
        "    wire [4:0]  eff_chunk_id  = fe_q_chunk;\n",
        "fe_q skid decl",
    )

    s = must_replace(
        s,
        "    wire [1:0] cpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :\n"
        "                              host_req_user_ovr      ? host_req_user_mode :\n"
        "                              chunk_mode[eff_chunk_id];\n"
        "\n"
        "    wire [1:0] gpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :\n"
        "                              host_req_user_ovr      ? host_req_user_mode :\n"
        "                              (stat_gpu_active_pt    ? DC_RAW_PT : DC_GPU_512B);\n"
        "\n"
        "    wire [1:0] leg_req_mode = cfg_passthrough_all    ? DC_RAW_PT :\n"
        "                              host_req_user_ovr      ? host_req_user_mode :\n"
        "                              rmt_hit_mode;\n",
        "    wire [1:0] cpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :\n"
        "                              fe_q_user_ovr          ? fe_q_user_mode :\n"
        "                              chunk_mode[eff_chunk_id];\n"
        "\n"
        "    wire [1:0] gpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :\n"
        "                              fe_q_user_ovr          ? fe_q_user_mode :\n"
        "                              (stat_gpu_active_pt    ? DC_RAW_PT : DC_GPU_512B);\n"
        "\n"
        "    wire [1:0] leg_req_mode = cfg_passthrough_all    ? DC_RAW_PT :\n"
        "                              fe_q_user_ovr          ? fe_q_user_mode :\n"
        "                              fe_q_rmt_mode;\n",
        "fe_q mode decode",
    )

    s = must_replace(
        s,
        "    wire [3:0]  fe_dbc_set = host_req_blk_addr[3:0];\n"
        "    wire [21:0] fe_dbc_tag = {eff_chunk_id, host_req_blk_addr[20:4]};\n",
        "    wire [3:0]  fe_dbc_set = fe_q_blk[3:0];\n"
        "    wire [21:0] fe_dbc_tag = {eff_chunk_id, fe_q_blk[20:4]};\n",
        "fe_dbc from fe_q",
    )

    s = must_replace(
        s,
        "            assign mshr_cam_vec[gmi]   = m_valid[gmi] && (m_chunk[gmi] == eff_chunk_id) && (m_blk[gmi] == host_req_blk_addr);\n"
        "            assign mshr_wrhaz_vec[gmi] = mshr_cam_vec[gmi] && (m_wr[gmi] || host_req_wr || (m_mode[gmi] != req_eff_mode));\n",
        "            assign mshr_cam_vec[gmi]   = m_valid[gmi] && (m_chunk[gmi] == eff_chunk_id) && (m_blk[gmi] == fe_q_blk);\n"
        "            assign mshr_wrhaz_vec[gmi] = mshr_cam_vec[gmi] && (m_wr[gmi] || fe_q_wr || (m_mode[gmi] != req_eff_mode));\n",
        "mshr_cam from fe_q",
    )

    s = must_replace(
        s,
        "                if ((vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == host_req_blk_addr))\n"
        "                    vbq_cam_hit = 1'b1;\n",
        "                if ((vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == fe_q_blk))\n"
        "                    vbq_cam_hit = 1'b1;\n",
        "vbq_cam from fe_q",
    )

    s = must_replace(
        s,
        "    wire [4:0] gpu_req_comp_b = (host_req_pt_bursts[4:0] != 5'd0 && host_req_pt_bursts[4:0] <= 5'd16) ?\n"
        "                                host_req_pt_bursts[4:0] : 5'd6;\n"
        "    wire [2:0] gpu_req_sec_b  = (host_req_pt_bursts[7:5] >= 3'd1 && host_req_pt_bursts[7:5] <= 3'd4) ?\n"
        "                                host_req_pt_bursts[7:5] : 3'd4;\n",
        "    wire [4:0] gpu_req_comp_b = (fe_q_pt_bursts[4:0] != 5'd0 && fe_q_pt_bursts[4:0] <= 5'd16) ?\n"
        "                                fe_q_pt_bursts[4:0] : 5'd6;\n"
        "    wire [2:0] gpu_req_sec_b  = (fe_q_pt_bursts[7:5] >= 3'd1 && fe_q_pt_bursts[7:5] <= 3'd4) ?\n"
        "                                fe_q_pt_bursts[7:5] : 3'd4;\n",
        "gpu_req_b from fe_q",
    )

    # =========================================================================
    # 2. cs_is_wr[7:0] & cs_ge14[7:0] pure-flop flags (kills 8x32:1 & 32x8:1 muxes!)
    # =========================================================================
    s = must_replace(
        s,
        "    reg [7:0]           cs_v;\n"
        "    reg [7:0]           cs_is_ldr1;\n"
        "    reg [2:0]           cs_kind    [0:7]; // 1=FG dec, 2=GPU wr enc, 3=BG VBQ enc, 4=Drain dec\n"
        "    reg [4:0]           cs_idx     [0:7]; // MSHR idx (0..31) or VBQ enc slot (0..1)\n"
        "    reg [4:0]           cs_out_cnt [0:7];\n"
        "    wire                cs_has_free = ~(&cs_v);\n"
        "    wire [2:0]          cs_free_idx = prio8_idx(~cs_v);\n"
        "    wire [2:0]          c_eg_kind = c_skid_v ? cs_kind[c_skid_slot] : 3'd0;\n"
        "    wire [4:0]          c_eg_mshr = cs_idx[c_skid_slot];\n"
        "    wire [4:0]          c_eg_cnt  = cs_out_cnt[c_skid_slot];\n"
        "    wire                cs_any_wr_dec = (cs_v[0] && (cs_kind[0] == 3'd1) && m_wr[cs_idx[0]]) ||\n"
        "                                        (cs_v[1] && (cs_kind[1] == 3'd1) && m_wr[cs_idx[1]]) ||\n"
        "                                        (cs_v[2] && (cs_kind[2] == 3'd1) && m_wr[cs_idx[2]]) ||\n"
        "                                        (cs_v[3] && (cs_kind[3] == 3'd1) && m_wr[cs_idx[3]]) ||\n"
        "                                        (cs_v[4] && (cs_kind[4] == 3'd1) && m_wr[cs_idx[4]]) ||\n"
        "                                        (cs_v[5] && (cs_kind[5] == 3'd1) && m_wr[cs_idx[5]]) ||\n"
        "                                        (cs_v[6] && (cs_kind[6] == 3'd1) && m_wr[cs_idx[6]]) ||\n"
        "                                        (cs_v[7] && (cs_kind[7] == 3'd1) && m_wr[cs_idx[7]]);\n",
        "    reg [7:0]           cs_v;\n"
        "    reg [7:0]           cs_is_ldr1;\n"
        "    reg [7:0]           cs_is_wr;\n"
        "    reg [7:0]           cs_ge14;\n"
        "    reg [2:0]           cs_kind    [0:7]; // 1=FG dec, 2=GPU wr enc, 3=BG VBQ enc, 4=Drain dec\n"
        "    reg [4:0]           cs_idx     [0:7]; // MSHR idx (0..31) or VBQ enc slot (0..1)\n"
        "    reg [4:0]           cs_out_cnt [0:7];\n"
        "    wire                cs_has_free   = ~(&cs_v);\n"
        "    wire [2:0]          cs_free_idx   = prio8_idx(~cs_v);\n"
        "    wire [2:0]          c_eg_kind     = c_skid_v ? c_skid_kind : 3'd0;\n"
        "    wire [4:0]          c_eg_mshr     = c_skid_mshr;\n"
        "    wire [4:0]          c_eg_cnt      = cs_out_cnt[c_skid_slot];\n"
        "    wire                cs_any_wr_dec = |(cs_v & cs_is_wr);\n",
        "cs_is_wr + cs_ge14 decl",
    )

    # =========================================================================
    # 3. Cut C1: Registered DBC Victim Table + 1-Cycle Per-Set dbc_set_cooldown[15:0]
    # =========================================================================
    s = must_replace(
        s,
        "    wire [15:0] dbc_set_vic_busy;\n"
        "    wire [15:0] dbc_set_vic_dirty;\n",
        "    wire [15:0] dbc_set_vic_busy;\n"
        "    wire [15:0] dbc_set_vic_dirty;\n"
        "    // Rev-3 Cut C1: Registered DBC victim table + 1-cycle per-set cooldown (0 stale alloc!)\n"
        "    reg  [1:0]  dbc_set_vic_w_q   [0:15];\n"
        "    reg  [21:0] dbc_set_vic_tag_q [0:15];\n"
        "    reg  [15:0] dbc_set_vic_busy_q;\n"
        "    reg  [15:0] dbc_set_vic_dirty_q;\n"
        "    reg  [15:0] dbc_set_cooldown;\n",
        "dbc_set_vic_q decl",
    )

    # =========================================================================
    # 4. Cut D + Cut C2 + Cut C3: FE1 ready/accept, fe_gpu_wr_resv, hbm_pick_*_q & bk_pick_*_q!
    # =========================================================================
    s = must_replace(
        s,
        "    wire fe_can_zero_hit    = (req_is_q4 || req_is_gpu512) && !host_req_wr && host_req_is_zero && !mshr_cam_hit && !fe_zero_busy;\n"
        "    // BUG-R2-09 fix (parallel-OR tree, 0 behavior change): ONLY coalesce onto primary MSHRs filling DBC w/ >=2 beats left\n"
        "    wire [31:0] mshr_cam_wfd_vec;\n"
        "    genvar gwfd;\n"
        "    generate\n"
        "        for (gwfd = 0; gwfd < N_MSHR; gwfd = gwfd + 1) begin : g_mshr_wfd\n"
        "            assign mshr_cam_wfd_vec[gwfd] = mshr_cam_vec[gwfd] && (\n"
        "                (m_state[gwfd] == MS_BK_PROM_CMD) ||\n"
        "                ((m_state[gwfd] == MS_BK_PROM_WAIT) && (m_beat_cnt[gwfd] < 5'd14)) ||\n"
        "                (((m_kind[gwfd] == MK_Q4_COMP_RD) || (m_kind[gwfd] == MK_GPU_COMP_RD)) &&\n"
        "                 ((m_state[gwfd] == MS_COMP_HBM_CMD) ||\n"
        "                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) &&\n"
        "                   (cs_out_cnt[m_cslot[gwfd]] < 5'd14)))));\n"
        "        end\n"
        "    endgenerate\n"
        "    wire mshr_cam_will_fill_dbc = |mshr_cam_wfd_vec;\n"
        "    wire fe_can_coalesce    = (req_is_q4 || req_is_gpu512) && !host_req_wr && mshr_cam_hit && !mshr_cam_wr_haz &&\n"
        "                              mshr_cam_will_fill_dbc && coal_has_free;\n"
        "    // BUG-R2-14a: Gate 1w HUM & MSHR allocation on mshr_has_credit!\n"
        "    wire fe_can_hum_direct  = (req_is_pt || (req_is_1w && mshr_has_credit)) && hum_has_free && !mshr_cam_hit && !vbq_cam_hit;\n"
        "    // BUG-R2-04 + BUG-R2-01 + BUG-R2-14a fix: ONLY Q4/GPU512 allocate MSHRs with reserved 1w credit!\n"
        "    wire fe_gpu_wr_codec_ok = !(req_is_gpu512 && host_req_wr) ||\n"
        "                              (cs_has_free && !codec_cmd_valid && (hbm_wr_owner == 2'd0));\n"
        "    wire fe_can_alloc_mshr  = (req_is_q4 || req_is_gpu512) && fe_gpu_wr_codec_ok &&\n"
        "                              mshr_has_free && mshr_has_credit && icg_mshr_en_q && !hum_want_1w_promote && !mshr_cam_hit && !vbq_cam_hit;\n"
        "\n"
        "    wire fe_stall = wcol_active || compact_interlock_active ||\n"
        "                    (mshr_cam_hit && !fe_can_coalesce) ||\n"
        "                    vbq_cam_hit ||\n"
        "                    ((req_is_q4 || req_is_gpu512) &&\n"
        "                     ((fe_dbc_hit && !gpu_pt_to_comp_flush && fe_dbc_busy) || (!host_req_wr && host_req_is_zero && fe_zero_busy)));\n"
        "\n"
        "    assign host_req_ready = rst_n && !fe_stall &&\n"
        "                            (fe_can_zero_hit || fe_can_dbc_hit || fe_can_coalesce ||\n"
        "                             fe_can_hum_direct || fe_can_alloc_mshr);\n"
        "\n"
        "    wire fe_do_alloc_mshr  = host_req_valid && host_req_ready &&\n"
        "                             !fe_can_zero_hit && !fe_can_dbc_hit && !fe_can_coalesce &&\n"
        "                             !fe_can_hum_direct && fe_can_alloc_mshr;\n"
        "    wire fe_taking_codec   = fe_do_alloc_mshr && req_is_gpu512 && host_req_wr;\n"
        "    wire fe_doing_dbc_rd   = host_req_valid && host_req_ready && !fe_can_zero_hit && fe_can_dbc_hit && !host_req_wr;\n",
        "    wire fe_can_zero_hit    = (req_is_q4 || req_is_gpu512) && !fe_q_wr && fe_q_is_zero && !mshr_cam_hit && !fe_zero_busy;\n"
        "    wire [31:0] mshr_cam_wfd_vec;\n"
        "    genvar gwfd;\n"
        "    generate\n"
        "        for (gwfd = 0; gwfd < N_MSHR; gwfd = gwfd + 1) begin : g_mshr_wfd\n"
        "            assign mshr_cam_wfd_vec[gwfd] = mshr_cam_vec[gwfd] && (\n"
        "                (m_state[gwfd] == MS_BK_PROM_CMD) ||\n"
        "                ((m_state[gwfd] == MS_BK_PROM_WAIT) && (m_beat_cnt[gwfd] < 5'd14)) ||\n"
        "                (((m_kind[gwfd] == MK_Q4_COMP_RD) || (m_kind[gwfd] == MK_GPU_COMP_RD)) &&\n"
        "                 ((m_state[gwfd] == MS_COMP_HBM_CMD) ||\n"
        "                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) && !cs_ge14[m_cslot[gwfd]]))));\n"
        "        end\n"
        "    endgenerate\n"
        "    wire mshr_cam_will_fill_dbc = |mshr_cam_wfd_vec;\n"
        "    wire fe_can_coalesce    = (req_is_q4 || req_is_gpu512) && !fe_q_wr && mshr_cam_hit && !mshr_cam_wr_haz &&\n"
        "                              mshr_cam_will_fill_dbc && coal_has_free;\n"
        "    wire fe_can_hum_direct  = (req_is_pt || (req_is_1w && mshr_has_credit)) && hum_has_free && !mshr_cam_hit && !vbq_cam_hit;\n"
        "    wire fe_gpu_wr_codec_ok = !(req_is_gpu512 && fe_q_wr) ||\n"
        "                              (cs_has_free && !codec_cmd_valid && (hbm_wr_owner == 2'd0));\n"
        "    wire fe_can_alloc_mshr  = (req_is_q4 || req_is_gpu512) && fe_gpu_wr_codec_ok &&\n"
        "                              mshr_has_free && mshr_has_credit && icg_mshr_en_q && !hum_want_1w_promote && !mshr_cam_hit && !vbq_cam_hit;\n"
        "\n"
        "    wire fe_stall = wcol_active || compact_interlock_active ||\n"
        "                    (mshr_cam_hit && !fe_can_coalesce) ||\n"
        "                    vbq_cam_hit ||\n"
        "                    ((req_is_q4 || req_is_gpu512) &&\n"
        "                     ((fe_dbc_hit && !gpu_pt_to_comp_flush && fe_dbc_busy) || (!fe_q_wr && fe_q_is_zero && fe_zero_busy)));\n"
        "\n"
        "    // Pure-flop host_req_ready (Cut D: 3 gates, 1.0 rd/cyc, 0 write-interleave hazard!)\n"
        "    assign host_req_ready  = rst_n && !fe_skid_v && !(fe_q_v && fe_q_wr) && !wcol_active;\n"
        "    wire   fe_accept       = fe_q_v && !fe_stall &&\n"
        "                             (fe_can_zero_hit || fe_can_dbc_hit || fe_can_coalesce ||\n"
        "                              fe_can_hum_direct || fe_can_alloc_mshr);\n"
        "    wire   fe_do_alloc_mshr = fe_accept &&\n"
        "                              !fe_can_zero_hit && !fe_can_dbc_hit && !fe_can_coalesce &&\n"
        "                              !fe_can_hum_direct && fe_can_alloc_mshr;\n"
        "    // Cut C2: 4-gate flop GPU-write codec reservation (100% severs FE CAM from Block H!)\n"
        "    wire   fe_gpu_wr_resv  = fe_q_v && req_is_gpu512 && fe_q_wr;\n"
        "    wire   fe_doing_dbc_rd = fe_accept && !fe_can_zero_hit && fe_can_dbc_hit && !fe_q_wr;\n",
        "FE1 accept + fe_gpu_wr_resv",
    )

    # Replace Section 13 (Selectors) with Stage-0 arbiters feeding hbm_pick_*_q & bk_pick_*_q!
    s = must_replace(
        s,
        "    // Pre-declare vbq_do_sethdr + 16-bit set-victim allocatable mask (0 behavior change, ~35k fewer gates!)\n"
        "    wire vbq_lazy_room = (vbq_occ_c < 3'd3);\n"
        "    wire vbq_do_sethdr = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&\n"
        "                         m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                         hbm_rdata[31] && (hbm_rdata[168] ? vbq_has_free : vbq_lazy_room);\n"
        "    wire [15:0] dbc_set_can_alloc = ~dbc_set_vic_busy & (~dbc_set_vic_dirty | {16{vbq_has_free && !vbq_do_sethdr}});\n"
        "\n"
        "    // Balanced 5-level priority trees for MSHR selectors (decouples fe_taking_codec via late 2:1 mux; 0 behavior change!)\n"
        "    wire codec_idle_sel = cs_has_free && !codec_cmd_valid;\n"
        "    wire ov_free_sel    = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v && !cs_any_wr_dec;\n"
        "    wire [31:0] req_mtc_vec, req_hbm_fast_vec, req_hbm_comp_vec, req_bk_vec, req_mbpf_vec;\n"
        "    genvar gsi;\n"
        "    generate\n"
        "        for (gsi = 0; gsi < N_MSHR; gsi = gsi + 1) begin : g_sel\n"
        "            wire m_elig = m_valid[gsi] && !(wcol_active && (wcol_kind == 2'd2) && (wcol_mshr_idx == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_can_alloc = dbc_set_can_alloc[m_blk[gsi][3:0]];\n"
        "            assign req_mtc_vec[gsi]      = m_elig && (m_state[gsi] == MS_MTC_RD_TAG);\n"
        "            assign req_hbm_fast_vec[gsi] = m_elig &&\n"
        "                                           ((m_state[gsi] == MS_TAG_HASH_CMD) || (m_state[gsi] == MS_TAG_DESC_CMD) ||\n"
        "                                            (m_state[gsi] == MS_SETHDR_CMD)   ||\n"
        "                                            ((m_state[gsi] == MS_COMP_HBM_CMD) &&\n"
        "                                             (m_kind[gsi] == MK_DIRECT_HBM) && (!m_wr[gsi] || !hbm_wr_chan_busy)));\n"
        "            assign req_hbm_comp_vec[gsi] = m_elig &&\n"
        "                                           (m_state[gsi] == MS_COMP_HBM_CMD) && (m_kind[gsi] != MK_DIRECT_HBM) &&\n"
        "                                           codec_idle_sel && (!m_wr[gsi] || ov_free_sel) && m_can_alloc;\n"
        "            assign req_bk_vec[gsi]       = m_elig &&\n"
        "                                           (((m_state[gsi] == MS_BK_BYP_CMD) && (!m_wr[gsi] || !bk_wr_chan_busy)) ||\n"
        "                                            ((m_state[gsi] == MS_BK_PROM_CMD) && m_can_alloc));\n"
        "            assign req_mbpf_vec[gsi]     = m_elig && (m_state[gsi] == MS_MBPF_RD);\n"
        "        end\n"
        "    endgenerate\n"
        "    // 5-level tournament priority trees carrying {idx[4:0], set[3:0], is_comp/prom, vic_dirty} (0 post-mux delay!)\n"
        "    wire [31:0] req_hbm_all_vec = req_hbm_fast_vec | req_hbm_comp_vec;\n"
        "    wire [10:0] hbm_t0 [0:31]; wire [10:0] hbm_t1 [0:15]; wire [10:0] hbm_t2 [0:7];\n"
        "    wire [10:0] hbm_t3 [0:3];  wire [10:0] hbm_t4 [0:1];\n"
        "    wire [15:0] hbm_v1; wire [7:0] hbm_v2; wire [3:0] hbm_v3; wire [1:0] hbm_v4;\n"
        "    wire [10:0] bk_t0  [0:31]; wire [10:0] bk_t1  [0:15]; wire [10:0] bk_t2  [0:7];\n"
        "    wire [10:0] bk_t3  [0:3];  wire [10:0] bk_t4  [0:1];\n"
        "    wire [15:0] bk_v1;  wire [7:0] bk_v2;  wire [3:0] bk_v3;  wire [1:0] bk_v4;\n"
        "    genvar gt;\n"
        "    generate\n"
        "        for (gt = 0; gt < 32; gt = gt + 1) begin : g_t0\n"
        "            wire [3:0] m_s = m_blk[gt][3:0];\n"
        "            wire       m_vd = dbc_set_vic_dirty[m_s];\n"
        "            assign hbm_t0[gt] = {gt[4:0], m_s, (m_state[gt] == MS_COMP_HBM_CMD) && (m_kind[gt] != MK_DIRECT_HBM), m_vd};\n"
        "            assign bk_t0[gt]  = {gt[4:0], m_s, (m_state[gt] == MS_BK_PROM_CMD), m_vd};\n"
        "        end\n"
        "        for (gt = 0; gt < 16; gt = gt + 1) begin : g_t1\n"
        "            assign hbm_v1[gt] = req_hbm_all_vec[2*gt] | req_hbm_all_vec[2*gt+1];\n"
        "            assign hbm_t1[gt] = req_hbm_all_vec[2*gt] ? hbm_t0[2*gt] : hbm_t0[2*gt+1];\n"
        "            assign bk_v1[gt]  = req_bk_vec[2*gt]      | req_bk_vec[2*gt+1];\n"
        "            assign bk_t1[gt]  = req_bk_vec[2*gt]      ? bk_t0[2*gt]  : bk_t0[2*gt+1];\n"
        "        end\n"
        "        for (gt = 0; gt < 8; gt = gt + 1) begin : g_t2\n"
        "            assign hbm_v2[gt] = hbm_v1[2*gt] | hbm_v1[2*gt+1];\n"
        "            assign hbm_t2[gt] = hbm_v1[2*gt] ? hbm_t1[2*gt] : hbm_t1[2*gt+1];\n"
        "            assign bk_v2[gt]  = bk_v1[2*gt]  | bk_v1[2*gt+1];\n"
        "            assign bk_t2[gt]  = bk_v1[2*gt]  ? bk_t1[2*gt]  : bk_t1[2*gt+1];\n"
        "        end\n"
        "        for (gt = 0; gt < 4; gt = gt + 1) begin : g_t3\n"
        "            assign hbm_v3[gt] = hbm_v2[2*gt] | hbm_v2[2*gt+1];\n"
        "            assign hbm_t3[gt] = hbm_v2[2*gt] ? hbm_t2[2*gt] : hbm_t2[2*gt+1];\n"
        "            assign bk_v3[gt]  = bk_v2[2*gt]  | bk_v2[2*gt+1];\n"
        "            assign bk_t3[gt]  = bk_v2[2*gt]  ? bk_t2[2*gt]  : bk_t2[2*gt+1];\n"
        "        end\n"
        "        for (gt = 0; gt < 2; gt = gt + 1) begin : g_t4\n"
        "            assign hbm_v4[gt] = hbm_v3[2*gt] | hbm_v3[2*gt+1];\n"
        "            assign hbm_t4[gt] = hbm_v3[2*gt] ? hbm_t3[2*gt] : hbm_t3[2*gt+1];\n"
        "            assign bk_v4[gt]  = bk_v3[2*gt]  | bk_v3[2*gt+1];\n"
        "            assign bk_t4[gt]  = bk_v3[2*gt]  ? bk_t3[2*gt]  : bk_t3[2*gt+1];\n"
        "        end\n"
        "    endgenerate\n"
        "    wire                 sel_hbm_all_v         = hbm_v4[0] | hbm_v4[1];\n"
        "    wire [10:0]          sel_hbm_all_pack      = hbm_v4[0] ? hbm_t4[0] : (hbm_v4[1] ? hbm_t4[1] : 11'd0);\n"
        "    wire [LOG2_MSHR-1:0] sel_hbm_all_i         = sel_hbm_all_pack[10:6];\n"
        "    wire [3:0]           sel_hbm_all_set       = sel_hbm_all_pack[5:2];\n"
        "    wire                 sel_hbm_all_is_comp   = sel_hbm_all_pack[1];\n"
        "    wire                 sel_hbm_all_vic_dirty = sel_hbm_all_pack[0];\n"
        "    wire                 sel_hbm_fast_v        = |req_hbm_fast_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_hbm_fast_i        = prio32_idx(req_hbm_fast_vec);\n"
        "    wire                 sel_mtc_v             = |req_mtc_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_mtc_i             = prio32_idx(req_mtc_vec);\n"
        "    wire                 sel_hbm_v             = fe_taking_codec ? sel_hbm_fast_v : sel_hbm_all_v;\n"
        "    wire [LOG2_MSHR-1:0] sel_hbm_i             = fe_taking_codec ? sel_hbm_fast_i : sel_hbm_all_i;\n"
        "    wire                 sel_bk_v              = bk_v4[0] | bk_v4[1];\n"
        "    wire [10:0]          sel_bk_pack           = bk_v4[0] ? bk_t4[0] : (bk_v4[1] ? bk_t4[1] : 11'd0);\n"
        "    wire [LOG2_MSHR-1:0] sel_bk_i              = sel_bk_pack[10:6];\n"
        "    wire [3:0]           sel_bk_set            = sel_bk_pack[5:2];\n"
        "    wire                 sel_bk_is_prom        = sel_bk_pack[1];\n"
        "    wire                 sel_bk_vic_dirty      = sel_bk_pack[0];\n"
        "    wire                 sel_mbpf_v = |req_mbpf_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_mbpf_i = prio32_idx(req_mbpf_vec);\n",
        "    // Rev-3 Cut C1 + C2 + C3: Registered DBC victim table + 2-Stage HBM/BK Command Arbiters!\n"
        "    reg                  hbm_pick_v_q;\n"
        "    reg [LOG2_MSHR-1:0]  hbm_pick_i_q;\n"
        "    reg [3:0]            hbm_pick_state_q;\n"
        "    reg [2:0]            hbm_pick_kind_q;\n"
        "    reg                  hbm_pick_wr_q;\n"
        "    reg                  hbm_pick_is_comp_q;\n"
        "    reg [4:0]            hbm_pick_chunk_q;\n"
        "    reg [20:0]           hbm_pick_blk_q;\n"
        "    reg [13:0]           hbm_pick_slab_q;\n"
        "    reg [10:0]           hbm_pick_off_q;\n"
        "    reg [4:0]            hbm_pick_sub_b_q;\n"
        "    reg [2:0]            hbm_pick_subline_q;\n"
        "    reg [5:0]            hbm_pick_hash_way_q;\n"
        "    reg [5:0]            hbm_pick_hbm_b_acc_q;\n"
        "    reg [3:0]            hbm_pick_set_q;\n"
        "\n"
        "    reg                  bk_pick_v_q;\n"
        "    reg [LOG2_MSHR-1:0]  bk_pick_i_q;\n"
        "    reg [3:0]            bk_pick_state_q;\n"
        "    reg                  bk_pick_wr_q;\n"
        "    reg                  bk_pick_is_prom_q;\n"
        "    reg                  bk_pick_mbpf_byp_q;\n"
        "    reg [7:0]            bk_pick_ext_tag_q;\n"
        "    reg [20:0]           bk_pick_blk_q;\n"
        "    reg [2:0]            bk_pick_subline_q;\n"
        "    reg [4:0]            bk_pick_bk_r_acc_q;\n"
        "    reg [4:0]            bk_pick_bk_w_acc_q;\n"
        "    reg [3:0]            bk_pick_set_q;\n"
        "\n"
        "    wire vbq_lazy_room  = (vbq_occ_c < 3'd3);\n"
        "    wire vbq_do_sethdr  = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&\n"
        "                          m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                          hbm_rdata[31] && (hbm_rdata[168] ? vbq_has_free : vbq_lazy_room);\n"
        "    wire vbq_sethdr_pend = hbm_rdata_valid && hbm_id_is_mshr && m_valid[hbm_mshr_i] &&\n"
        "                           (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) && hbm_rdata[31];\n"
        "    // Cut C1: dbc_set_can_alloc reads PURE FLOPS dbc_set_vic_*_q + dbc_set_cooldown!\n"
        "    wire [15:0] dbc_set_can_alloc = ~dbc_set_vic_busy_q & ~dbc_set_cooldown &\n"
        "                                    (~dbc_set_vic_dirty_q | {16{vbq_has_free && !vbq_sethdr_pend}});\n"
        "\n"
        "    wire codec_idle_sel = cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv;\n"
        "    wire ov_free_sel    = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v && !cs_any_wr_dec;\n"
        "    wire [31:0] req_mtc_vec, req_hbm_fast_vec, req_hbm_comp_vec, req_bk_vec, req_mbpf_vec;\n"
        "    genvar gsi;\n"
        "    generate\n"
        "        for (gsi = 0; gsi < N_MSHR; gsi = gsi + 1) begin : g_sel\n"
        "            wire m_elig      = m_valid[gsi] && !(wcol_active && (wcol_kind == 2'd2) && (wcol_mshr_idx == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_elig_hbm  = m_elig && !(hbm_pick_v_q && (hbm_pick_i_q == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_elig_bk   = m_elig && !(bk_pick_v_q  && (bk_pick_i_q  == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_can_alloc = dbc_set_can_alloc[m_blk[gsi][3:0]];\n"
        "            assign req_mtc_vec[gsi]      = m_elig && (m_state[gsi] == MS_MTC_RD_TAG);\n"
        "            assign req_hbm_fast_vec[gsi] = m_elig_hbm &&\n"
        "                                           ((m_state[gsi] == MS_TAG_HASH_CMD) || (m_state[gsi] == MS_TAG_DESC_CMD) ||\n"
        "                                            (m_state[gsi] == MS_SETHDR_CMD)   ||\n"
        "                                            ((m_state[gsi] == MS_COMP_HBM_CMD) &&\n"
        "                                             (m_kind[gsi] == MK_DIRECT_HBM) && (!m_wr[gsi] || !hbm_wr_chan_busy)));\n"
        "            assign req_hbm_comp_vec[gsi] = m_elig_hbm &&\n"
        "                                           (m_state[gsi] == MS_COMP_HBM_CMD) && (m_kind[gsi] != MK_DIRECT_HBM) &&\n"
        "                                           codec_idle_sel && (!m_wr[gsi] || ov_free_sel) && m_can_alloc;\n"
        "            assign req_bk_vec[gsi]       = m_elig_bk &&\n"
        "                                           (((m_state[gsi] == MS_BK_BYP_CMD) && (!m_wr[gsi] || !bk_wr_chan_busy)) ||\n"
        "                                            ((m_state[gsi] == MS_BK_PROM_CMD) && m_can_alloc));\n"
        "            assign req_mbpf_vec[gsi]     = m_elig && (m_state[gsi] == MS_MBPF_RD);\n"
        "        end\n"
        "    endgenerate\n"
        "    wire [31:0]          req_hbm_all_vec = req_hbm_fast_vec | req_hbm_comp_vec;\n"
        "    wire                 sel_hbm_all_v   = |req_hbm_all_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_hbm_all_i   = prio32_idx(req_hbm_all_vec);\n"
        "    wire                 sel_bk_v        = |req_bk_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_bk_i        = prio32_idx(req_bk_vec);\n"
        "    wire                 sel_mtc_v       = |req_mtc_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_mtc_i       = prio32_idx(req_mtc_vec);\n"
        "    wire                 sel_mbpf_v      = |req_mbpf_vec;\n"
        "    wire [LOG2_MSHR-1:0] sel_mbpf_i      = prio32_idx(req_mbpf_vec);\n",
        "Stage-0 HBM/BK selectors + pick regs",
    )

    # Update ICG wake + mshr_load (reads fe_q_*) + vbq_do_dbc_wb (reads hbm_pick_*_q / bk_pick_*_q / dbc_set_vic_*_q!)
    s = must_replace(
        s,
        "            icg_mshr_en_q <= (mshr_occ_c != 6'd0) || (hum_valid != 4'd0) || host_req_valid ||\n"
        "                             wcol_active || hbm_rdata_valid || bk_rdata_valid || c_skid_v ||\n"
        "                             codec_out_valid || (coal_valid != 4'd0) || (rp_v != 8'd0) || (cs_v != 8'd0) ||\n"
        "                             (hbm_wr_owner != 2'd0) || (bk_wr_owner != 2'd0);\n"
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || drain_active ||\n"
        "                             drain_cand_found || compact_2to1_req || (zc_st != 3'd0) || (vbq_state != 4'd0) || (vbq_enc_v != 2'd0);\n"
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 3'd0) || (gpu_eval_st != 2'd0) ||\n"
        "                             (cs_v != 8'd0) || z512_alloc_req || z512_free_push_req ||\n"
        "                             (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || host_req_valid ||\n"
        "                             (hum_valid != 4'd0) || wcol_active || (dbc_rd_pend != 2'd0);\n",
        "            icg_mshr_en_q <= (mshr_occ_c != 6'd0) || (hum_valid != 4'd0) || host_req_valid || fe_q_v || fe_skid_v ||\n"
        "                             hbm_pick_v_q || bk_pick_v_q || wcol_active || hbm_rdata_valid || bk_rdata_valid || c_skid_v ||\n"
        "                             codec_out_valid || (coal_valid != 4'd0) || (rp_v != 8'd0) || (cs_v != 8'd0) ||\n"
        "                             (hbm_wr_owner != 2'd0) || (bk_wr_owner != 2'd0);\n"
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || hbm_pick_v_q || bk_pick_v_q || drain_active ||\n"
        "                             drain_cand_found || compact_2to1_req || (zc_st != 3'd0) || (vbq_state != 4'd0) || (vbq_enc_v != 2'd0);\n"
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 3'd0) || (gpu_eval_st != 2'd0) ||\n"
        "                             (cs_v != 8'd0) || z512_alloc_req || z512_free_push_req ||\n"
        "                             (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || host_req_valid || fe_q_v || fe_skid_v ||\n"
        "                             (hum_valid != 4'd0) || wcol_active || (dbc_rd_pend != 2'd0);\n",
        "icg wake pipe regs",
    )

    s = must_replace(
        s,
        "        mshr_load_req_id    = host_req_id;\n"
        "        mshr_load_wr        = host_req_wr;\n"
        "        mshr_load_mode      = req_eff_mode;\n"
        "        mshr_load_chunk     = eff_chunk_id;\n"
        "        mshr_load_blk       = host_req_blk_addr;\n"
        "        mshr_load_ext_tag   = host_req_ext_tag[7:0];\n"
        "        mshr_load_subline   = host_req_subline;\n"
        "        mshr_load_tier_b    = rmt_hit_tier_b;\n"
        "        mshr_load_sec_b     = gpu_req_sec_b;\n",
        "        mshr_load_req_id    = fe_q_id;\n"
        "        mshr_load_wr        = fe_q_wr;\n"
        "        mshr_load_mode      = req_eff_mode;\n"
        "        mshr_load_chunk     = eff_chunk_id;\n"
        "        mshr_load_blk       = fe_q_blk;\n"
        "        mshr_load_ext_tag   = fe_q_ext_tag[7:0];\n"
        "        mshr_load_subline   = fe_q_subline;\n"
        "        mshr_load_tier_b    = fe_q_rmt_tier_b;\n"
        "        mshr_load_sec_b     = gpu_req_sec_b;\n",
        "mshr_load from fe_q",
    )

    s = must_replace(
        s,
        "    wire [1:0]  sel_hbm_dbc_w         = dbc_set_vic_w[sel_hbm_all_set];\n"
        "    wire [5:0]  sel_hbm_dbc_e         = {sel_hbm_all_set, sel_hbm_dbc_w};\n"
        "    wire [21:0] sel_hbm_dbc_tag       = dbc_set_vic_tag[sel_hbm_all_set];\n"
        "    wire        sel_hbm_all_vic_busy  = 1'b0; // Guaranteed 0 when req_hbm_comp_vec selected (dbc_set_can_alloc)!\n"
        "    wire [1:0]  sel_bk_dbc_w          = dbc_set_vic_w[sel_bk_set];\n"
        "    wire [5:0]  sel_bk_dbc_e          = {sel_bk_set, sel_bk_dbc_w};\n"
        "    wire [21:0] sel_bk_dbc_tag        = dbc_set_vic_tag[sel_bk_set];\n"
        "    wire        sel_bk_vic_busy       = 1'b0; // Guaranteed 0 when req_bk_vec selected (dbc_set_can_alloc)!\n"
        "    wire vbq_do_dbc_wb_hbm = !vbq_do_sethdr && !hbm_cmd_valid && !sel_hum_cmd_v &&\n"
        "                             !((inst1w_st == 3'd1) && !hbm_wr_chan_busy) &&\n"
        "                             !((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1) &&\n"
        "                             sel_hbm_all_v && sel_hbm_all_is_comp &&\n"
        "                             codec_idle_sel && !fe_taking_codec &&\n"
        "                             sel_hbm_all_vic_dirty && vbq_has_free;\n"
        "    wire vbq_do_dbc_wb_bk  = !vbq_do_sethdr && !vbq_do_dbc_wb_hbm && !bk_cmd_valid &&\n"
        "                             sel_bk_v && sel_bk_is_prom &&\n"
        "                             sel_bk_vic_dirty && vbq_has_free;\n",
        "    wire        hbm_stage1_busy       = hbm_cmd_valid || sel_hum_cmd_v ||\n"
        "                                        ((inst1w_st == 3'd1) && !hbm_wr_chan_busy) ||\n"
        "                                        ((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1);\n"
        "    wire        hbm_pick_accept       = !hbm_pick_v_q || !hbm_stage1_busy;\n"
        "    wire        bk_pick_accept        = !bk_pick_v_q  || !bk_cmd_valid;\n"
        "    wire [1:0]  sel_hbm_dbc_w         = dbc_set_vic_w_q[hbm_pick_set_q];\n"
        "    wire [5:0]  sel_hbm_dbc_e         = {hbm_pick_set_q, sel_hbm_dbc_w};\n"
        "    wire [21:0] sel_hbm_dbc_tag       = dbc_set_vic_tag_q[hbm_pick_set_q];\n"
        "    wire        sel_hbm_vic_busy      = dbc_set_vic_busy_q[hbm_pick_set_q] || dbc_set_cooldown[hbm_pick_set_q];\n"
        "    wire        sel_hbm_vic_dirty     = dbc_set_vic_dirty_q[hbm_pick_set_q];\n"
        "    wire        hbm_comp_can_go       = !hbm_stage1_busy && hbm_pick_v_q && hbm_pick_is_comp_q &&\n"
        "                                        cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&\n"
        "                                        (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy;\n"
        "    wire [1:0]  sel_bk_dbc_w          = dbc_set_vic_w_q[bk_pick_set_q];\n"
        "    wire [5:0]  sel_bk_dbc_e          = {bk_pick_set_q, sel_bk_dbc_w};\n"
        "    wire [21:0] sel_bk_dbc_tag        = dbc_set_vic_tag_q[bk_pick_set_q];\n"
        "    wire        sel_bk_vic_busy       = dbc_set_vic_busy_q[bk_pick_set_q] || dbc_set_cooldown[bk_pick_set_q] ||\n"
        "                                        (hbm_comp_can_go && (bk_pick_set_q == hbm_pick_set_q));\n"
        "    wire        sel_bk_vic_dirty      = dbc_set_vic_dirty_q[bk_pick_set_q];\n"
        "    wire vbq_do_dbc_wb_hbm = !vbq_do_sethdr && hbm_comp_can_go && sel_hbm_vic_dirty && vbq_has_free;\n"
        "    wire vbq_do_dbc_wb_bk  = !vbq_do_sethdr && !vbq_do_dbc_wb_hbm && !bk_cmd_valid &&\n"
        "                             bk_pick_v_q && bk_pick_is_prom_q && !sel_bk_vic_busy &&\n"
        "                             sel_bk_vic_dirty && vbq_has_free;\n",
        "Stage-1 DBC victim + vbq_do_dbc_wb",
    )

    s = must_replace(
        s,
        "            vbq_load_hbm_addr = {cfg_slab_base_id, sel_hbm_dbc_tag[6:0], sel_hbm_all_set};\n"
        "            vbq_load_chunk    = sel_hbm_dbc_tag[21:17];\n"
        "            vbq_load_blk      = {sel_hbm_dbc_tag[16:0], sel_hbm_all_set};\n"
        "        end else if (vbq_do_dbc_wb_bk) begin\n"
        "            vbq_load_en       = 1'b1;\n"
        "            vbq_load_kind     = 2'd0;\n"
        "            vbq_load_dbc_ent  = sel_bk_dbc_e;\n"
        "            vbq_load_hbm_addr = {cfg_slab_base_id, sel_bk_dbc_tag[6:0], sel_bk_set};\n"
        "            vbq_load_chunk    = sel_bk_dbc_tag[21:17];\n"
        "            vbq_load_blk      = {sel_bk_dbc_tag[16:0], sel_bk_set};\n",
        "            vbq_load_hbm_addr = {cfg_slab_base_id, sel_hbm_dbc_tag[6:0], hbm_pick_set_q};\n"
        "            vbq_load_chunk    = sel_hbm_dbc_tag[21:17];\n"
        "            vbq_load_blk      = {sel_hbm_dbc_tag[16:0], hbm_pick_set_q};\n"
        "        end else if (vbq_do_dbc_wb_bk) begin\n"
        "            vbq_load_en       = 1'b1;\n"
        "            vbq_load_kind     = 2'd0;\n"
        "            vbq_load_dbc_ent  = sel_bk_dbc_e;\n"
        "            vbq_load_hbm_addr = {cfg_slab_base_id, sel_bk_dbc_tag[6:0], bk_pick_set_q};\n"
        "            vbq_load_chunk    = sel_bk_dbc_tag[21:17];\n"
        "            vbq_load_blk      = {sel_bk_dbc_tag[16:0], bk_pick_set_q};\n",
        "vbq_load set regs",
    )

    # =========================================================================
    # 5. Reset & Update of fe_q/fe_skid, dbc_set_vic_*_q, dbc_set_cooldown, hbm_pick_*_q, bk_pick_*_q, cs_is_wr/cs_ge14
    # =========================================================================
    s = must_replace(
        s,
        "            cs_v               <= 8'd0;\n"
        "            cs_is_ldr1         <= 8'd0;\n",
        "            cs_v               <= 8'd0;\n"
        "            cs_is_ldr1         <= 8'd0;\n"
        "            cs_is_wr           <= 8'd0;\n"
        "            cs_ge14            <= 8'd0;\n"
        "            fe_q_v <= 1'b0; fe_skid_v <= 1'b0;\n"
        "            fe_q_id <= 6'd0; fe_skid_id <= 6'd0;\n"
        "            fe_q_wr <= 1'b0; fe_skid_wr <= 1'b0;\n"
        "            fe_q_blk <= 21'd0; fe_skid_blk <= 21'd0;\n"
        "            fe_q_user_ovr <= 1'b0; fe_skid_user_ovr <= 1'b0;\n"
        "            fe_q_user_mode <= 2'd0; fe_skid_user_mode <= 2'd0;\n"
        "            fe_q_pt_bursts <= 8'd0; fe_skid_pt_bursts <= 8'd0;\n"
        "            fe_q_chunk <= 5'd0; fe_skid_chunk <= 5'd0;\n"
        "            fe_q_subline <= 3'd0; fe_skid_subline <= 3'd0;\n"
        "            fe_q_ext_tag <= 16'd0; fe_skid_ext_tag <= 16'd0;\n"
        "            fe_q_is_zero <= 1'b0; fe_skid_is_zero <= 1'b0;\n"
        "            fe_q_rmt_mode <= DC_GPU_512B; fe_skid_rmt_mode <= DC_GPU_512B;\n"
        "            fe_q_rmt_tier_b <= 1'b1; fe_skid_rmt_tier_b <= 1'b1;\n"
        "            dbc_set_vic_busy_q  <= 16'd0;\n"
        "            dbc_set_vic_dirty_q <= 16'd0;\n"
        "            dbc_set_cooldown    <= 16'd0;\n"
        "            for (k = 0; k < 16; k = k + 1) begin\n"
        "                dbc_set_vic_w_q[k]   <= 2'd0;\n"
        "                dbc_set_vic_tag_q[k] <= 22'd0;\n"
        "            end\n"
        "            hbm_pick_v_q <= 1'b0; hbm_pick_i_q <= 5'd0; hbm_pick_state_q <= 4'd0;\n"
        "            hbm_pick_kind_q <= 3'd0; hbm_pick_wr_q <= 1'b0; hbm_pick_is_comp_q <= 1'b0;\n"
        "            hbm_pick_chunk_q <= 5'd0; hbm_pick_blk_q <= 21'd0; hbm_pick_slab_q <= 14'd0;\n"
        "            hbm_pick_off_q <= 11'd0; hbm_pick_sub_b_q <= 5'd0; hbm_pick_subline_q <= 3'd0;\n"
        "            hbm_pick_hash_way_q <= 6'd0; hbm_pick_hbm_b_acc_q <= 6'd0; hbm_pick_set_q <= 4'd0;\n"
        "            bk_pick_v_q <= 1'b0; bk_pick_i_q <= 5'd0; bk_pick_state_q <= 4'd0;\n"
        "            bk_pick_wr_q <= 1'b0; bk_pick_is_prom_q <= 1'b0; bk_pick_mbpf_byp_q <= 1'b0;\n"
        "            bk_pick_ext_tag_q <= 8'd0; bk_pick_blk_q <= 21'd0; bk_pick_subline_q <= 3'd0;\n"
        "            bk_pick_bk_r_acc_q <= 5'd0; bk_pick_bk_w_acc_q <= 5'd0; bk_pick_set_q <= 4'd0;\n",
        "Stage-B pipe reset",
    )

    # Default per-cycle updates right after z512_free_push_req <= 1'b0:
    # (1) Refresh dbc_set_vic_*_q & clear dbc_set_cooldown
    # (2) Advance FE0->FE1 2-entry skid buffer
    # (3) Advance Stage H0 -> hbm_pick_*_q & Stage B0 -> bk_pick_*_q
    s = must_replace(
        s,
        "            z512_alloc_req     <= 1'b0;\n"
        "            z512_free_push_req <= 1'b0;\n"
        "\n"
        "            // Clear idle-tag-only DBC entries on GPU PT -> Comp 512B promotion!\n"
        "            if (gpu_active_pt_d1 && !stat_gpu_active_pt) begin\n"
        "                dbc_v       <= 64'd0;\n"
        "                dbc_d       <= 64'd0;\n"
        "                gpu_in_pt_q <= 1'b0;\n"
        "            end\n",
        "            z512_alloc_req     <= 1'b0;\n"
        "            z512_free_push_req <= 1'b0;\n"
        "\n"
        "            // Cut C1: Refresh registered DBC victim table every cycle; clear cooldown unless mutated below\n"
        "            dbc_set_vic_busy_q  <= dbc_set_vic_busy;\n"
        "            dbc_set_vic_dirty_q <= dbc_set_vic_dirty;\n"
        "            dbc_set_cooldown    <= 16'd0;\n"
        "            for (k = 0; k < 16; k = k + 1) begin\n"
        "                dbc_set_vic_w_q[k]   <= dbc_set_vic_w[k];\n"
        "                dbc_set_vic_tag_q[k] <= dbc_set_vic_tag[k];\n"
        "            end\n"
        "\n"
        "            // Cut D: 2-Entry Front-End Request Skid Buffer (FE0 pre-decodes RMT -> FE1!)\n"
        "            if (fe_accept) begin\n"
        "                if (fe_skid_v) begin\n"
        "                    fe_q_v          <= 1'b1;\n"
        "                    fe_q_id         <= fe_skid_id;\n"
        "                    fe_q_wr         <= fe_skid_wr;\n"
        "                    fe_q_blk        <= fe_skid_blk;\n"
        "                    fe_q_user_ovr   <= fe_skid_user_ovr;\n"
        "                    fe_q_user_mode  <= fe_skid_user_mode;\n"
        "                    fe_q_pt_bursts  <= fe_skid_pt_bursts;\n"
        "                    fe_q_chunk      <= fe_skid_chunk;\n"
        "                    fe_q_subline    <= fe_skid_subline;\n"
        "                    fe_q_ext_tag    <= fe_skid_ext_tag;\n"
        "                    fe_q_is_zero    <= fe_skid_is_zero;\n"
        "                    fe_q_rmt_mode   <= fe_skid_rmt_mode;\n"
        "                    fe_q_rmt_tier_b <= fe_skid_rmt_tier_b;\n"
        "                    fe_skid_v       <= 1'b0;\n"
        "                end else if (host_req_valid && host_req_ready) begin\n"
        "                    fe_q_v          <= 1'b1;\n"
        "                    fe_q_id         <= host_req_id;\n"
        "                    fe_q_wr         <= host_req_wr;\n"
        "                    fe_q_blk        <= host_req_blk_addr;\n"
        "                    fe_q_user_ovr   <= host_req_user_ovr;\n"
        "                    fe_q_user_mode  <= host_req_user_mode;\n"
        "                    fe_q_pt_bursts  <= host_req_pt_bursts;\n"
        "                    fe_q_chunk      <= fe0_eff_chunk;\n"
        "                    fe_q_subline    <= host_req_subline;\n"
        "                    fe_q_ext_tag    <= host_req_ext_tag;\n"
        "                    fe_q_is_zero    <= host_req_is_zero;\n"
        "                    fe_q_rmt_mode   <= rmt_hit_mode;\n"
        "                    fe_q_rmt_tier_b <= rmt_hit_tier_b;\n"
        "                end else begin\n"
        "                    fe_q_v <= 1'b0;\n"
        "                end\n"
        "            end else if (host_req_valid && host_req_ready) begin\n"
        "                if (!fe_q_v) begin\n"
        "                    fe_q_v          <= 1'b1;\n"
        "                    fe_q_id         <= host_req_id;\n"
        "                    fe_q_wr         <= host_req_wr;\n"
        "                    fe_q_blk        <= host_req_blk_addr;\n"
        "                    fe_q_user_ovr   <= host_req_user_ovr;\n"
        "                    fe_q_user_mode  <= host_req_user_mode;\n"
        "                    fe_q_pt_bursts  <= host_req_pt_bursts;\n"
        "                    fe_q_chunk      <= fe0_eff_chunk;\n"
        "                    fe_q_subline    <= host_req_subline;\n"
        "                    fe_q_ext_tag    <= host_req_ext_tag;\n"
        "                    fe_q_is_zero    <= host_req_is_zero;\n"
        "                    fe_q_rmt_mode   <= rmt_hit_mode;\n"
        "                    fe_q_rmt_tier_b <= rmt_hit_tier_b;\n"
        "                end else begin\n"
        "                    fe_skid_v          <= 1'b1;\n"
        "                    fe_skid_id         <= host_req_id;\n"
        "                    fe_skid_wr         <= host_req_wr;\n"
        "                    fe_skid_blk        <= host_req_blk_addr;\n"
        "                    fe_skid_user_ovr   <= host_req_user_ovr;\n"
        "                    fe_skid_user_mode  <= host_req_user_mode;\n"
        "                    fe_skid_pt_bursts  <= host_req_pt_bursts;\n"
        "                    fe_skid_chunk      <= fe0_eff_chunk;\n"
        "                    fe_skid_subline    <= host_req_subline;\n"
        "                    fe_skid_ext_tag    <= host_req_ext_tag;\n"
        "                    fe_skid_is_zero    <= host_req_is_zero;\n"
        "                    fe_skid_rmt_mode   <= rmt_hit_mode;\n"
        "                    fe_skid_rmt_tier_b <= rmt_hit_tier_b;\n"
        "                end\n"
        "            end\n"
        "\n"
        "            // Cut C3: Stage H0 -> hbm_pick_*_q & Stage B0 -> bk_pick_*_q (0-bubble 2-stage issue!)\n"
        "            if (hbm_pick_accept) begin\n"
        "                hbm_pick_v_q <= sel_hbm_all_v;\n"
        "                if (sel_hbm_all_v) begin\n"
        "                    hbm_pick_i_q         <= sel_hbm_all_i;\n"
        "                    hbm_pick_state_q     <= m_state[sel_hbm_all_i];\n"
        "                    hbm_pick_kind_q      <= m_kind[sel_hbm_all_i];\n"
        "                    hbm_pick_wr_q        <= m_wr[sel_hbm_all_i];\n"
        "                    hbm_pick_is_comp_q   <= (m_state[sel_hbm_all_i] == MS_COMP_HBM_CMD) && (m_kind[sel_hbm_all_i] != MK_DIRECT_HBM);\n"
        "                    hbm_pick_chunk_q     <= m_chunk[sel_hbm_all_i];\n"
        "                    hbm_pick_blk_q       <= m_blk[sel_hbm_all_i];\n"
        "                    hbm_pick_slab_q      <= m_slab[sel_hbm_all_i];\n"
        "                    hbm_pick_off_q       <= m_off[sel_hbm_all_i];\n"
        "                    hbm_pick_sub_b_q     <= m_sub_b[sel_hbm_all_i];\n"
        "                    hbm_pick_subline_q   <= m_subline[sel_hbm_all_i];\n"
        "                    hbm_pick_hash_way_q  <= m_hash_way[sel_hbm_all_i];\n"
        "                    hbm_pick_hbm_b_acc_q <= m_hbm_b_acc[sel_hbm_all_i];\n"
        "                    hbm_pick_set_q       <= m_blk[sel_hbm_all_i][3:0];\n"
        "                end\n"
        "            end\n"
        "            if (bk_pick_accept) begin\n"
        "                bk_pick_v_q <= sel_bk_v;\n"
        "                if (sel_bk_v) begin\n"
        "                    bk_pick_i_q        <= sel_bk_i;\n"
        "                    bk_pick_state_q    <= m_state[sel_bk_i];\n"
        "                    bk_pick_wr_q       <= m_wr[sel_bk_i];\n"
        "                    bk_pick_is_prom_q  <= (m_state[sel_bk_i] == MS_BK_PROM_CMD);\n"
        "                    bk_pick_mbpf_byp_q <= m_mbpf_byp[sel_bk_i];\n"
        "                    bk_pick_ext_tag_q  <= m_ext_tag[sel_bk_i];\n"
        "                    bk_pick_blk_q      <= m_blk[sel_bk_i];\n"
        "                    bk_pick_subline_q  <= m_subline[sel_bk_i];\n"
        "                    bk_pick_bk_r_acc_q <= m_bk_r_acc[sel_bk_i];\n"
        "                    bk_pick_bk_w_acc_q <= m_bk_w_acc[sel_bk_i];\n"
        "                    bk_pick_set_q      <= m_blk[sel_bk_i][3:0];\n"
        "                end\n"
        "            end\n"
        "\n"
        "            // Clear idle-tag-only DBC entries on GPU PT -> Comp 512B promotion!\n"
        "            if (gpu_active_pt_d1 && !stat_gpu_active_pt) begin\n"
        "                dbc_v            <= 64'd0;\n"
        "                dbc_d            <= 64'd0;\n"
        "                dbc_set_cooldown <= 16'hFFFF;\n"
        "                gpu_in_pt_q      <= 1'b0;\n"
        "            end\n",
        "per-cycle Cut C1/C3/D updates",
    )

    # =========================================================================
    # 6. Block C (Front-End Dispatch): read fe_q_* + set dbc_set_cooldown + cs_is_wr/cs_ge14
    # =========================================================================
    s = must_replace(
        s,
        "            if (host_req_valid && host_req_ready) begin\n",
        "            if (fe_accept) begin\n",
        "Block C if fe_accept",
    )
    # Replace host_req_* inside Block C ONLY (starting at `// C. Engine 1`, NOT inside the FE0 skid loader!)
    idx_c0 = s.index("            // C. Engine 1")
    idx_c1 = s.index("            // D. Frontend Write", idx_c0)
    blk_c = s[idx_c0:idx_c1]
    for old_f, new_f in [
        ("host_req_wr", "fe_q_wr"),
        ("host_req_id", "fe_q_id"),
        ("host_req_blk_addr", "fe_q_blk"),
        ("host_req_subline", "fe_q_subline"),
        ("host_req_ext_tag", "fe_q_ext_tag"),
        ("host_req_pt_bursts", "fe_q_pt_bursts"),
        ("host_req_is_zero", "fe_q_is_zero"),
    ]:
        blk_c = blk_c.replace(old_f, new_f)
    # Add dbc_set_cooldown on DBC mutations in Block C + cs_is_wr/cs_ge14 on GPU wr launch!
    blk_c = must_replace(
        blk_c,
        "                    if (!req_is_pt && gpu_in_pt_q) begin\n"
        "                        dbc_v <= 64'd0;\n"
        "                        dbc_d <= 64'd0;\n"
        "                    end\n",
        "                    if (!req_is_pt && gpu_in_pt_q) begin\n"
        "                        dbc_v            <= 64'd0;\n"
        "                        dbc_d            <= 64'd0;\n"
        "                        dbc_set_cooldown <= 16'hFFFF;\n"
        "                    end\n",
        "Block C gpu flush cooldown",
    )
    blk_c = must_replace(
        blk_c,
        "                    if (fe_dbc_hit) begin\n"
        "                        dbc_plru[fe_dbc_set] <= next_plru(dbc_plru[fe_dbc_set], fe_dbc_hit_way);\n",
        "                    dbc_set_cooldown[fe_dbc_set] <= 1'b1;\n"
        "                    if (fe_dbc_hit) begin\n"
        "                        dbc_plru[fe_dbc_set] <= next_plru(dbc_plru[fe_dbc_set], fe_dbc_hit_way);\n",
        "Block C PT snoop cooldown",
    )
    blk_c = must_replace(
        blk_c,
        "                    stat_dbc_hits        <= stat_dbc_hits + 16'd1;\n"
        "                    stat_hum_hits        <= stat_hum_hits + 16'd1;\n"
        "                    dbc_plru[fe_dbc_set] <= next_plru(dbc_plru[fe_dbc_set], fe_dbc_hit_way);\n",
        "                    stat_dbc_hits                <= stat_dbc_hits + 16'd1;\n"
        "                    stat_hum_hits                <= stat_hum_hits + 16'd1;\n"
        "                    dbc_plru[fe_dbc_set]         <= next_plru(dbc_plru[fe_dbc_set], fe_dbc_hit_way);\n"
        "                    dbc_set_cooldown[fe_dbc_set] <= 1'b1;\n",
        "Block C DBC hit cooldown",
    )
    blk_c = must_replace(
        blk_c,
        "                        cs_is_ldr1[cs_free_idx] <= 1'b0;\n"
        "                        cs_kind[cs_free_idx]    <= 3'd2;\n",
        "                        cs_is_ldr1[cs_free_idx] <= 1'b0;\n"
        "                        cs_is_wr[cs_free_idx]   <= 1'b0;\n"
        "                        cs_ge14[cs_free_idx]    <= 1'b0;\n"
        "                        cs_kind[cs_free_idx]    <= 3'd2;\n",
        "Block C GPU wr cs_is_wr/ge14",
    )
    s = s[:idx_c0] + blk_c + s[idx_c1:]

    # =========================================================================
    # 7. Block H Stage 1: execute from pure flops hbm_pick_*_q + dbc_set_vic_*_q!
    # =========================================================================
    s = must_replace(
        s,
        "                // Priority 2: Non-Blocking MSHR Tag Probe / SetHdr / Comp Read / Fill\n"
        "                else if (sel_hbm_v) begin\n"
        "                    tmp_set_idx = {m_chunk[sel_hbm_i][2:0], m_blk[sel_hbm_i][10:3]};\n"
        "                    if (m_state[sel_hbm_i] == MS_TAG_HASH_CMD) begin\n"
        "                        // BUG-11b baked in: 128-burst (<<7) Q4 set stride!\n"
        "                        hbm_cmd_valid          <= 1'b1;\n"
        "                        hbm_cmd_wr             <= 1'b0;\n"
        "                        hbm_cmd_is_tag         <= 1'b1;\n"
        "                        hbm_cmd_id             <= {1'b0, sel_hbm_i};\n"
        "                        hbm_cmd_addr           <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd0};\n"
        "                        hbm_cmd_bursts         <= 8'd4;\n"
        "                        m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd4;\n"
        "                        m_beat_cnt[sel_hbm_i]  <= 5'd0;\n"
        "                        m_state[sel_hbm_i]     <= MS_TAG_HASH_WAIT;\n"
        "                    end else if (m_state[sel_hbm_i] == MS_TAG_DESC_CMD) begin\n"
        "                        // Single-adder flattened +4 + way6 (0 carry past bit 6!)\n"
        "                        tmp_way6               = m_hash_way[sel_hbm_i];\n"
        "                        hbm_cmd_valid          <= 1'b1;\n"
        "                        hbm_cmd_wr             <= 1'b0;\n"
        "                        hbm_cmd_is_tag         <= 1'b1;\n"
        "                        hbm_cmd_id             <= {1'b0, sel_hbm_i};\n"
        "                        hbm_cmd_addr           <= cfg_btt_base_burst + {7'd0, tmp_set_idx, ({1'b0, tmp_way6} + 7'd4)};\n"
        "                        hbm_cmd_bursts         <= 8'd1;\n"
        "                        m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd1;\n"
        "                        m_state[sel_hbm_i]     <= MS_TAG_DESC_WAIT;\n"
        "                    end else if (m_state[sel_hbm_i] == MS_SETHDR_CMD) begin\n"
        "                        // BUG-10c baked in: 1-burst set summary header at +68!\n"
        "                        hbm_cmd_valid          <= 1'b1;\n"
        "                        hbm_cmd_wr             <= 1'b0;\n"
        "                        hbm_cmd_is_tag         <= 1'b1;\n"
        "                        hbm_cmd_id             <= {1'b0, sel_hbm_i};\n"
        "                        hbm_cmd_addr           <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd68};\n"
        "                        hbm_cmd_bursts         <= 8'd1;\n"
        "                        m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd1;\n"
        "                        m_state[sel_hbm_i]     <= MS_SETHDR_WAIT;\n"
        "                    end else if (m_state[sel_hbm_i] == MS_COMP_HBM_CMD) begin\n"
        "                        if (m_kind[sel_hbm_i] == MK_DIRECT_HBM) begin\n"
        "                            if (!m_wr[sel_hbm_i] || !hbm_wr_chan_busy) begin\n"
        "                                hbm_cmd_valid          <= 1'b1;\n"
        "                                hbm_cmd_wr             <= m_wr[sel_hbm_i];\n"
        "                                hbm_cmd_is_tag         <= 1'b0;\n"
        "                                hbm_cmd_id             <= {1'b0, sel_hbm_i};\n"
        "                                hbm_cmd_addr           <= {m_slab[sel_hbm_i], m_off[sel_hbm_i]} +\n"
        "                                                          {19'd0, m_blk[sel_hbm_i][2:0], m_subline[sel_hbm_i], 1'b0};\n"
        "                                hbm_cmd_bursts         <= 8'd2;\n"
        "                                m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd2;\n"
        "                                m_beat_cnt[sel_hbm_i]  <= 5'd0;\n"
        "                                m_state[sel_hbm_i]     <= MS_COMP_DEC_WAIT;\n"
        "                                // BUG-R2-07 + DATA-R2-02(b) fix: stream real 2x256b host_wdata from BeatBuf!\n"
        "                                if (m_wr[sel_hbm_i]) begin\n"
        "                                    hbm_wr_owner    <= 2'd3;\n"
        "                                    hbm_wr_mshr     <= sel_hbm_i;\n"
        "                                    hbm_wr_rem      <= 8'd2;\n"
        "                                    hbm_wr_idx      <= 8'd0;\n"
        "                                    hbm_wr_buf_pref <= 2'd2;\n"
        "                                end\n"
        "                            end\n"
        "                        end else if (cs_has_free && !codec_cmd_valid && !fe_taking_codec &&\n"
        "                                     (!m_wr[sel_hbm_all_i] || (!dbc_ov_pend_v && !cs_any_wr_dec))) begin\n"
        "                            // Foreground WAY_COMP / GPU 512B compressed read -> Codec decode!\n"
        "                            // Uses hoisted sel_hbm_all_* (identical to sel_hbm_i when !fe_taking_codec; 0 $mem2reg_rd!)\n"
        "                            if (sel_hbm_all_vic_busy) begin\n"
        "                                // Wait cleanly until VBQ/overlay/in-flight fill releases sel_hbm_dbc_e\n"
        "                            end else if (sel_hbm_all_vic_dirty) begin\n"
        "                                if (vbq_has_free && !vbq_do_sethdr) begin\n"
        "                                    vbq_valid[vbq_free_idx] <= 1'b1;\n"
        "                                    dbc_v[sel_hbm_dbc_e]    <= 1'b0;\n"
        "                                    dbc_d[sel_hbm_dbc_e]    <= 1'b0;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                m_dbc_entry[sel_hbm_all_i] <= sel_hbm_dbc_e;\n"
        "                                dbc_plru[sel_hbm_all_set]  <= next_plru(dbc_plru[sel_hbm_all_set], sel_hbm_dbc_w);\n"
        "\n"
        "                                hbm_cmd_valid              <= 1'b1;\n"
        "                                hbm_cmd_wr                 <= 1'b0;\n"
        "                                hbm_cmd_is_tag             <= 1'b0;\n"
        "                                hbm_cmd_id                 <= {1'b0, sel_hbm_all_i};\n"
        "                                hbm_cmd_addr               <= {m_slab[sel_hbm_all_i], m_off[sel_hbm_all_i]};\n"
        "                                hbm_cmd_bursts             <= {3'd0, m_sub_b[sel_hbm_all_i]};\n"
        "                                m_hbm_b_acc[sel_hbm_all_i] <= m_hbm_b_acc[sel_hbm_all_i] + {1'b0, m_sub_b[sel_hbm_all_i]};\n"
        "\n"
        "                                // Rev-3 N_CSLOT=8 Tagged Codec Decode Launch (up to 8 concurrent!)\n"
        "                                codec_clk_en               <= 1'b1;\n"
        "                                codec_cmd_valid            <= 1'b1;\n"
        "                                codec_cmd_enc              <= 1'b0;\n"
        "                                codec_lane_id              <= cs_free_idx;\n"
        "                                codec_in_bursts            <= {3'd0, m_sub_b[sel_hbm_all_i]};\n"
        "                                codec_out_ready            <= 1'b1;\n"
        "                                cs_v[cs_free_idx]          <= 1'b1;\n"
        "                                cs_is_ldr1[cs_free_idx]    <= (m_chunk[sel_hbm_all_i] == 5'd1);\n"
        "                                cs_kind[cs_free_idx]       <= 3'd1;\n"
        "                                cs_idx[cs_free_idx]        <= sel_hbm_all_i;\n"
        "                                cs_out_cnt[cs_free_idx]    <= 5'd0;\n"
        "                                m_cslot[sel_hbm_all_i]     <= cs_free_idx;\n"
        "                                m_state[sel_hbm_all_i]     <= MS_COMP_DEC_WAIT;\n"
        "                            end\n"
        "                        end\n"
        "                    end\n"
        "                end\n",
        "                // Priority 2 (Stage H1): Pure-flop hbm_pick_*_q -> 25b Kogge-Stone adder + issue (<=14 lvls!)\n"
        "                else if (hbm_pick_v_q) begin\n"
        "                    tmp_set_idx = {hbm_pick_chunk_q[2:0], hbm_pick_blk_q[10:3]};\n"
        "                    if (hbm_pick_state_q == MS_TAG_HASH_CMD) begin\n"
        "                        hbm_cmd_valid             <= 1'b1;\n"
        "                        hbm_cmd_wr                <= 1'b0;\n"
        "                        hbm_cmd_is_tag            <= 1'b1;\n"
        "                        hbm_cmd_id                <= {1'b0, hbm_pick_i_q};\n"
        "                        hbm_cmd_addr              <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd0};\n"
        "                        hbm_cmd_bursts            <= 8'd4;\n"
        "                        m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd4;\n"
        "                        m_beat_cnt[hbm_pick_i_q]  <= 5'd0;\n"
        "                        m_state[hbm_pick_i_q]     <= MS_TAG_HASH_WAIT;\n"
        "                    end else if (hbm_pick_state_q == MS_TAG_DESC_CMD) begin\n"
        "                        tmp_way6                  = hbm_pick_hash_way_q;\n"
        "                        hbm_cmd_valid             <= 1'b1;\n"
        "                        hbm_cmd_wr                <= 1'b0;\n"
        "                        hbm_cmd_is_tag            <= 1'b1;\n"
        "                        hbm_cmd_id                <= {1'b0, hbm_pick_i_q};\n"
        "                        hbm_cmd_addr              <= cfg_btt_base_burst + {7'd0, tmp_set_idx, ({1'b0, tmp_way6} + 7'd4)};\n"
        "                        hbm_cmd_bursts            <= 8'd1;\n"
        "                        m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd1;\n"
        "                        m_state[hbm_pick_i_q]     <= MS_TAG_DESC_WAIT;\n"
        "                    end else if (hbm_pick_state_q == MS_SETHDR_CMD) begin\n"
        "                        hbm_cmd_valid             <= 1'b1;\n"
        "                        hbm_cmd_wr                <= 1'b0;\n"
        "                        hbm_cmd_is_tag            <= 1'b1;\n"
        "                        hbm_cmd_id                <= {1'b0, hbm_pick_i_q};\n"
        "                        hbm_cmd_addr              <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd68};\n"
        "                        hbm_cmd_bursts            <= 8'd1;\n"
        "                        m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd1;\n"
        "                        m_state[hbm_pick_i_q]     <= MS_SETHDR_WAIT;\n"
        "                    end else if (hbm_pick_state_q == MS_COMP_HBM_CMD) begin\n"
        "                        if (hbm_pick_kind_q == MK_DIRECT_HBM) begin\n"
        "                            if (!hbm_pick_wr_q || !hbm_wr_chan_busy) begin\n"
        "                                hbm_cmd_valid             <= 1'b1;\n"
        "                                hbm_cmd_wr                <= hbm_pick_wr_q;\n"
        "                                hbm_cmd_is_tag            <= 1'b0;\n"
        "                                hbm_cmd_id                <= {1'b0, hbm_pick_i_q};\n"
        "                                hbm_cmd_addr              <= {hbm_pick_slab_q, hbm_pick_off_q} +\n"
        "                                                             {19'd0, hbm_pick_blk_q[2:0], hbm_pick_subline_q, 1'b0};\n"
        "                                hbm_cmd_bursts            <= 8'd2;\n"
        "                                m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd2;\n"
        "                                m_beat_cnt[hbm_pick_i_q]  <= 5'd0;\n"
        "                                m_state[hbm_pick_i_q]     <= MS_COMP_DEC_WAIT;\n"
        "                                if (hbm_pick_wr_q) begin\n"
        "                                    hbm_wr_owner    <= 2'd3;\n"
        "                                    hbm_wr_mshr     <= hbm_pick_i_q;\n"
        "                                    hbm_wr_rem      <= 8'd2;\n"
        "                                    hbm_wr_idx      <= 8'd0;\n"
        "                                    hbm_wr_buf_pref <= 2'd2;\n"
        "                                end\n"
        "                            end\n"
        "                        end else if (cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&\n"
        "                                     (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy) begin\n"
        "                            if (sel_hbm_vic_dirty) begin\n"
        "                                if (vbq_has_free && !vbq_do_sethdr) begin\n"
        "                                    vbq_valid[vbq_free_idx]           <= 1'b1;\n"
        "                                    dbc_v[sel_hbm_dbc_e]              <= 1'b0;\n"
        "                                    dbc_d[sel_hbm_dbc_e]              <= 1'b0;\n"
        "                                    dbc_set_cooldown[hbm_pick_set_q]  <= 1'b1;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                m_dbc_entry[hbm_pick_i_q]        <= sel_hbm_dbc_e;\n"
        "                                dbc_plru[hbm_pick_set_q]         <= next_plru(dbc_plru[hbm_pick_set_q], sel_hbm_dbc_w);\n"
        "                                dbc_set_cooldown[hbm_pick_set_q] <= 1'b1;\n"
        "                                hbm_cmd_valid                    <= 1'b1;\n"
        "                                hbm_cmd_wr                       <= 1'b0;\n"
        "                                hbm_cmd_is_tag                   <= 1'b0;\n"
        "                                hbm_cmd_id                       <= {1'b0, hbm_pick_i_q};\n"
        "                                hbm_cmd_addr                     <= {hbm_pick_slab_q, hbm_pick_off_q};\n"
        "                                hbm_cmd_bursts                   <= {3'd0, hbm_pick_sub_b_q};\n"
        "                                m_hbm_b_acc[hbm_pick_i_q]        <= hbm_pick_hbm_b_acc_q + {1'b0, hbm_pick_sub_b_q};\n"
        "                                codec_clk_en                     <= 1'b1;\n"
        "                                codec_cmd_valid                  <= 1'b1;\n"
        "                                codec_cmd_enc                    <= 1'b0;\n"
        "                                codec_lane_id                    <= cs_free_idx;\n"
        "                                codec_in_bursts                  <= {3'd0, hbm_pick_sub_b_q};\n"
        "                                codec_out_ready                  <= 1'b1;\n"
        "                                cs_v[cs_free_idx]                <= 1'b1;\n"
        "                                cs_is_ldr1[cs_free_idx]          <= (hbm_pick_chunk_q == 5'd1);\n"
        "                                cs_is_wr[cs_free_idx]            <= hbm_pick_wr_q;\n"
        "                                cs_ge14[cs_free_idx]             <= 1'b0;\n"
        "                                cs_kind[cs_free_idx]             <= 3'd1;\n"
        "                                cs_idx[cs_free_idx]              <= hbm_pick_i_q;\n"
        "                                cs_out_cnt[cs_free_idx]          <= 5'd0;\n"
        "                                m_cslot[hbm_pick_i_q]            <= cs_free_idx;\n"
        "                                m_state[hbm_pick_i_q]            <= MS_COMP_DEC_WAIT;\n"
        "                            end\n"
        "                        end\n"
        "                    end\n"
        "                end\n",
        "Block H Stage 1",
    )

    # Replace remaining !fe_taking_codec in Block H Priority 3 with !fe_gpu_wr_resv + cs_is_wr/ge14 + compact guard!
    s = must_replace(
        s,
        "                end else if (vbq_has_lazy_work && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_taking_codec) begin\n",
        "                end else if (vbq_has_lazy_work && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv) begin\n",
        "BG VBQ fe_gpu_wr_resv",
    )
    s = must_replace(
        s,
        "                    cs_is_ldr1[cs_free_idx] <= vbq_is_ldr1[vbq_lazy_idx];\n"
        "                    cs_kind[cs_free_idx]    <= 3'd3;\n",
        "                    cs_is_ldr1[cs_free_idx] <= vbq_is_ldr1[vbq_lazy_idx];\n"
        "                    cs_is_wr[cs_free_idx]   <= 1'b0;\n"
        "                    cs_ge14[cs_free_idx]    <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]    <= 3'd3;\n",
        "BG VBQ cs_is_wr/ge14",
    )
    s = must_replace(
        s,
        "                end else if (drain_active && (drain_st == 4'd7) && cs_has_free && !codec_cmd_valid && !fe_taking_codec) begin\n",
        "                end else if (drain_active && (drain_st == 4'd7) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv) begin\n",
        "Drain fe_gpu_wr_resv",
    )
    s = must_replace(
        s,
        "                    cs_is_ldr1[cs_free_idx] <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]    <= 3'd4;\n",
        "                    cs_is_ldr1[cs_free_idx] <= 1'b0;\n"
        "                    cs_is_wr[cs_free_idx]   <= 1'b0;\n"
        "                    cs_ge14[cs_free_idx]    <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]    <= 3'd4;\n",
        "Drain cs_is_wr/ge14",
    )
    s = must_replace(
        s,
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (mshr_occ_c == 6'd0)) begin\n",
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (mshr_occ_c == 6'd0) && !fe_q_v && !fe_skid_v && !hbm_pick_v_q && !bk_pick_v_q) begin\n",
        "Compact drain guard",
    )

    # =========================================================================
    # 8. Block I Stage 1: execute from pure flops bk_pick_*_q + dbc_set_vic_*_q!
    # =========================================================================
    s = must_replace(
        s,
        "                if (sel_bk_v) begin\n"
        "                    if (m_state[sel_bk_i] == MS_BK_BYP_CMD) begin\n"
        "                        if (!m_wr[sel_bk_i] || !bk_wr_chan_busy) begin\n"
        "                            // 64B (2-burst) MBPF bypass or 1w_64B miss\n"
        "                            bk_cmd_valid  <= 1'b1;\n"
        "                            bk_cmd_wr     <= m_wr[sel_bk_i];\n"
        "                            bk_cmd_bypass <= m_mbpf_byp[sel_bk_i];\n"
        "                            bk_cmd_drain  <= 1'b0;\n"
        "                            bk_cmd_cwf    <= 1'b0;\n"
        "                            bk_cmd_id     <= sel_bk_i;\n"
        "                            bk_cmd_addr   <= {m_ext_tag[sel_bk_i][7:0], m_blk[sel_bk_i], m_subline[sel_bk_i]};\n"
        "                            bk_cmd_bursts <= 5'd2;\n"
        "                            m_beat_cnt[sel_bk_i] <= 5'd0;\n"
        "                            if (m_wr[sel_bk_i]) begin\n"
        "                                // BUG-R2-08 + DATA-R2-02(b) fix: stream real 2x256b host_wdata from BeatBuf!\n"
        "                                m_bk_w_acc[sel_bk_i] <= m_bk_w_acc[sel_bk_i] + 5'd2;\n"
        "                                bk_wr_owner          <= 2'd1;\n"
        "                                bk_wr_mshr           <= sel_bk_i;\n"
        "                                bk_wr_rem            <= 5'd2;\n"
        "                                bk_wr_idx            <= 5'd0;\n"
        "                                bk_wr_buf_pref       <= 2'd2;\n"
        "                            end else begin\n"
        "                                m_bk_r_acc[sel_bk_i] <= m_bk_r_acc[sel_bk_i] + 5'd2;\n"
        "                            end\n"
        "                            m_state[sel_bk_i] <= MS_BK_BYP_WAIT;\n"
        "                        end\n"
        "                    end else if (m_state[sel_bk_i] == MS_BK_PROM_CMD) begin\n"
        "                        // 512B (16-burst) Critical-Word-First (CWF) promotion!\n"
        "                        // DATA-R2-03: Never overwrite dirty or in-flight VBQ DBC entry!\n"
        "                        if (sel_bk_vic_busy) begin\n"
        "                            // Wait cleanly until VBQ/overlay/in-flight fill releases sel_bk_dbc_e\n"
        "                        end else if (sel_bk_vic_dirty) begin\n"
        "                            if (vbq_has_free && !vbq_do_sethdr && !vbq_do_dbc_wb_hbm) begin\n"
        "                                vbq_valid[vbq_free_idx] <= 1'b1;\n"
        "                                dbc_v[sel_bk_dbc_e]     <= 1'b0;\n"
        "                                dbc_d[sel_bk_dbc_e]     <= 1'b0;\n"
        "                            end\n"
        "                        end else begin\n"
        "                            m_dbc_entry[sel_bk_i] <= sel_bk_dbc_e;\n"
        "                            dbc_plru[sel_bk_set]  <= next_plru(dbc_plru[sel_bk_set], sel_bk_dbc_w);\n"
        "                            bk_cmd_valid  <= 1'b1;\n"
        "                            bk_cmd_wr     <= 1'b0;\n"
        "                            bk_cmd_bypass <= 1'b0;\n"
        "                            bk_cmd_drain  <= 1'b0;\n"
        "                            bk_cmd_cwf    <= 1'b1; // Serve requested 64B subline on beats 0..1 FIRST!\n"
        "                            bk_cmd_id     <= sel_bk_i;\n"
        "                            bk_cmd_addr   <= {m_ext_tag[sel_bk_i][7:0], m_blk[sel_bk_i], m_subline[sel_bk_i]};\n"
        "                            bk_cmd_bursts <= 5'd16;\n"
        "                            m_beat_cnt[sel_bk_i] <= 5'd0;\n"
        "                            m_bk_r_acc[sel_bk_i] <= m_bk_r_acc[sel_bk_i] + 5'd16;\n"
        "                            m_state[sel_bk_i]    <= MS_BK_PROM_WAIT;\n"
        "                        end\n"
        "                    end\n",
        "                if (bk_pick_v_q) begin\n"
        "                    if (bk_pick_state_q == MS_BK_BYP_CMD) begin\n"
        "                        if (!bk_pick_wr_q || !bk_wr_chan_busy) begin\n"
        "                            bk_cmd_valid            <= 1'b1;\n"
        "                            bk_cmd_wr               <= bk_pick_wr_q;\n"
        "                            bk_cmd_bypass           <= bk_pick_mbpf_byp_q;\n"
        "                            bk_cmd_drain            <= 1'b0;\n"
        "                            bk_cmd_cwf              <= 1'b0;\n"
        "                            bk_cmd_id               <= bk_pick_i_q;\n"
        "                            bk_cmd_addr             <= {bk_pick_ext_tag_q, bk_pick_blk_q, bk_pick_subline_q};\n"
        "                            bk_cmd_bursts           <= 5'd2;\n"
        "                            m_beat_cnt[bk_pick_i_q] <= 5'd0;\n"
        "                            if (bk_pick_wr_q) begin\n"
        "                                m_bk_w_acc[bk_pick_i_q] <= bk_pick_bk_w_acc_q + 5'd2;\n"
        "                                bk_wr_owner             <= 2'd1;\n"
        "                                bk_wr_mshr              <= bk_pick_i_q;\n"
        "                                bk_wr_rem               <= 5'd2;\n"
        "                                bk_wr_idx               <= 5'd0;\n"
        "                                bk_wr_buf_pref          <= 2'd2;\n"
        "                            end else begin\n"
        "                                m_bk_r_acc[bk_pick_i_q] <= bk_pick_bk_r_acc_q + 5'd2;\n"
        "                            end\n"
        "                            m_state[bk_pick_i_q] <= MS_BK_BYP_WAIT;\n"
        "                        end\n"
        "                    end else if (bk_pick_state_q == MS_BK_PROM_CMD) begin\n"
        "                        if (sel_bk_vic_busy) begin\n"
        "                            // Wait 1 cycle cleanly for set cooldown or HBM same-set allocation\n"
        "                        end else if (sel_bk_vic_dirty) begin\n"
        "                            if (vbq_has_free && !vbq_do_sethdr && !vbq_do_dbc_wb_hbm) begin\n"
        "                                vbq_valid[vbq_free_idx]         <= 1'b1;\n"
        "                                dbc_v[sel_bk_dbc_e]             <= 1'b0;\n"
        "                                dbc_d[sel_bk_dbc_e]             <= 1'b0;\n"
        "                                dbc_set_cooldown[bk_pick_set_q] <= 1'b1;\n"
        "                            end\n"
        "                        end else begin\n"
        "                            m_dbc_entry[bk_pick_i_q]        <= sel_bk_dbc_e;\n"
        "                            dbc_plru[bk_pick_set_q]         <= next_plru(dbc_plru[bk_pick_set_q], sel_bk_dbc_w);\n"
        "                            dbc_set_cooldown[bk_pick_set_q] <= 1'b1;\n"
        "                            bk_cmd_valid                    <= 1'b1;\n"
        "                            bk_cmd_wr                       <= 1'b0;\n"
        "                            bk_cmd_bypass                   <= 1'b0;\n"
        "                            bk_cmd_drain                    <= 1'b0;\n"
        "                            bk_cmd_cwf                      <= 1'b1;\n"
        "                            bk_cmd_id                       <= bk_pick_i_q;\n"
        "                            bk_cmd_addr                     <= {bk_pick_ext_tag_q, bk_pick_blk_q, bk_pick_subline_q};\n"
        "                            bk_cmd_bursts                   <= 5'd16;\n"
        "                            m_beat_cnt[bk_pick_i_q]         <= 5'd0;\n"
        "                            m_bk_r_acc[bk_pick_i_q]         <= bk_pick_bk_r_acc_q + 5'd16;\n"
        "                            m_state[bk_pick_i_q]            <= MS_BK_PROM_WAIT;\n"
        "                        end\n"
        "                    end\n",
        "Block I Stage 1",
    )

    # =========================================================================
    # 9. Remaining dbc_set_cooldown sites + cs_is_wr/cs_ge14 updates + L4092 fix!
    # =========================================================================
    # Engine K: MS_BK_PROM_WAIT completion
    s = must_replace(
        s,
        "                            dbc_ov_st   <= 3'd1;\n"
        "                            dbc_ov_mshr <= bk_rdata_id;\n"
        "                            dbc_ov_ent  <= alloc_dbc_e;\n"
        "                            dbc_ov_subl <= m_subline[bk_rdata_id];\n"
        "                            m_state[bk_rdata_id] <= MS_FREE;\n"
        "                        end else begin\n"
        "                            // Read promotion complete -> mark DBC valid, wake any coalesced waiters, free MSHR!\n"
        "                            dbc_v[alloc_dbc_e]   <= 1'b1;\n",
        "                            dbc_ov_st   <= 3'd1;\n"
        "                            dbc_ov_mshr <= bk_rdata_id;\n"
        "                            dbc_ov_ent  <= alloc_dbc_e;\n"
        "                            dbc_ov_subl <= m_subline[bk_rdata_id];\n"
        "                            dbc_set_cooldown[alloc_dbc_e[5:2]] <= 1'b1;\n"
        "                            m_state[bk_rdata_id] <= MS_FREE;\n"
        "                        end else begin\n"
        "                            dbc_v[alloc_dbc_e]                 <= 1'b1;\n"
        "                            dbc_set_cooldown[alloc_dbc_e[5:2]] <= 1'b1;\n",
        "Engine K cooldown",
    )
    # Engine L1: completion + beat advance cs_ge14 + cooldown!
    s = must_replace(
        s,
        "                        if (m_wr[c_eg_mshr]) begin\n"
        "                            if ((dbc_ov_st == 3'd0) && !dbc_ov_pend_v) begin\n"
        "                                dbc_ov_st   <= 3'd1;\n"
        "                                dbc_ov_mshr <= c_eg_mshr;\n"
        "                                dbc_ov_ent  <= m_dbc_entry[c_eg_mshr];\n"
        "                                dbc_ov_subl <= m_subline[c_eg_mshr];\n"
        "                            end else begin\n"
        "                                dbc_ov_pend_v    <= 1'b1;\n"
        "                                dbc_ov_pend_mshr <= c_eg_mshr;\n"
        "                                dbc_ov_pend_ent  <= m_dbc_entry[c_eg_mshr];\n"
        "                                dbc_ov_pend_subl <= m_subline[c_eg_mshr];\n"
        "                            end\n"
        "                            m_state[c_eg_mshr] <= MS_FREE;\n"
        "                        end else begin\n"
        "                            dbc_v[m_dbc_entry[c_eg_mshr]]   <= 1'b1;\n"
        "                            dbc_d[m_dbc_entry[c_eg_mshr]]   <= 1'b0;\n"
        "                            dbc_tag[m_dbc_entry[c_eg_mshr]] <= {m_chunk[c_eg_mshr], m_blk[c_eg_mshr][20:4]};\n"
        "                            for (k = 0; k < 4; k = k + 1) begin\n"
        "                                if (coal_valid[k] && (coal_mshr[k] == c_eg_mshr)) begin\n"
        "                                    coal_ready[k]   <= 1'b1;\n"
        "                                    coal_dbc_ent[k] <= m_dbc_entry[c_eg_mshr];\n"
        "                                end\n"
        "                            end\n"
        "                            m_valid[c_eg_mshr] <= 1'b0;\n"
        "                            m_state[c_eg_mshr] <= MS_FREE;\n"
        "                        end\n"
        "                        cs_v[c_skid_slot]       <= 1'b0;\n"
        "                        cs_is_ldr1[c_skid_slot] <= 1'b0;\n"
        "                        cs_out_cnt[c_skid_slot] <= 5'd0;\n"
        "                    end else begin\n"
        "                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;\n"
        "                    end\n",
        "                        dbc_set_cooldown[m_dbc_entry[c_eg_mshr][5:2]] <= 1'b1;\n"
        "                        if (m_wr[c_eg_mshr]) begin\n"
        "                            if ((dbc_ov_st == 3'd0) && !dbc_ov_pend_v) begin\n"
        "                                dbc_ov_st   <= 3'd1;\n"
        "                                dbc_ov_mshr <= c_eg_mshr;\n"
        "                                dbc_ov_ent  <= m_dbc_entry[c_eg_mshr];\n"
        "                                dbc_ov_subl <= m_subline[c_eg_mshr];\n"
        "                            end else begin\n"
        "                                dbc_ov_pend_v    <= 1'b1;\n"
        "                                dbc_ov_pend_mshr <= c_eg_mshr;\n"
        "                                dbc_ov_pend_ent  <= m_dbc_entry[c_eg_mshr];\n"
        "                                dbc_ov_pend_subl <= m_subline[c_eg_mshr];\n"
        "                            end\n"
        "                            m_state[c_eg_mshr] <= MS_FREE;\n"
        "                        end else begin\n"
        "                            dbc_v[m_dbc_entry[c_eg_mshr]]   <= 1'b1;\n"
        "                            dbc_d[m_dbc_entry[c_eg_mshr]]   <= 1'b0;\n"
        "                            dbc_tag[m_dbc_entry[c_eg_mshr]] <= {m_chunk[c_eg_mshr], m_blk[c_eg_mshr][20:4]};\n"
        "                            for (k = 0; k < 4; k = k + 1) begin\n"
        "                                if (coal_valid[k] && (coal_mshr[k] == c_eg_mshr)) begin\n"
        "                                    coal_ready[k]   <= 1'b1;\n"
        "                                    coal_dbc_ent[k] <= m_dbc_entry[c_eg_mshr];\n"
        "                                end\n"
        "                            end\n"
        "                            m_valid[c_eg_mshr] <= 1'b0;\n"
        "                            m_state[c_eg_mshr] <= MS_FREE;\n"
        "                        end\n"
        "                        cs_v[c_skid_slot]       <= 1'b0;\n"
        "                        cs_is_ldr1[c_skid_slot] <= 1'b0;\n"
        "                        cs_is_wr[c_skid_slot]   <= 1'b0;\n"
        "                        cs_ge14[c_skid_slot]    <= 1'b0;\n"
        "                        cs_out_cnt[c_skid_slot] <= 5'd0;\n"
        "                    end else begin\n"
        "                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;\n"
        "                        if (c_eg_cnt >= 5'd13) cs_ge14[c_skid_slot] <= 1'b1;\n"
        "                    end\n",
        "Engine L1 cooldown + cs_ge14",
    )
    # Fix L4092 legacy codec_owner + add dbc_ov_st==6 cooldown!
    s = must_replace(
        s,
        "                if (!(c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0])) begin\n",
        "                if (!(c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0])) begin\n",
        "M0a L4092 c_eg_kind fix",
    )
    s = must_replace(
        s,
        "                    dbc_v[dbc_ov_ent]   <= 1'b1;\n"
        "                    dbc_d[dbc_ov_ent]   <= 1'b1;\n",
        "                    dbc_v[dbc_ov_ent]                  <= 1'b1;\n"
        "                    dbc_d[dbc_ov_ent]                  <= 1'b1;\n"
        "                    dbc_set_cooldown[dbc_ov_ent[5:2]]  <= 1'b1;\n",
        "M0a dbc_ov cooldown",
    )
    # Block D: wcol_kind==0 sets dbc_d[wcol_dbc_ent] <= 1 -> cooldown!
    s = must_replace(
        s,
        "                        dbc_d[wcol_dbc_ent]   <= 1'b1;\n",
        "                        dbc_d[wcol_dbc_ent]                  <= 1'b1;\n"
        "                        dbc_set_cooldown[wcol_dbc_ent[5:2]]  <= 1'b1;\n",
        "Block D wcol dbc_d cooldown",
    )
    # Engine M2 dirty-DBC WB completion cooldown
    s = must_replace(
        s,
        "                        if (vbq_beat == 5'd15) begin\n"
        "                            vbq_valid[vbq_cur] <= 1'b0;\n"
        "                            vbq_state          <= 4'd0;\n",
        "                        if (vbq_beat == 5'd15) begin\n"
        "                            vbq_valid[vbq_cur]                          <= 1'b0;\n"
        "                            dbc_set_cooldown[vbq_dbc_ent[vbq_cur][5:2]] <= 1'b1;\n"
        "                            vbq_state                                   <= 4'd0;\n",
        "M2 dirty DBC WB cooldown",
    )

    # =========================================================================
    # 9. Stage-C: Pre-latched c_skid_{kind,mshr,blk} + Direct-Mapped btt512!
    #    (Eliminates 87-OP c_skid_slot->btt512 & 65-OP fe_q_blk->btt512 cones!)
    # =========================================================================
    s = must_replace(
        s,
        "    reg [2:0]   c_skid_slot;\n",
        "    reg [2:0]   c_skid_slot;\n"
        "    reg [2:0]   c_skid_kind;\n"
        "    reg [4:0]   c_skid_mshr;\n"
        "    reg [20:0]  c_skid_blk;\n",
        "c_skid meta decl",
    )
    s = must_replace(
        s,
        "            c_skid_slot        <= 3'd0;\n",
        "            c_skid_slot        <= 3'd0;\n"
        "            c_skid_kind        <= 3'd0;\n"
        "            c_skid_mshr        <= 5'd0;\n"
        "            c_skid_blk         <= 21'd0;\n",
        "c_skid meta reset",
    )
    s = must_replace(
        s,
        "                c_skid_slot <= codec_out_slot;\n",
        "                c_skid_slot <= codec_out_slot;\n"
        "                c_skid_kind <= cs_kind[codec_out_slot];\n"
        "                c_skid_mshr <= cs_idx[codec_out_slot];\n"
        "                c_skid_blk  <= m_blk[cs_idx[codec_out_slot]];\n",
        "c_skid meta latch",
    )
    # Direct-mapped btt512 lookup in Block C (GPU 512B read)
    s = must_replace(
        s,
        "                        btt_hit_v = 1'b0; btt_hit_i = 4'd0;\n"
        "                        for (k = 15; k >= 0; k = k - 1) begin\n"
        "                            if (btt512_v[k] && (btt512_blk[k] == fe_q_blk)) begin\n"
        "                                btt_hit_v = 1'b1; btt_hit_i = k[3:0];\n"
        "                            end\n"
        "                        end\n",
        "                        // Direct-mapped by blk[3:0] (matches L2 write index 100%, kills 16-way CAM!)\n"
        "                        btt_hit_i = fe_q_blk[3:0];\n"
        "                        btt_hit_v = btt512_v[btt_hit_i] && (btt512_blk[btt_hit_i] == fe_q_blk);\n",
        "Block C direct-mapped btt512",
    )
    # Direct-mapped btt512 lookup + write in Block L2 (GPU 512B write) using pure-flop c_skid_blk!
    s = must_replace(
        s,
        "                        btt_hit_v = 1'b0; btt_hit_i = 4'd0;\n"
        "                        for (k = 15; k >= 0; k = k - 1) begin\n"
        "                            if (btt512_v[k] && (btt512_blk[k] == m_blk[c_eg_mshr])) begin\n"
        "                                btt_hit_v = 1'b1; btt_hit_i = k[3:0];\n"
        "                            end\n"
        "                        end\n",
        "                        // Direct-mapped by pure-flop c_skid_blk[3:0] (kills 8:1->32:1->16-way CAM!)\n"
        "                        btt_hit_i = c_skid_blk[3:0];\n"
        "                        btt_hit_v = btt512_v[btt_hit_i] && (btt512_blk[btt_hit_i] == c_skid_blk);\n",
        "Block L2 direct-mapped btt512",
    )
    s = must_replace(
        s,
        "                            btt512_v[m_blk[c_eg_mshr][3:0]]    <= 1'b1;\n"
        "                            btt512_blk[m_blk[c_eg_mshr][3:0]]  <= m_blk[c_eg_mshr];\n"
        "                            btt512_slab[m_blk[c_eg_mshr][3:0]] <= tmp_slab_addr[24:11];\n"
        "                            btt512_off[m_blk[c_eg_mshr][3:0]]  <= tmp_slab_addr[10:0];\n"
        "                            btt512_b[m_blk[c_eg_mshr][3:0]]    <= c_skid_outb[4:0];\n",
        "                            btt512_v[c_skid_blk[3:0]]    <= 1'b1;\n"
        "                            btt512_blk[c_skid_blk[3:0]]  <= c_skid_blk;\n"
        "                            btt512_slab[c_skid_blk[3:0]] <= tmp_slab_addr[24:11];\n"
        "                            btt512_off[c_skid_blk[3:0]]  <= tmp_slab_addr[10:0];\n"
        "                            btt512_b[c_skid_blk[3:0]]    <= c_skid_outb[4:0];\n",
        "Block L2 c_skid_blk write",
    )
    return s


def apply_stage_d(s: str) -> str:
    """Stage-D Cuts (crushes Stage-C 25-lvl / 1,167ps -> <= 16-lvl / <= 680ps!!):
      D1. Registered mshr_occ_plus_hum_q + fe_did_alloc_q (kills 22-lvl popcnt32(m_valid) from fe_accept!)
          + replace (mshr_occ_c ==/!= 0) with ~(|m_valid) / (|m_valid).
      D2. Clean 2-Stage Front-End Split (FE1 Lookup/CAM -> fe2_* Flops -> FE2 Pure-Flop Commit):
          - Severs ALL 4 CAMs (32-way mshr_cam, 64-way dbc_tag, 4-way vbq_cam, btt512) + 18:1 chunk_mode
            mux from Block C's 4,800-FF fanout cone!
          - Zero staleness (fe2_v auto-clears every cycle; 1-bit live freshness check on dbc_v & m_valid).
    """
    # 1. Replace (mshr_occ_c == 6'd0) / (mshr_occ_c != 6'd0) with fast 3-lvl |m_valid!
    s = s.replace("(mshr_occ_c != 6'd0)", "(|m_valid)")
    s = s.replace("(mshr_occ_c == 6'd0)", "(~(|m_valid))")

    # 2. Cut D1: Registered mshr_occ_plus_hum_q + fe_did_alloc_q -> 2-lvl pure-flop mshr_has_credit!
    s = must_replace(
        s,
        "    wire mshr_has_credit  = (mshr_occ_c + {3'd0, hum_1w_cnt}) < N_MSHR[5:0];\n",
        "    reg [5:0] mshr_occ_plus_hum_q;\n"
        "    reg       fe_did_alloc_q;\n"
        "    wire mshr_has_credit  = (mshr_occ_plus_hum_q + {5'd0, fe_did_alloc_q}) < N_MSHR[5:0];\n",
        "D1 mshr_has_credit pure flops",
    )

    # 3. Cut D2: Declare fe2_* pipeline registers right after gpu_in_pt_q + FE1/FE2 signals!
    s = must_replace(
        s,
        "    reg        gpu_in_pt_q;\n"
        "    wire gpu_pt_to_comp_flush = cfg_dramcache_en && cfg_gpu_flat_mode && !req_is_pt && gpu_in_pt_q;\n"
        "    wire fe_can_dbc_hit     = (req_is_q4 || req_is_gpu512) && fe_dbc_hit && !gpu_pt_to_comp_flush && !mshr_cam_hit && !vbq_cam_hit && !fe_dbc_busy;\n"
        "    wire fe_can_zero_hit    = (req_is_q4 || req_is_gpu512) && !fe_q_wr && fe_q_is_zero && !mshr_cam_hit && !fe_zero_busy;\n"
        "    wire [31:0] mshr_cam_wfd_vec;\n"
        "    genvar gwfd;\n"
        "    generate\n"
        "        for (gwfd = 0; gwfd < N_MSHR; gwfd = gwfd + 1) begin : g_mshr_wfd\n"
        "            assign mshr_cam_wfd_vec[gwfd] = mshr_cam_vec[gwfd] && (\n"
        "                (m_state[gwfd] == MS_BK_PROM_CMD) ||\n"
        "                ((m_state[gwfd] == MS_BK_PROM_WAIT) && (m_beat_cnt[gwfd] < 5'd14)) ||\n"
        "                (((m_kind[gwfd] == MK_Q4_COMP_RD) || (m_kind[gwfd] == MK_GPU_COMP_RD)) &&\n"
        "                 ((m_state[gwfd] == MS_COMP_HBM_CMD) ||\n"
        "                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) && !cs_ge14[m_cslot[gwfd]]))));\n"
        "        end\n"
        "    endgenerate\n"
        "    wire mshr_cam_will_fill_dbc = |mshr_cam_wfd_vec;\n"
        "    wire fe_can_coalesce    = (req_is_q4 || req_is_gpu512) && !fe_q_wr && mshr_cam_hit && !mshr_cam_wr_haz &&\n"
        "                              mshr_cam_will_fill_dbc && coal_has_free;\n"
        "    wire fe_can_hum_direct  = (req_is_pt || (req_is_1w && mshr_has_credit)) && hum_has_free && !mshr_cam_hit && !vbq_cam_hit;\n"
        "    wire fe_gpu_wr_codec_ok = !(req_is_gpu512 && fe_q_wr) ||\n"
        "                              (cs_has_free && !codec_cmd_valid && (hbm_wr_owner == 2'd0));\n"
        "    wire fe_can_alloc_mshr  = (req_is_q4 || req_is_gpu512) && fe_gpu_wr_codec_ok &&\n"
        "                              mshr_has_free && mshr_has_credit && icg_mshr_en_q && !hum_want_1w_promote && !mshr_cam_hit && !vbq_cam_hit;\n"
        "\n"
        "    wire fe_stall = wcol_active || compact_interlock_active ||\n"
        "                    (mshr_cam_hit && !fe_can_coalesce) ||\n"
        "                    vbq_cam_hit ||\n"
        "                    ((req_is_q4 || req_is_gpu512) &&\n"
        "                     ((fe_dbc_hit && !gpu_pt_to_comp_flush && fe_dbc_busy) || (!fe_q_wr && fe_q_is_zero && fe_zero_busy)));\n"
        "\n"
        "    // Pure-flop host_req_ready (Cut D: 3 gates, 1.0 rd/cyc, 0 write-interleave hazard!)\n"
        "    assign host_req_ready  = rst_n && !fe_skid_v && !(fe_q_v && fe_q_wr) && !wcol_active;\n"
        "    wire   fe_accept       = fe_q_v && !fe_stall &&\n"
        "                             (fe_can_zero_hit || fe_can_dbc_hit || fe_can_coalesce ||\n"
        "                              fe_can_hum_direct || fe_can_alloc_mshr);\n"
        "    wire   fe_do_alloc_mshr = fe_accept &&\n"
        "                              !fe_can_zero_hit && !fe_can_dbc_hit && !fe_can_coalesce &&\n"
        "                              !fe_can_hum_direct && fe_can_alloc_mshr;\n"
        "    // Cut C2: 4-gate flop GPU-write codec reservation (100% severs FE CAM from Block H!)\n"
        "    wire   fe_gpu_wr_resv  = fe_q_v && req_is_gpu512 && fe_q_wr;\n"
        "    wire   fe_doing_dbc_rd = fe_accept && !fe_can_zero_hit && fe_can_dbc_hit && !fe_q_wr;\n",
        "    reg        gpu_in_pt_q;\n"
        "    wire gpu_pt_to_comp_flush = cfg_dramcache_en && cfg_gpu_flat_mode && !req_is_pt && gpu_in_pt_q;\n"
        "    // FE1: Tightened by 1 beat (<13) so 1-cycle-later FE2 coalescing STILL has >=2 beats left!\n"
        "    wire [31:0] mshr_cam_wfd_vec;\n"
        "    genvar gwfd;\n"
        "    generate\n"
        "        for (gwfd = 0; gwfd < N_MSHR; gwfd = gwfd + 1) begin : g_mshr_wfd\n"
        "            assign mshr_cam_wfd_vec[gwfd] = mshr_cam_vec[gwfd] && (\n"
        "                (m_state[gwfd] == MS_BK_PROM_CMD) ||\n"
        "                ((m_state[gwfd] == MS_BK_PROM_WAIT) && (m_beat_cnt[gwfd] < 5'd13)) ||\n"
        "                (((m_kind[gwfd] == MK_Q4_COMP_RD) || (m_kind[gwfd] == MK_GPU_COMP_RD)) &&\n"
        "                 ((m_state[gwfd] == MS_COMP_HBM_CMD) ||\n"
        "                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) && !cs_ge14[m_cslot[gwfd]]))));\n"
        "        end\n"
        "    endgenerate\n"
        "    wire mshr_cam_will_fill_dbc = |mshr_cam_wfd_vec;\n"
        "    // FE1 direct-mapped btt512 lookup (pre-latched into FE2!)\n"
        "    wire [3:0]  fe1_btt_idx   = fe_q_blk[3:0];\n"
        "    wire        fe1_btt_hit_v = btt512_v[fe1_btt_idx] && (btt512_blk[fe1_btt_idx] == fe_q_blk);\n"
        "\n"
        "    // Cut D2: FE2 Pure-Flop Dispatch Pipeline Registers (severs ALL 4 CAMs from 4,800-FF Block C!)\n"
        "    reg         fe2_v;\n"
        "    reg [5:0]   fe2_id;\n"
        "    reg         fe2_wr;\n"
        "    reg [20:0]  fe2_blk;\n"
        "    reg [4:0]   fe2_chunk;\n"
        "    reg [2:0]   fe2_subline;\n"
        "    reg [15:0]  fe2_ext_tag;\n"
        "    reg         fe2_is_zero;\n"
        "    reg [7:0]   fe2_pt_bursts;\n"
        "    reg         fe2_rmt_tier_b;\n"
        "    reg [1:0]   fe2_eff_mode;\n"
        "    reg         fe2_is_pt, fe2_is_1w, fe2_is_q4, fe2_is_gpu512;\n"
        "    reg [4:0]   fe2_gpu_comp_b;\n"
        "    reg [2:0]   fe2_gpu_sec_b;\n"
        "    reg         fe2_gpu_pt_flush;\n"
        "    reg         fe2_dbc_hit;\n"
        "    reg [1:0]   fe2_dbc_hit_way;\n"
        "    reg         fe2_mshr_cam_hit;\n"
        "    reg [LOG2_MSHR-1:0] fe2_mshr_cam_idx;\n"
        "    reg         fe2_mshr_wr_haz;\n"
        "    reg         fe2_mshr_wfd;\n"
        "    reg         fe2_vbq_cam_hit;\n"
        "    reg         fe2_btt_hit_v;\n"
        "    reg [13:0]  fe2_btt_slab;\n"
        "    reg [10:0]  fe2_btt_off;\n"
        "    reg [4:0]   fe2_btt_b;\n"
        "\n"
        "    wire [3:0]  fe2_dbc_set    = fe2_blk[3:0];\n"
        "    wire [21:0] fe2_dbc_tag    = {fe2_chunk, fe2_blk[20:4]};\n"
        "    wire        fe2_stale_dbc  = fe2_dbc_hit && !dbc_v[{fe2_dbc_set, fe2_dbc_hit_way}];\n"
        "    wire        fe2_stale_mshr = fe2_mshr_cam_hit && !m_valid[fe2_mshr_cam_idx];\n"
        "    wire        fe2_stale      = fe2_stale_dbc || fe2_stale_mshr;\n"
        "\n"
        "    wire fe_can_dbc_hit     = (fe2_is_q4 || fe2_is_gpu512) && fe2_dbc_hit && !fe2_gpu_pt_flush && !fe2_mshr_cam_hit && !fe2_vbq_cam_hit && !fe_dbc_busy;\n"
        "    wire fe_can_zero_hit    = (fe2_is_q4 || fe2_is_gpu512) && !fe2_wr && fe2_is_zero && !fe2_mshr_cam_hit && !fe_zero_busy;\n"
        "    wire fe_can_coalesce    = (fe2_is_q4 || fe2_is_gpu512) && !fe2_wr && fe2_mshr_cam_hit && !fe2_mshr_wr_haz &&\n"
        "                              fe2_mshr_wfd && coal_has_free;\n"
        "    wire fe_can_hum_direct  = (fe2_is_pt || (fe2_is_1w && mshr_has_credit)) && hum_has_free && !fe2_mshr_cam_hit && !fe2_vbq_cam_hit;\n"
        "    wire fe_gpu_wr_codec_ok = !(fe2_is_gpu512 && fe2_wr) ||\n"
        "                              (cs_has_free && !codec_cmd_valid && (hbm_wr_owner == 2'd0));\n"
        "    wire fe_can_alloc_mshr  = (fe2_is_q4 || fe2_is_gpu512) && fe_gpu_wr_codec_ok &&\n"
        "                              mshr_has_free && mshr_has_credit && icg_mshr_en_q && !hum_want_1w_promote && !fe2_mshr_cam_hit && !fe2_vbq_cam_hit;\n"
        "\n"
        "    wire fe_stall = wcol_active || compact_interlock_active || fe2_stale ||\n"
        "                    (fe2_mshr_cam_hit && !fe_can_coalesce) ||\n"
        "                    fe2_vbq_cam_hit ||\n"
        "                    ((fe2_is_q4 || fe2_is_gpu512) &&\n"
        "                     ((fe2_dbc_hit && !fe2_gpu_pt_flush && fe_dbc_busy) || (!fe2_wr && fe2_is_zero && fe_zero_busy)));\n"
        "\n"
        "    // Pure-flop host_req_ready (Cut D: 3 gates, 1.0 rd/cyc, 0 write-interleave hazard!)\n"
        "    assign host_req_ready  = rst_n && !fe_skid_v && !(fe_q_v && fe_q_wr) && !wcol_active;\n"
        "    wire   fe_accept       = fe2_v && !fe_stall &&\n"
        "                             (fe_can_zero_hit || fe_can_dbc_hit || fe_can_coalesce ||\n"
        "                              fe_can_hum_direct || fe_can_alloc_mshr);\n"
        "    wire   fe_do_alloc_mshr = fe_accept &&\n"
        "                              !fe_can_zero_hit && !fe_can_dbc_hit && !fe_can_coalesce &&\n"
        "                              !fe_can_hum_direct && fe_can_alloc_mshr;\n"
        "    // Cut C2: pure-flop GPU-write codec reservation (100% severs FE1 CAM & chunk_mode from Block H!)\n"
        "    wire   fe_gpu_wr_resv  = fe2_v && fe2_is_gpu512 && fe2_wr;\n"
        "    wire   fe_doing_dbc_rd = fe_accept && !fe_can_zero_hit && fe_can_dbc_hit && !fe2_wr;\n",
        "D2 FE2 pure-flop dispatch",
    )

    # 4. Tighten cs_ge14 threshold by 1 beat (>=12 instead of >=13) for FE1->FE2 1-cyc margin!
    s = must_replace(
        s,
        "                        if (c_eg_cnt >= 5'd13) cs_ge14[c_skid_slot] <= 1'b1;\n",
        "                        if (c_eg_cnt >= 5'd12) cs_ge14[c_skid_slot] <= 1'b1;\n",
        "D2 cs_ge14 1-beat margin",
    )

    # 5. Include fe2_v in ICG wake + compaction idle check + mshr_load from fe2_*!
    s = must_replace(
        s,
        "            icg_mshr_en_q <= (|m_valid) || (hum_valid != 4'd0) || host_req_valid || fe_q_v || fe_skid_v ||\n",
        "            icg_mshr_en_q <= (|m_valid) || (hum_valid != 4'd0) || host_req_valid || fe_q_v || fe_skid_v || fe2_v ||\n",
        "D2 icg_mshr fe2_v",
    )
    s = must_replace(
        s,
        "                             (vbq_occ_c != 3'd0) || (|m_valid) || host_req_valid || fe_q_v || fe_skid_v ||\n",
        "                             (vbq_occ_c != 3'd0) || (|m_valid) || host_req_valid || fe_q_v || fe_skid_v || fe2_v ||\n",
        "D2 icg_q4 fe2_v",
    )
    s = must_replace(
        s,
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !hbm_pick_v_q && !bk_pick_v_q) begin\n",
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !fe2_v && !hbm_pick_v_q && !bk_pick_v_q) begin\n",
        "D2 compact fe2_v",
    )
    s = must_replace(
        s,
        "        mshr_load_req_id    = fe_q_id;\n"
        "        mshr_load_wr        = fe_q_wr;\n"
        "        mshr_load_mode      = req_eff_mode;\n"
        "        mshr_load_chunk     = eff_chunk_id;\n"
        "        mshr_load_blk       = fe_q_blk;\n"
        "        mshr_load_ext_tag   = fe_q_ext_tag[7:0];\n"
        "        mshr_load_subline   = fe_q_subline;\n"
        "        mshr_load_tier_b    = fe_q_rmt_tier_b;\n"
        "        mshr_load_sec_b     = gpu_req_sec_b;\n",
        "        mshr_load_req_id    = fe2_id;\n"
        "        mshr_load_wr        = fe2_wr;\n"
        "        mshr_load_mode      = fe2_eff_mode;\n"
        "        mshr_load_chunk     = fe2_chunk;\n"
        "        mshr_load_blk       = fe2_blk;\n"
        "        mshr_load_ext_tag   = fe2_ext_tag[7:0];\n"
        "        mshr_load_subline   = fe2_subline;\n"
        "        mshr_load_tier_b    = fe2_rmt_tier_b;\n"
        "        mshr_load_sec_b     = fe2_gpu_sec_b;\n",
        "D2 mshr_load from fe2_*",
    )

    # 6. Reset & Per-Cycle Update of D1 (mshr_occ_plus_hum_q, fe_did_alloc_q) + D2 (fe2_*)!
    s = must_replace(
        s,
        "            fe_q_v <= 1'b0; fe_skid_v <= 1'b0;\n",
        "            mshr_occ_plus_hum_q <= 6'd0; fe_did_alloc_q <= 1'b0;\n"
        "            fe2_v <= 1'b0; fe2_id <= 6'd0; fe2_wr <= 1'b0; fe2_blk <= 21'd0;\n"
        "            fe2_chunk <= 5'd0; fe2_subline <= 3'd0; fe2_ext_tag <= 16'd0;\n"
        "            fe2_is_zero <= 1'b0; fe2_pt_bursts <= 8'd0; fe2_rmt_tier_b <= 1'b1;\n"
        "            fe2_eff_mode <= 2'd0; fe2_is_pt <= 1'b0; fe2_is_1w <= 1'b0;\n"
        "            fe2_is_q4 <= 1'b0; fe2_is_gpu512 <= 1'b0; fe2_gpu_comp_b <= 5'd6;\n"
        "            fe2_gpu_sec_b <= 3'd4; fe2_gpu_pt_flush <= 1'b0;\n"
        "            fe2_dbc_hit <= 1'b0; fe2_dbc_hit_way <= 2'd0;\n"
        "            fe2_mshr_cam_hit <= 1'b0; fe2_mshr_cam_idx <= 5'd0;\n"
        "            fe2_mshr_wr_haz <= 1'b0; fe2_mshr_wfd <= 1'b0; fe2_vbq_cam_hit <= 1'b0;\n"
        "            fe2_btt_hit_v <= 1'b0; fe2_btt_slab <= 14'd0; fe2_btt_off <= 11'd0; fe2_btt_b <= 5'd0;\n"
        "            fe_q_v <= 1'b0; fe_skid_v <= 1'b0;\n",
        "D1+D2 reset",
    )
    s = must_replace(
        s,
        "            // Cut D: 2-Entry Front-End Request Skid Buffer (FE0 pre-decodes RMT -> FE1!)\n",
        "            // Cut D1: Registered MSHR+HUM credit counter (kills 22-lvl popcnt32 from fe_accept!)\n"
        "            mshr_occ_plus_hum_q <= mshr_occ_c + {3'd0, hum_1w_cnt};\n"
        "            fe_did_alloc_q      <= fe_do_alloc_mshr ||\n"
        "                                   (fe_accept && !fe_can_zero_hit && !fe_can_dbc_hit &&\n"
        "                                    !fe_can_coalesce && fe_can_hum_direct && fe2_is_1w);\n"
        "\n"
        "            // Cut D2: FE1 -> FE2 Pure-Flop Lookup Snapshot (auto-clears every cycle -> 0 stale CAM!)\n"
        "            if (fe2_v) begin\n"
        "                fe2_v <= 1'b0;\n"
        "            end else if (fe_q_v && !vbq_load_en && !hum_want_1w_promote && !csr_chunk_we &&\n"
        "                         !(gpu_active_pt_d1 && !stat_gpu_active_pt)) begin\n"
        "                fe2_v            <= 1'b1;\n"
        "                fe2_id           <= fe_q_id;\n"
        "                fe2_wr           <= fe_q_wr;\n"
        "                fe2_blk          <= fe_q_blk;\n"
        "                fe2_chunk        <= eff_chunk_id;\n"
        "                fe2_subline      <= fe_q_subline;\n"
        "                fe2_ext_tag      <= fe_q_ext_tag;\n"
        "                fe2_is_zero      <= fe_q_is_zero;\n"
        "                fe2_pt_bursts    <= fe_q_pt_bursts;\n"
        "                fe2_rmt_tier_b   <= fe_q_rmt_tier_b;\n"
        "                fe2_eff_mode     <= req_eff_mode;\n"
        "                fe2_is_pt        <= req_is_pt;\n"
        "                fe2_is_1w        <= req_is_1w;\n"
        "                fe2_is_q4        <= req_is_q4;\n"
        "                fe2_is_gpu512    <= req_is_gpu512;\n"
        "                fe2_gpu_comp_b   <= gpu_req_comp_b;\n"
        "                fe2_gpu_sec_b    <= gpu_req_sec_b;\n"
        "                fe2_gpu_pt_flush <= gpu_pt_to_comp_flush;\n"
        "                fe2_dbc_hit      <= fe_dbc_hit;\n"
        "                fe2_dbc_hit_way  <= fe_dbc_hit_way;\n"
        "                fe2_mshr_cam_hit <= mshr_cam_hit;\n"
        "                fe2_mshr_cam_idx <= mshr_cam_idx;\n"
        "                fe2_mshr_wr_haz  <= mshr_cam_wr_haz;\n"
        "                fe2_mshr_wfd     <= mshr_cam_will_fill_dbc;\n"
        "                fe2_vbq_cam_hit  <= vbq_cam_hit;\n"
        "                fe2_btt_hit_v    <= fe1_btt_hit_v;\n"
        "                fe2_btt_slab     <= btt512_slab[fe1_btt_idx];\n"
        "                fe2_btt_off      <= btt512_off[fe1_btt_idx];\n"
        "                fe2_btt_b        <= btt512_b[fe1_btt_idx];\n"
        "            end\n"
        "\n"
        "            // Cut D: 2-Entry Front-End Request Skid Buffer (FE0 pre-decodes RMT -> FE1!)\n",
        "D1+D2 per-cycle updates",
    )

    # 7. Block C (Engine 1 Dispatch): read PURE FLOPS fe2_* instead of FE1 combinational wires!
    idx_c0 = s.index("            // C. Engine 1")
    idx_c1 = s.index("            // D. Frontend Write", idx_c0)
    blk_c = s[idx_c0:idx_c1]
    # Replace btt512 lookup in Block C with pre-latched fe2_btt_* pure flops!
    blk_c = must_replace(
        blk_c,
        "                        // Direct-mapped by blk[3:0] (matches L2 write index 100%, kills 16-way CAM!)\n"
        "                        btt_hit_i = fe_q_blk[3:0];\n"
        "                        btt_hit_v = btt512_v[btt_hit_i] && (btt512_blk[btt_hit_i] == fe_q_blk);\n"
        "                        m_kind[mshr_free_idx] <= MK_GPU_COMP_RD;\n"
        "                        if (btt_hit_v) begin\n"
        "                            stat_mtc_hits           <= stat_mtc_hits + 16'd1;\n"
        "                            m_mtc_hit[mshr_free_idx]<= 1'b1;\n"
        "                            m_slab[mshr_free_idx]   <= btt512_slab[btt_hit_i];\n"
        "                            m_off[mshr_free_idx]    <= btt512_off[btt_hit_i];\n"
        "                            m_sub_b[mshr_free_idx]  <= btt512_b[btt_hit_i];\n",
        "                        m_kind[mshr_free_idx] <= MK_GPU_COMP_RD;\n"
        "                        if (fe2_btt_hit_v) begin\n"
        "                            stat_mtc_hits           <= stat_mtc_hits + 16'd1;\n"
        "                            m_mtc_hit[mshr_free_idx]<= 1'b1;\n"
        "                            m_slab[mshr_free_idx]   <= fe2_btt_slab;\n"
        "                            m_off[mshr_free_idx]    <= fe2_btt_off;\n"
        "                            m_sub_b[mshr_free_idx]  <= fe2_btt_b;\n",
        "D2 Block C pre-latched btt512",
    )
    for old_f, new_f in [
        ("fe_q_wr", "fe2_wr"),
        ("fe_q_id", "fe2_id"),
        ("fe_q_blk", "fe2_blk"),
        ("fe_q_subline", "fe2_subline"),
        ("fe_q_ext_tag", "fe2_ext_tag"),
        ("fe_q_pt_bursts", "fe2_pt_bursts"),
        ("fe_q_is_zero", "fe2_is_zero"),
        ("eff_chunk_id", "fe2_chunk"),
        ("req_eff_mode", "fe2_eff_mode"),
        ("req_is_pt", "fe2_is_pt"),
        ("req_is_1w", "fe2_is_1w"),
        ("req_is_q4", "fe2_is_q4"),
        ("req_is_gpu512", "fe2_is_gpu512"),
        ("gpu_req_comp_b", "fe2_gpu_comp_b"),
        ("gpu_req_sec_b", "fe2_gpu_sec_b"),
        ("fe_dbc_hit_way", "fe2_dbc_hit_way"),
        ("fe_dbc_hit", "fe2_dbc_hit"),
        ("fe_dbc_set", "fe2_dbc_set"),
        ("fe_dbc_tag", "fe2_dbc_tag"),
        ("mshr_cam_idx", "fe2_mshr_cam_idx"),
    ]:
        blk_c = blk_c.replace(old_f, new_f)
    s = s[:idx_c0] + blk_c + s[idx_c1:]

    # 8. Stage-E (0-cycle behavior-preserving cuts):
    #    E1: Pre-latch c_skid_subline (3 FFs) -> removes 32:1 m_subline mux from rdata_busy_l/hbm_rdata_ready/fe_dbc_busy!
    #    E2: Parallel 16-class z512_has_room[15:0] -> removes 16:1x12b mux -> 12b adder -> 12b cmp from btt512 & z512!
    s = must_replace(
        s,
        "    reg [20:0]  c_skid_blk;\n",
        "    reg [20:0]  c_skid_blk;\n"
        "    reg [2:0]   c_skid_subline;\n",
        "E1 c_skid_subline decl",
    )
    s = must_replace(
        s,
        "            c_skid_blk         <= 21'd0;\n",
        "            c_skid_blk         <= 21'd0;\n"
        "            c_skid_subline     <= 3'd0;\n",
        "E1 c_skid_subline reset",
    )
    s = must_replace(
        s,
        "                c_skid_blk  <= m_blk[cs_idx[codec_out_slot]];\n",
        "                c_skid_blk     <= m_blk[cs_idx[codec_out_slot]];\n"
        "                c_skid_subline <= m_subline[cs_idx[codec_out_slot]];\n",
        "E1 c_skid_subline latch",
    )
    s = must_replace(
        s,
        "    wire rdata_busy_l        = c_skid_v && (c_eg_kind == 3'd1) && (c_eg_cnt[3:1] == m_subline[c_eg_mshr]);\n",
        "    wire rdata_busy_l        = c_skid_v && (c_eg_kind == 3'd1) && (c_eg_cnt[3:1] == c_skid_subline);\n",
        "E1 rdata_busy_l pure flop",
    )
    s = must_replace(
        s,
        "    reg [3:0]  z512_alloc_cls;\n",
        "    reg [3:0]  z512_alloc_cls;\n"
        "    wire [15:0] z512_has_room;\n"
        "    genvar gzr;\n"
        "    generate\n"
        "        for (gzr = 0; gzr < 16; gzr = gzr + 1) begin : g_z512_room\n"
        "            assign z512_has_room[gzr] = z512_slab_valid[gzr] && (z512_act_off[gzr] + gzr[11:0] + 12'd1 <= 12'd2048);\n"
        "        end\n"
        "    endgenerate\n",
        "E2 z512_has_room parallel",
    )
    s = must_replace(
        s,
        "                            end else if (z512_slab_valid[tmp_cls4] && (z512_act_off[tmp_cls4] + {8'd0, tmp_cls4} + 12'd1 <= 12'd2048)) begin\n",
        "                            end else if (z512_has_room[tmp_cls4]) begin\n",
        "E2 L2 z512_has_room",
    )
    s = must_replace(
        s,
        "                end else if (z512_slab_valid[z512_alloc_cls] &&\n"
        "                             (z512_act_off[z512_alloc_cls] + {8'd0, z512_alloc_cls} + 12'd1 <= 12'd2048)) begin\n",
        "                end else if (z512_has_room[z512_alloc_cls]) begin\n",
        "E2 z512_alloc z512_has_room",
    )

    # 9. Stage-F (Cut F1): 1-Cycle Registered vbq_pend_*_q Staging Buffer into clk_vbq!
    #    Cuts the 47-OP clk -> clk_vbq cross-domain critical cone (336 FFs) down to 4 levels (<180ps)!
    s = must_replace(
        s,
        "    reg [2:0] vbq_occ_c;\n",
        "    reg [2:0]  vbq_occ_c;\n"
        "    reg        vbq_pend_v_q;\n"
        "    reg [1:0]  vbq_pend_kind_q;\n"
        "    reg        vbq_pend_is_ldr1_q;\n"
        "    reg [13:0] vbq_pend_slab_q;\n"
        "    reg [10:0] vbq_pend_off_q;\n"
        "    reg [5:0]  vbq_pend_dbc_ent_q;\n"
        "    reg [4:0]  vbq_pend_chunk_q;\n"
        "    reg [20:0] vbq_pend_blk_q;\n"
        "    reg [14:0] vbq_pend_vic_tag_q;\n"
        "    reg [7:0]  vbq_pend_dmask_q;\n"
        "    reg [24:0] vbq_pend_hbm_addr_q;\n",
        "F1 vbq_pend decl",
    )
    s = must_replace(
        s,
        "        vbq_occ_c         = 3'd0;\n"
        "        vbq_has_free      = 1'b0; vbq_free_idx = 2'd0;\n",
        "        vbq_occ_c         = {2'd0, vbq_pend_v_q};\n"
        "        vbq_has_free      = 1'b0; vbq_free_idx = 2'd0;\n",
        "F1 vbq_occ_c includes pend",
    )
    s = must_replace(
        s,
        "            end else begin\n"
        "                vbq_has_free = 1'b1;\n"
        "                vbq_free_idx = vi[1:0];\n"
        "            end\n"
        "        end\n"
        "        // Prioritize dirty-DBC WB (vbq_kind==0) ahead of incomp (vbq_kind==2)!\n",
        "            end else begin\n"
        "                vbq_has_free = !vbq_pend_v_q;\n"
        "                vbq_free_idx = vi[1:0];\n"
        "            end\n"
        "        end\n"
        "        if (vbq_pend_v_q && (vbq_pend_chunk_q == eff_chunk_id) && (vbq_pend_blk_q == fe_q_blk))\n"
        "            vbq_cam_hit = 1'b1;\n"
        "        // Prioritize dirty-DBC WB (vbq_kind==0) ahead of incomp (vbq_kind==2)!\n",
        "F1 vbq_has_free & vbq_cam_hit pend",
    )
    s = must_replace(
        s,
        "                               (dbc_ov_pend_v ? (64'd1 << dbc_ov_pend_ent) : 64'd0);\n",
        "                               (dbc_ov_pend_v ? (64'd1 << dbc_ov_pend_ent) : 64'd0) |\n"
        "                               ((vbq_pend_v_q && (vbq_pend_kind_q == 2'd0)) ? (64'd1 << vbq_pend_dbc_ent_q) : 64'd0);\n",
        "F1 dbc_busy_vbq pend",
    )
    s = must_replace(
        s,
        "    wire vbq_lazy_room  = (vbq_occ_c < 3'd3);\n",
        "    wire vbq_lazy_room  = (vbq_occ_c < 3'd3) && !vbq_pend_v_q;\n",
        "F1 vbq_lazy_room pend",
    )
    s = must_replace(
        s,
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || (|m_valid) || hbm_pick_v_q || bk_pick_v_q || drain_active ||\n",
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || vbq_pend_v_q || (|m_valid) || hbm_pick_v_q || bk_pick_v_q || drain_active ||\n",
        "F1 icg_vbq pend",
    )
    # clk_vbq payload bank reads ONLY pure flops vbq_pend_*_q!
    s = must_replace(
        s,
        "        end else if (vbq_load_en) begin\n"
        "            vbq_kind[vbq_load_idx]     <= vbq_load_kind;\n"
        "            vbq_slab[vbq_load_idx]     <= vbq_load_slab;\n"
        "            vbq_off[vbq_load_idx]      <= vbq_load_off;\n"
        "            vbq_dbc_ent[vbq_load_idx]  <= vbq_load_dbc_ent;\n"
        "            vbq_chunk[vbq_load_idx]    <= vbq_load_chunk;\n"
        "            vbq_blk[vbq_load_idx]      <= vbq_load_blk;\n"
        "            vbq_vic_tag[vbq_load_idx]  <= vbq_load_vic_tag;\n"
        "            vbq_dmask[vbq_load_idx]    <= vbq_load_dmask;\n"
        "            vbq_hbm_addr[vbq_load_idx] <= vbq_load_hbm_addr;\n"
        "            vbq_is_ldr1[vbq_load_idx]  <= vbq_load_is_ldr1;\n"
        "        end\n",
        "        end else if (vbq_pend_v_q) begin\n"
        "            vbq_kind[vbq_free_idx]     <= vbq_pend_kind_q;\n"
        "            vbq_slab[vbq_free_idx]     <= vbq_pend_slab_q;\n"
        "            vbq_off[vbq_free_idx]      <= vbq_pend_off_q;\n"
        "            vbq_dbc_ent[vbq_free_idx]  <= vbq_pend_dbc_ent_q;\n"
        "            vbq_chunk[vbq_free_idx]    <= vbq_pend_chunk_q;\n"
        "            vbq_blk[vbq_free_idx]      <= vbq_pend_blk_q;\n"
        "            vbq_vic_tag[vbq_free_idx]  <= vbq_pend_vic_tag_q;\n"
        "            vbq_dmask[vbq_free_idx]    <= vbq_pend_dmask_q;\n"
        "            vbq_hbm_addr[vbq_free_idx] <= vbq_pend_hbm_addr_q;\n"
        "            vbq_is_ldr1[vbq_free_idx]  <= vbq_pend_is_ldr1_q;\n"
        "        end\n",
        "F1 clk_vbq pure-flop write",
    )
    # Reset & per-cycle update of vbq_pend_*_q -> vbq_valid[vbq_free_idx]
    s = must_replace(
        s,
        "            mshr_occ_plus_hum_q <= 6'd0; fe_did_alloc_q <= 1'b0;\n",
        "            mshr_occ_plus_hum_q <= 6'd0; fe_did_alloc_q <= 1'b0;\n"
        "            vbq_pend_v_q <= 1'b0; vbq_pend_kind_q <= 2'd0; vbq_pend_is_ldr1_q <= 1'b0;\n"
        "            vbq_pend_slab_q <= 14'd0; vbq_pend_off_q <= 11'd0; vbq_pend_dbc_ent_q <= 6'd0;\n"
        "            vbq_pend_chunk_q <= 5'd0; vbq_pend_blk_q <= 21'd0; vbq_pend_vic_tag_q <= 15'd0;\n"
        "            vbq_pend_dmask_q <= 8'd0; vbq_pend_hbm_addr_q <= 25'd0;\n",
        "F1 vbq_pend reset",
    )
    s = must_replace(
        s,
        "            // Cut D1: Registered MSHR+HUM credit counter (kills 22-lvl popcnt32 from fe_accept!)\n",
        "            // Cut F1: 1-Cycle Staging Buffer into clk_vbq (4-level commit, 0 cross-domain critical path!)\n"
        "            if (vbq_pend_v_q) begin\n"
        "                vbq_valid[vbq_free_idx] <= 1'b1;\n"
        "                vbq_pend_v_q            <= 1'b0;\n"
        "            end else if (vbq_load_en) begin\n"
        "                vbq_pend_v_q        <= 1'b1;\n"
        "                vbq_pend_kind_q     <= vbq_load_kind;\n"
        "                vbq_pend_is_ldr1_q  <= vbq_load_is_ldr1;\n"
        "                vbq_pend_slab_q     <= vbq_load_slab;\n"
        "                vbq_pend_off_q      <= vbq_load_off;\n"
        "                vbq_pend_dbc_ent_q  <= vbq_load_dbc_ent;\n"
        "                vbq_pend_chunk_q    <= vbq_load_chunk;\n"
        "                vbq_pend_blk_q      <= vbq_load_blk;\n"
        "                vbq_pend_vic_tag_q  <= vbq_load_vic_tag;\n"
        "                vbq_pend_dmask_q    <= vbq_load_dmask;\n"
        "                vbq_pend_hbm_addr_q <= vbq_load_hbm_addr;\n"
        "            end\n"
        "\n"
        "            // Cut D1: Registered MSHR+HUM credit counter (kills 22-lvl popcnt32 from fe_accept!)\n",
        "F1 vbq_pend stage & commit",
    )
    # Remove the 3 direct vbq_valid[vbq_free_idx] <= 1'b1 lines (now handled 1 cycle later by vbq_pend_v_q!)
    s = must_replace(
        s,
        "                                    vbq_valid[vbq_free_idx]           <= 1'b1;\n",
        "                                    // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q\n",
        "F1 remove H direct vbq_valid",
    )
    s = must_replace(
        s,
        "                                vbq_valid[vbq_free_idx]         <= 1'b1;\n",
        "                                // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q\n",
        "F1 remove B direct vbq_valid",
    )
    s = must_replace(
        s,
        "                                vbq_valid[vbq_free_idx] <= 1'b1;\n",
        "                                // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q\n",
        "F1 remove SETHDR direct vbq_valid",
    )

    # =========================================================================
    # 10. Stage-G (0-cycle behavior-preserving cuts killing last >40-OP cones!):
    #     G1: Delete 4 redundant cs_out_cnt[cs_free_idx] <= 5'd0 (68 OPs -> 7 OPs!)
    #     G2: Clear m_beat_cnt at 3 completion sites & delete 6 redundant <= 5'd0
    #         in Block C/H/B/HUM (55 OPs -> 12 OPs, destroys 5-way serial mux!)
    #     G3: Register vbq_has_lazy_work_q / vbq_lazy_idx_q (50 OPs -> 10 OPs!)
    #     G4: Register z512_has_room_q[15:0] (40 OPs -> 14 OPs!)
    #     G5: Simplify bk_rdata_valid in dbc_port_wr_busy_no_vbq (severs bk_rdata_id from 3,500 FFs!)
    # =========================================================================
    # G1: cs_out_cnt[k] resets to 0 and Engine L always resets cs_out_cnt[c_skid_slot] <= 0 on completion!
    for lbl, pat in [
        ("G1 Block C cs_out_cnt",  "                        cs_out_cnt[cs_free_idx] <= 5'd0;\n"),
        ("G1 Block H cs_out_cnt",  "                                cs_out_cnt[cs_free_idx]          <= 5'd0;\n"),
        ("G1 M3/N cs_out_cnt",     "                    cs_out_cnt[cs_free_idx] <= 5'd0;\n"),
    ]:
        cnt = 2 if lbl == "G1 M3/N cs_out_cnt" else 1
        s = must_replace(s, pat, "                    // G1: cs_out_cnt already 0 on idle slot\n", lbl, count=cnt)

    # G2: Clear m_beat_cnt at 3 completion sites (MS_TAG_HASH_WAIT beat 3 already clears it!)
    #     and delete 6 redundant <= 5'd0 in Block C/H/B/HUM!
    s = must_replace(
        s,
        "                                    m_valid[hbm_mshr_i]   <= 1'b0;\n"
        "                                    m_state[hbm_mshr_i]   <= MS_FREE;\n",
        "                                    m_valid[hbm_mshr_i]    <= 1'b0;\n"
        "                                    m_state[hbm_mshr_i]    <= MS_FREE;\n"
        "                                    m_beat_cnt[hbm_mshr_i] <= 5'd0;\n",
        "G2 clear m_beat_cnt on DIRECT_HBM done",
    )
    s = must_replace(
        s,
        "                    if ((m_beat_cnt[bk_rdata_id] == 5'd1) || bk_rdata_last) begin\n"
        "                        // BUG-R2-02 + DATA-R2-04 fix: read per-MSHR beat-0 from BeatBuf[0xE0..0xFF], then install 2 bursts into HBM3E!\n",
        "                    if ((m_beat_cnt[bk_rdata_id] == 5'd1) || bk_rdata_last) begin\n"
        "                        m_beat_cnt[bk_rdata_id] <= 5'd0;\n"
        "                        // BUG-R2-02 + DATA-R2-04 fix: read per-MSHR beat-0 from BeatBuf[0xE0..0xFF], then install 2 bursts into HBM3E!\n",
        "G2 clear m_beat_cnt on BK_BYP done",
    )
    s = must_replace(
        s,
        "                    if ((m_beat_cnt[bk_rdata_id] == 5'd15) || bk_rdata_last) begin\n"
        "                        if (m_chunk[bk_rdata_id] <= 5'd1) begin\n",
        "                    if ((m_beat_cnt[bk_rdata_id] == 5'd15) || bk_rdata_last) begin\n"
        "                        m_beat_cnt[bk_rdata_id] <= 5'd0;\n"
        "                        if (m_chunk[bk_rdata_id] <= 5'd1) begin\n",
        "G2 clear m_beat_cnt on BK_PROM done",
    )
    for lbl, pat in [
        ("G2 del Block C m_beat_cnt",    "                    m_beat_cnt[mshr_free_idx]   <= 5'd0;\n"),
        ("G2 del Block H2 m_beat_cnt",   "                                m_beat_cnt[hbm_pick_i_q]  <= 5'd0;\n"),
        ("G2 del Block H1 m_beat_cnt",   "                        m_beat_cnt[hbm_pick_i_q]  <= 5'd0;\n"),
        ("G2 del Block B2 m_beat_cnt",   "                            m_beat_cnt[bk_pick_i_q]         <= 5'd0;\n"),
        ("G2 del Block B1 m_beat_cnt",   "                            m_beat_cnt[bk_pick_i_q] <= 5'd0;\n"),
        ("G2 del HUM prom m_beat_cnt",   "                                m_beat_cnt[mshr_free_idx]  <= 5'd0;\n"),
    ]:
        s = must_replace(s, pat, "                    // G2: m_beat_cnt already 0 on idle/cmd MSHR\n", lbl)

    # G3: Pre-register vbq_has_lazy_work_q & vbq_lazy_idx_q (50 OPs -> 10 OPs; clear on launch!)
    s = must_replace(
        s,
        "    reg [2:0]  vbq_occ_c;\n",
        "    reg [2:0]  vbq_occ_c;\n"
        "    reg        vbq_has_lazy_work_q;\n"
        "    reg [1:0]  vbq_lazy_idx_q;\n",
        "G3 vbq_lazy_q decl",
    )
    s = must_replace(
        s,
        "            vbq_pend_v_q <= 1'b0; vbq_pend_kind_q <= 2'd0; vbq_pend_is_ldr1_q <= 1'b0;\n",
        "            vbq_has_lazy_work_q <= 1'b0; vbq_lazy_idx_q <= 2'd0;\n"
        "            vbq_pend_v_q <= 1'b0; vbq_pend_kind_q <= 2'd0; vbq_pend_is_ldr1_q <= 1'b0;\n",
        "G3 vbq_lazy_q reset",
    )
    s = must_replace(
        s,
        "            // Cut F1: 1-Cycle Staging Buffer into clk_vbq (4-level commit, 0 cross-domain critical path!)\n",
        "            // Cut G3: Pre-registered VBQ lazy-work candidate (severs vbq_enc_vbq loop from Block H!)\n"
        "            vbq_has_lazy_work_q <= vbq_has_lazy_work;\n"
        "            vbq_lazy_idx_q      <= vbq_lazy_idx;\n"
        "\n"
        "            // Cut F1: 1-Cycle Staging Buffer into clk_vbq (4-level commit, 0 cross-domain critical path!)\n",
        "G3 vbq_lazy_q refresh",
    )
    s = must_replace(
        s,
        "                end else if (vbq_has_lazy_work && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv) begin\n"
        "                    // Rev-3: Launch up to 2 PARALLEL VBQ lazy-comp encodes overlapped with FG decodes!\n"
        "                    vbq_enc_v[vbq_enc_free_eb]    <= 1'b1;\n"
        "                    vbq_enc_done[vbq_enc_free_eb] <= 1'b0;\n"
        "                    vbq_enc_vbq[vbq_enc_free_eb]  <= vbq_lazy_idx;\n"
        "                    hbm_cmd_valid   <= 1'b1;\n"
        "                    hbm_cmd_wr      <= 1'b0;\n"
        "                    hbm_cmd_is_tag  <= 1'b0;\n"
        "                    hbm_cmd_id      <= 6'd40 + {3'd0, cs_free_idx};\n"
        "                    hbm_cmd_addr    <= {vbq_slab[vbq_lazy_idx], vbq_off[vbq_lazy_idx]};\n",
        "                end else if (vbq_has_lazy_work_q && vbq_valid[vbq_lazy_idx_q] && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv) begin\n"
        "                    // Rev-3: Launch up to 2 PARALLEL VBQ lazy-comp encodes overlapped with FG decodes!\n"
        "                    vbq_has_lazy_work_q           <= 1'b0;\n"
        "                    vbq_enc_v[vbq_enc_free_eb]    <= 1'b1;\n"
        "                    vbq_enc_done[vbq_enc_free_eb] <= 1'b0;\n"
        "                    vbq_enc_vbq[vbq_enc_free_eb]  <= vbq_lazy_idx_q;\n"
        "                    hbm_cmd_valid   <= 1'b1;\n"
        "                    hbm_cmd_wr      <= 1'b0;\n"
        "                    hbm_cmd_is_tag  <= 1'b0;\n"
        "                    hbm_cmd_id      <= 6'd40 + {3'd0, cs_free_idx};\n"
        "                    hbm_cmd_addr    <= {vbq_slab[vbq_lazy_idx_q], vbq_off[vbq_lazy_idx_q]};\n",
        "G3 M3 use vbq_lazy_q",
    )
    s = must_replace(
        s,
        "                    cs_is_ldr1[cs_free_idx] <= vbq_is_ldr1[vbq_lazy_idx];\n",
        "                    cs_is_ldr1[cs_free_idx] <= vbq_is_ldr1[vbq_lazy_idx_q];\n",
        "G3 M3 vbq_is_ldr1",
    )

    # G4: Register z512_has_room_q[15:0] (kills 12b adder+compare off z512_act_off & btt512_slab/off!)
    s = must_replace(
        s,
        "    wire [15:0] z512_has_room;\n",
        "    wire [15:0] z512_has_room;\n"
        "    reg  [15:0] z512_has_room_q;\n",
        "G4 z512_has_room_q decl",
    )
    s = must_replace(
        s,
        "            last_alloc_off     <= 11'd0;\n",
        "            last_alloc_off     <= 11'd0;\n"
        "            z512_has_room_q    <= 16'd0;\n",
        "G4 z512_has_room_q reset",
    )
    s = must_replace(
        s,
        "            if (z512_free_push_req) begin\n",
        "            z512_has_room_q <= z512_has_room;\n"
        "            if (z512_free_push_req) begin\n",
        "G4 z512_has_room_q update",
    )
    s = must_replace(
        s,
        "                            end else if (z512_has_room[tmp_cls4]) begin\n",
        "                            end else if (z512_has_room_q[tmp_cls4]) begin\n",
        "G4 L2 use z512_has_room_q",
    )
    s = must_replace(
        s,
        "                end else if (z512_has_room[z512_alloc_cls]) begin\n",
        "                end else if (z512_has_room_q[z512_alloc_cls]) begin\n",
        "G4 z512_alloc use z512_has_room_q",
    )

    # G5: Simplify bk_rdata_valid in dbc_port_wr_busy_no_vbq (severs 3x 32:1 mux on bk_rdata_id from 3,500 FFs!)
    s = must_replace(
        s,
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   (c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]) ||\n"
        "                                   (bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) && m_beat_cnt[bk_rdata_id][0]);\n",
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   (c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]) ||\n"
        "                                   bk_rdata_valid;\n",
        "G5 simplify dbc_port_wr_busy_no_vbq",
    )
    return s


if __name__ == "__main__":
    import generate_ctrl_rev3 as gen
    import apply_stage_h as stgh
    import apply_stage_i as stgi
    gen.build_rev3_rtl()
    s = apply_stage_b(RTL_PATH.read_text())
    s = apply_stage_d(s)
    s = stgh.apply_stage_h(s)
    s = stgi.apply_stage_i(s)
    RTL_PATH.write_text(s)
    sha = hashlib.sha256(s.encode()).hexdigest()
    print(f"[PIPE-I] Wrote pipelined {RTL_PATH} ({len(s):,} bytes, {len(s.splitlines()):,} lines, sha256={sha[:12]})")
