#!/usr/bin/env python3
"""
Stage-H RTL Timing Closure Pass for pc_hbm3e_ctrl_rev3.v:
Closes ALL remaining >150-OP cones (318 -> <=110 raw AIG OPs) to hit >=1.32 GHz TT
(>=1.00 GHz 4.8-sigma Sync IS) @ 0.70V MIXED_LVT_SLVT:
  H1: 2-entry pure-flop skids on hbm_rdata (hbm_rq/hbm_rskid) & bk_rdata (bk_rq/bk_rskid)
      -> 2-gate hbm_rdata_ready & bk_rdata_ready; eliminates 210ps input delay!
  H2: Pre-latched c_skid fields (c_skid_cnt/is_k1/is_bufwr/dbc_ent/wr/chunk/req_id)
      -> kills 8:1 cs_out_cnt & 32:1 m_* muxes off c_skid_slot!
  H3: Pre-registered vbq_has_work_q / dwell_expired_q / drain_cand_*_q, unchained drain start,
      inv_mlp_q8_q snapshot, and 3-stage split of rf_stage 7 -> 7/8/9!
  H4: Flat rd_want_* tree + Parallel Bitmask / 1-Hot Updates for monolithic multi-writer regs:
      dbc_set_cooldown[15:0], dbc_v[63:0], dbc_d[63:0], m_valid[31:0],
      cs_v[7:0], cs_is_ldr1[7:0], buf_sram_{ce,we,addr,wdata},
      dbc0/1_sram_{ce,we,addr,wdata}, hbm_wdata_{valid,data,last}, rf_acc_*_q!
"""


def must_replace(s: str, old: str, new: str, label: str) -> str:
    cnt = s.count(old)
    if cnt != 1:
        raise RuntimeError(f"[STAGE-H FAIL] {label}: expected 1 occurrence, found {cnt}")
    return s.replace(old, new, 1)


def replace_section(s: str, start_anchor: str, end_anchor: str, new_fn, label: str) -> str:
    i0 = s.index(start_anchor)
    i1 = s.index(end_anchor, i0)
    sec = s[i0:i1]
    new_sec = new_fn(sec)
    if new_sec == sec:
        raise RuntimeError(f"[STAGE-H FAIL] {label}: section unchanged")
    return s[:i0] + new_sec + s[i1:]


def apply_stage_h(s: str) -> str:
    # =========================================================================
    # H3a: Widen rf_stage 3b -> 4b, snapshot inv_mlp_q8_q, split Stage 7 -> 7/8/9
    # =========================================================================
    s = must_replace(
        s,
        "    reg [2:0]  rf_stage;\n",
        "    reg [3:0]  rf_stage;\n"
        "    reg [7:0]  inv_mlp_q8_q;\n"
        "    reg        rf_over_db_q;\n"
        "    reg [4:0]  rf_step_q;\n"
        "    reg        rf_thrash_hi_q;\n"
        "    reg        rf_thrash_lo_q;\n"
        "    reg        rf_did_thrash_q;\n",
        "H3a rf_stage decl",
    )
    s = must_replace(
        s,
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 3'd0) || (gpu_eval_st != 2'd0) ||\n",
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 4'd0) || (gpu_eval_st != 2'd0) ||\n",
        "H3a icg_q4_en_q",
    )
    s = must_replace(
        s,
        "            rf_stage         <= 3'd0;\n",
        "            rf_stage         <= 4'd0;\n"
        "            inv_mlp_q8_q     <= 8'd255;\n"
        "            rf_over_db_q     <= 1'b0;\n"
        "            rf_step_q        <= 5'd0;\n"
        "            rf_thrash_hi_q   <= 1'b0;\n"
        "            rf_thrash_lo_q   <= 1'b0;\n"
        "            rf_did_thrash_q  <= 1'b0;\n",
        "H3a rf_stage reset",
    )
    s = must_replace(
        s,
        "            if (rf_stage == 3'd0) begin\n",
        "            if (rf_stage == 4'd0) begin\n",
        "H3a rf_stage 0",
    )
    s = must_replace(
        s,
        "                    ldr_cod_cyc <= 22'd0;\n"
        "                    rf_stage    <= 3'd1;\n"
        "                end\n"
        "            end else if (rf_stage == 3'd1) begin\n"
        "                // Stage 1 -> 2: Split 11x10 / 11x8 half-multipliers (<=15 lvls!)\n"
        "                rf_lat0_lo <= {2'd0, rf_lat_s[0][10:0] * inv_mlp_q8};\n"
        "                rf_lat0_hi <= {2'd0, rf_lat_s[0][21:11] * inv_mlp_q8};\n"
        "                rf_hbm0_lo <= {2'd0, rf_hbm_s[0][10:0] * eff_hbm_inv};\n"
        "                rf_hbm0_hi <= {2'd0, rf_hbm_s[0][21:11] * eff_hbm_inv};\n"
        "                rf_bk0_lo  <= rf_bk_s[0][10:0]  * eff_bk_inv;\n"
        "                rf_bk0_hi  <= rf_bk_s[0][21:11] * eff_bk_inv;\n"
        "                rf_lat1_lo <= {2'd0, rf_lat_s[1][10:0] * inv_mlp_q8};\n"
        "                rf_lat1_hi <= {2'd0, rf_lat_s[1][21:11] * inv_mlp_q8};\n"
        "                rf_hbm1_lo <= {2'd0, rf_hbm_s[1][10:0] * eff_hbm_inv};\n"
        "                rf_hbm1_hi <= {2'd0, rf_hbm_s[1][21:11] * eff_hbm_inv};\n"
        "                rf_bk1_lo  <= rf_bk_s[1][10:0]  * eff_bk_inv;\n"
        "                rf_bk1_hi  <= rf_bk_s[1][21:11] * eff_bk_inv;\n"
        "                rf_stage   <= 3'd2;\n"
        "            end else if (rf_stage == 3'd2) begin\n",
        "                    ldr_cod_cyc  <= 22'd0;\n"
        "                    inv_mlp_q8_q <= inv_mlp_q8;\n"
        "                    rf_stage     <= 4'd1;\n"
        "                end\n"
        "            end else if (rf_stage == 4'd1) begin\n"
        "                // Stage 1 -> 2: Split 11x10 / 11x8 half-multipliers (<=15 lvls, registered inv_mlp_q8_q!)\n"
        "                rf_lat0_lo <= {2'd0, rf_lat_s[0][10:0] * inv_mlp_q8_q};\n"
        "                rf_lat0_hi <= {2'd0, rf_lat_s[0][21:11] * inv_mlp_q8_q};\n"
        "                rf_hbm0_lo <= {2'd0, rf_hbm_s[0][10:0] * eff_hbm_inv};\n"
        "                rf_hbm0_hi <= {2'd0, rf_hbm_s[0][21:11] * eff_hbm_inv};\n"
        "                rf_bk0_lo  <= rf_bk_s[0][10:0]  * eff_bk_inv;\n"
        "                rf_bk0_hi  <= rf_bk_s[0][21:11] * eff_bk_inv;\n"
        "                rf_lat1_lo <= {2'd0, rf_lat_s[1][10:0] * inv_mlp_q8_q};\n"
        "                rf_lat1_hi <= {2'd0, rf_lat_s[1][21:11] * inv_mlp_q8_q};\n"
        "                rf_hbm1_lo <= {2'd0, rf_hbm_s[1][10:0] * eff_hbm_inv};\n"
        "                rf_hbm1_hi <= {2'd0, rf_hbm_s[1][21:11] * eff_hbm_inv};\n"
        "                rf_bk1_lo  <= rf_bk_s[1][10:0]  * eff_bk_inv;\n"
        "                rf_bk1_hi  <= rf_bk_s[1][21:11] * eff_bk_inv;\n"
        "                rf_stage   <= 4'd2;\n"
        "            end else if (rf_stage == 4'd2) begin\n",
        "H3a rf_stage 1-2",
    )
    s = must_replace(
        s,
        "                rf_stage  <= 3'd3;\n"
        "            end else if (rf_stage == 3'd3) begin\n"
        "                // Stage 3 -> 4: Balanced 4-Wall max\n"
        "                rf_cost0_q <= max_c0_s2;\n"
        "                rf_cost1_q <= max_c1_s2;\n"
        "                rf_stage   <= 3'd4;\n"
        "            end else if (rf_stage == 3'd4) begin\n"
        "                // Stage 4 -> 5: Split 16x9 cross-multiply cost0*cnt1 vs cost1*cnt0 (<=16 lvls!)\n"
        "                rf_c0_lo_q <= rf_cost0_q[15:0]  * rf_cnt_s[1];\n"
        "                rf_c0_hi_q <= rf_cost0_q[31:16] * rf_cnt_s[1];\n"
        "                rf_c1_lo_q <= rf_cost1_q[15:0]  * rf_cnt_s[0];\n"
        "                rf_c1_hi_q <= rf_cost1_q[31:16] * rf_cnt_s[0];\n"
        "                rf_stage   <= 3'd5;\n"
        "            end else if (rf_stage == 3'd5) begin\n"
        "                // Stage 5 -> 6: Recombine 41-bit normalized costs\n"
        "                rf_c0_norm_q <= {rf_c0_hi_q, 16'd0} + {16'd0, rf_c0_lo_q};\n"
        "                rf_c1_norm_q <= {rf_c1_hi_q, 16'd0} + {16'd0, rf_c1_lo_q};\n"
        "                rf_stage     <= 3'd6;\n"
        "            end else if (rf_stage == 3'd6) begin\n"
        "                // Stage 6 -> 7: 41-bit compare & diff\n"
        "                if (rf_c0_norm_q > rf_c1_norm_q) begin\n"
        "                    rf_q4_wins_q <= 1'b1;\n"
        "                    rf_diff_q    <= rf_c0_norm_q - rf_c1_norm_q;\n"
        "                    rf_maxc_q    <= rf_c0_norm_q;\n"
        "                end else begin\n"
        "                    rf_q4_wins_q <= 1'b0;\n"
        "                    rf_diff_q    <= rf_c1_norm_q - rf_c0_norm_q;\n"
        "                    rf_maxc_q    <= rf_c1_norm_q;\n"
        "                end\n"
        "                rf_stage <= 3'd7;\n"
        "            end else begin\n"
        "                // Stage 7 -> 0: Deadband + PSEL + 81.25% thrashing escape + mode vote update\n"
        "                begin : p_psel_upd\n"
        "                    reg [8:0] nxt_psel;\n"
        "                    nxt_psel = stat_psel_mode;\n"
        "                    if (rf_over_db) begin\n"
        "                        if (rf_q4_wins_q) begin\n"
        "                            if (stat_psel_mode + {4'd0, rf_step} >= 9'd511) nxt_psel = 9'd511;\n"
        "                            else nxt_psel = stat_psel_mode + {4'd0, rf_step};\n"
        "                        end else begin\n"
        "                            if (stat_psel_mode <= {4'd0, rf_step}) nxt_psel = 9'd0;\n"
        "                            else nxt_psel = stat_psel_mode - {4'd0, rf_step};\n"
        "                        end\n"
        "                    end\n"
        "                    if (rev3_adaptive_en) begin\n"
        "                        if (!rev3_thrash_probe) begin\n"
        "                            if ((rf_miss_s[0] >= (rf_cnt_s[0] - (rf_cnt_s[0] >> 3) - (rf_cnt_s[0] >> 4))) &&\n"
        "                                (rf_miss_s[1] >= (rf_cnt_s[1] - (rf_cnt_s[1] >> 3) - (rf_cnt_s[1] >> 4)))) begin\n"
        "                                rev3_thrash_probe <= 1'b1;\n"
        "                                stat_psel_mode    <= 9'd256;\n"
        "                                stat_target_mode  <= DC_Q4_UNCOMP;\n"
        "                                rev3_decided      <= 1'b1;\n"
        "                            end else begin\n"
        "                                stat_psel_mode <= nxt_psel;\n"
        "                                if (nxt_psel >= psel_hi_thr) begin\n"
        "                                    stat_target_mode <= DC_Q4_512B;\n"
        "                                    rev3_decided     <= 1'b1;\n"
        "                                end else if (nxt_psel <= psel_lo_thr) begin\n"
        "                                    stat_target_mode <= DC_Q4_UNCOMP;\n"
        "                                    rev3_decided     <= 1'b1;\n"
        "                                end\n"
        "                            end\n"
        "                        end else begin\n"
        "                            if (rf_miss_s[1] < (rf_cnt_s[1] >> 1)) begin\n"
        "                                rev3_thrash_probe <= 1'b0;\n"
        "                                stat_psel_mode    <= 9'd256;\n"
        "                                stat_target_mode  <= DC_Q4_UNCOMP;\n"
        "                                rev3_decided      <= 1'b1;\n"
        "                            end else begin\n"
        "                                stat_psel_mode <= nxt_psel;\n"
        "                                if (nxt_psel >= psel_hi_thr) begin\n"
        "                                    stat_target_mode <= DC_Q4_UNCOMP;\n"
        "                                    rev3_decided     <= 1'b1;\n"
        "                                end else if (nxt_psel <= psel_lo_thr) begin\n"
        "                                    stat_target_mode <= DC_1W_64B;\n"
        "                                    rev3_decided     <= 1'b1;\n"
        "                                end\n"
        "                            end\n"
        "                        end\n"
        "                    end else begin\n"
        "                        stat_psel_mode <= nxt_psel;\n"
        "                        if (nxt_psel >= psel_hi_thr)      stat_target_mode <= DC_Q4_512B;\n"
        "                        else if (nxt_psel <= psel_lo_thr) stat_target_mode <= DC_1W_64B;\n"
        "                    end\n"
        "                end\n"
        "                rf_stage <= 3'd0;\n"
        "            end\n",
        "                rf_stage  <= 4'd3;\n"
        "            end else if (rf_stage == 4'd3) begin\n"
        "                // Stage 3 -> 4: Balanced 4-Wall max\n"
        "                rf_cost0_q <= max_c0_s2;\n"
        "                rf_cost1_q <= max_c1_s2;\n"
        "                rf_stage   <= 4'd4;\n"
        "            end else if (rf_stage == 4'd4) begin\n"
        "                // Stage 4 -> 5: Split 16x9 cross-multiply cost0*cnt1 vs cost1*cnt0 (<=16 lvls!)\n"
        "                rf_c0_lo_q <= rf_cost0_q[15:0]  * rf_cnt_s[1];\n"
        "                rf_c0_hi_q <= rf_cost0_q[31:16] * rf_cnt_s[1];\n"
        "                rf_c1_lo_q <= rf_cost1_q[15:0]  * rf_cnt_s[0];\n"
        "                rf_c1_hi_q <= rf_cost1_q[31:16] * rf_cnt_s[0];\n"
        "                rf_stage   <= 4'd5;\n"
        "            end else if (rf_stage == 4'd5) begin\n"
        "                // Stage 5 -> 6: Recombine 41-bit normalized costs\n"
        "                rf_c0_norm_q <= {rf_c0_hi_q, 16'd0} + {16'd0, rf_c0_lo_q};\n"
        "                rf_c1_norm_q <= {rf_c1_hi_q, 16'd0} + {16'd0, rf_c1_lo_q};\n"
        "                rf_stage     <= 4'd6;\n"
        "            end else if (rf_stage == 4'd6) begin\n"
        "                // Stage 6 -> 7: 41-bit compare & diff\n"
        "                if (rf_c0_norm_q > rf_c1_norm_q) begin\n"
        "                    rf_q4_wins_q <= 1'b1;\n"
        "                    rf_diff_q    <= rf_c0_norm_q - rf_c1_norm_q;\n"
        "                    rf_maxc_q    <= rf_c0_norm_q;\n"
        "                end else begin\n"
        "                    rf_q4_wins_q <= 1'b0;\n"
        "                    rf_diff_q    <= rf_c1_norm_q - rf_c0_norm_q;\n"
        "                    rf_maxc_q    <= rf_c1_norm_q;\n"
        "                end\n"
        "                rf_stage <= 4'd7;\n"
        "            end else if (rf_stage == 4'd7) begin\n"
        "                // Stage 7 -> 8 (H3a): Latch deadband/step & 81.25% thrashing predicates\n"
        "                rf_over_db_q   <= rf_over_db;\n"
        "                rf_step_q      <= rf_step;\n"
        "                rf_thrash_hi_q <= (rf_miss_s[0] >= (rf_cnt_s[0] - (rf_cnt_s[0] >> 3) - (rf_cnt_s[0] >> 4))) &&\n"
        "                                  (rf_miss_s[1] >= (rf_cnt_s[1] - (rf_cnt_s[1] >> 3) - (rf_cnt_s[1] >> 4)));\n"
        "                rf_thrash_lo_q <= (rf_miss_s[1] < (rf_cnt_s[1] >> 1));\n"
        "                rf_stage       <= 4'd8;\n"
        "            end else if (rf_stage == 4'd8) begin\n"
        "                // Stage 8 -> 9 (H3a): Update stat_psel_mode & thrash state (<=10 lvls!)\n"
        "                rf_did_thrash_q <= 1'b0;\n"
        "                if (rev3_adaptive_en && !rev3_thrash_probe && rf_thrash_hi_q) begin\n"
        "                    rev3_thrash_probe <= 1'b1;\n"
        "                    stat_psel_mode    <= 9'd256;\n"
        "                    stat_target_mode  <= DC_Q4_UNCOMP;\n"
        "                    rev3_decided      <= 1'b1;\n"
        "                    rf_did_thrash_q   <= 1'b1;\n"
        "                end else if (rev3_adaptive_en && rev3_thrash_probe && rf_thrash_lo_q) begin\n"
        "                    rev3_thrash_probe <= 1'b0;\n"
        "                    stat_psel_mode    <= 9'd256;\n"
        "                    stat_target_mode  <= DC_Q4_UNCOMP;\n"
        "                    rev3_decided      <= 1'b1;\n"
        "                    rf_did_thrash_q   <= 1'b1;\n"
        "                end else if (rf_over_db_q) begin\n"
        "                    if (rf_q4_wins_q) begin\n"
        "                        if (stat_psel_mode + {4'd0, rf_step_q} >= 9'd511) stat_psel_mode <= 9'd511;\n"
        "                        else stat_psel_mode <= stat_psel_mode + {4'd0, rf_step_q};\n"
        "                    end else begin\n"
        "                        if (stat_psel_mode <= {4'd0, rf_step_q}) stat_psel_mode <= 9'd0;\n"
        "                        else stat_psel_mode <= stat_psel_mode - {4'd0, rf_step_q};\n"
        "                    end\n"
        "                end\n"
        "                rf_stage <= 4'd9;\n"
        "            end else begin\n"
        "                // Stage 9 -> 0 (H3a): Compare updated stat_psel_mode vs thresholds (<=8 lvls!)\n"
        "                if (!rf_did_thrash_q) begin\n"
        "                    if (rev3_adaptive_en) begin\n"
        "                        if (!rev3_thrash_probe) begin\n"
        "                            if (stat_psel_mode >= psel_hi_thr) begin\n"
        "                                stat_target_mode <= DC_Q4_512B;\n"
        "                                rev3_decided     <= 1'b1;\n"
        "                            end else if (stat_psel_mode <= psel_lo_thr) begin\n"
        "                                stat_target_mode <= DC_Q4_UNCOMP;\n"
        "                                rev3_decided     <= 1'b1;\n"
        "                            end\n"
        "                        end else begin\n"
        "                            if (stat_psel_mode >= psel_hi_thr) begin\n"
        "                                stat_target_mode <= DC_Q4_UNCOMP;\n"
        "                                rev3_decided     <= 1'b1;\n"
        "                            end else if (stat_psel_mode <= psel_lo_thr) begin\n"
        "                                stat_target_mode <= DC_1W_64B;\n"
        "                                rev3_decided     <= 1'b1;\n"
        "                            end\n"
        "                        end\n"
        "                    end else begin\n"
        "                        if (stat_psel_mode >= psel_hi_thr)      stat_target_mode <= DC_Q4_512B;\n"
        "                        else if (stat_psel_mode <= psel_lo_thr) stat_target_mode <= DC_1W_64B;\n"
        "                    end\n"
        "                end\n"
        "                rf_stage <= 4'd0;\n"
        "            end\n",
        "H3a rf_stage 3-9 split",
    )

    # =========================================================================
    # H2: Pre-latched c_skid fields (c_skid_cnt, is_k1, is_bufwr, dbc_ent, wr, chunk, req_id)
    # =========================================================================
    s = must_replace(
        s,
        "    reg [20:0]  c_skid_blk;\n"
        "    reg [2:0]   c_skid_subline;\n",
        "    reg [20:0]  c_skid_blk;\n"
        "    reg [2:0]   c_skid_subline;\n"
        "    reg [4:0]   c_skid_cnt;\n"
        "    reg         c_skid_is_k1;\n"
        "    reg         c_skid_is_bufwr;\n"
        "    reg [5:0]   c_skid_dbc_ent;\n"
        "    reg         c_skid_wr;\n"
        "    reg [4:0]   c_skid_chunk;\n"
        "    reg [5:0]   c_skid_req_id;\n",
        "H2 c_skid decls",
    )
    s = must_replace(
        s,
        "    wire [4:0]          c_eg_cnt      = cs_out_cnt[c_skid_slot];\n",
        "    wire [4:0]          c_eg_cnt      = c_skid_cnt;\n",
        "H2 c_eg_cnt pure flop",
    )
    s = must_replace(
        s,
        "            c_skid_blk         <= 21'd0;\n"
        "            c_skid_subline     <= 3'd0;\n",
        "            c_skid_blk         <= 21'd0;\n"
        "            c_skid_subline     <= 3'd0;\n"
        "            c_skid_cnt         <= 5'd0;\n"
        "            c_skid_is_k1       <= 1'b0;\n"
        "            c_skid_is_bufwr    <= 1'b0;\n"
        "            c_skid_dbc_ent     <= 6'd0;\n"
        "            c_skid_wr          <= 1'b0;\n"
        "            c_skid_chunk       <= 5'd0;\n"
        "            c_skid_req_id      <= 6'd0;\n",
        "H2 c_skid reset",
    )
    s = must_replace(
        s,
        "                c_skid_blk     <= m_blk[cs_idx[codec_out_slot]];\n"
        "                c_skid_subline <= m_subline[cs_idx[codec_out_slot]];\n"
        "            end else if (c_skid_v) begin\n"
        "                c_skid_v    <= 1'b0;\n"
        "                c_skid_done <= 1'b0;\n",
        "                c_skid_blk      <= m_blk[cs_idx[codec_out_slot]];\n"
        "                c_skid_subline  <= m_subline[cs_idx[codec_out_slot]];\n"
        "                c_skid_cnt      <= (c_skid_v && (codec_out_slot == c_skid_slot)) ?\n"
        "                                   ((c_skid_done || (c_skid_cnt >= 5'd15)) ? 5'd0 : (c_skid_cnt + 5'd1)) :\n"
        "                                   cs_out_cnt[codec_out_slot];\n"
        "                c_skid_is_k1    <= (cs_kind[codec_out_slot] == 3'd1);\n"
        "                c_skid_is_bufwr <= (cs_kind[codec_out_slot] == 3'd2) ||\n"
        "                                   (cs_kind[codec_out_slot] == 3'd3) ||\n"
        "                                   (cs_kind[codec_out_slot] == 3'd4);\n"
        "                c_skid_dbc_ent  <= m_dbc_entry[cs_idx[codec_out_slot]];\n"
        "                c_skid_wr       <= m_wr[cs_idx[codec_out_slot]];\n"
        "                c_skid_chunk    <= m_chunk[cs_idx[codec_out_slot]];\n"
        "                c_skid_req_id   <= m_req_id[cs_idx[codec_out_slot]];\n"
        "            end else if (c_skid_v) begin\n"
        "                c_skid_v        <= 1'b0;\n"
        "                c_skid_done     <= 1'b0;\n"
        "                c_skid_is_k1    <= 1'b0;\n"
        "                c_skid_is_bufwr <= 1'b0;\n",
        "H2 c_skid latch",
    )
    s = must_replace(
        s,
        "    wire buf_wr_codec     = c_skid_v && ((c_eg_kind == 3'd2) || (c_eg_kind == 3'd3) || (c_eg_kind == 3'd4));\n",
        "    wire buf_wr_codec     = c_skid_v && c_skid_is_bufwr;\n",
        "H2 buf_wr_codec",
    )
    s = must_replace(
        s,
        "    wire rdata_busy_l        = c_skid_v && (c_eg_kind == 3'd1) && (c_eg_cnt[3:1] == c_skid_subline);\n",
        "    wire rdata_busy_l        = c_skid_v && c_skid_is_k1 && (c_skid_cnt[3:1] == c_skid_subline);\n",
        "H2 rdata_busy_l",
    )
    s = must_replace(
        s,
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   (c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]) ||\n"
        "                                   bk_rdata_valid;\n",
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]) ||\n"
        "                                   bk_rq_v;\n",
        "H2/H1 dbc_port_wr_busy_no_vbq",
    )
    s = must_replace(
        s,
        "    wire l1_ov_req         = c_skid_v && (c_eg_kind == 3'd1) && ((c_eg_cnt == 5'd15) || c_skid_done) &&\n"
        "                             m_wr[c_eg_mshr];\n",
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n",
        "H2 l1_ov_req",
    )
    s = must_replace(
        s,
        "                if (!(c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0])) begin\n",
        "                if (!(c_skid_v && c_skid_is_k1 && c_skid_cnt[0])) begin\n",
        "H2 M0a check",
    )
    s = must_replace(
        s,
        "                        !(c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]) &&\n"
        "                        !(bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) && m_beat_cnt[bk_rdata_id][0])) begin\n",
        "                        !(c_skid_v && c_skid_is_k1 && c_skid_cnt[0]) &&\n"
        "                        !bk_rq_v) begin\n",
        "H2/H1 M2 check",
    )
    # Use pre-latched c_skid_dbc_ent / c_skid_wr / c_skid_chunk / c_skid_req_id inside Block L1
    s = must_replace(
        s,
        "                if (c_eg_kind == 3'd1) begin\n"
        "                    if (!c_eg_cnt[0]) begin\n"
        "                        dbc_fill_even_q <= c_skid_d;\n"
        "                    end else begin\n"
        "                        dbc0_sram_ce    <= 1'b1;\n"
        "                        dbc0_sram_we    <= 1'b1;\n"
        "                        dbc0_sram_addr  <= {m_dbc_entry[c_eg_mshr], c_eg_cnt[3:1]};\n"
        "                        dbc0_data_wdata <= dbc_fill_even_q;\n"
        "                        dbc1_sram_ce    <= 1'b1;\n"
        "                        dbc1_sram_we    <= 1'b1;\n"
        "                        dbc1_sram_addr  <= {m_dbc_entry[c_eg_mshr], c_eg_cnt[3:1]};\n"
        "                        dbc1_data_wdata <= c_skid_d;\n"
        "                    end\n"
        "                    if (c_eg_cnt[3:1] == m_subline[c_eg_mshr]) begin\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= c_skid_d;\n"
        "                        host_rdata_last  <= c_eg_cnt[0];\n"
        "                        host_rdata_id    <= m_req_id[c_eg_mshr];\n"
        "                        if (c_eg_cnt[0]) begin\n"
        "                            stat_cwf_serves       <= stat_cwf_serves + 16'd1;\n"
        "                            if (!rp_v[4]) begin\n"
        "                                rp_v[4]           <= 1'b1;\n"
        "                                rp_pkt[4]         <= pack_resp(\n"
        "                                    m_req_id[c_eg_mshr], m_wr[c_eg_mshr], m_mode[c_eg_mshr],\n"
        "                                    1'b0, 1'b0, m_mtc_hit[c_eg_mshr], 1'b0, 1'b0, {3'd0, m_sub_b[c_eg_mshr]},\n"
        "                                    1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                            end else begin\n"
        "                                rp_v[7]           <= 1'b1;\n"
        "                                rp_pkt[7]         <= pack_resp(\n"
        "                                    m_req_id[c_eg_mshr], m_wr[c_eg_mshr], m_mode[c_eg_mshr],\n"
        "                                    1'b0, 1'b0, m_mtc_hit[c_eg_mshr], 1'b0, 1'b0, {3'd0, m_sub_b[c_eg_mshr]},\n"
        "                                    1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                            end\n"
        "                        end\n"
        "                    end\n"
        "                    if ((c_eg_cnt == 5'd15) || c_skid_done) begin\n"
        "                        if (cfg_dramcache_en && cfg_gpu_flat_mode && (m_mode[c_eg_mshr] == DC_GPU_512B)) begin\n"
        "                            gpu_acc_en_q      <= 1'b1;\n"
        "                            gpu_acc_dbc_hit_q <= 1'b0;\n"
        "                            gpu_acc_wr_q      <= 1'b0;\n"
        "                            gpu_acc_c2d_q     <= 1'b0;\n"
        "                            gpu_acc_comp_b_q  <= m_sub_b[c_eg_mshr];\n"
        "                            gpu_acc_sec_b_q   <= m_sec_b[c_eg_mshr];\n"
        "                        end\n"
        "                        if (m_chunk[c_eg_mshr] <= 5'd1) begin\n"
        "                            rf_acc_en_q  <= 1'b1;\n"
        "                            rf_acc_ch_q  <= m_chunk[c_eg_mshr][0];\n"
        "                            rf_acc_lat_q <= (rf_cyc_cnt - m_issue_cyc[c_eg_mshr]);\n"
        "                            rf_acc_miss_q<= 1'b0;\n"
        "                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[c_eg_mshr]};\n"
        "                            rf_acc_bkr_q <= 8'd0;\n"
        "                            rf_acc_bkw_q <= 8'd0;\n"
        "                        end\n"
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
        "                        end\n",
        "                if (c_skid_is_k1) begin\n"
        "                    if (!c_skid_cnt[0]) begin\n"
        "                        dbc_fill_even_q <= c_skid_d;\n"
        "                    end\n"
        "                    if (c_skid_cnt[3:1] == c_skid_subline) begin\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= c_skid_d;\n"
        "                        host_rdata_last  <= c_skid_cnt[0];\n"
        "                        host_rdata_id    <= c_skid_req_id;\n"
        "                        if (c_skid_cnt[0]) begin\n"
        "                            stat_cwf_serves       <= stat_cwf_serves + 16'd1;\n"
        "                            if (!rp_v[4]) begin\n"
        "                                rp_v[4]           <= 1'b1;\n"
        "                                rp_pkt[4]         <= pack_resp(\n"
        "                                    c_skid_req_id, c_skid_wr, m_mode[c_eg_mshr],\n"
        "                                    1'b0, 1'b0, m_mtc_hit[c_eg_mshr], 1'b0, 1'b0, {3'd0, m_sub_b[c_eg_mshr]},\n"
        "                                    1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                            end else begin\n"
        "                                rp_v[7]           <= 1'b1;\n"
        "                                rp_pkt[7]         <= pack_resp(\n"
        "                                    c_skid_req_id, c_skid_wr, m_mode[c_eg_mshr],\n"
        "                                    1'b0, 1'b0, m_mtc_hit[c_eg_mshr], 1'b0, 1'b0, {3'd0, m_sub_b[c_eg_mshr]},\n"
        "                                    1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                            end\n"
        "                        end\n"
        "                    end\n"
        "                    if ((c_skid_cnt == 5'd15) || c_skid_done) begin\n"
        "                        if (cfg_dramcache_en && cfg_gpu_flat_mode && (m_mode[c_eg_mshr] == DC_GPU_512B)) begin\n"
        "                            gpu_acc_en_q      <= 1'b1;\n"
        "                            gpu_acc_dbc_hit_q <= 1'b0;\n"
        "                            gpu_acc_wr_q      <= 1'b0;\n"
        "                            gpu_acc_c2d_q     <= 1'b0;\n"
        "                            gpu_acc_comp_b_q  <= m_sub_b[c_eg_mshr];\n"
        "                            gpu_acc_sec_b_q   <= m_sec_b[c_eg_mshr];\n"
        "                        end\n"
        "                        if (c_skid_wr) begin\n"
        "                            if ((dbc_ov_st == 3'd0) && !dbc_ov_pend_v) begin\n"
        "                                dbc_ov_st   <= 3'd1;\n"
        "                                dbc_ov_mshr <= c_eg_mshr;\n"
        "                                dbc_ov_ent  <= c_skid_dbc_ent;\n"
        "                                dbc_ov_subl <= c_skid_subline;\n"
        "                            end else begin\n"
        "                                dbc_ov_pend_v    <= 1'b1;\n"
        "                                dbc_ov_pend_mshr <= c_eg_mshr;\n"
        "                                dbc_ov_pend_ent  <= c_skid_dbc_ent;\n"
        "                                dbc_ov_pend_subl <= c_skid_subline;\n"
        "                            end\n"
        "                            m_state[c_eg_mshr] <= MS_FREE;\n"
        "                        end else begin\n"
        "                            dbc_tag[c_skid_dbc_ent] <= {c_skid_chunk, c_skid_blk[20:4]};\n"
        "                            for (k = 0; k < 4; k = k + 1) begin\n"
        "                                if (coal_valid[k] && (coal_mshr[k] == c_eg_mshr)) begin\n"
        "                                    coal_ready[k]   <= 1'b1;\n"
        "                                    coal_dbc_ent[k] <= c_skid_dbc_ent;\n"
        "                                end\n"
        "                            end\n"
        "                            m_state[c_eg_mshr] <= MS_FREE;\n"
        "                        end\n",
        "H2/H4 Block L1 pure-flop c_skid",
    )

    # =========================================================================
    # H1: 2-Entry Pure-Flop Skids on hbm_rdata & bk_rdata!
    # =========================================================================
    s = must_replace(
        s,
        "    // HBM Read Data Demux Helper (uses hbm_rdata_id[5:0]: 0..31=MSHR, 32..35=HUM, 36=VBQ, 37=Drain, 38=Compact)\n"
        "    wire        hbm_id_is_mshr = (hbm_rdata_id < 6'd32);\n"
        "    wire        hbm_id_is_hum  = (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);\n"
        "    wire        hbm_id_is_vbq  = (hbm_rdata_id == 6'd36);\n"
        "    wire        hbm_id_is_vbq_enc = (hbm_rdata_id >= 6'd40) && (hbm_rdata_id <= 6'd47);\n"
        "    wire [2:0]  hbm_vbq_cslot  = hbm_rdata_id[2:0];\n"
        "    wire        hbm_id_is_drn  = (hbm_rdata_id == 6'd37);\n"
        "    wire        hbm_id_is_zc   = (hbm_rdata_id == 6'd38);\n"
        "    wire [LOG2_MSHR-1:0] hbm_mshr_i = hbm_rdata_id[LOG2_MSHR-1:0];\n"
        "    wire [1:0]           hbm_hum_i  = hbm_rdata_id[1:0];\n"
        "\n"
        "    // 16-slot parallel hash-tag match across 256-bit HBM hash beat\n"
        "    wire [14:0] active_hash15 = ({m_ext_tag[hbm_mshr_i][3:0], m_blk[hbm_mshr_i][20:10]}) ^ {m_chunk[hbm_mshr_i], 10'd0};\n"
        "    wire [15:0] beat_hash_vec;\n"
        "    genvar ghbi;\n"
        "    generate\n"
        "        for (ghbi = 0; ghbi < 16; ghbi = ghbi + 1) begin : g_bhash\n"
        "            assign beat_hash_vec[ghbi] = hbm_rdata[ghbi*16 + 15] && (hbm_rdata[ghbi*16 +: 15] == active_hash15);\n"
        "        end\n"
        "    endgenerate\n",
        "    // Stage-H1: 2-Entry Registered Skids on hbm_rdata & bk_rdata (2-gate ready, 0 input-delay path!)\n"
        "    reg         hbm_rq_v, hbm_rskid_v;\n"
        "    reg [255:0] hbm_rq_d, hbm_rskid_d;\n"
        "    reg [5:0]   hbm_rq_id, hbm_rskid_id;\n"
        "    reg         hbm_rq_tag_hit, hbm_rskid_tag_hit;\n"
        "    reg         hbm_rq_is_mshr, hbm_rq_is_hum, hbm_rq_is_vbq, hbm_rq_is_vbq_enc, hbm_rq_is_drn, hbm_rq_is_zc;\n"
        "    reg         bk_rq_v, bk_rskid_v;\n"
        "    reg [255:0] bk_rq_d, bk_rskid_d;\n"
        "    reg [4:0]   bk_rq_id, bk_rskid_id;\n"
        "    reg         bk_rq_last, bk_rskid_last;\n"
        "\n"
        "    wire        hbm_id_is_mshr    = hbm_rq_is_mshr;\n"
        "    wire        hbm_id_is_hum     = hbm_rq_is_hum;\n"
        "    wire        hbm_id_is_vbq     = hbm_rq_is_vbq;\n"
        "    wire        hbm_id_is_vbq_enc = hbm_rq_is_vbq_enc;\n"
        "    wire [2:0]  hbm_vbq_cslot     = hbm_rq_id[2:0];\n"
        "    wire        hbm_id_is_drn     = hbm_rq_is_drn;\n"
        "    wire        hbm_id_is_zc      = hbm_rq_is_zc;\n"
        "    wire [LOG2_MSHR-1:0] hbm_mshr_i = hbm_rq_id[LOG2_MSHR-1:0];\n"
        "    wire [1:0]           hbm_hum_i  = hbm_rq_id[1:0];\n"
        "\n"
        "    // 16-slot parallel hash-tag match across registered 256-bit HBM hash beat\n"
        "    wire [14:0] active_hash15 = ({m_ext_tag[hbm_mshr_i][3:0], m_blk[hbm_mshr_i][20:10]}) ^ {m_chunk[hbm_mshr_i], 10'd0};\n"
        "    wire [15:0] beat_hash_vec;\n"
        "    genvar ghbi;\n"
        "    generate\n"
        "        for (ghbi = 0; ghbi < 16; ghbi = ghbi + 1) begin : g_bhash\n"
        "            assign beat_hash_vec[ghbi] = hbm_rq_d[ghbi*16 + 15] && (hbm_rq_d[ghbi*16 +: 15] == active_hash15);\n"
        "        end\n"
        "    endgenerate\n",
        "H1 skid decls & hash",
    )

    # H1 + H4a: Ready / Backpressure + Flat rd_want_* tree!
    s = must_replace(
        s,
        "    wire hum_want_1w_promote = hbm_rdata_valid && hbm_id_is_hum &&\n"
        "                               hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&\n"
        "                               (hum_rem[hbm_hum_i] == 8'd1) &&\n"
        "                               (hum_1w_miss[hbm_hum_i] || !hbm_inline_tag_hit);\n"
        "\n"
        "    wire bk_is_1w_prom_b = bk_rdata_valid && m_valid[bk_rdata_id] &&\n"
        "                           (m_state[bk_rdata_id] == MS_BK_BYP_WAIT) &&\n"
        "                           !m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B);\n"
        "\n"
        "    // BeatBuf single-port arbitration (DATA-R2-01..04: 0 collisions between writers & 2-cyc readers!)\n"
        "    wire buf_wr_codec     = c_skid_v && c_skid_is_bufwr;\n"
        "    wire buf_wr_hbm       = hbm_rdata_valid && ((hbm_id_is_vbq && (vbq_state == 4'd4)) ||\n"
        "                                                (hbm_id_is_drn && drain_active && (drain_st == 4'd8)) ||\n"
        "                                                (hbm_id_is_zc  && (zc_st == 3'd1)));\n"
        "    wire buf_wr_bk1w      = bk_is_1w_prom_b && (m_beat_cnt[bk_rdata_id] == 5'd0) && !bk_rdata_last;\n"
        "    wire buf_rd_pipe_busy = (hbm_wr_buf_pref == 2'd1) || (bk_wr_buf_pref == 2'd1) ||\n"
        "                            (vbq_rd_pipe == 2'd1) || (drain_rd_pipe == 2'd1) ||\n"
        "                            (zc_rd_pipe == 2'd1) || (dbc_ov_st == 3'd2) || (dbc_ov_st == 3'd5) ||\n"
        "                            (inst1w_st == 3'd5);\n"
        "    wire buf_rd_avail     = !buf_wr_codec && !buf_wr_hbm && !(wcol_active && (wcol_kind == 2'd2)) &&\n"
        "                            !buf_wr_bk1w && !buf_rd_pipe_busy;\n"
        "\n"
        "    wire rd_want_ov     = buf_rd_avail && ((dbc_ov_st == 3'd1) || (dbc_ov_st == 3'd4));\n"
        "    wire rd_want_inst1w = buf_rd_avail && !rd_want_ov && (inst1w_st == 3'd4);\n"
        "    wire rd_want_m1     = buf_rd_avail && !rd_want_ov && !rd_want_inst1w &&\n"
        "                          (((hbm_wr_owner == 2'd2) || (hbm_wr_owner == 2'd3)) && !hbm_cmd_valid && (hbm_wr_buf_pref == 2'd2));\n"
        "    wire rd_want_m4b    = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 &&\n"
        "                          ((bk_wr_owner == 2'd1) && !bk_cmd_valid && (bk_wr_buf_pref == 2'd2));\n"
        "    wire rd_want_vbq    = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 && !rd_want_m4b &&\n"
        "                          ((((vbq_state == 4'd3) && !hbm_cmd_valid) || ((vbq_state == 4'd6) && !bk_cmd_valid)) && (vbq_rd_pipe == 2'd2));\n"
        "    wire rd_want_drn    = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 && !rd_want_m4b && !rd_want_vbq &&\n"
        "                          (drain_active && (drain_st == 4'd6) && !bk_cmd_valid && (drain_rd_pipe == 2'd2));\n"
        "    wire rd_want_zc     = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 && !rd_want_m4b && !rd_want_vbq && !rd_want_drn &&\n"
        "                          ((zc_st == 3'd2) && !hbm_cmd_valid && (zc_rd_pipe == 2'd2));\n"
        "\n"
        "    wire rdata_busy_b        = hrd_ser_v || (dbc_rd_pend == 2'd2);\n"
        "    wire rdata_busy_l        = c_skid_v && c_skid_is_k1 && (c_skid_cnt[3:1] == c_skid_subline);\n"
        "    wire hum_is_1w_miss_beat = hbm_id_is_hum && hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&\n"
        "                               (hum_1w_miss[hbm_hum_i] || (!hbm_inline_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)));\n",
        "    wire hum_want_1w_promote = hbm_rq_v && hbm_id_is_hum &&\n"
        "                               hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&\n"
        "                               (hum_rem[hbm_hum_i] == 8'd1) &&\n"
        "                               (hum_1w_miss[hbm_hum_i] || !hbm_rq_tag_hit);\n"
        "\n"
        "    wire bk_is_1w_prom_b = bk_rq_v && m_valid[bk_rq_id] &&\n"
        "                           (m_state[bk_rq_id] == MS_BK_BYP_WAIT) &&\n"
        "                           !m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B);\n"
        "\n"
        "    // BeatBuf single-port arbitration (Stage-H4a: flat balanced priority tree!)\n"
        "    wire buf_wr_codec     = c_skid_v && c_skid_is_bufwr;\n"
        "    wire buf_wr_hbm       = hbm_rq_v && ((hbm_id_is_vbq && (vbq_state == 4'd4)) ||\n"
        "                                         (hbm_id_is_drn && drain_active && (drain_st == 4'd8)) ||\n"
        "                                         (hbm_id_is_zc  && (zc_st == 3'd1)));\n"
        "    wire buf_wr_bk1w      = bk_is_1w_prom_b && (m_beat_cnt[bk_rq_id] == 5'd0) && !bk_rq_last;\n"
        "    wire buf_rd_pipe_busy = (hbm_wr_buf_pref == 2'd1) || (bk_wr_buf_pref == 2'd1) ||\n"
        "                            (vbq_rd_pipe == 2'd1) || (drain_rd_pipe == 2'd1) ||\n"
        "                            (zc_rd_pipe == 2'd1) || (dbc_ov_st == 3'd2) || (dbc_ov_st == 3'd5) ||\n"
        "                            (inst1w_st == 3'd5);\n"
        "    wire buf_rd_avail     = !buf_wr_codec && !buf_wr_hbm && !(wcol_active && (wcol_kind == 2'd2)) &&\n"
        "                            !buf_wr_bk1w && !buf_rd_pipe_busy;\n"
        "\n"
        "    wire raw_rd_ov     = (dbc_ov_st == 3'd1) || (dbc_ov_st == 3'd4);\n"
        "    wire raw_rd_inst1w = (inst1w_st == 3'd4);\n"
        "    wire raw_rd_m1     = ((hbm_wr_owner == 2'd2) || (hbm_wr_owner == 2'd3)) && !hbm_cmd_valid && (hbm_wr_buf_pref == 2'd2);\n"
        "    wire raw_rd_m4b    = (bk_wr_owner == 2'd1) && !bk_cmd_valid && (bk_wr_buf_pref == 2'd2);\n"
        "    wire raw_rd_vbq    = (((vbq_state == 4'd3) && !hbm_cmd_valid) || ((vbq_state == 4'd6) && !bk_cmd_valid)) && (vbq_rd_pipe == 2'd2);\n"
        "    wire raw_rd_drn    = drain_active && (drain_st == 4'd6) && !bk_cmd_valid && (drain_rd_pipe == 2'd2);\n"
        "    wire raw_rd_zc     = (zc_st == 3'd2) && !hbm_cmd_valid && (zc_rd_pipe == 2'd2);\n"
        "    wire raw_rd_p01    = raw_rd_ov || raw_rd_inst1w;\n"
        "    wire raw_rd_p23    = raw_rd_m1 || raw_rd_m4b;\n"
        "    wire raw_rd_p03    = raw_rd_p01 || raw_rd_p23;\n"
        "    wire rd_want_ov     = buf_rd_avail && raw_rd_ov;\n"
        "    wire rd_want_inst1w = buf_rd_avail && !raw_rd_ov && raw_rd_inst1w;\n"
        "    wire rd_want_m1     = buf_rd_avail && !raw_rd_p01 && raw_rd_m1;\n"
        "    wire rd_want_m4b    = buf_rd_avail && !raw_rd_p01 && !raw_rd_m1 && raw_rd_m4b;\n"
        "    wire rd_want_vbq    = buf_rd_avail && !raw_rd_p03 && raw_rd_vbq;\n"
        "    wire rd_want_drn    = buf_rd_avail && !raw_rd_p03 && !raw_rd_vbq && raw_rd_drn;\n"
        "    wire rd_want_zc     = buf_rd_avail && !raw_rd_p03 && !raw_rd_vbq && !raw_rd_drn && raw_rd_zc;\n"
        "\n"
        "    wire rdata_busy_b        = hrd_ser_v || (dbc_rd_pend == 2'd2);\n"
        "    wire rdata_busy_l        = c_skid_v && c_skid_is_k1 && (c_skid_cnt[3:1] == c_skid_subline);\n"
        "    wire hum_is_1w_miss_beat = hbm_id_is_hum && hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&\n"
        "                               (hum_1w_miss[hbm_hum_i] || (!hbm_rq_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)));\n",
        "H1+H4a rd_want flat tree",
    )

    s = must_replace(
        s,
        "    wire fe_zero_busy       = fe_host_rdata_busy || (hbm_rdata_valid && hbm_is_desc_wait);\n",
        "    wire fe_zero_busy       = fe_host_rdata_busy || (hbm_rq_v && hbm_is_desc_wait);\n",
        "H1 fe_zero_busy",
    )

    s = must_replace(
        s,
        "    // BUG-R2-01 + BUG-R2-05 + DATA-R2-02 fix: backpressure cleanly on 1w promote, rp_v[2], host_rdata, or buf_wr_codec!\n"
        "    assign hbm_rdata_ready = rst_n && !rp_v[2] &&\n"
        "                             (!buf_wr_hbm || !buf_wr_codec) &&\n"
        "                             (!hbm_needs_rdata || (!rdata_busy_b && !rdata_busy_l && (!host_rdata_valid || host_rdata_ready))) &&\n"
        "                             (!hbm_is_desc_wait || (dbc_rd_pend == 2'd0)) &&\n"
        "                             (!hum_want_1w_promote || (mshr_has_free && icg_mshr_en_q)) &&\n"
        "                             ((cs_v == 8'd0) || (!codec_in_valid || codec_in_ready));\n"
        "\n"
        "    wire bk_prom_odd_clash = bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) &&\n"
        "                             m_beat_cnt[bk_rdata_id][0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n"
        "    wire bk_prom_ov_busy   = bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) &&\n"
        "                             m_wr[bk_rdata_id] && ((m_beat_cnt[bk_rdata_id] == 5'd15) || bk_rdata_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n"
        "\n"
        "    wire bk_1w_b0_clash = buf_wr_bk1w && (buf_wr_codec || buf_wr_hbm || (wcol_active && (wcol_kind == 2'd2)));\n"
        "    wire bk_1w_b1_busy  = bk_is_1w_prom_b && ((m_beat_cnt[bk_rdata_id] == 5'd1) || bk_rdata_last) && (inst1w_st != 3'd0);\n"
        "\n"
        "    assign bk_rdata_ready  = rst_n && !rp_v[3] && !rdata_busy_b && !rdata_busy_l &&\n"
        "                             !bk_prom_odd_clash && !bk_prom_ov_busy &&\n"
        "                             !bk_1w_b0_clash && !bk_1w_b1_busy &&\n"
        "                             !(hbm_rdata_valid && hbm_needs_rdata) &&\n"
        "                             (!host_rdata_valid || host_rdata_ready);\n",
        "    // Stage-H1: Pure-flop 2-gate ready outputs; internal skid consumers use hbm_rq_consume / bk_rq_consume!\n"
        "    assign hbm_rdata_ready = rst_n && !hbm_rskid_v;\n"
        "    assign bk_rdata_ready  = rst_n && !bk_rskid_v;\n"
        "\n"
        "    wire hbm_rq_consume = rst_n && !rp_v[2] &&\n"
        "                          (!buf_wr_hbm || !buf_wr_codec) &&\n"
        "                          (!hbm_needs_rdata || (!rdata_busy_b && !rdata_busy_l && (!host_rdata_valid || host_rdata_ready))) &&\n"
        "                          (!hbm_is_desc_wait || (dbc_rd_pend == 2'd0)) &&\n"
        "                          (!hum_want_1w_promote || (mshr_has_free && icg_mshr_en_q)) &&\n"
        "                          ((cs_v == 8'd0) || (!codec_in_valid || codec_in_ready));\n"
        "\n"
        "    wire bk_prom_odd_clash = bk_rq_v && m_valid[bk_rq_id] && (m_state[bk_rq_id] == MS_BK_PROM_WAIT) &&\n"
        "                             m_beat_cnt[bk_rq_id][0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n"
        "    wire bk_prom_ov_busy   = bk_rq_v && m_valid[bk_rq_id] && (m_state[bk_rq_id] == MS_BK_PROM_WAIT) &&\n"
        "                             m_wr[bk_rq_id] && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n"
        "\n"
        "    wire bk_1w_b0_clash = buf_wr_bk1w && (buf_wr_codec || buf_wr_hbm || (wcol_active && (wcol_kind == 2'd2)));\n"
        "    wire bk_1w_b1_busy  = bk_is_1w_prom_b && ((m_beat_cnt[bk_rq_id] == 5'd1) || bk_rq_last) && (inst1w_st != 3'd0);\n"
        "\n"
        "    wire bk_rq_consume  = rst_n && !rp_v[3] && !rdata_busy_b && !rdata_busy_l &&\n"
        "                          !bk_prom_odd_clash && !bk_prom_ov_busy &&\n"
        "                          !bk_1w_b0_clash && !bk_1w_b1_busy &&\n"
        "                          !(hbm_rq_v && hbm_needs_rdata) &&\n"
        "                          (!host_rdata_valid || host_rdata_ready);\n",
        "H1 pure-flop ready + consume",
    )

    s = must_replace(
        s,
        "    wire vbq_do_sethdr  = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&\n"
        "                          m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                          hbm_rdata[31] && (hbm_rdata[168] ? vbq_has_free : vbq_lazy_room);\n"
        "    wire vbq_sethdr_pend = hbm_rdata_valid && hbm_id_is_mshr && m_valid[hbm_mshr_i] &&\n"
        "                           (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) && hbm_rdata[31];\n",
        "    wire vbq_do_sethdr  = hbm_rq_v && hbm_rq_consume && hbm_id_is_mshr &&\n"
        "                          m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                          hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room);\n"
        "    wire vbq_sethdr_pend = hbm_rq_v && hbm_id_is_mshr && m_valid[hbm_mshr_i] &&\n"
        "                           (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) && hbm_rq_d[31];\n",
        "H1 vbq_do_sethdr",
    )

    s = must_replace(
        s,
        "                             hbm_pick_v_q || bk_pick_v_q || wcol_active || hbm_rdata_valid || bk_rdata_valid || c_skid_v ||\n",
        "                             hbm_pick_v_q || bk_pick_v_q || wcol_active || hbm_rdata_valid || hbm_rq_v || hbm_rskid_v || bk_rdata_valid || bk_rq_v || bk_rskid_v || c_skid_v ||\n",
        "H1 icg_mshr_en_q",
    )
    s = must_replace(
        s,
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || vbq_pend_v_q || (|m_valid) || hbm_pick_v_q || bk_pick_v_q || drain_active ||\n",
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || vbq_pend_v_q || (|m_valid) || hbm_pick_v_q || bk_pick_v_q || hbm_rq_v || hbm_rskid_v || drain_active ||\n",
        "H1 icg_vbq_en_q",
    )
    s = must_replace(
        s,
        "    wire hum_do_1w_promote = hum_want_1w_promote && hbm_rdata_ready && mshr_has_free;\n",
        "    wire hum_do_1w_promote = hum_want_1w_promote && hbm_rq_consume && mshr_has_free;\n",
        "H1 hum_do_1w_promote",
    )
    s = must_replace(
        s,
        "            vbq_load_kind     = (hbm_rdata[168] || (m_mode[hbm_mshr_i] == DC_Q4_UNCOMP)) ? 2'd2 : 2'd1;\n"
        "            vbq_load_is_ldr1  = (m_chunk[hbm_mshr_i] == 5'd1) && !hbm_rdata[168] && (m_mode[hbm_mshr_i] == DC_Q4_512B);\n"
        "            vbq_load_vic_tag  = hbm_rdata[143:129];\n"
        "            vbq_load_dmask    = hbm_rdata[151:144];\n"
        "            vbq_load_slab     = hbm_rdata[182:169];\n"
        "            vbq_load_off      = hbm_rdata[193:183];\n",
        "            vbq_load_kind     = (hbm_rq_d[168] || (m_mode[hbm_mshr_i] == DC_Q4_UNCOMP)) ? 2'd2 : 2'd1;\n"
        "            vbq_load_is_ldr1  = (m_chunk[hbm_mshr_i] == 5'd1) && !hbm_rq_d[168] && (m_mode[hbm_mshr_i] == DC_Q4_512B);\n"
        "            vbq_load_vic_tag  = hbm_rq_d[143:129];\n"
        "            vbq_load_dmask    = hbm_rq_d[151:144];\n"
        "            vbq_load_slab     = hbm_rq_d[182:169];\n"
        "            vbq_load_off      = hbm_rq_d[193:183];\n",
        "H1 vbq_load hbm_rq_d",
    )

    # =========================================================================
    # H3b: Pre-register vbq_has_work_q / dwell_expired_q / drain_cand_*_q
    # =========================================================================
    s = must_replace(
        s,
        "    reg        vbq_has_lazy_work_q;\n"
        "    reg [1:0]  vbq_lazy_idx_q;\n",
        "    reg        vbq_has_lazy_work_q;\n"
        "    reg [1:0]  vbq_lazy_idx_q;\n"
        "    reg        vbq_has_work_q;\n"
        "    reg [1:0]  vbq_work_idx_q;\n"
        "    reg [1:0]  vbq_work_kind_q;\n"
        "    reg        dwell_expired_q;\n"
        "    reg        drain_cand_found_q;\n"
        "    reg [4:0]  drain_cand_ch_q;\n",
        "H3b decls",
    )
    s = must_replace(
        s,
        "            vbq_has_lazy_work_q <= 1'b0; vbq_lazy_idx_q <= 2'd0;\n",
        "            vbq_has_lazy_work_q <= 1'b0; vbq_lazy_idx_q <= 2'd0;\n"
        "            vbq_has_work_q <= 1'b0; vbq_work_idx_q <= 2'd0; vbq_work_kind_q <= 2'd0;\n"
        "            dwell_expired_q <= 1'b0; drain_cand_found_q <= 1'b0; drain_cand_ch_q <= 5'd2;\n"
        "            hbm_rq_v <= 1'b0; hbm_rskid_v <= 1'b0; hbm_rq_d <= 256'd0; hbm_rskid_d <= 256'd0;\n"
        "            hbm_rq_id <= 6'd0; hbm_rskid_id <= 6'd0; hbm_rq_tag_hit <= 1'b0; hbm_rskid_tag_hit <= 1'b0;\n"
        "            hbm_rq_is_mshr <= 1'b0; hbm_rq_is_hum <= 1'b0; hbm_rq_is_vbq <= 1'b0;\n"
        "            hbm_rq_is_vbq_enc <= 1'b0; hbm_rq_is_drn <= 1'b0; hbm_rq_is_zc <= 1'b0;\n"
        "            bk_rq_v <= 1'b0; bk_rskid_v <= 1'b0; bk_rq_d <= 256'd0; bk_rskid_d <= 256'd0;\n"
        "            bk_rq_id <= 5'd0; bk_rskid_id <= 5'd0; bk_rq_last <= 1'b0; bk_rskid_last <= 1'b0;\n",
        "H1+H3b resets",
    )
    s = must_replace(
        s,
        "            // Cut G3: Pre-registered VBQ lazy-work candidate (severs vbq_enc_vbq loop from Block H!)\n"
        "            vbq_has_lazy_work_q <= vbq_has_lazy_work;\n"
        "            vbq_lazy_idx_q      <= vbq_lazy_idx;\n",
        "            // Cut G3 + Stage-H3b: Pre-registered VBQ work & Drain triggers (severs vbq_kind & cfg_dwell_thresh!)\n"
        "            vbq_has_lazy_work_q <= vbq_has_lazy_work;\n"
        "            vbq_lazy_idx_q      <= vbq_lazy_idx;\n"
        "            vbq_has_work_q      <= vbq_has_work;\n"
        "            vbq_work_idx_q      <= vbq_work_idx;\n"
        "            vbq_work_kind_q     <= vbq_kind[vbq_work_idx];\n"
        "            dwell_expired_q     <= (dwell_acc_cnt >= eff_dwell_thresh);\n"
        "            drain_cand_found_q  <= drain_cand_found;\n"
        "            drain_cand_ch_q     <= drain_cand_ch;\n",
        "H3b refresh",
    )

    # Add H1 skid capture blocks right after Block A (c_skid)
    h1_skid_code = (
        "\n            // Stage-H1: 2-Entry Registered Skid Buffers for hbm_rdata & bk_rdata (0 input-delay critical path!)\n"
        "            if (hbm_rq_v && hbm_rq_consume) begin\n"
        "                if (hbm_rskid_v) begin\n"
        "                    hbm_rq_v          <= 1'b1;\n"
        "                    hbm_rq_d          <= hbm_rskid_d;\n"
        "                    hbm_rq_id         <= hbm_rskid_id;\n"
        "                    hbm_rq_tag_hit    <= hbm_rskid_tag_hit;\n"
        "                    hbm_rq_is_mshr    <= (hbm_rskid_id < 6'd32);\n"
        "                    hbm_rq_is_hum     <= (hbm_rskid_id >= 6'd32) && (hbm_rskid_id < 6'd36);\n"
        "                    hbm_rq_is_vbq     <= (hbm_rskid_id == 6'd36);\n"
        "                    hbm_rq_is_vbq_enc <= (hbm_rskid_id >= 6'd40) && (hbm_rskid_id <= 6'd47);\n"
        "                    hbm_rq_is_drn     <= (hbm_rskid_id == 6'd37);\n"
        "                    hbm_rq_is_zc      <= (hbm_rskid_id == 6'd38);\n"
        "                    hbm_rskid_v       <= 1'b0;\n"
        "                end else if (hbm_rdata_valid && hbm_rdata_ready) begin\n"
        "                    hbm_rq_v          <= 1'b1;\n"
        "                    hbm_rq_d          <= hbm_rdata;\n"
        "                    hbm_rq_id         <= hbm_rdata_id;\n"
        "                    hbm_rq_tag_hit    <= hbm_inline_tag_hit;\n"
        "                    hbm_rq_is_mshr    <= (hbm_rdata_id < 6'd32);\n"
        "                    hbm_rq_is_hum     <= (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);\n"
        "                    hbm_rq_is_vbq     <= (hbm_rdata_id == 6'd36);\n"
        "                    hbm_rq_is_vbq_enc <= (hbm_rdata_id >= 6'd40) && (hbm_rdata_id <= 6'd47);\n"
        "                    hbm_rq_is_drn     <= (hbm_rdata_id == 6'd37);\n"
        "                    hbm_rq_is_zc      <= (hbm_rdata_id == 6'd38);\n"
        "                end else begin\n"
        "                    hbm_rq_v <= 1'b0;\n"
        "                end\n"
        "            end else if (!hbm_rq_v) begin\n"
        "                if (hbm_rdata_valid && hbm_rdata_ready) begin\n"
        "                    hbm_rq_v          <= 1'b1;\n"
        "                    hbm_rq_d          <= hbm_rdata;\n"
        "                    hbm_rq_id         <= hbm_rdata_id;\n"
        "                    hbm_rq_tag_hit    <= hbm_inline_tag_hit;\n"
        "                    hbm_rq_is_mshr    <= (hbm_rdata_id < 6'd32);\n"
        "                    hbm_rq_is_hum     <= (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);\n"
        "                    hbm_rq_is_vbq     <= (hbm_rdata_id == 6'd36);\n"
        "                    hbm_rq_is_vbq_enc <= (hbm_rdata_id >= 6'd40) && (hbm_rdata_id <= 6'd47);\n"
        "                    hbm_rq_is_drn     <= (hbm_rdata_id == 6'd37);\n"
        "                    hbm_rq_is_zc      <= (hbm_rdata_id == 6'd38);\n"
        "                end\n"
        "            end else if (hbm_rdata_valid && hbm_rdata_ready) begin\n"
        "                hbm_rskid_v       <= 1'b1;\n"
        "                hbm_rskid_d       <= hbm_rdata;\n"
        "                hbm_rskid_id      <= hbm_rdata_id;\n"
        "                hbm_rskid_tag_hit <= hbm_inline_tag_hit;\n"
        "            end\n"
        "\n"
        "            if (bk_rq_v && bk_rq_consume) begin\n"
        "                if (bk_rskid_v) begin\n"
        "                    bk_rq_v     <= 1'b1;\n"
        "                    bk_rq_d     <= bk_rskid_d;\n"
        "                    bk_rq_id    <= bk_rskid_id;\n"
        "                    bk_rq_last  <= bk_rskid_last;\n"
        "                    bk_rskid_v  <= 1'b0;\n"
        "                end else if (bk_rdata_valid && bk_rdata_ready) begin\n"
        "                    bk_rq_v     <= 1'b1;\n"
        "                    bk_rq_d     <= bk_rdata;\n"
        "                    bk_rq_id    <= bk_rdata_id;\n"
        "                    bk_rq_last  <= bk_rdata_last;\n"
        "                end else begin\n"
        "                    bk_rq_v <= 1'b0;\n"
        "                end\n"
        "            end else if (!bk_rq_v) begin\n"
        "                if (bk_rdata_valid && bk_rdata_ready) begin\n"
        "                    bk_rq_v     <= 1'b1;\n"
        "                    bk_rq_d     <= bk_rdata;\n"
        "                    bk_rq_id    <= bk_rdata_id;\n"
        "                    bk_rq_last  <= bk_rdata_last;\n"
        "                end\n"
        "            end else if (bk_rdata_valid && bk_rdata_ready) begin\n"
        "                bk_rskid_v    <= 1'b1;\n"
        "                bk_rskid_d    <= bk_rdata;\n"
        "                bk_rskid_id   <= bk_rdata_id;\n"
        "                bk_rskid_last <= bk_rdata_last;\n"
        "            end\n"
    )
    s = must_replace(
        s,
        "            // =================================================================\n"
        "            // B. Registered 2-Beat Host Read Serializer & 1-Cycle DBC Read Pipe\n",
        h1_skid_code + "\n"
        "            // =================================================================\n"
        "            // B. Registered 2-Beat Host Read Serializer & 1-Cycle DBC Read Pipe\n",
        "H1 skid capture logic",
    )

    # Update Block J to consume hbm_rq_* and Block K to consume bk_rq_*
    def patch_block_j(sec: str) -> str:
        sec = sec.replace("if (hbm_rdata_valid && hbm_rdata_ready) begin", "if (hbm_rq_v && hbm_rq_consume) begin")
        sec = sec.replace("hbm_inline_tag_hit", "hbm_rq_tag_hit")
        sec = sec.replace("hbm_rdata", "hbm_rq_d")
        return sec

    s = replace_section(
        s,
        "            // J. HBM Read Data Demux",
        "            // K. Backing-Store Read Data Demux",
        patch_block_j,
        "H1 Block J hbm_rq",
    )

    def patch_block_k(sec: str) -> str:
        sec = sec.replace("if (bk_rdata_valid && bk_rdata_ready && m_valid[bk_rdata_id]) begin",
                          "if (bk_rq_v && bk_rq_consume && m_valid[bk_rq_id]) begin")
        sec = sec.replace("bk_rdata_id", "bk_rq_id")
        sec = sec.replace("bk_rdata_last", "bk_rq_last")
        sec = sec.replace("bk_rdata", "bk_rq_d")
        return sec

    s = replace_section(
        s,
        "            // K. Backing-Store Read Data Demux",
        "            // L. Codec Skid Output Consumer",
        patch_block_k,
        "H1 Block K bk_rq",
    )

    # Update Block H: compact guard includes !hbm_rq_v/!bk_rq_v, VBQ work uses registered *_q,
    # and move drain_active start OUT of Block H's 15-branch if(!hbm_cmd_valid) chain!
    s = must_replace(
        s,
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !fe2_v && !hbm_pick_v_q && !bk_pick_v_q) begin\n",
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !fe2_v && !hbm_pick_v_q && !bk_pick_v_q && !hbm_rq_v && !hbm_rskid_v && !bk_rq_v && !bk_rskid_v) begin\n",
        "H1 compact skid guard",
    )
    s = must_replace(
        s,
        "                end else if ((vbq_state == 4'd0) && (inst1w_st == 3'd0) && vbq_has_work) begin\n"
        "                    if ((vbq_kind[vbq_work_idx] == 2'd0) && !hbm_wr_chan_busy) begin\n"
        "                        // Dirty DBC Victim -> HBM3E 16-burst writeback (DATA-R2-01b: 2-cyc sync DBC read!)\n"
        "                        vbq_cur        <= vbq_work_idx;\n"
        "                        vbq_beat       <= 5'd0;\n"
        "                        vbq_rd_pipe    <= 2'd2;\n"
        "                        hbm_cmd_valid  <= 1'b1;\n"
        "                        hbm_cmd_wr     <= 1'b1;\n"
        "                        hbm_cmd_is_tag <= 1'b0;\n"
        "                        hbm_cmd_id     <= 6'd36;\n"
        "                        hbm_cmd_addr   <= vbq_hbm_addr[vbq_work_idx];\n"
        "                        hbm_cmd_bursts <= 8'd16;\n"
        "                        vbq_state      <= 4'd1;\n"
        "                    end else if (vbq_kind[vbq_work_idx] == 2'd2) begin\n"
        "                        // DATA-R2-02(c): Incomp/Stale victim -> real 2-burst HBM read into BeatBuf -> backing WB (0 codec!)\n"
        "                        vbq_cur        <= vbq_work_idx;\n"
        "                        vbq_beat       <= 5'd0;\n"
        "                        hbm_cmd_valid  <= 1'b1;\n"
        "                        hbm_cmd_wr     <= 1'b0;\n"
        "                        hbm_cmd_is_tag <= 1'b0;\n"
        "                        hbm_cmd_id     <= 6'd36;\n"
        "                        hbm_cmd_addr   <= {vbq_slab[vbq_work_idx], vbq_off[vbq_work_idx]};\n"
        "                        hbm_cmd_bursts <= 8'd2;\n"
        "                        vbq_state      <= 4'd4;\n"
        "                    end\n"
        "                end else if (cfg_dramcache_en && !cfg_gpu_flat_mode && drain_active && (drain_st == 4'd0)) begin\n"
        "                    // BUG-13b baked in: exact <<7 + 4 descriptor stride!\n"
        "                    hbm_cmd_valid  <= 1'b1;\n"
        "                    hbm_cmd_wr     <= 1'b0;\n"
        "                    hbm_cmd_is_tag <= 1'b1;\n"
        "                    hbm_cmd_id     <= 6'd37; // ID 37 = chunk drain\n"
        "                    hbm_cmd_addr   <= cfg_btt_base_burst + {7'd0, drain_chunk_id[2:0], drain_walk_idx, 7'd4};\n"
        "                    hbm_cmd_bursts <= 8'd1;\n"
        "                    drain_st       <= 4'd1;\n"
        "                end else if (cfg_dramcache_en && !cfg_gpu_flat_mode && !drain_active &&\n"
        "                             drain_cand_found && (dwell_acc_cnt >= eff_dwell_thresh)) begin\n"
        "                    drain_active                       <= 1'b1;\n"
        "                    drain_chunk_id                     <= drain_cand_ch;\n"
        "                    stat_chunk_draining[drain_cand_ch] <= 1'b1;\n"
        "                    drain_walk_idx                     <= 8'd0;\n"
        "                    dwell_acc_cnt                      <= 16'd0;\n"
        "                    drain_st                           <= 4'd0;\n"
        "                end\n"
        "            end\n",
        "                end else if ((vbq_state == 4'd0) && (inst1w_st == 3'd0) && vbq_has_work_q && vbq_valid[vbq_work_idx_q]) begin\n"
        "                    if ((vbq_work_kind_q == 2'd0) && !hbm_wr_chan_busy) begin\n"
        "                        vbq_has_work_q <= 1'b0;\n"
        "                        vbq_cur        <= vbq_work_idx_q;\n"
        "                        vbq_beat       <= 5'd0;\n"
        "                        vbq_rd_pipe    <= 2'd2;\n"
        "                        hbm_cmd_valid  <= 1'b1;\n"
        "                        hbm_cmd_wr     <= 1'b1;\n"
        "                        hbm_cmd_is_tag <= 1'b0;\n"
        "                        hbm_cmd_id     <= 6'd36;\n"
        "                        hbm_cmd_addr   <= vbq_hbm_addr[vbq_work_idx_q];\n"
        "                        hbm_cmd_bursts <= 8'd16;\n"
        "                        vbq_state      <= 4'd1;\n"
        "                    end else if (vbq_work_kind_q == 2'd2) begin\n"
        "                        vbq_has_work_q <= 1'b0;\n"
        "                        vbq_cur        <= vbq_work_idx_q;\n"
        "                        vbq_beat       <= 5'd0;\n"
        "                        hbm_cmd_valid  <= 1'b1;\n"
        "                        hbm_cmd_wr     <= 1'b0;\n"
        "                        hbm_cmd_is_tag <= 1'b0;\n"
        "                        hbm_cmd_id     <= 6'd36;\n"
        "                        hbm_cmd_addr   <= {vbq_slab[vbq_work_idx_q], vbq_off[vbq_work_idx_q]};\n"
        "                        hbm_cmd_bursts <= 8'd2;\n"
        "                        vbq_state      <= 4'd4;\n"
        "                    end\n"
        "                end else if (cfg_dramcache_en && !cfg_gpu_flat_mode && drain_active && (drain_st == 4'd0)) begin\n"
        "                    // BUG-13b baked in: exact <<7 + 4 descriptor stride!\n"
        "                    hbm_cmd_valid  <= 1'b1;\n"
        "                    hbm_cmd_wr     <= 1'b0;\n"
        "                    hbm_cmd_is_tag <= 1'b1;\n"
        "                    hbm_cmd_id     <= 6'd37; // ID 37 = chunk drain\n"
        "                    hbm_cmd_addr   <= cfg_btt_base_burst + {7'd0, drain_chunk_id[2:0], drain_walk_idx, 7'd4};\n"
        "                    hbm_cmd_bursts <= 8'd1;\n"
        "                    drain_st       <= 4'd1;\n"
        "                end\n"
        "            end\n"
        "            // Stage-H3b: Unchained standalone drain activator (does NOT use hbm_cmd_valid!)\n"
        "            if (cfg_dramcache_en && !cfg_gpu_flat_mode && !drain_active && drain_cand_found_q && dwell_expired_q) begin\n"
        "                drain_active                         <= 1'b1;\n"
        "                drain_chunk_id                       <= drain_cand_ch_q;\n"
        "                stat_chunk_draining[drain_cand_ch_q] <= 1'b1;\n"
        "                drain_walk_idx                       <= 8'd0;\n"
        "                dwell_acc_cnt                        <= 16'd0;\n"
        "                dwell_expired_q                      <= 1'b0;\n"
        "                drain_st                             <= 4'd0;\n"
        "            end\n",
        "H3b Block H vbq_work_q & unchained drain start",
    )

    # =========================================================================
    # H4: Parallel Bitmask / 1-Hot Updates for Monolithic Multi-Writer Registers!
    #   Destroys 8..15-deep serial priority cascades across Blocks C/D/H/I/J/K/L/M/N/O:
    #   (1) dbc_set_cooldown[15:0] (318 OPs -> ~28 OPs)
    #   (2) dbc_v[63:0] & dbc_d[63:0] (271/286 OPs -> ~35 OPs)
    #   (3) m_valid[31:0] (280 OPs -> ~35 OPs)
    #   (4) cs_v[7:0] & cs_is_ldr1[7:0] (169/165 OPs -> ~25 OPs)
    #   (5) buf_sram_{ce,we,addr,wdata} (278 OPs -> ~30 OPs)
    #   (6) dbc0/1_sram_{ce,we,addr,wdata} (173 OPs -> ~30 OPs)
    #   (7) hbm_wdata_{valid,data,last} (168 OPs -> ~35 OPs)
    #   (8) rf_acc_*_q (238 OPs -> ~40 OPs)
    # =========================================================================
    h4_wires = """
    // =========================================================================
    // Stage-H4: Flat Parallel Bitmask & 1-Hot Mux Wires for Multi-Writer Regs!
    // =========================================================================
    wire ev_dbc_flush_all = (gpu_active_pt_d1 && !stat_gpu_active_pt) ||
                            (fe_accept && cfg_dramcache_en && cfg_gpu_flat_mode && !fe2_is_pt && gpu_in_pt_q);
    wire ev_c_pt_snoop    = fe_accept && cfg_dramcache_en && cfg_gpu_flat_mode && fe2_is_pt;
    wire ev_c_dbc_hit     = fe_accept && !fe_can_zero_hit && fe_can_dbc_hit;
    wire ev_c_zero_hit    = fe_accept && fe_can_zero_hit;
    wire [5:0] ev_c_pt_alloc_e = {fe2_dbc_set, plru_victim(dbc_plru[fe2_dbc_set])};
    wire [5:0] ev_c_hit_e      = {fe2_dbc_set, fe2_dbc_hit_way};
    wire ev_d_wcol_k0_b1  = wcol_active && host_wdata_valid && host_wdata_ready && (wcol_kind == 2'd0) && (wcol_idx != 8'd0);
    wire ev_d_wcol_k1_go  = wcol_active && host_wdata_valid && host_wdata_ready && (wcol_kind == 2'd1);
    wire ev_d_wcol_k2_go  = wcol_active && host_wdata_valid && host_wdata_ready && (wcol_kind == 2'd2);

    // Block H flat priority-gated triggers (shared by cs_v, dbc_v/d/cd, vbq, drain!)
    wire bh_free          = !hbm_cmd_valid;
    wire bh_g_hum         = bh_free && sel_hum_cmd_v;
    wire bh_g_inst1w      = bh_free && !sel_hum_cmd_v && (inst1w_st == 3'd1) && !hbm_wr_chan_busy;
    wire bh_g_m1          = bh_free && !sel_hum_cmd_v && !((inst1w_st == 3'd1) && !hbm_wr_chan_busy) &&
                            (hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1;
    wire bh_p1_any        = sel_hum_cmd_v || ((inst1w_st == 3'd1) && !hbm_wr_chan_busy) ||
                            ((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1);
    wire bh_p2_active     = hbm_pick_v_q;
    wire bh_g_hbm_comp    = bh_free && !bh_p1_any && hbm_pick_v_q && (hbm_pick_state_q == MS_COMP_HBM_CMD) &&
                            (hbm_pick_kind_q != MK_DIRECT_HBM) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&
                            (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy;
    wire bh_g_hbm_evict   = bh_g_hbm_comp && sel_hbm_vic_dirty && vbq_has_free && !vbq_do_sethdr;
    wire bh_g_hbm_dec     = bh_g_hbm_comp && !sel_hbm_vic_dirty;
    wire bh_r_zc4         = (zc_st == 3'd4) && !hbm_wr_chan_busy;
    wire bh_r_zc5         = (zc_st == 3'd5) && !hbm_wr_chan_busy;
    wire bh_r_vbq_done    = (vbq_state == 4'd0) && vbq_enc_has_done && !hbm_wr_chan_busy;
    wire bh_r_vbq_lazy    = vbq_has_lazy_work_q && vbq_valid[vbq_lazy_idx_q] && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv;
    wire bh_r_drn7        = drain_active && (drain_st == 4'd7) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv;
    wire bh_p3_pre_lazy   = bh_p1_any || bh_p2_active || bh_r_zc4 || bh_r_zc5 || bh_r_vbq_done;
    wire bh_g_vbq_lazy    = bh_free && !bh_p3_pre_lazy && bh_r_vbq_lazy;
    wire bh_g_drn7        = bh_free && !bh_p3_pre_lazy && !bh_r_vbq_lazy && bh_r_drn7;

    wire bi_g_bk_prom     = !bk_cmd_valid && bk_pick_v_q && (bk_pick_state_q == MS_BK_PROM_CMD) && !sel_bk_vic_busy;
    wire bi_g_bk_evict    = bi_g_bk_prom && sel_bk_vic_dirty && vbq_has_free && !vbq_do_sethdr && !vbq_do_dbc_wb_hbm;
    wire bi_g_bk_issue    = bi_g_bk_prom && !sel_bk_vic_dirty;

    // Block J/K/L/M flat event wires
    wire ev_j_go          = hbm_rq_v && hbm_rq_consume;
    wire ev_j_hum         = ev_j_go && hbm_id_is_hum && hum_valid[hbm_hum_i];
    wire ev_j_hum_miss    = ev_j_hum && hum_is_1w[hbm_hum_i] && (hum_1w_miss[hbm_hum_i] || (!hbm_rq_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)));
    wire ev_j_hum_1w_prom = ev_j_hum_miss && (hum_rem[hbm_hum_i] == 8'd1) && mshr_has_free;
    wire ev_j_hum_hit_end = ev_j_hum && !ev_j_hum_miss && (hum_rem[hbm_hum_i] == 8'd1);
    wire ev_j_mshr        = ev_j_go && !ev_j_hum && hbm_id_is_mshr && m_valid[hbm_mshr_i];
    wire ev_j_zero        = ev_j_mshr && (m_state[hbm_mshr_i] == MS_TAG_DESC_WAIT) && (hbm_rq_d[17:16] == WAY_ZERO);
    wire ev_j_dir_end     = ev_j_mshr && (m_state[hbm_mshr_i] == MS_COMP_DEC_WAIT) && (m_kind[hbm_mshr_i] == MK_DIRECT_HBM) && (m_beat_cnt[hbm_mshr_i] == 5'd1);
    wire ev_j_vbq_enc     = ev_j_go && !ev_j_hum && !ev_j_mshr && hbm_id_is_vbq_enc && cs_v[hbm_vbq_cslot] && (cs_kind[hbm_vbq_cslot] == 3'd3);
    wire ev_j_vbq_b       = ev_j_go && !ev_j_hum && !ev_j_mshr && !ev_j_vbq_enc && hbm_id_is_vbq && (vbq_state == 4'd4);
    wire ev_j_drn_b       = ev_j_go && !ev_j_hum && !ev_j_mshr && !ev_j_vbq_enc && !ev_j_vbq_b && hbm_id_is_drn && drain_active && (drain_st == 4'd8);
    wire ev_j_zc_b        = ev_j_go && !ev_j_hum && !ev_j_mshr && !ev_j_vbq_enc && !ev_j_vbq_b && !(hbm_id_is_drn && drain_active) && hbm_id_is_zc && (zc_st == 3'd1);

    wire ev_k_go          = bk_rq_v && bk_rq_consume && m_valid[bk_rq_id];
    wire ev_k_byp         = ev_k_go && (m_state[bk_rq_id] == MS_BK_BYP_WAIT);
    wire ev_k_byp_last    = ev_k_byp && ((m_beat_cnt[bk_rq_id] == 5'd1) || bk_rq_last);
    wire ev_k_byp_clr_mv  = ev_k_byp_last && !(!m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B));
    wire ev_k_byp_b0_buf  = ev_k_byp && !ev_k_byp_last && !m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B);
    wire ev_k_prom        = ev_k_go && (m_state[bk_rq_id] == MS_BK_PROM_WAIT);
    wire ev_k_prom_odd    = ev_k_prom && m_beat_cnt[bk_rq_id][0];
    wire ev_k_prom_last   = ev_k_prom && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last);
    wire ev_k_prom_rd_end = ev_k_prom_last && !m_wr[bk_rq_id];
    wire [5:0] ev_k_dbc_e = m_dbc_entry[bk_rq_id];

    wire ev_l1_go         = c_skid_v && c_skid_is_k1;
    wire ev_l1_odd        = ev_l1_go && c_skid_cnt[0];
    wire ev_l1_last       = ev_l1_go && ((c_skid_cnt == 5'd15) || c_skid_done);
    wire ev_l1_rd_end     = ev_l1_last && !c_skid_wr;
    wire ev_l2_go         = c_skid_v && (c_eg_kind == 3'd2);
    wire ev_l2_last       = ev_l2_go && (c_skid_done || (c_skid_cnt >= 5'd15));
    wire ev_l3_go         = c_skid_v && (c_eg_kind == 3'd3);
    wire ev_l3_last       = ev_l3_go && (c_skid_done || (c_skid_cnt >= 5'd15));
    wire ev_l4_go         = c_skid_v && (c_eg_kind == 3'd4);
    wire ev_l4_last       = ev_l4_go && ((c_skid_cnt == 5'd15) || c_skid_done);
    wire ev_l_clr_cs      = ev_l1_last || ev_l2_last || ev_l3_last || ev_l4_last;

    wire ev_m0a_wr_dbc    = (dbc_ov_st == 3'd6) && !(c_skid_v && c_skid_is_k1 && c_skid_cnt[0]);
    wire ev_m0_b0_cap     = (inst1w_st == 3'd6);
    wire ev_m0_send_b0    = (inst1w_st == 3'd2) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m0_send_b1    = (inst1w_st == 3'd3) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m1_send       = (hbm_wr_owner == 2'd2) && (hbm_wr_buf_pref == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5]);
    wire ev_m1b_send      = (hbm_wr_owner == 2'd3) && (hbm_wr_buf_pref == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5]);
    wire ev_m1_done       = ev_m1_send  && (hbm_wr_rem == 8'd1);
    wire ev_m1b_done      = ev_m1b_send && (hbm_wr_rem == 8'd1);
    wire ev_m2_send       = (vbq_state == 4'd1) && (vbq_rd_pipe == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m2_done       = ev_m2_send && vbq_beat[0] && (vbq_beat == 5'd15);
    wire ev_m2_rd_dbc     = (vbq_state == 4'd1) && (vbq_rd_pipe == 2'd2) && !hbm_cmd_valid && !fe_doing_dbc_rd &&
                            (dbc_ov_st != 3'd6) && !(wcol_active && (wcol_kind == 2'd0)) &&
                            !(c_skid_v && c_skid_is_k1 && c_skid_cnt[0]) && !bk_rq_v;
    wire ev_m3_send       = (vbq_state == 4'd3) && (vbq_rd_pipe == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m4b_done      = (bk_wr_owner == 2'd1) && (bk_wr_buf_pref == 2'd0) && (!bk_wdata_valid || bk_wdata_ready) && (bk_wr_rem == 5'd1) && !rp_v[6];
    wire ev_m6_send       = (zc_st == 3'd2) && (zc_rd_pipe == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m6_tag_send   = (zc_st == 3'd3) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready);

    // Parallel 16-bit dbc_set_cooldown next mask
    wire [15:0] dbc_cd_next = ev_dbc_flush_all ? 16'hFFFF : (
        ((ev_c_pt_snoop || ev_c_dbc_hit) ? (16'd1 << fe2_dbc_set) : 16'd0) |
        (ev_d_wcol_k0_b1 ? (16'd1 << wcol_dbc_ent[5:2]) : 16'd0) |
        ((bh_g_hbm_evict || bh_g_hbm_dec) ? (16'd1 << hbm_pick_set_q) : 16'd0) |
        ((bi_g_bk_evict || bi_g_bk_issue) ? (16'd1 << bk_pick_set_q) : 16'd0) |
        (ev_k_prom_last ? (16'd1 << ev_k_dbc_e[5:2]) : 16'd0) |
        (ev_l1_last ? (16'd1 << c_skid_dbc_ent[5:2]) : 16'd0) |
        (ev_m0a_wr_dbc ? (16'd1 << dbc_ov_ent[5:2]) : 16'd0) |
        (ev_m2_done ? (16'd1 << vbq_dbc_ent[vbq_cur][5:2]) : 16'd0));

    // Parallel 64-bit dbc_v & dbc_d bitmasks
    wire [63:0] dbc_v_set_m =
        ((ev_c_pt_snoop && !fe2_dbc_hit) ? (64'd1 << ev_c_pt_alloc_e) : 64'd0) |
        (ev_k_prom_rd_end ? (64'd1 << ev_k_dbc_e) : 64'd0) |
        (ev_l1_rd_end ? (64'd1 << c_skid_dbc_ent) : 64'd0) |
        (ev_m0a_wr_dbc ? (64'd1 << dbc_ov_ent) : 64'd0);
    wire [63:0] dbc_v_clr_m =
        (bh_g_hbm_evict ? (64'd1 << sel_hbm_dbc_e) : 64'd0) |
        (bi_g_bk_evict  ? (64'd1 << sel_bk_dbc_e)  : 64'd0);
    wire [63:0] dbc_d_set_m =
        ((ev_c_pt_snoop && fe2_dbc_hit && fe2_wr) ? (64'd1 << ev_c_hit_e) : 64'd0) |
        ((ev_c_pt_snoop && !fe2_dbc_hit && fe2_wr) ? (64'd1 << ev_c_pt_alloc_e) : 64'd0) |
        (ev_d_wcol_k0_b1 ? (64'd1 << wcol_dbc_ent) : 64'd0) |
        (ev_m0a_wr_dbc ? (64'd1 << dbc_ov_ent) : 64'd0);
    wire [63:0] dbc_d_clr_m =
        ((ev_c_pt_snoop && !fe2_dbc_hit && !fe2_wr) ? (64'd1 << ev_c_pt_alloc_e) : 64'd0) |
        (bh_g_hbm_evict ? (64'd1 << sel_hbm_dbc_e) : 64'd0) |
        (bi_g_bk_evict  ? (64'd1 << sel_bk_dbc_e)  : 64'd0) |
        (ev_k_prom_rd_end ? (64'd1 << ev_k_dbc_e) : 64'd0) |
        (ev_l1_rd_end ? (64'd1 << c_skid_dbc_ent) : 64'd0);

    // Parallel 32-bit m_valid bitmask
    wire [31:0] mv_set_m = ((fe_do_alloc_mshr || ev_j_hum_1w_prom) ? (32'd1 << mshr_free_idx) : 32'd0);
    wire [31:0] mv_clr_m =
        ((ev_j_zero || ev_j_dir_end) ? (32'd1 << hbm_mshr_i) : 32'd0) |
        ((ev_k_byp_clr_mv || ev_k_prom_rd_end) ? (32'd1 << bk_rq_id) : 32'd0) |
        (ev_l1_rd_end ? (32'd1 << c_eg_mshr) : 32'd0) |
        (ev_m0a_wr_dbc ? (32'd1 << dbc_ov_mshr) : 32'd0) |
        (ev_m0_b0_cap ? (32'd1 << inst1w_mshr) : 32'd0) |
        ((ev_m1_done || ev_m1b_done) ? (32'd1 << hbm_wr_mshr) : 32'd0) |
        (ev_m4b_done ? (32'd1 << bk_wr_mshr) : 32'd0);

    // Parallel 8-bit cs_v & cs_is_ldr1 bitmasks
    wire ev_c_gpu_wr_cs = fe_do_alloc_mshr && fe2_is_gpu512 && fe2_wr;
    wire ev_cs_launch   = ev_c_gpu_wr_cs || bh_g_hbm_dec || bh_g_vbq_lazy || bh_g_drn7;
    wire ev_cs_ldr1_val = (bh_g_hbm_dec && (hbm_pick_chunk_q == 5'd1)) ||
                          (bh_g_vbq_lazy && vbq_is_ldr1[vbq_lazy_idx_q]);
    wire [7:0] csv_set_m      = ev_cs_launch ? (8'd1 << cs_free_idx) : 8'd0;
    wire [7:0] cs_ldr1_set_m  = (ev_cs_launch && ev_cs_ldr1_val) ? (8'd1 << cs_free_idx) : 8'd0;
    wire [7:0] csv_clr_m      = ev_l_clr_cs ? (8'd1 << c_skid_slot) : 8'd0;

    // Parallel 1-hot BeatBuf SRAM control (all 15 ops mutually exclusive by construction!)
    wire buf_wr_any = ev_d_wcol_k2_go || ev_j_vbq_b || ev_j_drn_b || ev_j_zc_b || ev_k_byp_b0_buf || ev_l2_go || ev_l3_go || ev_l4_go;
    wire buf_rd_any = rd_want_ov || rd_want_inst1w || rd_want_m1 || rd_want_m4b || rd_want_vbq || rd_want_drn || rd_want_zc;
    wire [7:0] buf_addr_par =
        (ev_d_wcol_k2_go ? {2'b00, wcol_mshr_idx, wcol_idx[0]} : 8'd0) |
        (ev_j_vbq_b      ? {3'b100, vbq_beat} : 8'd0) |
        (ev_j_drn_b      ? {3'b101, drain_beat} : 8'd0) |
        (ev_j_zc_b       ? {3'b110, zc_beat} : 8'd0) |
        (ev_k_byp_b0_buf ? {3'b111, bk_rq_id} : 8'd0) |
        (ev_l2_go        ? {3'b010, c_skid_cnt} : 8'd0) |
        (ev_l3_go        ? {3'b011, c_eg_mshr[0], c_skid_cnt[3:0]} : 8'd0) |
        (ev_l4_go        ? {3'b101, c_skid_cnt} : 8'd0) |
        (rd_want_ov      ? {2'b00, dbc_ov_mshr, (dbc_ov_st == 3'd4)} : 8'd0) |
        (rd_want_inst1w  ? {3'b111, inst1w_mshr} : 8'd0) |
        (rd_want_m1      ? ((hbm_wr_owner == 2'd2) ? {3'b010, hbm_wr_idx[4:0]} : {2'b00, hbm_wr_mshr, hbm_wr_idx[0]}) : 8'd0) |
        (rd_want_m4b     ? {2'b00, bk_wr_mshr, bk_wr_idx[0]} : 8'd0) |
        (rd_want_vbq     ? ((vbq_state == 4'd3) ? {3'b011, vbq_hbm_eb, vbq_beat[3:0]} : {3'b100, vbq_beat}) : 8'd0) |
        (rd_want_drn     ? {3'b101, drain_beat} : 8'd0) |
        (rd_want_zc      ? {3'b110, zc_beat} : 8'd0);
    wire [255:0] buf_wdata_par =
        ev_d_wcol_k2_go ? host_wdata :
        (ev_j_vbq_b || ev_j_drn_b || ev_j_zc_b) ? hbm_rq_d :
        ev_k_byp_b0_buf ? bk_rq_d : c_skid_d;

    // Parallel 1-hot 2-Bank DBC SRAM control (all 7 ops mutually exclusive by construction!)
    wire ev_e_coal_rd = coal_has_rdy && (dbc_rd_pend == 2'd0) && !fe_host_rdata_busy &&
                        !dbc_port_wr_busy && !fe_doing_dbc_rd && !dbc0_sram_ce;
    wire dbc_wr_any = ev_d_wcol_k0_b1 || ev_k_prom_odd || ev_l1_odd || ev_m0a_wr_dbc;
    wire dbc_ce_any = fe_doing_dbc_rd || ev_e_coal_rd || dbc_wr_any || ev_m2_rd_dbc;
    wire [8:0] dbc_addr_par =
        (fe_doing_dbc_rd ? {fe2_dbc_set, fe2_dbc_hit_way, fe2_subline} : 9'd0) |
        (ev_e_coal_rd    ? {coal_dbc_ent[coal_rdy_idx], coal_subline[coal_rdy_idx]} : 9'd0) |
        (ev_d_wcol_k0_b1 ? {wcol_dbc_ent, wcol_subl} : 9'd0) |
        (ev_k_prom_odd   ? {ev_k_dbc_e, (m_subline[bk_rq_id] + m_beat_cnt[bk_rq_id][3:1])} : 9'd0) |
        (ev_l1_odd       ? {c_skid_dbc_ent, c_skid_cnt[3:1]} : 9'd0) |
        (ev_m0a_wr_dbc   ? {dbc_ov_ent, dbc_ov_subl} : 9'd0) |
        (ev_m2_rd_dbc    ? {vbq_dbc_ent[vbq_cur], vbq_beat[3:1]} : 9'd0);
    wire [255:0] dbc0_wdata_par =
        ev_d_wcol_k0_b1 ? wcol_b0 :
        ev_k_prom_odd   ? bk_fill_even_q :
        ev_l1_odd       ? dbc_fill_even_q : dbc_ov_b0;
    wire [255:0] dbc1_wdata_par =
        ev_d_wcol_k0_b1 ? host_wdata :
        ev_k_prom_odd   ? bk_rq_d :
        ev_l1_odd       ? c_skid_d : buf_sram_rdata;

    // Parallel 1-hot HBM Write Data Stream mux (all 7 sources mutually exclusive!)
    wire hbm_wd_push = ev_d_wcol_k1_go || ev_m0_send_b0 || ev_m0_send_b1 || ev_m1_send || ev_m1b_send ||
                       ev_m2_send || ev_m3_send || ev_m6_send || ev_m6_tag_send;
    wire [255:0] hbm_wd_data_par =
        ev_d_wcol_k1_go ? host_wdata :
        ev_m0_send_b0   ? inst1w_b0 :
        ev_m0_send_b1   ? inst1w_b1 :
        ev_m2_send      ? (vbq_beat[0] ? vbq_dbc_odd_q : dbc0_data_rdata) :
        ev_m6_tag_send  ? {199'd0, zc_dst_off_q, zc_dst_slab_q, 32'd0} : buf_sram_rdata;
    wire hbm_wd_last_par =
        (ev_d_wcol_k1_go && (wcol_rem == 8'd1)) ||
        ev_m0_send_b1 ||
        ((ev_m1_send || ev_m1b_send) && (hbm_wr_rem == 8'd1)) ||
        ev_m2_done ||
        (ev_m3_send && ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b)) ||
        (ev_m6_send && (zc_beat + 5'd1 >= zc_bursts)) ||
        ev_m6_tag_send;

    // Parallel Roofline Accumulator Event Mux (replaces 10-deep serial cascade across C..M4b!)
    wire rf_ev_c     = (ev_c_zero_hit || ev_c_dbc_hit) && (fe2_chunk <= 5'd1);
    wire rf_ev_d     = ev_d_wcol_k1_go && (wcol_rem == 8'd1) && wcol_is_1w && (wcol_chunk <= 5'd1);
    wire rf_ev_j1    = ev_j_hum_hit_end && hum_is_1w[hbm_hum_i] && (hum_chunk[hbm_hum_i] <= 5'd1);
    wire rf_ev_j2    = ev_j_dir_end && (m_chunk[hbm_mshr_i] <= 5'd1);
    wire rf_ev_kb    = ev_k_byp_last && (m_chunk[bk_rq_id] <= 5'd1);
    wire rf_ev_kp    = ev_k_prom_last && (m_chunk[bk_rq_id] <= 5'd1);
    wire rf_ev_l1    = ev_l1_last && (c_skid_chunk <= 5'd1);
    wire rf_ev_m1b   = ev_m1b_done && (m_chunk[hbm_wr_mshr] <= 5'd1);
    wire rf_ev_m4b   = ev_m4b_done && (m_chunk[bk_wr_mshr] <= 5'd1);
    reg        rf_mux_en;
    reg        rf_mux_ch;
    reg [11:0] rf_mux_lat;
    reg [11:0] rf_mux_hbm;
    reg [7:0]  rf_mux_bkr;
    reg [7:0]  rf_mux_bkw;
    reg        rf_mux_miss;
    always @(*) begin
        rf_mux_en = 1'b0; rf_mux_ch = 1'b0; rf_mux_lat = 12'd0;
        rf_mux_hbm = 12'd0; rf_mux_bkr = 8'd0; rf_mux_bkw = 8'd0; rf_mux_miss = 1'b0;
        if (rf_ev_m4b) begin
            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[bk_wr_mshr][0];
            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[bk_wr_mshr]; rf_mux_miss = 1'b1;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_wr_mshr]};
            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_wr_mshr]};
        end else if (rf_ev_m1b) begin
            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[hbm_wr_mshr][0];
            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[hbm_wr_mshr]; rf_mux_miss = 1'b0;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[hbm_wr_mshr]};
            rf_mux_bkr = {3'd0, m_bk_r_acc[hbm_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[hbm_wr_mshr]};
        end else if (rf_ev_l1) begin
            rf_mux_en = 1'b1; rf_mux_ch = c_skid_chunk[0];
            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[c_eg_mshr]; rf_mux_miss = 1'b0;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[c_eg_mshr]};
        end else if (rf_ev_kp) begin
            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[bk_rq_id][0];
            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[bk_rq_id]; rf_mux_miss = 1'b1;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_rq_id]} + 12'd16;
            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_rq_id]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_rq_id]};
        end else if (rf_ev_kb) begin
            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[bk_rq_id][0];
            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[bk_rq_id]; rf_mux_miss = 1'b1;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_rq_id]} + ((!m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B)) ? 12'd2 : 12'd0);
            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_rq_id]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_rq_id]};
        end else if (rf_ev_j2) begin
            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[hbm_mshr_i][0];
            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[hbm_mshr_i]; rf_mux_miss = 1'b0;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[hbm_mshr_i]};
            rf_mux_bkr = {3'd0, m_bk_r_acc[hbm_mshr_i]}; rf_mux_bkw = {3'd0, m_bk_w_acc[hbm_mshr_i]};
        end else if (rf_ev_j1) begin
            rf_mux_en = 1'b1; rf_mux_ch = hum_chunk[hbm_hum_i][0];
            rf_mux_lat = rf_cyc_cnt - hum_issue_cyc[hbm_hum_i]; rf_mux_miss = 1'b0;
            rf_mux_hbm = 12'd2;
        end else if (rf_ev_d) begin
            rf_mux_en = 1'b1; rf_mux_ch = wcol_chunk[0];
            rf_mux_lat = 12'd16; rf_mux_hbm = 12'd2;
        end else if (rf_ev_c) begin
            rf_mux_en = 1'b1; rf_mux_ch = fe2_chunk[0];
            rf_mux_lat = 12'd4;
        end
    end
"""

    s = must_replace(
        s,
        "    reg [24:0] tmp_slab_addr;\n"
        "\n"
        "    always @(posedge clk) begin\n",
        "    reg [24:0] tmp_slab_addr;\n"
        + h4_wires + "\n"
        "    always @(posedge clk) begin\n",
        "H4 parallel event wires",
    )

    # Now commit ALL 8 parallelized multi-writer registers in ONE single place right at the top of main always block!
    s = must_replace(
        s,
        "            dbc0_sram_ce      <= 1'b0;\n"
        "            dbc0_sram_we      <= 1'b0;\n"
        "            dbc1_sram_ce      <= 1'b0;\n"
        "            dbc1_sram_we      <= 1'b0;\n"
        "            buf_sram_ce       <= 1'b0;\n"
        "            buf_sram_we       <= 1'b0;\n"
        "            mbpf_sram_ce      <= 1'b0;\n"
        "            mbpf_sram_we      <= 1'b0;\n"
        "            rf_acc_en_q       <= 1'b0;\n"
        "            rf_acc_miss_q     <= 1'b0;\n"
        "            gpu_acc_en_q      <= 1'b0;\n"
        "            z512_alloc_req     <= 1'b0;\n"
        "            z512_free_push_req <= 1'b0;\n"
        "\n"
        "            // Cut C1: Refresh registered DBC victim table every cycle; clear cooldown unless mutated below\n"
        "            dbc_set_vic_busy_q  <= dbc_set_vic_busy;\n"
        "            dbc_set_vic_dirty_q <= dbc_set_vic_dirty;\n"
        "            dbc_set_cooldown    <= 16'd0;\n",
        "            mbpf_sram_ce      <= 1'b0;\n"
        "            mbpf_sram_we      <= 1'b0;\n"
        "            gpu_acc_en_q      <= 1'b0;\n"
        "            z512_alloc_req     <= 1'b0;\n"
        "            z512_free_push_req <= 1'b0;\n"
        "\n"
        "            // Stage-H4: Single-Level Parallel Bitmask & 1-Hot Commits (0 serial cascade!)\n"
        "            dbc_set_vic_busy_q  <= dbc_set_vic_busy;\n"
        "            dbc_set_vic_dirty_q <= dbc_set_vic_dirty;\n"
        "            dbc_set_cooldown    <= dbc_cd_next;\n"
        "            dbc_v               <= ev_dbc_flush_all ? 64'd0 : ((dbc_v & ~dbc_v_clr_m) | dbc_v_set_m);\n"
        "            dbc_d               <= ev_dbc_flush_all ? 64'd0 : ((dbc_d & ~dbc_d_clr_m) | dbc_d_set_m);\n"
        "            m_valid             <= (m_valid & ~mv_clr_m) | mv_set_m;\n"
        "            cs_v                <= (cs_v & ~csv_clr_m) | csv_set_m;\n"
        "            cs_is_ldr1          <= (cs_is_ldr1 & ~csv_clr_m) | cs_ldr1_set_m;\n"
        "            buf_sram_ce         <= buf_wr_any || buf_rd_any;\n"
        "            buf_sram_we         <= buf_wr_any;\n"
        "            if (buf_wr_any || buf_rd_any) buf_sram_addr <= buf_addr_par;\n"
        "            if (buf_wr_any) buf_sram_wdata <= buf_wdata_par;\n"
        "            dbc0_sram_ce        <= dbc_ce_any;\n"
        "            dbc0_sram_we        <= dbc_wr_any;\n"
        "            dbc1_sram_ce        <= dbc_ce_any;\n"
        "            dbc1_sram_we        <= dbc_wr_any;\n"
        "            if (dbc_ce_any) begin\n"
        "                dbc0_sram_addr <= dbc_addr_par;\n"
        "                dbc1_sram_addr <= dbc_addr_par;\n"
        "            end\n"
        "            if (dbc_wr_any) begin\n"
        "                dbc0_data_wdata <= dbc0_wdata_par;\n"
        "                dbc1_data_wdata <= dbc1_wdata_par;\n"
        "            end\n"
        "            if (hbm_wd_push) begin\n"
        "                hbm_wdata_valid <= 1'b1;\n"
        "                hbm_wdata       <= hbm_wd_data_par;\n"
        "                hbm_wdata_last  <= hbm_wd_last_par;\n"
        "            end else if (hbm_wdata_valid && hbm_wdata_ready) begin\n"
        "                hbm_wdata_valid <= 1'b0;\n"
        "            end\n"
        "            rf_acc_en_q   <= rf_mux_en;\n"
        "            if (rf_mux_en) begin\n"
        "                rf_acc_ch_q   <= rf_mux_ch;\n"
        "                rf_acc_lat_q  <= rf_mux_lat;\n"
        "                rf_acc_hbm_q  <= rf_mux_hbm;\n"
        "                rf_acc_bkr_q  <= rf_mux_bkr;\n"
        "                rf_acc_bkw_q  <= rf_mux_bkw;\n"
        "                rf_acc_miss_q <= rf_mux_miss;\n"
        "            end else begin\n"
        "                rf_acc_miss_q <= 1'b0;\n"
        "            end\n",
        "H4 unified parallel commits",
    )

    # Remove old scattered writes inside the main always body (after the unified commit block!)
    # Strip them cleanly from the body section (between "gpu_active_pt_d1 && !stat_gpu_active_pt" and "endmodule")
    def strip_scattered_writes(sec: str) -> str:
        # Remove the old hbm_wdata_valid handshake clear (now handled in unified hbm_wd_push)
        sec = sec.replace("            if (hbm_wdata_valid && hbm_wdata_ready) hbm_wdata_valid <= 1'b0;\n", "")
        out_lines = []
        drop_prefixes = (
            "dbc_set_cooldown",
            "dbc_v[", "dbc_v ",
            "dbc_d[", "dbc_d ",
            "m_valid[",
            "cs_v[",
            "cs_is_ldr1[",
            "buf_sram_ce", "buf_sram_we", "buf_sram_addr", "buf_sram_wdata",
            "dbc0_sram_ce", "dbc0_sram_we", "dbc0_sram_addr", "dbc0_data_wdata",
            "dbc1_sram_ce", "dbc1_sram_we", "dbc1_sram_addr", "dbc1_data_wdata",
            "hbm_wdata_valid", "hbm_wdata ", "hbm_wdata_last",
            "rf_acc_en_q", "rf_acc_ch_q", "rf_acc_lat_q", "rf_acc_miss_q",
            "rf_acc_hbm_q", "rf_acc_bkr_q", "rf_acc_bkw_q",
        )
        skip_cont = False
        for line in sec.splitlines(keepends=True):
            if skip_cont:
                if ";" in line:
                    skip_cont = False
                continue
            st = line.lstrip()
            # Special single-line `if (fe2_wr) dbc_d[...] <= 1'b1;`
            if st.startswith("if (fe2_wr) dbc_d["):
                continue
            if "<=" in st and any(st.startswith(p) for p in drop_prefixes):
                if ";" not in st:
                    skip_cont = True
                continue
            out_lines.append(line)
        return "".join(out_lines)

    s = replace_section(
        s,
        "            // Clear idle-tag-only DBC entries on GPU PT -> Comp 512B promotion!\n",
        "endmodule",
        strip_scattered_writes,
        "H4 strip scattered multi-writer assigns",
    )

    return s
