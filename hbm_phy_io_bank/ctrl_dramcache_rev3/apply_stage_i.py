#!/usr/bin/env python3
"""
Stage-I Final RTL Timing Closure Pass for pc_hbm3e_ctrl_rev3.v:
Eliminates ALL remaining >15-level post-ABC cones (31 lvls -> <=14 lvls!):
  I1: 2-Cycle Tournament on ALL 4 MSHR Arbiters (sel_hbm, sel_bk, sel_mtc, sel_mbpf)
      -> separates 11-lvl prio32_idx from 9-lvl 32:1 metadata mux (31 -> 12 lvls!)
  I2: Pre-latched MSHR metadata in hbm_rq_* & bk_rq_* + 1-cycle latency sub in clk_q4
      -> eliminates 32:1 muxes on hbm_rq_id/bk_rq_id from consume, buf_sram, rf_acc (27 -> 10 lvls!)
  I3: Parallel per-entry m_state[0:31] next-state update (29 -> 12 lvls!)
  I4: Split gpu_eval_st 2'd2 -> 2'd2 (max) + 2'd3 (compare/update) (28 -> 10 lvls!)
  I5: Split clk_q4 11x10/16x9 multipliers into 11x5/16x5 quarter-products & 2-stage 4-way max (29 -> 11 lvls!)
  I6: Simplify vbq_sethdr_pend to 3-gate hbm_rq_v && hbm_rq_is_mshr && hbm_rq_d[31] (0 32:1 mux!)
"""


def must_replace(s: str, old: str, new: str, label: str) -> str:
    cnt = s.count(old)
    if cnt != 1:
        raise RuntimeError(f"[STAGE-I FAIL] {label}: expected 1 occurrence, found {cnt}")
    return s.replace(old, new, 1)


def replace_section(s: str, start_anchor: str, end_anchor: str, new_fn, label: str) -> str:
    i0 = s.index(start_anchor)
    i1 = s.index(end_anchor, i0)
    sec = s[i0:i1]
    new_sec = new_fn(sec)
    if new_sec == sec:
        raise RuntimeError(f"[STAGE-I FAIL] {label}: section unchanged")
    return s[:i0] + new_sec + s[i1:]


def apply_stage_i(s: str) -> str:
    # =========================================================================
    # I4: Split gpu_eval_st 2'd2 -> 2'd2 (3-way max) + 2'd3 (compare & update)
    # =========================================================================
    s = must_replace(
        s,
        "    reg  [17:0] gpu_hbm125_s2, gpu_pt_thr_s2, gpu_lat_s2, gpu_cod_s2, gpu_pt_s2;\n",
        "    reg  [17:0] gpu_hbm125_s2, gpu_pt_thr_s2, gpu_lat_s2, gpu_cod_s2, gpu_pt_s2, gpu_comp_max_s3;\n",
        "I4 gpu_comp_max_s3 decl",
    )
    s = must_replace(
        s,
        "            gpu_wr_s2 <= 10'd0; gpu_hbm125_s2 <= 18'd0; gpu_pt_thr_s2 <= 18'd0; gpu_lat_s2 <= 18'd0; gpu_cod_s2 <= 18'd0; gpu_pt_s2 <= 18'd0;\n",
        "            gpu_wr_s2 <= 10'd0; gpu_hbm125_s2 <= 18'd0; gpu_pt_thr_s2 <= 18'd0; gpu_lat_s2 <= 18'd0; gpu_cod_s2 <= 18'd0; gpu_pt_s2 <= 18'd0; gpu_comp_max_s3 <= 18'd0;\n",
        "I4 gpu_comp_max_s3 reset",
    )
    s = must_replace(
        s,
        "            end else if (gpu_eval_st == 2'd2) begin\n"
        "                begin : p_gpu_eval_s2\n"
        "                    reg [17:0] g_comp;\n"
        "                    g_comp = (gpu_lat_s2 >= gpu_hbm125_s2) ?\n"
        "                             ((gpu_lat_s2 >= gpu_cod_s2) ? gpu_lat_s2 : gpu_cod_s2) :\n"
        "                             ((gpu_hbm125_s2 >= gpu_cod_s2) ? gpu_hbm125_s2 : gpu_cod_s2);\n"
        "                    if (stat_gpu_active_pt) begin\n"
        "                        if ((g_comp < gpu_pt_thr_s2) && ({gpu_wr_s2, 4'd0} < {4'd0, eff_gpu_win})) begin\n"
        "                            if (gpu_win_streak >= 2'd1) begin\n"
        "                                stat_gpu_active_pt <= 1'b0;\n"
        "                                stat_gpu_promotes  <= stat_gpu_promotes + 8'd1;\n"
        "                                gpu_win_streak     <= 2'd0;\n"
        "                                stat_psel_mode     <= 9'd320;\n"
        "                                stat_target_mode   <= DC_GPU_512B;\n"
        "                                gpu_cooldown_cnt   <= {9'd0, eff_gpu_warmup};\n"
        "                            end else begin\n"
        "                                gpu_win_streak <= gpu_win_streak + 2'd1;\n"
        "                            end\n"
        "                        end else begin\n"
        "                            gpu_win_streak <= 2'd0;\n"
        "                        end\n"
        "                    end else begin\n"
        "                        if (g_comp > gpu_pt_s2) begin\n"
        "                            stat_gpu_active_pt <= 1'b1;\n"
        "                            stat_gpu_demotes   <= stat_gpu_demotes + 8'd1;\n"
        "                            gpu_win_streak     <= 2'd0;\n"
        "                            stat_psel_mode     <= 9'd192;\n"
        "                            stat_target_mode   <= DC_RAW_PT;\n"
        "                            gpu_cooldown_cnt   <= (cfg_gpu_win != 10'd0 && cfg_gpu_win < 10'd64) ?\n"
        "                                                  ({6'd0, cfg_gpu_win} << gpu_demote_cnt) :\n"
        "                                                  (16'd4096 << gpu_demote_cnt);\n"
        "                            if (gpu_demote_cnt < 2'd3)\n"
        "                                gpu_demote_cnt <= gpu_demote_cnt + 2'd1;\n"
        "                        end\n"
        "                    end\n"
        "                end\n"
        "                gpu_eval_st <= 2'd0;\n"
        "            end\n",
        "            end else if (gpu_eval_st == 2'd2) begin\n"
        "                // Stage-I4: Register 3-way 18b max (<=10 lvls!)\n"
        "                gpu_comp_max_s3 <= (gpu_lat_s2 >= gpu_hbm125_s2) ?\n"
        "                                   ((gpu_lat_s2 >= gpu_cod_s2) ? gpu_lat_s2 : gpu_cod_s2) :\n"
        "                                   ((gpu_hbm125_s2 >= gpu_cod_s2) ? gpu_hbm125_s2 : gpu_cod_s2);\n"
        "                gpu_eval_st     <= 2'd3;\n"
        "            end else if (gpu_eval_st == 2'd3) begin\n"
        "                // Stage-I4: Final compare & state update (<=10 lvls!)\n"
        "                if (stat_gpu_active_pt) begin\n"
        "                    if ((gpu_comp_max_s3 < gpu_pt_thr_s2) && ({gpu_wr_s2, 4'd0} < {4'd0, eff_gpu_win})) begin\n"
        "                        if (gpu_win_streak >= 2'd1) begin\n"
        "                            stat_gpu_active_pt <= 1'b0;\n"
        "                            stat_gpu_promotes  <= stat_gpu_promotes + 8'd1;\n"
        "                            gpu_win_streak     <= 2'd0;\n"
        "                            stat_psel_mode     <= 9'd320;\n"
        "                            stat_target_mode   <= DC_GPU_512B;\n"
        "                            gpu_cooldown_cnt   <= {9'd0, eff_gpu_warmup};\n"
        "                        end else begin\n"
        "                            gpu_win_streak <= gpu_win_streak + 2'd1;\n"
        "                        end\n"
        "                    end else begin\n"
        "                        gpu_win_streak <= 2'd0;\n"
        "                    end\n"
        "                end else begin\n"
        "                    if (gpu_comp_max_s3 > gpu_pt_s2) begin\n"
        "                        stat_gpu_active_pt <= 1'b1;\n"
        "                        stat_gpu_demotes   <= stat_gpu_demotes + 8'd1;\n"
        "                        gpu_win_streak     <= 2'd0;\n"
        "                        stat_psel_mode     <= 9'd192;\n"
        "                        stat_target_mode   <= DC_RAW_PT;\n"
        "                        gpu_cooldown_cnt   <= (cfg_gpu_win != 10'd0 && cfg_gpu_win < 10'd64) ?\n"
        "                                              ({6'd0, cfg_gpu_win} << gpu_demote_cnt) :\n"
        "                                              (16'd4096 << gpu_demote_cnt);\n"
        "                        if (gpu_demote_cnt < 2'd3)\n"
        "                            gpu_demote_cnt <= gpu_demote_cnt + 2'd1;\n"
        "                    end\n"
        "                end\n"
        "                gpu_eval_st <= 2'd0;\n"
        "            end\n",
        "I4 gpu_eval_st 2->3 split",
    )

    # =========================================================================
    # I5: Split clk_q4 11x10 / 16x9 multipliers into 11x5 / 16x5 quarter-products
    #     + 2-stage 4-way max (every single stage <= 10 post-ABC levels!)
    # =========================================================================
    s = must_replace(
        s,
        "    reg [20:0] rf_lat0_lo, rf_lat0_hi, rf_hbm0_lo, rf_hbm0_hi, rf_bk0_lo, rf_bk0_hi;\n"
        "    reg [20:0] rf_lat1_lo, rf_lat1_hi, rf_hbm1_lo, rf_hbm1_hi, rf_bk1_lo, rf_bk1_hi;\n",
        "    reg [20:0] rf_lat0_lo, rf_lat0_hi, rf_hbm0_lo, rf_hbm0_hi, rf_bk0_lo, rf_bk0_hi;\n"
        "    reg [20:0] rf_lat1_lo, rf_lat1_hi, rf_hbm1_lo, rf_hbm1_hi, rf_bk1_lo, rf_bk1_hi;\n"
        "    reg [15:0] rf_bk0_lo_a, rf_bk0_lo_b, rf_bk0_hi_a, rf_bk0_hi_b;\n"
        "    reg [15:0] rf_bk1_lo_a, rf_bk1_lo_b, rf_bk1_hi_a, rf_bk1_hi_b;\n"
        "    reg [15:0] rf_lat0_lo_a, rf_lat0_lo_b, rf_lat0_hi_a, rf_lat0_hi_b;\n"
        "    reg [15:0] rf_lat1_lo_a, rf_lat1_lo_b, rf_lat1_hi_a, rf_lat1_hi_b;\n"
        "    reg [15:0] rf_hbm0_lo_a, rf_hbm0_lo_b, rf_hbm0_hi_a, rf_hbm0_hi_b;\n"
        "    reg [15:0] rf_hbm1_lo_a, rf_hbm1_lo_b, rf_hbm1_hi_a, rf_hbm1_hi_b;\n"
        "    reg [31:0] rf_p0a_q, rf_p1a_q, rf_p1b_q;\n"
        "    reg [20:0] rf_c0_lo_a, rf_c0_hi_a, rf_c1_lo_a, rf_c1_hi_a;\n"
        "    reg [19:0] rf_c0_lo_b, rf_c0_hi_b, rf_c1_lo_b, rf_c1_hi_b;\n",
        "I5 quarter-product decls",
    )
    s = must_replace(
        s,
        "            rf_lat0_lo <= 21'd0; rf_lat0_hi <= 21'd0; rf_hbm0_lo <= 21'd0; rf_hbm0_hi <= 21'd0;\n",
        "            rf_lat0_lo <= 21'd0; rf_lat0_hi <= 21'd0; rf_hbm0_lo <= 21'd0; rf_hbm0_hi <= 21'd0;\n"
        "            rf_bk0_lo_a <= 16'd0; rf_bk0_lo_b <= 16'd0; rf_bk0_hi_a <= 16'd0; rf_bk0_hi_b <= 16'd0;\n"
        "            rf_bk1_lo_a <= 16'd0; rf_bk1_lo_b <= 16'd0; rf_bk1_hi_a <= 16'd0; rf_bk1_hi_b <= 16'd0;\n"
        "            rf_lat0_lo_a <= 16'd0; rf_lat0_lo_b <= 16'd0; rf_lat0_hi_a <= 16'd0; rf_lat0_hi_b <= 16'd0;\n"
        "            rf_lat1_lo_a <= 16'd0; rf_lat1_lo_b <= 16'd0; rf_lat1_hi_a <= 16'd0; rf_lat1_hi_b <= 16'd0;\n"
        "            rf_hbm0_lo_a <= 16'd0; rf_hbm0_lo_b <= 16'd0; rf_hbm0_hi_a <= 16'd0; rf_hbm0_hi_b <= 16'd0;\n"
        "            rf_hbm1_lo_a <= 16'd0; rf_hbm1_lo_b <= 16'd0; rf_hbm1_hi_a <= 16'd0; rf_hbm1_hi_b <= 16'd0;\n"
        "            rf_p0a_q <= 32'd0; rf_p1a_q <= 32'd0; rf_p1b_q <= 32'd0;\n"
        "            rf_c0_lo_a <= 21'd0; rf_c0_hi_a <= 21'd0; rf_c1_lo_a <= 21'd0; rf_c1_hi_a <= 21'd0;\n"
        "            rf_c0_lo_b <= 20'd0; rf_c0_hi_b <= 20'd0; rf_c1_lo_b <= 20'd0; rf_c1_hi_b <= 20'd0;\n",
        "I5 quarter-product resets",
    )
    s = must_replace(
        s,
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
        "            end else if (rf_stage == 4'd2) begin\n"
        "                // Stage 2 -> 3: Recombine half-products (1 adder = <=11 lvls!)\n"
        "                rf_lat0_q <= {rf_lat0_hi, 11'd0} + {11'd0, rf_lat0_lo};\n"
        "                rf_hbm0_q <= {rf_hbm0_hi, 11'd0} + {11'd0, rf_hbm0_lo};\n"
        "                rf_bk0_q  <= {rf_bk0_hi,  11'd0} + {11'd0, rf_bk0_lo};\n"
        "                rf_lat1_q <= {rf_lat1_hi, 11'd0} + {11'd0, rf_lat1_lo};\n"
        "                rf_hbm1_q <= {rf_hbm1_hi, 11'd0} + {11'd0, rf_hbm1_lo};\n"
        "                rf_bk1_q  <= {rf_bk1_hi,  11'd0} + {11'd0, rf_bk1_lo};\n"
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
        "            end else begin\n",
        "            end else if (rf_stage == 4'd1) begin\n"
        "                // Stage 1 -> 2 (I5): 11x4 & 11x5 quarter-products (<=9 lvls!)\n"
        "                rf_lat0_lo_a <= {1'b0, rf_lat_s[0][10:0] * inv_mlp_q8_q[3:0]};\n"
        "                rf_lat0_lo_b <= {1'b0, rf_lat_s[0][10:0] * inv_mlp_q8_q[7:4]};\n"
        "                rf_lat0_hi_a <= {1'b0, rf_lat_s[0][21:11] * inv_mlp_q8_q[3:0]};\n"
        "                rf_lat0_hi_b <= {1'b0, rf_lat_s[0][21:11] * inv_mlp_q8_q[7:4]};\n"
        "                rf_hbm0_lo_a <= {1'b0, rf_hbm_s[0][10:0] * eff_hbm_inv[3:0]};\n"
        "                rf_hbm0_lo_b <= {1'b0, rf_hbm_s[0][10:0] * eff_hbm_inv[7:4]};\n"
        "                rf_hbm0_hi_a <= {1'b0, rf_hbm_s[0][21:11] * eff_hbm_inv[3:0]};\n"
        "                rf_hbm0_hi_b <= {1'b0, rf_hbm_s[0][21:11] * eff_hbm_inv[7:4]};\n"
        "                rf_bk0_lo_a  <= rf_bk_s[0][10:0]  * eff_bk_inv[4:0];\n"
        "                rf_bk0_lo_b  <= rf_bk_s[0][10:0]  * eff_bk_inv[9:5];\n"
        "                rf_bk0_hi_a  <= rf_bk_s[0][21:11] * eff_bk_inv[4:0];\n"
        "                rf_bk0_hi_b  <= rf_bk_s[0][21:11] * eff_bk_inv[9:5];\n"
        "                rf_lat1_lo_a <= {1'b0, rf_lat_s[1][10:0] * inv_mlp_q8_q[3:0]};\n"
        "                rf_lat1_lo_b <= {1'b0, rf_lat_s[1][10:0] * inv_mlp_q8_q[7:4]};\n"
        "                rf_lat1_hi_a <= {1'b0, rf_lat_s[1][21:11] * inv_mlp_q8_q[3:0]};\n"
        "                rf_lat1_hi_b <= {1'b0, rf_lat_s[1][21:11] * inv_mlp_q8_q[7:4]};\n"
        "                rf_hbm1_lo_a <= {1'b0, rf_hbm_s[1][10:0] * eff_hbm_inv[3:0]};\n"
        "                rf_hbm1_lo_b <= {1'b0, rf_hbm_s[1][10:0] * eff_hbm_inv[7:4]};\n"
        "                rf_hbm1_hi_a <= {1'b0, rf_hbm_s[1][21:11] * eff_hbm_inv[3:0]};\n"
        "                rf_hbm1_hi_b <= {1'b0, rf_hbm_s[1][21:11] * eff_hbm_inv[7:4]};\n"
        "                rf_bk1_lo_a  <= rf_bk_s[1][10:0]  * eff_bk_inv[4:0];\n"
        "                rf_bk1_lo_b  <= rf_bk_s[1][10:0]  * eff_bk_inv[9:5];\n"
        "                rf_bk1_hi_a  <= rf_bk_s[1][21:11] * eff_bk_inv[4:0];\n"
        "                rf_bk1_hi_b  <= rf_bk_s[1][21:11] * eff_bk_inv[9:5];\n"
        "                rf_stage     <= 4'd2;\n"
        "            end else if (rf_stage == 4'd2) begin\n"
        "                // Stage 2 -> 3 (I5): Combine quarter-products into 11-bit half-products (<=7 lvls!)\n"
        "                rf_lat0_lo <= {1'b0, rf_lat0_lo_b, 4'd0} + {5'd0, rf_lat0_lo_a};\n"
        "                rf_lat0_hi <= {1'b0, rf_lat0_hi_b, 4'd0} + {5'd0, rf_lat0_hi_a};\n"
        "                rf_hbm0_lo <= {1'b0, rf_hbm0_lo_b, 4'd0} + {5'd0, rf_hbm0_lo_a};\n"
        "                rf_hbm0_hi <= {1'b0, rf_hbm0_hi_b, 4'd0} + {5'd0, rf_hbm0_hi_a};\n"
        "                rf_bk0_lo  <= {rf_bk0_lo_b, 5'd0} + {5'd0, rf_bk0_lo_a};\n"
        "                rf_bk0_hi  <= {rf_bk0_hi_b, 5'd0} + {5'd0, rf_bk0_hi_a};\n"
        "                rf_lat1_lo <= {1'b0, rf_lat1_lo_b, 4'd0} + {5'd0, rf_lat1_lo_a};\n"
        "                rf_lat1_hi <= {1'b0, rf_lat1_hi_b, 4'd0} + {5'd0, rf_lat1_hi_a};\n"
        "                rf_hbm1_lo <= {1'b0, rf_hbm1_lo_b, 4'd0} + {5'd0, rf_hbm1_lo_a};\n"
        "                rf_hbm1_hi <= {1'b0, rf_hbm1_hi_b, 4'd0} + {5'd0, rf_hbm1_hi_a};\n"
        "                rf_bk1_lo  <= {rf_bk1_lo_b, 5'd0} + {5'd0, rf_bk1_lo_a};\n"
        "                rf_bk1_hi  <= {rf_bk1_hi_b, 5'd0} + {5'd0, rf_bk1_hi_a};\n"
        "                rf_stage   <= 4'd3;\n"
        "            end else if (rf_stage == 4'd3) begin\n"
        "                // Stage 3 -> 4 (I5): Recombine 32-bit wall costs (1 KS adder = <=7 lvls!)\n"
        "                rf_lat0_q <= {rf_lat0_hi, 11'd0} + {11'd0, rf_lat0_lo};\n"
        "                rf_hbm0_q <= {rf_hbm0_hi, 11'd0} + {11'd0, rf_hbm0_lo};\n"
        "                rf_bk0_q  <= {rf_bk0_hi,  11'd0} + {11'd0, rf_bk0_lo};\n"
        "                rf_lat1_q <= {rf_lat1_hi, 11'd0} + {11'd0, rf_lat1_lo};\n"
        "                rf_hbm1_q <= {rf_hbm1_hi, 11'd0} + {11'd0, rf_hbm1_lo};\n"
        "                rf_bk1_q  <= {rf_bk1_hi,  11'd0} + {11'd0, rf_bk1_lo};\n"
        "                rf_stage  <= 4'd4;\n"
        "            end else if (rf_stage == 4'd4) begin\n"
        "                // Stage 4 -> 5 (I5): First level of 4-Wall max (1 KS compare = <=7 lvls!)\n"
        "                rf_p0a_q <= (rf_lat0_q >= rf_hbm0_q) ? rf_lat0_q : rf_hbm0_q;\n"
        "                rf_p1a_q <= (rf_lat1_q >= rf_hbm1_q) ? rf_lat1_q : rf_hbm1_q;\n"
        "                rf_p1b_q <= (rf_bk1_q  >= rf_cod1_q) ? rf_bk1_q  : rf_cod1_q;\n"
        "                rf_stage <= 4'd5;\n"
        "            end else if (rf_stage == 4'd5) begin\n"
        "                // Stage 5 -> 6 (I5): Final level of 4-Wall max (1 KS compare = <=7 lvls!)\n"
        "                rf_cost0_q <= (rf_p0a_q >= rf_bk0_q) ? rf_p0a_q : rf_bk0_q;\n"
        "                rf_cost1_q <= (rf_p1a_q >= rf_p1b_q) ? rf_p1a_q : rf_p1b_q;\n"
        "                rf_stage   <= 4'd6;\n"
        "            end else if (rf_stage == 4'd6) begin\n"
        "                // Stage 6 -> 7 (I5): Split 16x5 & 16x4 quarter-products (<=10 lvls!)\n"
        "                rf_c0_lo_a <= rf_cost0_q[15:0]  * rf_cnt_s[1][4:0];\n"
        "                rf_c0_lo_b <= rf_cost0_q[15:0]  * rf_cnt_s[1][8:5];\n"
        "                rf_c0_hi_a <= rf_cost0_q[31:16] * rf_cnt_s[1][4:0];\n"
        "                rf_c0_hi_b <= rf_cost0_q[31:16] * rf_cnt_s[1][8:5];\n"
        "                rf_c1_lo_a <= rf_cost1_q[15:0]  * rf_cnt_s[0][4:0];\n"
        "                rf_c1_lo_b <= rf_cost1_q[15:0]  * rf_cnt_s[0][8:5];\n"
        "                rf_c1_hi_a <= rf_cost1_q[31:16] * rf_cnt_s[0][4:0];\n"
        "                rf_c1_hi_b <= rf_cost1_q[31:16] * rf_cnt_s[0][8:5];\n"
        "                rf_stage   <= 4'd7;\n"
        "            end else if (rf_stage == 4'd7) begin\n"
        "                // Stage 7 -> 8 (I5): Combine quarter-products (<=7 lvls!)\n"
        "                rf_c0_lo_q <= {rf_c0_lo_b, 5'd0} + {4'd0, rf_c0_lo_a};\n"
        "                rf_c0_hi_q <= {rf_c0_hi_b, 5'd0} + {4'd0, rf_c0_hi_a};\n"
        "                rf_c1_lo_q <= {rf_c1_lo_b, 5'd0} + {4'd0, rf_c1_lo_a};\n"
        "                rf_c1_hi_q <= {rf_c1_hi_b, 5'd0} + {4'd0, rf_c1_hi_a};\n"
        "                rf_stage   <= 4'd8;\n"
        "            end else if (rf_stage == 4'd8) begin\n"
        "                // Stage 8 -> 9: Recombine 41-bit normalized costs\n"
        "                rf_c0_norm_q <= {rf_c0_hi_q, 16'd0} + {16'd0, rf_c0_lo_q};\n"
        "                rf_c1_norm_q <= {rf_c1_hi_q, 16'd0} + {16'd0, rf_c1_lo_q};\n"
        "                rf_stage     <= 4'd9;\n"
        "            end else if (rf_stage == 4'd9) begin\n"
        "                // Stage 9 -> 10: 41-bit compare & diff\n"
        "                if (rf_c0_norm_q > rf_c1_norm_q) begin\n"
        "                    rf_q4_wins_q <= 1'b1;\n"
        "                    rf_diff_q    <= rf_c0_norm_q - rf_c1_norm_q;\n"
        "                    rf_maxc_q    <= rf_c0_norm_q;\n"
        "                end else begin\n"
        "                    rf_q4_wins_q <= 1'b0;\n"
        "                    rf_diff_q    <= rf_c1_norm_q - rf_c0_norm_q;\n"
        "                    rf_maxc_q    <= rf_c1_norm_q;\n"
        "                end\n"
        "                rf_stage <= 4'd10;\n"
        "            end else if (rf_stage == 4'd10) begin\n"
        "                // Stage 10 -> 11: Latch deadband/step & 81.25% thrashing predicates\n"
        "                rf_over_db_q   <= rf_over_db;\n"
        "                rf_step_q      <= rf_step;\n"
        "                rf_thrash_hi_q <= (rf_miss_s[0] >= (rf_cnt_s[0] - (rf_cnt_s[0] >> 3) - (rf_cnt_s[0] >> 4))) &&\n"
        "                                  (rf_miss_s[1] >= (rf_cnt_s[1] - (rf_cnt_s[1] >> 3) - (rf_cnt_s[1] >> 4)));\n"
        "                rf_thrash_lo_q <= (rf_miss_s[1] < (rf_cnt_s[1] >> 1));\n"
        "                rf_stage       <= 4'd11;\n"
        "            end else if (rf_stage == 4'd11) begin\n"
        "                // Stage 11 -> 12: Update stat_psel_mode & thrash state (<=10 lvls!)\n"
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
        "                rf_stage <= 4'd12;\n"
        "            end else begin\n",
        "I5 rf_stage 12-stage split",
    )

    # =========================================================================
    # I1 + I6: 2-Cycle Tournament on ALL 4 MSHR Arbiters + 3-gate vbq_sethdr_pend
    # =========================================================================
    s = must_replace(
        s,
        "    wire vbq_sethdr_pend = hbm_rq_v && hbm_id_is_mshr && m_valid[hbm_mshr_i] &&\n"
        "                           (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) && hbm_rq_d[31];\n",
        "    // Stage-I6: Pure 3-gate conservative sethdr guard (kills 32:1 m_state mux off dbc_set_can_alloc!)\n"
        "    wire vbq_sethdr_pend = hbm_rq_v && hbm_id_is_mshr && hbm_rq_d[31];\n",
        "I6 vbq_sethdr_pend",
    )
    s = must_replace(
        s,
        "    reg                  hbm_pick_v_q;\n",
        "    // Stage-I1: Stage-0 2-Cycle Tournament Index Latches (separates prio32_idx from 32:1 metadata mux!)\n"
        "    reg                  hbm_sel_v_q, bk_sel_v_q, mtc_sel_v_q, mbpf_sel_v_q;\n"
        "    reg [LOG2_MSHR-1:0]  hbm_sel_i_q, bk_sel_i_q, mtc_sel_i_q, mbpf_sel_i_q;\n"
        "    reg                  hbm_pick_v_q;\n",
        "I1 sel stage-0 decls",
    )
    s = must_replace(
        s,
        "            wire m_elig_hbm  = m_elig && !(hbm_pick_v_q && (hbm_pick_i_q == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_elig_bk   = m_elig && !(bk_pick_v_q  && (bk_pick_i_q  == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_can_alloc = dbc_set_can_alloc[m_blk[gsi][3:0]];\n"
        "            assign req_mtc_vec[gsi]      = m_elig && (m_state[gsi] == MS_MTC_RD_TAG);\n",
        "            wire m_elig_hbm  = m_elig && !(hbm_pick_v_q && (hbm_pick_i_q == gsi[LOG2_MSHR-1:0])) &&\n"
        "                               !(hbm_sel_v_q && (hbm_sel_i_q == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_elig_bk   = m_elig && !(bk_pick_v_q  && (bk_pick_i_q  == gsi[LOG2_MSHR-1:0])) &&\n"
        "                               !(bk_sel_v_q  && (bk_sel_i_q  == gsi[LOG2_MSHR-1:0]));\n"
        "            wire m_can_alloc = dbc_set_can_alloc[m_blk[gsi][3:0]];\n"
        "            assign req_mtc_vec[gsi]      = m_elig && (m_state[gsi] == MS_MTC_RD_TAG) &&\n"
        "                                           !(mtc_sel_v_q && (mtc_sel_i_q == gsi[LOG2_MSHR-1:0]));\n",
        "I1 m_elig excl sel_q",
    )
    s = must_replace(
        s,
        "            assign req_mbpf_vec[gsi]     = m_elig && (m_state[gsi] == MS_MBPF_RD);\n",
        "            assign req_mbpf_vec[gsi]     = m_elig && (m_state[gsi] == MS_MBPF_RD) &&\n"
        "                                           !(mbpf_sel_v_q && (mbpf_sel_i_q == gsi[LOG2_MSHR-1:0])) &&\n"
        "                                           !((mbpf_rd_pend != 2'd0) && (mbpf_rd_mshr == gsi[LOG2_MSHR-1:0]));\n",
        "I1 req_mbpf_vec excl sel_q",
    )
    s = must_replace(
        s,
        "                             hbm_pick_v_q || bk_pick_v_q || wcol_active || hbm_rdata_valid || hbm_rq_v || hbm_rskid_v || bk_rdata_valid || bk_rq_v || bk_rskid_v || c_skid_v ||\n",
        "                             hbm_sel_v_q || bk_sel_v_q || mtc_sel_v_q || mbpf_sel_v_q || hbm_pick_v_q || bk_pick_v_q || wcol_active || hbm_rdata_valid || hbm_rq_v || hbm_rskid_v || bk_rdata_valid || bk_rq_v || bk_rskid_v || c_skid_v ||\n",
        "I1 icg_mshr_en_q",
    )
    s = must_replace(
        s,
        "            hbm_pick_v_q <= 1'b0; hbm_pick_i_q <= 5'd0; hbm_pick_state_q <= 4'd0;\n",
        "            hbm_sel_v_q <= 1'b0; hbm_sel_i_q <= 5'd0; bk_sel_v_q <= 1'b0; bk_sel_i_q <= 5'd0;\n"
        "            mtc_sel_v_q <= 1'b0; mtc_sel_i_q <= 5'd0; mbpf_sel_v_q <= 1'b0; mbpf_sel_i_q <= 5'd0;\n"
        "            hbm_pick_v_q <= 1'b0; hbm_pick_i_q <= 5'd0; hbm_pick_state_q <= 4'd0;\n",
        "I1 sel resets",
    )
    s = must_replace(
        s,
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
        "            end\n",
        "            // Stage-I1: 2-Cycle Tournament Stage-0 (prio32_idx ONLY, <=11 lvls!) -> Stage-1 (32:1 mux ONLY, <=9 lvls!)\n"
        "            if (!hbm_sel_v_q || hbm_pick_accept) begin\n"
        "                hbm_sel_v_q <= sel_hbm_all_v;\n"
        "                hbm_sel_i_q <= sel_hbm_all_i;\n"
        "            end\n"
        "            if (!bk_sel_v_q || bk_pick_accept) begin\n"
        "                bk_sel_v_q <= sel_bk_v;\n"
        "                bk_sel_i_q <= sel_bk_i;\n"
        "            end\n"
        "            mtc_sel_v_q  <= sel_mtc_v;\n"
        "            mtc_sel_i_q  <= sel_mtc_i;\n"
        "            mbpf_sel_v_q <= sel_mbpf_v;\n"
        "            mbpf_sel_i_q <= sel_mbpf_i;\n"
        "\n"
        "            if (hbm_pick_accept) begin\n"
        "                if (hbm_sel_v_q && m_valid[hbm_sel_i_q] &&\n"
        "                    ((m_state[hbm_sel_i_q] == MS_TAG_HASH_CMD) || (m_state[hbm_sel_i_q] == MS_TAG_DESC_CMD) ||\n"
        "                     (m_state[hbm_sel_i_q] == MS_SETHDR_CMD)   || (m_state[hbm_sel_i_q] == MS_COMP_HBM_CMD))) begin\n"
        "                    hbm_pick_v_q         <= 1'b1;\n"
        "                    hbm_pick_i_q         <= hbm_sel_i_q;\n"
        "                    hbm_pick_state_q     <= m_state[hbm_sel_i_q];\n"
        "                    hbm_pick_kind_q      <= m_kind[hbm_sel_i_q];\n"
        "                    hbm_pick_wr_q        <= m_wr[hbm_sel_i_q];\n"
        "                    hbm_pick_is_comp_q   <= (m_state[hbm_sel_i_q] == MS_COMP_HBM_CMD) && (m_kind[hbm_sel_i_q] != MK_DIRECT_HBM);\n"
        "                    hbm_pick_chunk_q     <= m_chunk[hbm_sel_i_q];\n"
        "                    hbm_pick_blk_q       <= m_blk[hbm_sel_i_q];\n"
        "                    hbm_pick_slab_q      <= m_slab[hbm_sel_i_q];\n"
        "                    hbm_pick_off_q       <= m_off[hbm_sel_i_q];\n"
        "                    hbm_pick_sub_b_q     <= m_sub_b[hbm_sel_i_q];\n"
        "                    hbm_pick_subline_q   <= m_subline[hbm_sel_i_q];\n"
        "                    hbm_pick_hash_way_q  <= m_hash_way[hbm_sel_i_q];\n"
        "                    hbm_pick_hbm_b_acc_q <= m_hbm_b_acc[hbm_sel_i_q];\n"
        "                    hbm_pick_set_q       <= m_blk[hbm_sel_i_q][3:0];\n"
        "                end else begin\n"
        "                    hbm_pick_v_q <= 1'b0;\n"
        "                end\n"
        "            end\n"
        "            if (bk_pick_accept) begin\n"
        "                if (bk_sel_v_q && m_valid[bk_sel_i_q] &&\n"
        "                    ((m_state[bk_sel_i_q] == MS_BK_BYP_CMD) || (m_state[bk_sel_i_q] == MS_BK_PROM_CMD))) begin\n"
        "                    bk_pick_v_q        <= 1'b1;\n"
        "                    bk_pick_i_q        <= bk_sel_i_q;\n"
        "                    bk_pick_state_q    <= m_state[bk_sel_i_q];\n"
        "                    bk_pick_wr_q       <= m_wr[bk_sel_i_q];\n"
        "                    bk_pick_is_prom_q  <= (m_state[bk_sel_i_q] == MS_BK_PROM_CMD);\n"
        "                    bk_pick_mbpf_byp_q <= m_mbpf_byp[bk_sel_i_q];\n"
        "                    bk_pick_ext_tag_q  <= m_ext_tag[bk_sel_i_q];\n"
        "                    bk_pick_blk_q      <= m_blk[bk_sel_i_q];\n"
        "                    bk_pick_subline_q  <= m_subline[bk_sel_i_q];\n"
        "                    bk_pick_bk_r_acc_q <= m_bk_r_acc[bk_sel_i_q];\n"
        "                    bk_pick_bk_w_acc_q <= m_bk_w_acc[bk_sel_i_q];\n"
        "                    bk_pick_set_q      <= m_blk[bk_sel_i_q][3:0];\n"
        "                end else begin\n"
        "                    bk_pick_v_q <= 1'b0;\n"
        "                end\n"
        "            end\n",
        "I1 2-cycle tournament hbm/bk",
    )
    # Block F & G use registered mtc_sel_i_q & mbpf_sel_i_q!
    s = must_replace(
        s,
        "            end else if (sel_mtc_v && !mtc_sram_ce) begin\n"
        "                mtc_sram_ce        <= 1'b1;\n"
        "                mtc_sram_we        <= 1'b0;\n"
        "                mtc_sram_addr      <= {m_blk[sel_mtc_i][9:3], 2'b00};\n"
        "                mtc_tag_mshr_v     <= 2'd1;\n"
        "                mtc_tag_mshr_i     <= sel_mtc_i;\n"
        "                m_state[sel_mtc_i] <= MS_MTC_RD_DAT;\n"
        "            end\n",
        "            end else if (mtc_sel_v_q && m_valid[mtc_sel_i_q] && (m_state[mtc_sel_i_q] == MS_MTC_RD_TAG) && !mtc_sram_ce) begin\n"
        "                mtc_sel_v_q        <= 1'b0;\n"
        "                mtc_sram_ce        <= 1'b1;\n"
        "                mtc_sram_we        <= 1'b0;\n"
        "                mtc_sram_addr      <= {m_blk[mtc_sel_i_q][9:3], 2'b00};\n"
        "                mtc_tag_mshr_v     <= 2'd1;\n"
        "                mtc_tag_mshr_i     <= mtc_sel_i_q;\n"
        "                m_state[mtc_sel_i_q] <= MS_MTC_RD_DAT;\n"
        "            end\n",
        "I1 Block F use mtc_sel_i_q",
    )
    s = must_replace(
        s,
        "            end else if (sel_mbpf_v) begin\n"
        "                mbpf_sram_ce   <= 1'b1;\n"
        "                mbpf_sram_we   <= 1'b0;\n"
        "                mbpf_sram_addr <= {m_chunk[sel_mbpf_i][2:0], m_blk[sel_mbpf_i][7:0]};\n"
        "                mbpf_rd_pend   <= 2'd1;\n"
        "                mbpf_rd_mshr   <= sel_mbpf_i;\n",
        "            end else if (mbpf_sel_v_q && m_valid[mbpf_sel_i_q] && (m_state[mbpf_sel_i_q] == MS_MBPF_RD)) begin\n"
        "                mbpf_sel_v_q   <= 1'b0;\n"
        "                mbpf_sram_ce   <= 1'b1;\n"
        "                mbpf_sram_we   <= 1'b0;\n"
        "                mbpf_sram_addr <= {m_chunk[mbpf_sel_i_q][2:0], m_blk[mbpf_sel_i_q][7:0]};\n"
        "                mbpf_rd_pend   <= 2'd1;\n"
        "                mbpf_rd_mshr   <= mbpf_sel_i_q;\n",
        "I1 Block G use mbpf_sel_i_q",
    )
    s = must_replace(
        s,
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !fe2_v && !hbm_pick_v_q && !bk_pick_v_q && !hbm_rq_v && !hbm_rskid_v && !bk_rq_v && !bk_rskid_v) begin\n",
        "                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !fe2_v && !hbm_sel_v_q && !bk_sel_v_q && !mtc_sel_v_q && !mbpf_sel_v_q && !hbm_pick_v_q && !bk_pick_v_q && !hbm_rq_v && !hbm_rskid_v && !bk_rq_v && !bk_rskid_v) begin\n",
        "I1 compact sel guard",
    )

    # =========================================================================
    # I2: Pre-latch immutable MSHR metadata in bk_rq & hbm_rq + move rf_cyc_cnt sub to clk_q4
    # =========================================================================
    s = must_replace(
        s,
        "    reg         bk_rq_last, bk_rskid_last;\n",
        "    reg         bk_rq_last, bk_rskid_last;\n"
        "    // Stage-I2: Pre-latched immutable MSHR metadata in bk_rq & hbm_rq (kills 32:1 muxes!)\n"
        "    reg         bk_rq_m_wr, bk_rq_m_mbpf_byp, bk_rq_is_1w_mode;\n"
        "    reg [1:0]   bk_rq_m_mode;\n"
        "    reg [4:0]   bk_rq_m_chunk;\n"
        "    reg [5:0]   bk_rq_m_req_id, bk_rq_m_dbc_ent, bk_rq_m_hbm_b_acc;\n"
        "    reg [2:0]   bk_rq_m_subline;\n"
        "    reg [20:0]  bk_rq_m_blk;\n"
        "    reg [11:0]  bk_rq_m_issue_cyc;\n"
        "    reg [4:0]   bk_rq_m_bk_r_acc, bk_rq_m_bk_w_acc;\n"
        "    reg [2:0]   hbm_rq_m_kind;\n"
        "    reg [4:0]   hbm_rq_m_chunk;\n"
        "    reg [5:0]   hbm_rq_m_req_id, hbm_rq_m_hbm_b_acc;\n"
        "    reg [1:0]   hbm_rq_m_mode;\n"
        "    reg         hbm_rq_m_mtc_hit;\n"
        "    reg [20:0]  hbm_rq_m_blk;\n"
        "    reg [7:0]   hbm_rq_m_ext_tag;\n"
        "    reg [11:0]  hbm_rq_m_issue_cyc;\n"
        "    reg [4:0]   hbm_rq_m_bk_r_acc, hbm_rq_m_bk_w_acc;\n"
        "    reg [14:0]  hbm_rq_hash15;\n",
        "I2 pre-latched rq metadata decls",
    )
    s = must_replace(
        s,
        "    // 16-slot parallel hash-tag match across registered 256-bit HBM hash beat\n"
        "    wire [14:0] active_hash15 = ({m_ext_tag[hbm_mshr_i][3:0], m_blk[hbm_mshr_i][20:10]}) ^ {m_chunk[hbm_mshr_i], 10'd0};\n",
        "    // 16-slot parallel hash-tag match across registered 256-bit HBM hash beat (pure-flop hash15!)\n"
        "    wire [14:0] active_hash15 = hbm_rq_hash15;\n",
        "I2 pure-flop active_hash15",
    )
    s = must_replace(
        s,
        "    wire bk_is_1w_prom_b = bk_rq_v && m_valid[bk_rq_id] &&\n"
        "                           (m_state[bk_rq_id] == MS_BK_BYP_WAIT) &&\n"
        "                           !m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B);\n",
        "    wire bk_is_1w_prom_b = bk_rq_v && m_valid[bk_rq_id] &&\n"
        "                           (m_state[bk_rq_id] == MS_BK_BYP_WAIT) &&\n"
        "                           bk_rq_is_1w_mode;\n",
        "I2 bk_is_1w_prom_b pure flop",
    )
    s = must_replace(
        s,
        "    wire bk_prom_ov_busy   = bk_rq_v && m_valid[bk_rq_id] && (m_state[bk_rq_id] == MS_BK_PROM_WAIT) &&\n"
        "                             m_wr[bk_rq_id] && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n",
        "    wire bk_prom_ov_busy   = bk_rq_v && m_valid[bk_rq_id] && (m_state[bk_rq_id] == MS_BK_PROM_WAIT) &&\n"
        "                             bk_rq_m_wr && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n",
        "I2 bk_prom_ov_busy pure flop",
    )
    s = must_replace(
        s,
        "    wire [5:0] ev_k_dbc_e = m_dbc_entry[bk_rq_id];\n",
        "    wire [5:0] ev_k_dbc_e = bk_rq_m_dbc_ent;\n",
        "I2 ev_k_dbc_e pure flop",
    )
    s = must_replace(
        s,
        "    wire ev_k_byp_clr_mv  = ev_k_byp_last && !(!m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B));\n"
        "    wire ev_k_byp_b0_buf  = ev_k_byp && !ev_k_byp_last && !m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B);\n"
        "    wire ev_k_prom        = ev_k_go && (m_state[bk_rq_id] == MS_BK_PROM_WAIT);\n"
        "    wire ev_k_prom_odd    = ev_k_prom && m_beat_cnt[bk_rq_id][0];\n"
        "    wire ev_k_prom_last   = ev_k_prom && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last);\n"
        "    wire ev_k_prom_rd_end = ev_k_prom_last && !m_wr[bk_rq_id];\n",
        "    wire ev_k_byp_clr_mv  = ev_k_byp_last && !bk_rq_is_1w_mode;\n"
        "    wire ev_k_byp_b0_buf  = ev_k_byp && !ev_k_byp_last && bk_rq_is_1w_mode;\n"
        "    wire ev_k_prom        = ev_k_go && (m_state[bk_rq_id] == MS_BK_PROM_WAIT);\n"
        "    wire ev_k_prom_odd    = ev_k_prom && m_beat_cnt[bk_rq_id][0];\n"
        "    wire ev_k_prom_last   = ev_k_prom && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last);\n"
        "    wire ev_k_prom_rd_end = ev_k_prom_last && !bk_rq_m_wr;\n",
        "I2 ev_k_* pure flops",
    )
    s = must_replace(
        s,
        "    wire ev_j_dir_end     = ev_j_mshr && (m_state[hbm_mshr_i] == MS_COMP_DEC_WAIT) && (m_kind[hbm_mshr_i] == MK_DIRECT_HBM) && (m_beat_cnt[hbm_mshr_i] == 5'd1);\n",
        "    wire ev_j_dir_end     = ev_j_mshr && (m_state[hbm_mshr_i] == MS_COMP_DEC_WAIT) && (hbm_rq_m_kind == MK_DIRECT_HBM) && (m_beat_cnt[hbm_mshr_i] == 5'd1);\n",
        "I2 ev_j_dir_end pure flop",
    )
    s = must_replace(
        s,
        "        (ev_k_prom_odd   ? {ev_k_dbc_e, (m_subline[bk_rq_id] + m_beat_cnt[bk_rq_id][3:1])} : 9'd0) |\n",
        "        (ev_k_prom_odd   ? {ev_k_dbc_e, (bk_rq_m_subline + m_beat_cnt[bk_rq_id][3:1])} : 9'd0) |\n",
        "I2 dbc_addr_par bk_rq_m_subline",
    )
    # Move rf_cyc_cnt subtraction into clk_q4 (1-cycle pipeline) + use pre-latched bk_rq_m_* / hbm_rq_m_*!
    s = must_replace(
        s,
        "    reg        rf_acc_miss_q;\n",
        "    reg        rf_acc_miss_q;\n"
        "    reg        rf_acc_use_cyc_q;\n"
        "    reg [11:0] rf_acc_cyc_snap_q;\n"
        "    // Stage-I2: 1-cycle clk_q4 latency-subtract stage before ldr_* accumulation\n"
        "    reg        rf_acc_en_d1, rf_acc_ch_d1, rf_acc_miss_d1;\n"
        "    reg [11:0] rf_acc_lat_d1, rf_acc_hbm_d1;\n"
        "    reg [7:0]  rf_acc_bkr_d1, rf_acc_bkw_d1;\n",
        "I2 rf_acc_d1 decls",
    )
    s = must_replace(
        s,
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 4'd0) || (gpu_eval_st != 2'd0) ||\n",
        "            icg_q4_en_q   <= rf_acc_en_q || rf_acc_en_d1 || gpu_acc_en_q || (rf_stage != 4'd0) || (gpu_eval_st != 2'd0) ||\n",
        "I2 icg_q4_en_q",
    )
    s = must_replace(
        s,
        "            rev3_decided      <= 1'b0;\n",
        "            rev3_decided      <= 1'b0;\n"
        "            rf_acc_en_d1 <= 1'b0; rf_acc_ch_d1 <= 1'b0; rf_acc_miss_d1 <= 1'b0;\n"
        "            rf_acc_lat_d1 <= 12'd0; rf_acc_hbm_d1 <= 12'd0; rf_acc_bkr_d1 <= 8'd0; rf_acc_bkw_d1 <= 8'd0;\n",
        "I2 rf_acc_d1 reset",
    )
    s = must_replace(
        s,
        "            if (rf_acc_en_q && !cfg_gpu_flat_mode) begin\n"
        "                if (ldr_cnt[rf_acc_ch_q] < 9'd500) begin\n"
        "                    ldr_cnt[rf_acc_ch_q]         <= ldr_cnt[rf_acc_ch_q] + 9'd1;\n"
        "                    ldr_lat_sum[rf_acc_ch_q]     <= ldr_lat_sum[rf_acc_ch_q]     + {10'd0, rf_acc_lat_q};\n"
        "                    ldr_hbm_bytes[rf_acc_ch_q]   <= ldr_hbm_bytes[rf_acc_ch_q]   + {10'd0, rf_acc_hbm_q};\n"
        "                    ldr_bk_rd_bytes[rf_acc_ch_q] <= ldr_bk_rd_bytes[rf_acc_ch_q] + {14'd0, rf_acc_bkr_q};\n"
        "                    ldr_bk_wr_bytes[rf_acc_ch_q] <= ldr_bk_wr_bytes[rf_acc_ch_q] + {14'd0, rf_acc_bkw_q};\n"
        "                    ldr_miss_cnt[rf_acc_ch_q]    <= ldr_miss_cnt[rf_acc_ch_q]    + {8'd0, rf_acc_miss_q};\n"
        "                end\n"
        "            end\n",
        "            // Stage-I2: 1-cycle latency subtract stage in clk_q4 (kills 12b sub from clk!)\n"
        "            rf_acc_en_d1   <= rf_acc_en_q && !cfg_gpu_flat_mode;\n"
        "            rf_acc_ch_d1   <= rf_acc_ch_q;\n"
        "            rf_acc_miss_d1 <= rf_acc_miss_q;\n"
        "            rf_acc_lat_d1  <= rf_acc_use_cyc_q ? (rf_acc_cyc_snap_q - rf_acc_lat_q) : rf_acc_lat_q;\n"
        "            rf_acc_hbm_d1  <= rf_acc_hbm_q;\n"
        "            rf_acc_bkr_d1  <= rf_acc_bkr_q;\n"
        "            rf_acc_bkw_d1  <= rf_acc_bkw_q;\n"
        "            if (rf_acc_en_d1 && !cfg_gpu_flat_mode) begin\n"
        "                if (ldr_cnt[rf_acc_ch_d1] < 9'd500) begin\n"
        "                    ldr_cnt[rf_acc_ch_d1]         <= ldr_cnt[rf_acc_ch_d1] + 9'd1;\n"
        "                    ldr_lat_sum[rf_acc_ch_d1]     <= ldr_lat_sum[rf_acc_ch_d1]     + {10'd0, rf_acc_lat_d1};\n"
        "                    ldr_hbm_bytes[rf_acc_ch_d1]   <= ldr_hbm_bytes[rf_acc_ch_d1]   + {10'd0, rf_acc_hbm_d1};\n"
        "                    ldr_bk_rd_bytes[rf_acc_ch_d1] <= ldr_bk_rd_bytes[rf_acc_ch_d1] + {14'd0, rf_acc_bkr_d1};\n"
        "                    ldr_bk_wr_bytes[rf_acc_ch_d1] <= ldr_bk_wr_bytes[rf_acc_ch_d1] + {14'd0, rf_acc_bkw_d1};\n"
        "                    ldr_miss_cnt[rf_acc_ch_d1]    <= ldr_miss_cnt[rf_acc_ch_d1]    + {8'd0, rf_acc_miss_d1};\n"
        "                end\n"
        "            end\n",
        "I2 clk_q4 rf_acc_d1 stage",
    )
    # Replace rf_mux to pass issue_cyc directly (0 subtractor in clk!) and use pre-latched bk_rq_m_* / hbm_rq_m_*!
    s = must_replace(
        s,
        "    wire rf_ev_j2    = ev_j_dir_end && (m_chunk[hbm_mshr_i] <= 5'd1);\n"
        "    wire rf_ev_kb    = ev_k_byp_last && (m_chunk[bk_rq_id] <= 5'd1);\n"
        "    wire rf_ev_kp    = ev_k_prom_last && (m_chunk[bk_rq_id] <= 5'd1);\n"
        "    wire rf_ev_l1    = ev_l1_last && (c_skid_chunk <= 5'd1);\n"
        "    wire rf_ev_m1b   = ev_m1b_done && (m_chunk[hbm_wr_mshr] <= 5'd1);\n"
        "    wire rf_ev_m4b   = ev_m4b_done && (m_chunk[bk_wr_mshr] <= 5'd1);\n"
        "    reg        rf_mux_en;\n"
        "    reg        rf_mux_ch;\n"
        "    reg [11:0] rf_mux_lat;\n"
        "    reg [11:0] rf_mux_hbm;\n"
        "    reg [7:0]  rf_mux_bkr;\n"
        "    reg [7:0]  rf_mux_bkw;\n"
        "    reg        rf_mux_miss;\n"
        "    always @(*) begin\n"
        "        rf_mux_en = 1'b0; rf_mux_ch = 1'b0; rf_mux_lat = 12'd0;\n"
        "        rf_mux_hbm = 12'd0; rf_mux_bkr = 8'd0; rf_mux_bkw = 8'd0; rf_mux_miss = 1'b0;\n"
        "        if (rf_ev_m4b) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[bk_wr_mshr][0];\n"
        "            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[bk_wr_mshr]; rf_mux_miss = 1'b1;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_wr_mshr]};\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_wr_mshr]};\n"
        "        end else if (rf_ev_m1b) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[hbm_wr_mshr][0];\n"
        "            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[hbm_wr_mshr]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[hbm_wr_mshr]};\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[hbm_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[hbm_wr_mshr]};\n"
        "        end else if (rf_ev_l1) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = c_skid_chunk[0];\n"
        "            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[c_eg_mshr]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[c_eg_mshr]};\n"
        "        end else if (rf_ev_kp) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[bk_rq_id][0];\n"
        "            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[bk_rq_id]; rf_mux_miss = 1'b1;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_rq_id]} + 12'd16;\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_rq_id]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_rq_id]};\n"
        "        end else if (rf_ev_kb) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[bk_rq_id][0];\n"
        "            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[bk_rq_id]; rf_mux_miss = 1'b1;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_rq_id]} + ((!m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B)) ? 12'd2 : 12'd0);\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_rq_id]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_rq_id]};\n"
        "        end else if (rf_ev_j2) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = m_chunk[hbm_mshr_i][0];\n"
        "            rf_mux_lat = rf_cyc_cnt - m_issue_cyc[hbm_mshr_i]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[hbm_mshr_i]};\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[hbm_mshr_i]}; rf_mux_bkw = {3'd0, m_bk_w_acc[hbm_mshr_i]};\n"
        "        end else if (rf_ev_j1) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = hum_chunk[hbm_hum_i][0];\n"
        "            rf_mux_lat = rf_cyc_cnt - hum_issue_cyc[hbm_hum_i]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = 12'd2;\n"
        "        end else if (rf_ev_d) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = wcol_chunk[0];\n"
        "            rf_mux_lat = 12'd16; rf_mux_hbm = 12'd2;\n"
        "        end else if (rf_ev_c) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_ch = fe2_chunk[0];\n"
        "            rf_mux_lat = 12'd4;\n"
        "        end\n"
        "    end\n",
        "    wire rf_ev_j2    = ev_j_dir_end && (hbm_rq_m_chunk <= 5'd1);\n"
        "    wire rf_ev_kb    = ev_k_byp_last && (bk_rq_m_chunk <= 5'd1);\n"
        "    wire rf_ev_kp    = ev_k_prom_last && (bk_rq_m_chunk <= 5'd1);\n"
        "    wire rf_ev_l1    = ev_l1_last && (c_skid_chunk <= 5'd1);\n"
        "    wire rf_ev_m1b   = ev_m1b_done && (m_chunk[hbm_wr_mshr] <= 5'd1);\n"
        "    wire rf_ev_m4b   = ev_m4b_done && (m_chunk[bk_wr_mshr] <= 5'd1);\n"
        "    reg        rf_mux_en, rf_mux_use_cyc;\n"
        "    reg        rf_mux_ch;\n"
        "    reg [11:0] rf_mux_lat;\n"
        "    reg [11:0] rf_mux_hbm;\n"
        "    reg [7:0]  rf_mux_bkr;\n"
        "    reg [7:0]  rf_mux_bkw;\n"
        "    reg        rf_mux_miss;\n"
        "    always @(*) begin\n"
        "        rf_mux_en = 1'b0; rf_mux_use_cyc = 1'b0; rf_mux_ch = 1'b0; rf_mux_lat = 12'd0;\n"
        "        rf_mux_hbm = 12'd0; rf_mux_bkr = 8'd0; rf_mux_bkw = 8'd0; rf_mux_miss = 1'b0;\n"
        "        if (rf_ev_m4b) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = m_chunk[bk_wr_mshr][0];\n"
        "            rf_mux_lat = m_issue_cyc[bk_wr_mshr]; rf_mux_miss = 1'b1;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_wr_mshr]};\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_wr_mshr]};\n"
        "        end else if (rf_ev_m1b) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = m_chunk[hbm_wr_mshr][0];\n"
        "            rf_mux_lat = m_issue_cyc[hbm_wr_mshr]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[hbm_wr_mshr]};\n"
        "            rf_mux_bkr = {3'd0, m_bk_r_acc[hbm_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[hbm_wr_mshr]};\n"
        "        end else if (rf_ev_l1) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = c_skid_chunk[0];\n"
        "            rf_mux_lat = m_issue_cyc[c_eg_mshr]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = {6'd0, m_hbm_b_acc[c_eg_mshr]};\n"
        "        end else if (rf_ev_kp) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = bk_rq_m_chunk[0];\n"
        "            rf_mux_lat = bk_rq_m_issue_cyc; rf_mux_miss = 1'b1;\n"
        "            rf_mux_hbm = {6'd0, bk_rq_m_hbm_b_acc} + 12'd16;\n"
        "            rf_mux_bkr = {3'd0, bk_rq_m_bk_r_acc}; rf_mux_bkw = {3'd0, bk_rq_m_bk_w_acc};\n"
        "        end else if (rf_ev_kb) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = bk_rq_m_chunk[0];\n"
        "            rf_mux_lat = bk_rq_m_issue_cyc; rf_mux_miss = 1'b1;\n"
        "            rf_mux_hbm = {6'd0, bk_rq_m_hbm_b_acc} + (bk_rq_is_1w_mode ? 12'd2 : 12'd0);\n"
        "            rf_mux_bkr = {3'd0, bk_rq_m_bk_r_acc}; rf_mux_bkw = {3'd0, bk_rq_m_bk_w_acc};\n"
        "        end else if (rf_ev_j2) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = hbm_rq_m_chunk[0];\n"
        "            rf_mux_lat = hbm_rq_m_issue_cyc; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = {6'd0, hbm_rq_m_hbm_b_acc};\n"
        "            rf_mux_bkr = {3'd0, hbm_rq_m_bk_r_acc}; rf_mux_bkw = {3'd0, hbm_rq_m_bk_w_acc};\n"
        "        end else if (rf_ev_j1) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = hum_chunk[hbm_hum_i][0];\n"
        "            rf_mux_lat = hum_issue_cyc[hbm_hum_i]; rf_mux_miss = 1'b0;\n"
        "            rf_mux_hbm = 12'd2;\n"
        "        end else if (rf_ev_d) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b0; rf_mux_ch = wcol_chunk[0];\n"
        "            rf_mux_lat = 12'd16; rf_mux_hbm = 12'd2;\n"
        "        end else if (rf_ev_c) begin\n"
        "            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b0; rf_mux_ch = fe2_chunk[0];\n"
        "            rf_mux_lat = 12'd4;\n"
        "        end\n"
        "    end\n",
        "I2 rf_mux zero-sub + pure flops",
    )
    s = must_replace(
        s,
        "            rf_acc_miss_q      <= 1'b0;\n",
        "            rf_acc_miss_q      <= 1'b0;\n"
        "            rf_acc_use_cyc_q   <= 1'b0;\n"
        "            rf_acc_cyc_snap_q  <= 12'd0;\n",
        "I2 rf_acc_use_cyc reset",
    )
    s = must_replace(
        s,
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
        "            rf_acc_en_q <= rf_mux_en;\n"
        "            if (rf_mux_en) begin\n"
        "                rf_acc_ch_q       <= rf_mux_ch;\n"
        "                rf_acc_lat_q      <= rf_mux_lat;\n"
        "                rf_acc_use_cyc_q  <= rf_mux_use_cyc;\n"
        "                rf_acc_cyc_snap_q <= rf_cyc_cnt;\n"
        "                rf_acc_hbm_q      <= rf_mux_hbm;\n"
        "                rf_acc_bkr_q      <= rf_mux_bkr;\n"
        "                rf_acc_bkw_q      <= rf_mux_bkw;\n"
        "                rf_acc_miss_q     <= rf_mux_miss;\n"
        "            end else begin\n"
        "                rf_acc_miss_q    <= 1'b0;\n"
        "                rf_acc_use_cyc_q <= 1'b0;\n"
        "            end\n",
        "I2 rf_acc commit",
    )
    # Reset & capture pre-latched hbm_rq_m_* & bk_rq_m_*
    s = must_replace(
        s,
        "            bk_rq_id <= 5'd0; bk_rskid_id <= 5'd0; bk_rq_last <= 1'b0; bk_rskid_last <= 1'b0;\n",
        "            bk_rq_id <= 5'd0; bk_rskid_id <= 5'd0; bk_rq_last <= 1'b0; bk_rskid_last <= 1'b0;\n"
        "            bk_rq_m_wr <= 1'b0; bk_rq_m_mbpf_byp <= 1'b0; bk_rq_is_1w_mode <= 1'b0; bk_rq_m_mode <= 2'd0;\n"
        "            bk_rq_m_chunk <= 5'd0; bk_rq_m_req_id <= 6'd0; bk_rq_m_dbc_ent <= 6'd0; bk_rq_m_hbm_b_acc <= 6'd0;\n"
        "            bk_rq_m_subline <= 3'd0; bk_rq_m_blk <= 21'd0; bk_rq_m_issue_cyc <= 12'd0;\n"
        "            bk_rq_m_bk_r_acc <= 5'd0; bk_rq_m_bk_w_acc <= 5'd0;\n"
        "            hbm_rq_m_kind <= 3'd0; hbm_rq_m_chunk <= 5'd0; hbm_rq_m_req_id <= 6'd0; hbm_rq_m_hbm_b_acc <= 6'd0;\n"
        "            hbm_rq_m_mode <= 2'd0; hbm_rq_m_mtc_hit <= 1'b0; hbm_rq_m_blk <= 21'd0; hbm_rq_m_ext_tag <= 8'd0;\n"
        "            hbm_rq_m_issue_cyc <= 12'd0; hbm_rq_m_bk_r_acc <= 5'd0; hbm_rq_m_bk_w_acc <= 5'd0; hbm_rq_hash15 <= 15'd0;\n",
        "I2 rq metadata resets",
    )

    def hbm_meta_lines(id_expr: str) -> str:
        i5 = f"{id_expr}[4:0]"
        return (
            f"                    hbm_rq_m_kind      <= m_kind[{i5}];\n"
            f"                    hbm_rq_m_chunk     <= m_chunk[{i5}];\n"
            f"                    hbm_rq_m_req_id    <= m_req_id[{i5}];\n"
            f"                    hbm_rq_m_mode      <= m_mode[{i5}];\n"
            f"                    hbm_rq_m_mtc_hit   <= m_mtc_hit[{i5}];\n"
            f"                    hbm_rq_m_blk       <= m_blk[{i5}];\n"
            f"                    hbm_rq_m_ext_tag   <= m_ext_tag[{i5}];\n"
            f"                    hbm_rq_m_issue_cyc <= m_issue_cyc[{i5}];\n"
            f"                    hbm_rq_m_hbm_b_acc <= m_hbm_b_acc[{i5}];\n"
            f"                    hbm_rq_m_bk_r_acc  <= m_bk_r_acc[{i5}];\n"
            f"                    hbm_rq_m_bk_w_acc  <= m_bk_w_acc[{i5}];\n"
            f"                    hbm_rq_hash15      <= ({{m_ext_tag[{i5}][3:0], m_blk[{i5}][20:10]}}) ^ {{m_chunk[{i5}], 10'd0}};\n"
        )

    def bk_meta_lines(id_expr: str) -> str:
        return (
            f"                    bk_rq_m_wr        <= m_wr[{id_expr}];\n"
            f"                    bk_rq_m_mbpf_byp  <= m_mbpf_byp[{id_expr}];\n"
            f"                    bk_rq_m_mode      <= m_mode[{id_expr}];\n"
            f"                    bk_rq_is_1w_mode  <= !m_mbpf_byp[{id_expr}] && (m_mode[{id_expr}] == DC_1W_64B);\n"
            f"                    bk_rq_m_chunk     <= m_chunk[{id_expr}];\n"
            f"                    bk_rq_m_req_id    <= m_req_id[{id_expr}];\n"
            f"                    bk_rq_m_dbc_ent   <= m_dbc_entry[{id_expr}];\n"
            f"                    bk_rq_m_subline   <= m_subline[{id_expr}];\n"
            f"                    bk_rq_m_blk       <= m_blk[{id_expr}];\n"
            f"                    bk_rq_m_issue_cyc <= m_issue_cyc[{id_expr}];\n"
            f"                    bk_rq_m_hbm_b_acc <= m_hbm_b_acc[{id_expr}];\n"
            f"                    bk_rq_m_bk_r_acc  <= m_bk_r_acc[{id_expr}];\n"
            f"                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[{id_expr}];\n"
        )

    s = must_replace(
        s,
        "                    hbm_rq_is_zc      <= (hbm_rskid_id == 6'd38);\n"
        "                    hbm_rskid_v       <= 1'b0;\n",
        "                    hbm_rq_is_zc      <= (hbm_rskid_id == 6'd38);\n"
        + hbm_meta_lines("hbm_rskid_id") +
        "                    hbm_rskid_v       <= 1'b0;\n",
        "I2 hbm_rq meta from rskid",
    )
    # Two identical hbm_rdata_id capture branches -> replace both via replace_section
    s = replace_section(
        s,
        "            // Stage-H1: 2-Entry Registered Skid Buffers for hbm_rdata & bk_rdata",
        "            if (bk_rq_v && bk_rq_consume) begin",
        lambda sec: sec.replace(
            "                    hbm_rq_is_zc      <= (hbm_rdata_id == 6'd38);\n",
            "                    hbm_rq_is_zc      <= (hbm_rdata_id == 6'd38);\n" + hbm_meta_lines("hbm_rdata_id"),
        ),
        "I2 hbm_rq meta from hbm_rdata",
    )
    s = must_replace(
        s,
        "                    bk_rq_last  <= bk_rskid_last;\n"
        "                    bk_rskid_v  <= 1'b0;\n",
        "                    bk_rq_last  <= bk_rskid_last;\n"
        + bk_meta_lines("bk_rskid_id") +
        "                    bk_rskid_v  <= 1'b0;\n",
        "I2 bk_rq meta from rskid",
    )
    s = replace_section(
        s,
        "            if (bk_rq_v && bk_rq_consume) begin",
        "            // B. Registered 2-Beat Host Read Serializer",
        lambda sec: sec.replace(
            "                    bk_rq_last  <= bk_rdata_last;\n",
            "                    bk_rq_last  <= bk_rdata_last;\n" + bk_meta_lines("bk_rdata_id"),
        ),
        "I2 bk_rq meta from bk_rdata",
    )

    # =========================================================================
    # I3: Parallel Per-Entry m_state[0:31] Next-State Update (29 lvls -> 12 lvls!)
    # =========================================================================
    mstate_par_wires = """
    // Stage-I3: Parallel Per-Entry m_state[0:31] Next-State Wires (kills 10-deep serial always cascade!)
    wire [3:0] ms_c_val     = (fe2_is_gpu512 && fe2_wr) ? MS_COMP_DEC_WAIT :
                              (fe2_is_gpu512 && !fe2_wr) ? MS_COMP_HBM_CMD : MS_MTC_RD_TAG;
    wire       ev_f_dat     = (mtc_dat_mshr_v == 2'd2);
    wire [3:0] ms_f_dat_val = ((mtc_data_rdata[17:16] == WAY_COMP) || (mtc_data_rdata[17:16] == WAY_UNCOMP)) ? MS_COMP_HBM_CMD : MS_MBPF_RD;
    wire       ev_f_tag_mis = !ev_f_dat && (mtc_tag_mshr_v == 2'd2) && !mtc_any_hit;
    wire       ev_f_launch  = !ev_f_dat && (mtc_tag_mshr_v != 2'd1) && (mtc_tag_mshr_v != 2'd2) &&
                              (mtc_dat_mshr_v != 2'd1) &&
                              mtc_sel_v_q && m_valid[mtc_sel_i_q] && (m_state[mtc_sel_i_q] == MS_MTC_RD_TAG) && !mtc_sram_ce;
    wire       ev_g_mbpf    = !mbpf_age_active && (mbpf_rd_pend == 2'd2);
    wire       g_is_k1_ldr  = (m_blk[mbpf_rd_mshr][4:0] == 5'd0);
    wire       g_is_k4_ldr  = (m_blk[mbpf_rd_mshr][4:0] == 5'd1);
    wire       g_use_k4     = g_is_k4_ldr ? 1'b1 : (g_is_k1_ldr ? 1'b0 : (stat_psel_k >= 10'd512));
    wire [3:0] ms_g_val     = (g_use_k4 && (mbpf_sram_rdata < 2'd3)) ? MS_BK_BYP_CMD :
                              (!m_page_res[mbpf_rd_mshr] && ((m_mode[mbpf_rd_mshr] == DC_Q4_512B) || (m_mode[mbpf_rd_mshr] == DC_Q4_UNCOMP))) ? MS_SETHDR_CMD :
                              ((m_mode[mbpf_rd_mshr] == DC_1W_64B) ? MS_BK_BYP_CMD : MS_BK_PROM_CMD);
    wire       bh_p2_go     = bh_free && !bh_p1_any && hbm_pick_v_q;
    wire       ev_h_dir_go  = bh_p2_go && (hbm_pick_state_q == MS_COMP_HBM_CMD) && (hbm_pick_kind_q == MK_DIRECT_HBM) && (!hbm_pick_wr_q || !hbm_wr_chan_busy);
    wire       ev_h_ms_en   = (bh_p2_go && ((hbm_pick_state_q == MS_TAG_HASH_CMD) || (hbm_pick_state_q == MS_TAG_DESC_CMD) || (hbm_pick_state_q == MS_SETHDR_CMD))) ||
                              ev_h_dir_go || bh_g_hbm_dec;
    wire [3:0] ms_h_val     = (hbm_pick_state_q == MS_TAG_HASH_CMD) ? MS_TAG_HASH_WAIT :
                              (hbm_pick_state_q == MS_TAG_DESC_CMD) ? MS_TAG_DESC_WAIT :
                              (hbm_pick_state_q == MS_SETHDR_CMD)   ? MS_SETHDR_WAIT   : MS_COMP_DEC_WAIT;
    wire       ev_i_byp_go  = !bk_cmd_valid && bk_pick_v_q && (bk_pick_state_q == MS_BK_BYP_CMD) && (!bk_pick_wr_q || !bk_wr_chan_busy);
    wire       ev_i_ms_en   = ev_i_byp_go || bi_g_bk_issue;
    wire [3:0] ms_i_val     = ev_i_byp_go ? MS_BK_BYP_WAIT : MS_BK_PROM_WAIT;
    wire       ev_j2_hash_e = ev_j_mshr && (m_state[hbm_mshr_i] == MS_TAG_HASH_WAIT) && (m_beat_cnt[hbm_mshr_i] == 5'd3);
    wire       ev_j2_desc   = ev_j_mshr && (m_state[hbm_mshr_i] == MS_TAG_DESC_WAIT);
    wire       ev_j2_sethdr = ev_j_mshr && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT);
    wire       ev_j2_ms_en  = ev_j2_hash_e || ev_j2_desc || ev_j2_sethdr || ev_j_dir_end;
    wire [3:0] ms_j2_val    = ev_j2_hash_e ? ((m_hash_hit[hbm_mshr_i] || beat_hash_hit) ? MS_TAG_DESC_CMD : MS_MBPF_RD) :
                              ev_j2_desc   ? ((hbm_rq_d[17:16] == WAY_ZERO) ? MS_FREE :
                                              ((hbm_rq_d[17:16] == WAY_COMP) || (hbm_rq_d[17:16] == WAY_UNCOMP)) ? MS_COMP_HBM_CMD : MS_MBPF_RD) :
                              ev_j2_sethdr ? MS_BK_PROM_CMD : MS_FREE;

    wire [N_MSHR-1:0] ms_upd_en;
    wire [3:0]        ms_upd_val [0:N_MSHR-1];
    genvar gmsi;
    generate
        for (gmsi = 0; gmsi < N_MSHR; gmsi = gmsi + 1) begin : g_ms_par
            wire w_c   = fe_do_alloc_mshr && (mshr_free_idx == gmsi[LOG2_MSHR-1:0]);
            wire w_fd  = ev_f_dat         && (mtc_dat_mshr_i == gmsi[LOG2_MSHR-1:0]);
            wire w_ft  = ev_f_tag_mis     && (mtc_tag_mshr_i == gmsi[LOG2_MSHR-1:0]);
            wire w_fl  = ev_f_launch      && (mtc_sel_i_q == gmsi[LOG2_MSHR-1:0]);
            wire w_g   = ev_g_mbpf        && (mbpf_rd_mshr == gmsi[LOG2_MSHR-1:0]);
            wire w_h   = ev_h_ms_en       && (hbm_pick_i_q == gmsi[LOG2_MSHR-1:0]);
            wire w_i   = ev_i_ms_en       && (bk_pick_i_q == gmsi[LOG2_MSHR-1:0]);
            wire w_j1  = ev_j_hum_1w_prom && (mshr_free_idx == gmsi[LOG2_MSHR-1:0]);
            wire w_j2  = ev_j2_ms_en      && (hbm_mshr_i == gmsi[LOG2_MSHR-1:0]);
            wire w_k   = (ev_k_byp_last || ev_k_prom_last) && (bk_rq_id == gmsi[LOG2_MSHR-1:0]);
            wire w_l1  = ev_l1_last       && (c_eg_mshr == gmsi[LOG2_MSHR-1:0]);
            wire w_m1  = (ev_m1_done || ev_m1b_done) && (hbm_wr_mshr == gmsi[LOG2_MSHR-1:0]);
            wire w_m4b = ev_m4b_done      && (bk_wr_mshr == gmsi[LOG2_MSHR-1:0]);
            assign ms_upd_en[gmsi]  = w_c || w_fd || w_ft || w_fl || w_g || w_h || w_i || w_j1 || w_j2 || w_k || w_l1 || w_m1 || w_m4b;
            assign ms_upd_val[gmsi] = (w_c  ? ms_c_val      : 4'd0) |
                                      (w_fd ? ms_f_dat_val  : 4'd0) |
                                      (w_ft ? MS_TAG_HASH_CMD : 4'd0) |
                                      (w_fl ? MS_MTC_RD_DAT : 4'd0) |
                                      (w_g  ? ms_g_val      : 4'd0) |
                                      (w_h  ? ms_h_val      : 4'd0) |
                                      (w_i  ? ms_i_val      : 4'd0) |
                                      (w_j1 ? MS_MBPF_RD    : 4'd0) |
                                      (w_j2 ? ms_j2_val     : 4'd0);
            // Note: w_k, w_l1, w_m1, w_m4b all transition to MS_FREE == 4'd0!
        end
    endgenerate
"""
    s = must_replace(
        s,
        "    always @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            // Registered streaming I/O outputs",
        mstate_par_wires + "\n"
        "    always @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            // Registered streaming I/O outputs",
        "I3 m_state parallel wires",
    )
    # Commit m_state in parallel right next to m_valid
    s = must_replace(
        s,
        "            m_valid             <= (m_valid & ~mv_clr_m) | mv_set_m;\n",
        "            m_valid             <= (m_valid & ~mv_clr_m) | mv_set_m;\n"
        "            for (k = 0; k < N_MSHR; k = k + 1) begin\n"
        "                if (ms_upd_en[k]) m_state[k] <= ms_upd_val[k];\n"
        "            end\n",
        "I3 m_state parallel commit",
    )
    # Strip old scattered m_state[...] <= writes from the main always body!
    s = replace_section(
        s,
        "            // Clear idle-tag-only DBC entries on GPU PT -> Comp 512B promotion!\n",
        "endmodule",
        lambda sec: "".join(
            l for l in sec.splitlines(keepends=True)
            if not (l.lstrip().startswith("m_state[") and "<=" in l)
        ),
        "I3 strip scattered m_state assigns",
    )

    # =========================================================================
    # Stage-J1: Pre-latch hbm_rq_m_state / bk_rq_m_state & state flags (kills last 21-lvl cone!)
    # Stage-J2: Pre-latch mtc_tag_cmp_q / mtc_tag_set_q (kills 20-lvl mtc_tag_mshr_i cone!)
    # =========================================================================
    s = must_replace(
        s,
        "    reg [14:0]  hbm_rq_hash15;\n",
        "    reg [14:0]  hbm_rq_hash15;\n"
        "    // Stage-J1: Pre-latched MSHR state flags in hbm_rq & bk_rq (kills 32:1 m_state mux!)\n"
        "    reg [3:0]   hbm_rq_m_state, bk_rq_m_state;\n"
        "    reg         hbm_rq_m_valid, bk_rq_m_valid;\n"
        "    reg         hbm_rq_is_desc_w, hbm_rq_is_dir_rd, hbm_rq_is_sethdr_w, hbm_rq_is_hash_w;\n"
        "    reg         bk_rq_is_byp_w, bk_rq_is_prom_w;\n"
        "    // Stage-J2: Pre-latched MTC compare tag & set index (kills 32:1 mux on mtc_tag_mshr_i!)\n"
        "    reg [14:0]  mtc_tag_cmp_q;\n"
        "    reg [6:0]   mtc_tag_set_q;\n",
        "J1/J2 decls",
    )
    s = must_replace(
        s,
        "    wire [14:0] mtc_cmp_tag = {m_ext_tag[mtc_tag_mshr_i][3:0], m_blk[mtc_tag_mshr_i][20:10]};\n",
        "    wire [14:0] mtc_cmp_tag = mtc_tag_cmp_q;\n",
        "J2 mtc_cmp_tag pure flop",
    )
    s = must_replace(
        s,
        "    wire bk_is_1w_prom_b = bk_rq_v && m_valid[bk_rq_id] &&\n"
        "                           (m_state[bk_rq_id] == MS_BK_BYP_WAIT) &&\n"
        "                           bk_rq_is_1w_mode;\n",
        "    wire bk_is_1w_prom_b = bk_rq_v && bk_rq_is_byp_w && bk_rq_is_1w_mode;\n",
        "J1 bk_is_1w_prom_b",
    )
    s = must_replace(
        s,
        "    wire hbm_is_desc_wait    = hbm_id_is_mshr && m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_TAG_DESC_WAIT);\n"
        "    wire hbm_is_dir_rd       = hbm_id_is_mshr && m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_COMP_DEC_WAIT) &&\n"
        "                               (m_kind[hbm_mshr_i] == MK_DIRECT_HBM);\n",
        "    wire hbm_is_desc_wait    = hbm_rq_is_desc_w;\n"
        "    wire hbm_is_dir_rd       = hbm_rq_is_dir_rd;\n",
        "J1 hbm_is_desc/dir pure flops",
    )
    s = must_replace(
        s,
        "    wire bk_prom_odd_clash = bk_rq_v && m_valid[bk_rq_id] && (m_state[bk_rq_id] == MS_BK_PROM_WAIT) &&\n"
        "                             m_beat_cnt[bk_rq_id][0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n"
        "    wire bk_prom_ov_busy   = bk_rq_v && m_valid[bk_rq_id] && (m_state[bk_rq_id] == MS_BK_PROM_WAIT) &&\n"
        "                             bk_rq_m_wr && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n",
        "    wire bk_prom_odd_clash = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             m_beat_cnt[bk_rq_id][0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n"
        "    wire bk_prom_ov_busy   = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             bk_rq_m_wr && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n",
        "J1 bk_prom clash/ov pure flops",
    )
    s = must_replace(
        s,
        "    wire vbq_do_sethdr  = hbm_rq_v && hbm_rq_consume && hbm_id_is_mshr &&\n"
        "                          m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                          hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room);\n",
        "    wire vbq_do_sethdr  = hbm_rq_v && hbm_rq_consume && hbm_rq_is_sethdr_w &&\n"
        "                          hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room);\n",
        "J1 vbq_do_sethdr pure flop",
    )
    s = must_replace(
        s,
        "    wire ev_j_mshr        = ev_j_go && !ev_j_hum && hbm_id_is_mshr && m_valid[hbm_mshr_i];\n"
        "    wire ev_j_zero        = ev_j_mshr && (m_state[hbm_mshr_i] == MS_TAG_DESC_WAIT) && (hbm_rq_d[17:16] == WAY_ZERO);\n"
        "    wire ev_j_dir_end     = ev_j_mshr && (m_state[hbm_mshr_i] == MS_COMP_DEC_WAIT) && (hbm_rq_m_kind == MK_DIRECT_HBM) && (m_beat_cnt[hbm_mshr_i] == 5'd1);\n",
        "    wire ev_j_mshr        = ev_j_go && !ev_j_hum && hbm_id_is_mshr && hbm_rq_m_valid;\n"
        "    wire ev_j_zero        = ev_j_mshr && hbm_rq_is_desc_w && (hbm_rq_d[17:16] == WAY_ZERO);\n"
        "    wire ev_j_dir_end     = ev_j_mshr && hbm_rq_is_dir_rd && (m_beat_cnt[hbm_mshr_i] == 5'd1);\n",
        "J1 ev_j_* pure flops",
    )
    s = must_replace(
        s,
        "    wire ev_k_go          = bk_rq_v && bk_rq_consume && m_valid[bk_rq_id];\n"
        "    wire ev_k_byp         = ev_k_go && (m_state[bk_rq_id] == MS_BK_BYP_WAIT);\n",
        "    wire ev_k_go          = bk_rq_v && bk_rq_consume && bk_rq_m_valid;\n"
        "    wire ev_k_byp         = ev_k_go && bk_rq_is_byp_w;\n",
        "J1 ev_k_go/byp pure flops",
    )
    s = must_replace(
        s,
        "    wire ev_k_prom        = ev_k_go && (m_state[bk_rq_id] == MS_BK_PROM_WAIT);\n",
        "    wire ev_k_prom        = ev_k_go && bk_rq_is_prom_w;\n",
        "J1 ev_k_prom pure flop",
    )
    s = must_replace(
        s,
        "    wire       ev_j2_hash_e = ev_j_mshr && (m_state[hbm_mshr_i] == MS_TAG_HASH_WAIT) && (m_beat_cnt[hbm_mshr_i] == 5'd3);\n"
        "    wire       ev_j2_desc   = ev_j_mshr && (m_state[hbm_mshr_i] == MS_TAG_DESC_WAIT);\n"
        "    wire       ev_j2_sethdr = ev_j_mshr && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT);\n",
        "    wire       ev_j2_hash_e = ev_j_mshr && hbm_rq_is_hash_w && (m_beat_cnt[hbm_mshr_i] == 5'd3);\n"
        "    wire       ev_j2_desc   = ev_j_mshr && hbm_rq_is_desc_w;\n"
        "    wire       ev_j2_sethdr = ev_j_mshr && hbm_rq_is_sethdr_w;\n",
        "J1 ev_j2_* pure flops",
    )
    s = must_replace(
        s,
        "            hbm_rq_m_issue_cyc <= 12'd0; hbm_rq_m_bk_r_acc <= 5'd0; hbm_rq_m_bk_w_acc <= 5'd0; hbm_rq_hash15 <= 15'd0;\n",
        "            hbm_rq_m_issue_cyc <= 12'd0; hbm_rq_m_bk_r_acc <= 5'd0; hbm_rq_m_bk_w_acc <= 5'd0; hbm_rq_hash15 <= 15'd0;\n"
        "            hbm_rq_m_state <= 4'd0; bk_rq_m_state <= 4'd0; hbm_rq_m_valid <= 1'b0; bk_rq_m_valid <= 1'b0;\n"
        "            hbm_rq_is_desc_w <= 1'b0; hbm_rq_is_dir_rd <= 1'b0; hbm_rq_is_sethdr_w <= 1'b0; hbm_rq_is_hash_w <= 1'b0;\n"
        "            bk_rq_is_byp_w <= 1'b0; bk_rq_is_prom_w <= 1'b0;\n"
        "            mtc_tag_cmp_q <= 15'd0; mtc_tag_set_q <= 7'd0;\n",
        "J1/J2 resets",
    )

    # Pre-latch hbm_rq_m_state / flags & bk_rq_m_state / flags at capture!
    def hbm_j1_lines(id_expr: str) -> str:
        i5 = f"{id_expr}[4:0]"
        return (
            f"                    hbm_rq_m_state     <= m_state[{i5}];\n"
            f"                    hbm_rq_m_valid     <= m_valid[{i5}];\n"
            f"                    hbm_rq_is_desc_w   <= ({id_expr} < 6'd32) && m_valid[{i5}] && (m_state[{i5}] == MS_TAG_DESC_WAIT);\n"
            f"                    hbm_rq_is_dir_rd   <= ({id_expr} < 6'd32) && m_valid[{i5}] && (m_state[{i5}] == MS_COMP_DEC_WAIT) && (m_kind[{i5}] == MK_DIRECT_HBM);\n"
            f"                    hbm_rq_is_sethdr_w <= ({id_expr} < 6'd32) && m_valid[{i5}] && (m_state[{i5}] == MS_SETHDR_WAIT);\n"
            f"                    hbm_rq_is_hash_w   <= ({id_expr} < 6'd32) && m_valid[{i5}] && (m_state[{i5}] == MS_TAG_HASH_WAIT);\n"
        )

    def bk_j1_lines(id_expr: str) -> str:
        return (
            f"                    bk_rq_m_state      <= m_state[{id_expr}];\n"
            f"                    bk_rq_m_valid      <= m_valid[{id_expr}];\n"
            f"                    bk_rq_is_byp_w     <= m_valid[{id_expr}] && (m_state[{id_expr}] == MS_BK_BYP_WAIT);\n"
            f"                    bk_rq_is_prom_w    <= m_valid[{id_expr}] && (m_state[{id_expr}] == MS_BK_PROM_WAIT);\n"
        )

    s = replace_section(
        s,
        "            // Stage-H1: 2-Entry Registered Skid Buffers for hbm_rdata & bk_rdata",
        "            if (bk_rq_v && bk_rq_consume) begin",
        lambda sec: sec.replace(
            "                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rskid_id[4:0]][3:0], m_blk[hbm_rskid_id[4:0]][20:10]}) ^ {m_chunk[hbm_rskid_id[4:0]], 10'd0};\n",
            "                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rskid_id[4:0]][3:0], m_blk[hbm_rskid_id[4:0]][20:10]}) ^ {m_chunk[hbm_rskid_id[4:0]], 10'd0};\n" + hbm_j1_lines("hbm_rskid_id"),
        ).replace(
            "                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rdata_id[4:0]][3:0], m_blk[hbm_rdata_id[4:0]][20:10]}) ^ {m_chunk[hbm_rdata_id[4:0]], 10'd0};\n",
            "                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rdata_id[4:0]][3:0], m_blk[hbm_rdata_id[4:0]][20:10]}) ^ {m_chunk[hbm_rdata_id[4:0]], 10'd0};\n" + hbm_j1_lines("hbm_rdata_id"),
        ),
        "J1 hbm_rq state flags",
    )
    s = replace_section(
        s,
        "            if (bk_rq_v && bk_rq_consume) begin",
        "            // B. Registered 2-Beat Host Read Serializer",
        lambda sec: sec.replace(
            "                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rskid_id];\n",
            "                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rskid_id];\n" + bk_j1_lines("bk_rskid_id"),
        ).replace(
            "                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rdata_id];\n",
            "                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rdata_id];\n" + bk_j1_lines("bk_rdata_id"),
        ),
        "J1 bk_rq state flags",
    )
    # Use hbm_rq_m_state & bk_rq_is_* inside Block J & Block K!
    s = must_replace(
        s,
        "                // ---- J2: Non-Blocking MSHR HBM Returns ----\n"
        "                else if (hbm_id_is_mshr && m_valid[hbm_mshr_i]) begin\n"
        "                    case (m_state[hbm_mshr_i])\n",
        "                // ---- J2: Non-Blocking MSHR HBM Returns ----\n"
        "                else if (hbm_id_is_mshr && hbm_rq_m_valid) begin\n"
        "                    case (hbm_rq_m_state)\n",
        "J1 Block J2 pure flop state",
    )
    s = must_replace(
        s,
        "            if (bk_rq_v && bk_rq_consume && m_valid[bk_rq_id]) begin\n"
        "                if (m_state[bk_rq_id] == MS_BK_BYP_WAIT) begin\n",
        "            if (bk_rq_v && bk_rq_consume && bk_rq_m_valid) begin\n"
        "                if (bk_rq_is_byp_w) begin\n",
        "J1 Block K byp pure flop",
    )
    s = must_replace(
        s,
        "                end else if (m_state[bk_rq_id] == MS_BK_PROM_WAIT) begin\n",
        "                end else if (bk_rq_is_prom_w) begin\n",
        "J1 Block K prom pure flop",
    )
    # J2: Latch mtc_tag_cmp_q & mtc_tag_set_q in Block F!
    s = must_replace(
        s,
        "                    mtc_plru[m_blk[mtc_tag_mshr_i][9:3]] <= next_plru(mtc_plru[m_blk[mtc_tag_mshr_i][9:3]], mtc_hit_w);\n"
        "                    mtc_sram_ce                <= 1'b1;\n"
        "                    mtc_sram_we                <= 1'b0;\n"
        "                    mtc_sram_addr              <= {m_blk[mtc_tag_mshr_i][9:3], mtc_hit_w};\n",
        "                    mtc_plru[mtc_tag_set_q] <= next_plru(mtc_plru[mtc_tag_set_q], mtc_hit_w);\n"
        "                    mtc_sram_ce                <= 1'b1;\n"
        "                    mtc_sram_we                <= 1'b0;\n"
        "                    mtc_sram_addr              <= {mtc_tag_set_q, mtc_hit_w};\n",
        "J2 Block F use mtc_tag_set_q",
    )
    s = must_replace(
        s,
        "                mtc_tag_mshr_v     <= 2'd1;\n"
        "                mtc_tag_mshr_i     <= mtc_sel_i_q;\n",
        "                mtc_tag_mshr_v     <= 2'd1;\n"
        "                mtc_tag_mshr_i     <= mtc_sel_i_q;\n"
        "                mtc_tag_cmp_q      <= {m_ext_tag[mtc_sel_i_q][3:0], m_blk[mtc_sel_i_q][20:10]};\n"
        "                mtc_tag_set_q      <= m_blk[mtc_sel_i_q][9:3];\n",
        "J2 Block F latch mtc_tag_cmp_q/set_q",
    )

    return apply_stage_k(s)


def apply_stage_k(s: str) -> str:
    """
    Stage-K Final HF-Hop Closure Pass:
      K1: Pre-latch bk_rq_beat[4:0] & bk_rq_b_eq0/1/15 (with same-ID forwarding)
          and replace ALL remaining m_*[bk_rq_id] reads in wires & Block K with pure flops!
          -> kills top physical path (score=40, 8 HF-hops into dbc0/1_data_wdata, buf_sram_*, rf_acc_*)!
      K2: Pre-latch hbm_rq_beat[4:0] + hbm_rq_b_eq1/3 + hbm_rq_m_wr/cslot + ALL hbm_rq_hum_*
          (with same-ID & same-HUM forwarding) and precompute 1-bit pure flops:
          hbm_rq_hum_want_1w, hbm_rq_hum_miss_b, hbm_rq_needs_rdata!
          Replace ALL remaining hum_*[hbm_hum_i] & m_*[hbm_mshr_i] reads in wires, mshr_load_*,
          Block J1 & Block J2 with pure flops!
          -> kills #2 physical path (score=35, 7 HF-hops into 2,016 clk_mshr FFs)!
    """
    # 1. Declarations
    s = must_replace(
        s,
        "    reg [6:0]   mtc_tag_set_q;\n",
        "    reg [6:0]   mtc_tag_set_q;\n"
        "    // Stage-K1: Pre-latched bk_rq beat counter & eq flags (0 32:1 muxes on bk_rq_id!)\n"
        "    reg [4:0]   bk_rq_beat;\n"
        "    reg         bk_rq_b_eq0, bk_rq_b_eq1, bk_rq_b_eq15;\n"
        "    // Stage-K2: Pre-latched hbm_rq beat + HUM state & 1-bit consume flags (0 muxes on hbm_rq_id!)\n"
        "    reg [4:0]   hbm_rq_beat;\n"
        "    reg         hbm_rq_b_eq1, hbm_rq_b_eq3;\n"
        "    reg         hbm_rq_m_wr;\n"
        "    reg [2:0]   hbm_rq_m_cslot;\n"
        "    reg         hbm_rq_hum_v, hbm_rq_hum_1w, hbm_rq_hum_miss, hbm_rq_hum_pt, hbm_rq_hum_mtc_hit, hbm_rq_hum_wr;\n"
        "    reg [7:0]   hbm_rq_hum_rem, hbm_rq_hum_bursts;\n"
        "    reg         hbm_rq_hum_rem_eq1, hbm_rq_hum_rem_eq2, hbm_rq_hum_ch_le1;\n"
        "    reg         hbm_rq_hum_want_1w, hbm_rq_hum_miss_b, hbm_rq_needs_rdata;\n"
        "    reg [5:0]   hbm_rq_hum_req_id;\n"
        "    reg [1:0]   hbm_rq_hum_mode;\n"
        "    reg [4:0]   hbm_rq_hum_chunk;\n"
        "    reg [20:0]  hbm_rq_hum_blk;\n"
        "    reg [7:0]   hbm_rq_hum_ext_tag;\n"
        "    reg [2:0]   hbm_rq_hum_subline;\n",
        "K1/K2 decls",
    )

    # 2. Pure-flop combinational wires (hum_want_1w_promote, buf_wr_bk1w, hum_is_1w_miss_beat,
    #    hbm_needs_rdata, bk_prom_odd_clash, bk_prom_ov_busy, bk_1w_b1_busy)
    s = must_replace(
        s,
        "    wire hum_want_1w_promote = hbm_rq_v && hbm_id_is_hum &&\n"
        "                               hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&\n"
        "                               (hum_rem[hbm_hum_i] == 8'd1) &&\n"
        "                               (hum_1w_miss[hbm_hum_i] || !hbm_rq_tag_hit);\n",
        "    wire hum_want_1w_promote = hbm_rq_v && hbm_rq_hum_want_1w;\n",
        "K2 hum_want_1w_promote 1-gate",
    )
    s = must_replace(
        s,
        "    wire buf_wr_bk1w      = bk_is_1w_prom_b && (m_beat_cnt[bk_rq_id] == 5'd0) && !bk_rq_last;\n",
        "    wire buf_wr_bk1w      = bk_is_1w_prom_b && bk_rq_b_eq0 && !bk_rq_last;\n",
        "K1 buf_wr_bk1w pure flop",
    )
    s = must_replace(
        s,
        "    wire hum_is_1w_miss_beat = hbm_id_is_hum && hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&\n"
        "                               (hum_1w_miss[hbm_hum_i] || (!hbm_rq_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)));\n"
        "    wire hbm_is_desc_wait    = hbm_rq_is_desc_w;\n"
        "    wire hbm_is_dir_rd       = hbm_rq_is_dir_rd;\n"
        "    wire hbm_needs_rdata     = (hbm_id_is_hum && !hum_is_1w_miss_beat) || hbm_is_dir_rd || hbm_is_desc_wait;\n",
        "    wire hum_is_1w_miss_beat = hbm_rq_hum_miss_b;\n"
        "    wire hbm_is_desc_wait    = hbm_rq_is_desc_w;\n"
        "    wire hbm_is_dir_rd       = hbm_rq_is_dir_rd;\n"
        "    wire hbm_needs_rdata     = hbm_rq_needs_rdata;\n",
        "K2 hum_is_1w_miss_beat & hbm_needs_rdata 0-gate",
    )
    s = must_replace(
        s,
        "    wire bk_prom_odd_clash = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             m_beat_cnt[bk_rq_id][0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n"
        "    wire bk_prom_ov_busy   = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             bk_rq_m_wr && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n"
        "\n"
        "    wire bk_1w_b0_clash = buf_wr_bk1w && (buf_wr_codec || buf_wr_hbm || (wcol_active && (wcol_kind == 2'd2)));\n"
        "    wire bk_1w_b1_busy  = bk_is_1w_prom_b && ((m_beat_cnt[bk_rq_id] == 5'd1) || bk_rq_last) && (inst1w_st != 3'd0);\n",
        "    wire bk_prom_odd_clash = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             bk_rq_beat[0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n"
        "    wire bk_prom_ov_busy   = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             bk_rq_m_wr && (bk_rq_b_eq15 || bk_rq_last) &&\n"
        "                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);\n"
        "\n"
        "    wire bk_1w_b0_clash = buf_wr_bk1w && (buf_wr_codec || buf_wr_hbm || (wcol_active && (wcol_kind == 2'd2)));\n"
        "    wire bk_1w_b1_busy  = bk_is_1w_prom_b && (bk_rq_b_eq1 || bk_rq_last) && (inst1w_st != 3'd0);\n",
        "K1 bk_prom/bk_1w pure flops",
    )

    # 3. mshr_load_* pure flops (kills 4:1 hum mux into 2,016 clk_mshr FFs!)
    s = must_replace(
        s,
        "        end else if (hum_do_1w_promote) begin\n"
        "            mshr_load_en        = 1'b1;\n"
        "            mshr_load_idx       = mshr_free_idx;\n"
        "            mshr_load_req_id    = hum_req_id[hbm_hum_i];\n"
        "            mshr_load_wr        = hum_wr[hbm_hum_i];\n"
        "            mshr_load_mode      = DC_1W_64B;\n"
        "            mshr_load_chunk     = hum_chunk[hbm_hum_i];\n"
        "            mshr_load_blk       = hum_blk[hbm_hum_i];\n"
        "            mshr_load_ext_tag   = hum_ext_tag[hbm_hum_i];\n"
        "            mshr_load_subline   = hum_subline[hbm_hum_i];\n"
        "            mshr_load_tier_b    = 1'b0;\n"
        "            mshr_load_sec_b     = 3'd4;\n"
        "        end\n",
        "        end else if (hum_do_1w_promote) begin\n"
        "            mshr_load_en        = 1'b1;\n"
        "            mshr_load_idx       = mshr_free_idx;\n"
        "            mshr_load_req_id    = hbm_rq_hum_req_id;\n"
        "            mshr_load_wr        = hbm_rq_hum_wr;\n"
        "            mshr_load_mode      = DC_1W_64B;\n"
        "            mshr_load_chunk     = hbm_rq_hum_chunk;\n"
        "            mshr_load_blk       = hbm_rq_hum_blk;\n"
        "            mshr_load_ext_tag   = hbm_rq_hum_ext_tag;\n"
        "            mshr_load_subline   = hbm_rq_hum_subline;\n"
        "            mshr_load_tier_b    = 1'b0;\n"
        "            mshr_load_sec_b     = 3'd4;\n"
        "        end\n",
        "K2 mshr_load pure flops",
    )

    # 4. ev_j_*, ev_k_*, dbc_addr_par, rf_ev_j1, ev_j2_hash_e pure flops
    s = must_replace(
        s,
        "    wire ev_j_hum         = ev_j_go && hbm_id_is_hum && hum_valid[hbm_hum_i];\n"
        "    wire ev_j_hum_miss    = ev_j_hum && hum_is_1w[hbm_hum_i] && (hum_1w_miss[hbm_hum_i] || (!hbm_rq_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)));\n"
        "    wire ev_j_hum_1w_prom = ev_j_hum_miss && (hum_rem[hbm_hum_i] == 8'd1) && mshr_has_free;\n"
        "    wire ev_j_hum_hit_end = ev_j_hum && !ev_j_hum_miss && (hum_rem[hbm_hum_i] == 8'd1);\n"
        "    wire ev_j_mshr        = ev_j_go && !ev_j_hum && hbm_id_is_mshr && hbm_rq_m_valid;\n"
        "    wire ev_j_zero        = ev_j_mshr && hbm_rq_is_desc_w && (hbm_rq_d[17:16] == WAY_ZERO);\n"
        "    wire ev_j_dir_end     = ev_j_mshr && hbm_rq_is_dir_rd && (m_beat_cnt[hbm_mshr_i] == 5'd1);\n",
        "    wire ev_j_hum         = ev_j_go && hbm_id_is_hum && hbm_rq_hum_v;\n"
        "    wire ev_j_hum_miss    = ev_j_hum && hbm_rq_hum_miss_b;\n"
        "    wire ev_j_hum_1w_prom = ev_j_hum_miss && hbm_rq_hum_rem_eq1 && mshr_has_free;\n"
        "    wire ev_j_hum_hit_end = ev_j_hum && !ev_j_hum_miss && hbm_rq_hum_rem_eq1;\n"
        "    wire ev_j_mshr        = ev_j_go && !ev_j_hum && hbm_id_is_mshr && hbm_rq_m_valid;\n"
        "    wire ev_j_zero        = ev_j_mshr && hbm_rq_is_desc_w && (hbm_rq_d[17:16] == WAY_ZERO);\n"
        "    wire ev_j_dir_end     = ev_j_mshr && hbm_rq_is_dir_rd && hbm_rq_b_eq1;\n",
        "K2 ev_j_* pure flops",
    )
    s = must_replace(
        s,
        "    wire ev_k_byp_last    = ev_k_byp && ((m_beat_cnt[bk_rq_id] == 5'd1) || bk_rq_last);\n"
        "    wire ev_k_byp_clr_mv  = ev_k_byp_last && !bk_rq_is_1w_mode;\n"
        "    wire ev_k_byp_b0_buf  = ev_k_byp && !ev_k_byp_last && bk_rq_is_1w_mode;\n"
        "    wire ev_k_prom        = ev_k_go && bk_rq_is_prom_w;\n"
        "    wire ev_k_prom_odd    = ev_k_prom && m_beat_cnt[bk_rq_id][0];\n"
        "    wire ev_k_prom_last   = ev_k_prom && ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last);\n",
        "    wire ev_k_byp_last    = ev_k_byp && (bk_rq_b_eq1 || bk_rq_last);\n"
        "    wire ev_k_byp_clr_mv  = ev_k_byp_last && !bk_rq_is_1w_mode;\n"
        "    wire ev_k_byp_b0_buf  = ev_k_byp && !ev_k_byp_last && bk_rq_is_1w_mode;\n"
        "    wire ev_k_prom        = ev_k_go && bk_rq_is_prom_w;\n"
        "    wire ev_k_prom_odd    = ev_k_prom && bk_rq_beat[0];\n"
        "    wire ev_k_prom_last   = ev_k_prom && (bk_rq_b_eq15 || bk_rq_last);\n",
        "K1 ev_k_* pure flops",
    )
    s = must_replace(
        s,
        "        (ev_k_prom_odd   ? {ev_k_dbc_e, (bk_rq_m_subline + m_beat_cnt[bk_rq_id][3:1])} : 9'd0) |\n",
        "        (ev_k_prom_odd   ? {ev_k_dbc_e, (bk_rq_m_subline + bk_rq_beat[3:1])} : 9'd0) |\n",
        "K1 dbc_addr_par pure flop",
    )
    s = must_replace(
        s,
        "    wire rf_ev_j1    = ev_j_hum_hit_end && hum_is_1w[hbm_hum_i] && (hum_chunk[hbm_hum_i] <= 5'd1);\n",
        "    wire rf_ev_j1    = ev_j_hum_hit_end && hbm_rq_hum_1w && hbm_rq_hum_ch_le1;\n",
        "K2 rf_ev_j1 pure flop",
    )
    s = must_replace(
        s,
        "    wire       ev_j2_hash_e = ev_j_mshr && hbm_rq_is_hash_w && (m_beat_cnt[hbm_mshr_i] == 5'd3);\n",
        "    wire       ev_j2_hash_e = ev_j_mshr && hbm_rq_is_hash_w && hbm_rq_b_eq3;\n",
        "K2 ev_j2_hash_e pure flop",
    )

    # 5. Forwarding helper wires right before always @(posedge clk)
    k_fw_wires = """
    // Stage-K1/K2: Exact same-ID / same-HUM forwarding wires for hbm_rq & bk_rq skid reloads!
    wire [4:0] bk_rq_beat_inc =
        ((bk_rq_is_byp_w && (bk_rq_b_eq1 || bk_rq_last)) ||
         (bk_rq_is_prom_w && (bk_rq_b_eq15 || bk_rq_last))) ? 5'd0 : (bk_rq_beat + 5'd1);
    wire [4:0] bk_rskid_beat_fw = (bk_rq_m_valid && (bk_rskid_id == bk_rq_id)) ? bk_rq_beat_inc : m_beat_cnt[bk_rskid_id];
    wire [4:0] bk_rdata_beat_fw = (bk_rq_m_valid && (bk_rdata_id == bk_rq_id)) ? bk_rq_beat_inc : m_beat_cnt[bk_rdata_id];

    wire [4:0] hbm_rq_beat_inc =
        hbm_rq_is_hash_w ? (hbm_rq_b_eq3 ? 5'd0 : (hbm_rq_beat + 5'd1)) :
        hbm_rq_is_dir_rd ? (hbm_rq_b_eq1 ? 5'd0 : 5'd1) : hbm_rq_beat;
    wire       hbm_rskid_same_m  = hbm_id_is_mshr && hbm_rq_m_valid && (hbm_rskid_id < 6'd32) && (hbm_rskid_id[4:0] == hbm_mshr_i);
    wire       hbm_rdata_same_m  = hbm_id_is_mshr && hbm_rq_m_valid && (hbm_rdata_id < 6'd32) && (hbm_rdata_id[4:0] == hbm_mshr_i);
    wire [4:0] hbm_rskid_beat_fw = hbm_rskid_same_m ? hbm_rq_beat_inc : m_beat_cnt[hbm_rskid_id[4:0]];
    wire [4:0] hbm_rdata_beat_fw = hbm_rdata_same_m ? hbm_rq_beat_inc : m_beat_cnt[hbm_rdata_id[4:0]];

    wire       hbm_rskid_is_hum_w = (hbm_rskid_id >= 6'd32) && (hbm_rskid_id < 6'd36);
    wire       hbm_rdata_is_hum_w = (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);
    wire       hbm_rskid_same_h   = hbm_id_is_hum && hbm_rq_hum_v && hbm_rskid_is_hum_w && (hbm_rskid_id[1:0] == hbm_hum_i);
    wire       hbm_rdata_same_h   = hbm_id_is_hum && hbm_rq_hum_v && hbm_rdata_is_hum_w && (hbm_rdata_id[1:0] == hbm_hum_i);
    wire       hbm_hum_nxt_v      = !hbm_rq_hum_rem_eq1;
    wire [7:0] hbm_hum_nxt_rem    = hbm_rq_hum_rem - 8'd1;
    wire       hbm_hum_nxt_miss   = hbm_rq_hum_rem_eq1 ? 1'b0 : (hbm_rq_hum_miss || hbm_rq_hum_miss_b);

    // Precomputed capture values for rskid (consumed), rdata (consumed), and rdata (idle !hbm_rq_v)
    wire       rs_hv     = hbm_rskid_same_h ? hbm_hum_nxt_v    : hum_valid[hbm_rskid_id[1:0]];
    wire [7:0] rs_hrem   = hbm_rskid_same_h ? hbm_hum_nxt_rem  : hum_rem[hbm_rskid_id[1:0]];
    wire       rs_hmiss  = hbm_rskid_same_h ? hbm_hum_nxt_miss : hum_1w_miss[hbm_rskid_id[1:0]];
    wire       rs_h1w    = hum_is_1w[hbm_rskid_id[1:0]];
    wire       rs_miss_b = hbm_rskid_is_hum_w && rs_hv && rs_h1w && (rs_hmiss || (!hbm_rskid_tag_hit && (rs_hrem == 8'd2)));
    wire       rs_w1w    = hbm_rskid_is_hum_w && rs_hv && rs_h1w && (rs_hrem == 8'd1) && (rs_hmiss || !hbm_rskid_tag_hit);
    wire       rs_desc   = (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_TAG_DESC_WAIT);
    wire       rs_dir    = (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rskid_id[4:0]] == MK_DIRECT_HBM);
    wire       rs_nrd    = (hbm_rskid_is_hum_w && !rs_miss_b) || rs_dir || rs_desc;

    wire       rdc_hv     = hbm_rdata_same_h ? hbm_hum_nxt_v    : hum_valid[hbm_rdata_id[1:0]];
    wire [7:0] rdc_hrem   = hbm_rdata_same_h ? hbm_hum_nxt_rem  : hum_rem[hbm_rdata_id[1:0]];
    wire       rdc_hmiss  = hbm_rdata_same_h ? hbm_hum_nxt_miss : hum_1w_miss[hbm_rdata_id[1:0]];
    wire       rdc_h1w    = hum_is_1w[hbm_rdata_id[1:0]];
    wire       rdc_miss_b = hbm_rdata_is_hum_w && rdc_hv && rdc_h1w && (rdc_hmiss || (!hbm_inline_tag_hit && (rdc_hrem == 8'd2)));
    wire       rdc_w1w    = hbm_rdata_is_hum_w && rdc_hv && rdc_h1w && (rdc_hrem == 8'd1) && (rdc_hmiss || !hbm_inline_tag_hit);
    wire       rd_desc    = (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_DESC_WAIT);
    wire       rd_dir     = (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rdata_id[4:0]] == MK_DIRECT_HBM);
    wire       rdc_nrd    = (hbm_rdata_is_hum_w && !rdc_miss_b) || rd_dir || rd_desc;

    wire       rdi_hv     = hum_valid[hbm_rdata_id[1:0]];
    wire [7:0] rdi_hrem   = hum_rem[hbm_rdata_id[1:0]];
    wire       rdi_hmiss  = hum_1w_miss[hbm_rdata_id[1:0]];
    wire       rdi_miss_b = hbm_rdata_is_hum_w && rdi_hv && rdc_h1w && (rdi_hmiss || (!hbm_inline_tag_hit && (rdi_hrem == 8'd2)));
    wire       rdi_w1w    = hbm_rdata_is_hum_w && rdi_hv && rdc_h1w && (rdi_hrem == 8'd1) && (rdi_hmiss || !hbm_inline_tag_hit);
    wire       rdi_nrd    = (hbm_rdata_is_hum_w && !rdi_miss_b) || rd_dir || rd_desc;
"""
    s = must_replace(
        s,
        "    always @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            // Registered streaming I/O outputs",
        k_fw_wires + "\n"
        "    always @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            // Registered streaming I/O outputs",
        "K1/K2 fw wires",
    )

    # 6. Resets
    s = must_replace(
        s,
        "            mtc_tag_cmp_q <= 15'd0; mtc_tag_set_q <= 7'd0;\n",
        "            mtc_tag_cmp_q <= 15'd0; mtc_tag_set_q <= 7'd0;\n"
        "            bk_rq_beat <= 5'd0; bk_rq_b_eq0 <= 1'b1; bk_rq_b_eq1 <= 1'b0; bk_rq_b_eq15 <= 1'b0;\n"
        "            hbm_rq_beat <= 5'd0; hbm_rq_b_eq1 <= 1'b0; hbm_rq_b_eq3 <= 1'b0;\n"
        "            hbm_rq_m_wr <= 1'b0; hbm_rq_m_cslot <= 3'd0;\n"
        "            hbm_rq_hum_v <= 1'b0; hbm_rq_hum_1w <= 1'b0; hbm_rq_hum_miss <= 1'b0; hbm_rq_hum_pt <= 1'b0;\n"
        "            hbm_rq_hum_mtc_hit <= 1'b0; hbm_rq_hum_wr <= 1'b0; hbm_rq_hum_rem <= 8'd0; hbm_rq_hum_bursts <= 8'd0;\n"
        "            hbm_rq_hum_rem_eq1 <= 1'b0; hbm_rq_hum_rem_eq2 <= 1'b0; hbm_rq_hum_ch_le1 <= 1'b0;\n"
        "            hbm_rq_hum_want_1w <= 1'b0; hbm_rq_hum_miss_b <= 1'b0; hbm_rq_needs_rdata <= 1'b0;\n"
        "            hbm_rq_hum_req_id <= 6'd0; hbm_rq_hum_mode <= 2'd0; hbm_rq_hum_chunk <= 5'd0;\n"
        "            hbm_rq_hum_blk <= 21'd0; hbm_rq_hum_ext_tag <= 8'd0; hbm_rq_hum_subline <= 3'd0;\n",
        "K1/K2 resets",
    )

    # 7. Capture in hbm_rq & bk_rq skid logic
    def hbm_k2_lines(id_expr: str, beat_expr: str, hv: str, hrem: str, hmiss: str, h1w: str, mb: str, w1w: str, nrd: str) -> str:
        i5 = f"{id_expr}[4:0]"
        i2 = f"{id_expr}[1:0]"
        return (
            f"                    hbm_rq_beat        <= {beat_expr};\n"
            f"                    hbm_rq_b_eq1       <= ({beat_expr} == 5'd1);\n"
            f"                    hbm_rq_b_eq3       <= ({beat_expr} == 5'd3);\n"
            f"                    hbm_rq_m_wr        <= m_wr[{i5}];\n"
            f"                    hbm_rq_m_cslot     <= m_cslot[{i5}];\n"
            f"                    hbm_rq_hum_v       <= {hv};\n"
            f"                    hbm_rq_hum_1w      <= {h1w};\n"
            f"                    hbm_rq_hum_miss    <= {hmiss};\n"
            f"                    hbm_rq_hum_rem     <= {hrem};\n"
            f"                    hbm_rq_hum_rem_eq1 <= ({hrem} == 8'd1);\n"
            f"                    hbm_rq_hum_rem_eq2 <= ({hrem} == 8'd2);\n"
            f"                    hbm_rq_hum_miss_b  <= {mb};\n"
            f"                    hbm_rq_hum_want_1w <= {w1w};\n"
            f"                    hbm_rq_needs_rdata <= {nrd};\n"
            f"                    hbm_rq_hum_pt      <= hum_is_pt[{i2}];\n"
            f"                    hbm_rq_hum_mtc_hit <= hum_mtc_hit[{i2}];\n"
            f"                    hbm_rq_hum_wr      <= hum_wr[{i2}];\n"
            f"                    hbm_rq_hum_bursts  <= hum_bursts[{i2}];\n"
            f"                    hbm_rq_hum_ch_le1  <= (hum_chunk[{i2}] <= 5'd1);\n"
            f"                    hbm_rq_hum_req_id  <= hum_req_id[{i2}];\n"
            f"                    hbm_rq_hum_mode    <= hum_mode[{i2}];\n"
            f"                    hbm_rq_hum_chunk   <= hum_chunk[{i2}];\n"
            f"                    hbm_rq_hum_blk     <= hum_blk[{i2}];\n"
            f"                    hbm_rq_hum_ext_tag <= hum_ext_tag[{i2}];\n"
            f"                    hbm_rq_hum_subline <= hum_subline[{i2}];\n"
        )

    def bk_k1_lines(beat_expr: str) -> str:
        return (
            f"                    bk_rq_beat         <= {beat_expr};\n"
            f"                    bk_rq_b_eq0        <= ({beat_expr} == 5'd0);\n"
            f"                    bk_rq_b_eq1        <= ({beat_expr} == 5'd1);\n"
            f"                    bk_rq_b_eq15       <= ({beat_expr} == 5'd15);\n"
        )

    # Patch the 3 hbm_rq capture sites (1: rskid consumed, 2: rdata consumed, 3: rdata idle !hbm_rq_v)
    s = replace_section(
        s,
        "            // Stage-H1: 2-Entry Registered Skid Buffers for hbm_rdata & bk_rdata",
        "            if (bk_rq_v && bk_rq_consume) begin",
        lambda sec: (
            sec.replace(
                "                    hbm_rq_is_hash_w   <= (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_TAG_HASH_WAIT);\n"
                "                    hbm_rskid_v       <= 1'b0;\n",
                "                    hbm_rq_is_hash_w   <= (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_TAG_HASH_WAIT);\n"
                + hbm_k2_lines("hbm_rskid_id", "hbm_rskid_beat_fw", "rs_hv", "rs_hrem", "rs_hmiss", "rs_h1w", "rs_miss_b", "rs_w1w", "rs_nrd")
                + "                    hbm_rskid_v       <= 1'b0;\n",
                1,
            ).replace(
                "                    hbm_rq_is_hash_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_HASH_WAIT);\n"
                "                end else begin\n",
                "                    hbm_rq_is_hash_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_HASH_WAIT);\n"
                + hbm_k2_lines("hbm_rdata_id", "hbm_rdata_beat_fw", "rdc_hv", "rdc_hrem", "rdc_hmiss", "rdc_h1w", "rdc_miss_b", "rdc_w1w", "rdc_nrd")
                + "                end else begin\n",
                1,
            ).replace(
                "                    hbm_rq_is_hash_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_HASH_WAIT);\n"
                "                end\n"
                "            end else if (hbm_rdata_valid && hbm_rdata_ready) begin\n",
                "                    hbm_rq_is_hash_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_HASH_WAIT);\n"
                + hbm_k2_lines("hbm_rdata_id", "m_beat_cnt[hbm_rdata_id[4:0]]", "rdi_hv", "rdi_hrem", "rdi_hmiss", "rdc_h1w", "rdi_miss_b", "rdi_w1w", "rdi_nrd")
                + "                end\n"
                "            end else if (hbm_rdata_valid && hbm_rdata_ready) begin\n",
                1,
            )
        ),
        "K2 hbm_rq capture 3 sites",
    )

    # Patch the 3 bk_rq capture sites (1: rskid consumed, 2: rdata consumed, 3: rdata idle !bk_rq_v)
    s = replace_section(
        s,
        "            if (bk_rq_v && bk_rq_consume) begin",
        "            // B. Registered 2-Beat Host Read Serializer",
        lambda sec: (
            sec.replace(
                "                    bk_rq_is_prom_w    <= m_valid[bk_rskid_id] && (m_state[bk_rskid_id] == MS_BK_PROM_WAIT);\n"
                "                    bk_rskid_v  <= 1'b0;\n",
                "                    bk_rq_is_prom_w    <= m_valid[bk_rskid_id] && (m_state[bk_rskid_id] == MS_BK_PROM_WAIT);\n"
                + bk_k1_lines("bk_rskid_beat_fw")
                + "                    bk_rskid_v  <= 1'b0;\n",
                1,
            ).replace(
                "                    bk_rq_is_prom_w    <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT);\n"
                "                end else begin\n",
                "                    bk_rq_is_prom_w    <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT);\n"
                + bk_k1_lines("bk_rdata_beat_fw")
                + "                end else begin\n",
                1,
            ).replace(
                "                    bk_rq_is_prom_w    <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT);\n"
                "                end\n"
                "            end else if (bk_rdata_valid && bk_rdata_ready) begin\n",
                "                    bk_rq_is_prom_w    <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT);\n"
                + bk_k1_lines("m_beat_cnt[bk_rdata_id]")
                + "                end\n"
                "            end else if (bk_rdata_valid && bk_rdata_ready) begin\n",
                1,
            )
        ),
        "K1 bk_rq capture 3 sites",
    )

    # 8. Replace ALL remaining hum_*[hbm_hum_i] & m_*[hbm_mshr_i] reads inside Block J1 & J2!
    s = must_replace(
        s,
        "                // ---- J1: Fast HUM Direct Read Return (PT / 1w_64B!) ----\n"
        "                if (hbm_id_is_hum && hum_valid[hbm_hum_i]) begin\n"
        "                    if (hum_is_1w[hbm_hum_i] && (hum_1w_miss[hbm_hum_i] || (!hbm_rq_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)))) begin\n"
        "                        // 1w_64B inline-ECC tag miss -> drain beat 2 cleanly, then promote to MSHR!\n"
        "                        hum_1w_miss[hbm_hum_i] <= 1'b1;\n"
        "                        if (hum_rem[hbm_hum_i] == 8'd1) begin\n"
        "                            hum_valid[hbm_hum_i]   <= 1'b0;\n"
        "                            hum_1w_miss[hbm_hum_i] <= 1'b0;\n"
        "                            if (mshr_has_free) begin\n"
        "                                m_kind[mshr_free_idx]      <= MK_1W_HIT_OR_MIS;\n"
        "                                m_hbm_b_acc[mshr_free_idx] <= 6'd2;\n"
        "                                m_bk_r_acc[mshr_free_idx]  <= 5'd0;\n"
        "                                m_bk_w_acc[mshr_free_idx]  <= 5'd0;\n"
        "                                m_page_res[mshr_free_idx]  <= 1'b0;\n"
        "                                m_mtc_hit[mshr_free_idx]   <= 1'b0;\n"
        "                    // G2: m_beat_cnt already 0 on idle/cmd MSHR\n"
        "                            end\n"
        "                        end else begin\n"
        "                            hum_rem[hbm_hum_i] <= hum_rem[hbm_hum_i] - 8'd1;\n"
        "                        end\n"
        "                    end else begin\n"
        "                        // Registered 256b host_rdata output (0 comb feedthrough!)\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= hbm_rq_d;\n"
        "                        host_rdata_last  <= (hum_rem[hbm_hum_i] == 8'd1);\n"
        "                        host_rdata_id    <= hum_req_id[hbm_hum_i];\n"
        "                        if (hum_rem[hbm_hum_i] == 8'd1) begin\n"
        "                            hum_valid[hbm_hum_i]  <= 1'b0;\n"
        "                            stat_hum_hits         <= stat_hum_hits + 16'd1;\n"
        "                            rp_v[2]               <= 1'b1;\n"
        "                            rp_pkt[2]             <= pack_resp(\n"
        "                                hum_req_id[hbm_hum_i], 1'b0, hum_mode[hbm_hum_i],\n"
        "                                hum_is_pt[hbm_hum_i], 1'b0, hum_mtc_hit[hbm_hum_i],\n"
        "                                1'b0, 1'b0, hum_bursts[hbm_hum_i],\n"
        "                                hum_is_1w[hbm_hum_i],\n"
        "                                (hum_is_pt[hbm_hum_i] ? 3'd5 : (hum_is_1w[hbm_hum_i] ? 3'd1 : 3'd0)),\n"
        "                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);\n"
        "                            if (hum_is_1w[hbm_hum_i] && (hum_chunk[hbm_hum_i] <= 5'd1)) begin\n"
        "                            end\n"
        "                        end else begin\n"
        "                            hum_rem[hbm_hum_i] <= hum_rem[hbm_hum_i] - 8'd1;\n"
        "                        end\n"
        "                    end\n"
        "                end\n",
        "                // ---- J1: Fast HUM Direct Read Return (PT / 1w_64B!) ----\n"
        "                if (hbm_id_is_hum && hbm_rq_hum_v) begin\n"
        "                    if (hbm_rq_hum_miss_b) begin\n"
        "                        // 1w_64B inline-ECC tag miss -> drain beat 2 cleanly, then promote to MSHR!\n"
        "                        hum_1w_miss[hbm_hum_i] <= 1'b1;\n"
        "                        if (hbm_rq_hum_rem_eq1) begin\n"
        "                            hum_valid[hbm_hum_i]   <= 1'b0;\n"
        "                            hum_1w_miss[hbm_hum_i] <= 1'b0;\n"
        "                            if (mshr_has_free) begin\n"
        "                                m_kind[mshr_free_idx]      <= MK_1W_HIT_OR_MIS;\n"
        "                                m_hbm_b_acc[mshr_free_idx] <= 6'd2;\n"
        "                                m_bk_r_acc[mshr_free_idx]  <= 5'd0;\n"
        "                                m_bk_w_acc[mshr_free_idx]  <= 5'd0;\n"
        "                                m_page_res[mshr_free_idx]  <= 1'b0;\n"
        "                                m_mtc_hit[mshr_free_idx]   <= 1'b0;\n"
        "                            end\n"
        "                        end else begin\n"
        "                            hum_rem[hbm_hum_i] <= hbm_rq_hum_rem - 8'd1;\n"
        "                        end\n"
        "                    end else begin\n"
        "                        // Registered 256b host_rdata output (0 comb feedthrough!)\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= hbm_rq_d;\n"
        "                        host_rdata_last  <= hbm_rq_hum_rem_eq1;\n"
        "                        host_rdata_id    <= hbm_rq_hum_req_id;\n"
        "                        if (hbm_rq_hum_rem_eq1) begin\n"
        "                            hum_valid[hbm_hum_i]  <= 1'b0;\n"
        "                            stat_hum_hits         <= stat_hum_hits + 16'd1;\n"
        "                            rp_v[2]               <= 1'b1;\n"
        "                            rp_pkt[2]             <= pack_resp(\n"
        "                                hbm_rq_hum_req_id, 1'b0, hbm_rq_hum_mode,\n"
        "                                hbm_rq_hum_pt, 1'b0, hbm_rq_hum_mtc_hit,\n"
        "                                1'b0, 1'b0, hbm_rq_hum_bursts,\n"
        "                                hbm_rq_hum_1w,\n"
        "                                (hbm_rq_hum_pt ? 3'd5 : (hbm_rq_hum_1w ? 3'd1 : 3'd0)),\n"
        "                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);\n"
        "                        end else begin\n"
        "                            hum_rem[hbm_hum_i] <= hbm_rq_hum_rem - 8'd1;\n"
        "                        end\n"
        "                    end\n"
        "                end\n",
        "K2 Block J1 pure flops",
    )

    s = must_replace(
        s,
        "                        MS_TAG_HASH_WAIT: begin\n"
        "                            if (beat_hash_hit && !m_hash_hit[hbm_mshr_i]) begin\n"
        "                                m_hash_hit[hbm_mshr_i] <= 1'b1;\n"
        "                                m_hash_way[hbm_mshr_i] <= {m_beat_cnt[hbm_mshr_i][1:0], beat_hash_slot};\n"
        "                            end\n"
        "                            if (m_beat_cnt[hbm_mshr_i] == 5'd3) begin\n"
        "                                m_beat_cnt[hbm_mshr_i] <= 5'd0;\n"
        "                                if (m_hash_hit[hbm_mshr_i] || beat_hash_hit) begin\n"
        "                                end else begin\n"
        "                                    m_page_res[hbm_mshr_i] <= 1'b0;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                m_beat_cnt[hbm_mshr_i] <= m_beat_cnt[hbm_mshr_i] + 5'd1;\n"
        "                            end\n"
        "                        end\n"
        "\n"
        "                        MS_TAG_DESC_WAIT: begin\n"
        "                            m_page_res[hbm_mshr_i]   <= 1'b1;\n"
        "                            m_slab[hbm_mshr_i]       <= hbm_rq_d[45:32];\n"
        "                            m_off[hbm_mshr_i]        <= hbm_rq_d[56:46];\n"
        "                            m_sub_b[hbm_mshr_i]      <= (hbm_rq_d[84:80] == 5'd0) ? 5'd6 :\n"
        "                                                        (hbm_rq_d[84:80] > 5'd16) ? 5'd16 : hbm_rq_d[84:80];\n"
        "\n"
        "                            // Refill 16KB MTC entry cleanly\n"
        "                            mtc_sram_ce    <= 1'b1;\n"
        "                            mtc_sram_we    <= 1'b1;\n"
        "                            mtc_sram_addr  <= {m_blk[hbm_mshr_i][9:3], plru_victim(mtc_plru[m_blk[hbm_mshr_i][9:3]])};\n"
        "                            mtc_data_wdata <= hbm_rq_d;\n"
        "                            mtc_tag_wdata  <= {4{1'b1, 1'b0, 1'b1, m_ext_tag[hbm_mshr_i][3:0], m_blk[hbm_mshr_i][20:10]}};\n"
        "                            mtc_tag_way_we <= (4'b0001 << plru_victim(mtc_plru[m_blk[hbm_mshr_i][9:3]]));\n"
        "\n"
        "                            if (hbm_rq_d[17:16] == WAY_ZERO) begin\n"
        "                                // Zero way hit -> return 2 zero beats immediately!\n"
        "                                host_rdata_valid    <= 1'b1;\n"
        "                                host_rdata          <= 256'd0;\n"
        "                                host_rdata_last     <= 1'b0;\n"
        "                                host_rdata_id       <= m_req_id[hbm_mshr_i];\n"
        "                                hrd_ser_v           <= 1'b1;\n"
        "                                hrd_ser_d1          <= 256'd0;\n"
        "                                hrd_ser_id          <= m_req_id[hbm_mshr_i];\n"
        "                                hrd_ser_wr          <= m_wr[hbm_mshr_i];\n"
        "                                hrd_ser_dbc_hit     <= 1'b0;\n"
        "                                hrd_ser_zero_hit    <= 1'b1;\n"
        "                                hrd_ser_coal        <= 1'b0;\n"
        "                                hrd_ser_mode        <= m_mode[hbm_mshr_i];\n"
        "                                hrd_ser_resp_pend   <= 1'b1;\n"
        "                            end else if (hbm_rq_d[17:16] == WAY_COMP) begin\n"
        "                                m_kind[hbm_mshr_i]  <= MK_Q4_COMP_RD;\n"
        "                            end else if (hbm_rq_d[17:16] == WAY_UNCOMP) begin\n"
        "                                m_kind[hbm_mshr_i]  <= MK_DIRECT_HBM;\n"
        "                            end else begin\n"
        "                            end\n"
        "                        end\n"
        "\n"
        "                        MS_SETHDR_WAIT: begin\n"
        "                            // BUG-10c + Rev-2 Set Headroom: capture pressure & victim, enqueue VBQ asynchronously!\n"
        "                            if (hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room)) begin\n"
        "                                // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q\n"
        "                                // Invalidate victim MTC way immediately so MTC holds zero stale WAY_UNCOMP!\n"
        "                                mtc_sram_ce    <= 1'b1;\n"
        "                                mtc_sram_we    <= 1'b0;\n"
        "                                mtc_sram_addr  <= {m_blk[hbm_mshr_i][9:3], 2'b00};\n"
        "                                mtc_tag_wdata  <= 72'd0;\n"
        "                                mtc_tag_way_we <= 4'b0001;\n"
        "                            end\n"
        "                            // Demand miss NEVER stalls behind background VBQ — launch CWF backing promote NOW!\n"
        "                        end\n"
        "\n"
        "                        MS_COMP_DEC_WAIT: begin\n"
        "                            if (m_kind[hbm_mshr_i] == MK_DIRECT_HBM) begin\n"
        "                                host_rdata_valid <= 1'b1;\n"
        "                                host_rdata       <= hbm_rq_d;\n"
        "                                host_rdata_last  <= (m_beat_cnt[hbm_mshr_i] == 5'd1);\n"
        "                                host_rdata_id    <= m_req_id[hbm_mshr_i];\n"
        "                                if (m_beat_cnt[hbm_mshr_i] == 5'd1) begin\n"
        "                                    m_beat_cnt[hbm_mshr_i] <= 5'd0;\n"
        "                                    rp_v[2]               <= 1'b1;\n"
        "                                    rp_pkt[2]             <= pack_resp(\n"
        "                                        m_req_id[hbm_mshr_i], 1'b0, m_mode[hbm_mshr_i],\n"
        "                                        1'b0, 1'b0, m_mtc_hit[hbm_mshr_i], 1'b0, 1'b0, 8'd2,\n"
        "                                        1'b1, 3'd1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);\n"
        "                                    if (m_chunk[hbm_mshr_i] <= 5'd1) begin\n"
        "                                    end\n"
        "                                end else begin\n"
        "                                    m_beat_cnt[hbm_mshr_i] <= 5'd1;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                codec_in_valid  <= 1'b1;\n"
        "                                codec_in_data   <= hbm_rq_d;\n"
        "                                codec_stream_id <= {1'b0, m_cslot[hbm_mshr_i]};\n"
        "                            end\n"
        "                        end\n",
        "                        MS_TAG_HASH_WAIT: begin\n"
        "                            if (beat_hash_hit && !m_hash_hit[hbm_mshr_i]) begin\n"
        "                                m_hash_hit[hbm_mshr_i] <= 1'b1;\n"
        "                                m_hash_way[hbm_mshr_i] <= {hbm_rq_beat[1:0], beat_hash_slot};\n"
        "                            end\n"
        "                            if (hbm_rq_b_eq3) begin\n"
        "                                m_beat_cnt[hbm_mshr_i] <= 5'd0;\n"
        "                                if (m_hash_hit[hbm_mshr_i] || beat_hash_hit) begin\n"
        "                                end else begin\n"
        "                                    m_page_res[hbm_mshr_i] <= 1'b0;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                m_beat_cnt[hbm_mshr_i] <= hbm_rq_beat + 5'd1;\n"
        "                            end\n"
        "                        end\n"
        "\n"
        "                        MS_TAG_DESC_WAIT: begin\n"
        "                            m_page_res[hbm_mshr_i]   <= 1'b1;\n"
        "                            m_slab[hbm_mshr_i]       <= hbm_rq_d[45:32];\n"
        "                            m_off[hbm_mshr_i]        <= hbm_rq_d[56:46];\n"
        "                            m_sub_b[hbm_mshr_i]      <= (hbm_rq_d[84:80] == 5'd0) ? 5'd6 :\n"
        "                                                        (hbm_rq_d[84:80] > 5'd16) ? 5'd16 : hbm_rq_d[84:80];\n"
        "\n"
        "                            // Refill 16KB MTC entry cleanly\n"
        "                            mtc_sram_ce    <= 1'b1;\n"
        "                            mtc_sram_we    <= 1'b1;\n"
        "                            mtc_sram_addr  <= {hbm_rq_m_blk[9:3], plru_victim(mtc_plru[hbm_rq_m_blk[9:3]])};\n"
        "                            mtc_data_wdata <= hbm_rq_d;\n"
        "                            mtc_tag_wdata  <= {4{1'b1, 1'b0, 1'b1, hbm_rq_m_ext_tag[3:0], hbm_rq_m_blk[20:10]}};\n"
        "                            mtc_tag_way_we <= (4'b0001 << plru_victim(mtc_plru[hbm_rq_m_blk[9:3]]));\n"
        "\n"
        "                            if (hbm_rq_d[17:16] == WAY_ZERO) begin\n"
        "                                // Zero way hit -> return 2 zero beats immediately!\n"
        "                                host_rdata_valid    <= 1'b1;\n"
        "                                host_rdata          <= 256'd0;\n"
        "                                host_rdata_last     <= 1'b0;\n"
        "                                host_rdata_id       <= hbm_rq_m_req_id;\n"
        "                                hrd_ser_v           <= 1'b1;\n"
        "                                hrd_ser_d1          <= 256'd0;\n"
        "                                hrd_ser_id          <= hbm_rq_m_req_id;\n"
        "                                hrd_ser_wr          <= hbm_rq_m_wr;\n"
        "                                hrd_ser_dbc_hit     <= 1'b0;\n"
        "                                hrd_ser_zero_hit    <= 1'b1;\n"
        "                                hrd_ser_coal        <= 1'b0;\n"
        "                                hrd_ser_mode        <= hbm_rq_m_mode;\n"
        "                                hrd_ser_resp_pend   <= 1'b1;\n"
        "                            end else if (hbm_rq_d[17:16] == WAY_COMP) begin\n"
        "                                m_kind[hbm_mshr_i]  <= MK_Q4_COMP_RD;\n"
        "                            end else if (hbm_rq_d[17:16] == WAY_UNCOMP) begin\n"
        "                                m_kind[hbm_mshr_i]  <= MK_DIRECT_HBM;\n"
        "                            end else begin\n"
        "                            end\n"
        "                        end\n"
        "\n"
        "                        MS_SETHDR_WAIT: begin\n"
        "                            // BUG-10c + Rev-2 Set Headroom: capture pressure & victim, enqueue VBQ asynchronously!\n"
        "                            if (hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room)) begin\n"
        "                                // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q\n"
        "                                // Invalidate victim MTC way immediately so MTC holds zero stale WAY_UNCOMP!\n"
        "                                mtc_sram_ce    <= 1'b1;\n"
        "                                mtc_sram_we    <= 1'b0;\n"
        "                                mtc_sram_addr  <= {hbm_rq_m_blk[9:3], 2'b00};\n"
        "                                mtc_tag_wdata  <= 72'd0;\n"
        "                                mtc_tag_way_we <= 4'b0001;\n"
        "                            end\n"
        "                            // Demand miss NEVER stalls behind background VBQ — launch CWF backing promote NOW!\n"
        "                        end\n"
        "\n"
        "                        MS_COMP_DEC_WAIT: begin\n"
        "                            if (hbm_rq_is_dir_rd) begin\n"
        "                                host_rdata_valid <= 1'b1;\n"
        "                                host_rdata       <= hbm_rq_d;\n"
        "                                host_rdata_last  <= hbm_rq_b_eq1;\n"
        "                                host_rdata_id    <= hbm_rq_m_req_id;\n"
        "                                if (hbm_rq_b_eq1) begin\n"
        "                                    m_beat_cnt[hbm_mshr_i] <= 5'd0;\n"
        "                                    rp_v[2]               <= 1'b1;\n"
        "                                    rp_pkt[2]             <= pack_resp(\n"
        "                                        hbm_rq_m_req_id, 1'b0, hbm_rq_m_mode,\n"
        "                                        1'b0, 1'b0, hbm_rq_m_mtc_hit, 1'b0, 1'b0, 8'd2,\n"
        "                                        1'b1, 3'd1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);\n"
        "                                end else begin\n"
        "                                    m_beat_cnt[hbm_mshr_i] <= 5'd1;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                codec_in_valid  <= 1'b1;\n"
        "                                codec_in_data   <= hbm_rq_d;\n"
        "                                codec_stream_id <= {1'b0, hbm_rq_m_cslot};\n"
        "                            end\n"
        "                        end\n",
        "K2 Block J2 pure flops",
    )

    # 9. Replace ALL remaining m_*[bk_rq_id] reads inside Block K!
    s = must_replace(
        s,
        "                if (bk_rq_is_byp_w) begin\n"
        "                    // 64B (2-beat) MBPF bypass or 1w_64B miss -> emit registered host_rdata!\n"
        "                    host_rdata_valid <= 1'b1;\n"
        "                    host_rdata       <= bk_rq_d;\n"
        "                    host_rdata_last  <= (m_beat_cnt[bk_rq_id] == 5'd1) || bk_rq_last;\n"
        "                    host_rdata_id    <= m_req_id[bk_rq_id];\n"
        "                    if ((m_beat_cnt[bk_rq_id] == 5'd1) || bk_rq_last) begin\n"
        "                        m_beat_cnt[bk_rq_id] <= 5'd0;\n"
        "                        // BUG-R2-02 + DATA-R2-04 fix: read per-MSHR beat-0 from BeatBuf[0xE0..0xFF], then install 2 bursts into HBM3E!\n"
        "                        if (!m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B)) begin\n"
        "                            inst1w_st   <= 3'd4;\n"
        "                            inst1w_mshr <= bk_rq_id;\n"
        "                            inst1w_addr <= {m_chunk[bk_rq_id][3:0], m_blk[bk_rq_id][16:0], m_subline[bk_rq_id], 1'b0};\n"
        "                            inst1w_b1   <= bk_rq_d;\n"
        "                        end else begin\n"
        "                        end\n"
        "                        rp_v[3]               <= 1'b1;\n"
        "                        rp_pkt[3]             <= pack_resp(\n"
        "                            m_req_id[bk_rq_id], m_wr[bk_rq_id], m_mode[bk_rq_id],\n"
        "                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,\n"
        "                            1'b0, 3'd0, 1'b0, m_mbpf_byp[bk_rq_id], 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);\n"
        "                        if (m_chunk[bk_rq_id] <= 5'd1) begin\n"
        "                        end\n"
        "                    end else begin\n"
        "                        if (!m_mbpf_byp[bk_rq_id] && (m_mode[bk_rq_id] == DC_1W_64B)) begin\n"
        "                        end\n"
        "                        m_beat_cnt[bk_rq_id] <= m_beat_cnt[bk_rq_id] + 5'd1;\n"
        "                    end\n"
        "                end else if (bk_rq_is_prom_w) begin\n"
        "                    // 512B (16-beat) Promotion with CRITICAL-WORD-FIRST (CWF) on beats 0..1!\n"
        "                    if (m_beat_cnt[bk_rq_id] < 5'd2) begin\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= bk_rq_d;\n"
        "                        host_rdata_last  <= (m_beat_cnt[bk_rq_id] == 5'd1);\n"
        "                        host_rdata_id    <= m_req_id[bk_rq_id];\n"
        "                        if (m_beat_cnt[bk_rq_id] == 5'd1) begin\n"
        "                            // CWF COMPLETE ON BEAT 2 — return to CPU immediately while beats 2..15 fill!\n"
        "                            stat_cwf_serves         <= stat_cwf_serves + 16'd1;\n"
        "                            rp_v[3]                 <= 1'b1;\n"
        "                            rp_pkt[3]               <= pack_resp(\n"
        "                                m_req_id[bk_rq_id], m_wr[bk_rq_id], m_mode[bk_rq_id],\n"
        "                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,\n"
        "                                1'b0, 3'd0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                        end\n"
        "                    end\n"
        "                    // Write 2-bank DBC on the fly (8 parallel cycles, CWF subline rotated, dedicated bk_fill_even_q!)\n"
        "                    alloc_dbc_e = m_dbc_entry[bk_rq_id];\n"
        "                    if (!m_beat_cnt[bk_rq_id][0]) begin\n"
        "                        bk_fill_even_q <= bk_rq_d;\n"
        "                    end else begin\n"
        "                    end\n"
        "\n"
        "                    if ((m_beat_cnt[bk_rq_id] == 5'd15) || bk_rq_last) begin\n"
        "                        m_beat_cnt[bk_rq_id] <= 5'd0;\n"
        "                        if (m_chunk[bk_rq_id] <= 5'd1) begin\n"
        "                        end\n"
        "                        if (m_wr[bk_rq_id]) begin\n"
        "                            // DATA-R2-02(b): Overlay real 64B host_wdata from BeatBuf onto promoted DBC subline!\n"
        "                            dbc_ov_st   <= 3'd1;\n"
        "                            dbc_ov_mshr <= bk_rq_id;\n"
        "                            dbc_ov_ent  <= alloc_dbc_e;\n"
        "                            dbc_ov_subl <= m_subline[bk_rq_id];\n"
        "                        end else begin\n"
        "                            dbc_tag[alloc_dbc_e] <= {m_chunk[bk_rq_id], m_blk[bk_rq_id][20:4]};\n"
        "                            for (k = 0; k < 4; k = k + 1) begin\n"
        "                                if (coal_valid[k] && (coal_mshr[k] == bk_rq_id)) begin\n"
        "                                    coal_ready[k]   <= 1'b1;\n"
        "                                    coal_dbc_ent[k] <= alloc_dbc_e;\n"
        "                                end\n"
        "                            end\n"
        "                        end\n"
        "                    end else begin\n"
        "                        m_beat_cnt[bk_rq_id] <= m_beat_cnt[bk_rq_id] + 5'd1;\n"
        "                    end\n"
        "                end\n",
        "                if (bk_rq_is_byp_w) begin\n"
        "                    // 64B (2-beat) MBPF bypass or 1w_64B miss -> emit registered host_rdata!\n"
        "                    host_rdata_valid <= 1'b1;\n"
        "                    host_rdata       <= bk_rq_d;\n"
        "                    host_rdata_last  <= bk_rq_b_eq1 || bk_rq_last;\n"
        "                    host_rdata_id    <= bk_rq_m_req_id;\n"
        "                    if (bk_rq_b_eq1 || bk_rq_last) begin\n"
        "                        m_beat_cnt[bk_rq_id] <= 5'd0;\n"
        "                        // BUG-R2-02 + DATA-R2-04 fix: read per-MSHR beat-0 from BeatBuf[0xE0..0xFF], then install 2 bursts into HBM3E!\n"
        "                        if (bk_rq_is_1w_mode) begin\n"
        "                            inst1w_st   <= 3'd4;\n"
        "                            inst1w_mshr <= bk_rq_id;\n"
        "                            inst1w_addr <= {bk_rq_m_chunk[3:0], bk_rq_m_blk[16:0], bk_rq_m_subline, 1'b0};\n"
        "                            inst1w_b1   <= bk_rq_d;\n"
        "                        end\n"
        "                        rp_v[3]               <= 1'b1;\n"
        "                        rp_pkt[3]             <= pack_resp(\n"
        "                            bk_rq_m_req_id, bk_rq_m_wr, bk_rq_m_mode,\n"
        "                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,\n"
        "                            1'b0, 3'd0, 1'b0, bk_rq_m_mbpf_byp, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);\n"
        "                    end else begin\n"
        "                        m_beat_cnt[bk_rq_id] <= bk_rq_beat + 5'd1;\n"
        "                    end\n"
        "                end else if (bk_rq_is_prom_w) begin\n"
        "                    // 512B (16-beat) Promotion with CRITICAL-WORD-FIRST (CWF) on beats 0..1!\n"
        "                    if (bk_rq_b_eq0 || bk_rq_b_eq1) begin\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= bk_rq_d;\n"
        "                        host_rdata_last  <= bk_rq_b_eq1;\n"
        "                        host_rdata_id    <= bk_rq_m_req_id;\n"
        "                        if (bk_rq_b_eq1) begin\n"
        "                            // CWF COMPLETE ON BEAT 2 — return to CPU immediately while beats 2..15 fill!\n"
        "                            stat_cwf_serves         <= stat_cwf_serves + 16'd1;\n"
        "                            rp_v[3]                 <= 1'b1;\n"
        "                            rp_pkt[3]               <= pack_resp(\n"
        "                                bk_rq_m_req_id, bk_rq_m_wr, bk_rq_m_mode,\n"
        "                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,\n"
        "                                1'b0, 3'd0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                        end\n"
        "                    end\n"
        "                    // Write 2-bank DBC on the fly (8 parallel cycles, CWF subline rotated, dedicated bk_fill_even_q!)\n"
        "                    alloc_dbc_e = bk_rq_m_dbc_ent;\n"
        "                    if (!bk_rq_beat[0]) begin\n"
        "                        bk_fill_even_q <= bk_rq_d;\n"
        "                    end\n"
        "\n"
        "                    if (bk_rq_b_eq15 || bk_rq_last) begin\n"
        "                        m_beat_cnt[bk_rq_id] <= 5'd0;\n"
        "                        if (bk_rq_m_wr) begin\n"
        "                            // DATA-R2-02(b): Overlay real 64B host_wdata from BeatBuf onto promoted DBC subline!\n"
        "                            dbc_ov_st   <= 3'd1;\n"
        "                            dbc_ov_mshr <= bk_rq_id;\n"
        "                            dbc_ov_ent  <= bk_rq_m_dbc_ent;\n"
        "                            dbc_ov_subl <= bk_rq_m_subline;\n"
        "                        end else begin\n"
        "                            dbc_tag[bk_rq_m_dbc_ent] <= {bk_rq_m_chunk, bk_rq_m_blk[20:4]};\n"
        "                            for (k = 0; k < 4; k = k + 1) begin\n"
        "                                if (coal_valid[k] && (coal_mshr[k] == bk_rq_id)) begin\n"
        "                                    coal_ready[k]   <= 1'b1;\n"
        "                                    coal_dbc_ent[k] <= bk_rq_m_dbc_ent;\n"
        "                                end\n"
        "                            end\n"
        "                        end\n"
        "                    end else begin\n"
        "                        m_beat_cnt[bk_rq_id] <= bk_rq_beat + 5'd1;\n"
        "                    end\n"
        "                end\n",
        "K1 Block K pure flops",
    )

    # Stage-K3: Pre-latch 1-bit c_skid_rdata_busy_l, c_skid_k1_odd, c_skid_k1_ov_req (kills #1 path head -179ps!)
    s = must_replace(
        s,
        "    reg [4:0]   bk_rq_beat;\n",
        "    // Stage-K3: 0-gate pure-flop c_skid predicates (kills XOR2->OR3->OR2->2xDBT -179ps head of #1 path!)\n"
        "    reg         c_skid_rdata_busy_l, c_skid_k1_odd, c_skid_k1_ov_req;\n"
        "    reg [4:0]   bk_rq_beat;\n",
        "K3 decls",
    )
    s = must_replace(
        s,
        "    wire rdata_busy_l        = c_skid_v && c_skid_is_k1 && (c_skid_cnt[3:1] == c_skid_subline);\n",
        "    wire rdata_busy_l        = c_skid_rdata_busy_l;\n",
        "K3 rdata_busy_l 0-gate",
    )
    s = must_replace(
        s,
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]) ||\n"
        "                                   bk_rq_v;\n",
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   c_skid_k1_odd ||\n"
        "                                   bk_rq_v;\n",
        "K3 dbc_port_wr_busy_no_vbq",
    )
    s = must_replace(
        s,
        "    wire bk_prom_odd_clash = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             bk_rq_beat[0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && c_skid_is_k1 && c_skid_cnt[0]));\n"
        "    wire l1_ov_req         = c_skid_v && c_skid_is_k1 && ((c_skid_cnt == 5'd15) || c_skid_done) &&\n"
        "                             c_skid_wr;\n",
        "    wire bk_prom_odd_clash = bk_rq_v && bk_rq_is_prom_w &&\n"
        "                             bk_rq_beat[0] &&\n"
        "                             ((dbc_ov_st == 3'd6) || c_skid_k1_odd);\n"
        "    wire l1_ov_req         = c_skid_k1_ov_req;\n",
        "K3 bk_prom_odd_clash & l1_ov_req",
    )
    s = must_replace(
        s,
        "    wire ev_l1_odd        = ev_l1_go && c_skid_cnt[0];\n",
        "    wire ev_l1_odd        = c_skid_k1_odd;\n",
        "K3 ev_l1_odd",
    )
    s = must_replace(
        s,
        "    wire ev_m0a_wr_dbc    = (dbc_ov_st == 3'd6) && !(c_skid_v && c_skid_is_k1 && c_skid_cnt[0]);\n",
        "    wire ev_m0a_wr_dbc    = (dbc_ov_st == 3'd6) && !c_skid_k1_odd;\n",
        "K3 ev_m0a_wr_dbc",
    )
    s = must_replace(
        s,
        "                            !(c_skid_v && c_skid_is_k1 && c_skid_cnt[0]) && !bk_rq_v;\n",
        "                            !c_skid_k1_odd && !bk_rq_v;\n",
        "K3 ev_m2_rd_dbc",
    )
    s = must_replace(
        s,
        "    wire [4:0] bk_rq_beat_inc =\n",
        "    wire [4:0] c_skid_cnt_nxt = (c_skid_v && (codec_out_slot == c_skid_slot)) ?\n"
        "                                ((c_skid_done || (c_skid_cnt >= 5'd15)) ? 5'd0 : (c_skid_cnt + 5'd1)) :\n"
        "                                cs_out_cnt[codec_out_slot];\n"
        "    wire       c_skid_k1_nxt  = (cs_kind[codec_out_slot] == 3'd1);\n"
        "    wire [4:0] bk_rq_beat_inc =\n",
        "K3 c_skid_cnt_nxt wire",
    )
    s = must_replace(
        s,
        "            bk_rq_beat <= 5'd0; bk_rq_b_eq0 <= 1'b1; bk_rq_b_eq1 <= 1'b0; bk_rq_b_eq15 <= 1'b0;\n",
        "            c_skid_rdata_busy_l <= 1'b0; c_skid_k1_odd <= 1'b0; c_skid_k1_ov_req <= 1'b0;\n"
        "            bk_rq_beat <= 5'd0; bk_rq_b_eq0 <= 1'b1; bk_rq_b_eq1 <= 1'b0; bk_rq_b_eq15 <= 1'b0;\n",
        "K3 resets",
    )
    s = must_replace(
        s,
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
        "                c_skid_cnt          <= c_skid_cnt_nxt;\n"
        "                c_skid_is_k1        <= c_skid_k1_nxt;\n"
        "                c_skid_rdata_busy_l <= c_skid_k1_nxt && (c_skid_cnt_nxt[3:1] == m_subline[cs_idx[codec_out_slot]]);\n"
        "                c_skid_k1_odd       <= c_skid_k1_nxt && c_skid_cnt_nxt[0];\n"
        "                c_skid_k1_ov_req    <= c_skid_k1_nxt && ((c_skid_cnt_nxt == 5'd15) || codec_done) && m_wr[cs_idx[codec_out_slot]];\n"
        "                c_skid_is_bufwr     <= (cs_kind[codec_out_slot] == 3'd2) ||\n"
        "                                       (cs_kind[codec_out_slot] == 3'd3) ||\n"
        "                                       (cs_kind[codec_out_slot] == 3'd4);\n"
        "                c_skid_dbc_ent      <= m_dbc_entry[cs_idx[codec_out_slot]];\n"
        "                c_skid_wr           <= m_wr[cs_idx[codec_out_slot]];\n"
        "                c_skid_chunk        <= m_chunk[cs_idx[codec_out_slot]];\n"
        "                c_skid_req_id       <= m_req_id[cs_idx[codec_out_slot]];\n"
        "            end else if (c_skid_v) begin\n"
        "                c_skid_v            <= 1'b0;\n"
        "                c_skid_done         <= 1'b0;\n"
        "                c_skid_is_k1        <= 1'b0;\n"
        "                c_skid_rdata_busy_l <= 1'b0;\n"
        "                c_skid_k1_odd       <= 1'b0;\n"
        "                c_skid_k1_ov_req    <= 1'b0;\n"
        "                c_skid_is_bufwr     <= 1'b0;\n",
        "K3 c_skid capture & clear",
    )

    # ------------------------------------------------------------------
    # Stage-K4: P0 Deadlock & Starvation Closure
    # (1) 3-hop circular deadlock fix (caught on crypto_aes_sha256 & columnar_duckdb):
    #     Only bk_rq_v && bk_rq_is_prom_w writes DBC! A 1w_64B bypass beat (bk_rq_is_byp_w)
    #     NEVER writes DBC, so M2 (vbq_state==1 holding hbm_wr_chan_busy) must NOT wait on
    #     non-promote bk_rq_v (which waits on inst1w_st==0, which waits on !hbm_wr_chan_busy)!
    # (2) Preventive Block H Priority-2 starvation fix:
    #     Only shadow Priority-3 VBQ/drain when hbm_pick_v_q can actually issue/evict this cycle!
    # ------------------------------------------------------------------
    s = must_replace(
        s,
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   c_skid_k1_odd ||\n"
        "                                   bk_rq_v;\n",
        "    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||\n"
        "                                   c_skid_k1_odd ||\n"
        "                                   (bk_rq_v && bk_rq_is_prom_w);\n",
        "K4 dbc_port_wr_busy_no_vbq",
    )
    s = must_replace(
        s,
        "                            !c_skid_k1_odd && !bk_rq_v;\n",
        "                            !c_skid_k1_odd && !(bk_rq_v && bk_rq_is_prom_w);\n",
        "K4 ev_m2_rd_dbc",
    )
    s = must_replace(
        s,
        "                        !(c_skid_v && c_skid_is_k1 && c_skid_cnt[0]) &&\n"
        "                        !bk_rq_v) begin\n",
        "                        !c_skid_k1_odd &&\n"
        "                        !(bk_rq_v && bk_rq_is_prom_w)) begin\n",
        "K4 M2 rd_dbc",
    )
    s = must_replace(
        s,
        "    wire bh_p2_active     = hbm_pick_v_q;\n",
        "    wire bh_p2_active     = hbm_pick_v_q && (\n"
        "                            (hbm_pick_state_q != MS_COMP_HBM_CMD) ||\n"
        "                            ((hbm_pick_kind_q == MK_DIRECT_HBM) && (!hbm_pick_wr_q || !hbm_wr_chan_busy)) ||\n"
        "                            ((hbm_pick_kind_q != MK_DIRECT_HBM) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&\n"
        "                             (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy &&\n"
        "                             (!sel_hbm_vic_dirty || vbq_has_free)));\n",
        "K4 bh_p2_active",
    )
    s = must_replace(
        s,
        "                else if (hbm_pick_v_q) begin\n",
        "                else if (bh_p2_active) begin\n",
        "K4 Block H bh_p2_active",
    )

    # ------------------------------------------------------------------
    # Stage-K5: BUG-R3-GPU-01 + CPU-1/CPU-2/CPU-3 (+17 FFs total, 0 timing impact!)
    # (0) BUG-R3-GPU-01 (%42): serialize concurrent GPU 512B compressed writes
    #     via pure-flop cs_is_gpu_wr[7:0] + cs_any_gpu_wr gating fe_gpu_wr_codec_ok
    # (1) CPU-1 (%39): exclude read-only lazy-comp (vbq_kind==1) from vbq_cam_hit
    #     and store actual evicted victim block in vbq_load_blk on sethdr eviction
    # (2) CPU-2 (%39): MTC lazy-decomp coherence (invalidate WAY_COMP MTC way &
    #     skip MTC refill when chunk mode is DC_Q4_UNCOMP)
    # (3) CPU-3 (%39): M/D/8 codec queueing 4th-Wall scaling (<<7 instead of <<5)
    # ------------------------------------------------------------------
    # BUG-R3-GPU-01:
    s = must_replace(
        s,
        "    reg [7:0]           cs_is_wr;\n",
        "    reg [7:0]           cs_is_wr;\n"
        "    reg [7:0]           cs_is_gpu_wr;\n",
        "K5 cs_is_gpu_wr decl",
    )
    s = must_replace(
        s,
        "    wire                cs_any_wr_dec = |(cs_v & cs_is_wr);\n",
        "    wire                cs_any_wr_dec = |(cs_v & cs_is_wr);\n"
        "    wire                cs_any_gpu_wr = |(cs_v & cs_is_gpu_wr);\n",
        "K5 cs_any_gpu_wr wire",
    )
    s = must_replace(
        s,
        "            cs_is_wr           <= 8'd0;\n",
        "            cs_is_wr           <= 8'd0;\n"
        "            cs_is_gpu_wr       <= 8'd0;\n",
        "K5 cs_is_gpu_wr reset",
    )
    s = must_replace(
        s,
        "    wire fe_gpu_wr_codec_ok = !(fe2_is_gpu512 && fe2_wr) ||\n"
        "                              (cs_has_free && !codec_cmd_valid && (hbm_wr_owner == 2'd0));\n",
        "    wire fe_gpu_wr_codec_ok = !(fe2_is_gpu512 && fe2_wr) ||\n"
        "                              (cs_has_free && !codec_cmd_valid && !cs_any_gpu_wr && (hbm_wr_owner == 2'd0));\n",
        "K5 fe_gpu_wr_codec_ok",
    )
    s = must_replace(
        s,
        "                        cs_is_wr[cs_free_idx]   <= 1'b0;\n"
        "                        cs_ge14[cs_free_idx]    <= 1'b0;\n"
        "                        cs_kind[cs_free_idx]    <= 3'd2;\n",
        "                        cs_is_wr[cs_free_idx]     <= 1'b0;\n"
        "                        cs_is_gpu_wr[cs_free_idx] <= 1'b1;\n"
        "                        cs_ge14[cs_free_idx]      <= 1'b0;\n"
        "                        cs_kind[cs_free_idx]      <= 3'd2;\n",
        "K5 set cs_is_gpu_wr on GPU wr",
    )
    s = must_replace(
        s,
        "                                cs_is_wr[cs_free_idx]            <= hbm_pick_wr_q;\n"
        "                                cs_ge14[cs_free_idx]             <= 1'b0;\n",
        "                                cs_is_wr[cs_free_idx]            <= hbm_pick_wr_q;\n"
        "                                cs_is_gpu_wr[cs_free_idx]        <= 1'b0;\n"
        "                                cs_ge14[cs_free_idx]             <= 1'b0;\n",
        "K5 clr cs_is_gpu_wr on HBM dec",
    )
    s = must_replace(
        s,
        "                    cs_is_wr[cs_free_idx]   <= 1'b0;\n"
        "                    cs_ge14[cs_free_idx]    <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]    <= 3'd3;\n",
        "                    cs_is_wr[cs_free_idx]     <= 1'b0;\n"
        "                    cs_is_gpu_wr[cs_free_idx] <= 1'b0;\n"
        "                    cs_ge14[cs_free_idx]      <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]      <= 3'd3;\n",
        "K5 clr cs_is_gpu_wr on VBQ enc",
    )
    s = must_replace(
        s,
        "                    cs_is_wr[cs_free_idx]   <= 1'b0;\n"
        "                    cs_ge14[cs_free_idx]    <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]    <= 3'd4;\n",
        "                    cs_is_wr[cs_free_idx]     <= 1'b0;\n"
        "                    cs_is_gpu_wr[cs_free_idx] <= 1'b0;\n"
        "                    cs_ge14[cs_free_idx]      <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]      <= 3'd4;\n",
        "K5 clr cs_is_gpu_wr on drain",
    )
    s = must_replace(
        s,
        "                        m_bypass[c_skid_slot];",
        "                        m_bypass[c_skid_slot];",
        "K5 noop check",
    ) if False else s
    s = must_replace(
        s,
        "                        m_bypass[c_eg_mshr]     <= c_skid_byp;\n"
        "                        cs_out_cnt[c_skid_slot] <= 5'd0;\n",
        "                        m_bypass[c_eg_mshr]       <= c_skid_byp;\n"
        "                        cs_is_gpu_wr[c_skid_slot] <= 1'b0;\n"
        "                        cs_out_cnt[c_skid_slot]   <= 5'd0;\n",
        "K5 clr cs_is_gpu_wr on L2 done",
    )

    # CPU-1: vbq_cam_hit & vbq_load_blk
    s = must_replace(
        s,
        "                if ((vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == fe_q_blk))\n"
        "                    vbq_cam_hit = 1'b1;\n",
        "                if ((vbq_kind[vi] != 2'd1) && (vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == fe_q_blk))\n"
        "                    vbq_cam_hit = 1'b1;\n",
        "K5 CPU-1 vbq_cam_hit loop",
    )
    s = must_replace(
        s,
        "        if (vbq_pend_v_q && (vbq_pend_chunk_q == eff_chunk_id) && (vbq_pend_blk_q == fe_q_blk))\n"
        "            vbq_cam_hit = 1'b1;\n",
        "        if (vbq_pend_v_q && (vbq_pend_kind_q != 2'd1) && (vbq_pend_chunk_q == eff_chunk_id) && (vbq_pend_blk_q == fe_q_blk))\n"
        "            vbq_cam_hit = 1'b1;\n",
        "K5 CPU-1 vbq_cam_hit pend",
    )
    s = must_replace(
        s,
        "            vbq_load_chunk    = m_chunk[hbm_mshr_i];\n"
        "            vbq_load_blk      = m_blk[hbm_mshr_i];\n",
        "            vbq_load_chunk    = m_chunk[hbm_mshr_i];\n"
        "            vbq_load_blk      = {hbm_rq_d[139:129], m_blk[hbm_mshr_i][9:0]};\n",
        "K5 CPU-1 vbq_load_blk victim",
    )

    # CPU-2: MTC lazy-decomp coherence (+9 FFs mtc_dat_addr_q)
    s = must_replace(
        s,
        "    reg [1:0]           mtc_dat_mshr_v;\n"
        "    reg [LOG2_MSHR-1:0] mtc_dat_mshr_i;\n",
        "    reg [1:0]           mtc_dat_mshr_v;\n"
        "    reg [LOG2_MSHR-1:0] mtc_dat_mshr_i;\n"
        "    reg [8:0]           mtc_dat_addr_q;\n",
        "K5 CPU-2 mtc_dat_addr_q decl",
    )
    s = must_replace(
        s,
        "            mtc_dat_mshr_v     <= 2'd0;\n"
        "            mtc_dat_mshr_i     <= {LOG2_MSHR{1'b0}};\n",
        "            mtc_dat_mshr_v     <= 2'd0;\n"
        "            mtc_dat_mshr_i     <= {LOG2_MSHR{1'b0}};\n"
        "            mtc_dat_addr_q     <= 9'd0;\n",
        "K5 CPU-2 mtc_dat_addr_q rst",
    )
    s = must_replace(
        s,
        "                if (mtc_data_rdata[17:16] == WAY_COMP) begin\n"
        "                    m_kind[mtc_dat_mshr_i]  <= MK_Q4_COMP_RD;\n"
        "                end else if (mtc_data_rdata[17:16] == WAY_UNCOMP) begin\n",
        "                if (mtc_data_rdata[17:16] == WAY_COMP) begin\n"
        "                    m_kind[mtc_dat_mshr_i]  <= MK_Q4_COMP_RD;\n"
        "                    if (m_mode[mtc_dat_mshr_i] == DC_Q4_UNCOMP) begin\n"
        "                        mtc_sram_ce    <= 1'b1;\n"
        "                        mtc_sram_we    <= 1'b0;\n"
        "                        mtc_sram_addr  <= mtc_dat_addr_q;\n"
        "                        mtc_tag_wdata  <= 72'd0;\n"
        "                        mtc_tag_way_we <= (4'b0001 << mtc_dat_addr_q[1:0]);\n"
        "                    end\n"
        "                end else if (mtc_data_rdata[17:16] == WAY_UNCOMP) begin\n",
        "K5 CPU-2 MTC invalidate on DC_Q4_UNCOMP",
    )
    s = must_replace(
        s,
        "                    mtc_sram_addr              <= {mtc_tag_set_q, mtc_hit_w};\n"
        "                    mtc_dat_mshr_v             <= 2'd1;\n",
        "                    mtc_sram_addr              <= {mtc_tag_set_q, mtc_hit_w};\n"
        "                    mtc_dat_addr_q             <= {mtc_tag_set_q, mtc_hit_w};\n"
        "                    mtc_dat_mshr_v             <= 2'd1;\n",
        "K5 CPU-2 latch mtc_dat_addr_q",
    )
    s = must_replace(
        s,
        "                            // Refill 16KB MTC entry cleanly\n"
        "                            mtc_sram_ce    <= 1'b1;\n"
        "                            mtc_sram_we    <= 1'b1;\n"
        "                            mtc_sram_addr  <= {hbm_rq_m_blk[9:3], plru_victim(mtc_plru[hbm_rq_m_blk[9:3]])};\n"
        "                            mtc_data_wdata <= hbm_rq_d;\n"
        "                            mtc_tag_wdata  <= {4{1'b1, 1'b0, 1'b1, hbm_rq_m_ext_tag[3:0], hbm_rq_m_blk[20:10]}};\n"
        "                            mtc_tag_way_we <= (4'b0001 << plru_victim(mtc_plru[hbm_rq_m_blk[9:3]]));\n",
        "                            // Refill 16KB MTC entry cleanly (skip WAY_COMP under DC_Q4_UNCOMP lazy-decomp!)\n"
        "                            if (!((hbm_rq_d[17:16] == WAY_COMP) && (hbm_rq_m_mode == DC_Q4_UNCOMP))) begin\n"
        "                                mtc_sram_ce    <= 1'b1;\n"
        "                                mtc_sram_we    <= 1'b1;\n"
        "                                mtc_sram_addr  <= {hbm_rq_m_blk[9:3], plru_victim(mtc_plru[hbm_rq_m_blk[9:3]])};\n"
        "                                mtc_data_wdata <= hbm_rq_d;\n"
        "                                mtc_tag_wdata  <= {4{1'b1, 1'b0, 1'b1, hbm_rq_m_ext_tag[3:0], hbm_rq_m_blk[20:10]}};\n"
        "                                mtc_tag_way_we <= (4'b0001 << plru_victim(mtc_plru[hbm_rq_m_blk[9:3]]));\n"
        "                            end\n",
        "K5 CPU-2 skip MTC refill on WAY_COMP+DC_Q4_UNCOMP",
    )

    # CPU-3: M/D/8 codec queueing 4th-Wall scaling (<<7)
    s = must_replace(
        s,
        "                    rf_cod1_q    <= {5'd0, ldr_cod_cyc, 5'd0};\n",
        "                    rf_cod1_q    <= {3'd0, ldr_cod_cyc, 7'd0};\n",
        "K5 CPU-3 rf_cod1_q <<7",
    )

    # ------------------------------------------------------------------
    # Stage-K6: BUG-R3-GPU-02 (%42 codec_in_* shared-bus mutual exclusion!)
    # Block D (wcol_kind==3, GPU 512B write streaming 16 beats) and Block J
    # (hbm_rq_consume forwarding compressed beats into codec_in_*) share the
    # single codec_in_valid/data/stream_id bus. Gate hbm_rq_consume on
    # !(wcol_active && (wcol_kind == 2'd3)) while cs_v != 0 (0 FFs, 2 gates!).
    # ------------------------------------------------------------------
    s = must_replace(
        s,
        "                          ((cs_v == 8'd0) || (!codec_in_valid || codec_in_ready));\n",
        "                          ((cs_v == 8'd0) || (!(wcol_active && (wcol_kind == 2'd3)) && (!codec_in_valid || codec_in_ready)));\n",
        "K6 BUG-R3-GPU-02 codec_in bus mutex",
    )

    return s
