#!/usr/bin/env python3
"""Generate pc_hbm3e_ctrl_rev3.v cleanly from locked Rev-2 RTL (e8afff89).

Stage A (Functional + Roofline/GPU Pipeline Cuts):
  1. Module rename: pc_hbm3e_ctrl_rev3 + dramcache_rev3_icg (3x ICGx2_ASAP7_75t_SL, 0 DFFASRHQN).
  2. ZERO AVFS ports/logic (REV3_SIGNOFF_SPEC.json global_invariants.avfs_enabled=false).
  3. Exact Rev-3 port additions matching rev3_stage1_top.v:
       + codec_out_slot[2:0]
       + cfg_quorum_ovr, cfg_quorum_mode[1:0], cfg_is_leader_pc, stat_local_vote[1:0]
     (N_VBQ=4 UNCHANGED, stat_vbq_occ stays [2:0]!)
  4. Item 2: N_VBQ=4 + 1-slot dirty-DBC reserve (vbq_lazy_room = vbq_occ_c < 3'd3).
  5. Item 3: N_CSLOT=8 multi-in-flight tagged pipelined codec dispatcher + 2-way parallel
     VBQ lazy-comp encode (HBM IDs 40..47, BeatBuf halves {3'b011, eb, cnt[3:0]}) +
     all 3 verified concurrency guards (cs_any_wr_dec, per-slot Beat-14 coalesce, 8-slot rp_v[7:0]).
     All vbq_enc_* declared BEFORE first reference for clean iverilog 13.0 -g2012 elaboration!
  6. Item 4: 3-mode CPU predictor (DC_Q4_UNCOMP=2'b10 drain-free, live 12b cycle-age,
     adaptive miss-resolved window, 81.25% 1w_64B thrash escape, 4-pin Global Quorum)
     + %39 34-FF / 0-mult 4th Wall (cs_is_ldr1[7:0], vbq_is_ldr1[3:0], ldr_cod_cyc[21:0],
       rf_cod1_q = {5'd0, ldr_cod_cyc, 5'd0}).
  7. Pipeline Cut A (p_gpu_win -> 3-stage gpu_eval_st[1:0], <=14 lvls) &
     Pipeline Cut B (rf_stage[2:0] -> 7-stage split 11x10 / 16x9 half-multiplier pipeline, <=16 lvls).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path("/home/matt/compression")
SRC_RTL = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/pc_hbm3e_ctrl_rev2.v"
OUT_RTL = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/pc_hbm3e_ctrl_rev3.v"


def must_replace(text: str, old: str, new: str, label: str, count: int = 1) -> str:
    n = text.count(old)
    assert n == count, f"[PATCH FAIL] {label}: expected {count} occurrences, found {n}"
    return text.replace(old, new, count)


def build_rev3_rtl() -> str:
    s = SRC_RTL.read_text()
    src_sha = hashlib.sha256(s.encode()).hexdigest()
    assert src_sha.startswith("e8afff89"), f"Unexpected Rev-2 base sha256: {src_sha}"

    # 1. Module & ICG wrapper rename
    s = must_replace(s, "module dramcache_rev2_icg (", "module dramcache_rev3_icg (", "icg mod")
    s = must_replace(s, "dramcache_rev2_icg u_icg_mshr", "dramcache_rev3_icg u_icg_mshr", "icg inst mshr")
    s = must_replace(s, "dramcache_rev2_icg u_icg_vbq", "dramcache_rev3_icg u_icg_vbq", "icg inst vbq")
    s = must_replace(s, "dramcache_rev2_icg u_icg_q4", "dramcache_rev3_icg u_icg_q4", "icg inst q4")
    s = must_replace(s, "module pc_hbm3e_ctrl_rev2 #(", "module pc_hbm3e_ctrl_rev3 #(", "top mod")

    # 2. Remove AVFS ports & logic (REV3_SIGNOFF_SPEC: avfs_enabled=false, mandatory_zero_avfs_everywhere=true)
    #    and add 4-pin Global Stack Quorum ports right after host_inflight_rd_cnt!
    s = must_replace(
        s,
        "    input  wire [5:0]           host_inflight_rd_cnt,\n"
        "\n"
        "    // K=16 zsmalloc 4B Back-Pointer 2-to-1 Background Compaction\n",
        "    input  wire [5:0]           host_inflight_rd_cnt,\n"
        "\n"
        "    // Rev-3 4-Pin Hardware Global Stack Quorum Interface\n"
        "    input  wire                 cfg_quorum_ovr,\n"
        "    input  wire [1:0]           cfg_quorum_mode,\n"
        "    input  wire                 cfg_is_leader_pc,\n"
        "    output wire [1:0]           stat_local_vote,\n"
        "\n"
        "    // K=16 zsmalloc 4B Back-Pointer 2-to-1 Background Compaction\n",
        "add 4-pin quorum ports",
    )
    s = must_replace(
        s,
        "    // AVFS Canary Replica (EAST)\n"
        "    input  wire [7:0]           avfs_canary_code,\n"
        "    output reg  [7:0]           avfs_vdd_trim,\n"
        "    output reg                  avfs_alert,\n\n",
        "",
        "remove avfs ports",
    )
    s = must_replace(
        s,
        "            avfs_vdd_trim  <= 8'h80;\n"
        "            avfs_alert     <= 1'b0;\n",
        "",
        "remove avfs rst",
    )
    s = must_replace(
        s,
        "            // AVFS Canary tracking\n"
        "            if (avfs_canary_code > 8'h88) begin\n"
        "                if (avfs_vdd_trim < 8'hFF) avfs_vdd_trim <= avfs_vdd_trim + 8'd1;\n"
        "                avfs_alert <= (avfs_canary_code > 8'hC0);\n"
        "            end else if (avfs_canary_code < 8'h78) begin\n"
        "                if (avfs_vdd_trim > 8'h10) avfs_vdd_trim <= avfs_vdd_trim - 8'd1;\n"
        "                avfs_alert <= 1'b0;\n"
        "            end else begin\n"
        "                avfs_alert <= 1'b0;\n"
        "            end\n\n",
        "",
        "remove avfs logic",
    )

    # 3. Add codec_out_slot[2:0] port
    s = must_replace(
        s,
        "    input  wire [7:0]           codec_out_bursts,\n",
        "    input  wire [7:0]           codec_out_bursts,\n"
        "    input  wire [2:0]           codec_out_slot,\n",
        "codec_out_slot port",
    )

    # 4. Add popcnt8 helper right after prio8_idx (for %39 4th-Wall ldr_cod_cyc!)
    s = must_replace(
        s,
        "            prio8_idx = v2[0] ? {1'b0, i2[1:0]} : (v2[1] ? {1'b1, i2[3:2]} : 3'd0);\n"
        "        end\n"
        "    endfunction\n",
        "            prio8_idx = v2[0] ? {1'b0, i2[1:0]} : (v2[1] ? {1'b1, i2[3:2]} : 3'd0);\n"
        "        end\n"
        "    endfunction\n"
        "\n"
        "    function [3:0] popcnt8;\n"
        "        input [7:0] v;\n"
        "        reg [1:0] p0, p1, p2, p3;\n"
        "        reg [2:0] q0, q1;\n"
        "        begin\n"
        "            p0 = {1'b0, v[0]} + {1'b0, v[1]};\n"
        "            p1 = {1'b0, v[2]} + {1'b0, v[3]};\n"
        "            p2 = {1'b0, v[4]} + {1'b0, v[5]};\n"
        "            p3 = {1'b0, v[6]} + {1'b0, v[7]};\n"
        "            q0 = {1'b0, p0} + {1'b0, p1};\n"
        "            q1 = {1'b0, p2} + {1'b0, p3};\n"
        "            popcnt8 = {1'b0, q0} + {1'b0, q1};\n"
        "        end\n"
        "    endfunction\n",
        "add popcnt8",
    )

    # 5. DC_Q4_UNCOMP=2'b10 + req_is_q4
    s = must_replace(s, "        DC_GPU_512B = 2'b10,\n", "        DC_GPU_512B  = 2'b10,\n        DC_Q4_UNCOMP = 2'b10,\n", "DC_Q4_UNCOMP")
    s = must_replace(
        s,
        "    wire       req_is_q4    = cfg_dramcache_en && !cfg_gpu_flat_mode && (req_eff_mode == DC_Q4_512B);\n",
        "    wire       req_is_q4    = cfg_dramcache_en && !cfg_gpu_flat_mode && ((req_eff_mode == DC_Q4_512B) || (req_eff_mode == DC_Q4_UNCOMP));\n",
        "req_is_q4",
    )

    # 6. Live 12b cycle-age timers (m_issue_cyc[0:31], hum_issue_cyc[0:3], rf_cyc_cnt)
    s = must_replace(
        s,
        "    reg [2:0]        m_sec_b     [0:N_MSHR-1];  // BUG-R2-14b: GPU 32B sector PT count (1..4)\n",
        "    reg [2:0]        m_sec_b     [0:N_MSHR-1];  // BUG-R2-14b: GPU 32B sector PT count (1..4)\n"
        "    reg [11:0]       m_issue_cyc [0:N_MSHR-1];\n"
        "    reg [2:0]        m_cslot     [0:N_MSHR-1];\n"
        "    reg [11:0]       hum_issue_cyc [0:3];\n"
        "    reg [11:0]       rf_cyc_cnt;\n",
        "m_issue_cyc & m_cslot decl",
    )

    # 7. Declare vbq_enc_* + vbq_is_ldr1 BEFORE VBQ always @(*) so iverilog 13.0 -g2012 has 0 forward refs!
    s = must_replace(
        s,
        "    reg [7:0]       vbq_comp_b;\n"
        "    reg             vbq_comp_byp;\n"
        "\n"
        "    reg [2:0] vbq_occ_c;\n"
        "    reg       vbq_has_free;\n"
        "    reg [1:0] vbq_free_idx;\n"
        "    reg       vbq_has_work;\n"
        "    reg [1:0] vbq_work_idx;\n"
        "    reg       vbq_cam_hit;\n"
        "    integer vi;\n"
        "    always @(*) begin\n"
        "        vbq_occ_c    = 3'd0;\n"
        "        vbq_has_free = 1'b0; vbq_free_idx = 2'd0;\n"
        "        vbq_has_work = 1'b0; vbq_work_idx = 2'd0;\n"
        "        vbq_cam_hit  = 1'b0;\n"
        "        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin\n"
        "            if (vbq_valid[vi]) begin\n"
        "                vbq_occ_c    = vbq_occ_c + 3'd1;\n"
        "                vbq_has_work = 1'b1;\n"
        "                vbq_work_idx = vi[1:0];\n"
        "                if ((vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == host_req_blk_addr))\n"
        "                    vbq_cam_hit = 1'b1;\n"
        "            end else begin\n"
        "                vbq_has_free = 1'b1;\n"
        "                vbq_free_idx = vi[1:0];\n"
        "            end\n"
        "        end\n"
        "        // DATA-R2-03: Prioritize dirty-DBC WB (vbq_kind==0) ahead of lazy-comp/incomp!\n"
        "        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin\n"
        "            if (vbq_valid[vi] && (vbq_kind[vi] == 2'd0)) begin\n"
        "                vbq_work_idx = vi[1:0];\n"
        "            end\n"
        "        end\n"
        "    end\n",
        "    reg [7:0]       vbq_comp_b;\n"
        "    reg             vbq_comp_byp;\n"
        "    // Rev-3 2-way parallel VBQ lazy-compress encode tracker + 4th-wall leader-1 tag\n"
        "    reg [N_VBQ-1:0] vbq_is_ldr1;\n"
        "    reg [1:0]       vbq_enc_v;\n"
        "    reg [1:0]       vbq_enc_done;\n"
        "    reg [1:0]       vbq_enc_vbq [0:1];\n"
        "    reg [7:0]       vbq_enc_cb  [0:1];\n"
        "    reg             vbq_hbm_eb;\n"
        "    wire            vbq_enc_has_free = ~(&vbq_enc_v);\n"
        "    wire            vbq_enc_free_eb  = !vbq_enc_v[0] ? 1'b0 : 1'b1;\n"
        "    wire            vbq_enc_has_done = |vbq_enc_done;\n"
        "    wire            vbq_enc_done_eb  = vbq_enc_done[0] ? 1'b0 : 1'b1;\n"
        "\n"
        "    reg [2:0] vbq_occ_c;\n"
        "    reg       vbq_has_free;\n"
        "    reg [1:0] vbq_free_idx;\n"
        "    reg       vbq_has_work;\n"
        "    reg [1:0] vbq_work_idx;\n"
        "    reg       vbq_has_lazy_work;\n"
        "    reg [1:0] vbq_lazy_idx;\n"
        "    reg       vbq_cam_hit;\n"
        "    integer vi;\n"
        "    always @(*) begin\n"
        "        vbq_occ_c         = 3'd0;\n"
        "        vbq_has_free      = 1'b0; vbq_free_idx = 2'd0;\n"
        "        vbq_has_work      = 1'b0; vbq_work_idx = 2'd0;\n"
        "        vbq_has_lazy_work = 1'b0; vbq_lazy_idx = 2'd0;\n"
        "        vbq_cam_hit       = 1'b0;\n"
        "        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin\n"
        "            if (vbq_valid[vi]) begin\n"
        "                vbq_occ_c = vbq_occ_c + 3'd1;\n"
        "                if (vbq_kind[vi] == 2'd1) begin\n"
        "                    if (!(vbq_enc_v[0] && (vbq_enc_vbq[0] == vi[1:0])) &&\n"
        "                        !(vbq_enc_v[1] && (vbq_enc_vbq[1] == vi[1:0]))) begin\n"
        "                        vbq_has_lazy_work = 1'b1;\n"
        "                        vbq_lazy_idx      = vi[1:0];\n"
        "                    end\n"
        "                end else begin\n"
        "                    vbq_has_work = 1'b1;\n"
        "                    vbq_work_idx = vi[1:0];\n"
        "                end\n"
        "                if ((vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == host_req_blk_addr))\n"
        "                    vbq_cam_hit = 1'b1;\n"
        "            end else begin\n"
        "                vbq_has_free = 1'b1;\n"
        "                vbq_free_idx = vi[1:0];\n"
        "            end\n"
        "        end\n"
        "        // Prioritize dirty-DBC WB (vbq_kind==0) ahead of incomp (vbq_kind==2)!\n"
        "        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin\n"
        "            if (vbq_valid[vi] && (vbq_kind[vi] == 2'd0)) begin\n"
        "                vbq_work_idx = vi[1:0];\n"
        "            end\n"
        "        end\n"
        "    end\n",
        "vbq split + enc decl",
    )

    # 8. Pipelined 7-stage CPU 4-Wall Roofline + 3-stage GPU Evaluator + Global Quorum wires
    s = must_replace(
        s,
        "    reg [5:0]  ldr_cnt         [0:1];\n"
        "    reg [19:0] ldr_lat_sum     [0:1];\n"
        "    reg [19:0] ldr_hbm_bytes   [0:1];\n"
        "    reg [19:0] ldr_bk_rd_bytes [0:1];\n"
        "    reg [19:0] ldr_bk_wr_bytes [0:1];\n"
        "\n"
        "    wire [5:0] eff_rf_win      = (cfg_roofline_win == 6'd0)  ? 6'd48  : cfg_roofline_win;\n"
        "    wire [7:0] eff_hbm_inv     = (cfg_hbm_bw_inv_q8 == 8'd0) ? 8'd26  : cfg_hbm_bw_inv_q8;\n"
        "    wire [9:0] eff_bk_inv      = (cfg_bk_bw_inv_q8 == 10'd0) ? 10'd64 : cfg_bk_bw_inv_q8;\n"
        "    wire [7:0] eff_psel_hyst   = (cfg_psel_hyst == 8'd0)     ? 8'd32  : cfg_psel_hyst;\n",
        "    reg [8:0]  ldr_cnt         [0:1];\n"
        "    reg [21:0] ldr_lat_sum     [0:1];\n"
        "    reg [21:0] ldr_hbm_bytes   [0:1];\n"
        "    reg [21:0] ldr_bk_rd_bytes [0:1];\n"
        "    reg [21:0] ldr_bk_wr_bytes [0:1];\n"
        "    reg [8:0]  ldr_miss_cnt    [0:1];\n"
        "    reg [21:0] ldr_cod_cyc;          // %39 4th-Wall: accumulated Leader-1 codec slot-cycles\n"
        "    reg        rev3_adaptive_en;\n"
        "    reg        rev3_thrash_probe;\n"
        "    reg        rev3_thrash_probe_d1;\n"
        "    reg        rev3_decided;\n"
        "\n"
        "    wire [5:0] eff_rf_win      = (cfg_roofline_win == 6'd0)  ? 6'd48  : cfg_roofline_win;\n"
        "    wire [7:0] eff_hbm_inv     = (cfg_hbm_bw_inv_q8 == 8'd0) ? 8'd26  : cfg_hbm_bw_inv_q8;\n"
        "    wire [9:0] eff_bk_inv      = (cfg_bk_bw_inv_q8 == 10'd0) ? 10'd64 : cfg_bk_bw_inv_q8;\n"
        "    wire [7:0] eff_psel_hyst   = (cfg_psel_hyst == 8'd0)     ? (rev3_adaptive_en ? 8'd8 : 8'd32) : cfg_psel_hyst;\n"
        "    // Dedicated Hardware Global Quorum wiring (0 leader tax when !cfg_is_leader_pc)\n"
        "    assign stat_local_vote     = stat_target_mode;\n"
        "    wire [1:0] eff_target_mode = cfg_quorum_ovr ? cfg_quorum_mode : stat_target_mode;\n"
        "    wire       eff_decided     = cfg_quorum_ovr || !rev3_adaptive_en || rev3_decided;\n",
        "rev3 ldr + quorum wires",
    )

    s = must_replace(
        s,
        "    // Pipelined 3-stage CPU Roofline Evaluator (Stage 1: multiply, Stage 2: 3-way max, Stage 3: PSEL)\n"
        "    reg [1:0]  rf_stage;\n"
        "    reg [29:0] rf_lat0_q, rf_hbm0_q, rf_bk0_q;\n"
        "    reg [29:0] rf_lat1_q, rf_hbm1_q, rf_bk1_q;\n"
        "    reg [29:0] rf_cost0_q, rf_cost1_q;\n"
        "\n"
        "    wire [19:0] bk_max_0 = (ldr_bk_rd_bytes[0] >= ldr_bk_wr_bytes[0]) ? ldr_bk_rd_bytes[0] : ldr_bk_wr_bytes[0];\n"
        "    wire [19:0] bk_max_1 = (ldr_bk_rd_bytes[1] >= ldr_bk_wr_bytes[1]) ? ldr_bk_rd_bytes[1] : ldr_bk_wr_bytes[1];\n"
        "\n"
        "    wire [29:0] max_c0_s2 = (rf_lat0_q >= rf_hbm0_q) ?\n"
        "                            ((rf_lat0_q >= rf_bk0_q) ? rf_lat0_q : rf_bk0_q) :\n"
        "                            ((rf_hbm0_q >= rf_bk0_q) ? rf_hbm0_q : rf_bk0_q);\n"
        "    wire [29:0] max_c1_s2 = (rf_lat1_q >= rf_hbm1_q) ?\n"
        "                            ((rf_lat1_q >= rf_bk1_q) ? rf_lat1_q : rf_bk1_q) :\n"
        "                            ((rf_hbm1_q >= rf_bk1_q) ? rf_hbm1_q : rf_bk1_q);\n"
        "\n"
        "    // CSR-programmable deadband (default >>5 = 3.125%) & PSEL hysteresis (default [224, 288])!\n"
        "    wire        rf_q4_wins = (rf_cost0_q > rf_cost1_q);\n"
        "    wire [29:0] rf_diff    = rf_q4_wins ? (rf_cost0_q - rf_cost1_q) : (rf_cost1_q - rf_cost0_q);\n"
        "    wire [29:0] rf_maxc    = rf_q4_wins ? rf_cost0_q : rf_cost1_q;\n"
        "    wire        rf_over_db = (rf_maxc > 30'd0) && (rf_diff > (rf_maxc >> eff_rf_db_shift));\n"
        "    wire [4:0]  rf_step    = (rf_diff >= (rf_maxc >> 1)) ? 5'd16 :\n"
        "                             (rf_diff >= (rf_maxc >> 2)) ? 5'd8  :\n"
        "                             (rf_diff >= (rf_maxc >> 3)) ? 5'd4  :\n"
        "                             (rf_diff >= (rf_maxc >> 4)) ? 5'd2  : 5'd1;\n"
        "\n"
        "    // GPU Idle-Tag 3-Wall Roofline State (Spec Sec 4.2, BUG-R2-06 exact 18b shift-add!)\n"
        "    wire [9:0]  eff_gpu_win    = (cfg_gpu_win == 10'd0)          ? 10'd384 : cfg_gpu_win;\n"
        "    wire [6:0]  eff_gpu_warmup = (cfg_gpu_warmup_fills == 7'd0)  ? 7'd64   : cfg_gpu_warmup_fills;\n"
        "    reg  [6:0]  gpu_warmup_cnt;\n"
        "    reg  [9:0]  gpu_win_cnt;\n"
        "    reg  [9:0]  gpu_wr_win;      // BUG-R2-19: write count in current GPU Idle-Tag window\n"
        "    reg  [17:0] gpu_lat_comp_win;\n"
        "    reg  [17:0] gpu_hbm_comp_win;\n"
        "    reg  [17:0] gpu_codec_win;\n"
        "    reg  [17:0] gpu_pt_cost_win;\n"
        "    reg  [1:0]  gpu_win_streak;\n"
        "    reg  [1:0]  gpu_demote_cnt;\n"
        "    reg  [15:0] gpu_cooldown_cnt;\n",
        "    // Rev-3 Cut B: 7-Stage Split Half-Multiplier CPU 4-Wall Roofline Pipeline (<=16 lvls/stage!)\n"
        "    reg [2:0]  rf_stage;\n"
        "    reg [21:0] rf_lat_s  [0:1];\n"
        "    reg [21:0] rf_hbm_s  [0:1];\n"
        "    reg [21:0] rf_bk_s   [0:1];\n"
        "    reg [8:0]  rf_cnt_s  [0:1];\n"
        "    reg [8:0]  rf_miss_s [0:1];\n"
        "    reg [20:0] rf_lat0_lo, rf_lat0_hi, rf_hbm0_lo, rf_hbm0_hi, rf_bk0_lo, rf_bk0_hi;\n"
        "    reg [20:0] rf_lat1_lo, rf_lat1_hi, rf_hbm1_lo, rf_hbm1_hi, rf_bk1_lo, rf_bk1_hi;\n"
        "    reg [31:0] rf_lat0_q, rf_hbm0_q, rf_bk0_q;\n"
        "    reg [31:0] rf_lat1_q, rf_hbm1_q, rf_bk1_q, rf_cod1_q;\n"
        "    reg [31:0] rf_cost0_q, rf_cost1_q;\n"
        "    reg [24:0] rf_c0_lo_q, rf_c0_hi_q, rf_c1_lo_q, rf_c1_hi_q;\n"
        "    reg [40:0] rf_c0_norm_q, rf_c1_norm_q;\n"
        "    reg        rf_q4_wins_q;\n"
        "    reg [40:0] rf_diff_q, rf_maxc_q;\n"
        "\n"
        "    wire [21:0] bk_max_0 = (ldr_bk_rd_bytes[0] >= ldr_bk_wr_bytes[0]) ? ldr_bk_rd_bytes[0] : ldr_bk_wr_bytes[0];\n"
        "    wire [21:0] bk_max_1 = (ldr_bk_rd_bytes[1] >= ldr_bk_wr_bytes[1]) ? ldr_bk_rd_bytes[1] : ldr_bk_wr_bytes[1];\n"
        "\n"
        "    wire [31:0] max_c0_a  = (rf_lat0_q >= rf_hbm0_q) ? rf_lat0_q : rf_hbm0_q;\n"
        "    wire [31:0] max_c0_s2 = (max_c0_a  >= rf_bk0_q)  ? max_c0_a  : rf_bk0_q;\n"
        "    // 4-Wall balanced max tree for Leader 1: max(rf_lat1, rf_hbm1, rf_bk1, rf_cod1)!\n"
        "    wire [31:0] max_c1_a  = (rf_lat1_q >= rf_hbm1_q) ? rf_lat1_q : rf_hbm1_q;\n"
        "    wire [31:0] max_c1_b  = (rf_bk1_q  >= rf_cod1_q) ? rf_bk1_q  : rf_cod1_q;\n"
        "    wire [31:0] max_c1_s2 = (max_c1_a  >= max_c1_b)  ? max_c1_a  : max_c1_b;\n"
        "\n"
        "    wire        rf_over_db = (rf_maxc_q > 41'd0) && (rf_diff_q > (rf_maxc_q >> eff_rf_db_shift));\n"
        "    wire [4:0]  rf_step    = (rf_diff_q >= (rf_maxc_q >> 2)) ? 5'd16 :\n"
        "                             (rf_diff_q >= (rf_maxc_q >> 3)) ? 5'd8  :\n"
        "                             (rf_diff_q >= (rf_maxc_q >> 4)) ? 5'd4  : 5'd2;\n"
        "\n"
        "    // Rev-3 Cut A: Pipelined 3-Stage GPU Idle-Tag 3-Wall Roofline (<=14 lvls/stage!)\n"
        "    wire [9:0]  eff_gpu_win    = (cfg_gpu_win == 10'd0)          ? 10'd384 : cfg_gpu_win;\n"
        "    wire [6:0]  eff_gpu_warmup = (cfg_gpu_warmup_fills == 7'd0)  ? 7'd64   : cfg_gpu_warmup_fills;\n"
        "    reg  [6:0]  gpu_warmup_cnt;\n"
        "    reg  [9:0]  gpu_win_cnt;\n"
        "    reg  [9:0]  gpu_wr_win;\n"
        "    reg  [17:0] gpu_lat_comp_win;\n"
        "    reg  [17:0] gpu_hbm_comp_win;\n"
        "    reg  [17:0] gpu_codec_win;\n"
        "    reg  [17:0] gpu_pt_cost_win;\n"
        "    reg  [1:0]  gpu_eval_st;\n"
        "    reg  [9:0]  gpu_wr_s1;\n"
        "    reg  [17:0] gpu_lat_s1, gpu_hbm_s1, gpu_cod_s1, gpu_pt_s1;\n"
        "    reg  [17:0] gpu_hbm125_s2, gpu_pt_thr_s2, gpu_lat_s2, gpu_cod_s2, gpu_pt_s2;\n"
        "    reg  [9:0]  gpu_wr_s2;\n"
        "    reg  [1:0]  gpu_win_streak;\n"
        "    reg  [1:0]  gpu_demote_cnt;\n"
        "    reg  [15:0] gpu_cooldown_cnt;\n",
        "pipelined rf + gpu eval decl",
    )

    # 9. Drain candidate vector supports Global Quorum + 0% leader tax when !cfg_is_leader_pc
    s = must_replace(
        s,
        "    wire [15:0] drain_cand_vec;\n"
        "    genvar gdi;\n"
        "    generate\n"
        "        for (gdi = 0; gdi < 16; gdi = gdi + 1) begin : g_drain\n"
        "            assign drain_cand_vec[gdi] = !chunk_pin_mask[gdi+2] &&\n"
        "                                         ((chunk_mode[gdi+2] == DC_1W_64B) || (chunk_mode[gdi+2] == DC_Q4_512B)) &&\n"
        "                                         (chunk_mode[gdi+2] != stat_target_mode);\n"
        "        end\n"
        "    endgenerate\n"
        "    wire       drain_cand_found = |drain_cand_vec;\n"
        "    wire [4:0] drain_cand_ch    = drain_cand_found ? ({1'b0, prio16_idx(drain_cand_vec)} + 5'd2) : 5'd2;\n",
        "    wire [15:0] drain_cand_vec;\n"
        "    wire        drain_cand_ch0 = !cfg_is_leader_pc && cfg_quorum_ovr && eff_decided &&\n"
        "                                 ((chunk_mode[0] == DC_1W_64B) != (eff_target_mode == DC_1W_64B));\n"
        "    wire        drain_cand_ch1 = !cfg_is_leader_pc && cfg_quorum_ovr && eff_decided &&\n"
        "                                 ((chunk_mode[1] == DC_1W_64B) != (eff_target_mode == DC_1W_64B));\n"
        "    genvar gdi;\n"
        "    generate\n"
        "        for (gdi = 0; gdi < 16; gdi = gdi + 1) begin : g_drain\n"
        "            assign drain_cand_vec[gdi] = !chunk_pin_mask[gdi+2] &&\n"
        "                                         eff_decided &&\n"
        "                                         ((chunk_mode[gdi+2] == DC_1W_64B) != (eff_target_mode == DC_1W_64B));\n"
        "        end\n"
        "    endgenerate\n"
        "    wire       drain_cand_found = drain_cand_ch0 || drain_cand_ch1 || (|drain_cand_vec);\n"
        "    wire [4:0] drain_cand_ch    = drain_cand_ch0 ? 5'd0 :\n"
        "                                  drain_cand_ch1 ? 5'd1 :\n"
        "                                  ((|drain_cand_vec) ? ({1'b0, prio16_idx(drain_cand_vec)} + 5'd2) : 5'd2);\n",
        "drain_cand_vec quorum",
    )

    # 10. c_skid_slot + 8-slot rp_v + N_CSLOT=8 scoreboard + cs_is_ldr1
    s = must_replace(
        s,
        "    reg [7:0]   c_skid_outb;\n",
        "    reg [7:0]   c_skid_outb;\n"
        "    reg [2:0]   c_skid_slot;\n",
        "c_skid_slot decl",
    )
    s = must_replace(
        s,
        "    reg [6:0]   rp_v;\n"
        "    reg [32:0]  rp_pkt [0:6];\n"
        "    reg         rp_has_any;\n"
        "    reg [2:0]   rp_pop_i;\n"
        "    integer     rpi;\n"
        "    always @(*) begin\n"
        "        rp_has_any = 1'b0;\n"
        "        rp_pop_i   = 3'd0;\n"
        "        for (rpi = 6; rpi >= 0; rpi = rpi - 1) begin\n",
        "    reg [7:0]   rp_v;\n"
        "    reg [32:0]  rp_pkt [0:7];\n"
        "    reg         rp_has_any;\n"
        "    reg [2:0]   rp_pop_i;\n"
        "    integer     rpi;\n"
        "    always @(*) begin\n"
        "        rp_has_any = 1'b0;\n"
        "        rp_pop_i   = 3'd0;\n"
        "        for (rpi = 7; rpi >= 0; rpi = rpi - 1) begin\n",
        "rp_v 8 slots decl",
    )
    s = must_replace(
        s,
        "    reg [2:0]           codec_owner;\n"
        "    reg [LOG2_MSHR-1:0] codec_mshr_idx;\n"
        "    reg [1:0]           codec_vbq_idx;\n"
        "    reg [4:0]           codec_in_cnt;\n"
        "    reg [4:0]           codec_in_tot;\n"
        "    reg [4:0]           codec_out_cnt;\n",
        "    reg [2:0]           codec_owner;     // Legacy compat shadow\n"
        "    reg [LOG2_MSHR-1:0] codec_mshr_idx;\n"
        "    reg [1:0]           codec_vbq_idx;\n"
        "    reg [4:0]           codec_in_cnt;\n"
        "    reg [4:0]           codec_in_tot;\n"
        "    reg [4:0]           codec_out_cnt;\n"
        "    // Rev-3 N_CSLOT=8 Tagged Pipelined Codec Scoreboard + %39 4th-Wall cs_is_ldr1\n"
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
        "cslot8 decl",
    )

    # 11. HBM IDs 40..47 + egress arbitration + Item 2 dirty-DBC reserve (vbq_occ_c < 3'd3)
    s = must_replace(
        s,
        "    wire        hbm_id_is_vbq  = (hbm_rdata_id == 6'd36);\n",
        "    wire        hbm_id_is_vbq  = (hbm_rdata_id == 6'd36);\n"
        "    wire        hbm_id_is_vbq_enc = (hbm_rdata_id >= 6'd40) && (hbm_rdata_id <= 6'd47);\n"
        "    wire [2:0]  hbm_vbq_cslot  = hbm_rdata_id[2:0];\n",
        "hbm_id_is_vbq_enc",
    )
    s = must_replace(s, "    wire buf_wr_codec     = c_skid_v && ((codec_owner == 3'd2) || (codec_owner == 3'd3) || (codec_owner == 3'd4));\n",
                        "    wire buf_wr_codec     = c_skid_v && ((c_eg_kind == 3'd2) || (c_eg_kind == 3'd3) || (c_eg_kind == 3'd4));\n", "buf_wr_codec")
    s = must_replace(s, "    wire rdata_busy_l        = c_skid_v && (codec_owner == 3'd1) && (codec_out_cnt[3:1] == m_subline[codec_mshr_idx]);\n",
                        "    wire rdata_busy_l        = c_skid_v && (c_eg_kind == 3'd1) && (c_eg_cnt[3:1] == m_subline[c_eg_mshr]);\n", "rdata_busy_l")
    s = must_replace(s, "                                   (c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0]) ||\n",
                        "                                   (c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]) ||\n", "dbc_port_wr_busy_no_vbq")
    s = must_replace(s, "                              ((codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && (hbm_wr_owner == 2'd0));\n",
                        "                              (cs_has_free && !codec_cmd_valid && (hbm_wr_owner == 2'd0));\n", "fe_gpu_wr_codec_ok")
    s = must_replace(s, "                             ((codec_owner == 3'd0) || (!codec_in_valid || codec_in_ready));\n",
                        "                             ((cs_v == 8'd0) || (!codec_in_valid || codec_in_ready));\n", "hbm_rdata_ready")
    s = must_replace(s, "                             ((dbc_ov_st == 3'd6) || (c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0]));\n",
                        "                             ((dbc_ov_st == 3'd6) || (c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]));\n", "bk_prom_odd_clash")
    s = must_replace(s, "    wire l1_ov_req         = c_skid_v && (codec_owner == 3'd1) && ((codec_out_cnt == 5'd15) || c_skid_done) &&\n                             m_wr[codec_mshr_idx];\n",
                        "    wire l1_ov_req         = c_skid_v && (c_eg_kind == 3'd1) && ((c_eg_cnt == 5'd15) || c_skid_done) &&\n                             m_wr[c_eg_mshr];\n", "l1_ov_req")
    s = must_replace(
        s,
        "                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) &&\n"
        "                   ((codec_owner != 3'd1) || (codec_mshr_idx != gwfd[LOG2_MSHR-1:0]) || (codec_out_cnt < 5'd14))))));\n",
        "                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) &&\n"
        "                   (cs_out_cnt[m_cslot[gwfd]] < 5'd14)))));\n",
        "mshr_cam_wfd_vec cslot8",
    )
    # Item 2: Reserve 1 of 4 VBQ slots exclusively for dirty-DBC writebacks (vbq_occ_c < 3'd3)!
    s = must_replace(
        s,
        "    wire vbq_do_sethdr = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&\n"
        "                         m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                         hbm_rdata[31] && vbq_has_free;\n",
        "    wire vbq_lazy_room = (vbq_occ_c < 3'd3);\n"
        "    wire vbq_do_sethdr = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&\n"
        "                         m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&\n"
        "                         hbm_rdata[31] && (hbm_rdata[168] ? vbq_has_free : vbq_lazy_room);\n",
        "vbq_lazy_room wire",
    )
    s = must_replace(s, "    wire codec_idle_sel = (codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v;\n",
                        "    wire codec_idle_sel = cs_has_free && !codec_cmd_valid;\n", "codec_idle_sel")
    s = must_replace(s, "    wire ov_free_sel    = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v;\n",
                        "    wire ov_free_sel    = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v && !cs_any_wr_dec;\n", "ov_free_sel")

    # 12. rf_acc_miss_q + ICG wake updates (rp_v[7:0], rf_stage[2:0], gpu_eval_st, cs_v) + vbq_load_is_ldr1
    s = must_replace(s, "    reg [7:0]  rf_acc_bkw_q;\n", "    reg [7:0]  rf_acc_bkw_q;\n    reg        rf_acc_miss_q;\n", "rf_acc_miss_q")
    s = must_replace(s, "    reg [1:0]  vbq_load_kind;\n", "    reg [1:0]  vbq_load_kind;\n    reg        vbq_load_is_ldr1;\n", "vbq_load_is_ldr1 decl")
    s = must_replace(
        s,
        "                             codec_out_valid || (coal_valid != 4'd0) || (rp_v != 7'd0) ||\n"
        "                             (hbm_wr_owner != 2'd0) || (bk_wr_owner != 2'd0);\n"
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || drain_active ||\n"
        "                             drain_cand_found || compact_2to1_req || (zc_st != 3'd0) || (vbq_state != 4'd0);\n"
        "            // BUG-R2-13 fix: keep clk_q4 awake during HUM hits, wcol writes, and DBC hits so rf_acc_en_q never drops!\n"
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 2'd0) ||\n"
        "                             z512_alloc_req || z512_free_push_req ||\n"
        "                             (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || host_req_valid ||\n"
        "                             (hum_valid != 4'd0) || wcol_active || (dbc_rd_pend != 2'd0);\n",
        "                             codec_out_valid || (coal_valid != 4'd0) || (rp_v != 8'd0) || (cs_v != 8'd0) ||\n"
        "                             (hbm_wr_owner != 2'd0) || (bk_wr_owner != 2'd0);\n"
        "            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || drain_active ||\n"
        "                             drain_cand_found || compact_2to1_req || (zc_st != 3'd0) || (vbq_state != 4'd0) || (vbq_enc_v != 2'd0);\n"
        "            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 3'd0) || (gpu_eval_st != 2'd0) ||\n"
        "                             (cs_v != 8'd0) || z512_alloc_req || z512_free_push_req ||\n"
        "                             (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || host_req_valid ||\n"
        "                             (hum_valid != 4'd0) || wcol_active || (dbc_rd_pend != 2'd0);\n",
        "icg wake rev3",
    )
    s = must_replace(
        s,
        "        vbq_load_idx      = vbq_free_idx;\n"
        "        vbq_load_kind     = 2'd0;\n",
        "        vbq_load_idx      = vbq_free_idx;\n"
        "        vbq_load_kind     = 2'd0;\n"
        "        vbq_load_is_ldr1  = 1'b0;\n",
        "vbq_load_is_ldr1 def",
    )
    s = must_replace(
        s,
        "            vbq_load_kind     = hbm_rdata[168] ? 2'd2 : 2'd1;\n",
        "            vbq_load_kind     = (hbm_rdata[168] || (m_mode[hbm_mshr_i] == DC_Q4_UNCOMP)) ? 2'd2 : 2'd1;\n"
        "            vbq_load_is_ldr1  = (m_chunk[hbm_mshr_i] == 5'd1) && !hbm_rdata[168] && (m_mode[hbm_mshr_i] == DC_Q4_512B);\n",
        "vbq_load_kind + is_ldr1",
    )
    s = must_replace(
        s,
        "                m_sec_b[k]     <= 3'd4;\n",
        "                m_sec_b[k]     <= 3'd4;\n"
        "                m_issue_cyc[k] <= 12'd0;\n",
        "m_issue_cyc rst",
    )
    s = must_replace(
        s,
        "            m_sec_b[mshr_load_idx]     <= mshr_load_sec_b;\n",
        "            m_sec_b[mshr_load_idx]     <= mshr_load_sec_b;\n"
        "            m_issue_cyc[mshr_load_idx] <= rf_cyc_cnt;\n",
        "m_issue_cyc ld",
    )
    s = must_replace(
        s,
        "                vbq_hbm_addr[k] <= 25'd0;\n"
        "            end\n",
        "                vbq_hbm_addr[k] <= 25'd0;\n"
        "                vbq_is_ldr1[k]  <= 1'b0;\n"
        "            end\n",
        "vbq_is_ldr1 rst",
    )
    s = must_replace(
        s,
        "            vbq_hbm_addr[vbq_load_idx] <= vbq_load_hbm_addr;\n",
        "            vbq_hbm_addr[vbq_load_idx] <= vbq_load_hbm_addr;\n"
        "            vbq_is_ldr1[vbq_load_idx]  <= vbq_load_is_ldr1;\n",
        "vbq_is_ldr1 ld",
    )

    # 13. Chunk table update: Global Quorum + drain-free Q4_512B <-> Q4_UNCOMP + 0% leader tax when !cfg_is_leader_pc
    s = must_replace(
        s,
        "            chunk_mode[0]  <= DC_1W_64B;\n"
        "            chunk_mode[1]  <= DC_Q4_512B;\n"
        "            for (k = 2; k < 18; k = k + 1) chunk_mode[k] <= DC_Q4_512B;\n",
        "            chunk_mode[0]        <= DC_1W_64B;\n"
        "            chunk_mode[1]        <= DC_Q4_512B;\n"
        "            for (k = 2; k < 18; k = k + 1) chunk_mode[k] <= DC_Q4_512B;\n"
        "            rf_cyc_cnt           <= 12'd0;\n"
        "            rev3_adaptive_en     <= 1'b0;\n"
        "            rev3_thrash_probe_d1 <= 1'b0;\n",
        "chunk_mode rst",
    )
    s = must_replace(
        s,
        "            if (csr_chunk_we && (csr_chunk_id < 5'd18)) begin\n"
        "                chunk_mode[csr_chunk_id]     <= csr_chunk_mode;\n"
        "                chunk_pin_mask[csr_chunk_id] <= csr_chunk_pin;\n"
        "            end\n"
        "\n"
        "            // Flip follower chunk mode when staggered dirty-drain completes\n"
        "            if (drain_active && (drain_st == 4'd5)) begin\n"
        "                chunk_mode[drain_chunk_id] <= stat_target_mode;\n"
        "            end\n",
        "            rf_cyc_cnt <= rf_cyc_cnt + 12'd1;\n"
        "            rev3_thrash_probe_d1 <= rev3_thrash_probe;\n"
        "            if (csr_chunk_we && (csr_chunk_id < 5'd18)) begin\n"
        "                chunk_mode[csr_chunk_id]     <= csr_chunk_mode;\n"
        "                chunk_pin_mask[csr_chunk_id] <= csr_chunk_pin;\n"
        "                if ((csr_chunk_id == 5'd0) && (csr_chunk_mode == DC_Q4_UNCOMP) && csr_chunk_pin)\n"
        "                    rev3_adaptive_en <= 1'b1;\n"
        "                else if ((csr_chunk_id == 5'd0) && (csr_chunk_mode != DC_Q4_UNCOMP))\n"
        "                    rev3_adaptive_en <= 1'b0;\n"
        "            end else if (rev3_adaptive_en && cfg_is_leader_pc && (rev3_thrash_probe != rev3_thrash_probe_d1)) begin\n"
        "                if (rev3_thrash_probe) begin\n"
        "                    chunk_mode[0] <= DC_1W_64B;\n"
        "                    chunk_mode[1] <= DC_Q4_UNCOMP;\n"
        "                end else begin\n"
        "                    chunk_mode[0] <= DC_Q4_UNCOMP;\n"
        "                    chunk_mode[1] <= DC_Q4_512B;\n"
        "                end\n"
        "            end\n"
        "            // Drain-free Q4_512B <-> Q4_UNCOMP flip on followers (and ch0/ch1 on non-leader quorum PCs!)\n"
        "            if ((rev3_adaptive_en || cfg_quorum_ovr) && eff_decided &&\n"
        "                ((eff_target_mode == DC_Q4_512B) || (eff_target_mode == DC_Q4_UNCOMP))) begin\n"
        "                if (!cfg_is_leader_pc && cfg_quorum_ovr) begin\n"
        "                    for (k = 0; k < 2; k = k + 1) begin\n"
        "                        if (((chunk_mode[k] == DC_Q4_512B) || (chunk_mode[k] == DC_Q4_UNCOMP)) &&\n"
        "                            (chunk_mode[k] != eff_target_mode)) begin\n"
        "                            chunk_mode[k] <= eff_target_mode;\n"
        "                        end\n"
        "                    end\n"
        "                end\n"
        "                for (k = 2; k < 18; k = k + 1) begin\n"
        "                    if (!chunk_pin_mask[k] &&\n"
        "                        ((chunk_mode[k] == DC_Q4_512B) || (chunk_mode[k] == DC_Q4_UNCOMP)) &&\n"
        "                        (chunk_mode[k] != eff_target_mode)) begin\n"
        "                        chunk_mode[k] <= eff_target_mode;\n"
        "                    end\n"
        "                end\n"
        "            end\n"
        "            // Flip follower chunk mode when staggered dirty-drain completes (1W_64B <-> Q4)\n"
        "            if (drain_active && (drain_st == 4'd5)) begin\n"
        "                chunk_mode[drain_chunk_id] <= eff_target_mode;\n"
        "            end\n",
        "chunk_mode quorum + drain-free",
    )

    # 14. Block 16 (clk_q4): Cut B (7-stage split-mult CPU 4-Wall Roofline) + Cut A (3-stage GPU 3-Wall Evaluator)
    s = must_replace(
        s,
        "            rf_stage         <= 2'd0;\n"
        "            rf_lat0_q        <= 30'd0; rf_hbm0_q <= 30'd0; rf_bk0_q <= 30'd0;\n"
        "            rf_lat1_q        <= 30'd0; rf_hbm1_q <= 30'd0; rf_bk1_q <= 30'd0;\n"
        "            rf_cost0_q       <= 30'd0; rf_cost1_q <= 30'd0;\n"
        "            for (k = 0; k < 2; k = k + 1) begin\n"
        "                ldr_cnt[k]         <= 6'd0;\n"
        "                ldr_lat_sum[k]     <= 20'd0;\n"
        "                ldr_hbm_bytes[k]   <= 20'd0;\n"
        "                ldr_bk_rd_bytes[k] <= 20'd0;\n"
        "                ldr_bk_wr_bytes[k] <= 20'd0;\n"
        "            end\n"
        "\n"
        "            // GPU Idle-Tag 3-Wall Roofline Reset (BUG-R2-06: PT default, or active if GPU reset w/ default_mode!=0!)\n"
        "            stat_gpu_active_pt <= (!cfg_gpu_flat_mode) || (csr_chunk_mode == 2'd0);\n"
        "            stat_gpu_promotes  <= 8'd0;\n"
        "            stat_gpu_demotes   <= 8'd0;\n"
        "            gpu_warmup_cnt     <= 7'd0;\n"
        "            gpu_win_cnt        <= 10'd0;\n"
        "            gpu_wr_win         <= 10'd0;\n"
        "            gpu_lat_comp_win   <= 18'd0;\n"
        "            gpu_hbm_comp_win   <= 18'd0;\n"
        "            gpu_codec_win      <= 18'd0;\n"
        "            gpu_pt_cost_win    <= 18'd0;\n"
        "            gpu_win_streak     <= 2'd0;\n"
        "            gpu_demote_cnt     <= 2'd0;\n"
        "            gpu_cooldown_cnt   <= 16'd0;\n",
        "            rf_stage         <= 3'd0;\n"
        "            rf_lat0_lo <= 21'd0; rf_lat0_hi <= 21'd0; rf_hbm0_lo <= 21'd0; rf_hbm0_hi <= 21'd0;\n"
        "            rf_bk0_lo  <= 21'd0; rf_bk0_hi  <= 21'd0; rf_lat1_lo <= 21'd0; rf_lat1_hi <= 21'd0;\n"
        "            rf_hbm1_lo <= 21'd0; rf_hbm1_hi <= 21'd0; rf_bk1_lo  <= 21'd0; rf_bk1_hi  <= 21'd0;\n"
        "            rf_lat0_q  <= 32'd0; rf_hbm0_q  <= 32'd0; rf_bk0_q   <= 32'd0;\n"
        "            rf_lat1_q  <= 32'd0; rf_hbm1_q  <= 32'd0; rf_bk1_q   <= 32'd0; rf_cod1_q  <= 32'd0;\n"
        "            rf_cost0_q <= 32'd0; rf_cost1_q <= 32'd0;\n"
        "            rf_c0_lo_q <= 25'd0; rf_c0_hi_q <= 25'd0; rf_c1_lo_q <= 25'd0; rf_c1_hi_q <= 25'd0;\n"
        "            rf_c0_norm_q <= 41'd0; rf_c1_norm_q <= 41'd0;\n"
        "            rf_q4_wins_q <= 1'b0; rf_diff_q <= 41'd0; rf_maxc_q <= 41'd0;\n"
        "            ldr_cod_cyc  <= 22'd0;\n"
        "            rev3_thrash_probe <= 1'b0;\n"
        "            rev3_decided      <= 1'b0;\n"
        "            for (k = 0; k < 2; k = k + 1) begin\n"
        "                ldr_cnt[k]         <= 9'd0;\n"
        "                ldr_lat_sum[k]     <= 22'd0;\n"
        "                ldr_hbm_bytes[k]   <= 22'd0;\n"
        "                ldr_bk_rd_bytes[k] <= 22'd0;\n"
        "                ldr_bk_wr_bytes[k] <= 22'd0;\n"
        "                ldr_miss_cnt[k]    <= 9'd0;\n"
        "                rf_lat_s[k]        <= 22'd0;\n"
        "                rf_hbm_s[k]        <= 22'd0;\n"
        "                rf_bk_s[k]         <= 22'd0;\n"
        "                rf_cnt_s[k]        <= 9'd0;\n"
        "                rf_miss_s[k]       <= 9'd0;\n"
        "            end\n"
        "            stat_gpu_active_pt <= (!cfg_gpu_flat_mode) || (csr_chunk_mode == 2'd0);\n"
        "            stat_gpu_promotes  <= 8'd0;\n"
        "            stat_gpu_demotes   <= 8'd0;\n"
        "            gpu_warmup_cnt     <= 7'd0;\n"
        "            gpu_win_cnt        <= 10'd0;\n"
        "            gpu_wr_win         <= 10'd0;\n"
        "            gpu_lat_comp_win   <= 18'd0;\n"
        "            gpu_hbm_comp_win   <= 18'd0;\n"
        "            gpu_codec_win      <= 18'd0;\n"
        "            gpu_pt_cost_win    <= 18'd0;\n"
        "            gpu_eval_st        <= 2'd0;\n"
        "            gpu_wr_s1 <= 10'd0; gpu_lat_s1 <= 18'd0; gpu_hbm_s1 <= 18'd0; gpu_cod_s1 <= 18'd0; gpu_pt_s1 <= 18'd0;\n"
        "            gpu_wr_s2 <= 10'd0; gpu_hbm125_s2 <= 18'd0; gpu_pt_thr_s2 <= 18'd0; gpu_lat_s2 <= 18'd0; gpu_cod_s2 <= 18'd0; gpu_pt_s2 <= 18'd0;\n"
        "            gpu_win_streak     <= 2'd0;\n"
        "            gpu_demote_cnt     <= 2'd0;\n"
        "            gpu_cooldown_cnt   <= 16'd0;\n",
        "rf + gpu reset",
    )

    s = must_replace(
        s,
        "            // ----- CPU 3-Wall Hardware Roofline Accumulate & 3-Stage Eval -----\n"
        "            if (rf_acc_en_q && !cfg_gpu_flat_mode) begin\n"
        "                ldr_cnt[rf_acc_ch_q]         <= ldr_cnt[rf_acc_ch_q] + 6'd1;\n"
        "                ldr_lat_sum[rf_acc_ch_q]     <= ldr_lat_sum[rf_acc_ch_q]     + {8'd0, rf_acc_lat_q};\n"
        "                ldr_hbm_bytes[rf_acc_ch_q]   <= ldr_hbm_bytes[rf_acc_ch_q]   + {8'd0, rf_acc_hbm_q};\n"
        "                ldr_bk_rd_bytes[rf_acc_ch_q] <= ldr_bk_rd_bytes[rf_acc_ch_q] + {12'd0, rf_acc_bkr_q};\n"
        "                ldr_bk_wr_bytes[rf_acc_ch_q] <= ldr_bk_wr_bytes[rf_acc_ch_q] + {12'd0, rf_acc_bkw_q};\n"
        "            end\n"
        "\n"
        "            if (rf_stage == 2'd0) begin\n"
        "                if (!cfg_gpu_flat_mode && (ldr_cnt[0] >= eff_rf_win) && (ldr_cnt[1] >= eff_rf_win)) begin\n"
        "                    // Stage 1: 3 parallel products (20x8 -> 30b zero-ext, 20x10 -> 30b exact unsaturated CXL3!)\n"
        "                    rf_lat0_q <= {2'd0, ldr_lat_sum[0]   * inv_mlp_q8};\n"
        "                    rf_hbm0_q <= {2'd0, ldr_hbm_bytes[0] * eff_hbm_inv};\n"
        "                    rf_bk0_q  <= bk_max_0                * eff_bk_inv;\n"
        "                    rf_lat1_q <= {2'd0, ldr_lat_sum[1]   * inv_mlp_q8};\n"
        "                    rf_hbm1_q <= {2'd0, ldr_hbm_bytes[1] * eff_hbm_inv};\n"
        "                    rf_bk1_q  <= bk_max_1                * eff_bk_inv;\n"
        "                    rf_stage  <= 2'd1;\n"
        "                end\n"
        "            end else if (rf_stage == 2'd1) begin\n"
        "                // Stage 2: 3-way max (registered!)\n"
        "                rf_cost0_q <= max_c0_s2;\n"
        "                rf_cost1_q <= max_c1_s2;\n"
        "                rf_stage   <= 2'd2;\n"
        "            end else if (rf_stage == 2'd2) begin\n"
        "                // Stage 3: CSR-programmable deadband (default >>5) + hysteresis (default [224,288]) PSEL update!\n"
        "                begin : p_psel_upd\n"
        "                    reg [8:0] nxt_psel;\n"
        "                    nxt_psel = stat_psel_mode;\n"
        "                    if (rf_over_db) begin\n"
        "                        if (rf_q4_wins) begin\n"
        "                            if (stat_psel_mode + {4'd0, rf_step} >= 9'd511) nxt_psel = 9'd511;\n"
        "                            else nxt_psel = stat_psel_mode + {4'd0, rf_step};\n"
        "                        end else begin\n"
        "                            if (stat_psel_mode <= {4'd0, rf_step}) nxt_psel = 9'd0;\n"
        "                            else nxt_psel = stat_psel_mode - {4'd0, rf_step};\n"
        "                        end\n"
        "                    end\n"
        "                    stat_psel_mode <= nxt_psel;\n"
        "                    if (nxt_psel >= psel_hi_thr)      stat_target_mode <= DC_Q4_512B;\n"
        "                    else if (nxt_psel <= psel_lo_thr) stat_target_mode <= DC_1W_64B;\n"
        "                end\n"
        "\n"
        "                // Reset leader windows\n"
        "                ldr_cnt[0] <= 6'd0; ldr_lat_sum[0] <= 20'd0; ldr_hbm_bytes[0] <= 20'd0;\n"
        "                ldr_bk_rd_bytes[0] <= 20'd0; ldr_bk_wr_bytes[0] <= 20'd0;\n"
        "                ldr_cnt[1] <= 6'd0; ldr_lat_sum[1] <= 20'd0; ldr_hbm_bytes[1] <= 20'd0;\n"
        "                ldr_bk_rd_bytes[1] <= 20'd0; ldr_bk_wr_bytes[1] <= 20'd0;\n"
        "                rf_stage   <= 2'd0;\n"
        "            end\n"
        "\n"
        "            // ----- GPU Idle-Tag 3-Wall Hardware Roofline (Spec Sec 4.2) -----\n"
        "            if (cfg_gpu_flat_mode && gpu_acc_en_q) begin\n"
        "                if (gpu_cooldown_cnt > 16'd0) begin\n"
        "                    gpu_cooldown_cnt <= gpu_cooldown_cnt - 16'd1;\n"
        "                end else if (stat_gpu_active_pt && (gpu_warmup_cnt < eff_gpu_warmup)) begin\n"
        "                    // Phase 1: Wait for 64 idle-tag DBC fills before probing!\n"
        "                    if (!gpu_acc_dbc_hit_q)\n"
        "                        gpu_warmup_cnt <= gpu_warmup_cnt + 7'd1;\n"
        "                end else begin\n"
        "                    // Phase 2: Accumulate rolling window (default 384 accesses, BUG-R2-06/14b/18/19 exact shift-add!)\n"
        "                    begin : p_gpu_win\n"
        "                        reg [17:0] n_pt, n_lat, n_hbm, n_cod, n_hbm125, n_comp, n_pt_thr;\n"
        "                        reg [9:0]  n_wr;\n"
        "                        n_wr     = gpu_wr_win       + {9'd0, gpu_acc_wr_q};\n"
        "                        n_pt     = gpu_pt_cost_win  + ({13'd0, gpu_acc_sec_b_q, 2'd0} + {15'd0, gpu_acc_sec_b_q});\n"
        "                        n_lat    = gpu_lat_comp_win + (gpu_acc_dbc_hit_q ? 18'd2 : 18'd12);\n"
        "                        n_hbm    = gpu_hbm_comp_win + (gpu_acc_dbc_hit_q ?\n"
        "                                   (gpu_acc_c2d_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0) :\n"
        "                                   ({13'd0, gpu_acc_comp_b_q} + (gpu_acc_wr_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0)));\n"
        "                        n_cod    = gpu_codec_win    + (gpu_acc_dbc_hit_q ?\n"
        "                                   (gpu_acc_c2d_q ? 18'd64 : 18'd0) :\n"
        "                                   (gpu_acc_wr_q ? 18'd128 : 18'd64));\n"
        "                        n_hbm125 = (n_hbm << 2) + n_hbm;\n"
        "                        n_comp   = (n_lat >= n_hbm125) ? ((n_lat >= n_cod) ? n_lat : n_cod) :\n"
        "                                                         ((n_hbm125 >= n_cod) ? n_hbm125 : n_cod);\n"
        "                        n_pt_thr = n_pt - (n_pt >> 3); // 0.875 * cost_pt\n"
        "\n"
        "                        if (gpu_win_cnt + 10'd1 >= eff_gpu_win) begin\n"
        "                            gpu_win_cnt      <= 10'd0;\n"
        "                            gpu_wr_win       <= 10'd0;\n"
        "                            gpu_lat_comp_win <= 18'd0;\n"
        "                            gpu_hbm_comp_win <= 18'd0;\n"
        "                            gpu_codec_win    <= 18'd0;\n"
        "                            gpu_pt_cost_win  <= 18'd0;\n"
        "\n"
        "                            if (stat_gpu_active_pt) begin\n"
        "                                // BUG-R2-19: Require <6.25% writes ({n_wr,4'd0} < {4'd0,eff_gpu_win}) to promote!\n"
        "                                if ((n_comp < n_pt_thr) && ({n_wr, 4'd0} < {4'd0, eff_gpu_win})) begin\n"
        "                                    if (gpu_win_streak >= 2'd1) begin\n"
        "                                        stat_gpu_active_pt <= 1'b0;\n"
        "                                        stat_gpu_promotes  <= stat_gpu_promotes + 8'd1;\n"
        "                                        gpu_win_streak     <= 2'd0;\n"
        "                                        stat_psel_mode     <= 9'd320;\n"
        "                                        stat_target_mode   <= DC_GPU_512B;\n"
        "                                        // BUG-R2-18: Cold-DBC fill grace period after PT->Comp DBC flush!\n"
        "                                        gpu_cooldown_cnt   <= {9'd0, eff_gpu_warmup};\n"
        "                                    end else begin\n"
        "                                        gpu_win_streak <= gpu_win_streak + 2'd1;\n"
        "                                    end\n"
        "                                end else begin\n"
        "                                    gpu_win_streak <= 2'd0;\n"
        "                                end\n"
        "                            end else begin\n"
        "                                if (n_comp > n_pt) begin\n"
        "                                    stat_gpu_active_pt <= 1'b1;\n"
        "                                    stat_gpu_demotes   <= stat_gpu_demotes + 8'd1;\n"
        "                                    gpu_win_streak     <= 2'd0;\n"
        "                                    stat_psel_mode     <= 9'd192;\n"
        "                                    stat_target_mode   <= DC_RAW_PT;\n"
        "                                    gpu_cooldown_cnt   <= (cfg_gpu_win != 10'd0 && cfg_gpu_win < 10'd64) ?\n"
        "                                                          ({6'd0, cfg_gpu_win} << gpu_demote_cnt) :\n"
        "                                                          (16'd4096 << gpu_demote_cnt);\n"
        "                                    if (gpu_demote_cnt < 2'd3)\n"
        "                                        gpu_demote_cnt <= gpu_demote_cnt + 2'd1;\n"
        "                                end\n"
        "                            end\n"
        "                        end else begin\n"
        "                            gpu_win_cnt      <= gpu_win_cnt + 10'd1;\n"
        "                            gpu_wr_win       <= n_wr;\n"
        "                            gpu_pt_cost_win  <= n_pt;\n"
        "                            gpu_lat_comp_win <= n_lat;\n"
        "                            gpu_hbm_comp_win <= n_hbm;\n"
        "                            gpu_codec_win    <= n_cod;\n"
        "                        end\n"
        "                    end\n"
        "                end\n"
        "            end\n",
        "            // ----- Rev-3 CPU 4-Wall Roofline Accumulate & 7-Stage Split-Mult Eval (Cut B: <=16 lvls!) -----\n"
        "            if (!cfg_gpu_flat_mode && (cs_v != 8'd0) && (ldr_cod_cyc < 22'h3FFF00)) begin\n"
        "                ldr_cod_cyc <= ldr_cod_cyc + {18'd0, popcnt8(cs_v & cs_is_ldr1)};\n"
        "            end\n"
        "            if (rf_acc_en_q && !cfg_gpu_flat_mode) begin\n"
        "                if (ldr_cnt[rf_acc_ch_q] < 9'd500) begin\n"
        "                    ldr_cnt[rf_acc_ch_q]         <= ldr_cnt[rf_acc_ch_q] + 9'd1;\n"
        "                    ldr_lat_sum[rf_acc_ch_q]     <= ldr_lat_sum[rf_acc_ch_q]     + {10'd0, rf_acc_lat_q};\n"
        "                    ldr_hbm_bytes[rf_acc_ch_q]   <= ldr_hbm_bytes[rf_acc_ch_q]   + {10'd0, rf_acc_hbm_q};\n"
        "                    ldr_bk_rd_bytes[rf_acc_ch_q] <= ldr_bk_rd_bytes[rf_acc_ch_q] + {14'd0, rf_acc_bkr_q};\n"
        "                    ldr_bk_wr_bytes[rf_acc_ch_q] <= ldr_bk_wr_bytes[rf_acc_ch_q] + {14'd0, rf_acc_bkw_q};\n"
        "                    ldr_miss_cnt[rf_acc_ch_q]    <= ldr_miss_cnt[rf_acc_ch_q]    + {8'd0, rf_acc_miss_q};\n"
        "                end\n"
        "            end\n"
        "\n"
        "            if (rf_stage == 3'd0) begin\n"
        "                // Adaptive Miss-Resolved Window: >=64/leader AND ((miss0+miss1>=8) || >=256/leader)\n"
        "                if (!cfg_gpu_flat_mode &&\n"
        "                    (rev3_adaptive_en ? ((ldr_cnt[0] >= 9'd64) && (ldr_cnt[1] >= 9'd64) &&\n"
        "                                         (((ldr_miss_cnt[0] + ldr_miss_cnt[1]) >= 9'd8) ||\n"
        "                                          ((ldr_cnt[0] >= 9'd256) && (ldr_cnt[1] >= 9'd256))))\n"
        "                                      : ((ldr_cnt[0] >= {3'd0, eff_rf_win}) && (ldr_cnt[1] >= {3'd0, eff_rf_win})))) begin\n"
        "                    // Stage 0 -> 1: Snapshot accumulators + 4th-Wall rf_cod1_q (exact <<5 = 256/8, 0 mult!) & reset\n"
        "                    rf_lat_s[0]  <= ldr_lat_sum[0];   rf_lat_s[1]  <= ldr_lat_sum[1];\n"
        "                    rf_hbm_s[0]  <= ldr_hbm_bytes[0]; rf_hbm_s[1]  <= ldr_hbm_bytes[1];\n"
        "                    rf_bk_s[0]   <= bk_max_0;         rf_bk_s[1]   <= bk_max_1;\n"
        "                    rf_cnt_s[0]  <= ldr_cnt[0];       rf_cnt_s[1]  <= ldr_cnt[1];\n"
        "                    rf_miss_s[0] <= ldr_miss_cnt[0];  rf_miss_s[1] <= ldr_miss_cnt[1];\n"
        "                    rf_cod1_q    <= {5'd0, ldr_cod_cyc, 5'd0};\n"
        "                    ldr_cnt[0] <= 9'd0; ldr_lat_sum[0] <= 22'd0; ldr_hbm_bytes[0] <= 22'd0;\n"
        "                    ldr_bk_rd_bytes[0] <= 22'd0; ldr_bk_wr_bytes[0] <= 22'd0; ldr_miss_cnt[0] <= 9'd0;\n"
        "                    ldr_cnt[1] <= 9'd0; ldr_lat_sum[1] <= 22'd0; ldr_hbm_bytes[1] <= 22'd0;\n"
        "                    ldr_bk_rd_bytes[1] <= 22'd0; ldr_bk_wr_bytes[1] <= 22'd0; ldr_miss_cnt[1] <= 9'd0;\n"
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
        "            end else if (rf_stage == 3'd2) begin\n"
        "                // Stage 2 -> 3: Recombine half-products (1 adder = <=11 lvls!)\n"
        "                rf_lat0_q <= {rf_lat0_hi, 11'd0} + {11'd0, rf_lat0_lo};\n"
        "                rf_hbm0_q <= {rf_hbm0_hi, 11'd0} + {11'd0, rf_hbm0_lo};\n"
        "                rf_bk0_q  <= {rf_bk0_hi,  11'd0} + {11'd0, rf_bk0_lo};\n"
        "                rf_lat1_q <= {rf_lat1_hi, 11'd0} + {11'd0, rf_lat1_lo};\n"
        "                rf_hbm1_q <= {rf_hbm1_hi, 11'd0} + {11'd0, rf_hbm1_lo};\n"
        "                rf_bk1_q  <= {rf_bk1_hi,  11'd0} + {11'd0, rf_bk1_lo};\n"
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
        "            end\n"
        "\n"
        "            // ----- Rev-3 Cut A: Pipelined 3-Stage GPU Idle-Tag 3-Wall Roofline (<=14 lvls/stage!) -----\n"
        "            if (gpu_eval_st == 2'd1) begin\n"
        "                gpu_hbm125_s2 <= (gpu_hbm_s1 << 2) + gpu_hbm_s1;\n"
        "                gpu_pt_thr_s2 <= gpu_pt_s1 - (gpu_pt_s1 >> 3);\n"
        "                gpu_lat_s2    <= gpu_lat_s1;\n"
        "                gpu_cod_s2    <= gpu_cod_s1;\n"
        "                gpu_pt_s2     <= gpu_pt_s1;\n"
        "                gpu_wr_s2     <= gpu_wr_s1;\n"
        "                gpu_eval_st   <= 2'd2;\n"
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
        "            end\n"
        "            if (cfg_gpu_flat_mode && gpu_acc_en_q) begin\n"
        "                if (gpu_cooldown_cnt > 16'd0) begin\n"
        "                    gpu_cooldown_cnt <= gpu_cooldown_cnt - 16'd1;\n"
        "                end else if (stat_gpu_active_pt && (gpu_warmup_cnt < eff_gpu_warmup)) begin\n"
        "                    if (!gpu_acc_dbc_hit_q)\n"
        "                        gpu_warmup_cnt <= gpu_warmup_cnt + 7'd1;\n"
        "                end else begin\n"
        "                    begin : p_gpu_win\n"
        "                        reg [17:0] n_pt, n_lat, n_hbm, n_cod;\n"
        "                        reg [9:0]  n_wr;\n"
        "                        n_wr  = gpu_wr_win       + {9'd0, gpu_acc_wr_q};\n"
        "                        n_pt  = gpu_pt_cost_win  + ({13'd0, gpu_acc_sec_b_q, 2'd0} + {15'd0, gpu_acc_sec_b_q});\n"
        "                        n_lat = gpu_lat_comp_win + (gpu_acc_dbc_hit_q ? 18'd2 : 18'd12);\n"
        "                        n_hbm = gpu_hbm_comp_win + (gpu_acc_dbc_hit_q ?\n"
        "                                (gpu_acc_c2d_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0) :\n"
        "                                ({13'd0, gpu_acc_comp_b_q} + (gpu_acc_wr_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0)));\n"
        "                        n_cod = gpu_codec_win    + (gpu_acc_dbc_hit_q ?\n"
        "                                (gpu_acc_c2d_q ? 18'd64 : 18'd0) :\n"
        "                                (gpu_acc_wr_q ? 18'd128 : 18'd64));\n"
        "                        if (gpu_win_cnt + 10'd1 >= eff_gpu_win) begin\n"
        "                            gpu_win_cnt      <= 10'd0;\n"
        "                            gpu_wr_win       <= 10'd0;\n"
        "                            gpu_lat_comp_win <= 18'd0;\n"
        "                            gpu_hbm_comp_win <= 18'd0;\n"
        "                            gpu_codec_win    <= 18'd0;\n"
        "                            gpu_pt_cost_win  <= 18'd0;\n"
        "                            gpu_wr_s1        <= n_wr;\n"
        "                            gpu_pt_s1        <= n_pt;\n"
        "                            gpu_lat_s1       <= n_lat;\n"
        "                            gpu_hbm_s1       <= n_hbm;\n"
        "                            gpu_cod_s1       <= n_cod;\n"
        "                            gpu_eval_st      <= 2'd1;\n"
        "                        end else begin\n"
        "                            gpu_win_cnt      <= gpu_win_cnt + 10'd1;\n"
        "                            gpu_wr_win       <= n_wr;\n"
        "                            gpu_pt_cost_win  <= n_pt;\n"
        "                            gpu_lat_comp_win <= n_lat;\n"
        "                            gpu_hbm_comp_win <= n_hbm;\n"
        "                            gpu_codec_win    <= n_cod;\n"
        "                        end\n"
        "                    end\n"
        "                end\n"
        "            end\n",
        "rf 7-stage + gpu 3-stage logic",
    )

    # 15. Main always @(posedge clk): resets, codec_clk_en, N_CSLOT=8 launches & completions, live cycle age!
    s = must_replace(
        s,
        "            rp_v                  <= 7'd0;\n"
        "            for (k = 0; k < 7; k = k + 1) rp_pkt[k] <= 33'd0;\n",
        "            rp_v                  <= 8'd0;\n"
        "            for (k = 0; k < 8; k = k + 1) rp_pkt[k] <= 33'd0;\n",
        "rp_v 8 slots rst",
    )
    s = must_replace(
        s,
        "                hum_chunk[k]    <= 5'd0;\n",
        "                hum_chunk[k]    <= 5'd0;\n"
        "                hum_issue_cyc[k]<= 12'd0;\n",
        "hum_issue rst",
    )
    s = must_replace(
        s,
        "            codec_owner        <= 3'd0;\n"
        "            codec_mshr_idx     <= {LOG2_MSHR{1'b0}};\n"
        "            codec_vbq_idx      <= 2'd0;\n"
        "            codec_in_cnt       <= 5'd0;\n"
        "            codec_in_tot       <= 5'd0;\n"
        "            codec_out_cnt      <= 5'd0;\n",
        "            codec_owner        <= 3'd0;\n"
        "            codec_mshr_idx     <= {LOG2_MSHR{1'b0}};\n"
        "            codec_vbq_idx      <= 2'd0;\n"
        "            codec_in_cnt       <= 5'd0;\n"
        "            codec_in_tot       <= 5'd0;\n"
        "            codec_out_cnt      <= 5'd0;\n"
        "            cs_v               <= 8'd0;\n"
        "            cs_is_ldr1         <= 8'd0;\n"
        "            c_skid_slot        <= 3'd0;\n"
        "            vbq_enc_v          <= 2'd0;\n"
        "            vbq_enc_done       <= 2'd0;\n"
        "            vbq_hbm_eb         <= 1'b0;\n"
        "            for (k = 0; k < 8; k = k + 1) begin\n"
        "                cs_kind[k] <= 3'd0; cs_idx[k] <= 5'd0; cs_out_cnt[k] <= 5'd0;\n"
        "            end\n"
        "            for (k = 0; k < N_MSHR; k = k + 1) m_cslot[k] <= 3'd0;\n"
        "            for (k = 0; k < 2; k = k + 1) begin\n"
        "                vbq_enc_vbq[k] <= 2'd0; vbq_enc_cb[k] <= 8'd6;\n"
        "            end\n",
        "cslot8 reset",
    )
    s = must_replace(s, "            rf_acc_bkw_q       <= 8'd0;\n", "            rf_acc_bkw_q       <= 8'd0;\n            rf_acc_miss_q      <= 1'b0;\n", "rf_acc_miss rst")
    s = must_replace(s, "            rf_acc_en_q       <= 1'b0;\n", "            rf_acc_en_q       <= 1'b0;\n            rf_acc_miss_q     <= 1'b0;\n", "rf_acc_miss clr")
    s = must_replace(
        s,
        "            // Strict 0.000% codec_clk_en when codec is completely idle!\n"
        "            if ((codec_owner == 3'd0) && !codec_cmd_valid && !codec_in_valid && !c_skid_v)\n"
        "                codec_clk_en <= 1'b0;\n",
        "            // Strict 0.000% codec_clk_en when ALL 8 codec slots are idle!\n"
        "            if ((cs_v == 8'd0) && !codec_cmd_valid && !codec_in_valid && !c_skid_v) begin\n"
        "                codec_clk_en    <= 1'b0;\n"
        "                codec_out_ready <= 1'b0;\n"
        "            end else if (cs_v != 8'd0) begin\n"
        "                codec_out_ready <= 1'b1;\n"
        "            end\n",
        "codec_clk_en idle",
    )
    s = must_replace(
        s,
        "                c_skid_outb <= codec_out_bursts;\n",
        "                c_skid_outb <= codec_out_bursts;\n"
        "                c_skid_slot <= codec_out_slot;\n",
        "c_skid_slot latch",
    )
    s = must_replace(
        s,
        "                    hum_chunk[hum_free_idx]    <= eff_chunk_id;\n",
        "                    hum_chunk[hum_free_idx]    <= eff_chunk_id;\n"
        "                    hum_issue_cyc[hum_free_idx]<= rf_cyc_cnt;\n",
        "hum_issue ld",
    )

    # GPU 512B Write codec launch in Block A: allocate cs_free_idx!
    s = must_replace(
        s,
        "                        // Trigger codec encode immediately\n"
        "                        codec_clk_en           <= 1'b1;\n"
        "                        codec_cmd_valid        <= 1'b1;\n"
        "                        codec_cmd_enc          <= 1'b1;\n"
        "                        codec_in_bursts        <= 8'd16;\n"
        "                        codec_owner            <= 3'd2;\n"
        "                        codec_mshr_idx         <= mshr_free_idx;\n"
        "                        codec_out_cnt          <= 5'd0;\n",
        "                        // Trigger codec encode immediately (N_CSLOT=8 tagged)\n"
        "                        codec_clk_en            <= 1'b1;\n"
        "                        codec_cmd_valid         <= 1'b1;\n"
        "                        codec_cmd_enc           <= 1'b1;\n"
        "                        codec_lane_id           <= cs_free_idx;\n"
        "                        codec_in_bursts         <= 8'd16;\n"
        "                        codec_out_ready         <= 1'b1;\n"
        "                        cs_v[cs_free_idx]       <= 1'b1;\n"
        "                        cs_is_ldr1[cs_free_idx] <= 1'b0;\n"
        "                        cs_kind[cs_free_idx]    <= 3'd2;\n"
        "                        cs_idx[cs_free_idx]     <= mshr_free_idx;\n"
        "                        cs_out_cnt[cs_free_idx] <= 5'd0;\n"
        "                        m_cslot[mshr_free_idx]  <= cs_free_idx;\n",
        "GPU wr cslot8 launch",
    )
    # GPU 512B wcol_kind==2'd3 tagged ingest!
    s = must_replace(
        s,
        "                    // GPU / Legacy 512B Write -> Registered codec_in_data!\n"
        "                    codec_in_valid <= 1'b1;\n"
        "                    codec_in_data  <= host_wdata;\n",
        "                    // GPU / Legacy 512B Write -> Tagged codec_in_data!\n"
        "                    codec_in_valid  <= 1'b1;\n"
        "                    codec_in_data   <= host_wdata;\n"
        "                    codec_stream_id <= {1'b0, m_cslot[wcol_mshr_idx]};\n",
        "GPU wr tagged ingest",
    )

    # Engine F: MBPF miss -> MS_SETHDR_CMD for both DC_Q4_512B and DC_Q4_UNCOMP
    s = must_replace(
        s,
        "                end else if (!m_page_res[mbpf_rd_mshr] && (m_mode[mbpf_rd_mshr] == DC_Q4_512B)) begin\n",
        "                end else if (!m_page_res[mbpf_rd_mshr] && ((m_mode[mbpf_rd_mshr] == DC_Q4_512B) || (m_mode[mbpf_rd_mshr] == DC_Q4_UNCOMP))) begin\n",
        "MS_SETHDR_CMD mode 2",
    )

    # Block H: FG WAY_COMP launch + BG VBQ 2-way parallel encode + Drain decode
    s = must_replace(
        s,
        "                        end else if ((codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && !fe_taking_codec &&\n"
        "                                     (!m_wr[sel_hbm_all_i] || !dbc_ov_pend_v)) begin\n",
        "                        end else if (cs_has_free && !codec_cmd_valid && !fe_taking_codec &&\n"
        "                                     (!m_wr[sel_hbm_all_i] || (!dbc_ov_pend_v && !cs_any_wr_dec))) begin\n",
        "FG WAY_COMP launch cond",
    )
    s = must_replace(
        s,
        "                                // Arm Codec Decode (Priority 1)\n"
        "                                codec_clk_en               <= 1'b1;\n"
        "                                codec_cmd_valid            <= 1'b1;\n"
        "                                codec_cmd_enc              <= 1'b0;\n"
        "                                codec_in_bursts            <= {3'd0, m_sub_b[sel_hbm_all_i]};\n"
        "                                codec_out_ready            <= 1'b1;\n"
        "                                codec_owner                <= 3'd1;\n"
        "                                codec_mshr_idx             <= sel_hbm_all_i;\n"
        "                                codec_in_cnt               <= 5'd0;\n"
        "                                codec_in_tot               <= m_sub_b[sel_hbm_all_i];\n"
        "                                codec_out_cnt              <= 5'd0;\n"
        "                                codec_cwf_sent_q           <= 1'b0;\n"
        "                                m_state[sel_hbm_all_i]     <= MS_COMP_DEC_WAIT;\n",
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
        "                                m_state[sel_hbm_all_i]     <= MS_COMP_DEC_WAIT;\n",
        "FG WAY_COMP launch body",
    )
    s = must_replace(
        s,
        "                end else if ((vbq_state == 4'd7) && !hbm_wr_chan_busy) begin\n"
        "                    // Background VBQ Lazy-Compress HBM write CMD\n"
        "                    hbm_cmd_valid  <= 1'b1;\n"
        "                    hbm_cmd_wr     <= 1'b1;\n"
        "                    hbm_cmd_is_tag <= 1'b0;\n"
        "                    hbm_cmd_id     <= 6'd36;\n"
        "                    hbm_cmd_addr   <= {next_free_slab_id, last_alloc_off};\n"
        "                    hbm_cmd_bursts <= vbq_comp_b;\n"
        "                    vbq_rd_pipe    <= 2'd2;\n"
        "                    vbq_state      <= 4'd3;\n"
        "                end else if (drain_active && (drain_st == 4'd7) &&\n"
        "                             (codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && !fe_taking_codec) begin\n"
        "                    // Staggered Chunk Drain dirty WAY_COMP decode HBM read + Codec CMD\n"
        "                    hbm_cmd_valid   <= 1'b1;\n"
        "                    hbm_cmd_wr      <= 1'b0;\n"
        "                    hbm_cmd_is_tag  <= 1'b0;\n"
        "                    hbm_cmd_id      <= 6'd37;\n"
        "                    hbm_cmd_addr    <= {drain_tag_buf[45:32], drain_tag_buf[56:46]};\n"
        "                    hbm_cmd_bursts  <= {3'd0, drain_sub_b};\n"
        "                    codec_clk_en    <= 1'b1;\n"
        "                    codec_cmd_valid <= 1'b1;\n"
        "                    codec_cmd_enc   <= 1'b0;\n"
        "                    codec_in_bursts <= {3'd0, drain_sub_b};\n"
        "                    codec_out_ready <= 1'b1;\n"
        "                    codec_owner     <= 3'd4;\n"
        "                    codec_in_cnt    <= 5'd0;\n"
        "                    codec_out_cnt   <= 5'd0;\n"
        "                    drain_st        <= 4'd2;\n",
        "                end else if ((vbq_state == 4'd0) && vbq_enc_has_done && !hbm_wr_chan_busy) begin\n"
        "                    // Rev-3: Drain completed parallel VBQ lazy-comp from BeatBuf -> HBM!\n"
        "                    vbq_hbm_eb     <= vbq_enc_done_eb;\n"
        "                    vbq_cur        <= vbq_enc_vbq[vbq_enc_done_eb];\n"
        "                    vbq_comp_b     <= vbq_enc_cb[vbq_enc_done_eb];\n"
        "                    vbq_beat       <= 5'd0;\n"
        "                    hbm_cmd_valid  <= 1'b1;\n"
        "                    hbm_cmd_wr     <= 1'b1;\n"
        "                    hbm_cmd_is_tag <= 1'b0;\n"
        "                    hbm_cmd_id     <= 6'd36;\n"
        "                    hbm_cmd_addr   <= {next_free_slab_id, last_alloc_off};\n"
        "                    hbm_cmd_bursts <= vbq_enc_cb[vbq_enc_done_eb];\n"
        "                    vbq_rd_pipe    <= 2'd2;\n"
        "                    vbq_state      <= 4'd3;\n"
        "                end else if (vbq_has_lazy_work && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_taking_codec) begin\n"
        "                    // Rev-3: Launch up to 2 PARALLEL VBQ lazy-comp encodes overlapped with FG decodes!\n"
        "                    vbq_enc_v[vbq_enc_free_eb]    <= 1'b1;\n"
        "                    vbq_enc_done[vbq_enc_free_eb] <= 1'b0;\n"
        "                    vbq_enc_vbq[vbq_enc_free_eb]  <= vbq_lazy_idx;\n"
        "                    hbm_cmd_valid   <= 1'b1;\n"
        "                    hbm_cmd_wr      <= 1'b0;\n"
        "                    hbm_cmd_is_tag  <= 1'b0;\n"
        "                    hbm_cmd_id      <= 6'd40 + {3'd0, cs_free_idx};\n"
        "                    hbm_cmd_addr    <= {vbq_slab[vbq_lazy_idx], vbq_off[vbq_lazy_idx]};\n"
        "                    hbm_cmd_bursts  <= 8'd16;\n"
        "                    codec_clk_en    <= 1'b1;\n"
        "                    codec_cmd_valid <= 1'b1;\n"
        "                    codec_cmd_enc   <= 1'b1;\n"
        "                    codec_lane_id   <= cs_free_idx;\n"
        "                    codec_in_bursts <= 8'd16;\n"
        "                    codec_out_ready <= 1'b1;\n"
        "                    cs_v[cs_free_idx]       <= 1'b1;\n"
        "                    cs_is_ldr1[cs_free_idx] <= vbq_is_ldr1[vbq_lazy_idx];\n"
        "                    cs_kind[cs_free_idx]    <= 3'd3;\n"
        "                    cs_idx[cs_free_idx]     <= {4'd0, vbq_enc_free_eb};\n"
        "                    cs_out_cnt[cs_free_idx] <= 5'd0;\n"
        "                end else if (drain_active && (drain_st == 4'd7) && cs_has_free && !codec_cmd_valid && !fe_taking_codec) begin\n"
        "                    // Staggered Chunk Drain dirty WAY_COMP decode HBM read + Codec CMD\n"
        "                    hbm_cmd_valid   <= 1'b1;\n"
        "                    hbm_cmd_wr      <= 1'b0;\n"
        "                    hbm_cmd_is_tag  <= 1'b0;\n"
        "                    hbm_cmd_id      <= 6'd37;\n"
        "                    hbm_cmd_addr    <= {drain_tag_buf[45:32], drain_tag_buf[56:46]};\n"
        "                    hbm_cmd_bursts  <= {3'd0, drain_sub_b};\n"
        "                    codec_clk_en    <= 1'b1;\n"
        "                    codec_cmd_valid <= 1'b1;\n"
        "                    codec_cmd_enc   <= 1'b0;\n"
        "                    codec_lane_id   <= cs_free_idx;\n"
        "                    codec_in_bursts <= {3'd0, drain_sub_b};\n"
        "                    codec_out_ready <= 1'b1;\n"
        "                    cs_v[cs_free_idx]       <= 1'b1;\n"
        "                    cs_is_ldr1[cs_free_idx] <= 1'b0;\n"
        "                    cs_kind[cs_free_idx]    <= 3'd4;\n"
        "                    cs_idx[cs_free_idx]     <= 5'd0;\n"
        "                    cs_out_cnt[cs_free_idx] <= 5'd0;\n"
        "                    codec_mshr_idx  <= {2'd0, cs_free_idx}; // stash drain cslot\n"
        "                    drain_st        <= 4'd2;\n",
        "BG VBQ parallel launch",
    )
    s = must_replace(
        s,
        "                    end else if ((vbq_kind[vbq_work_idx] == 2'd1) && (codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && !fe_taking_codec) begin\n"
        "                        // Background Lazy-Victim Compress: HBM read 16 bursts -> Codec encode!\n"
        "                        vbq_cur         <= vbq_work_idx;\n"
        "                        vbq_beat        <= 5'd0;\n"
        "                        hbm_cmd_valid   <= 1'b1;\n"
        "                        hbm_cmd_wr      <= 1'b0;\n"
        "                        hbm_cmd_is_tag  <= 1'b0;\n"
        "                        hbm_cmd_id      <= 6'd36;\n"
        "                        hbm_cmd_addr    <= {vbq_slab[vbq_work_idx], vbq_off[vbq_work_idx]};\n"
        "                        hbm_cmd_bursts  <= 8'd16;\n"
        "                        codec_clk_en    <= 1'b1;\n"
        "                        codec_cmd_valid <= 1'b1;\n"
        "                        codec_cmd_enc   <= 1'b1;\n"
        "                        codec_in_bursts <= 8'd16;\n"
        "                        codec_out_ready <= 1'b1;\n"
        "                        codec_owner     <= 3'd3;\n"
        "                        codec_vbq_idx   <= vbq_work_idx;\n"
        "                        codec_in_cnt    <= 5'd0;\n"
        "                        codec_in_tot    <= 5'd16;\n"
        "                        codec_out_cnt   <= 5'd0;\n"
        "                        vbq_state       <= 4'd2;\n",
        "",
        "remove old serial vbq lazy branch",
    )

    # 16. Engine J (HBM rdata): Item 2 vbq_lazy_room + tagged ingest + live cycle age!
    s = must_replace(
        s,
        "                            if (hbm_rdata[31] && vbq_has_free) begin\n",
        "                            if (hbm_rdata[31] && (hbm_rdata[168] ? vbq_has_free : vbq_lazy_room)) begin\n",
        "MS_SETHDR_WAIT vbq_lazy_room",
    )
    s = must_replace(
        s,
        "                            end else if ((codec_owner == 3'd1) && (codec_mshr_idx == hbm_mshr_i)) begin\n"
        "                                // Stream compressed HBM bursts into registered codec_in_data!\n"
        "                                codec_in_valid <= 1'b1;\n"
        "                                codec_in_data  <= hbm_rdata;\n"
        "                                codec_in_cnt   <= codec_in_cnt + 5'd1;\n"
        "                            end\n",
        "                            end else begin\n"
        "                                codec_in_valid  <= 1'b1;\n"
        "                                codec_in_data   <= hbm_rdata;\n"
        "                                codec_stream_id <= {1'b0, m_cslot[hbm_mshr_i]};\n"
        "                            end\n",
        "hbm rdata mshr tagged ingest",
    )
    s = must_replace(
        s,
        "                // ---- J3: Background VBQ HBM Read (Lazy-Compress -> Codec / Incomp -> BeatBuf!) ----\n"
        "                else if (hbm_id_is_vbq && (vbq_state == 4'd2) && (codec_owner == 3'd3)) begin\n"
        "                    codec_in_valid <= 1'b1;\n"
        "                    codec_in_data  <= hbm_rdata;\n"
        "                    codec_in_cnt   <= codec_in_cnt + 5'd1;\n",
        "                // ---- J3: Parallel Background VBQ Lazy-Compress HBM Read (IDs 40..47 -> tagged codec slot!) ----\n"
        "                else if (hbm_id_is_vbq_enc && cs_v[hbm_vbq_cslot] && (cs_kind[hbm_vbq_cslot] == 3'd3)) begin\n"
        "                    codec_in_valid  <= 1'b1;\n"
        "                    codec_in_data   <= hbm_rdata;\n"
        "                    codec_stream_id <= {1'b0, hbm_vbq_cslot};\n",
        "hbm rdata vbq tagged ingest",
    )
    s = must_replace(
        s,
        "                    end else if (drain_st == 4'd2) begin\n"
        "                        codec_in_valid <= 1'b1;\n"
        "                        codec_in_data  <= hbm_rdata;\n"
        "                        codec_in_cnt   <= codec_in_cnt + 5'd1;\n",
        "                    end else if (drain_st == 4'd2) begin\n"
        "                        codec_in_valid  <= 1'b1;\n"
        "                        codec_in_data   <= hbm_rdata;\n"
        "                        codec_stream_id <= {1'b0, codec_mshr_idx[2:0]};\n",
        "hbm rdata drain tagged ingest",
    )

    # Live 12b cycle-age & miss flag on all 6 non-L1 completion points!
    s = must_replace(s, "                                rf_acc_ch_q  <= hum_chunk[hbm_hum_i][0];\n                                rf_acc_lat_q <= 12'd16;\n",
                        "                                rf_acc_ch_q  <= hum_chunk[hbm_hum_i][0];\n                                rf_acc_lat_q <= (rf_cyc_cnt - hum_issue_cyc[hbm_hum_i]);\n                                rf_acc_miss_q<= 1'b0;\n", "lat hum")
    s = must_replace(s, "                                        rf_acc_ch_q  <= m_chunk[hbm_mshr_i][0];\n                                        rf_acc_lat_q <= 12'd24;\n",
                        "                                        rf_acc_ch_q  <= m_chunk[hbm_mshr_i][0];\n                                        rf_acc_lat_q <= (rf_cyc_cnt - m_issue_cyc[hbm_mshr_i]);\n                                        rf_acc_miss_q<= 1'b0;\n", "lat uncomp")
    s = must_replace(s, "                            rf_acc_ch_q  <= m_chunk[bk_rdata_id][0];\n                            rf_acc_lat_q <= 12'd80;\n                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_rdata_id]} +\n",
                        "                            rf_acc_ch_q  <= m_chunk[bk_rdata_id][0];\n                            rf_acc_lat_q <= (rf_cyc_cnt - m_issue_cyc[bk_rdata_id]);\n                            rf_acc_miss_q<= 1'b1;\n                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_rdata_id]} +\n", "lat bkbyp")
    s = must_replace(s, "                            rf_acc_ch_q  <= m_chunk[bk_rdata_id][0];\n                            rf_acc_lat_q <= 12'd80;\n                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_rdata_id]} + 12'd16;\n",
                        "                            rf_acc_ch_q  <= m_chunk[bk_rdata_id][0];\n                            rf_acc_lat_q <= (rf_cyc_cnt - m_issue_cyc[bk_rdata_id]);\n                            rf_acc_miss_q<= 1'b1;\n                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_rdata_id]} + 12'd16;\n", "lat bkprom")
    s = must_replace(s, "                            rf_acc_ch_q  <= m_chunk[hbm_wr_mshr][0];\n                            rf_acc_lat_q <= 12'd24;\n",
                        "                            rf_acc_ch_q  <= m_chunk[hbm_wr_mshr][0];\n                            rf_acc_lat_q <= (rf_cyc_cnt - m_issue_cyc[hbm_wr_mshr]);\n                            rf_acc_miss_q<= 1'b0;\n", "lat hbmwr")
    s = must_replace(s, "                            rf_acc_ch_q  <= m_chunk[bk_wr_mshr][0];\n                            rf_acc_lat_q <= 12'd80;\n",
                        "                            rf_acc_ch_q  <= m_chunk[bk_wr_mshr][0];\n                            rf_acc_lat_q <= (rf_cyc_cnt - m_issue_cyc[bk_wr_mshr]);\n                            rf_acc_miss_q<= 1'b1;\n", "lat bkwr")

    # 17. Engine L (L1, L2, L3, L4) routed by c_skid_slot!
    s = must_replace(
        s,
        "                // ---- L1: Foreground MSHR WAY_COMP / GPU 512B Decode ----\n"
        "                if (codec_owner == 3'd1) begin\n"
        "                    // 8-cycle parallel fill of 2-bank DBC (even latched -> odd writes both!)\n"
        "                    if (!codec_out_cnt[0]) begin\n"
        "                        dbc_fill_even_q <= c_skid_d;\n"
        "                    end else begin\n"
        "                        dbc0_sram_ce    <= 1'b1;\n"
        "                        dbc0_sram_we    <= 1'b1;\n"
        "                        dbc0_sram_addr  <= {m_dbc_entry[codec_mshr_idx], codec_out_cnt[3:1]};\n"
        "                        dbc0_data_wdata <= dbc_fill_even_q;\n"
        "                        dbc1_sram_ce    <= 1'b1;\n"
        "                        dbc1_sram_we    <= 1'b1;\n"
        "                        dbc1_sram_addr  <= {m_dbc_entry[codec_mshr_idx], codec_out_cnt[3:1]};\n"
        "                        dbc1_data_wdata <= c_skid_d;\n"
        "                    end\n"
        "\n"
        "                    // CWF stream demanded 64B subline (2 beats) out immediately as they decode!\n"
        "                    if (codec_out_cnt[3:1] == m_subline[codec_mshr_idx]) begin\n"
        "                        host_rdata_valid <= 1'b1;\n"
        "                        host_rdata       <= c_skid_d;\n"
        "                        host_rdata_last  <= codec_out_cnt[0];\n"
        "                        host_rdata_id    <= m_req_id[codec_mshr_idx];\n"
        "                        if (codec_out_cnt[0]) begin\n"
        "                            codec_cwf_sent_q      <= 1'b1;\n"
        "                            stat_cwf_serves       <= stat_cwf_serves + 16'd1;\n"
        "                            rp_v[4]               <= 1'b1;\n"
        "                            rp_pkt[4]             <= pack_resp(\n"
        "                                m_req_id[codec_mshr_idx], m_wr[codec_mshr_idx], m_mode[codec_mshr_idx],\n"
        "                                1'b0, 1'b0, m_mtc_hit[codec_mshr_idx], 1'b0, 1'b0, {3'd0, m_sub_b[codec_mshr_idx]},\n"
        "                                1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);\n"
        "                        end\n"
        "                    end\n"
        "\n"
        "                    if ((codec_out_cnt == 5'd15) || c_skid_done) begin\n"
        "                        if (cfg_dramcache_en && cfg_gpu_flat_mode && (m_mode[codec_mshr_idx] == DC_GPU_512B)) begin\n"
        "                            gpu_acc_en_q      <= 1'b1;\n"
        "                            gpu_acc_dbc_hit_q <= 1'b0;\n"
        "                            gpu_acc_wr_q      <= 1'b0;\n"
        "                            gpu_acc_c2d_q     <= 1'b0;\n"
        "                            gpu_acc_comp_b_q  <= m_sub_b[codec_mshr_idx];\n"
        "                            gpu_acc_sec_b_q   <= m_sec_b[codec_mshr_idx];\n"
        "                        end\n"
        "                        if (m_chunk[codec_mshr_idx] <= 5'd1) begin\n"
        "                            rf_acc_en_q  <= 1'b1;\n"
        "                            rf_acc_ch_q  <= m_chunk[codec_mshr_idx][0];\n"
        "                            rf_acc_lat_q <= 12'd40;\n"
        "                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[codec_mshr_idx]};\n"
        "                            rf_acc_bkr_q <= 8'd0;\n"
        "                            rf_acc_bkw_q <= 8'd0;\n"
        "                        end\n"
        "                        if (m_wr[codec_mshr_idx]) begin\n"
        "                            // DATA-R2-02(b) + BUG-R2-22: Overlay real 64B host_wdata from BeatBuf onto decoded DBC subline!\n"
        "                            // If dbc_ov_st is busy (e.g. from MS_BK_PROM_WAIT wr), latch into 1-entry dbc_ov_pend!\n"
        "                            if ((dbc_ov_st == 3'd0) && !dbc_ov_pend_v) begin\n"
        "                                dbc_ov_st   <= 3'd1;\n"
        "                                dbc_ov_mshr <= codec_mshr_idx;\n"
        "                                dbc_ov_ent  <= m_dbc_entry[codec_mshr_idx];\n"
        "                                dbc_ov_subl <= m_subline[codec_mshr_idx];\n"
        "                            end else begin\n"
        "                                dbc_ov_pend_v    <= 1'b1;\n"
        "                                dbc_ov_pend_mshr <= codec_mshr_idx;\n"
        "                                dbc_ov_pend_ent  <= m_dbc_entry[codec_mshr_idx];\n"
        "                                dbc_ov_pend_subl <= m_subline[codec_mshr_idx];\n"
        "                            end\n"
        "                            m_state[codec_mshr_idx] <= MS_FREE;\n"
        "                        end else begin\n"
        "                            // Mark DBC entry valid & wake any coalesced waiters!\n"
        "                            dbc_v[m_dbc_entry[codec_mshr_idx]]   <= 1'b1;\n"
        "                            dbc_d[m_dbc_entry[codec_mshr_idx]]   <= 1'b0;\n"
        "                            dbc_tag[m_dbc_entry[codec_mshr_idx]] <= {m_chunk[codec_mshr_idx], m_blk[codec_mshr_idx][20:4]};\n"
        "                            for (k = 0; k < 4; k = k + 1) begin\n"
        "                                if (coal_valid[k] && (coal_mshr[k] == codec_mshr_idx)) begin\n"
        "                                    coal_ready[k]   <= 1'b1;\n"
        "                                    coal_dbc_ent[k] <= m_dbc_entry[codec_mshr_idx];\n"
        "                                end\n"
        "                            end\n"
        "                            m_valid[codec_mshr_idx] <= 1'b0;\n"
        "                            m_state[codec_mshr_idx] <= MS_FREE;\n"
        "                        end\n"
                "                        codec_owner             <= 3'd0;\n"
                "                        codec_out_ready         <= 1'b0;\n"
                "                        codec_out_cnt           <= 5'd0;\n"
                "                    end else begin\n"
                "                        codec_out_cnt <= codec_out_cnt + 5'd1;\n"
                "                    end\n"
                "                end\n",
                "                // ---- L1: Foreground MSHR WAY_COMP / GPU 512B Decode (Tagged N_CSLOT=8!) ----\n"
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
                "                    end\n"
                "                end\n",
        "Engine L1 cslot8",
    )
    s = must_replace(
        s,
        "                // ---- L2: GPU / Legacy 512B Write Encode -> K=16 zsmalloc In-Place / LIFO! ----\n"
        "                else if (codec_owner == 3'd2) begin\n"
        "                    buf_sram_ce    <= 1'b1;\n"
        "                    buf_sram_we    <= 1'b1;\n"
        "                    buf_sram_addr  <= {3'b010, codec_out_cnt};\n"
        "                    buf_sram_wdata <= c_skid_d;\n"
        "                    if (c_skid_done) begin\n"
        "                        tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 :\n"
        "                                   (c_skid_outb >= 8'd16) ? 4'd15 : (c_skid_outb[3:0] - 4'd1);\n"
        "                        // Check btt512 for same-class in-place overwrite or cross-class LIFO free!\n"
        "                        btt_hit_v = 1'b0; btt_hit_i = 4'd0;\n"
        "                        for (k = 15; k >= 0; k = k - 1) begin\n"
        "                            if (btt512_v[k] && (btt512_blk[k] == m_blk[codec_mshr_idx])) begin\n"
        "                                btt_hit_v = 1'b1; btt_hit_i = k[3:0];\n"
        "                            end\n"
        "                        end\n"
        "                        if (btt_hit_v && ((btt512_b[btt_hit_i] - 5'd1) == {1'b0, tmp_cls4})) begin\n"
        "                            // Same-class in-place overwrite!\n"
        "                            tmp_slab_addr            = {btt512_slab[btt_hit_i], btt512_off[btt_hit_i]};\n"
        "                            m_inplace[codec_mshr_idx]<= 1'b1;\n"
        "                        end else begin\n"
        "                            if (btt_hit_v) begin\n"
        "                                // Push old slot onto K=16 LIFO free list (on clk_q4, 0 dead bursts!)\n"
        "                                z512_free_push_req  <= 1'b1;\n"
        "                                z512_free_push_cls  <= btt512_b[btt_hit_i][3:0] - 4'd1;\n"
        "                                z512_free_push_slab <= btt512_slab[btt_hit_i];\n"
        "                                z512_free_push_off  <= btt512_off[btt_hit_i];\n"
        "                            end\n"
        "                            // Pop from K=16 LIFO or bump active slab\n"
        "                            if (z512_free_valid[tmp_cls4]) begin\n"
        "                                tmp_slab_addr = {z512_free_slab[tmp_cls4], z512_free_off[tmp_cls4]};\n"
        "                            end else if (z512_slab_valid[tmp_cls4] && (z512_act_off[tmp_cls4] + {8'd0, tmp_cls4} + 12'd1 <= 12'd2048)) begin\n"
        "                                tmp_slab_addr = {z512_act_slab[tmp_cls4], z512_act_off[tmp_cls4][10:0]};\n"
        "                            end else begin\n"
        "                                tmp_slab_addr = {next_free_slab_id, 11'd0};\n"
        "                            end\n"
        "                            z512_alloc_req <= 1'b1;\n"
        "                            z512_alloc_cls <= tmp_cls4;\n"
        "                            // Update btt512 entry\n"
        "                            btt512_v[m_blk[codec_mshr_idx][3:0]]    <= 1'b1;\n"
        "                            btt512_blk[m_blk[codec_mshr_idx][3:0]]  <= m_blk[codec_mshr_idx];\n"
        "                            btt512_slab[m_blk[codec_mshr_idx][3:0]] <= tmp_slab_addr[24:11];\n"
        "                            btt512_off[m_blk[codec_mshr_idx][3:0]]  <= tmp_slab_addr[10:0];\n"
        "                            btt512_b[m_blk[codec_mshr_idx][3:0]]    <= c_skid_outb[4:0];\n"
        "                        end\n"
        "                        // Queue HBM compressed write CMD cleanly in Block H (BUG-R2-12!)\n"
        "                        hbm_wr_owner    <= 2'd1;\n"
        "                        hbm_wr_mshr     <= codec_mshr_idx;\n"
        "                        hbm_wr_cmd_addr <= tmp_slab_addr;\n"
        "                        hbm_wr_rem      <= c_skid_outb;\n"
        "                        hbm_wr_idx      <= 8'd0;\n"
        "                        hbm_wr_from_buf <= 1'b1;\n"
        "                        hbm_wr_buf_pref <= 2'd2;\n"
        "                        m_resp_b[codec_mshr_idx] <= c_skid_outb[4:0];\n"
        "                        m_bypass[codec_mshr_idx] <= c_skid_byp;\n"
        "                        codec_owner     <= 3'd0;\n"
        "                        codec_out_ready <= 1'b0;\n"
        "                        codec_out_cnt   <= 5'd0;\n"
        "                    end else begin\n"
        "                        codec_out_cnt <= codec_out_cnt + 5'd1;\n"
        "                    end\n"
        "                end\n"
        "                // ---- L3: Background VBQ Lazy-Victim Encode Output (DATA-R2-02a: store real c_skid_d in BeatBuf!) ----\n"
        "                else if (codec_owner == 3'd3) begin\n"
        "                    buf_sram_ce    <= 1'b1;\n"
        "                    buf_sram_we    <= 1'b1;\n"
        "                    buf_sram_addr  <= {3'b011, codec_out_cnt};\n"
        "                    buf_sram_wdata <= c_skid_d;\n"
        "                    if (c_skid_done) begin\n"
        "                        codec_owner     <= 3'd0;\n"
        "                        codec_out_ready <= 1'b0;\n"
        "                        codec_out_cnt   <= 5'd0;\n"
        "                        if (c_skid_byp || (c_skid_outb >= 8'd15)) begin\n"
        "                            // CR < 1.15x incompressible bypass!\n"
        "                            stat_incomp_byp   <= stat_incomp_byp + 16'd1;\n"
        "                            vbq_valid[vbq_cur]<= 1'b0;\n"
        "                            vbq_state         <= 4'd0;\n"
        "                        end else begin\n"
        "                            stat_lazy_comps <= stat_lazy_comps + 16'd1;\n"
        "                            tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 : (c_skid_outb[3:0] - 4'd1);\n"
        "                            z512_alloc_req  <= 1'b1;\n"
        "                            z512_alloc_cls  <= tmp_cls4;\n"
        "                            vbq_comp_b      <= c_skid_outb;\n"
        "                            vbq_beat        <= 5'd0;\n"
        "                            vbq_state       <= 4'd7; // Queue HBM write CMD in Block H (BUG-R2-12!)\n"
        "                        end\n"
        "                    end else begin\n"
        "                        codec_out_cnt <= codec_out_cnt + 5'd1;\n"
        "                    end\n"
        "                end\n"
        "                // ---- L4: Staggered Chunk Drain WAY_COMP Decode Output (DATA-R2-02c: store real c_skid_d in BeatBuf!) ----\n"
        "                else if (codec_owner == 3'd4) begin\n"
        "                    buf_sram_ce    <= 1'b1;\n"
        "                    buf_sram_we    <= 1'b1;\n"
        "                    buf_sram_addr  <= {3'b101, codec_out_cnt};\n"
        "                    buf_sram_wdata <= c_skid_d;\n"
        "                    if ((codec_out_cnt == 5'd15) || c_skid_done) begin\n"
        "                        codec_owner     <= 3'd0;\n"
        "                        codec_out_ready <= 1'b0;\n"
        "                        codec_out_cnt   <= 5'd0;\n"
        "                        drain_st        <= 4'd4; // Ready for backing WB!\n"
        "                    end else begin\n"
        "                        codec_out_cnt <= codec_out_cnt + 5'd1;\n"
        "                    end\n"
        "                end\n",
        "                // ---- L2: GPU / Legacy 512B Write Encode -> K=16 zsmalloc In-Place / LIFO (Tagged N_CSLOT=8!) ----\n"
        "                else if (c_eg_kind == 3'd2) begin\n"
        "                    buf_sram_ce    <= 1'b1;\n"
        "                    buf_sram_we    <= 1'b1;\n"
        "                    buf_sram_addr  <= {3'b010, c_eg_cnt};\n"
        "                    buf_sram_wdata <= c_skid_d;\n"
        "                    if (c_skid_done || (c_eg_cnt >= 5'd15)) begin\n"
        "                        tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 :\n"
        "                                   (c_skid_outb >= 8'd16) ? 4'd15 : (c_skid_outb[3:0] - 4'd1);\n"
        "                        btt_hit_v = 1'b0; btt_hit_i = 4'd0;\n"
        "                        for (k = 15; k >= 0; k = k - 1) begin\n"
        "                            if (btt512_v[k] && (btt512_blk[k] == m_blk[c_eg_mshr])) begin\n"
        "                                btt_hit_v = 1'b1; btt_hit_i = k[3:0];\n"
        "                            end\n"
        "                        end\n"
        "                        if (btt_hit_v && ((btt512_b[btt_hit_i] - 5'd1) == {1'b0, tmp_cls4})) begin\n"
        "                            tmp_slab_addr       = {btt512_slab[btt_hit_i], btt512_off[btt_hit_i]};\n"
        "                            m_inplace[c_eg_mshr]<= 1'b1;\n"
        "                        end else begin\n"
        "                            if (btt_hit_v) begin\n"
        "                                z512_free_push_req  <= 1'b1;\n"
        "                                z512_free_push_cls  <= btt512_b[btt_hit_i][3:0] - 4'd1;\n"
        "                                z512_free_push_slab <= btt512_slab[btt_hit_i];\n"
        "                                z512_free_push_off  <= btt512_off[btt_hit_i];\n"
        "                            end\n"
        "                            if (z512_free_valid[tmp_cls4]) begin\n"
        "                                tmp_slab_addr = {z512_free_slab[tmp_cls4], z512_free_off[tmp_cls4]};\n"
        "                            end else if (z512_slab_valid[tmp_cls4] && (z512_act_off[tmp_cls4] + {8'd0, tmp_cls4} + 12'd1 <= 12'd2048)) begin\n"
        "                                tmp_slab_addr = {z512_act_slab[tmp_cls4], z512_act_off[tmp_cls4][10:0]};\n"
        "                            end else begin\n"
        "                                tmp_slab_addr = {next_free_slab_id, 11'd0};\n"
        "                            end\n"
        "                            z512_alloc_req <= 1'b1;\n"
        "                            z512_alloc_cls <= tmp_cls4;\n"
        "                            btt512_v[m_blk[c_eg_mshr][3:0]]    <= 1'b1;\n"
        "                            btt512_blk[m_blk[c_eg_mshr][3:0]]  <= m_blk[c_eg_mshr];\n"
        "                            btt512_slab[m_blk[c_eg_mshr][3:0]] <= tmp_slab_addr[24:11];\n"
        "                            btt512_off[m_blk[c_eg_mshr][3:0]]  <= tmp_slab_addr[10:0];\n"
        "                            btt512_b[m_blk[c_eg_mshr][3:0]]    <= c_skid_outb[4:0];\n"
        "                        end\n"
        "                        hbm_wr_owner            <= 2'd1;\n"
        "                        hbm_wr_mshr             <= c_eg_mshr;\n"
        "                        hbm_wr_cmd_addr         <= tmp_slab_addr;\n"
        "                        hbm_wr_rem              <= c_skid_outb;\n"
        "                        hbm_wr_idx              <= 8'd0;\n"
        "                        hbm_wr_from_buf         <= 1'b1;\n"
        "                        hbm_wr_buf_pref         <= 2'd2;\n"
        "                        m_resp_b[c_eg_mshr]     <= c_skid_outb[4:0];\n"
        "                        m_bypass[c_eg_mshr]     <= c_skid_byp;\n"
        "                        cs_v[c_skid_slot]       <= 1'b0;\n"
        "                        cs_is_ldr1[c_skid_slot] <= 1'b0;\n"
        "                        cs_out_cnt[c_skid_slot] <= 5'd0;\n"
        "                    end else begin\n"
        "                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;\n"
        "                    end\n"
        "                end\n"
        "                // ---- L3: Parallel Background VBQ Lazy-Victim Encode Output (2 BeatBuf halves!) ----\n"
        "                else if (c_eg_kind == 3'd3) begin\n"
        "                    buf_sram_ce    <= 1'b1;\n"
        "                    buf_sram_we    <= 1'b1;\n"
        "                    buf_sram_addr  <= {3'b011, c_eg_mshr[0], c_eg_cnt[3:0]};\n"
        "                    buf_sram_wdata <= c_skid_d;\n"
        "                    if (c_skid_done || (c_eg_cnt >= 5'd15)) begin\n"
        "                        cs_v[c_skid_slot]       <= 1'b0;\n"
        "                        cs_is_ldr1[c_skid_slot] <= 1'b0;\n"
        "                        cs_out_cnt[c_skid_slot] <= 5'd0;\n"
        "                        if (c_skid_byp || (c_skid_outb >= 8'd15)) begin\n"
        "                            stat_incomp_byp                      <= stat_incomp_byp + 16'd1;\n"
        "                            vbq_valid[vbq_enc_vbq[c_eg_mshr[0]]] <= 1'b0;\n"
        "                            vbq_enc_v[c_eg_mshr[0]]              <= 1'b0;\n"
        "                            vbq_enc_done[c_eg_mshr[0]]           <= 1'b0;\n"
        "                        end else begin\n"
        "                            stat_lazy_comps                      <= stat_lazy_comps + 16'd1;\n"
        "                            tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 : (c_skid_outb[3:0] - 4'd1);\n"
        "                            z512_alloc_req                       <= 1'b1;\n"
        "                            z512_alloc_cls                       <= tmp_cls4;\n"
        "                            vbq_enc_cb[c_eg_mshr[0]]             <= c_skid_outb;\n"
        "                            vbq_enc_done[c_eg_mshr[0]]           <= 1'b1;\n"
        "                        end\n"
        "                    end else begin\n"
        "                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;\n"
        "                    end\n"
        "                end\n"
        "                // ---- L4: Staggered Chunk Drain WAY_COMP Decode Output ----\n"
        "                else if (c_eg_kind == 3'd4) begin\n"
        "                    buf_sram_ce    <= 1'b1;\n"
        "                    buf_sram_we    <= 1'b1;\n"
        "                    buf_sram_addr  <= {3'b101, c_eg_cnt};\n"
        "                    buf_sram_wdata <= c_skid_d;\n"
        "                    if ((c_eg_cnt == 5'd15) || c_skid_done) begin\n"
        "                        cs_v[c_skid_slot]       <= 1'b0;\n"
        "                        cs_is_ldr1[c_skid_slot] <= 1'b0;\n"
        "                        cs_out_cnt[c_skid_slot] <= 5'd0;\n"
        "                        drain_beat              <= 5'd0;\n"
        "                        drain_st                <= 4'd4;\n"
        "                    end else begin\n"
        "                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;\n"
        "                    end\n"
        "                end\n",
        "Engine L2..L4 cslot8",
    )

    # Engine M2 & M3 updates
    s = must_replace(s, "                        !(c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0]) &&\n",
                        "                        !(c_skid_v && (c_eg_kind == 3'd1) && c_eg_cnt[0]) &&\n", "M2 dbc guard")
    s = must_replace(s, "                        buf_sram_addr <= {3'b011, vbq_beat};\n",
                        "                        buf_sram_addr <= {3'b011, vbq_hbm_eb, vbq_beat[3:0]};\n", "M3 buf addr")
    s = must_replace(
        s,
        "                    if ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b) begin\n"
        "                        vbq_valid[vbq_cur] <= 1'b0;\n"
        "                        vbq_state          <= 4'd0;\n",
        "                    if ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b) begin\n"
        "                        vbq_valid[vbq_cur]       <= 1'b0;\n"
        "                        vbq_enc_v[vbq_hbm_eb]    <= 1'b0;\n"
        "                        vbq_enc_done[vbq_hbm_eb] <= 1'b0;\n"
        "                        vbq_state                <= 4'd0;\n",
        "M3 clear vbq_enc",
    )

    OUT_RTL.parent.mkdir(parents=True, exist_ok=True)
    OUT_RTL.write_text(s)
    sha = hashlib.sha256(s.encode()).hexdigest()
    print(f"[GEN] Wrote {OUT_RTL} ({len(s):,} bytes, {len(s.splitlines()):,} lines, sha256={sha[:12]})")
    return sha


if __name__ == "__main__":
    build_rev3_rtl()
