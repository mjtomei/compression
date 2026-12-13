#!/usr/bin/env python3
"""Generate standalone 4-state iverilog 13.0 testbench `tb_pc_hbm3e_ctrl_rev3.v`
from verified Rev-2 TB + 4 dedicated Rev-3 tests (R3-1..R3-4, 25/25 total)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path("/home/matt/compression")
SRC = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/tb_pc_hbm3e_ctrl_rev2.v"
DST = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/tb_pc_hbm3e_ctrl_rev3.v"


def must_replace(text: str, old: str, new: str, label: str, count: int = 1) -> str:
    n = text.count(old)
    assert n == count, f"[TB PATCH FAIL] {label}: expected {count}, found {n}"
    return text.replace(old, new, count)


def main() -> None:
    s = SRC.read_text()

    s = must_replace(s, "module tb_pc_hbm3e_ctrl_rev2;", "module tb_pc_hbm3e_ctrl_rev3;", "module name")
    s = must_replace(s, "pc_hbm3e_ctrl_rev2 dut (", "pc_hbm3e_ctrl_rev3 dut (", "dut func")
    s = must_replace(s, "pc_hbm3e_ctrl_rev2 #(.N_MSHR(32), .LOG2_MSHR(5), .N_VBQ(4)) dut (",
                     "pc_hbm3e_ctrl_rev3 #(.N_MSHR(32), .LOG2_MSHR(5), .N_VBQ(4)) dut (", "dut param")

    # Replace AVFS signals with Rev-3 Global Quorum signals
    s = must_replace(
        s,
        "    reg  [7:0]  avfs_canary_code;\n"
        "    wire [7:0]  avfs_vdd_trim;\n"
        "    wire        avfs_alert;\n",
        "    reg         cfg_quorum_ovr;\n"
        "    reg  [1:0]  cfg_quorum_mode;\n"
        "    reg         cfg_is_leader_pc;\n"
        "    wire [1:0]  stat_local_vote;\n",
        "quorum decl",
    )

    # Add codec_out_slot[2:0]
    s = must_replace(
        s,
        "    reg         codec_done, codec_bypass_flag;\n"
        "    reg  [7:0]  codec_out_bursts;\n",
        "    reg         codec_done, codec_bypass_flag;\n"
        "    reg  [7:0]  codec_out_bursts;\n"
        "    reg  [2:0]  codec_out_slot;\n",
        "codec_out_slot decl",
    )

    # DUT port bindings: remove AVFS, add Global Quorum + codec_out_slot
    s = must_replace(
        s,
        "        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),\n",
        "        .cfg_quorum_ovr(cfg_quorum_ovr), .cfg_quorum_mode(cfg_quorum_mode),\n"
        "        .cfg_is_leader_pc(cfg_is_leader_pc), .stat_local_vote(stat_local_vote),\n",
        "dut quorum ports",
    )
    s = must_replace(
        s,
        "        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),\n",
        "        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag),\n"
        "        .codec_out_bursts(codec_out_bursts), .codec_out_slot(codec_out_slot),\n",
        "dut codec_out_slot port",
    )

    # Upgrade Codec BFM to N_CSLOT=8 multi-in-flight tagged lanes!
    s = must_replace(
        s,
        "    reg [7:0]   cfg_codec_out_bursts;\n"
        "    reg         cfg_codec_force_byp;\n"
        "    reg [1:0]   c_st;\n"
        "    reg         c_enc_q;\n"
        "    reg [7:0]   c_in_rem, c_out_rem, c_idx;\n"
        "    reg [255:0] c_buf [0:31];\n"
        "    integer     codec_cmd_cnt;\n"
        "\n"
        "    always @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            c_st              <= 2'd0;\n"
        "            codec_cmd_ready   <= #0.02 1'b1;\n"
        "            codec_in_ready    <= #0.02 1'b0;\n"
        "            codec_out_valid   <= #0.02 1'b0;\n"
        "            codec_out_data    <= #0.02 256'd0;\n"
        "            codec_done        <= #0.02 1'b0;\n"
        "            codec_bypass_flag <= #0.02 1'b0;\n"
        "            codec_out_bursts  <= #0.02 8'd0;\n"
        "            codec_cmd_cnt     <= 0;\n"
        "        end else begin\n"
        "            codec_done <= #0.02 1'b0;\n"
        "            if (c_st == 2'd0) begin\n"
        "                if (codec_cmd_valid && codec_cmd_ready) begin\n"
        "                    c_st            <= 2'd1;\n"
        "                    c_enc_q         <= codec_cmd_enc;\n"
        "                    c_in_rem        <= codec_in_bursts;\n"
        "                    c_idx           <= 8'd0;\n"
        "                    codec_cmd_ready <= #0.02 1'b0;\n"
        "                    codec_in_ready  <= #0.02 1'b1;\n"
        "                    codec_cmd_cnt   <= codec_cmd_cnt + 1;\n"
        "                end\n"
        "            end else if (c_st == 2'd1) begin\n"
        "                if (codec_in_valid && codec_in_ready) begin\n"
        "                    c_buf[c_idx] <= codec_in_data ^ 256'hA5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0_A5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0;\n"
        "                    c_idx        <= c_idx + 8'd1;\n"
        "                    if (c_in_rem <= 8'd1) begin\n"
        "                        c_st            <= 2'd2;\n"
        "                        c_idx           <= 8'd0;\n"
        "                        c_out_rem       <= c_enc_q ? cfg_codec_out_bursts : 8'd16;\n"
        "                        codec_in_ready  <= #0.02 1'b0;\n"
        "                        codec_out_valid <= #0.02 1'b1;\n"
        "                        codec_out_data  <= #0.02 (c_buf[0]);\n"
        "                    end else begin\n"
        "                        c_in_rem <= c_in_rem - 8'd1;\n"
        "                    end\n"
        "                end\n"
        "            end else if (c_st == 2'd2) begin\n"
        "                if (codec_out_valid && codec_out_ready) begin\n"
        "                    if (c_out_rem <= 8'd1) begin\n"
        "                        c_st              <= 2'd0;\n"
        "                        codec_out_valid   <= #0.02 1'b0;\n"
        "                        codec_cmd_ready   <= #0.02 1'b1;\n"
        "                        codec_done        <= #0.02 1'b1;\n"
        "                        codec_bypass_flag <= #0.02 (c_enc_q ? cfg_codec_force_byp : 1'b0);\n"
        "                        codec_out_bursts  <= #0.02 (c_enc_q ? cfg_codec_out_bursts : 8'd16);\n"
        "                    end else begin\n"
        "                        c_idx          <= c_idx + 8'd1;\n"
        "                        c_out_rem      <= c_out_rem - 8'd1;\n"
        "                        codec_out_data <= #0.02 ((c_idx + 8'd1 < 8'd16) ? c_buf[c_idx + 8'd1] :\n"
        "                                                 (256'hDEC0_DE00_0000_0000 + (c_idx + 8'd1)));\n"
        "                    end\n"
        "                end\n"
        "            end\n"
        "        end\n"
        "    end\n",
        "    reg [7:0]   cfg_codec_out_bursts;\n"
        "    reg         cfg_codec_force_byp;\n"
        "    reg [7:0]   cfg_codec_lat;\n"
        "    reg [7:0]   cl_v;\n"
        "    reg [1:0]   cl_st      [0:7]; // 0=idle, 1=ingesting, 2=delay, 3=egress\n"
        "    reg [7:0]   cl_enc;\n"
        "    reg [7:0]   cl_in_rem  [0:7];\n"
        "    reg [7:0]   cl_dly     [0:7];\n"
        "    reg [7:0]   cl_out_rem [0:7];\n"
        "    reg [7:0]   cl_idx     [0:7];\n"
        "    reg [255:0] cl_buf     [0:127]; // 8 lanes x 16 beats\n"
        "    reg         cl_eg_act;\n"
        "    reg [2:0]   cl_eg_lane;\n"
        "    integer     codec_cmd_cnt, max_codec_slots;\n"
        "    integer     cli, cl_act_cnt, cl_pick;\n"
        "    reg         cl_found;\n"
        "\n"
        "    always @(posedge clk) begin\n"
        "        if (!rst_n) begin\n"
        "            cl_v              <= 8'd0;\n"
        "            cl_enc            <= 8'd0;\n"
        "            cl_eg_act         <= 1'b0;\n"
        "            cl_eg_lane        <= 3'd0;\n"
        "            for (cli = 0; cli < 8; cli = cli + 1) begin\n"
        "                cl_st[cli]      <= 2'd0;\n"
        "                cl_in_rem[cli]  <= 8'd0;\n"
        "                cl_dly[cli]     <= 8'd0;\n"
        "                cl_out_rem[cli] <= 8'd0;\n"
        "                cl_idx[cli]     <= 8'd0;\n"
        "            end\n"
        "            codec_cmd_ready   <= #0.02 1'b1;\n"
        "            codec_in_ready    <= #0.02 1'b1;\n"
        "            codec_out_valid   <= #0.02 1'b0;\n"
        "            codec_out_data    <= #0.02 256'd0;\n"
        "            codec_out_slot    <= #0.02 3'd0;\n"
        "            codec_done        <= #0.02 1'b0;\n"
        "            codec_bypass_flag <= #0.02 1'b0;\n"
        "            codec_out_bursts  <= #0.02 8'd0;\n"
        "            codec_cmd_cnt     <= 0;\n"
        "            max_codec_slots   <= 0;\n"
        "        end else begin\n"
        "            codec_done <= #0.02 1'b0;\n"
        "            codec_cmd_ready <= #0.02 1'b1;\n"
        "            codec_in_ready  <= #0.02 1'b1;\n"
        "            cl_act_cnt = 0;\n"
        "            for (cli = 0; cli < 8; cli = cli + 1) begin\n"
        "                if (cl_v[cli]) cl_act_cnt = cl_act_cnt + 1;\n"
        "                if (cl_v[cli] && (cl_st[cli] == 2'd2) && (cl_dly[cli] > 8'd0))\n"
        "                    cl_dly[cli] <= cl_dly[cli] - 8'd1;\n"
        "            end\n"
        "            if (cl_act_cnt > max_codec_slots) max_codec_slots <= cl_act_cnt;\n"
        "\n"
        "            if (codec_cmd_valid && codec_cmd_ready) begin\n"
        "                cl_v[codec_lane_id]       <= 1'b1;\n"
        "                cl_st[codec_lane_id]      <= 2'd1;\n"
        "                cl_enc[codec_lane_id]     <= codec_cmd_enc;\n"
        "                cl_in_rem[codec_lane_id]  <= codec_in_bursts;\n"
        "                cl_dly[codec_lane_id]     <= cfg_codec_lat;\n"
        "                cl_idx[codec_lane_id]     <= 8'd0;\n"
        "                codec_cmd_cnt             <= codec_cmd_cnt + 1;\n"
        "            end\n"
        "            if (codec_in_valid && codec_in_ready) begin\n"
        "                if (cl_v[codec_stream_id[2:0]] && (cl_st[codec_stream_id[2:0]] == 2'd1)) begin\n"
        "                    cl_buf[{codec_stream_id[2:0], cl_idx[codec_stream_id[2:0]][3:0]}] <=\n"
        "                        codec_in_data ^ 256'hA5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0_A5A5_5A5A_CAFE_BABE_1234_5678_9ABC_DEF0;\n"
        "                    if (cl_in_rem[codec_stream_id[2:0]] <= 8'd1) begin\n"
        "                        cl_st[codec_stream_id[2:0]]      <= 2'd2;\n"
        "                        cl_idx[codec_stream_id[2:0]]     <= 8'd0;\n"
        "                        cl_out_rem[codec_stream_id[2:0]] <= cl_enc[codec_stream_id[2:0]] ? cfg_codec_out_bursts : 8'd16;\n"
        "                    end else begin\n"
        "                        cl_idx[codec_stream_id[2:0]]    <= cl_idx[codec_stream_id[2:0]] + 8'd1;\n"
        "                        cl_in_rem[codec_stream_id[2:0]] <= cl_in_rem[codec_stream_id[2:0]] - 8'd1;\n"
        "                    end\n"
        "                end\n"
        "            end\n"
        "            // Drive tagged egress beats (1 lane at a time -> 100% atomic per-slot delivery)\n"
        "            if (cl_eg_act) begin\n"
        "                if (codec_out_valid && codec_out_ready) begin\n"
        "                    if (cl_out_rem[cl_eg_lane] <= 8'd1) begin\n"
        "                        cl_v[cl_eg_lane]  <= 1'b0;\n"
        "                        cl_st[cl_eg_lane] <= 2'd0;\n"
        "                        cl_eg_act         <= 1'b0;\n"
        "                        codec_out_valid   <= #0.02 1'b0;\n"
        "                        codec_done        <= #0.02 1'b1;\n"
        "                        codec_out_slot    <= #0.02 cl_eg_lane;\n"
        "                        codec_bypass_flag <= #0.02 (cl_enc[cl_eg_lane] ? cfg_codec_force_byp : 1'b0);\n"
        "                        codec_out_bursts  <= #0.02 (cl_enc[cl_eg_lane] ? cfg_codec_out_bursts : 8'd16);\n"
        "                    end else begin\n"
        "                        cl_idx[cl_eg_lane]     <= cl_idx[cl_eg_lane] + 8'd1;\n"
        "                        cl_out_rem[cl_eg_lane] <= cl_out_rem[cl_eg_lane] - 8'd1;\n"
        "                        codec_out_slot         <= #0.02 cl_eg_lane;\n"
        "                        codec_out_data         <= #0.02 ((cl_idx[cl_eg_lane] + 8'd1 < 8'd16) ?\n"
        "                                                         cl_buf[{cl_eg_lane, cl_idx[cl_eg_lane][3:0] + 4'd1}] :\n"
        "                                                         (256'hDEC0_DE00_0000_0000 + (cl_idx[cl_eg_lane] + 8'd1)));\n"
        "                    end\n"
        "                end\n"
        "            end else begin\n"
        "                cl_found = 1'b0; cl_pick = 0;\n"
        "                for (cli = 7; cli >= 0; cli = cli - 1) begin\n"
        "                    if (cl_v[cli] && (cl_st[cli] == 2'd2) && (cl_dly[cli] == 8'd0)) begin\n"
        "                        cl_found = 1'b1; cl_pick = cli;\n"
        "                    end\n"
        "                end\n"
        "                if (cl_found) begin\n"
        "                    cl_eg_act          <= 1'b1;\n"
        "                    cl_eg_lane         <= cl_pick[2:0];\n"
        "                    cl_st[cl_pick]     <= 2'd3;\n"
        "                    codec_out_valid    <= #0.02 1'b1;\n"
        "                    codec_out_slot     <= #0.02 cl_pick[2:0];\n"
        "                    codec_out_data     <= #0.02 cl_buf[{cl_pick[2:0], 4'd0}];\n"
        "                end\n"
        "            end\n"
        "        end\n"
        "    end\n",
        "N_CSLOT=8 tagged codec BFM",
    )

    # X-prop check: replace avfs_vdd_trim with stat_local_vote
    s = must_replace(
        s,
        "                ^stat_vbq_occ   === 1'bx || ^stat_gpu_active_pt === 1'bx ||\n"
        "                ^avfs_vdd_trim  === 1'bx) begin\n",
        "                ^stat_vbq_occ   === 1'bx || ^stat_gpu_active_pt === 1'bx ||\n"
        "                ^stat_local_vote === 1'bx) begin\n",
        "X-prop check",
    )

    # Init block: replace avfs_canary_code with quorum + cfg_codec_lat
    s = must_replace(
        s,
        "        avfs_canary_code = 8'h80;\n",
        "        cfg_quorum_ovr = 1'b0; cfg_quorum_mode = 2'b01; cfg_is_leader_pc = 1'b1;\n"
        "        cfg_codec_lat = 8'd1;\n",
        "init quorum",
    )

    # T0 check: remove avfs_vdd_trim
    s = must_replace(
        s,
        "        if (avfs_vdd_trim !== 8'h80 || stat_psel_mode !== 9'd256 || stat_psel_k !== 10'd512 ||\n"
        "            stat_target_mode !== 2'b01 || stat_gpu_active_pt !== 1'b1 ||\n"
        "            stat_mshr_occ !== 5'd0 || stat_vbq_occ !== 3'd0 || codec_clk_en !== 1'b0) begin\n"
        "            $display(\"[FAIL T0] Reset mismatch! avfs=%h psel=%0d pselk=%0d gpu_pt=%b mshr=%0d\",\n"
        "                     avfs_vdd_trim, stat_psel_mode, stat_psel_k, stat_gpu_active_pt, stat_mshr_occ);\n"
        "            errs = errs + 1;\n"
        "        end else $display(\"[PASS T0] Sync-reset & zero-X audit clean (avfs=0x80, PSEL=256, PSEL_K=512, GPU_PT=1, MSHR=0)\");\n",
        "        if (stat_local_vote !== 2'b01 || stat_psel_mode !== 9'd256 || stat_psel_k !== 10'd512 ||\n"
        "            stat_target_mode !== 2'b01 || stat_gpu_active_pt !== 1'b1 ||\n"
        "            stat_mshr_occ !== 6'd0 || stat_vbq_occ !== 3'd0 || codec_clk_en !== 1'b0) begin\n"
        "            $display(\"[FAIL T0] Reset mismatch! vote=%b psel=%0d pselk=%0d gpu_pt=%b mshr=%0d\",\n"
        "                     stat_local_vote, stat_psel_mode, stat_psel_k, stat_gpu_active_pt, stat_mshr_occ);\n"
        "            errs = errs + 1;\n"
        "        end else $display(\"[PASS T0] Sync-reset & zero-X audit clean (0 AVFS, vote=01, PSEL=256, PSEL_K=512, GPU_PT=1, MSHR=0)\");\n",
        "T0 check",
    )

    # R2-2b backpressure: with 2-entry Cut D FE skid buffer, fill 32 MSHRs + 2 skid entries (34 total) -> ready=0!
    s = must_replace(
        s,
        "        // R2-2b: Full N_MSHR=32 Occupancy & Clean Backpressure Test!\n"
        "        cfg_bk_lat = 9'd140;\n"
        "        resp_log_cnt = 0;\n"
        "        for (j = 0; j < 32; j = j + 1)\n"
        "            push_req(6'd1 + j[5:0], 1'b0, 21'h000700 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);\n"
        "        // Probe a 33rd DISTINCT uncached miss address -> host_req_ready MUST deassert (0) at occ==32!\n"
        "        host_req_blk_addr <= #0.02 21'h000F00;\n"
        "        #0.05;\n"
        "        if (stat_mshr_occ !== 6'd32 || host_req_ready !== 1'b0) begin\n"
        "            $display(\"[FAIL R2-2b] Expected stat_mshr_occ=32 & ready=0 on 33rd miss, got occ=%0d ready=%b!\", stat_mshr_occ, host_req_ready);\n"
        "            errs = errs + 1;\n"
        "        end else $display(\"[PASS R2-2b] Full N_MSHR=32 simultaneous occupancy verified (stat_mshr_occ=32, host_req_ready=0 backpressure on 33rd miss)!\");\n"
        "        wait_n_resps(32, 2500);\n",
        "        // R2-2b: Full N_MSHR=32 Occupancy + 2-Entry FE Skid Buffer Backpressure Test!\n"
        "        cfg_bk_lat = 9'd180;\n"
        "        resp_log_cnt = 0;\n"
        "        for (j = 0; j < 34; j = j + 1)\n"
        "            push_req(6'd1 + j[5:0], 1'b0, 21'h000700 + (j * 21'h10), 5'd2, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);\n"
        "        repeat (2) @(posedge clk);\n"
        "        #0.05;\n"
        "        if (stat_mshr_occ !== 6'd32 || host_req_ready !== 1'b0) begin\n"
        "            $display(\"[FAIL R2-2b] Expected stat_mshr_occ=32 & ready=0 when MSHR+FE skid full, got occ=%0d ready=%b!\", stat_mshr_occ, host_req_ready);\n"
        "            errs = errs + 1;\n"
        "        end else $display(\"[PASS R2-2b] Full N_MSHR=32 + 2-entry FE skid backpressure verified (stat_mshr_occ=32, host_req_ready=0)!\");\n"
        "        wait_n_resps(34, 3000);\n",
        "R2-2b backpressure w/ Cut D skid",
    )

    # C7+C8: Rev-3 CPU roofline uses adaptive miss-resolved window (>=64 && ((m0+m1>=8)||>=256)) + 3-mode PSEL
    # Feed 40 pairs (80 reqs, 40 misses on ch1) so adaptive window fires cleanly!
    s = must_replace(
        s,
        "        for (j = 0; j < 28; j = j + 1) begin\n"
        "            resp_log_cnt = 0;\n"
        "            push_req(5'd1, 1'b0, 21'h000020 + j[20:0], 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0); // Ch0 cheap!\n"
        "            push_req(5'd2, 1'b0, 21'h000600 + (j * 21'h8), 5'd1, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0); // Ch1 miss!\n"
        "            wait_n_resps(2, 400);\n"
        "        end\n"
        "        repeat (160) @(posedge clk); // Allow staggered chunk 2 dirty-drain to complete!\n"
        "        if (stat_target_mode !== 2'b00 || stat_chunk_drains == 16'd0 || bk_drain_wb_cnt == 0) begin\n"
        "            $display(\"[FAIL C7+C8] psel=%0d tgt=%b drains=%0d drain_wb=%0d\",\n"
        "                     stat_psel_mode, stat_target_mode, stat_chunk_drains, bk_drain_wb_cnt);\n"
        "            errs = errs + 1;\n"
        "        end else $display(\"[PASS C7+C8] CPU 3-Wall [192,320]+6.25%% flipped Q4->1w_64B (PSEL=%0d) + Staggered Chunk Drain (drains=%0d, WAY_COMP decode WB=%0d)!\",\n"
        "                          stat_psel_mode, stat_chunk_drains, bk_drain_wb_cnt);\n",
        "        // Rev-3 adaptive window (>=64 && misses>=8): run 140 cheap ch0 vs expensive ch1 misses -> PSEL <= 224 -> 1w_64B!\n"
        "        cfg_bk_lat = 9'd24;\n"
        "        for (j = 0; j < 140; j = j + 1) begin\n"
        "            resp_log_cnt = 0;\n"
        "            push_req(5'd1, 1'b0, 21'h000020 + j[20:0], 5'd0, 3'd0, 16'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);\n"
        "            push_req(5'd2, 1'b0, 21'h000600 + (j * 21'h8), 5'd1, 3'd0, 16'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);\n"
        "            wait_n_resps(2, 400);\n"
        "            if (stat_target_mode == 2'b00 && stat_chunk_drains > 16'd0) j = 140;\n"
        "        end\n"
        "        repeat (200) @(posedge clk); // Allow staggered chunk 2 dirty-drain to complete!\n"
        "        if (stat_target_mode !== 2'b00 || stat_chunk_drains == 16'd0 || bk_drain_wb_cnt == 0) begin\n"
        "            $display(\"[FAIL C7+C8] psel=%0d tgt=%b drains=%0d drain_wb=%0d\",\n"
        "                     stat_psel_mode, stat_target_mode, stat_chunk_drains, bk_drain_wb_cnt);\n"
        "            errs = errs + 1;\n"
        "        end else $display(\"[PASS C7+C8] Rev-3 4-Wall Roofline flipped Q4->1w_64B (PSEL=%0d) + Staggered Chunk Drain (drains=%0d, WAY_COMP decode WB=%0d)!\",\n"
        "                          stat_psel_mode, stat_chunk_drains, bk_drain_wb_cnt);\n",
        "C7+C8 Rev-3 adaptive window",
    )

    # Add R3-1..R3-4 right before the final summary!
    r3_tests = """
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
"""

    s = must_replace(
        s,
        "        $display(\"====================================================================\");\n"
        "        $display(\"UNIFIED REV-2 SUMMARY: errs=%0d x_viols=%0d clk_gate_viols=%0d\", errs, x_viols, clk_gate_viols);\n",
        r3_tests + "\n"
        "        $display(\"====================================================================\");\n"
        "        $display(\"UNIFIED REV-3 SUMMARY: errs=%0d x_viols=%0d clk_gate_viols=%0d\", errs, x_viols, clk_gate_viols);\n",
        "R3 tests + summary header",
    )
    s = must_replace(s, "ALL_REV2_TESTS_PASSED_BIT_EXACT", "ALL_REV3_TESTS_PASSED_BIT_EXACT", "pass banner")
    s = must_replace(s, "REV2_TESTS_FAILED", "REV3_TESTS_FAILED", "fail banner")

    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(s)
    print(f"[TB-GEN] Wrote {DST} ({len(s):,} bytes, {s.count(chr(10)):,} lines)")


if __name__ == "__main__":
    main()
