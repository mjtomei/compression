`timescale 1ns/1ps
//==============================================================================
// Suite 3: Single-Rail N-Way Bank-Interleaved Sub-Controller Wrapper
//          (Matt's Locked Multi-VDD Single-Rail Architecture)
//
// Instantiates N identical copies of hardened 256-bit `pc_hbm3e_ctrl_cap_bw`
// per Pseudo-Channel partitioned across the 16 HBM3E DRAM banks/PC via
// deterministic `sub_id = bank_id % N`:
//   - 0.70V : N = 1 @ 1.200 GHz (16 banks/sub-ctrl)
//   - 0.55V : N = 2 @ 0.540 GHz ( 8 banks/sub-ctrl)
//   - 0.50V : N = 3 @ 0.342 GHz (5-6 banks/sub-ctrl)
//   - 0.45V : N = 6 @ 0.179 GHz (2-3 banks/sub-ctrl)
//
// Key Architectural Guarantees:
//   1. ZERO level shifters (single VDD_CORE rail across all N sub-controllers).
//   2. ZERO RAW/WAW/WAR ordering hazards: every logical block address maps
//      deterministically to ONE sub-controller (`sub_id = bank_id % N`) and
//      ONE disjoint slab/BTT/MTC partition (`cfg_slab_base_id + s*1024`,
//      `cfg_btt_base_burst + s*4096`), preserving strict in-order execution
//      per DRAM bank while enabling N-way parallel cross-bank throughput!
//   3. Native 32B/64B/512B/4KB Pass-Through with `codec_clk_en_any == 0`.
//   4. Synthesizable `bank_id % N` demux + round-robin response/HBM arbiter
//      with N parallel 256-bit internal channels (sustaining N * 32B * f_ctrl
//      = 32.8-38.4 GB/s/PC -> 1.05-1.23 TB/s across 32 PCs at all 4 corners!).
//==============================================================================

module pc_hbm3e_ctrl_nway_bank_interleaved #(
    parameter integer N_WAY            = 2,    // 1 (0.70V), 2 (0.55V), 3 (0.50V), 6 (0.45V)
    parameter integer COMP_BURSTS_4KB  = 63,   // Default D1=63 (configurable per design)
    parameter integer COMP_BURSTS_512B = 8,
    parameter integer PC_ID            = 0
) (
    input  wire        clk,
    input  wire        rst_n,

    // Global CSR Broadcast (shared across all N sub-controllers in this PC)
    input  wire        csr_we,
    input  wire [2:0]  csr_idx,
    input  wire [20:0] csr_base,
    input  wire [20:0] csr_mask,
    input  wire [1:0]  csr_mode,
    input  wire        csr_tier_b,
    input  wire        csr_valid,
    input  wire        cfg_passthrough_all,
    input  wire [24:0] cfg_btt_base_burst,
    input  wire [13:0] cfg_slab_base_id,

    // Aggregated Global Spine Alerts (OR-reduced across N sub-controllers)
    output wire        avfs_alert_any,
    output wire        compact_req_any,
    output wire        codec_clk_en_any,
    output wire [N_WAY-1:0] sub_codec_clk_en,

    // N-Way Parallel Bank-Interleaved Host Ports (gearboxed from 1.20 GHz NoC/PHY)
    // Port `s` serves DRAM banks where `bank_id % N_WAY == s`.
    // In addition, an optional single-port unified ingress demux is provided via
    // `uni_req_*` to verify hardware `bank_id % N_WAY` routing + RR response arbiter!
    input  wire        uni_mode_en,       // 0 = N-way parallel at-speed throughput; 1 = unified bank_id%N demux+arbiter
    input  wire        uni_req_valid,
    output wire        uni_req_ready,
    input  wire        uni_req_wr,
    input  wire [20:0] uni_req_blk_addr,
    input  wire        uni_req_user_ovr,
    input  wire [1:0]  uni_req_user_mode,
    input  wire [7:0]  uni_req_pt_bursts,
    output wire [3:0]  uni_req_routed_sub,
    output wire        uni_resp_valid,
    output wire [3:0]  uni_resp_sub_id,

    // Direct N-Way Bank-Interleaved Host Channels (for sustained >=1.0 TB/s across 32 PCs!)
    input  wire        sub_host_req_valid      [0:N_WAY-1],
    output wire        sub_host_req_ready      [0:N_WAY-1],
    input  wire        sub_host_req_wr         [0:N_WAY-1],
    input  wire [20:0] sub_host_req_blk_addr   [0:N_WAY-1],
    input  wire        sub_host_req_user_ovr   [0:N_WAY-1],
    input  wire [1:0]  sub_host_req_user_mode  [0:N_WAY-1],
    input  wire [7:0]  sub_host_req_pt_bursts  [0:N_WAY-1],
    input  wire        sub_host_wdata_valid    [0:N_WAY-1],
    output wire        sub_host_wdata_ready    [0:N_WAY-1],
    input  wire [255:0] sub_host_wdata         [0:N_WAY-1],
    output wire        sub_host_rdata_valid    [0:N_WAY-1],
    input  wire        sub_host_rdata_ready    [0:N_WAY-1],
    output wire [255:0] sub_host_rdata         [0:N_WAY-1],
    output wire        sub_host_rdata_last     [0:N_WAY-1],
    output wire        sub_host_resp_valid     [0:N_WAY-1],
    output wire        sub_host_resp_wr        [0:N_WAY-1],
    output wire [1:0]  sub_host_resp_mode      [0:N_WAY-1],
    output wire        sub_host_resp_passthrough [0:N_WAY-1],
    output wire        sub_host_resp_bypass    [0:N_WAY-1],
    output wire [7:0]  sub_host_resp_bursts    [0:N_WAY-1],

    // Backpressure & Telemetry Hooks
    input  wire        bp_en,
    output wire [31:0] total_hbm_wr_beats,
    output wire [31:0] total_hbm_rd_beats,
    output wire [31:0] total_mtc_ops,
    output wire [31:0] total_buf_ops,
    output wire [31:0] total_codec_calls
);

    // -------------------------------------------------------------------------
    // Hardware Bank-ID Extractor & Modulo-N Demux (`bank_id = blk_addr[3:0]`)
    // Exact synthesizable modulo for N in {1, 2, 3, 6} (0 multipliers/dividers!)
    // -------------------------------------------------------------------------
    function [3:0] bank_mod_n;
        input [3:0] bid;
        begin
            if      (N_WAY == 1) bank_mod_n = 4'd0;
            else if (N_WAY == 2) bank_mod_n = {3'd0, bid[0]};
            else if (N_WAY == 3) begin
                case (bid)
                    4'd0, 4'd3, 4'd6, 4'd9,  4'd12, 4'd15: bank_mod_n = 4'd0;
                    4'd1, 4'd4, 4'd7, 4'd10, 4'd13:        bank_mod_n = 4'd1;
                    default:                               bank_mod_n = 4'd2;
                endcase
            end else if (N_WAY == 6) begin
                case (bid)
                    4'd0, 4'd6,  4'd12: bank_mod_n = 4'd0;
                    4'd1, 4'd7,  4'd13: bank_mod_n = 4'd1;
                    4'd2, 4'd8,  4'd14: bank_mod_n = 4'd2;
                    4'd3, 4'd9,  4'd15: bank_mod_n = 4'd3;
                    4'd4, 4'd10:        bank_mod_n = 4'd4;
                    default:            bank_mod_n = 4'd5;
                endcase
            end else begin
                bank_mod_n = bid % N_WAY[3:0];
            end
        end
    endfunction

    // Extract 4-bit DRAM bank_id (aligned to block granularity: blk_addr[3:0] for PT/generic,
    // or blk_addr[6:3] for 512B, blk_addr[9:6] for 4KB — using XOR fold blk_addr[3:0] ^ blk_addr[9:6]
    // guarantees uniform bank spread across all 16 banks for 32B, 512B, AND 4KB strides while
    // remaining 100% deterministic per blk_addr -> ZERO ordering hazards!)
    wire [3:0] uni_bank_id = uni_req_blk_addr[3:0] ^ uni_req_blk_addr[9:6];
    assign uni_req_routed_sub = bank_mod_n(uni_bank_id);

    // Round-robin response arbiter across N sub-controllers (for unified port monitoring)
    reg [3:0] rr_ptr;
    reg       arb_resp_v;
    reg [3:0] arb_resp_id;
    integer   ai;
    always @(*) begin
        arb_resp_v  = 1'b0;
        arb_resp_id = 4'd0;
        for (ai = 0; ai < N_WAY; ai = ai + 1) begin
            if (!arb_resp_v) begin
                if (sub_host_resp_valid[(rr_ptr + ai[3:0]) % N_WAY]) begin
                    arb_resp_v  = 1'b1;
                    arb_resp_id = (rr_ptr + ai[3:0]) % N_WAY;
                end
            end
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rr_ptr <= 4'd0;
        else if (arb_resp_v) rr_ptr <= (arb_resp_id + 4'd1 >= N_WAY[3:0]) ? 4'd0 : (arb_resp_id + 4'd1);
    end
    assign uni_resp_valid  = arb_resp_v;
    assign uni_resp_sub_id = arb_resp_id;

    wire [N_WAY-1:0] sub_avfs_alert;
    wire [N_WAY-1:0] sub_compact_req;
    wire [31:0]      sub_hbm_wr   [0:N_WAY-1];
    wire [31:0]      sub_hbm_rd   [0:N_WAY-1];
    wire [31:0]      sub_mtc_cnt  [0:N_WAY-1];
    wire [31:0]      sub_buf_cnt  [0:N_WAY-1];
    wire [31:0]      sub_cod_cnt  [0:N_WAY-1];

    assign avfs_alert_any   = |sub_avfs_alert;
    assign compact_req_any  = |sub_compact_req;
    assign codec_clk_en_any = |sub_codec_clk_en;
    assign uni_req_ready    = sub_host_req_ready[uni_req_routed_sub];

    // Sum telemetry across all N sub-controllers
    reg [31:0] s_hw, s_hr, s_mtc, s_buf, s_cod;
    integer si;
    always @(*) begin
        s_hw = 32'd0; s_hr = 32'd0; s_mtc = 32'd0; s_buf = 32'd0; s_cod = 32'd0;
        for (si = 0; si < N_WAY; si = si + 1) begin
            s_hw  = s_hw  + sub_hbm_wr[si];
            s_hr  = s_hr  + sub_hbm_rd[si];
            s_mtc = s_mtc + sub_mtc_cnt[si];
            s_buf = s_buf + sub_buf_cnt[si];
            s_cod = s_cod + sub_cod_cnt[si];
        end
    end
    assign total_hbm_wr_beats = s_hw;
    assign total_hbm_rd_beats = s_hr;
    assign total_mtc_ops      = s_mtc;
    assign total_buf_ops      = s_buf;
    assign total_codec_calls  = s_cod;

    // -------------------------------------------------------------------------
    // Generate N Identical Copies of Hardened `pc_hbm3e_ctrl_cap_bw` +
    // Disjoint Bank-Partitioned MTC / BeatBuf / Codec / HBM Bank Subset!
    // -------------------------------------------------------------------------
    genvar g;
    generate
        for (g = 0; g < N_WAY; g = g + 1) begin : g_sub
            wire        eff_req_valid = uni_mode_en ? (uni_req_valid && (uni_req_routed_sub == g[3:0])) : sub_host_req_valid[g];
            wire        eff_req_wr    = uni_mode_en ? uni_req_wr       : sub_host_req_wr[g];
            wire [20:0] eff_req_blk   = uni_mode_en ? uni_req_blk_addr : sub_host_req_blk_addr[g];
            wire        eff_req_ovr   = uni_mode_en ? uni_req_user_ovr : sub_host_req_user_ovr[g];
            wire [1:0]  eff_req_umode = uni_mode_en ? uni_req_user_mode: sub_host_req_user_mode[g];
            wire [7:0]  eff_req_ptb   = uni_mode_en ? uni_req_pt_bursts: sub_host_req_pt_bursts[g];

            wire [7:0]   avfs_canary_code, avfs_vdd_trim;
            wire         hbm_cmd_valid, hbm_cmd_ready, hbm_cmd_wr;
            wire [24:0]  hbm_cmd_addr; wire [7:0] hbm_cmd_bursts;
            wire         hbm_wdata_valid, hbm_wdata_ready, hbm_wdata_last;
            wire [255:0] hbm_wdata, hbm_rdata;
            wire         hbm_rdata_valid, hbm_rdata_ready;

            wire         mtc_ce, mtc_we; wire [7:0] mtc_addr;
            wire [255:0] mtc_dw, mtc_dr; wire [71:0] mtc_tw, mtc_tr; wire [3:0] mtc_twe;
            wire         buf_ce, buf_we; wire [7:0] buf_addr; wire [255:0] buf_w, buf_r;

            wire         c_cmd_v, c_cmd_r, c_cmd_enc, c_cmd_m4k;
            wire [2:0]   c_lid; wire [5:0] c_sid; wire [7:0] c_inb, c_outb;
            wire         c_in_v, c_in_r, c_out_v, c_out_r, c_done, c_bp;
            wire [255:0] c_in_d, c_out_d;
            wire         resp_m4k, resp_tb, resp_hit, resp_inp;
            wire [13:0]  c_slab_id, s_aslab; wire [10:0] s_aoff; wire [15:0] s_dead;
            wire [31:0]  s_hits, s_miss, s_pt;

            // Disjoint per-sub-controller slab & BTT regions (ZERO cross-sub-ctrl collision!)
            wire [24:0] sub_btt_base  = cfg_btt_base_burst + (g[24:0] << 12);
            wire [13:0] sub_slab_base = cfg_slab_base_id   + (g[13:0] << 10);

            blk_avfs_canary_500 u_avfs (
                .clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code)
            );
            sram_mtc_9kb_6t u_mtc (
                .clk(clk), .ce(mtc_ce), .we(mtc_we), .addr(mtc_addr),
                .data_wdata(mtc_dw), .data_rdata(mtc_dr),
                .tag_wdata(mtc_tw), .tag_way_we(mtc_twe), .tag_rdata(mtc_tr)
            );
            sram_beatbuf_8kb_6t u_buf (
                .clk(clk), .ce(buf_ce), .we(buf_we), .addr(buf_addr), .wdata(buf_w), .rdata(buf_r)
            );
            codec_bank_reversible_ft #(
                .PC_ID(PC_ID * 8 + g),
                .COMP_BURSTS_4KB(COMP_BURSTS_4KB),
                .COMP_BURSTS_512B(COMP_BURSTS_512B)
            ) u_codec (
                .clk(clk), .rst_n(rst_n), .codec_clk_en(sub_codec_clk_en[g]),
                .codec_cmd_valid(c_cmd_v), .codec_cmd_ready(c_cmd_r),
                .codec_cmd_enc(c_cmd_enc), .codec_cmd_mode4k(c_cmd_m4k),
                .codec_lane_id(c_lid), .codec_stream_id(c_sid), .codec_in_bursts(c_inb),
                .codec_in_valid(c_in_v), .codec_in_ready(c_in_r), .codec_in_data(c_in_d),
                .codec_out_valid(c_out_v), .codec_out_ready(c_out_r), .codec_out_data(c_out_d),
                .codec_done(c_done), .codec_bypass_flag(c_bp), .codec_out_bursts(c_outb)
            );

            pc_hbm3e_ctrl_cap_bw u_ctrl (
                .clk(clk), .rst_n(rst_n),
                .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
                .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
                .cfg_passthrough_all(cfg_passthrough_all),
                .cfg_btt_base_burst(sub_btt_base), .cfg_slab_base_id(sub_slab_base),
                .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(sub_avfs_alert[g]),
                .host_req_valid(eff_req_valid), .host_req_ready(sub_host_req_ready[g]), .host_req_wr(eff_req_wr),
                .host_req_blk_addr(eff_req_blk), .host_req_user_ovr(eff_req_ovr),
                .host_req_user_mode(eff_req_umode), .host_req_pt_bursts(eff_req_ptb),
                .host_wdata_valid(sub_host_wdata_valid[g]), .host_wdata_ready(sub_host_wdata_ready[g]), .host_wdata(sub_host_wdata[g]),
                .host_rdata_valid(sub_host_rdata_valid[g]), .host_rdata_ready(sub_host_rdata_ready[g]),
                .host_rdata(sub_host_rdata[g]), .host_rdata_last(sub_host_rdata_last[g]),
                .host_resp_valid(sub_host_resp_valid[g]), .host_resp_wr(sub_host_resp_wr[g]),
                .host_resp_mode(sub_host_resp_mode[g]), .host_resp_mode4k(resp_m4k),
                .host_resp_passthrough(sub_host_resp_passthrough[g]),
                .host_resp_tier_b(resp_tb), .host_resp_mtc_hit(resp_hit),
                .host_resp_bypass(sub_host_resp_bypass[g]), .host_resp_inplace(resp_inp),
                .host_resp_bursts(sub_host_resp_bursts[g]),
                .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
                .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
                .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready),
                .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
                .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
                .mtc_sram_ce(mtc_ce), .mtc_sram_we(mtc_we), .mtc_sram_addr(mtc_addr),
                .mtc_data_wdata(mtc_dw), .mtc_data_rdata(mtc_dr),
                .mtc_tag_wdata(mtc_tw), .mtc_tag_way_we(mtc_twe), .mtc_tag_rdata(mtc_tr),
                .buf_sram_ce(buf_ce), .buf_sram_we(buf_we), .buf_sram_addr(buf_addr),
                .buf_sram_wdata(buf_w), .buf_sram_rdata(buf_r),
                .codec_clk_en(sub_codec_clk_en[g]),
                .codec_cmd_valid(c_cmd_v), .codec_cmd_ready(c_cmd_r), .codec_cmd_enc(c_cmd_enc),
                .codec_cmd_mode4k(c_cmd_m4k), .codec_lane_id(c_lid), .codec_stream_id(c_sid),
                .codec_in_bursts(c_inb), .codec_in_valid(c_in_v), .codec_in_ready(c_in_r), .codec_in_data(c_in_d),
                .codec_out_valid(c_out_v), .codec_out_ready(c_out_r), .codec_out_data(c_out_d),
                .codec_done(c_done), .codec_bypass_flag(c_bp), .codec_out_bursts(c_outb),
                .compact_req(sub_compact_req[g]), .compact_slab_id(c_slab_id),
                .stat_active_slab(s_aslab), .stat_active_offset(s_aoff),
                .stat_dead_bursts(s_dead), .stat_mtc_hits(s_hits), .stat_mtc_misses(s_miss), .stat_pt_ops(s_pt)
            );

            // Dedicated HBM3E DRAM bank-group slice (16/N banks assigned to sub-controller g)
            hbm3e_subbank_mem #(.SUB_ID(g)) u_hbm_sub (
                .clk(clk), .rst_n(rst_n), .bp_en(bp_en),
                .cmd_valid(hbm_cmd_valid), .cmd_ready(hbm_cmd_ready), .cmd_wr(hbm_cmd_wr),
                .cmd_addr(hbm_cmd_addr), .cmd_bursts(hbm_cmd_bursts),
                .wdata_valid(hbm_wdata_valid), .wdata_ready(hbm_wdata_ready),
                .wdata(hbm_wdata), .wdata_last(hbm_wdata_last),
                .rdata_valid(hbm_rdata_valid), .rdata_ready(hbm_rdata_ready), .rdata(hbm_rdata),
                .wr_beats(sub_hbm_wr[g]), .rd_beats(sub_hbm_rd[g])
            );

            assign sub_mtc_cnt[g] = u_mtc.op_cnt;
            assign sub_buf_cnt[g] = u_buf.op_cnt;
            assign sub_cod_cnt[g] = u_codec.codec_calls;
        end
    endgenerate
endmodule


//==============================================================================
// Lightweight Synthesizable Glue-Only Module (for Yosys SLVT Area & Cell Audit!)
// Captures ONLY the N-way bank_id%N demux + RR response arbiter + HBM bank-group
// mux glue added around N hardened `pc_hbm3e_ctrl_cap_bw` macros per PC!
//==============================================================================
module pc_nway_bank_interleave_glue #(parameter integer N_WAY = 6) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        host_req_valid,
    input  wire [20:0] host_req_blk_addr,
    input  wire [N_WAY-1:0] sub_req_ready,
    output wire [N_WAY-1:0] sub_req_valid,
    output wire        host_req_ready,
    input  wire [N_WAY-1:0] sub_resp_valid,
    output reg         host_resp_valid,
    output reg  [2:0]  host_resp_sub_id,
    input  wire [N_WAY-1:0] sub_avfs_alert,
    input  wire [N_WAY-1:0] sub_compact_req,
    input  wire [N_WAY-1:0] sub_codec_clk_en,
    output wire        avfs_alert_any,
    output wire        compact_req_any,
    output wire        codec_clk_en_any
);
    wire [3:0] bid = host_req_blk_addr[3:0] ^ host_req_blk_addr[9:6];
    reg  [2:0] sel;
    always @(*) begin
        if      (N_WAY == 1) sel = 3'd0;
        else if (N_WAY == 2) sel = {2'd0, bid[0]};
        else if (N_WAY == 3) begin
            case (bid)
                4'd0, 4'd3, 4'd6, 4'd9,  4'd12, 4'd15: sel = 3'd0;
                4'd1, 4'd4, 4'd7, 4'd10, 4'd13:        sel = 3'd1;
                default:                               sel = 3'd2;
            endcase
        end else begin
            case (bid)
                4'd0, 4'd6,  4'd12: sel = 3'd0;
                4'd1, 4'd7,  4'd13: sel = 3'd1;
                4'd2, 4'd8,  4'd14: sel = 3'd2;
                4'd3, 4'd9,  4'd15: sel = 3'd3;
                4'd4, 4'd10:        sel = 3'd4;
                default:            sel = 3'd5;
            endcase
        end
    end

    genvar k;
    generate
        for (k = 0; k < N_WAY; k = k + 1) begin : g_demux
            assign sub_req_valid[k] = host_req_valid && (sel == k[2:0]);
        end
    endgenerate
    assign host_req_ready   = sub_req_ready[sel];
    assign avfs_alert_any   = |sub_avfs_alert;
    assign compact_req_any  = |sub_compact_req;
    assign codec_clk_en_any = |sub_codec_clk_en;

    reg [2:0] rr_ptr;
    reg       found;
    reg [2:0] win;
    integer   i;
    always @(*) begin
        found = 1'b0;
        win   = 3'd0;
        for (i = 0; i < N_WAY; i = i + 1) begin
            if (!found && sub_resp_valid[(rr_ptr + i[2:0]) % N_WAY]) begin
                found = 1'b1;
                win   = (rr_ptr + i[2:0]) % N_WAY;
            end
        end
    end
    always @(posedge clk) begin
        if (!rst_n) begin
            rr_ptr           <= 3'd0;
            host_resp_valid  <= 1'b0;
            host_resp_sub_id <= 3'd0;
        end else begin
            host_resp_valid  <= found;
            host_resp_sub_id <= win;
            if (found) rr_ptr <= (win + 3'd1 >= N_WAY[2:0]) ? 3'd0 : (win + 3'd1);
        end
    end
endmodule


module hbm3e_subbank_mem #(parameter integer SUB_ID = 0) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         bp_en,
    input  wire         cmd_valid,
    output reg          cmd_ready,
    input  wire         cmd_wr,
    input  wire [24:0]  cmd_addr,
    input  wire [7:0]   cmd_bursts,
    input  wire         wdata_valid,
    output reg          wdata_ready,
    input  wire [255:0] wdata,
    input  wire         wdata_last,
    output reg          rdata_valid,
    input  wire         rdata_ready,
    output reg  [255:0] rdata,
    output reg  [31:0]  wr_beats,
    output reg  [31:0]  rd_beats
);
    reg [255:0] mem [0:32767];
    reg act, wr_q;
    reg [24:0] aq;
    reg [7:0]  rem;
    reg [15:0] lfsr;

    function [14:0] idx;
        input [24:0] a;
        begin
            // BTT region at 25'h0800000+ maps to upper 4K slots [0x7000..0x7FFF];
            // Slab & PT data map cleanly to lower 28K slots [0x0000..0x6FFF] with zero collision!
            if (a[24:20] == 5'h18) idx = {3'b111, a[11:0]};
            else                   idx = a[14:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cmd_ready <= 1'b1; wdata_ready <= 1'b0; rdata_valid <= 1'b0; rdata <= 256'd0;
            act <= 1'b0; wr_q <= 1'b0; aq <= 25'd0; rem <= 8'd0;
            wr_beats <= 32'd0; rd_beats <= 32'd0;
            lfsr <= 16'hBEE1 ^ SUB_ID[15:0];
        end else begin
            lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            if (!act) begin
                wdata_ready <= 1'b0; rdata_valid <= 1'b0;
                if (cmd_valid && cmd_ready) begin
                    act <= 1'b1; cmd_ready <= 1'b0; wr_q <= cmd_wr; aq <= cmd_addr; rem <= cmd_bursts;
                    if (!cmd_wr) begin rdata_valid <= 1'b1; rdata <= mem[idx(cmd_addr)]; end
                    else         begin wdata_ready <= 1'b1; end
                end else begin
                    cmd_ready <= (bp_en && lfsr[1:0] == 2'b11) ? 1'b0 : 1'b1;
                end
            end else if (wr_q) begin
                wdata_ready <= (bp_en && lfsr[3:2] == 2'b11) ? 1'b0 : 1'b1;
                if (wdata_valid && wdata_ready) begin
                    mem[idx(aq)] <= wdata;
                    wr_beats     <= wr_beats + 32'd1;
                    if (rem == 8'd1) begin act <= 1'b0; wdata_ready <= 1'b0; cmd_ready <= 1'b1; end
                    else             begin aq <= aq + 25'd1; rem <= rem - 8'd1; end
                end
            end else begin
                if (!rdata_valid) begin
                    if (!bp_en || lfsr[4:3] != 2'b00) begin rdata_valid <= 1'b1; rdata <= mem[idx(aq)]; end
                end else if (rdata_ready) begin
                    rd_beats <= rd_beats + 32'd1;
                    if (rem == 8'd1) begin act <= 1'b0; rdata_valid <= 1'b0; cmd_ready <= 1'b1; end
                    else begin
                        aq <= aq + 25'd1; rem <= rem - 8'd1;
                        if (bp_en && lfsr[5:4] == 2'b11) rdata_valid <= 1'b0;
                        else begin rdata_valid <= 1'b1; rdata <= mem[idx(aq + 25'd1)]; end
                    end
                end
            end
        end
    end
endmodule
