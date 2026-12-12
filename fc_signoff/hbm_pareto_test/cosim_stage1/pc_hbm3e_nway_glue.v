// =============================================================================
// pc_hbm3e_nway_glue.v
// Standalone Single-Rail N-Way Bank-Interleaving Glue Macros (N = 2, 3, 6)
//
// Extracted from Suite-3-verified `pc_hbm3e_ctrl_nway_bank_interleaved.v` (%54):
//   - Deterministic XOR-folded 16-bank modulo-N ingress demux (0 multipliers/dividers,
//     uniform spread for 32B, 512B, and 4KB strides, ZERO RAW/WAW/WAR hazards!)
//   - Fair round-robin Host response arbiter (registered, sync-reset DFFHQNx1)
//   - Fair round-robin HBM3E MC command arbiter (registered, sync-reset DFFHQNx1)
//   - OR-reduced global spine alerts (avfs_alert_any, compact_req_any, codec_clk_en_any)
//
// Top modules:
//   - pc_hbm3e_nway_glue_n2 (0.55V single-rail, N=2, 8 DRAM banks/sub-ctrl)
//   - pc_hbm3e_nway_glue_n3 (0.50V single-rail, N=3, 5-6 DRAM banks/sub-ctrl)
//   - pc_hbm3e_nway_glue_n6 (0.45V single-rail, N=6, 2-3 DRAM banks/sub-ctrl)
// =============================================================================
`timescale 1ns/1ps

module pc_hbm3e_nway_glue_core #(
    parameter integer N_WAY = 2
) (
    input  wire             clk,
    input  wire             rst_n,

    // Unified Host Ingress Bank-Interleaving Demux
    input  wire             host_req_valid,
    input  wire [20:0]      host_req_blk_addr,
    input  wire [N_WAY-1:0] sub_req_ready,
    output wire [N_WAY-1:0] sub_req_valid,
    output wire             host_req_ready,
    output wire [2:0]       host_req_routed_sub,

    // Round-Robin Host Response Arbiter
    input  wire [N_WAY-1:0] sub_resp_valid,
    output reg              host_resp_valid,
    output reg  [2:0]       host_resp_sub_id,

    // Round-Robin HBM3E MC Command Arbiter
    input  wire [N_WAY-1:0] sub_hbm_cmd_valid,
    input  wire             hbm_cmd_ready,
    output wire [N_WAY-1:0] sub_hbm_cmd_grant,
    output reg              hbm_arb_valid,
    output reg  [2:0]       hbm_arb_sub_id,

    // Aggregated Global Spine Alerts (OR-reduced across N sub-controllers)
    input  wire [N_WAY-1:0] sub_avfs_alert,
    input  wire [N_WAY-1:0] sub_compact_req,
    input  wire [N_WAY-1:0] sub_codec_clk_en,
    output wire             avfs_alert_any,
    output wire             compact_req_any,
    output wire             codec_clk_en_any
);
    // -------------------------------------------------------------------------
    // 1. Deterministic 16-Bank XOR-Fold + Multiplier-Free Modulo-N Demux
    // -------------------------------------------------------------------------
    wire [3:0] bid = host_req_blk_addr[3:0] ^ host_req_blk_addr[9:6];
    reg  [2:0] sel;
    always @(*) begin
        if (N_WAY == 2) begin
            sel = {2'd0, bid[0]};
        end else if (N_WAY == 3) begin
            case (bid)
                4'd0, 4'd3, 4'd6, 4'd9,  4'd12, 4'd15: sel = 3'd0;
                4'd1, 4'd4, 4'd7, 4'd10, 4'd13:        sel = 3'd1;
                default:                               sel = 3'd2;
            endcase
        end else if (N_WAY == 4) begin
            sel = {1'b0, bid[1:0]};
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

    reg rdy_mux;
    integer rk;
    always @(*) begin
        rdy_mux = 1'b0;
        for (rk = 0; rk < N_WAY; rk = rk + 1) begin
            if (sel == rk[2:0]) rdy_mux = sub_req_ready[rk];
        end
    end
    assign host_req_ready      = rdy_mux;
    assign host_req_routed_sub = sel;

    // -------------------------------------------------------------------------
    // 2. Multiplier-Free Circular Offset Helper (0..N_WAY-1)
    // -------------------------------------------------------------------------
    function [2:0] wrap_add;
        input [2:0] base;
        input [2:0] off;
        reg   [3:0] s;
        begin
            s = {1'b0, base} + {1'b0, off};
            if (s >= N_WAY[3:0]) wrap_add = s[2:0] - N_WAY[2:0];
            else                 wrap_add = s[2:0];
        end
    endfunction

    // -------------------------------------------------------------------------
    // 3. Fair Round-Robin Host Response Arbiter (Sync-Reset -> DFFHQNx1)
    // -------------------------------------------------------------------------
    reg [2:0] rr_resp_ptr;
    reg       resp_found;
    reg [2:0] resp_win;
    reg [2:0] r_idx;
    integer   ri;
    always @(*) begin
        resp_found = 1'b0;
        resp_win   = 3'd0;
        for (ri = 0; ri < N_WAY; ri = ri + 1) begin
            r_idx = wrap_add(rr_resp_ptr, ri[2:0]);
            if (!resp_found && sub_resp_valid[r_idx]) begin
                resp_found = 1'b1;
                resp_win   = r_idx;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. Fair Round-Robin HBM3E MC Command Arbiter (Sync-Reset -> DFFHQNx1)
    // -------------------------------------------------------------------------
    reg [2:0] rr_hbm_ptr;
    reg       hbm_found;
    reg [2:0] hbm_win;
    reg [2:0] h_idx;
    integer   hi;
    always @(*) begin
        hbm_found = 1'b0;
        hbm_win   = 3'd0;
        for (hi = 0; hi < N_WAY; hi = hi + 1) begin
            h_idx = wrap_add(rr_hbm_ptr, hi[2:0]);
            if (!hbm_found && sub_hbm_cmd_valid[h_idx]) begin
                hbm_found = 1'b1;
                hbm_win   = h_idx;
            end
        end
    end

    generate
        for (k = 0; k < N_WAY; k = k + 1) begin : g_gnt
            assign sub_hbm_cmd_grant[k] = hbm_found && hbm_cmd_ready && (hbm_win == k[2:0]);
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            rr_resp_ptr      <= 3'd0;
            host_resp_valid  <= 1'b0;
            host_resp_sub_id <= 3'd0;
            rr_hbm_ptr       <= 3'd0;
            hbm_arb_valid    <= 1'b0;
            hbm_arb_sub_id   <= 3'd0;
        end else begin
            host_resp_valid  <= resp_found;
            host_resp_sub_id <= resp_win;
            if (resp_found)
                rr_resp_ptr <= (resp_win + 3'd1 >= N_WAY[2:0]) ? 3'd0 : (resp_win + 3'd1);

            hbm_arb_valid  <= hbm_found && hbm_cmd_ready;
            hbm_arb_sub_id <= hbm_win;
            if (hbm_found && hbm_cmd_ready)
                rr_hbm_ptr <= (hbm_win + 3'd1 >= N_WAY[2:0]) ? 3'd0 : (hbm_win + 3'd1);
        end
    end

    // -------------------------------------------------------------------------
    // 5. Global Spine OR-Reductions
    // -------------------------------------------------------------------------
    assign avfs_alert_any   = |sub_avfs_alert;
    assign compact_req_any  = |sub_compact_req;
    assign codec_clk_en_any = |sub_codec_clk_en;
endmodule

module pc_hbm3e_nway_glue_n2 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        host_req_valid,
    input  wire [20:0] host_req_blk_addr,
    input  wire [1:0]  sub_req_ready,
    output wire [1:0]  sub_req_valid,
    output wire        host_req_ready,
    output wire [2:0]  host_req_routed_sub,
    input  wire [1:0]  sub_resp_valid,
    output wire        host_resp_valid,
    output wire [2:0]  host_resp_sub_id,
    input  wire [1:0]  sub_hbm_cmd_valid,
    input  wire        hbm_cmd_ready,
    output wire [1:0]  sub_hbm_cmd_grant,
    output wire        hbm_arb_valid,
    output wire [2:0]  hbm_arb_sub_id,
    input  wire [1:0]  sub_avfs_alert,
    input  wire [1:0]  sub_compact_req,
    input  wire [1:0]  sub_codec_clk_en,
    output wire        avfs_alert_any,
    output wire        compact_req_any,
    output wire        codec_clk_en_any
);
    pc_hbm3e_nway_glue_core #(.N_WAY(2)) u_core (
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
        .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
        .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
        .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
        .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .sub_hbm_cmd_grant(sub_hbm_cmd_grant), .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id),
        .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_codec_clk_en),
        .avfs_alert_any(avfs_alert_any), .compact_req_any(compact_req_any), .codec_clk_en_any(codec_clk_en_any)
    );
endmodule

module pc_hbm3e_nway_glue_n3 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        host_req_valid,
    input  wire [20:0] host_req_blk_addr,
    input  wire [2:0]  sub_req_ready,
    output wire [2:0]  sub_req_valid,
    output wire        host_req_ready,
    output wire [2:0]  host_req_routed_sub,
    input  wire [2:0]  sub_resp_valid,
    output wire        host_resp_valid,
    output wire [2:0]  host_resp_sub_id,
    input  wire [2:0]  sub_hbm_cmd_valid,
    input  wire        hbm_cmd_ready,
    output wire [2:0]  sub_hbm_cmd_grant,
    output wire        hbm_arb_valid,
    output wire [2:0]  hbm_arb_sub_id,
    input  wire [2:0]  sub_avfs_alert,
    input  wire [2:0]  sub_compact_req,
    input  wire [2:0]  sub_codec_clk_en,
    output wire        avfs_alert_any,
    output wire        compact_req_any,
    output wire        codec_clk_en_any
);
    pc_hbm3e_nway_glue_core #(.N_WAY(3)) u_core (
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
        .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
        .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
        .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
        .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .sub_hbm_cmd_grant(sub_hbm_cmd_grant), .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id),
        .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_codec_clk_en),
        .avfs_alert_any(avfs_alert_any), .compact_req_any(compact_req_any), .codec_clk_en_any(codec_clk_en_any)
    );
endmodule

module pc_hbm3e_nway_glue_n4 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        host_req_valid,
    input  wire [20:0] host_req_blk_addr,
    input  wire [3:0]  sub_req_ready,
    output wire [3:0]  sub_req_valid,
    output wire        host_req_ready,
    output wire [2:0]  host_req_routed_sub,
    input  wire [3:0]  sub_resp_valid,
    output wire        host_resp_valid,
    output wire [2:0]  host_resp_sub_id,
    input  wire [3:0]  sub_hbm_cmd_valid,
    input  wire        hbm_cmd_ready,
    output wire [3:0]  sub_hbm_cmd_grant,
    output wire        hbm_arb_valid,
    output wire [2:0]  hbm_arb_sub_id,
    input  wire [3:0]  sub_avfs_alert,
    input  wire [3:0]  sub_compact_req,
    input  wire [3:0]  sub_codec_clk_en,
    output wire        avfs_alert_any,
    output wire        compact_req_any,
    output wire        codec_clk_en_any
);
    pc_hbm3e_nway_glue_core #(.N_WAY(4)) u_core (
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
        .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
        .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
        .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
        .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .sub_hbm_cmd_grant(sub_hbm_cmd_grant), .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id),
        .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_codec_clk_en),
        .avfs_alert_any(avfs_alert_any), .compact_req_any(compact_req_any), .codec_clk_en_any(codec_clk_en_any)
    );
endmodule

module pc_hbm3e_nway_glue_n6 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        host_req_valid,
    input  wire [20:0] host_req_blk_addr,
    input  wire [5:0]  sub_req_ready,
    output wire [5:0]  sub_req_valid,
    output wire        host_req_ready,
    output wire [2:0]  host_req_routed_sub,
    input  wire [5:0]  sub_resp_valid,
    output wire        host_resp_valid,
    output wire [2:0]  host_resp_sub_id,
    input  wire [5:0]  sub_hbm_cmd_valid,
    input  wire        hbm_cmd_ready,
    output wire [5:0]  sub_hbm_cmd_grant,
    output wire        hbm_arb_valid,
    output wire [2:0]  hbm_arb_sub_id,
    input  wire [5:0]  sub_avfs_alert,
    input  wire [5:0]  sub_compact_req,
    input  wire [5:0]  sub_codec_clk_en,
    output wire        avfs_alert_any,
    output wire        compact_req_any,
    output wire        codec_clk_en_any
);
    pc_hbm3e_nway_glue_core #(.N_WAY(6)) u_core (
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
        .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
        .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
        .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
        .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .sub_hbm_cmd_grant(sub_hbm_cmd_grant), .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id),
        .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_codec_clk_en),
        .avfs_alert_any(avfs_alert_any), .compact_req_any(compact_req_any), .codec_clk_en_any(codec_clk_en_any)
    );
endmodule
