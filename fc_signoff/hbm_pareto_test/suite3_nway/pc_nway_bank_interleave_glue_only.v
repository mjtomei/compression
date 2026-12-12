`timescale 1ns/1ps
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
