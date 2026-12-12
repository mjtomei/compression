// =============================================================================
// ROM_EMB_288_behav.v — Behavioral Model for Hardened ASAP7 7nm Via-ROM (V1-Programmed)
// Exact Payload: 750096 bits (10441 x 72b unified words) from zybo_v3_export/mem/*.mem
// Address Map:
//   [    0 ..  6143] : emb_int6.mem              (6144 x 72b)
//   [ 6144 .. 10239] : bi_emb_int4.mem           (4096 x 72b)
//   [10240 .. 10304] : emb_scales_uq1_15.mem     ( 257 x 16b, 4/word in [63:0])
//   [10305 .. 10368] : bi_emb_scales_uq1_15.mem  ( 256 x 16b, 4/word in [63:0])
//   [10369 .. 10440] : bos_emb_q8_8.mem          ( 288 x 16b, 4/word in [63:0])
// =============================================================================
`timescale 1ns/1ps

module ROM_EMB_288 #(
    parameter ROM_HEX_FILE = "/home/matt/eda/fc_signoff/sram/macros/ROM_EMB_288/ROM_EMB_288_image.hex"
) (
    input  wire        clk,
    input  wire        req_in,
    input  wire        rd_en,
    input  wire [13:0] rd_addr,
    output reg         ack_out,
    output reg  [71:0] rd_data
);
    localparam integer DEPTH = 10441;
    reg [71:0] rom [0:DEPTH-1];

    initial begin
        ack_out = 1'b0;
        rd_data = 72'd0;
        $readmemh(ROM_HEX_FILE, rom);
    end

    always @(posedge clk) begin
        ack_out <= req_in;
        if (rd_en) begin
            if (rd_addr < DEPTH)
                rd_data <= rom[rd_addr];
            else
                rd_data <= 72'hffffffffffffffffff;
        end
    end
endmodule
