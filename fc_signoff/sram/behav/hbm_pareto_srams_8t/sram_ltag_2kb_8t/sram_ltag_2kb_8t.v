`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm Decoupled-Read 8T HD LTAG SRAM: sram_ltag_2kb_8t
module sram_ltag_2kb_8t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [5:0] addr,
    input  wire [255:0] data_wdata,
    output reg  [255:0] data_rdata,
    input  wire [15:0] tag_wdata,
    output reg  [15:0] tag_rdata
);
    reg [255:0] data_mem [0:63];
    reg [15:0] tag_mem  [0:63];
    integer i;
    initial begin
        data_rdata = {256{1'b0}};
        tag_rdata  = {16{1'b0}};
        for (i = 0; i < 64; i = i + 1) begin
            data_mem[i] = {256{1'b0}};
            tag_mem[i]  = {16{1'b0}};
        end
    end
    always @(posedge clk) begin
        if (ce) begin
            if (we) begin
                data_mem[addr] <= data_wdata;
                tag_mem[addr]  <= tag_wdata;
                data_rdata     <= data_wdata;
                tag_rdata      <= tag_wdata;
            end else begin
                data_rdata <= data_mem[addr];
                tag_rdata  <= tag_mem[addr];
            end
        end
    end
endmodule
