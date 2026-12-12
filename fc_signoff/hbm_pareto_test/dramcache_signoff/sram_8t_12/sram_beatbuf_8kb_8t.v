`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm Decoupled-Read 8T HD SRAM (+125mV WL-Boost): sram_beatbuf_8kb_8t
module sram_beatbuf_8kb_8t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [7:0] addr,
    input  wire [255:0] wdata,
    output reg  [255:0] rdata
);
    reg [255:0] mem [0:255];
    integer i;
    initial begin
        rdata = {256{1'b0}};
        for (i = 0; i < 256; i = i + 1)
            mem[i] = {256{1'b0}};
    end
    always @(posedge clk) begin
        if (ce) begin
            if (we) begin
                mem[addr] <= wdata;
                rdata     <= wdata;
            end else begin
                rdata <= mem[addr];
            end
        end
    end
endmodule
