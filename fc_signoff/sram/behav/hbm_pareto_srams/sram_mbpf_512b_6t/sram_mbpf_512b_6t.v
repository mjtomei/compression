`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm 6T HD SRAM: sram_mbpf_512b_6t
// 2048 x 2b Counting Miss-Bypass Filter (512 B/PC)
module sram_mbpf_512b_6t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [10:0] addr,
    input  wire [1:0] wdata,
    output reg  [1:0] rdata
);
    reg [1:0] mem [0:2047];
    integer i;
    initial begin
        rdata = {2{1'b0}};
        for (i = 0; i < 2048; i = i + 1)
            mem[i] = {2{1'b0}};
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
