`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm Decoupled-Read 8T HD SRAM (+125mV WL-Boost): sram_copy_36kb_8t
module sram_copy_36kb_8t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [10:0] addr,
    input  wire [31:0] wdata,
    output reg  [31:0] rdata
);
    reg [31:0] mem [0:2047];
    integer i;
    initial begin
        rdata = {32{1'b0}};
        for (i = 0; i < 2048; i = i + 1)
            mem[i] = {32{1'b0}};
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
