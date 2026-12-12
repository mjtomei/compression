`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm Decoupled-Read 8T HD SRAM (+125mV WL-Boost): sram_hfv3_72kb_8t
module sram_hfv3_72kb_8t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [11:0] addr,
    input  wire [63:0] wdata,
    output reg  [63:0] rdata
);
    reg [63:0] mem [0:4095];
    integer i;
    initial begin
        rdata = {64{1'b0}};
        for (i = 0; i < 4096; i = i + 1)
            mem[i] = {64{1'b0}};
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
