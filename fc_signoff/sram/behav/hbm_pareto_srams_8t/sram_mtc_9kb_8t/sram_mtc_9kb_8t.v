`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm Decoupled-Read 8T HD 4-Way SRAM (+125mV WL-Boost): sram_mtc_9kb_8t
// Data array: 256 x 256b indexed by addr[7:0]
// Tag  array: 64 sets x 72b (4 ways x 18b) indexed cleanly by addr[7:2] (BUG-07 clean!)
module sram_mtc_9kb_8t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [7:0] addr,
    input  wire [255:0] data_wdata,
    output reg  [255:0] data_rdata,
    input  wire [71:0] tag_wdata,
    input  wire [3:0]      tag_way_we,
    output reg  [71:0] tag_rdata
);
    wire [5:0] tag_set = addr[7:2];
    reg  [255:0]   data_mem [0:255];
    reg  [71:0]   tag_mem  [0:63];
    integer i;
    initial begin
        data_rdata = {256{1'b0}};
        tag_rdata  = {72{1'b0}};
        for (i = 0; i < 256; i = i + 1)
            data_mem[i] = {256{1'b0}};
        for (i = 0; i < 64; i = i + 1)
            tag_mem[i]  = {72{1'b0}};
    end
    always @(posedge clk) begin
        if (ce) begin
            if (we) begin
                data_mem[addr] <= data_wdata;
                data_rdata     <= data_wdata;
            end else begin
                data_rdata <= data_mem[addr];
            end
            if (|tag_way_we) begin
                if (tag_way_we[0]) tag_mem[tag_set][17:0] <= tag_wdata[17:0];
                if (tag_way_we[1]) tag_mem[tag_set][35:18] <= tag_wdata[35:18];
                if (tag_way_we[2]) tag_mem[tag_set][53:36] <= tag_wdata[53:36];
                if (tag_way_we[3]) tag_mem[tag_set][71:54] <= tag_wdata[71:54];
                tag_rdata <= tag_mem[tag_set];
            end else begin
                tag_rdata <= tag_mem[tag_set];
            end
        end
    end
endmodule
