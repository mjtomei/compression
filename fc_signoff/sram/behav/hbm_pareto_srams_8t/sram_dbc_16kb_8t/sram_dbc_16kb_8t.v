`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm Decoupled-Read 8T HD 4-Way SRAM (+125mV WL-Boost): sram_dbc_16kb_8t
// Data array: 512 x 256b indexed by addr[8:0]
// Tag  array: 8 sets x 96b (4 ways x 24b) indexed cleanly by addr[8:6] (BUG-07 clean!)
module sram_dbc_16kb_8t (
    input  wire            clk,
    input  wire            ce,
    input  wire            we,
    input  wire [8:0] addr,
    input  wire [255:0] data_wdata,
    output reg  [255:0] data_rdata,
    input  wire [95:0] tag_wdata,
    input  wire [3:0]      tag_way_we,
    output reg  [95:0] tag_rdata
);
    wire [2:0] tag_set = addr[8:6];
    reg  [255:0]   data_mem [0:511];
    reg  [95:0]   tag_mem  [0:7];
    integer i;
    initial begin
        data_rdata = {256{1'b0}};
        tag_rdata  = {96{1'b0}};
        for (i = 0; i < 512; i = i + 1)
            data_mem[i] = {256{1'b0}};
        for (i = 0; i < 8; i = i + 1)
            tag_mem[i]  = {96{1'b0}};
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
                if (tag_way_we[0]) tag_mem[tag_set][23:0] <= tag_wdata[23:0];
                if (tag_way_we[1]) tag_mem[tag_set][47:24] <= tag_wdata[47:24];
                if (tag_way_we[2]) tag_mem[tag_set][71:48] <= tag_wdata[71:48];
                if (tag_way_we[3]) tag_mem[tag_set][95:72] <= tag_wdata[95:72];
                tag_rdata <= tag_mem[tag_set];
            end else begin
                tag_rdata <= tag_mem[tag_set];
            end
        end
    end
endmodule
