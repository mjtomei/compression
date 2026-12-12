// =============================================================================
// SRAM8T_COPY4H_BANK_behav.v — Behavioral Model for Hardened ASAP7 7nm 8T SRAM Bank
// Capacity: 4096 x 144b (576 Kbit = 72 KB)
// Architecture: 36 x 16 Kbit (64 active + 2 spare rows x 256 cols) 8T Decoupled-Read Subarrays
// Features: Simultaneous 1R1W, LAGS req_in/ack_out strobe, & spare-row redundancy repair!
// =============================================================================
`timescale 1ns/1ps

module SRAM8T_COPY4H_BANK (
    input  wire                   clk,
    input  wire                   req_in,
    input  wire                   rd_en,
    input  wire                   wr_en,
    input  wire [11:0]    rd_addr,
    input  wire [11:0]    wr_addr,
    input  wire [143:0]    wr_data,
    input  wire                   spare_en,
    input  wire [5:0]             spare_row_sel,
    output reg                    ack_out,
    output reg  [143:0]    rd_data
);
    // Main active storage array + physical spare-row redundancy storage (2 spare rows per 64-row subarray!)
    localparam integer DEPTH      = 4096;
    localparam integer N_BANKS_64 = (4096 + 63) / 64;

    reg [143:0] mem       [0:DEPTH-1];
    reg [143:0] spare_mem [0:N_BANKS_64-1];

    wire rd_hit_spare = spare_en && (rd_addr[5:0] == spare_row_sel);
    wire wr_hit_spare = spare_en && (wr_addr[5:0] == spare_row_sel);
    wire [5:0] rd_sub = rd_addr[11:6];
    wire [5:0] wr_sub = wr_addr[11:6];

    integer idx;
    initial begin
        ack_out = 1'b0;
        rd_data = {144{1'b0}};
        for (idx = 0; idx < DEPTH; idx = idx + 1) mem[idx] = {144{1'b0}};
        for (idx = 0; idx < N_BANKS_64; idx = idx + 1) spare_mem[idx] = {144{1'b0}};
    end

    always @(posedge clk) begin
        ack_out <= req_in;
        if (wr_en && (wr_addr < DEPTH)) begin
            if (wr_hit_spare)
                spare_mem[wr_sub] <= wr_data;
            else
                mem[wr_addr] <= wr_data;
        end
        if (rd_en && (rd_addr < DEPTH)) begin
            if (rd_hit_spare)
                rd_data <= (wr_en && wr_hit_spare && (wr_sub == rd_sub)) ? wr_data : spare_mem[rd_sub];
            else
                rd_data <= (wr_en && !wr_hit_spare && (wr_addr == rd_addr)) ? wr_data : mem[rd_addr];
        end
    end
endmodule
