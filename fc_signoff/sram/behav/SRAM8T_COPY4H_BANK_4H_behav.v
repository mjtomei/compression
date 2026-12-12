// =============================================================================
// SRAM8T_COPY4H_BANK_4H_behav.v — Per-Head Independent-Address Hardened ASAP7 7nm 8T SRAM
// Capacity: 4 independent heads x (4096 x 36b) = 576 Kbit (72 KB)
// Architecture: 36 x 16 Kbit (64+2 spare rows x 256 cols), localized per-head predecoders,
//               1-cycle simultaneous 4-head 1R1W + LAGS req/ack + spare-row repair + VDD_WL hook!
// =============================================================================
`timescale 1ns/1ps

module SRAM8T_COPY4H_BANK_4H (
    input  wire                   clk,
    input  wire                   req_in,
    input  wire [3:0]   rd_en,
    input  wire [3:0]   wr_en,
    input  wire [11:0]            rd_addr_h0,
    input  wire [11:0]            rd_addr_h1,
    input  wire [11:0]            rd_addr_h2,
    input  wire [11:0]            rd_addr_h3,
    input  wire [11:0]            wr_addr_h0,
    input  wire [11:0]            wr_addr_h1,
    input  wire [11:0]            wr_addr_h2,
    input  wire [11:0]            wr_addr_h3,
    input  wire [143:0]     wr_data,
    input  wire                   spare_en,
    input  wire [5:0]             spare_row_sel,
    output reg                    ack_out,
    output reg  [143:0]     rd_data
);
    initial begin
        ack_out = 1'b0;
        rd_data = {144{1'b0}};
    end
    always @(posedge clk) begin
        ack_out <= req_in;
    end

    // --- Independent Head 0 (4096 x 36b, private subarrays + spare row) ---
    reg [35:0] mem_h0   [0:4095];
    reg [35:0] spare_h0 [0:63];
    wire rh_sp_0 = spare_en && (rd_addr_h0[5:0] == spare_row_sel);
    wire wh_sp_0 = spare_en && (wr_addr_h0[5:0] == spare_row_sel);
    integer idx_h0;
    initial begin
        for (idx_h0 = 0; idx_h0 < 4096; idx_h0 = idx_h0 + 1) mem_h0[idx_h0] = {36{1'b0}};
        for (idx_h0 = 0; idx_h0 < 64; idx_h0 = idx_h0 + 1) spare_h0[idx_h0] = {36{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[0]) begin
            if (wh_sp_0) spare_h0[wr_addr_h0[11:6]] <= wr_data[35:0];
            else           mem_h0[wr_addr_h0]         <= wr_data[35:0];
        end
        if (rd_en[0]) begin
            if (rh_sp_0)
                rd_data[35:0] <= (wr_en[0] && wh_sp_0 && (wr_addr_h0[11:6] == rd_addr_h0[11:6])) ? wr_data[35:0] : spare_h0[rd_addr_h0[11:6]];
            else
                rd_data[35:0] <= (wr_en[0] && !wh_sp_0 && (wr_addr_h0 == rd_addr_h0)) ? wr_data[35:0] : mem_h0[rd_addr_h0];
        end
    end
    // --- Independent Head 1 (4096 x 36b, private subarrays + spare row) ---
    reg [35:0] mem_h1   [0:4095];
    reg [35:0] spare_h1 [0:63];
    wire rh_sp_1 = spare_en && (rd_addr_h1[5:0] == spare_row_sel);
    wire wh_sp_1 = spare_en && (wr_addr_h1[5:0] == spare_row_sel);
    integer idx_h1;
    initial begin
        for (idx_h1 = 0; idx_h1 < 4096; idx_h1 = idx_h1 + 1) mem_h1[idx_h1] = {36{1'b0}};
        for (idx_h1 = 0; idx_h1 < 64; idx_h1 = idx_h1 + 1) spare_h1[idx_h1] = {36{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[1]) begin
            if (wh_sp_1) spare_h1[wr_addr_h1[11:6]] <= wr_data[71:36];
            else           mem_h1[wr_addr_h1]         <= wr_data[71:36];
        end
        if (rd_en[1]) begin
            if (rh_sp_1)
                rd_data[71:36] <= (wr_en[1] && wh_sp_1 && (wr_addr_h1[11:6] == rd_addr_h1[11:6])) ? wr_data[71:36] : spare_h1[rd_addr_h1[11:6]];
            else
                rd_data[71:36] <= (wr_en[1] && !wh_sp_1 && (wr_addr_h1 == rd_addr_h1)) ? wr_data[71:36] : mem_h1[rd_addr_h1];
        end
    end
    // --- Independent Head 2 (4096 x 36b, private subarrays + spare row) ---
    reg [35:0] mem_h2   [0:4095];
    reg [35:0] spare_h2 [0:63];
    wire rh_sp_2 = spare_en && (rd_addr_h2[5:0] == spare_row_sel);
    wire wh_sp_2 = spare_en && (wr_addr_h2[5:0] == spare_row_sel);
    integer idx_h2;
    initial begin
        for (idx_h2 = 0; idx_h2 < 4096; idx_h2 = idx_h2 + 1) mem_h2[idx_h2] = {36{1'b0}};
        for (idx_h2 = 0; idx_h2 < 64; idx_h2 = idx_h2 + 1) spare_h2[idx_h2] = {36{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[2]) begin
            if (wh_sp_2) spare_h2[wr_addr_h2[11:6]] <= wr_data[107:72];
            else           mem_h2[wr_addr_h2]         <= wr_data[107:72];
        end
        if (rd_en[2]) begin
            if (rh_sp_2)
                rd_data[107:72] <= (wr_en[2] && wh_sp_2 && (wr_addr_h2[11:6] == rd_addr_h2[11:6])) ? wr_data[107:72] : spare_h2[rd_addr_h2[11:6]];
            else
                rd_data[107:72] <= (wr_en[2] && !wh_sp_2 && (wr_addr_h2 == rd_addr_h2)) ? wr_data[107:72] : mem_h2[rd_addr_h2];
        end
    end
    // --- Independent Head 3 (4096 x 36b, private subarrays + spare row) ---
    reg [35:0] mem_h3   [0:4095];
    reg [35:0] spare_h3 [0:63];
    wire rh_sp_3 = spare_en && (rd_addr_h3[5:0] == spare_row_sel);
    wire wh_sp_3 = spare_en && (wr_addr_h3[5:0] == spare_row_sel);
    integer idx_h3;
    initial begin
        for (idx_h3 = 0; idx_h3 < 4096; idx_h3 = idx_h3 + 1) mem_h3[idx_h3] = {36{1'b0}};
        for (idx_h3 = 0; idx_h3 < 64; idx_h3 = idx_h3 + 1) spare_h3[idx_h3] = {36{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[3]) begin
            if (wh_sp_3) spare_h3[wr_addr_h3[11:6]] <= wr_data[143:108];
            else           mem_h3[wr_addr_h3]         <= wr_data[143:108];
        end
        if (rd_en[3]) begin
            if (rh_sp_3)
                rd_data[143:108] <= (wr_en[3] && wh_sp_3 && (wr_addr_h3[11:6] == rd_addr_h3[11:6])) ? wr_data[143:108] : spare_h3[rd_addr_h3[11:6]];
            else
                rd_data[143:108] <= (wr_en[3] && !wh_sp_3 && (wr_addr_h3 == rd_addr_h3)) ? wr_data[143:108] : mem_h3[rd_addr_h3];
        end
    end
endmodule
