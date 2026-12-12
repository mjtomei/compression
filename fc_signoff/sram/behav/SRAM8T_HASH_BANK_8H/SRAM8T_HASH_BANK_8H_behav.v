// =============================================================================
// SRAM8T_HASH_BANK_8H_behav.v — Per-Head Independent-Address Hardened ASAP7 7nm 8T SRAM
// Capacity: 8 independent heads x (4096 x 16b) = 512 Kbit (64 KB)
// Architecture: 32 x 16 Kbit (64+2 spare rows x 256 cols), localized per-head predecoders,
//               1-cycle simultaneous 8-head 1R1W + LAGS req/ack + spare-row repair + VDD_WL hook!
// =============================================================================
`timescale 1ns/1ps

module SRAM8T_HASH_BANK_8H (
    input  wire                   clk,
    input  wire                   req_in,
    input  wire [7:0]   rd_en,
    input  wire [7:0]   wr_en,
    input  wire [11:0]            rd_addr_h0,
    input  wire [11:0]            rd_addr_h1,
    input  wire [11:0]            rd_addr_h2,
    input  wire [11:0]            rd_addr_h3,
    input  wire [11:0]            rd_addr_h4,
    input  wire [11:0]            rd_addr_h5,
    input  wire [11:0]            rd_addr_h6,
    input  wire [11:0]            rd_addr_h7,
    input  wire [11:0]            wr_addr_h0,
    input  wire [11:0]            wr_addr_h1,
    input  wire [11:0]            wr_addr_h2,
    input  wire [11:0]            wr_addr_h3,
    input  wire [11:0]            wr_addr_h4,
    input  wire [11:0]            wr_addr_h5,
    input  wire [11:0]            wr_addr_h6,
    input  wire [11:0]            wr_addr_h7,
    input  wire [127:0]     wr_data,
    input  wire                   spare_en,
    input  wire [5:0]             spare_row_sel,
    output reg                    ack_out,
    output reg  [127:0]     rd_data
);
    initial begin
        ack_out = 1'b0;
        rd_data = {128{1'b0}};
    end
    always @(posedge clk) begin
        ack_out <= req_in;
    end

    // --- Independent Head 0 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h0   [0:4095];
    reg [15:0] spare_h0 [0:63];
    wire rh_sp_0 = spare_en && (rd_addr_h0[5:0] == spare_row_sel);
    wire wh_sp_0 = spare_en && (wr_addr_h0[5:0] == spare_row_sel);
    integer idx_h0;
    initial begin
        for (idx_h0 = 0; idx_h0 < 4096; idx_h0 = idx_h0 + 1) mem_h0[idx_h0] = {16{1'b0}};
        for (idx_h0 = 0; idx_h0 < 64; idx_h0 = idx_h0 + 1) spare_h0[idx_h0] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[0]) begin
            if (wh_sp_0) spare_h0[wr_addr_h0[11:6]] <= wr_data[15:0];
            else           mem_h0[wr_addr_h0]         <= wr_data[15:0];
        end
        if (rd_en[0]) begin
            if (rh_sp_0)
                rd_data[15:0] <= (wr_en[0] && wh_sp_0 && (wr_addr_h0[11:6] == rd_addr_h0[11:6])) ? wr_data[15:0] : spare_h0[rd_addr_h0[11:6]];
            else
                rd_data[15:0] <= (wr_en[0] && !wh_sp_0 && (wr_addr_h0 == rd_addr_h0)) ? wr_data[15:0] : mem_h0[rd_addr_h0];
        end
    end
    // --- Independent Head 1 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h1   [0:4095];
    reg [15:0] spare_h1 [0:63];
    wire rh_sp_1 = spare_en && (rd_addr_h1[5:0] == spare_row_sel);
    wire wh_sp_1 = spare_en && (wr_addr_h1[5:0] == spare_row_sel);
    integer idx_h1;
    initial begin
        for (idx_h1 = 0; idx_h1 < 4096; idx_h1 = idx_h1 + 1) mem_h1[idx_h1] = {16{1'b0}};
        for (idx_h1 = 0; idx_h1 < 64; idx_h1 = idx_h1 + 1) spare_h1[idx_h1] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[1]) begin
            if (wh_sp_1) spare_h1[wr_addr_h1[11:6]] <= wr_data[31:16];
            else           mem_h1[wr_addr_h1]         <= wr_data[31:16];
        end
        if (rd_en[1]) begin
            if (rh_sp_1)
                rd_data[31:16] <= (wr_en[1] && wh_sp_1 && (wr_addr_h1[11:6] == rd_addr_h1[11:6])) ? wr_data[31:16] : spare_h1[rd_addr_h1[11:6]];
            else
                rd_data[31:16] <= (wr_en[1] && !wh_sp_1 && (wr_addr_h1 == rd_addr_h1)) ? wr_data[31:16] : mem_h1[rd_addr_h1];
        end
    end
    // --- Independent Head 2 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h2   [0:4095];
    reg [15:0] spare_h2 [0:63];
    wire rh_sp_2 = spare_en && (rd_addr_h2[5:0] == spare_row_sel);
    wire wh_sp_2 = spare_en && (wr_addr_h2[5:0] == spare_row_sel);
    integer idx_h2;
    initial begin
        for (idx_h2 = 0; idx_h2 < 4096; idx_h2 = idx_h2 + 1) mem_h2[idx_h2] = {16{1'b0}};
        for (idx_h2 = 0; idx_h2 < 64; idx_h2 = idx_h2 + 1) spare_h2[idx_h2] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[2]) begin
            if (wh_sp_2) spare_h2[wr_addr_h2[11:6]] <= wr_data[47:32];
            else           mem_h2[wr_addr_h2]         <= wr_data[47:32];
        end
        if (rd_en[2]) begin
            if (rh_sp_2)
                rd_data[47:32] <= (wr_en[2] && wh_sp_2 && (wr_addr_h2[11:6] == rd_addr_h2[11:6])) ? wr_data[47:32] : spare_h2[rd_addr_h2[11:6]];
            else
                rd_data[47:32] <= (wr_en[2] && !wh_sp_2 && (wr_addr_h2 == rd_addr_h2)) ? wr_data[47:32] : mem_h2[rd_addr_h2];
        end
    end
    // --- Independent Head 3 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h3   [0:4095];
    reg [15:0] spare_h3 [0:63];
    wire rh_sp_3 = spare_en && (rd_addr_h3[5:0] == spare_row_sel);
    wire wh_sp_3 = spare_en && (wr_addr_h3[5:0] == spare_row_sel);
    integer idx_h3;
    initial begin
        for (idx_h3 = 0; idx_h3 < 4096; idx_h3 = idx_h3 + 1) mem_h3[idx_h3] = {16{1'b0}};
        for (idx_h3 = 0; idx_h3 < 64; idx_h3 = idx_h3 + 1) spare_h3[idx_h3] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[3]) begin
            if (wh_sp_3) spare_h3[wr_addr_h3[11:6]] <= wr_data[63:48];
            else           mem_h3[wr_addr_h3]         <= wr_data[63:48];
        end
        if (rd_en[3]) begin
            if (rh_sp_3)
                rd_data[63:48] <= (wr_en[3] && wh_sp_3 && (wr_addr_h3[11:6] == rd_addr_h3[11:6])) ? wr_data[63:48] : spare_h3[rd_addr_h3[11:6]];
            else
                rd_data[63:48] <= (wr_en[3] && !wh_sp_3 && (wr_addr_h3 == rd_addr_h3)) ? wr_data[63:48] : mem_h3[rd_addr_h3];
        end
    end
    // --- Independent Head 4 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h4   [0:4095];
    reg [15:0] spare_h4 [0:63];
    wire rh_sp_4 = spare_en && (rd_addr_h4[5:0] == spare_row_sel);
    wire wh_sp_4 = spare_en && (wr_addr_h4[5:0] == spare_row_sel);
    integer idx_h4;
    initial begin
        for (idx_h4 = 0; idx_h4 < 4096; idx_h4 = idx_h4 + 1) mem_h4[idx_h4] = {16{1'b0}};
        for (idx_h4 = 0; idx_h4 < 64; idx_h4 = idx_h4 + 1) spare_h4[idx_h4] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[4]) begin
            if (wh_sp_4) spare_h4[wr_addr_h4[11:6]] <= wr_data[79:64];
            else           mem_h4[wr_addr_h4]         <= wr_data[79:64];
        end
        if (rd_en[4]) begin
            if (rh_sp_4)
                rd_data[79:64] <= (wr_en[4] && wh_sp_4 && (wr_addr_h4[11:6] == rd_addr_h4[11:6])) ? wr_data[79:64] : spare_h4[rd_addr_h4[11:6]];
            else
                rd_data[79:64] <= (wr_en[4] && !wh_sp_4 && (wr_addr_h4 == rd_addr_h4)) ? wr_data[79:64] : mem_h4[rd_addr_h4];
        end
    end
    // --- Independent Head 5 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h5   [0:4095];
    reg [15:0] spare_h5 [0:63];
    wire rh_sp_5 = spare_en && (rd_addr_h5[5:0] == spare_row_sel);
    wire wh_sp_5 = spare_en && (wr_addr_h5[5:0] == spare_row_sel);
    integer idx_h5;
    initial begin
        for (idx_h5 = 0; idx_h5 < 4096; idx_h5 = idx_h5 + 1) mem_h5[idx_h5] = {16{1'b0}};
        for (idx_h5 = 0; idx_h5 < 64; idx_h5 = idx_h5 + 1) spare_h5[idx_h5] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[5]) begin
            if (wh_sp_5) spare_h5[wr_addr_h5[11:6]] <= wr_data[95:80];
            else           mem_h5[wr_addr_h5]         <= wr_data[95:80];
        end
        if (rd_en[5]) begin
            if (rh_sp_5)
                rd_data[95:80] <= (wr_en[5] && wh_sp_5 && (wr_addr_h5[11:6] == rd_addr_h5[11:6])) ? wr_data[95:80] : spare_h5[rd_addr_h5[11:6]];
            else
                rd_data[95:80] <= (wr_en[5] && !wh_sp_5 && (wr_addr_h5 == rd_addr_h5)) ? wr_data[95:80] : mem_h5[rd_addr_h5];
        end
    end
    // --- Independent Head 6 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h6   [0:4095];
    reg [15:0] spare_h6 [0:63];
    wire rh_sp_6 = spare_en && (rd_addr_h6[5:0] == spare_row_sel);
    wire wh_sp_6 = spare_en && (wr_addr_h6[5:0] == spare_row_sel);
    integer idx_h6;
    initial begin
        for (idx_h6 = 0; idx_h6 < 4096; idx_h6 = idx_h6 + 1) mem_h6[idx_h6] = {16{1'b0}};
        for (idx_h6 = 0; idx_h6 < 64; idx_h6 = idx_h6 + 1) spare_h6[idx_h6] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[6]) begin
            if (wh_sp_6) spare_h6[wr_addr_h6[11:6]] <= wr_data[111:96];
            else           mem_h6[wr_addr_h6]         <= wr_data[111:96];
        end
        if (rd_en[6]) begin
            if (rh_sp_6)
                rd_data[111:96] <= (wr_en[6] && wh_sp_6 && (wr_addr_h6[11:6] == rd_addr_h6[11:6])) ? wr_data[111:96] : spare_h6[rd_addr_h6[11:6]];
            else
                rd_data[111:96] <= (wr_en[6] && !wh_sp_6 && (wr_addr_h6 == rd_addr_h6)) ? wr_data[111:96] : mem_h6[rd_addr_h6];
        end
    end
    // --- Independent Head 7 (4096 x 16b, private subarrays + spare row) ---
    reg [15:0] mem_h7   [0:4095];
    reg [15:0] spare_h7 [0:63];
    wire rh_sp_7 = spare_en && (rd_addr_h7[5:0] == spare_row_sel);
    wire wh_sp_7 = spare_en && (wr_addr_h7[5:0] == spare_row_sel);
    integer idx_h7;
    initial begin
        for (idx_h7 = 0; idx_h7 < 4096; idx_h7 = idx_h7 + 1) mem_h7[idx_h7] = {16{1'b0}};
        for (idx_h7 = 0; idx_h7 < 64; idx_h7 = idx_h7 + 1) spare_h7[idx_h7] = {16{1'b0}};
    end
    always @(posedge clk) begin
        if (wr_en[7]) begin
            if (wh_sp_7) spare_h7[wr_addr_h7[11:6]] <= wr_data[127:112];
            else           mem_h7[wr_addr_h7]         <= wr_data[127:112];
        end
        if (rd_en[7]) begin
            if (rh_sp_7)
                rd_data[127:112] <= (wr_en[7] && wh_sp_7 && (wr_addr_h7[11:6] == rd_addr_h7[11:6])) ? wr_data[127:112] : spare_h7[rd_addr_h7[11:6]];
            else
                rd_data[127:112] <= (wr_en[7] && !wh_sp_7 && (wr_addr_h7 == rd_addr_h7)) ? wr_data[127:112] : mem_h7[rd_addr_h7];
        end
    end
endmodule
