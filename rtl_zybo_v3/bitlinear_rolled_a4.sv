// =============================================================================
// bitlinear_rolled_a4.sv
// Zero-Multiplier W1.58 Ternary x A4 (INT4 [-7, +7]) Rolled Matrix-Vector Engine.
//
// Geometry (Zybo Z7-20 XC7Z020 optimal 16x72b banking):
//   - N_BANKS   = 16 parallel RAMB36E1 columns (6 tiles deep = 3072 x 72b = 96 RAMB36E1!)
//   - ROWS_PAR  = 24 output rows computed in parallel
//   - C_BYTES   = 6 packed bytes/row/cycle = 30 trits/row/cycle -> 720 INT4 ternary lanes!
//   - ZERO DSP48s for ternary matmuls; 1 scalar DSP48E1 per row (or time-muxed) for row rescale!
//   - Returns INT24 (Q16.8, [-32768, +32768)) to prevent SubLN/ReLU^2 residual clipping.
// =============================================================================
`timescale 1ns/1ps

module bitlinear_rolled_a4 #(
    parameter int N_BANKS    = 16,
    parameter int ROM_DEPTH  = 3072,
    parameter int ROWS_PAR   = 24,
    parameter int C_BYTES    = 6,                  // 6 bytes = 30 trits/row/cycle
    parameter int C_TRITS    = 5 * C_BYTES,        // 30
    parameter int ACT_BITS   = 4,                  // A4: INT4 signed [-7, +7]
    parameter int GAMMA_BITS = 12,                 // UQ1.11
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Matvec command interface (driven by top-level sequencer)
    input  logic                            start,
    input  logic [11:0]                     rom_base_addr,
    input  logic [6:0]                      r_tiles,       // ceil(M / 24)
    input  logic [5:0]                      k_tiles,       // ceil(K / 30)
    input  logic [12:0]                     gamma_base,
    input  logic                            has_bias,
    input  logic [10:0]                     bias_base,
    input  logic [25:0]                     act_scale_q,   // round(amax * 4096 / qmax), frac = in_frac + 12 (up to 25b!)
    input  logic [4:0]                      rs_shift,      // gamma_frac + in_frac + 12 - 16

    // Quantized INT4 activation input window (30 activations for current k_tile)
    output logic [5:0]                      act_k_tile,
    input  logic signed [ACT_BITS-1:0]      act_in [0:C_TRITS-1],

    // Scalar gamma/bias ROM read ports (24 rows fetched at tile end)
    output logic [12:0]                     gamma_rd_addr,
    input  logic [GAMMA_BITS-1:0]           gamma_rd_data,
    output logic [10:0]                     bias_rd_addr,
    input  logic signed [15:0]              bias_rd_data,

    // Streamed rescaled INT24 (Q16.8) output vector (1 row/cycle during rescale burst)
    output logic                            out_valid,
    output logic [10:0]                     out_row_idx,
    output logic signed [23:0]              out_data,
    output logic                            done
);
    // -------------------------------------------------------------------------
    // 1. 16 Parallel 3072 x 72-bit Weight ROM Banks (96 RAMB36E1 on XC7Z020!)
    // -------------------------------------------------------------------------
    logic [11:0] rom_addr;
    logic [71:0] bank_rdata [0:N_BANKS-1];

    genvar b;
    generate
        for (b = 0; b < N_BANKS; b++) begin : gen_rom_bank
            (* rom_style = "block" *)
            logic [71:0] rom_mem [0:ROM_DEPTH-1];
            initial begin
                if (b < 10)
                    $readmemh($sformatf("%s/weight_bank_0%0d.mem", MEM_DIR, b), rom_mem);
                else
                    $readmemh($sformatf("%s/weight_bank_%0d.mem", MEM_DIR, b), rom_mem);
            end
            logic [71:0] bank_rdata_b;
            always_ff @(posedge clk) begin
                bank_rdata_b <= rom_mem[rom_addr];
            end
            assign bank_rdata[b] = bank_rdata_b;
        end
    endgenerate

    // Flatten 16 x 9 bytes -> 144 bytes -> 24 rows x 6 bytes -> 720 unpacked trits
    logic [7:0] all_bytes [0:N_BANKS*9-1];
    always_comb begin
        for (int bi = 0; bi < N_BANKS; bi++) begin
            for (int j = 0; j < 9; j++) begin
                all_bytes[bi*9 + j] = bank_rdata[bi][j*8 +: 8];
            end
        end
    end

    logic signed [1:0] row_trits [0:ROWS_PAR-1][0:C_TRITS-1];
    genvar r, cb;
    generate
        for (r = 0; r < ROWS_PAR; r++) begin : gen_row_unpack
            for (cb = 0; cb < C_BYTES; cb++) begin : gen_byte_unpack
                logic signed [1:0] t5 [0:4];
                trit5_unpack_lut #(.MEM_DIR(MEM_DIR)) u_unpack (
                    .packed_byte(all_bytes[r*C_BYTES + cb]),
                    .trits(t5)
                );
                for (genvar t = 0; t < 5; t++) begin : gen_wire
                    assign row_trits[r][cb*5 + t] = t5[t];
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 2. Zero-Multiplier INT4 Ternary Dot-Product Adder Trees (24 x 30 = 720 lanes)
    // -------------------------------------------------------------------------
    // Delay activation window by 1 cycle to align with synchronous BRAM read!
    logic signed [ACT_BITS-1:0] act_d1 [0:C_TRITS-1];
    always_ff @(posedge clk) begin
        for (int k = 0; k < C_TRITS; k++) act_d1[k] <= act_in[k];
    end

    // Balanced narrow-width binary adder tree (max |sum| = 30*7 = 210 -> fits 9b signed!)
    // Cuts adder bits by ~2x and critical path by ~5x vs linear 12-bit chain!
    logic signed [11:0] partial_sum [0:ROWS_PAR-1];
    always_comb begin
        for (int ri = 0; ri < ROWS_PAR; ri++) begin
            logic signed [4:0] t_val [0:29];
            logic signed [5:0] l1    [0:14];
            logic signed [6:0] l2    [0:7];
            logic signed [7:0] l3    [0:3];
            logic signed [8:0] l4    [0:1];
            logic signed [9:0] l5;
            for (int k = 0; k < C_TRITS; k++) begin
                case (row_trits[ri][k])
                    2'sd1:   t_val[k] = {act_d1[k][ACT_BITS-1], act_d1[k]};
                    -2'sd1:  t_val[k] = -$signed({act_d1[k][ACT_BITS-1], act_d1[k]});
                    default: t_val[k] = 5'sd0;
                endcase
            end
            for (int j = 0; j < 15; j++)
                l1[j] = $signed({t_val[2*j][4], t_val[2*j]}) + $signed({t_val[2*j+1][4], t_val[2*j+1]});
            for (int j = 0; j < 7; j++)
                l2[j] = $signed({l1[2*j][5], l1[2*j]}) + $signed({l1[2*j+1][5], l1[2*j+1]});
            l2[7] = {l1[14][5], l1[14]};
            for (int j = 0; j < 4; j++)
                l3[j] = $signed({l2[2*j][6], l2[2*j]}) + $signed({l2[2*j+1][6], l2[2*j+1]});
            l4[0] = $signed({l3[0][7], l3[0]}) + $signed({l3[1][7], l3[1]});
            l4[1] = $signed({l3[2][7], l3[2]}) + $signed({l3[3][7], l3[3]});
            l5    = $signed({l4[0][8], l4[0]}) + $signed({l4[1][8], l4[1]});
            partial_sum[ri] = {{2{l5[9]}}, l5};
        end
    end

    // -------------------------------------------------------------------------
    // 3. FSM: Accumulate k_tiles -> Latch 24 rows -> Serial DSP48 Rescale (overlapped!)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {ST_IDLE, ST_RUN, ST_FLUSH} state_t;
    state_t st;

    logic [6:0]  r_cnt;
    logic [5:0]  k_cnt;
    logic        pipe_vld, pipe_first_k, pipe_last_k;
    logic [6:0]  pipe_r_cnt;

    logic signed [17:0] acc_reg [0:ROWS_PAR-1];
    logic signed [17:0] acc_lat [0:ROWS_PAR-1];
    logic               rescale_active;
    logic [4:0]         rescale_idx;
    logic [6:0]         rescale_r_tile;
    logic               rs_vld_d1;

    assign act_k_tile = k_cnt;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st             <= ST_IDLE;
            rom_addr       <= '0;
            r_cnt          <= '0;
            k_cnt          <= '0;
            pipe_vld       <= 1'b0;
            pipe_first_k   <= 1'b0;
            pipe_last_k    <= 1'b0;
            pipe_r_cnt     <= '0;
            rescale_active <= 1'b0;
            rescale_idx    <= '0;
            rescale_r_tile <= '0;
            done           <= 1'b0;
        end else begin
            done <= 1'b0;

            // Issue stage
            case (st)
                ST_IDLE: begin
                    pipe_vld <= 1'b0;
                    if (start) begin
                        st       <= ST_RUN;
                        rom_addr <= rom_base_addr;
                        r_cnt    <= '0;
                        k_cnt    <= '0;
                    end
                end
                ST_RUN: begin
                    // Prevent overwriting acc_lat when k_tiles < ROWS_PAR (24) while rescale is still draining!
                    if ((k_cnt == k_tiles - 1) && rescale_active && (rescale_idx < ROWS_PAR - 1)) begin
                        pipe_vld <= 1'b0;
                    end else begin
                        pipe_vld     <= 1'b1;
                        pipe_first_k <= (k_cnt == '0);
                        pipe_last_k  <= (k_cnt == k_tiles - 1);
                        pipe_r_cnt   <= r_cnt;
                        rom_addr     <= rom_addr + 12'd1;
                        if (k_cnt == k_tiles - 1) begin
                            k_cnt <= '0;
                            if (r_cnt == r_tiles - 1) begin
                                st <= ST_FLUSH;
                            end else begin
                                r_cnt <= r_cnt + 7'd1;
                            end
                        end else begin
                            k_cnt <= k_cnt + 6'd1;
                        end
                    end
                end
                ST_FLUSH: begin
                    pipe_vld <= 1'b0;
                    if (!rescale_active && !pipe_vld && !rs_vld_d1) begin
                        st   <= ST_IDLE;
                        done <= 1'b1;
                    end
                end
                default: st <= ST_IDLE;
            endcase

            // Accumulate stage (aligned 1 cycle after issue)
            if (pipe_vld) begin
                for (int ri = 0; ri < ROWS_PAR; ri++) begin
                    if (pipe_first_k)
                        acc_reg[ri] <= {{6{partial_sum[ri][11]}}, partial_sum[ri]};
                    else
                        acc_reg[ri] <= acc_reg[ri] + {{6{partial_sum[ri][11]}}, partial_sum[ri]};
                end
                if (pipe_last_k) begin
                    for (int ri = 0; ri < ROWS_PAR; ri++) begin
                        acc_lat[ri] <= pipe_first_k
                            ? {{6{partial_sum[ri][11]}}, partial_sum[ri]}
                            : (acc_reg[ri] + {{6{partial_sum[ri][11]}}, partial_sum[ri]});
                    end
                    rescale_active <= 1'b1;
                    rescale_idx    <= '0;
                    rescale_r_tile <= pipe_r_cnt;
                end
            end

            // Scalar DSP48 Rescale stage (drains 24 latched rows at 1 row/cyc; overlapped with next r_tile!)
            if (rescale_active) begin
                if (rescale_idx == ROWS_PAR - 1)
                    rescale_active <= 1'b0;
                else
                    rescale_idx <= rescale_idx + 5'd1;
            end
        end
    end

    // Scalar row rescale datapath (2 DSP48E1s total, shared across all 24 rows!)
    logic [10:0] cur_row;
    assign cur_row       = rescale_r_tile * ROWS_PAR + {6'd0, rescale_idx};
    assign gamma_rd_addr = gamma_base + {2'd0, cur_row};
    assign bias_rd_addr  = bias_base + cur_row;

    logic [10:0]            rs_row_d1;
    logic signed [17:0]     rs_acc_d1;
    logic [GAMMA_BITS-1:0]  gamma_d1;
    logic signed [15:0]     bias_d1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rs_vld_d1 <= 1'b0;
            rs_row_d1 <= '0;
            rs_acc_d1 <= '0;
            gamma_d1  <= '0;
            bias_d1   <= '0;
        end else begin
            rs_vld_d1 <= rescale_active;
            rs_row_d1 <= cur_row;
            rs_acc_d1 <= acc_lat[rescale_idx];
            gamma_d1  <= gamma_rd_data;
            bias_d1   <= bias_rd_data;
        end
    end

    // Stage 2: row_scale_q16 = round((act_scale_q * gamma_d1) >> rs_shift)
    //          y = round((acc * row_scale_q16) >> 8) + bias_d1 -> INT24 Q16.8!
    logic [37:0]        sg_prod;
    logic [37:0]        sg_shifted;
    logic [23:0]        row_scale_q16;
    logic signed [41:0] acc_scaled;
    logic signed [33:0] y_shifted;
    logic signed [33:0] y_with_bias;

    always_comb begin
        sg_prod       = {12'd0, act_scale_q} * {{(38-GAMMA_BITS){1'b0}}, gamma_d1};
        sg_shifted    = (rs_shift == 5'd0) ? sg_prod : ((sg_prod + (38'd1 << (rs_shift - 5'd1))) >> rs_shift);
        row_scale_q16 = sg_shifted[23:0];
        acc_scaled    = $signed(rs_acc_d1) * $signed({1'b0, row_scale_q16});
        y_shifted     = (acc_scaled + 42'sd128) >>> 8; // Q16 -> Q8 (act_frac = 8)
        y_with_bias   = has_bias ? (y_shifted + $signed({{18{bias_d1[15]}}, bias_d1})) : y_shifted;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid   <= 1'b0;
            out_row_idx <= '0;
            out_data    <= '0;
        end else begin
            out_valid   <= rs_vld_d1;
            out_row_idx <= rs_row_d1;
            // Saturate to INT24 [-8388608, +8388607]
            if (y_with_bias > 34'sd8388607)       out_data <= 24'sd8388607;
            else if (y_with_bias < -34'sd8388608) out_data <= -24'sd8388608;
            else                                  out_data <= y_with_bias[23:0];
        end
    end
endmodule
