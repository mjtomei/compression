// =============================================================================
// rmsnorm_pwl_unit.sv
// Shared Fixed-Point RMSNorm & BitNet b1.58 SubLN Unit (INT16 or INT24 input -> Q9.7 INT16).
//
// Hardware implementation (1 DSP48E1 + 1 tiny 257x18b rsqrt LUT):
//   Pass 1 (D cycles): accumulate sq_sum = sum(x_i^2) (pre-shifted if INT24 > 17b)
//   Normalize (2 cycles): CLZ even-shift -> m in [0.25, 1.0) -> 256-entry PWL rsqrt LUT
//   Pass 2 (D cycles): y_i = round(x_i * inv_rms * w_i) -> Q9.7 INT16 ([-256, +256))
//   Handles n_rec, n_rec_mid (SubLN), n_par, n_ff_mid (SubLN, D=1104), and final_norm!
// =============================================================================
`timescale 1ns/1ps

module rmsnorm_pwl_unit #(
    parameter int MAX_DIM    = 1104,
    parameter int NORM_FRAC  = 7,      // Q9.7 output (INT16, +-256 — safe for SubLN!)
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic               clk,
    input  logic               rst_n,

    input  logic               start,
    input  logic [10:0]        dim,          // 288 or 1104
    input  logic [23:0]        inv_dim_q24,  // round(2^24 / dim): 58254 for 288, 15197 for 1104
    input  logic [4:0]         in_frac,      // 8 for Q16.8 residual / hr, 6 for Q18.6 ReLU^2
    input  logic [12:0]        w_base_addr,

    // Read port to activation vector buffer (read twice: pass 1 sq_sum, pass 2 scale)
    output logic [10:0]        x_rd_addr,
    input  logic signed [23:0] x_rd_data,

    // Read port to Q5.11 RMSNorm/SubLN weight ROM
    output logic [12:0]        w_rd_addr,
    input  logic signed [15:0] w_rd_data,

    // Streamed Q9.7 INT16 normalized output
    output logic               out_valid,
    output logic [10:0]        out_idx,
    output logic signed [15:0] out_data,
    output logic               done
);
    // 257 x 18-bit UQ2.15 rsqrt PWL LUT over m in [0.25, 1.0]
    logic [17:0] rsqrt_lut [0:256];
    initial begin
        $readmemh($sformatf("%s/lut_rsqrt_257x18b.mem", MEM_DIR), rsqrt_lut);
    end

    typedef enum logic [2:0] {ST_IDLE, ST_PASS1, ST_NORM1, ST_NORM2, ST_PASS2, ST_PASS2_DRAIN} state_t;
    state_t st;

    logic [10:0]        idx;
    logic [10:0]        idx_d1;
    logic               vld_d1;
    logic [55:0]        sq_sum;
    logic [39:0]        mean_sq;
    logic [17:0]        inv_rms_q15;
    logic signed [6:0]  sh1; // (15 + in_frac - 12) - (in_frac - half_e) = 3 + half_e

    // Priority encoder: bit_length of 40-bit unsigned integer
    function automatic logic [5:0] bit_len40(input logic [39:0] v);
        bit_len40 = 6'd1;
        for (int i = 0; i < 40; i++) begin
            if (v[i]) bit_len40 = i[5:0] + 6'd1;
        end
    endfunction

    assign x_rd_addr = idx;
    assign w_rd_addr = w_base_addr + {2'd0, idx};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st          <= ST_IDLE;
            idx         <= '0;
            idx_d1      <= '0;
            vld_d1      <= 1'b0;
            sq_sum      <= '0;
            mean_sq     <= '0;
            inv_rms_q15 <= '0;
            sh1         <= '0;
            out_valid   <= 1'b0;
            out_idx     <= '0;
            out_data    <= '0;
            done        <= 1'b0;
        end else begin
            done      <= 1'b0;
            out_valid <= 1'b0;
            idx_d1    <= idx;

            case (st)
                ST_IDLE: begin
                    vld_d1 <= 1'b0;
                    if (start) begin
                        st     <= ST_PASS1;
                        idx    <= '0;
                        sq_sum <= '0;
                    end
                end

                ST_PASS1: begin
                    vld_d1 <= 1'b1;
                    if (vld_d1) begin
                        // 24x24 signed square accumulated into 56-bit register
                        logic signed [47:0] sq;
                        sq = x_rd_data * x_rd_data;
                        sq_sum <= sq_sum + {8'd0, sq};
                    end
                    if (idx == dim - 1) begin
                        st     <= ST_NORM1;
                        vld_d1 <= 1'b0;
                    end else begin
                        idx <= idx + 11'd1;
                    end
                end

                ST_NORM1: begin
                    // Finish last element of pass 1 + exact rounded divide by dim (288 or 1104)
                    logic signed [47:0] sq_last;
                    logic [55:0]        tot_sq;
                    logic [55:0]        ms_div;
                    sq_last = x_rd_data * x_rd_data;
                    tot_sq  = sq_sum + {8'd0, sq_last};
                    ms_div  = (dim == 11'd288)
                        ? ((tot_sq + 56'd144) / 56'd288)
                        : ((tot_sq + 56'd552) / 56'd1104);
                    mean_sq <= (ms_div[39:0] == 40'd0) ? 40'd1 : ms_div[39:0];
                    st      <= ST_NORM2;
                end

                ST_NORM2: begin
                    logic [5:0]  bl, half_e, e;
                    logic signed [6:0] sh;
                    logic [39:0] m_shifted;
                    logic [15:0] m_q16, off;
                    logic [15:0] lut_q, rem_q;
                    logic [7:0]  lut_i, rem;
                    logic [17:0] y0, y1;
                    logic [25:0] num_rsqrt, q_rsqrt;
                    bl        = bit_len40(mean_sq);
                    half_e    = (bl + 6'd1) >> 1;
                    e         = half_e << 1;
                    sh        = 7'sd16 - {1'b0, e};
                    m_shifted = (sh >= 0) ? (mean_sq << sh) : (mean_sq >> (-sh));
                    m_q16     = m_shifted[15:0];
                    off       = (m_q16 > 16'd16384) ? (m_q16 - 16'd16384) : 16'd0;
                    lut_q     = (off >= 16'd49152) ? 16'd255 : (off / 16'd192);
                    rem_q     = (off >= 16'd49152) ? 16'd191 : (off % 16'd192);
                    lut_i     = lut_q[7:0];
                    rem       = rem_q[7:0];
                    y0        = rsqrt_lut[{1'b0, lut_i}];
                    y1        = rsqrt_lut[{1'b0, lut_i} + 9'd1];
                    // Unsigned exact floor-division matching Python: y0 + ((y1 - y0)*rem + 96) // 192
                    num_rsqrt   = {8'd0, y0} * 26'd192 - ({8'd0, y0} - {8'd0, y1}) * {18'd0, rem} + 26'd96;
                    q_rsqrt     = num_rsqrt / 26'd192;
                    inv_rms_q15 <= q_rsqrt[17:0];
                    sh1         <= 7'sd3 + {1'b0, half_e};
                    idx         <= '0;
                    vld_d1      <= 1'b0;
                    st          <= ST_PASS2;
                end

                ST_PASS2: begin
                    vld_d1 <= 1'b1;
                    if (vld_d1) begin
                        logic signed [42:0] prod1, x_norm_q12;
                        logic signed [58:0] prod2;
                        logic signed [43:0] scaled;
                        prod1 = x_rd_data * $signed({1'b0, inv_rms_q15});
                        if (sh1 > 0)
                            x_norm_q12 = (prod1 + (43'sd1 <<< (sh1 - 1))) >>> sh1;
                        else if (sh1 < 0)
                            x_norm_q12 = prod1 <<< (-sh1);
                        else
                            x_norm_q12 = prod1;
                        prod2  = x_norm_q12 * w_rd_data;
                        scaled = (prod2 + (59'sd1 <<< (23 - NORM_FRAC - 1))) >>> (23 - NORM_FRAC);
                        out_valid <= 1'b1;
                        out_idx   <= idx_d1;
                        if (scaled > 44'sd32767)       out_data <= 16'sd32767;
                        else if (scaled < -44'sd32768) out_data <= -16'sd32768;
                        else                           out_data <= scaled[15:0];
                    end
                    if (idx == dim - 1) begin
                        st <= ST_PASS2_DRAIN;
                    end else begin
                        idx <= idx + 11'd1;
                    end
                end

                ST_PASS2_DRAIN: begin
                    // Emit final element (idx_d1 == dim - 1)
                    logic signed [42:0] prod1, x_norm_q12;
                    logic signed [58:0] prod2;
                    logic signed [43:0] scaled;
                    prod1 = x_rd_data * $signed({1'b0, inv_rms_q15});
                    if (sh1 > 0)
                        x_norm_q12 = (prod1 + (43'sd1 <<< (sh1 - 1))) >>> sh1;
                    else if (sh1 < 0)
                        x_norm_q12 = prod1 <<< (-sh1);
                    else
                        x_norm_q12 = prod1;
                    prod2  = x_norm_q12 * w_rd_data;
                    scaled = (prod2 + (59'sd1 <<< (23 - NORM_FRAC - 1))) >>> (23 - NORM_FRAC);
                    out_valid <= 1'b1;
                    out_idx   <= idx_d1;
                    if (scaled > 44'sd32767)       out_data <= 16'sd32767;
                    else if (scaled < -44'sd32768) out_data <= -16'sd32768;
                    else                           out_data <= scaled[15:0];
                    vld_d1 <= 1'b0;
                    done   <= 1'b1;
                    st     <= ST_IDLE;
                end
                default: st <= ST_IDLE;
            endcase
        end
    end
endmodule
