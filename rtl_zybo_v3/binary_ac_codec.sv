// =============================================================================
// binary_ac_codec.sv
// Zero-Divider FPGA Binary Arithmetic Coder (23-bit State / 14-bit Freq, 1 DSP48E1!).
//
// Hardware Features:
//   - STATE_BITS = 23 (range <= 2^23 fits 24u inside Xilinx DSP48E1 25x18 signed!)
//   - FREQ_BITS  = 14 (TOTAL_FREQ = 16,384; division is pure `>> 14` = 0 LUTs!)
//   - ZERO dividers in BOTH encoder AND decoder!
//     * Encoder: split = low + ((range * p0_freq) >> 14) - 1; bit==0 -> high=split, bit==1 -> low=split+1
//     * Decoder: compare `value <= split` -> bit=0/1! Exact bit-identical inverse!
//   - Matches zybo_fpga_golden.py `FPGABinaryAC(23, 14)` 100% bit-for-bit!
// =============================================================================
`timescale 1ns/1ps

module binary_ac_codec #(
    parameter int STATE_BITS = 23,
    parameter int FREQ_BITS  = 14
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Mode & block control
    input  logic                    mode_decode,   // 0 = encode, 1 = decode
    input  logic                    blk_start,
    input  logic                    enc_flush,     // pulse after last bit in encode mode
    output logic                    enc_flush_done, // pulses 1 cycle when final flush bits finish

    // Symbol bit interface (8 bits/byte from bit-tree probability generator)
    input  logic                    sym_valid,
    input  logic                    sym_bit_in,    // used in encode mode
    input  logic [FREQ_BITS-1:0]    p0_freq,       // in [1, 2^FREQ_BITS - 1]
    output logic                    sym_ready,
    output logic                    dec_bit_valid,
    output logic                    dec_bit_out,

    // Compressed bitstream output (encode mode, 1 bit/cycle during renorm)
    output logic                    bs_out_valid,
    output logic                    bs_out_bit,

    // Compressed bitstream input (decode mode, 1 bit/cycle on demand)
    output logic                    bs_in_req,
    input  logic                    bs_in_bit
);
    localparam logic [STATE_BITS-1:0] MASK    = {STATE_BITS{1'b1}};
    localparam logic [STATE_BITS-1:0] HALF    = 1 << (STATE_BITS - 1);
    localparam logic [STATE_BITS-1:0] QUARTER = 1 << (STATE_BITS - 2);
    localparam logic [STATE_BITS-1:0] THREE_Q = 3 * QUARTER;

    typedef enum logic [2:0] {
        ST_IDLE, ST_DEC_INIT, ST_READY, ST_RENORM, ST_EMIT_PEND, ST_FLUSH
    } state_t;
    state_t st;

    logic [STATE_BITS-1:0] low, high, value;
    logic [15:0]           pending;
    logic [5:0]            init_cnt;
    logic                  emit_val;
    logic                  flushing;

    // Single DSP48E1 (24u x 14u -> 38u, right shift by 14!)
    logic [STATE_BITS:0]             rng_val;
    logic [STATE_BITS+FREQ_BITS:0]   prod;
    logic [STATE_BITS-1:0]           split;

    assign rng_val   = {1'b0, high} - {1'b0, low} + {{STATE_BITS{1'b0}}, 1'b1};
    assign prod      = rng_val * {{(STATE_BITS+1){1'b0}}, p0_freq};
    assign split     = low + prod[STATE_BITS+FREQ_BITS-1 : FREQ_BITS] - {{(STATE_BITS-1){1'b0}}, 1'b1};
    assign sym_ready = (st == ST_READY);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st            <= ST_IDLE;
            low           <= '0;
            high          <= MASK;
            value         <= '0;
            pending       <= '0;
            init_cnt       <= '0;
            emit_val       <= 1'b0;
            flushing       <= 1'b0;
            enc_flush_done <= 1'b0;
            dec_bit_valid  <= 1'b0;
            dec_bit_out    <= 1'b0;
            bs_out_valid   <= 1'b0;
            bs_out_bit     <= 1'b0;
            bs_in_req      <= 1'b0;
        end else begin
            enc_flush_done <= 1'b0;
            dec_bit_valid  <= 1'b0;
            bs_out_valid   <= 1'b0;
            bs_in_req      <= 1'b0;

            if (blk_start) begin
                low      <= '0;
                high     <= MASK;
                value    <= '0;
                pending  <= '0;
                init_cnt <= '0;
                flushing <= 1'b0;
                st       <= mode_decode ? ST_DEC_INIT : ST_READY;
            end else begin
                case (st)
                    ST_DEC_INIT: begin
                        bs_in_req <= 1'b1;
                        value     <= {value[STATE_BITS-2:0], bs_in_bit};
                        if (init_cnt == STATE_BITS[5:0] - 6'd1) st <= ST_READY;
                        else init_cnt <= init_cnt + 6'd1;
                    end

                    ST_READY: begin
                        if (enc_flush && !mode_decode) begin
                            pending  <= pending + 16'd1;
                            emit_val <= (low < QUARTER) ? 1'b0 : 1'b1;
                            flushing <= 1'b1;
                            st       <= ST_FLUSH;
                        end else if (sym_valid) begin
                            if (!mode_decode) begin
                                if (sym_bit_in == 1'b0) high <= split;
                                else                    low  <= split + {{(STATE_BITS-1){1'b0}}, 1'b1};
                            end else begin
                                dec_bit_valid <= 1'b1;
                                if (value <= split) begin
                                    dec_bit_out <= 1'b0;
                                    high        <= split;
                                end else begin
                                    dec_bit_out <= 1'b1;
                                    low         <= split + {{(STATE_BITS-1){1'b0}}, 1'b1};
                                end
                            end
                            st <= ST_RENORM;
                        end
                    end

                    ST_RENORM: begin
                        logic [STATE_BITS-1:0] lo_sub, hi_sub, val_sub;
                        if (high < HALF) begin
                            low  <= {low[STATE_BITS-2:0], 1'b0};
                            high <= {high[STATE_BITS-2:0], 1'b1};
                            if (!mode_decode) begin
                                bs_out_valid <= 1'b1;
                                bs_out_bit   <= 1'b0;
                                emit_val     <= 1'b1;
                                if (pending > 16'd0) st <= ST_EMIT_PEND;
                            end else begin
                                bs_in_req <= 1'b1;
                                value     <= {value[STATE_BITS-2:0], bs_in_bit};
                            end
                        end else if (low >= HALF) begin
                            lo_sub  = low - HALF;
                            hi_sub  = high - HALF;
                            val_sub = value - HALF;
                            low     <= {lo_sub[STATE_BITS-2:0], 1'b0};
                            high    <= {hi_sub[STATE_BITS-2:0], 1'b1};
                            if (!mode_decode) begin
                                bs_out_valid <= 1'b1;
                                bs_out_bit   <= 1'b1;
                                emit_val     <= 1'b0;
                                if (pending > 16'd0) st <= ST_EMIT_PEND;
                            end else begin
                                bs_in_req <= 1'b1;
                                value     <= {val_sub[STATE_BITS-2:0], bs_in_bit};
                            end
                        end else if (low >= QUARTER && high < THREE_Q) begin
                            lo_sub  = low - QUARTER;
                            hi_sub  = high - QUARTER;
                            val_sub = value - QUARTER;
                            low     <= {lo_sub[STATE_BITS-2:0], 1'b0};
                            high    <= {hi_sub[STATE_BITS-2:0], 1'b1};
                            if (!mode_decode) begin
                                pending <= pending + 16'd1;
                            end else begin
                                bs_in_req <= 1'b1;
                                value     <= {val_sub[STATE_BITS-2:0], bs_in_bit};
                            end
                        end else begin
                            st <= ST_READY;
                        end
                    end

                    ST_EMIT_PEND: begin
                        bs_out_valid <= 1'b1;
                        bs_out_bit   <= emit_val;
                        pending      <= pending - 16'd1;
                        if (pending == 16'd1) begin
                            if (flushing) begin
                                flushing       <= 1'b0;
                                enc_flush_done <= 1'b1;
                                st             <= ST_IDLE;
                            end else begin
                                st <= ST_RENORM;
                            end
                        end
                    end

                    ST_FLUSH: begin
                        bs_out_valid <= 1'b1;
                        bs_out_bit   <= emit_val;
                        emit_val     <= ~emit_val;
                        if (pending > 16'd0) begin
                            st <= ST_EMIT_PEND;
                        end else begin
                            flushing       <= 1'b0;
                            enc_flush_done <= 1'b1;
                            st             <= ST_IDLE;
                        end
                    end

                    default: st <= ST_IDLE;
                endcase
            end
        end
    end
endmodule
