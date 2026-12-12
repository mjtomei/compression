// =============================================================================
// hash_sram_1r1w.sv
// 100% Tied-Key (k == q) Dense 1-Slot 1R1W Inline Binary-Key Hash SRAM.
//
// Zybo Z7-20 Mapping (2L x 8H x 512 x 16b = 16 KB/stream):
//   - Uses 8 x RAMB18E1 (1024 x 18b) = 4 RAMB36E1 per stream (1-cycle 8H parallel!).
//   - Layer 0 uses addresses [0..511], Layer 1 uses [512..1023] in the SAME 8 banks!
//   - 1-cycle block reset via flip-flop valid bitmask (or BRAM clear).
//   - EXACT HashFormerV3 causal timing:
//       At t == 0: latch q_addr_prev = q_addr, return 0 (miss).
//       At t >= 1: WRITE {vld=1, v_bits[t]} at q_addr_prev[layer],
//                  READ  q_addr[t] WITH write-before-read forwarding if q_addr == q_addr_prev!
// =============================================================================
`timescale 1ns/1ps

module hash_sram_1r1w #(
    parameter int N_LAYERS  = 2,
    parameter int N_HEADS   = 8,
    parameter int KEY_BITS  = 9,
    parameter int VAL_BITS  = 16,
    parameter int N_STREAMS = 1  // 1 or 2 (B=2 for 2x2048B parallel!)
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // 1-cycle reset for a stream at start of each 4KB (or 2KB) block
    input  logic                        blk_reset,
    input  logic [$clog2(N_STREAMS+1)-1:0] stream_id,

    // Access interface (1 cycle latency)
    input  logic                        req_valid,
    input  logic                        layer_id,          // 0 or 1
    input  logic                        is_t0,             // 1 on first byte of block (BOS)
    input  logic [KEY_BITS-1:0]         q_addr [0:N_HEADS-1],
    input  logic [VAL_BITS-1:0]         v_bits [0:N_HEADS-1], // 1 -> +1, 0 -> -1

    output logic                        resp_valid,
    output logic [N_HEADS-1:0]          hit_mask,
    output logic [VAL_BITS-1:0]         val_out [0:N_HEADS-1]
);
    localparam int N_SLOTS = 1 << KEY_BITS; // 512
    localparam int DEPTH   = N_STREAMS * N_LAYERS * N_SLOTS;
    localparam int ADDR_W  = $clog2(DEPTH);

    // Per-head private state is declared INSIDE gen_head_bank for clean Yosys/Vivado synthesis!
    logic                resp_vld_r;
    logic [N_HEADS-1:0]  hit_r;

    genvar h;
    generate
        for (h = 0; h < N_HEADS; h++) begin : gen_head_bank
            // Simple Dual Port (1R1W) BRAM -> 1 RAMB18E1 (1024x18b) for B=1, 1 RAMB36E1 (2048x18b) for B=2!
            (* ram_style = "block" *)
            logic [VAL_BITS-1:0] sram [0:DEPTH-1];

            logic [KEY_BITS-1:0] q_addr_prev_h [0:N_STREAMS-1][0:N_LAYERS-1];
            logic [N_SLOTS-1:0]  vld_mask_h    [0:N_STREAMS-1][0:N_LAYERS-1];
            logic                hit_h, bypass_h;
            logic [VAL_BITS-1:0] v_bits_d1_h;
            logic [VAL_BITS-1:0] ram_rdata_h;

            logic [ADDR_W-1:0] wr_addr, rd_addr;
            logic              we;
            logic [KEY_BITS-1:0] prev_a;

            assign prev_a  = q_addr_prev_h[stream_id][layer_id];
            assign wr_addr = (N_STREAMS == 1) ? {layer_id, prev_a}
                                              : {stream_id[0], layer_id, prev_a};
            assign rd_addr = (N_STREAMS == 1) ? {layer_id, q_addr[h]}
                                              : {stream_id[0], layer_id, q_addr[h]};
            assign we      = req_valid && !is_t0;

            always_ff @(posedge clk) begin
                if (we) sram[wr_addr] <= v_bits[h];
                ram_rdata_h <= sram[rd_addr];
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    for (int s = 0; s < N_STREAMS; s++) begin
                        for (int l = 0; l < N_LAYERS; l++) begin
                            vld_mask_h[s][l]    <= '0;
                            q_addr_prev_h[s][l] <= '0;
                        end
                    end
                    hit_h       <= 1'b0;
                    bypass_h    <= 1'b0;
                    v_bits_d1_h <= '0;
                end else begin
                    if (blk_reset) begin
                        for (int l = 0; l < N_LAYERS; l++) begin
                            vld_mask_h[stream_id][l]    <= '0;
                            q_addr_prev_h[stream_id][l] <= '0;
                        end
                    end else if (req_valid) begin
                        q_addr_prev_h[stream_id][layer_id] <= q_addr[h];
                        v_bits_d1_h <= v_bits[h];
                        if (is_t0) begin
                            hit_h    <= 1'b0;
                            bypass_h <= 1'b0;
                        end else begin
                            // Write {vld=1, v_bits[t]} at prev_a BEFORE read q_addr[t]!
                            vld_mask_h[stream_id][layer_id][prev_a] <= 1'b1;
                            if (q_addr[h] == prev_a) begin
                                hit_h    <= 1'b1;
                                bypass_h <= 1'b1; // write-before-read forwarding!
                            end else begin
                                hit_h    <= vld_mask_h[stream_id][layer_id][q_addr[h]];
                                bypass_h <= 1'b0;
                            end
                        end
                    end
                end
            end

            assign hit_r[h]   = hit_h;
            assign val_out[h] = hit_h ? (bypass_h ? v_bits_d1_h : ram_rdata_h) : '0;
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) resp_vld_r <= 1'b0;
        else        resp_vld_r <= req_valid;
    end

    assign resp_valid = resp_vld_r;
    assign hit_mask   = hit_r;
endmodule
