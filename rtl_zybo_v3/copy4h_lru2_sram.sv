// =============================================================================
// copy4h_lru2_sram.sv
// 4-Head Tagged 2-Way LRU Exact DirectByteCopy SRAM (HashFormerV3 `Copy4H`).
//
// Hardware Specs (Zybo Z7-20 XC7Z020):
//   - N-grams: n = {2, 3, 4, 6} (0 multipliers! pure shift+add+XOR `mix32`!)
//   - Storage: 4 x RAMB36E1 configured as 1024 x 36b -> stores BOTH 17b ways
//     ({vld1, tag1[7:0], byte1[7:0], vld0, tag0[7:0], byte0[7:0]} = 34b) in 1 cycle,
//     AND holds BOTH B=1 AND B=2 (2x2048B) streams in the EXACT SAME 4 RAMB36E1 tiles!
//   - 1-cycle 2-way LRU update on a single 1R1W port by latching the 34b slot read
//     at step t-1 (zero RMW stalls!).
//   - Matches train_v3_canonical.py `exact_byte_copy_nway` 100% bit-for-bit!
// =============================================================================
`timescale 1ns/1ps

module copy4h_lru2_sram #(
    parameter int COPY_HEADS = 4,
    parameter int KEY_BITS   = 9,      // 512 slots/head/stream
    parameter int N_STREAMS  = 2       // 1 or 2 (fits same 4 RAMB36E1!)
) (
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic                        blk_reset,
    input  logic [$clog2(N_STREAMS+1)-1:0] stream_id,

    input  logic                        req_valid,
    input  logic [8:0]                  token_in,      // 0..255 raw byte, 256 = BOS

    output logic                        resp_valid,
    output logic [7:0]                  pred_byte [0:COPY_HEADS*2-1],
    output logic [COPY_HEADS*2-1:0]     hit_mask
);
    localparam int N_SLOTS = 1 << KEY_BITS; // 512
    localparam int DEPTH   = 2 * N_SLOTS;   // 1024 -> 1 RAMB36E1 (1024x36b) per head!
    localparam int NGRAMS [0:3] = '{2, 3, 4, 6};

    function automatic logic [31:0] mix32(input logic [31:0] h, input logic [31:0] x);
        mix32 = h ^ (x + 32'h9e3779b9 + (h << 6) + (h >> 2));
    endfunction

    // Per-stream 6-token shift register & byte counter
    logic [8:0]  hist [0:N_STREAMS-1][0:5]; // hist[s][0] = newest (cur), hist[s][5] = t-5
    logic [12:0] step_t [0:N_STREAMS-1];

    // Combinational next-hash for all 4 heads
    logic [KEY_BITS-1:0]  cur_addr [0:COPY_HEADS-1];
    logic [7:0]           cur_tag  [0:COPY_HEADS-1];
    logic [COPY_HEADS-1:0] cur_en;

    always_comb begin
        for (int hi = 0; hi < COPY_HEADS; hi++) begin
            logic [31:0] seed, h1, h2, v;
            seed = 32'h243f6a88 ^ (hi * 32'h85ebca6b);
            h1   = seed;
            h2   = seed ^ 32'h9e3779b9;
            for (int k = 0; k < NGRAMS[hi]; k++) begin
                v  = (k == 0) ? {23'd0, token_in} : {23'd0, hist[stream_id][k-1]};
                h1 = mix32(h1, v);
                h2 = mix32(h2, v ^ (k * 37 + 13));
            end
            cur_addr[hi] = h1[KEY_BITS-1:0];
            cur_tag[hi]  = h2[15:8];
            cur_en[hi]   = (step_t[stream_id] >= NGRAMS[hi]);
        end
    end

    // Shared pipeline control signals
    logic                        vld_d1;
    logic [$clog2(N_STREAMS+1)-1:0] sid_d1;

    genvar hi;
    generate
        for (hi = 0; hi < COPY_HEADS; hi++) begin : gen_copy_head
            // 1024 x 36b Simple Dual Port BRAM -> 1 RAMB36E1 per head (holds 2 streams x 512 x 2 ways!)
            (* ram_style = "block" *)
            logic [33:0] sram [0:DEPTH-1];

            // Private per-head state (clean single-driver per generate instance for Yosys & Vivado!)
            logic                 prev_vld_h  [0:N_STREAMS-1];
            logic [KEY_BITS-1:0]  prev_addr_h [0:N_STREAMS-1];
            logic [7:0]           prev_tag_h  [0:N_STREAMS-1];
            logic [33:0]          prev_slot_h [0:N_STREAMS-1];
            logic [N_SLOTS-1:0]   vld0_mask_h [0:N_STREAMS-1];
            logic [N_SLOTS-1:0]   vld1_mask_h [0:N_STREAMS-1];

            logic                 en_d1_h, bypass_d1_h;
            logic [7:0]           tag_d1_h;
            logic [33:0]          wr_word_d1_h;
            logic [1:0]           rd_vld_d1_h;
            logic [33:0]          ram_rdata_i;

            logic        we;
            logic [9:0]  wr_addr, rd_addr;
            logic [33:0] wr_word, slot_old;
            logic        cur_byte_ok;

            assign cur_byte_ok = (step_t[stream_id] >= 13'd1) && (token_in < 9'd256);
            assign we          = req_valid && cur_byte_ok && prev_vld_h[stream_id];
            assign wr_addr     = {stream_id[0], prev_addr_h[stream_id]};
            assign rd_addr     = {stream_id[0], cur_addr[hi]};

            // Compute exact 2-way LRU updated 34b word from latched prev_slot!
            always_comb begin
                logic       w0_v, w1_v, match0;
                logic [7:0] w0_t, w0_b;
                slot_old = prev_slot_h[stream_id];
                w0_v = slot_old[16]; w0_t = slot_old[15:8]; w0_b = slot_old[7:0];
                w1_v = slot_old[33];
                match0 = w0_v && (w0_t == prev_tag_h[stream_id]) && (w0_b == token_in[7:0]);
                if (match0) begin
                    wr_word = slot_old;
                end else begin
                    wr_word = {w0_v, w0_t, w0_b, 1'b1, prev_tag_h[stream_id], token_in[7:0]};
                end
            end

            always_ff @(posedge clk) begin
                if (we) sram[wr_addr] <= wr_word;
                ram_rdata_i <= sram[rd_addr];
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    for (int s = 0; s < N_STREAMS; s++) begin
                        vld0_mask_h[s] <= '0;
                        vld1_mask_h[s] <= '0;
                        prev_vld_h[s]  <= 1'b0;
                        prev_addr_h[s] <= '0;
                        prev_tag_h[s]  <= '0;
                        prev_slot_h[s] <= '0;
                    end
                    en_d1_h      <= 1'b0;
                    bypass_d1_h  <= 1'b0;
                    tag_d1_h     <= '0;
                    wr_word_d1_h <= '0;
                    rd_vld_d1_h  <= 2'b00;
                end else begin
                    if (blk_reset) begin
                        vld0_mask_h[stream_id] <= '0;
                        vld1_mask_h[stream_id] <= '0;
                        prev_vld_h[stream_id]  <= 1'b0;
                    end else if (req_valid) begin
                        if (we) begin
                            vld0_mask_h[stream_id][prev_addr_h[stream_id]] <= wr_word[16];
                            vld1_mask_h[stream_id][prev_addr_h[stream_id]] <= wr_word[33];
                        end
                        en_d1_h      <= cur_en[hi];
                        tag_d1_h     <= cur_tag[hi];
                        wr_word_d1_h <= wr_word;
                        bypass_d1_h  <= we && (cur_addr[hi] == prev_addr_h[stream_id]);
                        rd_vld_d1_h  <= {vld1_mask_h[stream_id][cur_addr[hi]],
                                         vld0_mask_h[stream_id][cur_addr[hi]]};
                        prev_vld_h[stream_id]  <= cur_en[hi];
                        prev_addr_h[stream_id] <= cur_addr[hi];
                        prev_tag_h[stream_id]  <= cur_tag[hi];
                    end

                    // Latch read slot on response cycle so next step has exact prev_slot for 1-cycle LRU!
                    if (vld_d1 && en_d1_h) begin
                        logic [33:0] eff_slot;
                        eff_slot = bypass_d1_h ? wr_word_d1_h
                                               : {rd_vld_d1_h[1], ram_rdata_i[32:17],
                                                  rd_vld_d1_h[0], ram_rdata_i[15:0]};
                        prev_slot_h[sid_d1] <= eff_slot;
                    end
                end
            end

            // Combinational tag match for Way 0 & Way 1
            always_comb begin
                logic [33:0] eff;
                eff = bypass_d1_h ? wr_word_d1_h
                                  : {rd_vld_d1_h[1], ram_rdata_i[32:17],
                                     rd_vld_d1_h[0], ram_rdata_i[15:0]};
                // Way 0
                if (en_d1_h && eff[16] && (eff[15:8] == tag_d1_h)) begin
                    hit_mask[hi*2 + 0]  = 1'b1;
                    pred_byte[hi*2 + 0] = eff[7:0];
                end else begin
                    hit_mask[hi*2 + 0]  = 1'b0;
                    pred_byte[hi*2 + 0] = 8'd0;
                end
                // Way 1
                if (en_d1_h && eff[33] && (eff[32:25] == tag_d1_h)) begin
                    hit_mask[hi*2 + 1]  = 1'b1;
                    pred_byte[hi*2 + 1] = eff[24:17];
                end else begin
                    hit_mask[hi*2 + 1]  = 1'b0;
                    pred_byte[hi*2 + 1] = 8'd0;
                end
            end
        end
    endgenerate

    // Update shift register & step counter
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_d1 <= 1'b0;
            sid_d1 <= '0;
            for (int s = 0; s < N_STREAMS; s++) begin
                step_t[s] <= '0;
                for (int k = 0; k < 6; k++) hist[s][k] <= '0;
            end
        end else begin
            vld_d1 <= req_valid;
            sid_d1 <= stream_id;
            if (blk_reset) begin
                step_t[stream_id] <= '0;
                for (int k = 0; k < 6; k++) hist[stream_id][k] <= '0;
            end else if (req_valid) begin
                for (int k = 5; k > 0; k--) hist[stream_id][k] <= hist[stream_id][k-1];
                hist[stream_id][0] <= token_in;
                step_t[stream_id]  <= step_t[stream_id] + 13'd1;
            end
        end
    end

    assign resp_valid = vld_d1;
endmodule
