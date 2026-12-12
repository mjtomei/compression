// =============================================================================
// bigram_emb_unit.sv
// Multiplier-Free Byte Embedding (`emb`) + Bigram Embedding (`bi_emb`) Lookup Unit.
//
// Zybo Z7-20 Memory Packing (D_MODEL = 288):
//   - emb (256 x 288) @ INT6_row: 12 vals / 72b word -> 24 words/row -> 6144 x 72b = 12 RAMB36E1 EXACT!
//     (BOS token 256 stored separately in tiny 288 x 16b ROM!)
//   - bi_emb (256 x 288) @ INT4_row: 18 vals / 72b word -> 16 words/row -> 4096 x 72b = 8 RAMB36E1 EXACT!
//   - Multiplier-free Bigram hash: idx = ((x<<7) + (x<<1) + x + (p1<<4) + p1) & 255, with p1[0]=0!
//   - Outputs 288 INT24 (Q16.8) values: h0 = dequant(emb[x]) + dequant(bi_emb[idx]).
// =============================================================================
`timescale 1ns/1ps

module bigram_emb_unit #(
    parameter int D_MODEL      = 288,
    parameter int EMB_BITS     = 6,     // 6 (12 RAMB36E1) or 4 (8 RAMB36E1)
    parameter int BI_EMB_BITS  = 4,     // 4 (8 RAMB36E1) or 6 (12 RAMB36E1)
    parameter int BIGRAM_SLOTS = 256,
    parameter int N_STREAMS    = 2,
    parameter string MEM_DIR   = "zybo_v3_export/mem"
) (
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic                        blk_reset,
    input  logic [$clog2(N_STREAMS+1)-1:0] stream_id,

    input  logic                        start,
    input  logic [8:0]                  token_in,  // 0..255 raw byte, 256 = BOS

    output logic                        out_valid,
    output logic [8:0]                  out_idx,   // 0..287
    output logic signed [23:0]          out_h0,    // Q16.8 INT24
    output logic                        done
);
    localparam int EMB_PER_W = 72 / EMB_BITS;      // 12 for INT6
    localparam int BI_PER_W  = 72 / BI_EMB_BITS;   // 18 for INT4
    localparam int EMB_WORDS = 256 * (D_MODEL / EMB_PER_W); // 6144
    localparam int BI_WORDS  = BIGRAM_SLOTS * (D_MODEL / BI_PER_W); // 4096

    (* rom_style = "block" *) logic [71:0] emb_rom    [0:EMB_WORDS-1];
    (* rom_style = "block" *) logic [71:0] bi_rom     [0:BI_WORDS-1];
    logic [15:0] emb_sc_rom [0:256];
    logic [15:0] bi_sc_rom  [0:BIGRAM_SLOTS-1];
    logic signed [15:0] bos_rom [0:D_MODEL-1];

    initial begin
        $readmemh($sformatf("%s/emb_int%0d.mem", MEM_DIR, EMB_BITS), emb_rom);
        $readmemh($sformatf("%s/bi_emb_int%0d.mem", MEM_DIR, BI_EMB_BITS), bi_rom);
        $readmemh($sformatf("%s/emb_scales_uq1_15.mem", MEM_DIR), emb_sc_rom);
        $readmemh($sformatf("%s/bi_emb_scales_uq1_15.mem", MEM_DIR), bi_sc_rom);
        $readmemh($sformatf("%s/bos_emb_q8_8.mem", MEM_DIR), bos_rom);
    end

    logic [8:0] prev_tok [0:N_STREAMS-1];

    // Multiplier-free Bigram index: (131*x + 17*p1) & 255
    logic [7:0] bi_idx_comb;
    always_comb begin
        logic [15:0] x131, p17;
        x131 = ({7'd0, token_in} << 7) + ({7'd0, token_in} << 1) + {7'd0, token_in};
        p17  = ({7'd0, prev_tok[stream_id]} << 4) + {7'd0, prev_tok[stream_id]};
        bi_idx_comb = (x131 + p17) & (BIGRAM_SLOTS - 1);
    end

    logic        busy;
    logic [8:0]  ch_idx;
    logic [8:0]  tok_r;
    logic [7:0]  bi_r;
    logic [15:0] e_sc_r, b_sc_r;

    logic [71:0] emb_word_r, bi_word_r;
    logic signed [15:0] bos_val_r;
    logic [8:0]  ch_d1;
    logic        vld_d1;

    localparam int EMB_W_PER_ROW = D_MODEL / EMB_PER_W;
    localparam int BI_W_PER_ROW  = D_MODEL / BI_PER_W;
    logic [12:0] emb_addr;
    logic [11:0] bi_addr;
    assign emb_addr = tok_r[7:0] * EMB_W_PER_ROW + (ch_idx / EMB_PER_W);
    assign bi_addr  = bi_r * BI_W_PER_ROW + (ch_idx / BI_PER_W);

    always_ff @(posedge clk) begin
        emb_word_r <= emb_rom[emb_addr];
        bi_word_r  <= bi_rom[bi_addr];
        bos_val_r  <= bos_rom[ch_idx];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy      <= 1'b0;
            ch_idx    <= '0;
            ch_d1     <= '0;
            vld_d1    <= 1'b0;
            tok_r     <= '0;
            bi_r      <= '0;
            e_sc_r    <= '0;
            b_sc_r    <= '0;
            out_valid <= 1'b0;
            out_idx   <= '0;
            out_h0    <= '0;
            done      <= 1'b0;
            for (int s = 0; s < N_STREAMS; s++) prev_tok[s] <= 9'd0;
        end else begin
            done      <= 1'b0;
            out_valid <= 1'b0;
            ch_d1     <= ch_idx;

            if (blk_reset) begin
                prev_tok[stream_id] <= 9'd0;
            end else if (start && !busy) begin
                busy                <= 1'b1;
                ch_idx              <= 9'd0;
                tok_r               <= token_in;
                bi_r                <= bi_idx_comb;
                e_sc_r              <= emb_sc_rom[token_in[7:0]];
                b_sc_r              <= bi_sc_rom[bi_idx_comb];
                prev_tok[stream_id] <= token_in;
                vld_d1              <= 1'b0;
            end else if (busy) begin
                vld_d1 <= 1'b1;
                if (ch_idx == D_MODEL - 1) begin
                    busy <= 1'b0;
                end else begin
                    ch_idx <= ch_idx + 9'd1;
                end
            end else begin
                vld_d1 <= 1'b0;
            end

            if (vld_d1) begin
                logic signed [EMB_BITS-1:0]    eq_i;
                logic signed [BI_EMB_BITS-1:0] bq_i;
                logic signed [23:0]            e_q8, b_q8;
                eq_i = emb_word_r[(ch_d1 % EMB_PER_W) * EMB_BITS +: EMB_BITS];
                bq_i = bi_word_r[(ch_d1 % BI_PER_W) * BI_EMB_BITS +: BI_EMB_BITS];
                e_q8 = (tok_r == 9'd256)
                    ? $signed({{8{bos_val_r[15]}}, bos_val_r})
                    : (($signed(eq_i) * $signed({1'b0, e_sc_r}) + 24'sd64) >>> 7); // UQ1.15 -> Q8.8
                b_q8 = ($signed(bq_i) * $signed({1'b0, b_sc_r}) + 24'sd64) >>> 7;
                out_valid <= 1'b1;
                out_idx   <= ch_d1;
                out_h0    <= e_q8 + b_q8;
                if (ch_d1 == D_MODEL - 1) done <= 1'b1;
            end
        end
    end
endmodule
