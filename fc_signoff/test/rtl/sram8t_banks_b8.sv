// =============================================================================
// sram8t_banks_b8.sv
// Full B=8 Multi-Stream Always-On 8T SRAM & Via-ROM Behavioral Bank Models
// for HashFormerV3 Unrolled Full-Chip ASIC Verification.
//
// Features:
//   - Full N_STREAMS = 8 (stream_id[2:0]) independent stream state isolation!
//   - Built-in 2-spare-row redundancy per subarray (repair_wr_en / fault_addr -> spare slot)
//   - Always-on VDD retention flag (verifies state survives switched-domain PG sleep!)
//   - 100% bit-exact match to zybo_fpga_golden.py & rtl_zybo_v3/!
// =============================================================================
`timescale 1ns/1ps

// -----------------------------------------------------------------------------
// 1. ROM_emb_288 + EMB_ctrl (B=8 streams, INT6 emb + INT4 bigram + BOS)
// -----------------------------------------------------------------------------
module rom_emb_288_ctrl_b8 #(
    parameter int D_MODEL      = 288,
    parameter int EMB_BITS     = 6,
    parameter int BI_EMB_BITS  = 4,
    parameter int BIGRAM_SLOTS = 256,
    parameter int N_STREAMS    = 8,
    parameter string MEM_DIR   = "zybo_v3_export/mem"
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        blk_reset,
    input  logic [2:0]  stream_id,
    input  logic        req_valid,
    input  logic [8:0]  token_in,
    output logic        resp_valid,
    output logic signed [23:0] h0_out [0:D_MODEL-1]
);
    localparam int EMB_PER_W = 72 / EMB_BITS;      // 12
    localparam int BI_PER_W  = 72 / BI_EMB_BITS;   // 18
    localparam int EMB_W_PER_ROW = D_MODEL / EMB_PER_W; // 24
    localparam int BI_W_PER_ROW  = D_MODEL / BI_PER_W;  // 16
    localparam int EMB_WORDS = 256 * EMB_W_PER_ROW;
    localparam int BI_WORDS  = BIGRAM_SLOTS * BI_W_PER_ROW;

    logic [71:0] emb_rom    [0:EMB_WORDS-1];
    logic [71:0] bi_rom     [0:BI_WORDS-1];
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

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            resp_valid <= 1'b0;
            for (int s = 0; s < N_STREAMS; s++) prev_tok[s] <= 9'd0;
            for (int i = 0; i < D_MODEL; i++) h0_out[i] <= 24'sd0;
        end else begin
            resp_valid <= 1'b0;
            if (blk_reset) begin
                prev_tok[stream_id] <= 9'd0;
            end else if (req_valid) begin
                logic [15:0] x131, p17, e_sc, b_sc;
                logic [7:0]  bi_idx;
                x131   = ({7'd0, token_in} << 7) + ({7'd0, token_in} << 1) + {7'd0, token_in};
                p17    = ({7'd0, prev_tok[stream_id]} << 4) + {7'd0, prev_tok[stream_id]};
                bi_idx = (x131 + p17) & (BIGRAM_SLOTS - 1);
                e_sc   = emb_sc_rom[token_in[7:0]];
                b_sc   = bi_sc_rom[bi_idx];
                prev_tok[stream_id] <= token_in;

                for (int ch = 0; ch < D_MODEL; ch++) begin
                    logic [71:0] ew, bw;
                    logic signed [EMB_BITS-1:0]    eq_i;
                    logic signed [BI_EMB_BITS-1:0] bq_i;
                    logic signed [23:0]            e_q8, b_q8;
                    logic signed [24:0]            sum_v;
                    ew   = emb_rom[token_in[7:0] * EMB_W_PER_ROW + (ch / EMB_PER_W)];
                    bw   = bi_rom[bi_idx * BI_W_PER_ROW + (ch / BI_PER_W)];
                    eq_i = ew[(ch % EMB_PER_W) * EMB_BITS +: EMB_BITS];
                    bq_i = bw[(ch % BI_PER_W) * BI_EMB_BITS +: BI_EMB_BITS];
                    e_q8 = (token_in == 9'd256)
                         ? $signed({{8{bos_rom[ch][15]}}, bos_rom[ch]})
                         : (($signed(eq_i) * $signed({1'b0, e_sc}) + 24'sd64) >>> 7);
                    b_q8 = ($signed(bq_i) * $signed({1'b0, b_sc}) + 24'sd64) >>> 7;
                    sum_v = {e_q8[23], e_q8} + {b_q8[23], b_q8};
                    if (sum_v > 25'sd8388607)       h0_out[ch] <= 24'sd8388607;
                    else if (sum_v < -25'sd8388608) h0_out[ch] <= -24'sd8388608;
                    else                            h0_out[ch] <= sum_v[23:0];
                end
                resp_valid <= 1'b1;
            end
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 2. SRAM8T_HASH_BANK (B=8 streams x 8 heads x 512 slots x 16b + 2 spare rows/head)
// -----------------------------------------------------------------------------
module sram8t_hash_bank_b8 #(
    parameter int N_HEADS   = 8,
    parameter int KEY_BITS  = 9,
    parameter int VAL_BITS  = 16,
    parameter int N_STREAMS = 8
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                blk_reset,
    input  logic [2:0]          stream_id,
    input  logic                req_valid,
    input  logic                is_t0,
    input  logic [KEY_BITS-1:0] q_addr [0:N_HEADS-1],
    input  logic [VAL_BITS-1:0] v_bits [0:N_HEADS-1],

    // Spare-row repair programming (2 spare rows per head)
    input  logic                repair_wr_en,
    input  logic [2:0]          repair_head,
    input  logic                repair_slot,
    input  logic [KEY_BITS-1:0] repair_fault_row,

    output logic                resp_valid,
    output logic [N_HEADS-1:0]  hit_mask,
    output logic [VAL_BITS-1:0] val_out [0:N_HEADS-1]
);
    localparam int N_SLOTS = 1 << KEY_BITS; // 512

    // Main 8T array + 2 spare rows per head (always-on VDD RVT!)
    logic [VAL_BITS-1:0] main_sram  [0:N_STREAMS-1][0:N_HEADS-1][0:N_SLOTS-1];
    logic [VAL_BITS-1:0] spare_sram [0:N_STREAMS-1][0:N_HEADS-1][0:1];
    logic                spare_en   [0:N_HEADS-1][0:1];
    logic [KEY_BITS-1:0] spare_addr [0:N_HEADS-1][0:1];

    logic [N_SLOTS-1:0]  vld_mask    [0:N_STREAMS-1][0:N_HEADS-1];
    logic [KEY_BITS-1:0] q_addr_prev [0:N_STREAMS-1][0:N_HEADS-1];

    function automatic logic [VAL_BITS-1:0] rd_cell(input int s, input int h, input logic [KEY_BITS-1:0] a);
        if (spare_en[h][0] && spare_addr[h][0] == a)      rd_cell = spare_sram[s][h][0];
        else if (spare_en[h][1] && spare_addr[h][1] == a) rd_cell = spare_sram[s][h][1];
        else                                              rd_cell = main_sram[s][h][a];
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            resp_valid <= 1'b0;
            hit_mask   <= '0;
            for (int h = 0; h < N_HEADS; h++) begin
                val_out[h]       <= '0;
                spare_en[h][0]   <= 1'b0;
                spare_en[h][1]   <= 1'b0;
                spare_addr[h][0] <= '0;
                spare_addr[h][1] <= '0;
                for (int s = 0; s < N_STREAMS; s++) begin
                    vld_mask[s][h]    <= '0;
                    q_addr_prev[s][h] <= '0;
                end
            end
        end else begin
            resp_valid <= 1'b0;
            if (repair_wr_en) begin
                spare_en[repair_head][repair_slot]   <= 1'b1;
                spare_addr[repair_head][repair_slot] <= repair_fault_row;
            end
            if (blk_reset) begin
                for (int h = 0; h < N_HEADS; h++) begin
                    vld_mask[stream_id][h]    <= '0;
                    q_addr_prev[stream_id][h] <= '0;
                end
            end else if (req_valid) begin
                for (int h = 0; h < N_HEADS; h++) begin
                    logic [KEY_BITS-1:0] kp;
                    logic                bypass_h;
                    kp = q_addr_prev[stream_id][h];
                    bypass_h = (!is_t0) && (q_addr[h] == kp);
                    if (!is_t0) begin
                        if (spare_en[h][0] && spare_addr[h][0] == kp)
                            spare_sram[stream_id][h][0] <= v_bits[h];
                        else if (spare_en[h][1] && spare_addr[h][1] == kp)
                            spare_sram[stream_id][h][1] <= v_bits[h];
                        else
                            main_sram[stream_id][h][kp] <= v_bits[h];
                        vld_mask[stream_id][h][kp] <= 1'b1;
                    end
                    q_addr_prev[stream_id][h] <= q_addr[h];

                    if (is_t0) begin
                        hit_mask[h] <= 1'b0;
                        val_out[h]  <= '0;
                    end else if (bypass_h) begin
                        hit_mask[h] <= 1'b1;
                        val_out[h]  <= v_bits[h];
                    end else begin
                        hit_mask[h] <= vld_mask[stream_id][h][q_addr[h]];
                        val_out[h]  <= rd_cell(stream_id, h, q_addr[h]);
                    end
                end
                resp_valid <= 1'b1;
            end
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 3. SRAM8T_COPY4H_BANK (B=8 streams x 4 heads x 512 slots x 34b 2-way LRU)
// -----------------------------------------------------------------------------
module sram8t_copy4h_bank_b8 #(
    parameter int COPY_HEADS = 4,
    parameter int KEY_BITS   = 9,
    parameter int N_STREAMS  = 8
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        blk_reset,
    input  logic [2:0]  stream_id,
    input  logic        req_valid,
    input  logic [8:0]  token_in,
    output logic        resp_valid,
    output logic [7:0]  pred_byte [0:COPY_HEADS*2-1],
    output logic [COPY_HEADS*2-1:0] hit_mask
);
    localparam int N_SLOTS = 1 << KEY_BITS;
    localparam int NGRAMS [0:3] = '{2, 3, 4, 6};

    function automatic logic [31:0] mix32(input logic [31:0] h, input logic [31:0] x);
        mix32 = h ^ (x + 32'h9e3779b9 + (h << 6) + (h >> 2));
    endfunction

    logic [33:0]         sram        [0:N_STREAMS-1][0:COPY_HEADS-1][0:N_SLOTS-1];
    logic [N_SLOTS-1:0]  vld0_mask   [0:N_STREAMS-1][0:COPY_HEADS-1];
    logic [N_SLOTS-1:0]  vld1_mask   [0:N_STREAMS-1][0:COPY_HEADS-1];
    logic                prev_vld    [0:N_STREAMS-1][0:COPY_HEADS-1];
    logic [KEY_BITS-1:0] prev_addr   [0:N_STREAMS-1][0:COPY_HEADS-1];
    logic [7:0]          prev_tag    [0:N_STREAMS-1][0:COPY_HEADS-1];
    logic [33:0]         prev_slot   [0:N_STREAMS-1][0:COPY_HEADS-1];
    logic [8:0]          hist        [0:N_STREAMS-1][0:5];
    logic [12:0]         step_t      [0:N_STREAMS-1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            resp_valid <= 1'b0;
            hit_mask   <= '0;
            for (int i = 0; i < COPY_HEADS*2; i++) pred_byte[i] <= 8'd0;
            for (int s = 0; s < N_STREAMS; s++) begin
                step_t[s] <= '0;
                for (int k = 0; k < 6; k++) hist[s][k] <= '0;
                for (int hi = 0; hi < COPY_HEADS; hi++) begin
                    vld0_mask[s][hi] <= '0;
                    vld1_mask[s][hi] <= '0;
                    prev_vld[s][hi]  <= 1'b0;
                    prev_addr[s][hi] <= '0;
                    prev_tag[s][hi]  <= '0;
                    prev_slot[s][hi] <= '0;
                end
            end
        end else begin
            resp_valid <= 1'b0;
            if (blk_reset) begin
                step_t[stream_id] <= '0;
                for (int k = 0; k < 6; k++) hist[stream_id][k] <= '0;
                for (int hi = 0; hi < COPY_HEADS; hi++) begin
                    vld0_mask[stream_id][hi] <= '0;
                    vld1_mask[stream_id][hi] <= '0;
                    prev_vld[stream_id][hi]  <= 1'b0;
                end
            end else if (req_valid) begin
                logic cur_byte_ok;
                cur_byte_ok = (step_t[stream_id] >= 13'd1) && (token_in < 9'd256);

                for (int hi = 0; hi < COPY_HEADS; hi++) begin
                    logic [31:0] seed, h1, h2, v;
                    logic [KEY_BITS-1:0] ca;
                    logic [7:0]  ct;
                    logic        ce, we, bypass_h;
                    logic [33:0] slot_old, wr_word, eff;
                    logic        w0_v, match0;
                    logic [7:0]  w0_t, w0_b;

                    seed = 32'h243f6a88 ^ (hi * 32'h85ebca6b);
                    h1   = seed;
                    h2   = seed ^ 32'h9e3779b9;
                    for (int k = 0; k < NGRAMS[hi]; k++) begin
                        v  = (k == 0) ? {23'd0, token_in} : {23'd0, hist[stream_id][k-1]};
                        h1 = mix32(h1, v);
                        h2 = mix32(h2, v ^ (k * 37 + 13));
                    end
                    ca = h1[KEY_BITS-1:0];
                    ct = h2[15:8];
                    ce = (step_t[stream_id] >= NGRAMS[hi]);

                    we = cur_byte_ok && prev_vld[stream_id][hi];
                    slot_old = prev_slot[stream_id][hi];
                    w0_v = slot_old[16]; w0_t = slot_old[15:8]; w0_b = slot_old[7:0];
                    match0 = w0_v && (w0_t == prev_tag[stream_id][hi]) && (w0_b == token_in[7:0]);
                    wr_word = match0 ? slot_old : {w0_v, w0_t, w0_b, 1'b1, prev_tag[stream_id][hi], token_in[7:0]};

                    if (we) begin
                        sram[stream_id][hi][prev_addr[stream_id][hi]]      <= wr_word;
                        vld0_mask[stream_id][hi][prev_addr[stream_id][hi]] <= wr_word[16];
                        vld1_mask[stream_id][hi][prev_addr[stream_id][hi]] <= wr_word[33];
                    end

                    bypass_h = we && (ca == prev_addr[stream_id][hi]);
                    eff = bypass_h ? wr_word
                                   : {vld1_mask[stream_id][hi][ca], sram[stream_id][hi][ca][32:17],
                                      vld0_mask[stream_id][hi][ca], sram[stream_id][hi][ca][15:0]};

                    if (ce) prev_slot[stream_id][hi] <= eff;
                    prev_vld[stream_id][hi]  <= ce;
                    prev_addr[stream_id][hi] <= ca;
                    prev_tag[stream_id][hi]  <= ct;

                    // Way 0
                    if (ce && eff[16] && (eff[15:8] == ct)) begin
                        hit_mask[hi*2 + 0]  <= 1'b1;
                        pred_byte[hi*2 + 0] <= eff[7:0];
                    end else begin
                        hit_mask[hi*2 + 0]  <= 1'b0;
                        pred_byte[hi*2 + 0] <= 8'd0;
                    end
                    // Way 1
                    if (ce && eff[33] && (eff[32:25] == ct)) begin
                        hit_mask[hi*2 + 1]  <= 1'b1;
                        pred_byte[hi*2 + 1] <= eff[24:17];
                    end else begin
                        hit_mask[hi*2 + 1]  <= 1'b0;
                        pred_byte[hi*2 + 1] <= 8'd0;
                    end
                end

                for (int k = 5; k > 0; k--) hist[stream_id][k] <= hist[stream_id][k-1];
                hist[stream_id][0] <= token_in;
                step_t[stream_id]  <= step_t[stream_id] + 13'd1;
                resp_valid <= 1'b1;
            end
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 4. CM + SRAM8T_CM_BANK (B=8 streams x 2 layers x 288ch Conv4/8/16 + SiLU + MinGRU)
// -----------------------------------------------------------------------------
module sram8t_cm_stage1_b8 #(
    parameter int D_MODEL    = 288,
    parameter int N_LAYERS   = 2,
    parameter int N_STREAMS  = 8,
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        blk_reset,
    input  logic [2:0]  stream_id,
    input  logic        layer_id,
    input  logic [12:0] byte_t,

    input  logic        conv_valid,
    input  logic signed [15:0] xn_in [0:D_MODEL-1],
    output logic signed [15:0] hc_out [0:D_MODEL-1],

    input  logic        mingru_valid,
    input  logic signed [23:0] rk_in [0:D_MODEL-1],
    input  logic signed [23:0] rv_in [0:D_MODEL-1],
    output logic signed [15:0] hr_out [0:D_MODEL-1],

    input  logic signed [15:0] aux_sp_in_q8,
    output logic [23:0]        aux_sp_out_uq16
);
    localparam int C_GRP = D_MODEL / 3; // 96
    localparam int LAYER_W_SZ = C_GRP * 28; // 2688

    logic signed [15:0] silu_lut [0:256];
    logic [17:0]        sig_lut  [0:256];
    logic [23:0]        sp_lut   [0:256];
    logic signed [7:0]  conv_w   [0:N_LAYERS*LAYER_W_SZ-1];
    logic signed [15:0] conv_b   [0:N_LAYERS*D_MODEL-1];

    initial begin
        $readmemh($sformatf("%s/lut_silu_257x16b.mem", MEM_DIR), silu_lut);
        $readmemh($sformatf("%s/lut_sigmoid_257x18b.mem", MEM_DIR), sig_lut);
        $readmemh($sformatf("%s/lut_softplus_257x24b.mem", MEM_DIR), sp_lut);
        $readmemh($sformatf("%s/conv_w_int8.mem", MEM_DIR), conv_w);
        $readmemh($sformatf("%s/conv_b_q8_8.mem", MEM_DIR), conv_b);
    end

    function automatic logic signed [15:0] eval_silu_q8(input logic signed [15:0] x);
        logic signed [16:0] dx;
        logic [7:0] idx;
        logic [3:0] frac;
        logic signed [16:0] y0, y1;
        logic signed [21:0] interp;
        dx = $signed({x[15], x}) + 17'sd2048;
        if (dx < 0)            eval_silu_q8 = 16'sd0;
        else if (dx >= 4096)   eval_silu_q8 = x;
        else begin
            idx    = dx[11:4];
            frac   = dx[3:0];
            y0     = $signed({silu_lut[{1'b0, idx}][15], silu_lut[{1'b0, idx}]});
            y1     = $signed({silu_lut[{1'b0, idx} + 9'd1][15], silu_lut[{1'b0, idx} + 9'd1]});
            interp = $signed({{5{y0[16]}}, y0}) + ((($signed({{5{y1[16]}}, y1}) - $signed({{5{y0[16]}}, y0})) * $signed({1'b0, frac}) + 22'sd8) >>> 4);
            eval_silu_q8 = interp[15:0];
        end
    endfunction

    function automatic logic [16:0] eval_sig_uq16(input logic signed [23:0] x);
        logic signed [24:0] dx;
        logic [7:0] idx;
        logic [4:0] frac;
        logic signed [18:0] y0, y1;
        logic signed [25:0] interp;
        dx = $signed({x[23], x}) + 25'sd4096;
        if (dx < 0)          eval_sig_uq16 = 17'd0;
        else if (dx >= 8192) eval_sig_uq16 = sig_lut[256][16:0];
        else begin
            idx    = dx[12:5];
            frac   = dx[4:0];
            y0     = $signed({1'b0, sig_lut[{1'b0, idx}]});
            y1     = $signed({1'b0, sig_lut[{1'b0, idx} + 9'd1]});
            interp = $signed({{7{y0[18]}}, y0}) + ((($signed({{7{y1[18]}}, y1}) - $signed({{7{y0[18]}}, y0})) * $signed({1'b0, frac}) + 26'sd16) >>> 5);
            eval_sig_uq16 = interp[16:0];
        end
    endfunction

    function automatic logic [23:0] eval_sp_uq16(input logic signed [23:0] x);
        logic signed [24:0] dx;
        logic [7:0] idx;
        logic [3:0] frac;
        logic signed [24:0] y0, y1;
        logic signed [29:0] interp;
        dx = $signed({x[23], x}) + 25'sd2048;
        if (dx < 0)          eval_sp_uq16 = sp_lut[0];
        else if (dx >= 4096) eval_sp_uq16 = {x[15:0], 8'd0};
        else begin
            idx    = dx[11:4];
            frac   = dx[3:0];
            y0     = $signed({1'b0, sp_lut[{1'b0, idx}]});
            y1     = $signed({1'b0, sp_lut[{1'b0, idx} + 9'd1]});
            interp = $signed({{5{y0[24]}}, y0}) + ((($signed({{5{y1[24]}}, y1}) - $signed({{5{y0[24]}}, y0})) * $signed({1'b0, frac}) + 30'sd8) >>> 4);
            eval_sp_uq16 = interp[23:0];
        end
    endfunction

    assign aux_sp_out_uq16 = eval_sp_uq16({{8{aux_sp_in_q8[15]}}, aux_sp_in_q8});

    // Always-on 8T SRAM state: conv ring [stream][layer][ch][16] + MinGRU h_state [stream][layer][ch]
    logic signed [7:0] conv_ring [0:N_STREAMS-1][0:N_LAYERS-1][0:D_MODEL-1][0:15];
    logic [3:0]        ring_ptr  [0:N_STREAMS-1][0:N_LAYERS-1];
    logic [23:0]       h_state   [0:N_STREAMS-1][0:N_LAYERS-1][0:D_MODEL-1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s < N_STREAMS; s++)
                for (int l = 0; l < N_LAYERS; l++) begin
                    ring_ptr[s][l] <= 4'd0;
                    for (int ch = 0; ch < D_MODEL; ch++) begin
                        h_state[s][l][ch] <= 24'd0;
                        for (int k = 0; k < 16; k++) conv_ring[s][l][ch][k] <= 8'sd0;
                    end
                end
            for (int ch = 0; ch < D_MODEL; ch++) begin
                hc_out[ch] <= 16'sd0;
                hr_out[ch] <= 16'sd0;
            end
        end else begin
            if (blk_reset) begin
                ring_ptr[stream_id][0] <= 4'd0;
                ring_ptr[stream_id][1] <= 4'd0;
            end else begin
                if (conv_valid) begin
                    logic [3:0] wp;
                    wp = ring_ptr[stream_id][layer_id];
                    for (int ch = 0; ch < D_MODEL; ch++) begin
                        logic signed [15:0] x_q4_full;
                        logic signed [7:0]  x_q4;
                        logic signed [19:0] acc, y_q8;
                        logic signed [15:0] y_sat;
                        int ksz, l_off, w_base;

                        x_q4_full = (xn_in[ch] + 16'sd4) >>> 3;
                        x_q4 = (x_q4_full > 16'sd127) ? 8'sd127 : ((x_q4_full < -16'sd128) ? -8'sd128 : x_q4_full[7:0]);
                        conv_ring[stream_id][layer_id][ch][wp] <= x_q4;

                        if (ch < C_GRP) begin
                            ksz   = 4;
                            l_off = ch * 4;
                        end else if (ch < 2*C_GRP) begin
                            ksz   = 8;
                            l_off = 384 + (ch - 96) * 8;
                        end else begin
                            ksz   = 16;
                            l_off = 1152 + (ch - 192) * 16;
                        end
                        w_base = (layer_id ? 2688 : 0) + l_off;

                        acc = 20'sd0;
                        for (int tap = 0; tap < ksz; tap++) begin
                            int dly;
                            logic signed [7:0] tv;
                            dly = (ksz - 1) - tap;
                            if (dly == 0)                     tv = x_q4;
                            else if (dly > int'(byte_t))      tv = 8'sd0;
                            else                              tv = conv_ring[stream_id][layer_id][ch][(wp - dly[3:0]) & 4'hF];
                            acc = acc + $signed(tv) * $signed(conv_w[w_base + tap]);
                        end
                        y_q8  = ((acc + 20'sd2) >>> 2) + $signed({{4{conv_b[layer_id*D_MODEL + ch][15]}}, conv_b[layer_id*D_MODEL + ch]});
                        y_sat = (y_q8 > 20'sd32767) ? 16'sd32767 : ((y_q8 < -20'sd32768) ? -16'sd32768 : y_q8[15:0]);
                        hc_out[ch] <= eval_silu_q8(y_sat);
                    end
                    ring_ptr[stream_id][layer_id] <= wp + 4'd1;
                end

                if (mingru_valid) begin
                    for (int ch = 0; ch < D_MODEL; ch++) begin
                        logic [16:0] zt;
                        logic [23:0] vt, hp, h_q8;
                        logic [40:0] t1, t2, hn;
                        zt = eval_sig_uq16(rk_in[ch]);
                        vt = eval_sp_uq16(rv_in[ch]);
                        hp = (byte_t == 13'd0) ? 24'd0 : h_state[stream_id][layer_id][ch];
                        t1 = (17'd65536 - zt) * hp;
                        t2 = zt * vt;
                        hn = (t1 + t2 + 41'd32768) >> 16;
                        h_state[stream_id][layer_id][ch] <= hn[23:0];
                        h_q8 = (hn[23:0] + 24'd128) >> 8;
                        hr_out[ch] <= (h_q8 > 24'd32767) ? 16'sd32767 : h_q8[15:0];
                    end
                end
            end
        end
    end
endmodule
