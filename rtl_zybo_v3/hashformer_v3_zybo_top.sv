// =============================================================================
// hashformer_v3_zybo_top.sv
// Complete Cycle-Accurate, Synthesizable 100%-On-Chip-BRAM HashFormerV3
// (`2.1M_Zybo_V3_A4`) Lossless Codec for Digilent Zybo Z7-20 (`XC7Z020`).
//
// Full End-to-End Hardware Pipeline (100% Bit-Exact Match to zybo_fpga_golden.py!):
//   - Byte Emb (INT6_row, 12 BRAM36) + BigramEmb (INT4_row, 8 BRAM36)
//   - 2L_RecThenPar_SubLN (Stage 1: Conv+SiLU+MinGRU+SubLN -> Stage 2: Tied Hash || ReLU^2+SubLN)
//   - 720-lane (16x72b, 24x30) W1.58 x A4 (INT4 [-7,+7]) rolled matvec (96 BRAM36, 0 matmul DSPs)
//   - 2-Way LRU Tagged Copy4H SRAM (4 RAMB36E1, 0 multipliers) + copy_gate + shared Softplus LUT
//   - Fixed-Point Exp LUT + 8-level bit-tree + Zero-Divider 23b/14b Binary AC (encode & decode!)
// =============================================================================
`timescale 1ns/1ps

module hashformer_v3_zybo_top #(
    parameter int N_STREAMS  = 1,
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic        clk,
    input  logic        rst_n,

    // Block control
    input  logic        mode_decode,   // 0 = compress, 1 = decompress
    input  logic        blk_start,     // pulse to start a new block (up to 4096B)
    input  logic [12:0] blk_len,       // block length in bytes (e.g., 64, 2048, 4096)
    output logic        blk_busy,
    output logic        blk_done,

    // Raw byte interface (input in encode mode, output in decode mode)
    input  logic        raw_in_valid,
    output logic        raw_in_ready,
    input  logic [7:0]  raw_in_byte,

    output logic        raw_out_valid,
    output logic [7:0]  raw_out_byte,

    // Compressed bitstream interface (1 bit/cycle)
    output logic        bs_out_valid,
    output logic        bs_out_bit,
    output logic        bs_in_req,
    input  logic        bs_in_bit,

    // Verification observation port (fires once per byte after Copy4H scatter-add)
    output logic        dbg_logits_valid,
    output logic [12:0] dbg_byte_idx,
    output logic signed [15:0] dbg_logits [0:255]
);
    `include "zybo_v3_schedule.svh"

    // -------------------------------------------------------------------------
    // 1. Shared Scalar & LUT ROMs
    // -------------------------------------------------------------------------
    (* rom_style = "block" *)       logic [GAMMA_BITS-1:0] gamma_rom   [0:8191];
    logic signed [15:0]    bias_rom    [0:1023];
    (* rom_style = "block" *)       logic signed [15:0]    rmsnorm_rom [0:4607];
    logic signed [15:0]    vscale_rom  [0:N_LAYERS*N_HEADS-1];
    logic signed [7:0]     cgate_w_rom [0:COPY_HEADS*COPY_WAYS*D_MODEL-1];
    logic signed [15:0]    cgate_b_rom [0:COPY_HEADS*COPY_WAYS-1];
    logic [19:0]           exp_lut     [0:256];

    initial begin
        $readmemh($sformatf("%s/gamma_uq1_%0d.mem", MEM_DIR, GAMMA_BITS-1), gamma_rom);
        $readmemh($sformatf("%s/bias_q8_8.mem", MEM_DIR), bias_rom);
        $readmemh($sformatf("%s/rmsnorm_q5_11.mem", MEM_DIR), rmsnorm_rom);
        $readmemh($sformatf("%s/vscale_q4_12.mem", MEM_DIR), vscale_rom);
        $readmemh($sformatf("%s/copy_gate_w_int8.mem", MEM_DIR), cgate_w_rom);
        $readmemh($sformatf("%s/copy_gate_b_q8_8.mem", MEM_DIR), cgate_b_rom);
        $readmemh($sformatf("%s/lut_exp_257x20b.mem", MEM_DIR), exp_lut);
    end

    // Exact per-layer RMSNorm base offsets in rmsnorm_rom:
    // L0: n_rec(0), n_rec_mid(288), n_par(576), n_ff_mid(864..1967)
    // L1: n_rec(1968), n_rec_mid(2256), n_par(2544), n_ff_mid(2832..3935)
    // Final norm: 3936..4223
    localparam logic [12:0] RN_OFF_NREC     [0:1] = '{13'd0,    13'd1968};
    localparam logic [12:0] RN_OFF_NREC_MID [0:1] = '{13'd288,  13'd2256};
    localparam logic [12:0] RN_OFF_NPAR     [0:1] = '{13'd576,  13'd2544};
    localparam logic [12:0] RN_OFF_NFF_MID  [0:1] = '{13'd864,  13'd2832};
    localparam logic [12:0] RN_OFF_FINAL          = 13'd3936;

    // Exact gamma / bias / ROM offsets matching zybo_v3_schedule.json
    localparam logic [11:0] ROM_RECK   [0:1] = '{ADDR_L0_REC_K[11:0],    ADDR_L1_REC_K[11:0]};
    localparam logic [11:0] ROM_RECV   [0:1] = '{ADDR_L0_REC_V[11:0],    ADDR_L1_REC_V[11:0]};
    localparam logic [11:0] ROM_RECOUT [0:1] = '{ADDR_L0_REC_OUT[11:0],  ADDR_L1_REC_OUT[11:0]};
    localparam logic [11:0] ROM_QV     [0:1] = '{ADDR_L0_QV_FUSED[11:0], ADDR_L1_QV_FUSED[11:0]};
    localparam logic [11:0] ROM_OUTP   [0:1] = '{ADDR_L0_OUT_PROJ[11:0], ADDR_L1_OUT_PROJ[11:0]};
    localparam logic [11:0] ROM_W1     [0:1] = '{ADDR_L0_W1[11:0],       ADDR_L1_W1[11:0]};
    localparam logic [11:0] ROM_W2     [0:1] = '{ADDR_L0_W2[11:0],       ADDR_L1_W2[11:0]};

    localparam logic [12:0] GAM_RECK   [0:1] = '{13'd0,    13'd2744};
    localparam logic [12:0] GAM_RECV   [0:1] = '{13'd288,  13'd3032};
    localparam logic [12:0] GAM_RECOUT [0:1] = '{13'd576,  13'd3320};
    localparam logic [12:0] GAM_QV     [0:1] = '{13'd864,  13'd3608};
    localparam logic [12:0] GAM_OUTP   [0:1] = '{13'd1064, 13'd3808};
    localparam logic [12:0] GAM_W1     [0:1] = '{13'd1352, 13'd4096};
    localparam logic [12:0] GAM_W2     [0:1] = '{13'd2456, 13'd5200};
    localparam logic [12:0] GAM_HEAD         = 13'd5488;

    localparam logic [10:0] BIAS_RECK  [0:1] = '{11'd0,   11'd488};
    localparam logic [10:0] BIAS_QV    [0:1] = '{11'd288, 11'd776};

    // -------------------------------------------------------------------------
    // 2. On-Chip Working Activation Buffers (Single-Byte Working Set)
    // -------------------------------------------------------------------------
    logic signed [23:0] resid_buf  [0:D_MODEL-1];  // INT24 Q16.8 residual h
    logic signed [15:0] norm_buf   [0:D_FF-1];     // Q9.7 post-RMSNorm / SubLN (max 1104)
    logic signed [15:0] hc_buf     [0:D_MODEL-1];  // Q8.8 post-Conv+SiLU
    logic signed [23:0] rk_buf     [0:D_MODEL-1];  // Q16.8 rec_k output
    logic signed [15:0] hr_buf     [0:D_MODEL-1];  // Q8.8 MinGRU output
    logic signed [15:0] ysc_buf    [0:127];        // Q4.12 Hash SRAM scaled output (8*16=128)
    logic signed [23:0] ffn_buf    [0:D_FF-1];     // INT24 Q18.6 ReLU^2 pre-SubLN
    logic signed [15:0] logits_buf [0:255];        // Q8.8 logits (+ Copy4H boost)
    logic [19:0]        exp_w_buf  [0:255];        // UQ0.18 exp weights (>= 1)
    logic signed [ACT_BITS-1:0] a4_buf      [0:D_FF-1];    // Active INT4 [-7,+7] input to BitLinearA
    logic signed [ACT_BITS-1:0] a4_npar_buf [0:D_MODEL-1]; // Saved INT4 n_par for w1 reuse!
    logic [25:0]                npar_scale_q;

    // -------------------------------------------------------------------------
    // 3. Submodule Instances
    // -------------------------------------------------------------------------
    logic        emb_start, emb_out_vld, emb_done;
    logic [8:0]  emb_tok_in, emb_out_idx;
    logic signed [23:0] emb_out_h0;

    bigram_emb_unit #(
        .D_MODEL(D_MODEL), .EMB_BITS(EMB_BITS), .BI_EMB_BITS(BI_EMB_BITS),
        .BIGRAM_SLOTS(BIGRAM_SLOTS), .N_STREAMS(N_STREAMS), .MEM_DIR(MEM_DIR)
    ) u_emb (
        .clk(clk), .rst_n(rst_n),
        .blk_reset(blk_start), .stream_id('0),
        .start(emb_start), .token_in(emb_tok_in),
        .out_valid(emb_out_vld), .out_idx(emb_out_idx), .out_h0(emb_out_h0), .done(emb_done)
    );

    logic        copy_req_vld, copy_resp_vld;
    logic [7:0]  copy_pred_b [0:COPY_HEADS*COPY_WAYS-1];
    logic [COPY_HEADS*COPY_WAYS-1:0] copy_hit_m;
    logic [7:0]  copy_pred_lat [0:COPY_HEADS*COPY_WAYS-1];
    logic [COPY_HEADS*COPY_WAYS-1:0] copy_hit_lat;
    logic signed [15:0] copy_alpha_q [0:COPY_HEADS*COPY_WAYS-1];

    copy4h_lru2_sram #(
        .COPY_HEADS(COPY_HEADS), .KEY_BITS(KEY_BITS), .N_STREAMS(N_STREAMS > 1 ? 2 : 1)
    ) u_copy4h (
        .clk(clk), .rst_n(rst_n),
        .blk_reset(blk_start), .stream_id('0),
        .req_valid(copy_req_vld), .token_in(emb_tok_in),
        .resp_valid(copy_resp_vld), .pred_byte(copy_pred_b), .hit_mask(copy_hit_m)
    );

    logic        hash_req_vld, cur_layer, hash_resp_vld;
    logic [12:0] byte_cnt;
    logic [KEY_BITS-1:0] hash_q_addr [0:N_HEADS-1];
    logic [VAL_BITS-1:0] hash_v_bits [0:N_HEADS-1];
    logic [N_HEADS-1:0]  hash_hit_m;
    logic [VAL_BITS-1:0] hash_val_out [0:N_HEADS-1];

    hash_sram_1r1w #(
        .N_LAYERS(N_LAYERS), .N_HEADS(N_HEADS), .KEY_BITS(KEY_BITS),
        .VAL_BITS(VAL_BITS), .N_STREAMS(N_STREAMS)
    ) u_hash_sram (
        .clk(clk), .rst_n(rst_n),
        .blk_reset(blk_start), .stream_id('0),
        .req_valid(hash_req_vld), .layer_id(cur_layer), .is_t0(byte_cnt == 13'd0),
        .q_addr(hash_q_addr), .v_bits(hash_v_bits),
        .resp_valid(hash_resp_vld), .hit_mask(hash_hit_m), .val_out(hash_val_out)
    );

    // Rolled 720-lane BitLinearA Engine
    logic        bl_start, bl_has_bias, bl_out_vld, bl_done;
    logic [11:0] bl_rom_addr;
    logic [6:0]  bl_r_tiles;
    logic [5:0]  bl_k_tiles, bl_act_k_tile;
    logic [12:0] bl_gamma_base, bl_gamma_addr;
    logic [10:0] bl_bias_base, bl_bias_addr, bl_out_row;
    logic [25:0] bl_act_scale_q;
    logic [4:0]  bl_rs_shift;
    logic signed [23:0] bl_out_data;
    logic signed [ACT_BITS-1:0] bl_act_win [0:29];
    logic        use_npar_a4;

    always_comb begin
        for (int k = 0; k < 30; k++) begin
            int idx_k;
            idx_k = bl_act_k_tile * 30 + k;
            if (use_npar_a4)
                bl_act_win[k] = (idx_k < D_MODEL) ? a4_npar_buf[idx_k] : '0;
            else
                bl_act_win[k] = (idx_k < D_FF) ? a4_buf[idx_k] : '0;
        end
    end

    bitlinear_rolled_a4 #(
        .N_BANKS(16), .ROM_DEPTH(3072), .ROWS_PAR(24), .C_BYTES(6),
        .ACT_BITS(ACT_BITS), .GAMMA_BITS(GAMMA_BITS), .MEM_DIR(MEM_DIR)
    ) u_bitlinear (
        .clk(clk), .rst_n(rst_n),
        .start(bl_start), .rom_base_addr(bl_rom_addr),
        .r_tiles(bl_r_tiles), .k_tiles(bl_k_tiles),
        .gamma_base(bl_gamma_base), .has_bias(bl_has_bias), .bias_base(bl_bias_base),
        .act_scale_q(bl_act_scale_q), .rs_shift(bl_rs_shift),
        .act_k_tile(bl_act_k_tile), .act_in(bl_act_win),
        .gamma_rd_addr(bl_gamma_addr), .gamma_rd_data(gamma_rom[bl_gamma_addr]),
        .bias_rd_addr(bl_bias_addr), .bias_rd_data(bias_rom[bl_bias_addr]),
        .out_valid(bl_out_vld), .out_row_idx(bl_out_row), .out_data(bl_out_data), .done(bl_done)
    );

    // Shared RMSNorm / SubLN Unit (muxes input from resid_buf, hr_buf, or ffn_buf!)
    logic        rn_start, rn_out_vld, rn_done;
    logic [10:0] rn_dim, rn_x_addr, rn_out_idx;
    logic [23:0] rn_inv_dim;
    logic [4:0]  rn_in_frac;
    logic [12:0] rn_w_base, rn_w_addr;
    logic [1:0]  rn_src_sel; // 0=resid_buf, 1=hr_buf, 2=ffn_buf
    logic signed [23:0] rn_x_data_r;
    logic signed [15:0] rn_w_data_r;
    logic signed [15:0] rn_out_data;

    always_ff @(posedge clk) begin
        case (rn_src_sel)
            2'd0:    rn_x_data_r <= (rn_x_addr < D_MODEL) ? resid_buf[rn_x_addr] : 24'sd0;
            2'd1:    rn_x_data_r <= (rn_x_addr < D_MODEL) ? {{8{hr_buf[rn_x_addr][15]}}, hr_buf[rn_x_addr]} : 24'sd0;
            default: rn_x_data_r <= (rn_x_addr < D_FF)    ? ffn_buf[rn_x_addr]   : 24'sd0;
        endcase
        rn_w_data_r <= rmsnorm_rom[rn_w_addr];
    end

    rmsnorm_pwl_unit #(.MAX_DIM(D_FF), .NORM_FRAC(7), .MEM_DIR(MEM_DIR)) u_rmsnorm (
        .clk(clk), .rst_n(rst_n),
        .start(rn_start), .dim(rn_dim), .inv_dim_q24(rn_inv_dim),
        .in_frac(rn_in_frac), .w_base_addr(rn_w_base),
        .x_rd_addr(rn_x_addr), .x_rd_data(rn_x_data_r),
        .w_rd_addr(rn_w_addr), .w_rd_data(rn_w_data_r),
        .out_valid(rn_out_vld), .out_idx(rn_out_idx), .out_data(rn_out_data), .done(rn_done)
    );

    // Stage 1 Conv + MinGRU + Shared Softplus LUT
    logic        cv_start, cv_hc_vld, cv_done, mg_vld, mg_hr_vld;
    logic [8:0]  cv_xn_addr, cv_hc_idx, mg_ch, mg_hr_idx;
    logic signed [15:0] cv_hc_data, mg_hr_data, sp_aux_in;
    logic signed [23:0] mg_rk_in, mg_rv_in;
    logic [23:0]        sp_aux_out;

    conv_mingru_stage1 #(
        .D_MODEL(D_MODEL), .N_LAYERS(N_LAYERS), .N_STREAMS(N_STREAMS), .MEM_DIR(MEM_DIR)
    ) u_stage1 (
        .clk(clk), .rst_n(rst_n),
        .blk_reset(blk_start), .stream_id('0), .layer_id(cur_layer), .byte_t(byte_cnt),
        .conv_start(cv_start), .xn_rd_addr(cv_xn_addr), .xn_rd_data(norm_buf[cv_xn_addr]),
        .hc_out_valid(cv_hc_vld), .hc_out_idx(cv_hc_idx), .hc_out_data(cv_hc_data), .conv_done(cv_done),
        .mingru_valid(mg_vld), .mingru_ch(mg_ch), .rk_q8(mg_rk_in), .rv_q8(mg_rv_in),
        .hr_out_valid(mg_hr_vld), .hr_out_idx(mg_hr_idx), .hr_out_data(mg_hr_data),
        .aux_sp_in_q8(sp_aux_in), .aux_sp_out_uq16(sp_aux_out)
    );

    // Zero-Divider 23b/14b Binary Arithmetic Codec
    logic                    ac_flush, ac_flush_done, ac_sym_vld, ac_sym_bit, ac_sym_rdy;
    logic [AC_FREQ_BITS-1:0] ac_p0_freq;
    logic                    ac_dec_vld, ac_dec_bit;

    binary_ac_codec #(.STATE_BITS(AC_STATE_BITS), .FREQ_BITS(AC_FREQ_BITS)) u_ac (
        .clk(clk), .rst_n(rst_n),
        .mode_decode(mode_decode), .blk_start(blk_start),
        .enc_flush(ac_flush), .enc_flush_done(ac_flush_done),
        .sym_valid(ac_sym_vld), .sym_bit_in(ac_sym_bit), .p0_freq(ac_p0_freq),
        .sym_ready(ac_sym_rdy), .dec_bit_valid(ac_dec_vld), .dec_bit_out(ac_dec_bit),
        .bs_out_valid(bs_out_valid), .bs_out_bit(bs_out_bit),
        .bs_in_req(bs_in_req), .bs_in_bit(bs_in_bit)
    );

    // -------------------------------------------------------------------------
    // 4. Exp LUT Helper & Saturation Helpers
    // -------------------------------------------------------------------------
    function automatic logic [19:0] eval_exp_uq18(input logic signed [16:0] d_q8);
        // Domain [-16, 0] in Q8.8 -> x_min_int = -4096, span = 4096, step = 16 (shift=4)
        logic signed [17:0] dx;
        logic [7:0] idx;
        logic [3:0] frac;
        logic signed [21:0] y0, y1, interp;
        dx = {d_q8[16], d_q8} + 18'sd4096;
        if (dx < 0)          eval_exp_uq18 = 20'd1; // floor >= 1
        else if (dx >= 4096) eval_exp_uq18 = exp_lut[256];
        else begin
            idx    = dx[11:4];
            frac   = dx[3:0];
            y0     = {2'b0, exp_lut[{1'b0, idx}]};
            y1     = {2'b0, exp_lut[{1'b0, idx} + 9'd1]};
            interp = y0 + (((y1 - y0) * $signed({1'b0, frac}) + 26'sd8) >>> 4);
            eval_exp_uq18 = (interp <= 22'sd1) ? 20'd1 : interp[19:0];
        end
    endfunction

    function automatic logic [25:0] calc_scale_q(input logic [15:0] amax_v);
        logic [31:0] tmp;
        tmp = ({16'd0, amax_v} * 32'd4096 + 32'd3) / 32'd7;
        calc_scale_q = tmp[25:0];
    endfunction

    function automatic logic signed [23:0] sat24(input logic signed [24:0] v);
        if (v > 25'sd8388607)       sat24 = 24'sd8388607;
        else if (v < -25'sd8388608) sat24 = -24'sd8388608;
        else                        sat24 = v[23:0];
    endfunction

    function automatic logic signed [15:0] sat16(input logic signed [24:0] v);
        if (v > 25'sd32767)       sat16 = 16'sd32767;
        else if (v < -25'sd32768) sat16 = -16'sd32768;
        else                      sat16 = v[15:0];
    endfunction

    // -------------------------------------------------------------------------
    // 5. Complete Top-Level Microcoded Sequencer FSM
    // -------------------------------------------------------------------------
    typedef enum logic [5:0] {
        S_IDLE,
        S_EMB_COPY,
        S_NREC, S_CONV, S_Q_HC, S_RECK, S_RECV_MG, S_MG_WAIT,
        S_NREC_MID, S_Q_NRECMID, S_RECOUT,
        S_NPAR, S_Q_NPAR, S_COPY_GATE, S_QV, S_HASH_WAIT, S_Q_YSC, S_OUTPROJ,
        S_W1, S_NFF_MID, S_Q_NFFMID, S_W2,
        S_FINAL_NORM, S_Q_FNORM, S_HEAD, S_COPY_SCATTER,
        S_EXP_MAX, S_EXP_EVAL, S_AC_WAIT_RAW, S_AC_BIT_PREP, S_AC_BIT_WAIT,
        S_NEXT_BYTE, S_FLUSH_WAIT, S_DONE
    } fsm_t;
    fsm_t st;

    logic [12:0] blk_len_r;
    logic        mode_dec_r;
    logic [10:0] loop_i;
    logic [15:0] q_amax;
    logic [1:0]  q_src_sel; // 0=hc_buf, 1=norm_buf, 2=ysc_buf
    logic [3:0]  cg_idx;
    logic signed [31:0] cg_acc;
    logic signed [15:0] max_logit_r;
    logic [7:0]  cur_raw_byte;
    logic [2:0]  ac_bit_k;
    logic [8:0]  ac_lo_sym;
    logic [7:0]  dec_byte_acc;
    logic [2:0]  mg_drain_cnt;

    assign blk_busy     = (st != S_IDLE);
    assign blk_done     = (st == S_DONE);
    assign raw_in_ready = (st == S_AC_WAIT_RAW) && !mode_dec_r;
    assign dbg_byte_idx = byte_cnt;
    always_comb begin
        for (int i = 0; i < 256; i++) dbg_logits[i] = logits_buf[i];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st               <= S_IDLE;
            blk_len_r        <= '0;
            mode_dec_r       <= 1'b0;
            byte_cnt         <= '0;
            cur_layer        <= 1'b0;
            emb_start        <= 1'b0;
            copy_req_vld     <= 1'b0;
            hash_req_vld     <= 1'b0;
            bl_start         <= 1'b0;
            rn_start         <= 1'b0;
            cv_start         <= 1'b0;
            mg_vld           <= 1'b0;
            ac_flush         <= 1'b0;
            ac_sym_vld       <= 1'b0;
            raw_out_valid    <= 1'b0;
            raw_out_byte     <= '0;
            dbg_logits_valid <= 1'b0;
            emb_tok_in       <= 9'd256;
            use_npar_a4      <= 1'b0;
            loop_i           <= '0;
            q_amax           <= '0;
            q_src_sel        <= '0;
            cg_idx           <= '0;
            cg_acc           <= '0;
            sp_aux_in        <= '0;
            max_logit_r      <= -16'sd32768;
            cur_raw_byte     <= '0;
            ac_bit_k         <= '0;
            ac_lo_sym        <= '0;
            dec_byte_acc     <= '0;
            mg_drain_cnt     <= '0;
            bl_rom_addr      <= '0;
            bl_r_tiles       <= '0;
            bl_k_tiles       <= '0;
            bl_gamma_base    <= '0;
            bl_has_bias      <= 1'b0;
            bl_bias_base     <= '0;
            bl_act_scale_q   <= '0;
            bl_rs_shift      <= '0;
            rn_dim           <= '0;
            rn_inv_dim       <= '0;
            rn_in_frac       <= '0;
            rn_w_base        <= '0;
            rn_src_sel       <= '0;
            npar_scale_q     <= '0;
            mg_ch            <= '0;
            mg_rk_in         <= '0;
            mg_rv_in         <= '0;
            ac_sym_bit       <= 1'b0;
            ac_p0_freq       <= 14'd8192;
            copy_hit_lat     <= '0;
            for (int i = 0; i < COPY_HEADS*COPY_WAYS; i++) begin
                copy_pred_lat[i] <= '0;
                copy_alpha_q[i]  <= '0;
            end
        end else begin
            // Default 1-cycle pulse de-assertions
            emb_start        <= 1'b0;
            copy_req_vld     <= 1'b0;
            hash_req_vld     <= 1'b0;
            bl_start         <= 1'b0;
            rn_start         <= 1'b0;
            cv_start         <= 1'b0;
            mg_vld           <= 1'b0;
            ac_flush         <= 1'b0;
            ac_sym_vld       <= 1'b0;
            raw_out_valid    <= 1'b0;
            dbg_logits_valid <= 1'b0;

            // Background capture ports (always active when submodule emits valid)
            if (emb_out_vld)  resid_buf[emb_out_idx] <= emb_out_h0;
            if (copy_resp_vld) begin
                copy_hit_lat <= copy_hit_m;
                for (int i = 0; i < COPY_HEADS*COPY_WAYS; i++) copy_pred_lat[i] <= copy_pred_b[i];
            end
            if (rn_out_vld)   norm_buf[rn_out_idx]   <= rn_out_data;
            if (cv_hc_vld)    hc_buf[cv_hc_idx]      <= cv_hc_data;
            if (mg_hr_vld)    hr_buf[mg_hr_idx]      <= mg_hr_data;

            if (blk_start) begin
                blk_len_r    <= blk_len;
                mode_dec_r   <= mode_decode;
                byte_cnt     <= 13'd0;
                cur_layer    <= 1'b0;
                emb_tok_in   <= 9'd256; // BOS at t = 0
                emb_start    <= 1'b1;
                copy_req_vld <= 1'b1;
                st           <= S_EMB_COPY;
            end else begin
                case (st)
                    S_IDLE: ;

                    // 1. Wait for emb + bi_emb (288 cycles) & copy4h_lru2 (1 cycle)
                    S_EMB_COPY: begin
                        if (emb_done) begin
                            cur_layer  <= 1'b0;
                            rn_src_sel <= 2'd0; // resid_buf
                            rn_dim     <= 11'd288;
                            rn_inv_dim <= 24'd58254; // round(2^24 / 288)
                            rn_in_frac <= 5'd8;
                            rn_w_base  <= RN_OFF_NREC[0];
                            rn_start   <= 1'b1;
                            st         <= S_NREC;
                        end
                    end

                    // 2. Stage 1: n_rec -> dw_conv + SiLU
                    S_NREC: begin
                        if (rn_done) begin
                            cv_start <= 1'b1;
                            q_amax   <= 16'd0;
                            st       <= S_CONV;
                        end
                    end

                    S_CONV: begin
                        if (cv_hc_vld) begin
                            logic [15:0] abs_v;
                            abs_v = cv_hc_data[15] ? (-cv_hc_data) : cv_hc_data;
                            if (abs_v > q_amax) q_amax <= abs_v;
                        end
                        if (cv_done) begin
                            loop_i    <= 11'd0;
                            q_src_sel <= 2'd0; // hc_buf
                            st        <= S_Q_HC;
                        end
                    end

                    // Quantize hc_buf[0..287] -> a4_buf (INT4 [-7,+7]) + launch rec_k
                    S_Q_HC: begin
                        logic [15:0] am_s, abs_x;
                        logic [19:0] num;
                        logic [3:0]  qa;
                        am_s  = (q_amax == 16'd0) ? 16'd1 : q_amax;
                        abs_x = hc_buf[loop_i][15] ? (-hc_buf[loop_i]) : hc_buf[loop_i];
                        num   = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
                        qa    = (num > 20'd7) ? 4'd7 : num[3:0];
                        a4_buf[loop_i] <= (q_amax == 16'd0) ? 4'sd0 : (hc_buf[loop_i][15] ? -$signed(qa) : $signed(qa));
                        if (loop_i == 11'd287) begin
                            use_npar_a4    <= 1'b0;
                            bl_rom_addr    <= ROM_RECK[cur_layer];
                            bl_r_tiles     <= 7'd12;
                            bl_k_tiles     <= 6'd10;
                            bl_gamma_base  <= GAM_RECK[cur_layer];
                            bl_has_bias    <= 1'b1;
                            bl_bias_base   <= BIAS_RECK[cur_layer];
                            bl_act_scale_q <= calc_scale_q(q_amax);
                            bl_rs_shift    <= 5'd15; // gamma_frac(11) + in_frac(8) + 12 - 16 = 15
                            bl_start       <= 1'b1;
                            st             <= S_RECK;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_RECK: begin
                        if (bl_out_vld && bl_out_row < 11'd288) rk_buf[bl_out_row] <= bl_out_data;
                        if (bl_done) begin
                            // Launch rec_v with the exact same a4_buf & act_scale_q!
                            bl_rom_addr   <= ROM_RECV[cur_layer];
                            bl_r_tiles    <= 7'd12;
                            bl_k_tiles    <= 6'd10;
                            bl_gamma_base <= GAM_RECV[cur_layer];
                            bl_has_bias   <= 1'b0;
                            bl_start      <= 1'b1;
                            st            <= S_RECV_MG;
                        end
                    end

                    // Stream rec_v outputs straight into MinGRU recurrence!
                    S_RECV_MG: begin
                        if (bl_out_vld && bl_out_row < 11'd288) begin
                            mg_vld   <= 1'b1;
                            mg_ch    <= bl_out_row[8:0];
                            mg_rk_in <= rk_buf[bl_out_row[8:0]];
                            mg_rv_in <= bl_out_data;
                        end
                        if (bl_done) begin
                            mg_drain_cnt <= 3'd4;
                            st           <= S_MG_WAIT;
                        end
                    end

                    S_MG_WAIT: begin
                        if (mg_drain_cnt == 3'd0) begin
                            // Stage 1 SubLN: n_rec_mid(hr_buf) -> norm_buf
                            rn_src_sel <= 2'd1; // hr_buf
                            rn_dim     <= 11'd288;
                            rn_inv_dim <= 24'd58254;
                            rn_in_frac <= 5'd8;
                            rn_w_base  <= RN_OFF_NREC_MID[cur_layer];
                            rn_start   <= 1'b1;
                            q_amax     <= 16'd0;
                            st         <= S_NREC_MID;
                        end else begin
                            mg_drain_cnt <= mg_drain_cnt - 3'd1;
                        end
                    end

                    S_NREC_MID: begin
                        if (rn_out_vld) begin
                            logic [15:0] av;
                            av = rn_out_data[15] ? (-rn_out_data) : rn_out_data;
                            if (av > q_amax) q_amax <= av;
                        end
                        if (rn_done) begin
                            loop_i <= 11'd0;
                            st     <= S_Q_NRECMID;
                        end
                    end

                    S_Q_NRECMID: begin
                        logic [15:0] am_s, abs_x;
                        logic [19:0] num;
                        logic [3:0]  qa;
                        am_s  = (q_amax == 16'd0) ? 16'd1 : q_amax;
                        abs_x = norm_buf[loop_i][15] ? (-norm_buf[loop_i]) : norm_buf[loop_i];
                        num   = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
                        qa    = (num > 20'd7) ? 4'd7 : num[3:0];
                        a4_buf[loop_i] <= (q_amax == 16'd0) ? 4'sd0 : (norm_buf[loop_i][15] ? -$signed(qa) : $signed(qa));
                        if (loop_i == 11'd287) begin
                            use_npar_a4    <= 1'b0;
                            bl_rom_addr    <= ROM_RECOUT[cur_layer];
                            bl_r_tiles     <= 7'd12;
                            bl_k_tiles     <= 6'd10;
                            bl_gamma_base  <= GAM_RECOUT[cur_layer];
                            bl_has_bias    <= 1'b0;
                            bl_act_scale_q <= calc_scale_q(q_amax);
                            bl_rs_shift    <= 5'd14; // gamma_frac(11) + norm_frac(7) + 12 - 16 = 14
                            bl_start       <= 1'b1;
                            st             <= S_RECOUT;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_RECOUT: begin
                        if (bl_out_vld && bl_out_row < 11'd288) begin
                            resid_buf[bl_out_row] <= sat24({resid_buf[bl_out_row][23], resid_buf[bl_out_row]} + {bl_out_data[23], bl_out_data});
                        end
                        if (bl_done) begin
                            // Stage 2: n_par(x_mid) -> norm_buf
                            rn_src_sel <= 2'd0; // resid_buf
                            rn_dim     <= 11'd288;
                            rn_inv_dim <= 24'd58254;
                            rn_in_frac <= 5'd8;
                            rn_w_base  <= RN_OFF_NPAR[cur_layer];
                            rn_start   <= 1'b1;
                            q_amax     <= 16'd0;
                            st         <= S_NPAR;
                        end
                    end

                    S_NPAR: begin
                        if (rn_out_vld) begin
                            logic [15:0] av;
                            av = rn_out_data[15] ? (-rn_out_data) : rn_out_data;
                            if (av > q_amax) q_amax <= av;
                        end
                        if (rn_done) begin
                            loop_i <= 11'd0;
                            st     <= S_Q_NPAR;
                        end
                    end

                    // Quantize n_par -> a4_npar_buf (reused by both qv_fused AND w1!)
                    S_Q_NPAR: begin
                        logic [15:0] am_s, abs_x;
                        logic [19:0] num;
                        logic [3:0]  qa;
                        am_s  = (q_amax == 16'd0) ? 16'd1 : q_amax;
                        abs_x = norm_buf[loop_i][15] ? (-norm_buf[loop_i]) : norm_buf[loop_i];
                        num   = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
                        qa    = (num > 20'd7) ? 4'd7 : num[3:0];
                        a4_npar_buf[loop_i] <= (q_amax == 16'd0) ? 4'sd0 : (norm_buf[loop_i][15] ? -$signed(qa) : $signed(qa));
                        if (loop_i == 11'd287) begin
                            npar_scale_q <= calc_scale_q(q_amax);
                            if (cur_layer == 1'b1) begin
                                cg_idx <= 4'd0;
                                loop_i <= 11'd0;
                                cg_acc <= 32'sd0;
                                st     <= S_COPY_GATE;
                            end else begin
                                use_npar_a4    <= 1'b1;
                                bl_rom_addr    <= ROM_QV[cur_layer];
                                bl_r_tiles     <= 7'd9;   // ceil(200/24) = 9
                                bl_k_tiles     <= 6'd10;
                                bl_gamma_base  <= GAM_QV[cur_layer];
                                bl_has_bias    <= 1'b1;
                                bl_bias_base   <= BIAS_QV[cur_layer];
                                bl_act_scale_q <= calc_scale_q(q_amax);
                                bl_rs_shift    <= 5'd14;
                                bl_start       <= 1'b1;
                                st             <= S_QV;
                            end
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    // Compute 8 scalar copy_gate(last_xn) -> shared Softplus LUT -> copy_alpha_q[0..7]
                    S_COPY_GATE: begin
                        logic signed [31:0] p_cg, next_cg;
                        p_cg    = $signed(norm_buf[loop_i]) * $signed(cgate_w_rom[cg_idx * D_MODEL + loop_i]);
                        next_cg = (loop_i == 11'd0) ? p_cg : (cg_acc + p_cg);
                        if (loop_i == 11'd287) begin
                            // norm_frac(7) + COPY_GATE_FRAC(9) - act_frac(8) = 8!
                            logic signed [31:0] raw_g;
                            raw_g     = ((next_cg + 32'sd128) >>> 8) + $signed({{16{cgate_b_rom[cg_idx][15]}}, cgate_b_rom[cg_idx]});
                            sp_aux_in <= sat16(raw_g[24:0]);
                            // Capture previous sp_aux_out on next cycle via 1-step hold: use combinational sp_aux_out!
                            // Note: sp_aux_in updates on posedge, so evaluate inline via 1 extra cycle or direct comb!
                            loop_i    <= 11'd288; // 1-cycle settle to sample sp_aux_out!
                            cg_acc    <= next_cg;
                        end else if (loop_i == 11'd288) begin
                            copy_alpha_q[cg_idx] <= ((sp_aux_out + 24'd128) >> 8);
                            if (cg_idx == COPY_HEADS*COPY_WAYS - 1) begin
                                use_npar_a4    <= 1'b1;
                                bl_rom_addr    <= ROM_QV[cur_layer];
                                bl_r_tiles     <= 7'd9;
                                bl_k_tiles     <= 6'd10;
                                bl_gamma_base  <= GAM_QV[cur_layer];
                                bl_has_bias    <= 1'b1;
                                bl_bias_base   <= BIAS_QV[cur_layer];
                                bl_act_scale_q <= npar_scale_q;
                                bl_rs_shift    <= 5'd14;
                                bl_start       <= 1'b1;
                                st             <= S_QV;
                            end else begin
                                cg_idx <= cg_idx + 4'd1;
                                loop_i <= 11'd0;
                                cg_acc <= 32'sd0;
                            end
                        end else begin
                            cg_acc <= next_cg;
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    // qv_fused (200x288): rows 0..71 -> q_addr (8x9b), rows 72..199 -> v_bits (8x16b)
                    S_QV: begin
                        if (bl_out_vld) begin
                            logic sgn_ge0;
                            sgn_ge0 = ~bl_out_data[23]; // exact ste_pm1: >= 0 -> 1!
                            if (bl_out_row < 11'd72) begin
                                hash_q_addr[bl_out_row / 9][bl_out_row % 9] <= sgn_ge0;
                            end else if (bl_out_row < 11'd200) begin
                                logic [7:0] vi;
                                vi = bl_out_row - 11'd72;
                                hash_v_bits[vi >> 4][vi[3:0]] <= sgn_ge0;
                            end
                        end
                        if (bl_done) begin
                            hash_req_vld <= 1'b1;
                            st           <= S_HASH_WAIT;
                        end
                    end

                    S_HASH_WAIT: begin
                        if (hash_resp_vld) begin
                            logic [15:0] am;
                            am = 16'd0;
                            for (int h = 0; h < N_HEADS; h++) begin
                                logic signed [15:0] vs;
                                logic [15:0] av;
                                vs = vscale_rom[cur_layer * N_HEADS + h];
                                av = vs[15] ? (-vs) : vs;
                                if (hash_hit_m[h] && (av > am)) am = av;
                                for (int b = 0; b < VAL_BITS; b++) begin
                                    if (!hash_hit_m[h])
                                        ysc_buf[h*VAL_BITS + b] <= 16'sd0;
                                    else
                                        ysc_buf[h*VAL_BITS + b] <= hash_val_out[h][b] ? vs : (-vs);
                                end
                            end
                            q_amax <= am;
                            loop_i <= 11'd0;
                            st     <= S_Q_YSC;
                        end
                    end

                    S_Q_YSC: begin
                        logic [15:0] am_s, abs_x;
                        logic [19:0] num;
                        logic [3:0]  qa;
                        am_s  = (q_amax == 16'd0) ? 16'd1 : q_amax;
                        abs_x = ysc_buf[loop_i][15] ? (-ysc_buf[loop_i]) : ysc_buf[loop_i];
                        num   = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
                        qa    = (num > 20'd7) ? 4'd7 : num[3:0];
                        a4_buf[loop_i] <= (q_amax == 16'd0) ? 4'sd0 : (ysc_buf[loop_i][15] ? -$signed(qa) : $signed(qa));
                        if (loop_i == 11'd127) begin
                            use_npar_a4    <= 1'b0;
                            bl_rom_addr    <= ROM_OUTP[cur_layer];
                            bl_r_tiles     <= 7'd12;
                            bl_k_tiles     <= 6'd5; // ceil(128/30) = 5
                            bl_gamma_base  <= GAM_OUTP[cur_layer];
                            bl_has_bias    <= 1'b0;
                            bl_act_scale_q <= calc_scale_q(q_amax);
                            bl_rs_shift    <= 5'd19; // gamma_frac(11) + in_frac(12) + 12 - 16 = 19
                            bl_start       <= 1'b1;
                            st             <= S_OUTPROJ;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_OUTPROJ: begin
                        if (bl_out_vld && bl_out_row < 11'd288) begin
                            resid_buf[bl_out_row] <= sat24({resid_buf[bl_out_row][23], resid_buf[bl_out_row]} + {bl_out_data[23], bl_out_data});
                        end
                        if (bl_done) begin
                            // Launch ReLU^2 FFN w1 (1104x288) using saved a4_npar_buf!
                            use_npar_a4    <= 1'b1;
                            bl_rom_addr    <= ROM_W1[cur_layer];
                            bl_r_tiles     <= 7'd46; // 1104/24 = 46 exact!
                            bl_k_tiles     <= 6'd10;
                            bl_gamma_base  <= GAM_W1[cur_layer];
                            bl_has_bias    <= 1'b0;
                            bl_act_scale_q <= npar_scale_q;
                            bl_rs_shift    <= 5'd14;
                            bl_start       <= 1'b1;
                            st             <= S_W1;
                        end
                    end

                    // Compute ReLU^2 inline straight into INT24 Q18.6 ffn_buf[0..1103]!
                    S_W1: begin
                        if (bl_out_vld && bl_out_row < 11'd1104) begin
                            if (bl_out_data <= 24'sd0) begin
                                ffn_buf[bl_out_row] <= 24'sd0;
                            end else begin
                                logic [47:0] sq_r;
                                logic [37:0] sh_r;
                                sq_r = bl_out_data * bl_out_data;
                                sh_r = (sq_r + 48'd512) >> 10; // 2*8 - 6 = 10 -> Q18.6!
                                ffn_buf[bl_out_row] <= (sh_r > 38'd8388607) ? 24'sd8388607 : sh_r[23:0];
                            end
                        end
                        if (bl_done) begin
                            // Stage 2 FFN SubLN: n_ff_mid (D=1104)
                            rn_src_sel <= 2'd2; // ffn_buf
                            rn_dim     <= 11'd1104;
                            rn_inv_dim <= 24'd15197; // round(2^24 / 1104)
                            rn_in_frac <= 5'd6;
                            rn_w_base  <= RN_OFF_NFF_MID[cur_layer];
                            rn_start   <= 1'b1;
                            q_amax     <= 16'd0;
                            st         <= S_NFF_MID;
                        end
                    end

                    S_NFF_MID: begin
                        if (rn_out_vld) begin
                            logic [15:0] av;
                            av = rn_out_data[15] ? (-rn_out_data) : rn_out_data;
                            if (av > q_amax) q_amax <= av;
                        end
                        if (rn_done) begin
                            loop_i <= 11'd0;
                            st     <= S_Q_NFFMID;
                        end
                    end

                    S_Q_NFFMID: begin
                        logic [15:0] am_s, abs_x;
                        logic [19:0] num;
                        logic [3:0]  qa;
                        am_s  = (q_amax == 16'd0) ? 16'd1 : q_amax;
                        abs_x = norm_buf[loop_i][15] ? (-norm_buf[loop_i]) : norm_buf[loop_i];
                        num   = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
                        qa    = (num > 20'd7) ? 4'd7 : num[3:0];
                        a4_buf[loop_i] <= (q_amax == 16'd0) ? 4'sd0 : (norm_buf[loop_i][15] ? -$signed(qa) : $signed(qa));
                        if (loop_i == 11'd1103) begin
                            use_npar_a4    <= 1'b0;
                            bl_rom_addr    <= ROM_W2[cur_layer];
                            bl_r_tiles     <= 7'd12;
                            bl_k_tiles     <= 6'd37; // ceil(1104/30) = 37
                            bl_gamma_base  <= GAM_W2[cur_layer];
                            bl_has_bias    <= 1'b0;
                            bl_act_scale_q <= calc_scale_q(q_amax);
                            bl_rs_shift    <= 5'd14;
                            bl_start       <= 1'b1;
                            st             <= S_W2;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_W2: begin
                        if (bl_out_vld && bl_out_row < 11'd288) begin
                            resid_buf[bl_out_row] <= sat24({resid_buf[bl_out_row][23], resid_buf[bl_out_row]} + {bl_out_data[23], bl_out_data});
                        end
                        if (bl_done) begin
                            if (cur_layer == 1'b0) begin
                                cur_layer  <= 1'b1;
                                rn_src_sel <= 2'd0;
                                rn_dim     <= 11'd288;
                                rn_inv_dim <= 24'd58254;
                                rn_in_frac <= 5'd8;
                                rn_w_base  <= RN_OFF_NREC[1];
                                rn_start   <= 1'b1;
                                st         <= S_NREC;
                            end else begin
                                rn_src_sel <= 2'd0;
                                rn_dim     <= 11'd288;
                                rn_inv_dim <= 24'd58254;
                                rn_in_frac <= 5'd8;
                                rn_w_base  <= RN_OFF_FINAL;
                                rn_start   <= 1'b1;
                                q_amax     <= 16'd0;
                                st         <= S_FINAL_NORM;
                            end
                        end
                    end

                    S_FINAL_NORM: begin
                        if (rn_out_vld) begin
                            logic [15:0] av;
                            av = rn_out_data[15] ? (-rn_out_data) : rn_out_data;
                            if (av > q_amax) q_amax <= av;
                        end
                        if (rn_done) begin
                            loop_i <= 11'd0;
                            st     <= S_Q_FNORM;
                        end
                    end

                    S_Q_FNORM: begin
                        logic [15:0] am_s, abs_x;
                        logic [19:0] num;
                        logic [3:0]  qa;
                        am_s  = (q_amax == 16'd0) ? 16'd1 : q_amax;
                        abs_x = norm_buf[loop_i][15] ? (-norm_buf[loop_i]) : norm_buf[loop_i];
                        num   = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
                        qa    = (num > 20'd7) ? 4'd7 : num[3:0];
                        a4_buf[loop_i] <= (q_amax == 16'd0) ? 4'sd0 : (norm_buf[loop_i][15] ? -$signed(qa) : $signed(qa));
                        if (loop_i == 11'd287) begin
                            use_npar_a4    <= 1'b0;
                            bl_rom_addr    <= ADDR_HEAD[11:0];
                            bl_r_tiles     <= 7'd11; // ceil(256/24) = 11
                            bl_k_tiles     <= 6'd10;
                            bl_gamma_base  <= GAM_HEAD;
                            bl_has_bias    <= 1'b0;
                            bl_act_scale_q <= calc_scale_q(q_amax);
                            bl_rs_shift    <= 5'd14;
                            bl_start       <= 1'b1;
                            st             <= S_HEAD;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_HEAD: begin
                        if (bl_out_vld && bl_out_row < 11'd256) begin
                            logits_buf[bl_out_row] <= sat16({bl_out_data[23], bl_out_data});
                        end
                        if (bl_done) begin
                            cg_idx <= 4'd0;
                            st     <= S_COPY_SCATTER;
                        end
                    end

                    // Scatter-add 2-Way LRU Copy4H boosts straight into logits_buf!
                    S_COPY_SCATTER: begin
                        if (copy_hit_lat[cg_idx]) begin
                            logic [7:0] pb;
                            pb = copy_pred_lat[cg_idx];
                            logits_buf[pb] <= sat16($signed({{9{logits_buf[pb][15]}}, logits_buf[pb]}) + $signed({{9{copy_alpha_q[cg_idx][15]}}, copy_alpha_q[cg_idx]}));
                        end
                        if (cg_idx == COPY_HEADS*COPY_WAYS - 1) begin
                            loop_i      <= 11'd0;
                            max_logit_r <= -16'sd32768;
                            st          <= S_EXP_MAX;
                        end else begin
                            cg_idx <= cg_idx + 4'd1;
                        end
                    end

                    // Find max logit & fire verification observation pulse on cycle 0
                    S_EXP_MAX: begin
                        if (loop_i == 11'd0) dbg_logits_valid <= 1'b1;
                        if (logits_buf[loop_i[7:0]] > max_logit_r) max_logit_r <= logits_buf[loop_i[7:0]];
                        if (loop_i == 11'd255) begin
                            loop_i <= 11'd0;
                            st     <= S_EXP_EVAL;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_EXP_EVAL: begin
                        logic signed [16:0] diff;
                        diff = {logits_buf[loop_i[7:0]][15], logits_buf[loop_i[7:0]]} - {max_logit_r[15], max_logit_r};
                        exp_w_buf[loop_i[7:0]] <= eval_exp_uq18(diff);
                        if (loop_i == 11'd255) begin
                            ac_bit_k     <= 3'd0;
                            ac_lo_sym    <= 9'd0;
                            dec_byte_acc <= 8'd0;
                            st           <= mode_dec_r ? S_AC_BIT_PREP : S_AC_WAIT_RAW;
                        end else begin
                            loop_i <= loop_i + 11'd1;
                        end
                    end

                    S_AC_WAIT_RAW: begin
                        if (raw_in_valid) begin
                            cur_raw_byte <= raw_in_byte;
                            st           <= S_AC_BIT_PREP;
                        end
                    end

                    S_AC_BIT_PREP: begin
                        if (ac_sym_rdy) begin
                            logic [8:0]  step, mid, hi;
                            logic [31:0] m0, m1, mt;
                            logic [47:0] p0_calc;
                            step = 9'd1 << (3'd7 - ac_bit_k);
                            mid  = ac_lo_sym + step;
                            hi   = ac_lo_sym + (step << 1);
                            m0   = 32'd0;
                            m1   = 32'd0;
                            for (int s = 0; s < 256; s++) begin
                                if (s >= ac_lo_sym && s < mid) m0 = m0 + {12'd0, exp_w_buf[s]};
                                if (s >= mid && s < hi)        m1 = m1 + {12'd0, exp_w_buf[s]};
                            end
                            mt      = m0 + m1;
                            p0_calc = ({16'd0, m0} * 48'd16384 + {17'd0, mt[31:1]}) / {16'd0, mt};
                            ac_p0_freq <= (p0_calc < 48'd1) ? 14'd1 : ((p0_calc >= 48'd16384) ? 14'd16383 : p0_calc[13:0]);
                            ac_sym_bit <= cur_raw_byte[3'd7 - ac_bit_k];
                            ac_sym_vld <= 1'b1;
                            st         <= S_AC_BIT_WAIT;
                        end
                    end

                    S_AC_BIT_WAIT: begin
                        logic bit_val;
                        logic [8:0] step;
                        step = 9'd1 << (3'd7 - ac_bit_k);
                        if (!mode_dec_r) begin
                            // Wait for u_ac to accept sym_vld (ac_sym_vld drops) AND finish renorm (ac_sym_rdy returns high)
                            if (!ac_sym_vld && ac_sym_rdy) begin
                                bit_val = cur_raw_byte[3'd7 - ac_bit_k];
                                if (bit_val) ac_lo_sym <= ac_lo_sym + step;
                                if (ac_bit_k == 3'd7) st <= S_NEXT_BYTE;
                                else begin
                                    ac_bit_k <= ac_bit_k + 3'd1;
                                    st       <= S_AC_BIT_PREP;
                                end
                            end
                        end else begin
                            if (ac_dec_vld) begin
                                dec_byte_acc <= {dec_byte_acc[6:0], ac_dec_bit};
                                if (ac_dec_bit) ac_lo_sym <= ac_lo_sym + step;
                                if (ac_bit_k == 3'd7) begin
                                    raw_out_valid <= 1'b1;
                                    raw_out_byte  <= {dec_byte_acc[6:0], ac_dec_bit};
                                    cur_raw_byte  <= {dec_byte_acc[6:0], ac_dec_bit};
                                    st            <= S_NEXT_BYTE;
                                end else begin
                                    ac_bit_k <= ac_bit_k + 3'd1;
                                    st       <= S_AC_BIT_PREP;
                                end
                            end
                        end
                    end

                    S_NEXT_BYTE: begin
                        if (byte_cnt == blk_len_r - 13'd1) begin
                            if (!mode_dec_r) begin
                                ac_flush  <= 1'b1;
                                st        <= S_FLUSH_WAIT;
                            end else begin
                                st <= S_DONE;
                            end
                        end else begin
                            byte_cnt     <= byte_cnt + 13'd1;
                            cur_layer    <= 1'b0;
                            emb_tok_in   <= {1'b0, cur_raw_byte};
                            emb_start    <= 1'b1;
                            copy_req_vld <= 1'b1;
                            st           <= S_EMB_COPY;
                        end
                    end

                    S_FLUSH_WAIT: begin
                        if (ac_flush_done) st <= S_DONE;
                    end

                    S_DONE: begin
                        st <= S_IDLE;
                    end

                    default: st <= S_IDLE;
                endcase
            end
        end
    end
`ifdef SIM_DEBUG
    fsm_t prev_st_dbg;
    always_ff @(posedge clk) begin
        prev_st_dbg <= st;
        if (byte_cnt == 13'd0 && st != prev_st_dbg) begin
            $display("[T0 FSM] st %0d -> %0d (layer=%0d)", prev_st_dbg, st, cur_layer);
            if (prev_st_dbg == S_EMB_COPY)
                $display("  h0[0..5] = %0d %0d %0d %0d %0d %0d", resid_buf[0], resid_buf[1], resid_buf[2], resid_buf[3], resid_buf[4], resid_buf[5]);
            if (prev_st_dbg == S_NREC)
                $display("  L%0d.n_rec[0..5] = %0d %0d %0d %0d %0d %0d", cur_layer, norm_buf[0], norm_buf[1], norm_buf[2], norm_buf[3], norm_buf[4], norm_buf[5]);
            if (prev_st_dbg == S_CONV && cur_layer == 0)
                $display("  L0.hc[0..5] = %0d %0d %0d %0d %0d %0d (q_amax=%0d)", hc_buf[0], hc_buf[1], hc_buf[2], hc_buf[3], hc_buf[4], hc_buf[5], q_amax);
            if (prev_st_dbg == S_Q_HC && cur_layer == 0)
                $display("  L0.a4_hc[0..5] = %0d %0d %0d %0d %0d %0d (scale=%0d)", a4_buf[0], a4_buf[1], a4_buf[2], a4_buf[3], a4_buf[4], a4_buf[5], bl_act_scale_q);
            if (prev_st_dbg == S_RECK && cur_layer == 0)
                $display("  L0.rk[0..5] = %0d %0d %0d %0d %0d %0d", rk_buf[0], rk_buf[1], rk_buf[2], rk_buf[3], rk_buf[4], rk_buf[5]);
            if (prev_st_dbg == S_MG_WAIT && cur_layer == 0)
                $display("  L0.hr[0..5] = %0d %0d %0d %0d %0d %0d", hr_buf[0], hr_buf[1], hr_buf[2], hr_buf[3], hr_buf[4], hr_buf[5]);
            if (prev_st_dbg == S_NREC_MID && cur_layer == 0)
                $display("  L0.n_rec_mid[0..5] = %0d %0d %0d %0d %0d %0d", norm_buf[0], norm_buf[1], norm_buf[2], norm_buf[3], norm_buf[4], norm_buf[5]);
            if (prev_st_dbg == S_RECOUT)
                $display("  L%0d.h_mid[0..5] = %0d %0d %0d %0d %0d %0d", cur_layer, resid_buf[0], resid_buf[1], resid_buf[2], resid_buf[3], resid_buf[4], resid_buf[5]);
            if (prev_st_dbg == S_QV)
                $display("  L%0d.q_addr[0..5] = %0d %0d %0d %0d %0d %0d", cur_layer, hash_q_addr[0], hash_q_addr[1], hash_q_addr[2], hash_q_addr[3], hash_q_addr[4], hash_q_addr[5]);
            if (prev_st_dbg == S_W2)
                $display("  L%0d.h_out[0..5] = %0d %0d %0d %0d %0d %0d", prev_st_dbg == S_W2 ? (st == S_NREC ? 0 : 1) : cur_layer, resid_buf[0], resid_buf[1], resid_buf[2], resid_buf[3], resid_buf[4], resid_buf[5]);
        end
    end
`endif
endmodule
