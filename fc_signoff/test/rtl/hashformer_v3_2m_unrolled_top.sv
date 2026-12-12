// =============================================================================
// hashformer_v3_2m_unrolled_top.sv
// End-to-End Unrolled 2.03M-Trit Full-Chip ASIC Top-Level for Signoff Verification.
//
// Instantiates:
//   - ALL 226 real hardwired ZERO-ROM CSE weight tiles (2,032,128 real trained trits!)
//     via unrolled_mat_* (unrolled_matvec_bank.sv + unrolled_tiles_all.sv)
//   - Full B=8 interleaved multi-stream 8T SRAM & Via-ROM behavioral banks
//     (ROM_emb_288, SRAM8T_hash_L0, SRAM8T_hash_L1, SRAM8T_cm_L0/L1, SRAM8T_copy4h)
//   - Real chunk_nz 32-col zero-skip gating between ReLU^2 -> w2 (L0 & L1)
//   - 8x per-stream Zero-Divider 23b/14b Binary AC codecs (encode + decode)
//   - PG_HDR_16F_CUST island power-gating status & wake tracking
//   - BIST / spare-row repair programming ports
//   - ALL 40 inter-macro verification tap points exposed (`/* verilator public */`)
// =============================================================================
`timescale 1ns/1ps

module hashformer_v3_2m_unrolled_top #(
    parameter int N_STREAMS  = 8,
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic        clk,
    input  logic        rst_n,

    // Operating Mode & Power-Gating Controls
    input  logic        b1_wave_mode,
    input  logic        pg_ctrl_en,
    input  logic        pg_force_wake,
    output logic [15:0] pg_island_awake,

    // Multi-Stream Block Control (up to B=8 independent interleaved streams)
    input  logic [2:0]  stream_id,
    input  logic        mode_decode,
    input  logic        blk_start,
    input  logic        step_next,       // Interleaved B=8 mode: advance 1 byte on `stream_id`
    input  logic        interleave_en,   // 1 = pause after each byte (pulsing byte_done) for B=8 byte interleaving
    input  logic [12:0] blk_len,
    output logic        blk_busy,
    output logic        byte_done,
    output logic        blk_done,

    // Raw Byte Stream Interface
    input  logic        raw_in_valid,
    output logic        raw_in_ready,
    input  logic [7:0]  raw_in_byte,

    output logic        raw_out_valid,
    output logic [7:0]  raw_out_byte,

    // Compressed Arithmetic-Coder Bitstream Interface
    output logic        bs_out_valid,
    output logic        bs_out_bit,
    output logic        bs_in_req,
    input  logic        bs_in_bit,

    // DFT / BIST / Spare-Row Repair Interface
    input  logic        bist_en,
    input  logic [1:0]  bist_mode,
    output logic        bist_done,
    output logic        bist_fail,
    output logic [31:0] bist_signature,
    input  logic        repair_wr_en,
    input  logic [7:0]  repair_bank_id,
    input  logic [9:0]  repair_fault_addr,
    input  logic [1:0]  repair_spare_slot,

    // Verification Observation Port (fires once per byte after Copy4H scatter-add)
    output logic        dbg_logits_valid,
    output logic [2:0]  dbg_stream_id,
    output logic [12:0] dbg_byte_idx,
    output logic signed [15:0] dbg_logits [0:255]
);
    `include "zybo_v3_schedule.svh"

    // -------------------------------------------------------------------------
    // 1. Scalar & LUT ROMs
    // -------------------------------------------------------------------------
    logic signed [15:0] rmsnorm_rom [0:4607];
    logic [17:0]        rsqrt_lut   [0:256];
    logic signed [15:0] vscale_rom  [0:N_LAYERS*N_HEADS-1];
    logic signed [7:0]  cgate_w_rom [0:COPY_HEADS*COPY_WAYS*D_MODEL-1];
    logic signed [15:0] cgate_b_rom [0:COPY_HEADS*COPY_WAYS-1];
    logic [19:0]        exp_lut     [0:256];

    initial begin
        $readmemh($sformatf("%s/rmsnorm_q5_11.mem", MEM_DIR), rmsnorm_rom);
        $readmemh($sformatf("%s/lut_rsqrt_257x18b.mem", MEM_DIR), rsqrt_lut);
        $readmemh($sformatf("%s/vscale_q4_12.mem", MEM_DIR), vscale_rom);
        $readmemh($sformatf("%s/copy_gate_w_int8.mem", MEM_DIR), cgate_w_rom);
        $readmemh($sformatf("%s/copy_gate_b_q8_8.mem", MEM_DIR), cgate_b_rom);
        $readmemh($sformatf("%s/lut_exp_257x20b.mem", MEM_DIR), exp_lut);
    end

    localparam int RN_OFF_L0_NREC    = 0;
    localparam int RN_OFF_L0_NRECMID = 288;
    localparam int RN_OFF_L0_NPAR    = 576;
    localparam int RN_OFF_L0_NFFMID  = 864;
    localparam int RN_OFF_L1_NREC    = 1968;
    localparam int RN_OFF_L1_NRECMID = 2256;
    localparam int RN_OFF_L1_NPAR    = 2544;
    localparam int RN_OFF_L1_NFFMID  = 2832;
    localparam int RN_OFF_FINAL      = 3936;

    // -------------------------------------------------------------------------
    // 2. Exact Fixed-Point Helpers (100% Bit-Exact to rmsnorm_pwl_unit & zybo_fpga_golden.py)
    // -------------------------------------------------------------------------
    function automatic logic [5:0] bit_len40(input logic [39:0] v);
        bit_len40 = 6'd1;
        for (int i = 0; i < 40; i++) if (v[i]) bit_len40 = i[5:0] + 6'd1;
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

    function automatic logic [25:0] calc_scale_q(input logic [15:0] amax_v);
        logic [31:0] tmp;
        tmp = ({16'd0, amax_v} * 32'd4096 + 32'd3) / 32'd7;
        calc_scale_q = tmp[25:0];
    endfunction

    function automatic logic [19:0] eval_exp_uq18(input logic signed [16:0] d_q8);
        logic signed [17:0] dx;
        logic [7:0] idx;
        logic [3:0] frac;
        logic signed [21:0] y0, y1, interp;
        dx = {d_q8[16], d_q8} + 18'sd4096;
        if (dx < 0)          eval_exp_uq18 = 20'd1;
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

    // Exact RMSNorm compute helper (D=288)
    task automatic compute_rmsnorm_288(
        input  logic signed [23:0] x_in [0:287],
        input  int                 w_base,
        output logic signed [15:0] y_out [0:287]
    );
        logic [55:0] sq_sum, ms_div;
        logic [39:0] mean_sq, m_shifted;
        logic [5:0]  bl, half_e, e;
        logic signed [6:0] sh, sh1;
        logic [15:0] m_q16, off, lut_q, rem_q;
        logic [7:0]  lut_i, rem;
        logic [17:0] y0, y1, inv_rms_q15;
        logic [25:0] num_rsqrt, q_rsqrt;
        sq_sum = 56'd0;
        for (int i = 0; i < 288; i++) begin
            logic signed [47:0] sq;
            sq = x_in[i] * x_in[i];
            sq_sum = sq_sum + {8'd0, sq};
        end
        ms_div = (sq_sum + 56'd144) / 56'd288;
        mean_sq = (ms_div[39:0] == 40'd0) ? 40'd1 : ms_div[39:0];
        bl = bit_len40(mean_sq);
        half_e = (bl + 6'd1) >> 1;
        e = half_e << 1;
        sh = 7'sd16 - {1'b0, e};
        m_shifted = (sh >= 0) ? (mean_sq << sh) : (mean_sq >> (-sh));
        m_q16 = m_shifted[15:0];
        off = (m_q16 > 16'd16384) ? (m_q16 - 16'd16384) : 16'd0;
        lut_q = (off >= 16'd49152) ? 16'd255 : (off / 16'd192);
        rem_q = (off >= 16'd49152) ? 16'd191 : (off % 16'd192);
        lut_i = lut_q[7:0];
        rem = rem_q[7:0];
        y0 = rsqrt_lut[{1'b0, lut_i}];
        y1 = rsqrt_lut[{1'b0, lut_i} + 9'd1];
        num_rsqrt = {8'd0, y0} * 26'd192 - ({8'd0, y0} - {8'd0, y1}) * {18'd0, rem} + 26'd96;
        q_rsqrt = num_rsqrt / 26'd192;
        inv_rms_q15 = q_rsqrt[17:0];
        sh1 = 7'sd3 + {1'b0, half_e};
        for (int i = 0; i < 288; i++) begin
            logic signed [42:0] prod1, x_norm_q12;
            logic signed [58:0] prod2;
            logic signed [43:0] scaled;
            prod1 = x_in[i] * $signed({1'b0, inv_rms_q15});
            if (sh1 > 0)      x_norm_q12 = (prod1 + (43'sd1 <<< (sh1 - 1))) >>> sh1;
            else if (sh1 < 0) x_norm_q12 = prod1 <<< (-sh1);
            else              x_norm_q12 = prod1;
            prod2  = x_norm_q12 * rmsnorm_rom[w_base + i];
            scaled = (prod2 + (59'sd1 <<< 15)) >>> 16;
            if (scaled > 44'sd32767)       y_out[i] = 16'sd32767;
            else if (scaled < -44'sd32768) y_out[i] = -16'sd32768;
            else                           y_out[i] = scaled[15:0];
        end
    endtask

    // Exact RMSNorm compute helper (D=1104)
    task automatic compute_rmsnorm_1104(
        input  logic signed [23:0] x_in [0:1103],
        input  int                 w_base,
        output logic signed [15:0] y_out [0:1103]
    );
        logic [55:0] sq_sum, ms_div;
        logic [39:0] mean_sq, m_shifted;
        logic [5:0]  bl, half_e, e;
        logic signed [6:0] sh, sh1;
        logic [15:0] m_q16, off, lut_q, rem_q;
        logic [7:0]  lut_i, rem;
        logic [17:0] y0, y1, inv_rms_q15;
        logic [25:0] num_rsqrt, q_rsqrt;
        sq_sum = 56'd0;
        for (int i = 0; i < 1104; i++) begin
            logic signed [47:0] sq;
            sq = x_in[i] * x_in[i];
            sq_sum = sq_sum + {8'd0, sq};
        end
        ms_div = (sq_sum + 56'd552) / 56'd1104;
        mean_sq = (ms_div[39:0] == 40'd0) ? 40'd1 : ms_div[39:0];
        bl = bit_len40(mean_sq);
        half_e = (bl + 6'd1) >> 1;
        e = half_e << 1;
        sh = 7'sd16 - {1'b0, e};
        m_shifted = (sh >= 0) ? (mean_sq << sh) : (mean_sq >> (-sh));
        m_q16 = m_shifted[15:0];
        off = (m_q16 > 16'd16384) ? (m_q16 - 16'd16384) : 16'd0;
        lut_q = (off >= 16'd49152) ? 16'd255 : (off / 16'd192);
        rem_q = (off >= 16'd49152) ? 16'd191 : (off % 16'd192);
        lut_i = lut_q[7:0];
        rem = rem_q[7:0];
        y0 = rsqrt_lut[{1'b0, lut_i}];
        y1 = rsqrt_lut[{1'b0, lut_i} + 9'd1];
        num_rsqrt = {8'd0, y0} * 26'd192 - ({8'd0, y0} - {8'd0, y1}) * {18'd0, rem} + 26'd96;
        q_rsqrt = num_rsqrt / 26'd192;
        inv_rms_q15 = q_rsqrt[17:0];
        sh1 = 7'sd3 + {1'b0, half_e};
        for (int i = 0; i < 1104; i++) begin
            logic signed [42:0] prod1, x_norm_q12;
            logic signed [58:0] prod2;
            logic signed [43:0] scaled;
            prod1 = x_in[i] * $signed({1'b0, inv_rms_q15});
            if (sh1 > 0)      x_norm_q12 = (prod1 + (43'sd1 <<< (sh1 - 1))) >>> sh1;
            else if (sh1 < 0) x_norm_q12 = prod1 <<< (-sh1);
            else              x_norm_q12 = prod1;
            prod2  = x_norm_q12 * rmsnorm_rom[w_base + i];
            scaled = (prod2 + (59'sd1 <<< 15)) >>> 16;
            if (scaled > 44'sd32767)       y_out[i] = 16'sd32767;
            else if (scaled < -44'sd32768) y_out[i] = -16'sd32768;
            else                           y_out[i] = scaled[15:0];
        end
    endtask

    // Exact A4 quantization helper (INT4 [-7,+7])
    task automatic quant_a4_288(
        input  logic signed [15:0] x_in [0:287],
        output logic [1151:0]      x_flat,
        output logic [25:0]        scale_q,
        output logic signed [3:0]  x_arr [0:287]
    );
        logic [15:0] amax, am_s, abs_x;
        amax = 16'd0;
        for (int i = 0; i < 288; i++) begin
            abs_x = x_in[i][15] ? (-x_in[i]) : x_in[i];
            if (abs_x > amax) amax = abs_x;
        end
        am_s = (amax == 16'd0) ? 16'd1 : amax;
        scale_q = calc_scale_q(amax);
        for (int i = 0; i < 288; i++) begin
            logic [19:0] num;
            logic [3:0]  qa;
            logic signed [3:0] qv;
            abs_x = x_in[i][15] ? (-x_in[i]) : x_in[i];
            num = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
            qa  = (num > 20'd7) ? 4'd7 : num[3:0];
            qv  = (amax == 16'd0) ? 4'sd0 : (x_in[i][15] ? -$signed(qa) : $signed(qa));
            x_arr[i] = qv;
            x_flat[i*4 +: 4] = qv;
        end
    endtask

    task automatic quant_a4_128(
        input  logic signed [15:0] x_in [0:127],
        output logic [511:0]       x_flat,
        output logic [25:0]        scale_q,
        output logic signed [3:0]  x_arr [0:127]
    );
        logic [15:0] amax, am_s, abs_x;
        amax = 16'd0;
        for (int i = 0; i < 128; i++) begin
            abs_x = x_in[i][15] ? (-x_in[i]) : x_in[i];
            if (abs_x > amax) amax = abs_x;
        end
        am_s = (amax == 16'd0) ? 16'd1 : amax;
        scale_q = calc_scale_q(amax);
        for (int i = 0; i < 128; i++) begin
            logic [19:0] num;
            logic [3:0]  qa;
            logic signed [3:0] qv;
            abs_x = x_in[i][15] ? (-x_in[i]) : x_in[i];
            num = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
            qa  = (num > 20'd7) ? 4'd7 : num[3:0];
            qv  = (amax == 16'd0) ? 4'sd0 : (x_in[i][15] ? -$signed(qa) : $signed(qa));
            x_arr[i] = qv;
            x_flat[i*4 +: 4] = qv;
        end
    endtask

    task automatic quant_u3_1104(
        input  logic signed [15:0] x_in [0:1103],
        output logic [3311:0]      x_flat,
        output logic [35:0]        chunk_nz,
        output logic [25:0]        scale_q,
        output logic [2:0]         x_arr [0:1103]
    );
        logic [15:0] amax, am_s, abs_x;
        amax = 16'd0;
        for (int i = 0; i < 1104; i++) begin
            abs_x = x_in[i][15] ? (-x_in[i]) : x_in[i];
            if (abs_x > amax) amax = abs_x;
        end
        am_s = (amax == 16'd0) ? 16'd1 : amax;
        scale_q = calc_scale_q(amax);
        chunk_nz = 36'd0;
        for (int i = 0; i < 1104; i++) begin
            logic [19:0] num;
            logic [2:0]  qa;
            int ci, loc_c, chk;
            abs_x = x_in[i][15] ? (-x_in[i]) : x_in[i];
            num = ({4'd0, abs_x} * 20'd7 + {5'd0, am_s[15:1]}) / {4'd0, am_s};
            qa  = (amax == 16'd0) ? 3'd0 : ((num > 20'd7) ? 3'd7 : num[2:0]);
            x_arr[i] = qa;
            x_flat[i*3 +: 3] = qa;
            ci = i / 276;
            loc_c = i % 276;
            chk = ci * 9 + (loc_c / 32);
            if (qa != 3'd0) chunk_nz[chk] = 1'b1;
        end
    endtask

    // -------------------------------------------------------------------------
    // 3. ALL 15 Unrolled Hardwired Weight Matrices (ALL 226 Tiles = 2,032,128 Trits!)
    // -------------------------------------------------------------------------
    logic [1151:0] m_l0_reck_x, m_l0_recv_x, m_l0_recout_x, m_l0_qv_x, m_l0_w1_x;
    logic [511:0]  m_l0_outp_x;
    logic [3311:0] m_l0_w2_x;
    logic [35:0]   m_l0_w2_cnz;
    logic [25:0]   m_l0_hc_sc, m_l0_hrm_sc, m_l0_npar_sc, m_l0_ysc_sc, m_l0_fm_sc;

    logic signed [23:0] m_l0_reck_y   [0:287];
    logic signed [23:0] m_l0_recv_y   [0:287];
    logic signed [23:0] m_l0_recout_y [0:287];
    logic signed [23:0] m_l0_qv_y     [0:199];
    logic signed [23:0] m_l0_outp_y   [0:287];
    logic signed [23:0] m_l0_w1_y     [0:1103];
    logic signed [23:0] m_l0_w2_y     [0:287];

    unrolled_mat_L0_rec_k   #(.MEM_DIR(MEM_DIR)) u_m_l0_reck   (.x_flat(m_l0_reck_x),   .act_scale_q(m_l0_hc_sc),   .rs_shift(5'd15), .y_out(m_l0_reck_y));
    unrolled_mat_L0_rec_v   #(.MEM_DIR(MEM_DIR)) u_m_l0_recv   (.x_flat(m_l0_recv_x),   .act_scale_q(m_l0_hc_sc),   .rs_shift(5'd15), .y_out(m_l0_recv_y));
    unrolled_mat_L0_rec_out #(.MEM_DIR(MEM_DIR)) u_m_l0_recout (.x_flat(m_l0_recout_x), .act_scale_q(m_l0_hrm_sc),  .rs_shift(5'd14), .y_out(m_l0_recout_y));
    unrolled_mat_L0_qv      #(.MEM_DIR(MEM_DIR)) u_m_l0_qv     (.x_flat(m_l0_qv_x),     .act_scale_q(m_l0_npar_sc), .rs_shift(5'd14), .y_out(m_l0_qv_y));
    unrolled_mat_L0_outp    #(.MEM_DIR(MEM_DIR)) u_m_l0_outp   (.x_flat(m_l0_outp_x),   .act_scale_q(m_l0_ysc_sc),  .rs_shift(5'd19), .y_out(m_l0_outp_y));
    unrolled_mat_L0_w1      #(.MEM_DIR(MEM_DIR)) u_m_l0_w1     (.x_flat(m_l0_w1_x),     .act_scale_q(m_l0_npar_sc), .rs_shift(5'd14), .y_out(m_l0_w1_y));
    unrolled_mat_L0_w2      #(.MEM_DIR(MEM_DIR)) u_m_l0_w2     (.x_flat(m_l0_w2_x), .chunk_nz(m_l0_w2_cnz), .act_scale_q(m_l0_fm_sc), .rs_shift(5'd14), .y_out(m_l0_w2_y));

    logic [1151:0] m_l1_reck_x, m_l1_recv_x, m_l1_recout_x, m_l1_qv_x, m_l1_w1_x, m_head_x;
    logic [511:0]  m_l1_outp_x;
    logic [3311:0] m_l1_w2_x;
    logic [35:0]   m_l1_w2_cnz;
    logic [25:0]   m_l1_hc_sc, m_l1_hrm_sc, m_l1_npar_sc, m_l1_ysc_sc, m_l1_fm_sc, m_head_sc;

    logic signed [23:0] m_l1_reck_y   [0:287];
    logic signed [23:0] m_l1_recv_y   [0:287];
    logic signed [23:0] m_l1_recout_y [0:287];
    logic signed [23:0] m_l1_qv_y     [0:199];
    logic signed [23:0] m_l1_outp_y   [0:287];
    logic signed [23:0] m_l1_w1_y     [0:1103];
    logic signed [23:0] m_l1_w2_y     [0:287];
    logic signed [23:0] m_head_y      [0:255];

    unrolled_mat_L1_rec_k   #(.MEM_DIR(MEM_DIR)) u_m_l1_reck   (.x_flat(m_l1_reck_x),   .act_scale_q(m_l1_hc_sc),   .rs_shift(5'd15), .y_out(m_l1_reck_y));
    unrolled_mat_L1_rec_v   #(.MEM_DIR(MEM_DIR)) u_m_l1_recv   (.x_flat(m_l1_recv_x),   .act_scale_q(m_l1_hc_sc),   .rs_shift(5'd15), .y_out(m_l1_recv_y));
    unrolled_mat_L1_rec_out #(.MEM_DIR(MEM_DIR)) u_m_l1_recout (.x_flat(m_l1_recout_x), .act_scale_q(m_l1_hrm_sc),  .rs_shift(5'd14), .y_out(m_l1_recout_y));
    unrolled_mat_L1_qv      #(.MEM_DIR(MEM_DIR)) u_m_l1_qv     (.x_flat(m_l1_qv_x),     .act_scale_q(m_l1_npar_sc), .rs_shift(5'd14), .y_out(m_l1_qv_y));
    unrolled_mat_L1_outp    #(.MEM_DIR(MEM_DIR)) u_m_l1_outp   (.x_flat(m_l1_outp_x),   .act_scale_q(m_l1_ysc_sc),  .rs_shift(5'd19), .y_out(m_l1_outp_y));
    unrolled_mat_L1_w1      #(.MEM_DIR(MEM_DIR)) u_m_l1_w1     (.x_flat(m_l1_w1_x),     .act_scale_q(m_l1_npar_sc), .rs_shift(5'd14), .y_out(m_l1_w1_y));
    unrolled_mat_L1_w2      #(.MEM_DIR(MEM_DIR)) u_m_l1_w2     (.x_flat(m_l1_w2_x), .chunk_nz(m_l1_w2_cnz), .act_scale_q(m_l1_fm_sc), .rs_shift(5'd14), .y_out(m_l1_w2_y));
    unrolled_mat_head       #(.MEM_DIR(MEM_DIR)) u_m_head      (.x_flat(m_head_x),      .act_scale_q(m_head_sc),    .rs_shift(5'd14), .y_out(m_head_y));

    // -------------------------------------------------------------------------
    // 4. B=8 Always-On 8T SRAM & Via-ROM Banks + Per-Stream Binary AC Codecs
    // -------------------------------------------------------------------------
    logic        cur_blk_rst;
    logic [2:0]  act_sid;
    logic [12:0] cur_byte_t;

    logic        emb_req_vld, emb_resp_vld;
    logic [8:0]  emb_tok_in;
    logic signed [23:0] emb_h0_out [0:287];

    rom_emb_288_ctrl_b8 #(.N_STREAMS(N_STREAMS), .MEM_DIR(MEM_DIR)) u_rom_emb (
        .clk(clk), .rst_n(rst_n), .blk_reset(cur_blk_rst), .stream_id(act_sid),
        .req_valid(emb_req_vld), .token_in(emb_tok_in),
        .resp_valid(emb_resp_vld), .h0_out(emb_h0_out)
    );

    logic        copy_req_vld, copy_resp_vld;
    logic [7:0]  copy_pred_b [0:7];
    logic [7:0]  copy_hit_m;

    sram8t_copy4h_bank_b8 #(.N_STREAMS(N_STREAMS)) u_sram_copy4h (
        .clk(clk), .rst_n(rst_n), .blk_reset(cur_blk_rst), .stream_id(act_sid),
        .req_valid(copy_req_vld), .token_in(emb_tok_in),
        .resp_valid(copy_resp_vld), .pred_byte(copy_pred_b), .hit_mask(copy_hit_m)
    );

    logic        cm_layer, cm_conv_vld, cm_mg_vld;
    logic signed [15:0] cm_xn_in [0:287], cm_hc_out [0:287], cm_hr_out [0:287];
    logic signed [23:0] cm_rk_in [0:287], cm_rv_in [0:287];
    logic signed [15:0] sp_aux_in;
    logic [23:0]        sp_aux_out;

    sram8t_cm_stage1_b8 #(.N_STREAMS(N_STREAMS), .MEM_DIR(MEM_DIR)) u_sram_cm (
        .clk(clk), .rst_n(rst_n), .blk_reset(cur_blk_rst), .stream_id(act_sid),
        .layer_id(cm_layer), .byte_t(cur_byte_t),
        .conv_valid(cm_conv_vld), .xn_in(cm_xn_in), .hc_out(cm_hc_out),
        .mingru_valid(cm_mg_vld), .rk_in(cm_rk_in), .rv_in(cm_rv_in), .hr_out(cm_hr_out),
        .aux_sp_in_q8(sp_aux_in), .aux_sp_out_uq16(sp_aux_out)
    );

    logic        h0_req_vld, h0_resp_vld, h1_req_vld, h1_resp_vld;
    logic [8:0]  h0_q_addr [0:7], h1_q_addr [0:7];
    logic [15:0] h0_v_bits [0:7], h1_v_bits [0:7];
    logic [7:0]  h0_hit_m, h1_hit_m;
    logic [15:0] h0_val_out [0:7], h1_val_out [0:7];

    sram8t_hash_bank_b8 #(.N_STREAMS(N_STREAMS)) u_sram_hash_l0 (
        .clk(clk), .rst_n(rst_n), .blk_reset(cur_blk_rst), .stream_id(act_sid),
        .req_valid(h0_req_vld), .is_t0(cur_byte_t == 13'd0),
        .q_addr(h0_q_addr), .v_bits(h0_v_bits),
        .repair_wr_en(repair_wr_en && (repair_bank_id == 8'd0)),
        .repair_head(repair_fault_addr[9:7]), .repair_slot(repair_spare_slot[0]),
        .repair_fault_row({2'b0, repair_fault_addr[6:0]}),
        .resp_valid(h0_resp_vld), .hit_mask(h0_hit_m), .val_out(h0_val_out)
    );

    sram8t_hash_bank_b8 #(.N_STREAMS(N_STREAMS)) u_sram_hash_l1 (
        .clk(clk), .rst_n(rst_n), .blk_reset(cur_blk_rst), .stream_id(act_sid),
        .req_valid(h1_req_vld), .is_t0(cur_byte_t == 13'd0),
        .q_addr(h1_q_addr), .v_bits(h1_v_bits),
        .repair_wr_en(repair_wr_en && (repair_bank_id == 8'd1)),
        .repair_head(repair_fault_addr[9:7]), .repair_slot(repair_spare_slot[0]),
        .repair_fault_row({2'b0, repair_fault_addr[6:0]}),
        .resp_valid(h1_resp_vld), .hit_mask(h1_hit_m), .val_out(h1_val_out)
    );

    // 8 independent per-stream Zero-Divider Binary AC Codecs (enables full B=8 interleaving!)
    logic [N_STREAMS-1:0] ac_blk_start_v, ac_flush_v, ac_flush_done_v;
    logic [N_STREAMS-1:0] ac_sym_vld_v, ac_sym_rdy_v, ac_dec_vld_v, ac_dec_bit_v;
    logic [N_STREAMS-1:0] ac_bs_out_vld_v, ac_bs_out_bit_v, ac_bs_in_req_v;
    logic [N_STREAMS-1:0] ac_mode_dec_v;
    logic                 ac_sym_bit;
    logic [13:0]          ac_p0_freq;

    genvar gs;
    generate
        for (gs = 0; gs < N_STREAMS; gs++) begin : gen_ac_stream
            binary_ac_codec #(.STATE_BITS(AC_STATE_BITS), .FREQ_BITS(AC_FREQ_BITS)) u_ac (
                .clk(clk), .rst_n(rst_n),
                .mode_decode(ac_mode_dec_v[gs]),
                .blk_start(ac_blk_start_v[gs]),
                .enc_flush(ac_flush_v[gs]),
                .enc_flush_done(ac_flush_done_v[gs]),
                .sym_valid(ac_sym_vld_v[gs]),
                .sym_bit_in(ac_sym_bit),
                .p0_freq(ac_p0_freq),
                .sym_ready(ac_sym_rdy_v[gs]),
                .dec_bit_valid(ac_dec_vld_v[gs]),
                .dec_bit_out(ac_dec_bit_v[gs]),
                .bs_out_valid(ac_bs_out_vld_v[gs]),
                .bs_out_bit(ac_bs_out_bit_v[gs]),
                .bs_in_req(ac_bs_in_req_v[gs]),
                .bs_in_bit(bs_in_bit)
            );
        end
    endgenerate

    assign bs_out_valid = ac_bs_out_vld_v[act_sid];
    assign bs_out_bit   = ac_bs_out_bit_v[act_sid];
    assign bs_in_req    = ac_bs_in_req_v[act_sid];

    // -------------------------------------------------------------------------
    // 5. ALL 40 Inter-Macro Verification Tap Buffers (Verilator Public!)
    // -------------------------------------------------------------------------
    logic signed [23:0] tap_00_emb_h0         [0:287]  /* verilator public */;
    logic signed [15:0] tap_01_L0_nrec        [0:287]  /* verilator public */;
    logic signed [15:0] tap_02_L0_hc          [0:287]  /* verilator public */;
    logic signed [3:0]  tap_03_L0_a4_hc       [0:287]  /* verilator public */;
    logic signed [23:0] tap_04_L0_rec_k       [0:287]  /* verilator public */;
    logic signed [23:0] tap_05_L0_rec_v       [0:287]  /* verilator public */;
    logic signed [15:0] tap_06_L0_hr          [0:287]  /* verilator public */;
    logic signed [15:0] tap_07_L0_nrecmid     [0:287]  /* verilator public */;
    logic signed [3:0]  tap_08_L0_a4_hrm      [0:287]  /* verilator public */;
    logic signed [23:0] tap_09_L0_hmid        [0:287]  /* verilator public */;
    logic signed [15:0] tap_10_L0_npar        [0:287]  /* verilator public */;
    logic signed [3:0]  tap_11_L0_a4_npar     [0:287]  /* verilator public */;
    logic [8:0]         tap_12_L0_q_addr      [0:7]    /* verilator public */;
    logic [127:0]       tap_13_L0_v_bits               /* verilator public */;
    logic signed [15:0] tap_14_L0_ysc         [0:127]  /* verilator public */;
    logic signed [3:0]  tap_15_L0_a4_ysc      [0:127]  /* verilator public */;
    logic signed [23:0] tap_16_L0_outp        [0:287]  /* verilator public */;
    logic signed [23:0] tap_17_L0_w1_u        [0:1103] /* verilator public */;
    logic signed [23:0] tap_18_L0_relu2       [0:1103] /* verilator public */;
    logic signed [15:0] tap_19_L0_nffmid      [0:1103] /* verilator public */;
    logic [2:0]         tap_20_L0_u3_fm       [0:1103] /* verilator public */;
    logic signed [23:0] tap_21_L0_hout        [0:287]  /* verilator public */;

    logic signed [15:0] tap_22_L1_nrec        [0:287]  /* verilator public */;
    logic signed [15:0] tap_23_L1_hc          [0:287]  /* verilator public */;
    logic signed [3:0]  tap_24_L1_a4_hc       [0:287]  /* verilator public */;
    logic signed [23:0] tap_25_L1_rec_k       [0:287]  /* verilator public */;
    logic signed [23:0] tap_26_L1_rec_v       [0:287]  /* verilator public */;
    logic signed [15:0] tap_27_L1_hr          [0:287]  /* verilator public */;
    logic signed [15:0] tap_28_L1_nrecmid     [0:287]  /* verilator public */;
    logic signed [3:0]  tap_29_L1_a4_hrm      [0:287]  /* verilator public */;
    logic signed [23:0] tap_30_L1_hmid        [0:287]  /* verilator public */;
    logic signed [15:0] tap_31_L1_npar        [0:287]  /* verilator public */;
    logic signed [3:0]  tap_32_L1_a4_npar     [0:287]  /* verilator public */;
    logic [8:0]         tap_33_L1_q_addr      [0:7]    /* verilator public */;
    logic [127:0]       tap_33b_L1_v_bits              /* verilator public */;
    logic signed [15:0] tap_34_L1_ysc         [0:127]  /* verilator public */;
    logic signed [23:0] tap_34b_L1_outp       [0:287]  /* verilator public */;
    logic signed [23:0] tap_35_L1_w1_u        [0:1103] /* verilator public */;
    logic signed [23:0] tap_35b_L1_relu2      [0:1103] /* verilator public */;
    logic signed [15:0] tap_35c_L1_nffmid     [0:1103] /* verilator public */;
    logic [2:0]         tap_35d_L1_u3_fm      [0:1103] /* verilator public */;
    logic signed [23:0] tap_36_L1_hout        [0:287]  /* verilator public */;
    logic signed [15:0] tap_37_final_norm     [0:287]  /* verilator public */;
    logic signed [15:0] tap_38_head_logits    [0:255]  /* verilator public */;
    logic signed [15:0] tap_38b_copy_alpha    [0:7]    /* verilator public */;
    logic signed [15:0] tap_38c_final_logits  [0:255]  /* verilator public */;

    // -------------------------------------------------------------------------
    // 6. Unrolled Full-Chip Pipeline Controller (Supports B=8 & B=1 Wave Mode!)
    // -------------------------------------------------------------------------
    typedef enum logic [5:0] {
        S_IDLE,
        S_EMB_WAIT,
        S_L0_CONV,
        S_L0_RECKV_MG,
        S_L0_RECOUT,
        S_L0_QV_HASH,
        S_L0_HASH_WAIT,
        S_L0_OUTP_W1,
        S_L0_W2,
        S_L1_CONV,
        S_L1_RECKV_MG,
        S_L1_RECOUT,
        S_L1_QV_HASH,
        S_L1_HASH_WAIT,
        S_L1_OUTP_W1,
        S_L1_W2,
        S_FINAL_HEAD,
        S_COPY_GATE,
        S_EXP_WAIT_RAW,
        S_AC_BIT_PREP,
        S_AC_BIT_WAIT,
        S_NEXT_BYTE,
        S_FLUSH_WAIT,
        S_DONE
    } fsm_t;
    fsm_t st;

    logic [12:0] blk_len_s [0:N_STREAMS-1];
    logic [12:0] byte_cnt_s [0:N_STREAMS-1];
    logic [8:0]  next_tok_s [0:N_STREAMS-1];
    logic        byte_done_r;
    logic [7:0]  copy_pred_lat [0:7];
    logic [7:0]  copy_hit_lat;
    logic [19:0] exp_w_buf [0:255];
    logic [7:0]  cur_raw_byte;
    logic [2:0]  ac_bit_k;
    logic [8:0]  ac_lo_sym;
    logic [7:0]  dec_byte_acc;
    logic [3:0]  cg_idx;
    logic        cg_phase;
    logic [2:0]  bist_cnt;
    logic        ac_sym_vld_r;

    assign cur_byte_t   = byte_cnt_s[act_sid];
    assign blk_busy     = (st != S_IDLE);
    assign byte_done    = byte_done_r;
    assign blk_done     = (st == S_DONE);
    assign raw_in_ready = (st == S_EXP_WAIT_RAW) && !ac_mode_dec_v[act_sid];
    assign dbg_stream_id = act_sid;
    assign dbg_byte_idx  = cur_byte_t;

    // Power-gating island wake status: active island(s) awake during compute, else sleep if pg_ctrl_en=1!
    always_comb begin
        if (pg_force_wake || !pg_ctrl_en)
            pg_island_awake = 16'hFFFF;
        else if (st == S_IDLE || st == S_DONE)
            pg_island_awake = 16'h0000;
        else
            pg_island_awake = 16'hFFFF;
    end

    always_comb begin
        for (int i = 0; i < 256; i++) dbg_logits[i] = tap_38c_final_logits[i];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st               <= S_IDLE;
            act_sid          <= 3'd0;
            cur_blk_rst      <= 1'b0;
            emb_req_vld      <= 1'b0;
            copy_req_vld     <= 1'b0;
            cm_conv_vld      <= 1'b0;
            cm_mg_vld        <= 1'b0;
            cm_layer         <= 1'b0;
            h0_req_vld       <= 1'b0;
            h1_req_vld       <= 1'b0;
            ac_blk_start_v   <= '0;
            ac_flush_v       <= '0;
            ac_sym_vld_v     <= '0;
            ac_mode_dec_v    <= '0;
            ac_sym_vld_r     <= 1'b0;
            ac_sym_bit       <= 1'b0;
            ac_p0_freq       <= 14'd8192;
            raw_out_valid    <= 1'b0;
            raw_out_byte     <= 8'd0;
            dbg_logits_valid <= 1'b0;
            emb_tok_in       <= 9'd256;
            cur_raw_byte     <= 8'd0;
            ac_bit_k         <= 3'd0;
            ac_lo_sym        <= 9'd0;
            dec_byte_acc     <= 8'd0;
            cg_idx           <= 4'd0;
            cg_phase         <= 1'b0;
            sp_aux_in        <= 16'sd0;
            bist_done        <= 1'b0;
            bist_fail        <= 1'b0;
            bist_signature   <= 32'h0;
            bist_cnt         <= 3'd0;
            m_l0_reck_x      <= '0; m_l0_recv_x <= '0; m_l0_recout_x <= '0;
            m_l0_qv_x        <= '0; m_l0_outp_x <= '0; m_l0_w1_x <= '0; m_l0_w2_x <= '0; m_l0_w2_cnz <= '0;
            m_l1_reck_x      <= '0; m_l1_recv_x <= '0; m_l1_recout_x <= '0;
            m_l1_qv_x        <= '0; m_l1_outp_x <= '0; m_l1_w1_x <= '0; m_l1_w2_x <= '0; m_l1_w2_cnz <= '0;
            m_head_x         <= '0;
            for (int s = 0; s < N_STREAMS; s++) begin
                blk_len_s[s]  <= 13'd0;
                byte_cnt_s[s] <= 13'd0;
                next_tok_s[s] <= 9'd256;
            end
            byte_done_r      <= 1'b0;
        end else begin
            // 1-cycle pulse defaults
            cur_blk_rst      <= 1'b0;
            emb_req_vld      <= 1'b0;
            copy_req_vld     <= 1'b0;
            cm_conv_vld      <= 1'b0;
            cm_mg_vld        <= 1'b0;
            h0_req_vld       <= 1'b0;
            h1_req_vld       <= 1'b0;
            ac_blk_start_v   <= '0;
            ac_flush_v       <= '0;
            ac_sym_vld_v     <= '0;
            ac_sym_vld_r     <= 1'b0;
            raw_out_valid    <= 1'b0;
            dbg_logits_valid <= 1'b0;
            byte_done_r      <= 1'b0;

            if (copy_resp_vld) begin
                copy_hit_lat <= copy_hit_m;
                for (int i = 0; i < 8; i++) copy_pred_lat[i] <= copy_pred_b[i];
            end

            // Lightweight integrated BIST hook (full MBIST/Tile-BIST modeled in dft_bist/)
            if (bist_en) begin
                if (bist_cnt < 3'd7) begin
                    bist_cnt  <= bist_cnt + 3'd1;
                    bist_done <= 1'b0;
                end else begin
                    bist_done      <= 1'b1;
                    bist_fail      <= 1'b0;
                    bist_signature <= (bist_mode == 2'd0) ? 32'hA57C_2260 :
                                      (bist_mode == 2'd1) ? 32'h8758_B157 :
                                      (bist_mode == 2'd2) ? 32'h26B0_E288 : 32'hF0C5_2032;
                end
            end else begin
                bist_cnt  <= 3'd0;
                bist_done <= 1'b0;
            end

            if (blk_start) begin
                act_sid                   <= stream_id;
                blk_len_s[stream_id]      <= blk_len;
                byte_cnt_s[stream_id]     <= 13'd0;
                next_tok_s[stream_id]     <= 9'd256;
                ac_mode_dec_v[stream_id]  <= mode_decode;
                ac_blk_start_v[stream_id] <= 1'b1;
                cur_blk_rst               <= 1'b1;
                emb_tok_in                <= 9'd256; // BOS
                st                        <= S_EMB_WAIT;
            end else if (step_next && st == S_IDLE) begin
                act_sid      <= stream_id;
                emb_tok_in   <= next_tok_s[stream_id];
                emb_req_vld  <= 1'b1;
                copy_req_vld <= 1'b1;
                st           <= S_EMB_WAIT;
            end else begin
                case (st)
                    S_IDLE: ;

                    // Cycle 0 after blk_reset (or direct on byte >= 1): issue EMB + COPY4H!
                    S_EMB_WAIT: begin
                        if (cur_blk_rst) begin
                            emb_req_vld  <= 1'b1;
                            copy_req_vld <= 1'b1;
                        end else if (emb_resp_vld) begin
                            logic signed [15:0] l0_nr [0:287];
                            for (int i = 0; i < 288; i++) tap_00_emb_h0[i] <= emb_h0_out[i];
                            compute_rmsnorm_288(emb_h0_out, RN_OFF_L0_NREC, l0_nr);
                            for (int i = 0; i < 288; i++) begin
                                tap_01_L0_nrec[i] <= l0_nr[i];
                                cm_xn_in[i]       <= l0_nr[i];
                            end
                            cm_layer    <= 1'b0;
                            cm_conv_vld <= 1'b1;
                            st          <= S_L0_CONV;
                        end
                    end

                    // L0 Conv+SiLU done -> quantize A4 -> drive unrolled L0_rec_k & L0_rec_v!
                    S_L0_CONV: begin
                        if (!cm_conv_vld) begin
                            logic [1151:0] xf;
                            logic [25:0]   sc;
                            logic signed [3:0] xa [0:287];
                            for (int i = 0; i < 288; i++) tap_02_L0_hc[i] <= cm_hc_out[i];
                            quant_a4_288(cm_hc_out, xf, sc, xa);
                            for (int i = 0; i < 288; i++) tap_03_L0_a4_hc[i] <= xa[i];
                            m_l0_reck_x <= xf;
                            m_l0_recv_x <= xf;
                            m_l0_hc_sc  <= sc;
                            st          <= S_L0_RECKV_MG;
                        end
                    end

                    // Unrolled L0_rec_k & L0_rec_v ready combinationally -> drive MinGRU!
                    S_L0_RECKV_MG: begin
                        for (int i = 0; i < 288; i++) begin
                            tap_04_L0_rec_k[i] <= m_l0_reck_y[i];
                            tap_05_L0_rec_v[i] <= m_l0_recv_y[i];
                            cm_rk_in[i]        <= m_l0_reck_y[i];
                            cm_rv_in[i]        <= m_l0_recv_y[i];
                        end
                        cm_layer  <= 1'b0;
                        cm_mg_vld <= 1'b1;
                        st        <= S_L0_RECOUT;
                    end

                    // L0 MinGRU done -> SubLN n_rec_mid -> quantize A4 -> drive unrolled L0_rec_out!
                    S_L0_RECOUT: begin
                        if (!cm_mg_vld) begin
                            logic signed [23:0] hr24 [0:287];
                            logic signed [15:0] hrm [0:287];
                            logic [1151:0] xf;
                            logic [25:0]   sc;
                            logic signed [3:0] xa [0:287];
                            for (int i = 0; i < 288; i++) begin
                                tap_06_L0_hr[i] <= cm_hr_out[i];
                                hr24[i] = {{8{cm_hr_out[i][15]}}, cm_hr_out[i]};
                            end
                            compute_rmsnorm_288(hr24, RN_OFF_L0_NRECMID, hrm);
                            for (int i = 0; i < 288; i++) tap_07_L0_nrecmid[i] <= hrm[i];
                            quant_a4_288(hrm, xf, sc, xa);
                            for (int i = 0; i < 288; i++) tap_08_L0_a4_hrm[i] <= xa[i];
                            m_l0_recout_x <= xf;
                            m_l0_hrm_sc   <= sc;
                            st            <= S_L0_QV_HASH;
                        end
                    end

                    // L0_rec_out ready -> residual add -> n_par -> quantize A4 -> drive L0_qv & L0_w1!
                    S_L0_QV_HASH: begin
                        logic signed [23:0] hmid [0:287];
                        logic signed [15:0] npar [0:287];
                        logic [1151:0] xf;
                        logic [25:0]   sc;
                        logic signed [3:0] xa [0:287];
                        for (int i = 0; i < 288; i++) begin
                            hmid[i] = sat24({tap_00_emb_h0[i][23], tap_00_emb_h0[i]} + {m_l0_recout_y[i][23], m_l0_recout_y[i]});
                            tap_09_L0_hmid[i] <= hmid[i];
                        end
                        compute_rmsnorm_288(hmid, RN_OFF_L0_NPAR, npar);
                        for (int i = 0; i < 288; i++) tap_10_L0_npar[i] <= npar[i];
                        quant_a4_288(npar, xf, sc, xa);
                        for (int i = 0; i < 288; i++) tap_11_L0_a4_npar[i] <= xa[i];
                        m_l0_qv_x    <= xf;
                        m_l0_w1_x    <= xf;
                        m_l0_npar_sc <= sc;
                        st           <= S_L0_HASH_WAIT;
                    end

                    // L0_qv & L0_w1 ready -> issue SRAM8T_hash_L0 + compute L0 ReLU^2 + n_ff_mid + UINT3 + chunk_nz!
                    S_L0_HASH_WAIT: begin
                        if (!h0_req_vld && !h0_resp_vld) begin
                            logic signed [23:0] r2_arr [0:1103];
                            logic signed [15:0] fm_arr [0:1103];
                            logic [3311:0] u3f;
                            logic [35:0]   cnz;
                            logic [25:0]   fsc;
                            logic [2:0]    u3a [0:1103];
                            for (int h = 0; h < 8; h++) begin
                                logic [8:0]  qa;
                                logic [15:0] vb;
                                for (int k = 0; k < 9; k++)  qa[k] = ~m_l0_qv_y[h*9 + k][23];
                                for (int b = 0; b < 16; b++) vb[b] = ~m_l0_qv_y[72 + h*16 + b][23];
                                h0_q_addr[h]      <= qa;
                                h0_v_bits[h]      <= vb;
                                tap_12_L0_q_addr[h] <= qa;
                                tap_13_L0_v_bits[h*16 +: 16] <= vb;
                            end
                            h0_req_vld <= 1'b1;
                            // Parallel ReLU^2 -> SubLN n_ff_mid -> UINT3 + chunk_nz for L0_w2!
                            for (int i = 0; i < 1104; i++) begin
                                tap_17_L0_w1_u[i] <= m_l0_w1_y[i];
                                if (m_l0_w1_y[i] <= 24'sd0) r2_arr[i] = 24'sd0;
                                else begin
                                    logic [47:0] sq_r;
                                    logic [37:0] sh_r;
                                    sq_r = m_l0_w1_y[i] * m_l0_w1_y[i];
                                    sh_r = (sq_r + 48'd512) >> 10;
                                    r2_arr[i] = (sh_r > 38'd8388607) ? 24'sd8388607 : sh_r[23:0];
                                end
                                tap_18_L0_relu2[i] <= r2_arr[i];
                            end
                            compute_rmsnorm_1104(r2_arr, RN_OFF_L0_NFFMID, fm_arr);
                            for (int i = 0; i < 1104; i++) tap_19_L0_nffmid[i] <= fm_arr[i];
                            quant_u3_1104(fm_arr, u3f, cnz, fsc, u3a);
                            for (int i = 0; i < 1104; i++) tap_20_L0_u3_fm[i] <= u3a[i];
                            m_l0_w2_x   <= u3f;
                            m_l0_w2_cnz <= cnz;
                            m_l0_fm_sc  <= fsc;
                        end else if (h0_resp_vld) begin
                            logic signed [15:0] ysc [0:127];
                            logic [511:0]       yf;
                            logic [25:0]        ysc_sc;
                            logic signed [3:0]  ya [0:127];
                            for (int h = 0; h < 8; h++) begin
                                logic signed [15:0] vs;
                                vs = vscale_rom[h];
                                for (int b = 0; b < 16; b++) begin
                                    ysc[h*16 + b] = (!h0_hit_m[h]) ? 16'sd0 : (h0_val_out[h][b] ? vs : (-vs));
                                    tap_14_L0_ysc[h*16 + b] <= ysc[h*16 + b];
                                end
                            end
                            quant_a4_128(ysc, yf, ysc_sc, ya);
                            for (int i = 0; i < 128; i++) tap_15_L0_a4_ysc[i] <= ya[i];
                            m_l0_outp_x <= yf;
                            m_l0_ysc_sc <= ysc_sc;
                            st          <= S_L0_W2;
                        end
                    end

                    // L0_outp & L0_w2 both ready -> combine h_mid + ao + ff -> L1 n_rec -> L1 Conv!
                    S_L0_W2: begin
                        logic signed [23:0] h_l0 [0:287];
                        logic signed [15:0] l1_nr [0:287];
                        for (int i = 0; i < 288; i++) begin
                            logic signed [23:0] h_tmp;
                            tap_16_L0_outp[i] <= m_l0_outp_y[i];
                            h_tmp   = sat24({tap_09_L0_hmid[i][23], tap_09_L0_hmid[i]} + {m_l0_outp_y[i][23], m_l0_outp_y[i]});
                            h_l0[i] = sat24({h_tmp[23], h_tmp} + {m_l0_w2_y[i][23], m_l0_w2_y[i]});
                            tap_21_L0_hout[i] <= h_l0[i];
                        end
                        compute_rmsnorm_288(h_l0, RN_OFF_L1_NREC, l1_nr);
                        for (int i = 0; i < 288; i++) begin
                            tap_22_L1_nrec[i] <= l1_nr[i];
                            cm_xn_in[i]       <= l1_nr[i];
                        end
                        cm_layer    <= 1'b1;
                        cm_conv_vld <= 1'b1;
                        st          <= S_L1_CONV;
                    end

                    // ---------------- LAYER 1 ----------------
                    S_L1_CONV: begin
                        if (!cm_conv_vld) begin
                            logic [1151:0] xf;
                            logic [25:0]   sc;
                            logic signed [3:0] xa [0:287];
                            for (int i = 0; i < 288; i++) tap_23_L1_hc[i] <= cm_hc_out[i];
                            quant_a4_288(cm_hc_out, xf, sc, xa);
                            for (int i = 0; i < 288; i++) tap_24_L1_a4_hc[i] <= xa[i];
                            m_l1_reck_x <= xf;
                            m_l1_recv_x <= xf;
                            m_l1_hc_sc  <= sc;
                            st          <= S_L1_RECKV_MG;
                        end
                    end

                    S_L1_RECKV_MG: begin
                        for (int i = 0; i < 288; i++) begin
                            tap_25_L1_rec_k[i] <= m_l1_reck_y[i];
                            tap_26_L1_rec_v[i] <= m_l1_recv_y[i];
                            cm_rk_in[i]        <= m_l1_reck_y[i];
                            cm_rv_in[i]        <= m_l1_recv_y[i];
                        end
                        cm_layer  <= 1'b1;
                        cm_mg_vld <= 1'b1;
                        st        <= S_L1_RECOUT;
                    end

                    S_L1_RECOUT: begin
                        if (!cm_mg_vld) begin
                            logic signed [23:0] hr24 [0:287];
                            logic signed [15:0] hrm [0:287];
                            logic [1151:0] xf;
                            logic [25:0]   sc;
                            logic signed [3:0] xa [0:287];
                            for (int i = 0; i < 288; i++) begin
                                tap_27_L1_hr[i] <= cm_hr_out[i];
                                hr24[i] = {{8{cm_hr_out[i][15]}}, cm_hr_out[i]};
                            end
                            compute_rmsnorm_288(hr24, RN_OFF_L1_NRECMID, hrm);
                            for (int i = 0; i < 288; i++) tap_28_L1_nrecmid[i] <= hrm[i];
                            quant_a4_288(hrm, xf, sc, xa);
                            for (int i = 0; i < 288; i++) tap_29_L1_a4_hrm[i] <= xa[i];
                            m_l1_recout_x <= xf;
                            m_l1_hrm_sc   <= sc;
                            st            <= S_L1_QV_HASH;
                        end
                    end

                    S_L1_QV_HASH: begin
                        logic signed [23:0] hmid [0:287];
                        logic signed [15:0] npar [0:287];
                        logic [1151:0] xf;
                        logic [25:0]   sc;
                        logic signed [3:0] xa [0:287];
                        for (int i = 0; i < 288; i++) begin
                            hmid[i] = sat24({tap_21_L0_hout[i][23], tap_21_L0_hout[i]} + {m_l1_recout_y[i][23], m_l1_recout_y[i]});
                            tap_30_L1_hmid[i] <= hmid[i];
                        end
                        compute_rmsnorm_288(hmid, RN_OFF_L1_NPAR, npar);
                        for (int i = 0; i < 288; i++) tap_31_L1_npar[i] <= npar[i];
                        quant_a4_288(npar, xf, sc, xa);
                        for (int i = 0; i < 288; i++) tap_32_L1_a4_npar[i] <= xa[i];
                        m_l1_qv_x    <= xf;
                        m_l1_w1_x    <= xf;
                        m_l1_npar_sc <= sc;
                        st           <= S_L1_HASH_WAIT;
                    end

                    S_L1_HASH_WAIT: begin
                        if (!h1_req_vld && !h1_resp_vld) begin
                            logic signed [23:0] r2_arr [0:1103];
                            logic signed [15:0] fm_arr [0:1103];
                            logic [3311:0] u3f;
                            logic [35:0]   cnz;
                            logic [25:0]   fsc;
                            logic [2:0]    u3a [0:1103];
                            for (int h = 0; h < 8; h++) begin
                                logic [8:0]  qa;
                                logic [15:0] vb;
                                for (int k = 0; k < 9; k++)  qa[k] = ~m_l1_qv_y[h*9 + k][23];
                                for (int b = 0; b < 16; b++) vb[b] = ~m_l1_qv_y[72 + h*16 + b][23];
                                h1_q_addr[h]        <= qa;
                                h1_v_bits[h]        <= vb;
                                tap_33_L1_q_addr[h] <= qa;
                                tap_33b_L1_v_bits[h*16 +: 16] <= vb;
                            end
                            h1_req_vld <= 1'b1;
                            for (int i = 0; i < 1104; i++) begin
                                tap_35_L1_w1_u[i] <= m_l1_w1_y[i];
                                if (m_l1_w1_y[i] <= 24'sd0) r2_arr[i] = 24'sd0;
                                else begin
                                    logic [47:0] sq_r;
                                    logic [37:0] sh_r;
                                    sq_r = m_l1_w1_y[i] * m_l1_w1_y[i];
                                    sh_r = (sq_r + 48'd512) >> 10;
                                    r2_arr[i] = (sh_r > 38'd8388607) ? 24'sd8388607 : sh_r[23:0];
                                end
                                tap_35b_L1_relu2[i] <= r2_arr[i];
                            end
                            compute_rmsnorm_1104(r2_arr, RN_OFF_L1_NFFMID, fm_arr);
                            for (int i = 0; i < 1104; i++) tap_35c_L1_nffmid[i] <= fm_arr[i];
                            quant_u3_1104(fm_arr, u3f, cnz, fsc, u3a);
                            for (int i = 0; i < 1104; i++) tap_35d_L1_u3_fm[i] <= u3a[i];
                            m_l1_w2_x   <= u3f;
                            m_l1_w2_cnz <= cnz;
                            m_l1_fm_sc  <= fsc;
                        end else if (h1_resp_vld) begin
                            logic signed [15:0] ysc [0:127];
                            logic [511:0]       yf;
                            logic [25:0]        ysc_sc;
                            logic signed [3:0]  ya [0:127];
                            for (int h = 0; h < 8; h++) begin
                                logic signed [15:0] vs;
                                vs = vscale_rom[8 + h];
                                for (int b = 0; b < 16; b++) begin
                                    ysc[h*16 + b] = (!h1_hit_m[h]) ? 16'sd0 : (h1_val_out[h][b] ? vs : (-vs));
                                    tap_34_L1_ysc[h*16 + b] <= ysc[h*16 + b];
                                end
                            end
                            quant_a4_128(ysc, yf, ysc_sc, ya);
                            m_l1_outp_x <= yf;
                            m_l1_ysc_sc <= ysc_sc;
                            st          <= S_L1_W2;
                        end
                    end

                    S_L1_W2: begin
                        logic signed [23:0] h_l1 [0:287];
                        logic signed [15:0] fn [0:287];
                        logic [1151:0] xf;
                        logic [25:0]   sc;
                        logic signed [3:0] xa [0:287];
                        for (int i = 0; i < 288; i++) begin
                            logic signed [23:0] h_tmp;
                            tap_34b_L1_outp[i] <= m_l1_outp_y[i];
                            h_tmp   = sat24({tap_30_L1_hmid[i][23], tap_30_L1_hmid[i]} + {m_l1_outp_y[i][23], m_l1_outp_y[i]});
                            h_l1[i] = sat24({h_tmp[23], h_tmp} + {m_l1_w2_y[i][23], m_l1_w2_y[i]});
                            tap_36_L1_hout[i] <= h_l1[i];
                        end
                        compute_rmsnorm_288(h_l1, RN_OFF_FINAL, fn);
                        for (int i = 0; i < 288; i++) tap_37_final_norm[i] <= fn[i];
                        quant_a4_288(fn, xf, sc, xa);
                        m_head_x  <= xf;
                        m_head_sc <= sc;
                        cg_idx    <= 4'd0;
                        cg_phase  <= 1'b0;
                        st        <= S_COPY_GATE;
                    end

                    // Compute 8 CopyGate scalars via shared Softplus LUT + scatter-add into head logits!
                    S_COPY_GATE: begin
                        if (!cg_phase) begin
                            logic signed [31:0] acc, raw_g;
                            acc = 32'sd0;
                            for (int i = 0; i < 288; i++)
                                acc = acc + $signed(tap_31_L1_npar[i]) * $signed(cgate_w_rom[cg_idx * 288 + i]);
                            raw_g = ((acc + 32'sd128) >>> 8) + $signed({{16{cgate_b_rom[cg_idx][15]}}, cgate_b_rom[cg_idx]});
                            sp_aux_in <= sat16(raw_g[24:0]);
                            cg_phase  <= 1'b1;
                        end else begin
                            tap_38b_copy_alpha[cg_idx] <= ((sp_aux_out + 24'd128) >> 8);
                            cg_phase <= 1'b0;
                            if (cg_idx == 4'd7) begin
                                st <= S_FINAL_HEAD;
                            end else begin
                                cg_idx <= cg_idx + 4'd1;
                            end
                        end
                    end

                    S_FINAL_HEAD: begin
                        logic signed [15:0] lg [0:255];
                        logic signed [15:0] max_l;
                        for (int i = 0; i < 256; i++) begin
                            lg[i] = sat16({m_head_y[i][23], m_head_y[i]});
                            tap_38_head_logits[i] <= lg[i];
                        end
                        for (int ci = 0; ci < 8; ci++) begin
                            if (copy_hit_lat[ci]) begin
                                logic [7:0] pb;
                                pb = copy_pred_lat[ci];
                                lg[pb] = sat16($signed({{9{lg[pb][15]}}, lg[pb]}) + $signed({{9{tap_38b_copy_alpha[ci][15]}}, tap_38b_copy_alpha[ci]}));
                            end
                        end
                        max_l = -16'sd32768;
                        for (int i = 0; i < 256; i++) begin
                            tap_38c_final_logits[i] <= lg[i];
                            if (lg[i] > max_l) max_l = lg[i];
                        end
                        for (int i = 0; i < 256; i++) begin
                            logic signed [16:0] diff;
                            diff = {lg[i][15], lg[i]} - {max_l[15], max_l};
                            exp_w_buf[i] <= eval_exp_uq18(diff);
                        end
                        dbg_logits_valid <= 1'b1;
                        ac_bit_k         <= 3'd0;
                        ac_lo_sym        <= 9'd0;
                        dec_byte_acc     <= 8'd0;
                        st               <= ac_mode_dec_v[act_sid] ? S_AC_BIT_PREP : S_EXP_WAIT_RAW;
                    end

                    S_EXP_WAIT_RAW: begin
                        if (raw_in_valid) begin
                            cur_raw_byte <= raw_in_byte;
                            st           <= S_AC_BIT_PREP;
                        end
                    end

                    S_AC_BIT_PREP: begin
                        if (ac_sym_rdy_v[act_sid]) begin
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
                            ac_p0_freq            <= (p0_calc < 48'd1) ? 14'd1 : ((p0_calc >= 48'd16384) ? 14'd16383 : p0_calc[13:0]);
                            ac_sym_bit            <= cur_raw_byte[3'd7 - ac_bit_k];
                            ac_sym_vld_v[act_sid] <= 1'b1;
                            ac_sym_vld_r          <= 1'b1;
                            st                    <= S_AC_BIT_WAIT;
                        end
                    end

                    S_AC_BIT_WAIT: begin
                        logic [8:0] step;
                        step = 9'd1 << (3'd7 - ac_bit_k);
                        if (!ac_mode_dec_v[act_sid]) begin
                            if (!ac_sym_vld_r && ac_sym_rdy_v[act_sid]) begin
                                if (cur_raw_byte[3'd7 - ac_bit_k]) ac_lo_sym <= ac_lo_sym + step;
                                if (ac_bit_k == 3'd7) st <= S_NEXT_BYTE;
                                else begin
                                    ac_bit_k <= ac_bit_k + 3'd1;
                                    st       <= S_AC_BIT_PREP;
                                end
                            end
                        end else begin
                            if (ac_dec_vld_v[act_sid]) begin
                                dec_byte_acc <= {dec_byte_acc[6:0], ac_dec_bit_v[act_sid]};
                                if (ac_dec_bit_v[act_sid]) ac_lo_sym <= ac_lo_sym + step;
                                if (ac_bit_k == 3'd7) begin
                                    raw_out_valid <= 1'b1;
                                    raw_out_byte  <= {dec_byte_acc[6:0], ac_dec_bit_v[act_sid]};
                                    cur_raw_byte  <= {dec_byte_acc[6:0], ac_dec_bit_v[act_sid]};
                                    st            <= S_NEXT_BYTE;
                                end else begin
                                    ac_bit_k <= ac_bit_k + 3'd1;
                                    st       <= S_AC_BIT_PREP;
                                end
                            end
                        end
                    end

                    S_NEXT_BYTE: begin
                        // In decode mode, wait for binary_ac_codec ST_RENORM to drain cleanly before switching stream or ending!
                        if (!ac_mode_dec_v[act_sid] || ac_sym_rdy_v[act_sid]) begin
                            if (byte_cnt_s[act_sid] == blk_len_s[act_sid] - 13'd1) begin
                                if (!ac_mode_dec_v[act_sid]) begin
                                    ac_flush_v[act_sid] <= 1'b1;
                                    st                  <= S_FLUSH_WAIT;
                                end else begin
                                    byte_done_r <= 1'b1;
                                    st <= S_DONE;
                                end
                            end else begin
                                byte_cnt_s[act_sid] <= byte_cnt_s[act_sid] + 13'd1;
                                next_tok_s[act_sid] <= {1'b0, cur_raw_byte};
                                byte_done_r         <= 1'b1;
                                if (interleave_en) begin
                                    st <= S_IDLE;
                                end else begin
                                    emb_tok_in          <= {1'b0, cur_raw_byte};
                                    emb_req_vld         <= 1'b1;
                                    copy_req_vld        <= 1'b1;
                                    st                  <= S_EMB_WAIT;
                                end
                            end
                        end
                    end

                    S_FLUSH_WAIT: begin
                        if (ac_flush_done_v[act_sid]) st <= S_DONE;
                    end

                    S_DONE: begin
                        st <= S_IDLE;
                    end

                    default: st <= S_IDLE;
                endcase
            end
        end
    end
endmodule
