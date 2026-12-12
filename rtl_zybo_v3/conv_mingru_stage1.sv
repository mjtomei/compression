// =============================================================================
// conv_mingru_stage1.sv
// Stage 1 Recurrent Unit: MultiScaleCausalConv (k=4, 8, 16) + SiLU PWL LUT +
// 24-bit UQ8.16 Scalar MinGRU Recurrence (Sigmoid UQ0.16 & Softplus UQ8.16 LUTs).
//
// Exact bit-for-bit match to zybo_fpga_golden.py & export_zybo_v3_mem.py:
//   - Weight ROM layout per layer (2688 INT8 Q2.6 weights):
//       ch 0..95   (k=4):  offset = ch*4 + tap       (0..383)
//       ch 96..191 (k=8):  offset = 384 + (ch-96)*8  (384..1151)
//       ch 192..287(k=16): offset = 1152 + (ch-192)*16 (1152..2687)
//   - Causal tap order: tap=0 is oldest (delay = ksz-1), tap=ksz-1 is newest (delay = 0).
//   - 1-cycle zero-cost block reset: step_t masks out stale ring taps (delay > step_t -> 0)
//     and forces MinGRU h_prev = 0 on step_t == 0!
// =============================================================================
`timescale 1ns/1ps

module conv_mingru_stage1 #(
    parameter int D_MODEL    = 288,
    parameter int N_LAYERS   = 2,
    parameter int N_STREAMS  = 2,
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic                        clk,
    input  logic                        rst_n,

    input  logic                        blk_reset,
    input  logic [$clog2(N_STREAMS+1)-1:0] stream_id,
    input  logic                        layer_id,
    input  logic [12:0]                 byte_t,        // current step t = 0..4095 in block

    // --- Sub-op A: Causal Conv1D + SiLU (input Q9.7 xn -> output Q8.8 hc) ---
    input  logic                        conv_start,
    output logic [8:0]                  xn_rd_addr,
    input  logic signed [15:0]          xn_rd_data,    // Q9.7 from RMSNorm
    output logic                        hc_out_valid,
    output logic [8:0]                  hc_out_idx,
    output logic signed [15:0]          hc_out_data,   // Q8.8 after SiLU LUT
    output logic                        conv_done,

    // --- Sub-op B: 24-bit UQ8.16 Scalar MinGRU Step (rk, rv Q16.8 -> hr Q8.8) ---
    input  logic                        mingru_valid,
    input  logic [8:0]                  mingru_ch,
    input  logic signed [23:0]          rk_q8,         // Q16.8 from rec_k
    input  logic signed [23:0]          rv_q8,         // Q16.8 from rec_v
    output logic                        hr_out_valid,
    output logic [8:0]                  hr_out_idx,
    output logic signed [15:0]          hr_out_data,   // Q8.8 -> feeds SubLN (n_rec_mid)

    // --- Shared Softplus LUT port (reused by Copy4H copy_gate -> 0 extra LUTs!) ---
    input  logic signed [15:0]          aux_sp_in_q8,
    output logic [23:0]                 aux_sp_out_uq16
);
    localparam int C_GRP = D_MODEL / 3; // 96
    localparam int LAYER_W_SZ = C_GRP * 28; // 2688

    logic signed [15:0] silu_lut [0:256];
    logic [17:0]        sig_lut  [0:256];
    logic [23:0]        sp_lut   [0:256];
    (* rom_style = "block" *)       logic signed [7:0]  conv_w   [0:N_LAYERS*LAYER_W_SZ-1];
    logic signed [15:0] conv_b   [0:N_LAYERS*D_MODEL-1];

    initial begin
        $readmemh($sformatf("%s/lut_silu_257x16b.mem", MEM_DIR), silu_lut);
        $readmemh($sformatf("%s/lut_sigmoid_257x18b.mem", MEM_DIR), sig_lut);
        $readmemh($sformatf("%s/lut_softplus_257x24b.mem", MEM_DIR), sp_lut);
        $readmemh($sformatf("%s/conv_w_int8.mem", MEM_DIR), conv_w);
        $readmemh($sformatf("%s/conv_b_q8_8.mem", MEM_DIR), conv_b);
    end

    // 256-entry Uniform PWL LUT Evaluators (bit-exact match to zybo_fpga_golden.py!)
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

    // -------------------------------------------------------------------------
    // 1. 24-bit UQ8.16 Scalar MinGRU State Bank (1-cycle zero-cost reset via byte_t==0!)
    // -------------------------------------------------------------------------
    (* ram_style = "block" *)
    logic [23:0] h_state [0:N_STREAMS*N_LAYERS*D_MODEL-1];

    logic [10:0] mg_addr;
    assign mg_addr = (stream_id[0] * N_LAYERS + layer_id) * D_MODEL + mingru_ch;

    logic        mg_vld_d1, mg_is_t0_d1;
    logic [8:0]  mg_ch_d1;
    logic [10:0] mg_addr_d1;
    logic [16:0] z_d1;
    logic [23:0] v_d1;
    logic [23:0] h_prev_ram;

    always_ff @(posedge clk) begin
        h_prev_ram <= h_state[mg_addr];
        if (mg_vld_d1) begin
            logic [23:0] h_prev_eff;
            logic [40:0] term1, term2, h_next_full;
            h_prev_eff  = mg_is_t0_d1 ? 24'd0 : h_prev_ram;
            term1       = (17'd65536 - z_d1) * h_prev_eff;
            term2       = z_d1 * v_d1;
            h_next_full = (term1 + term2 + 41'd32768) >> 16;
            h_state[mg_addr_d1] <= h_next_full[23:0];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mg_vld_d1    <= 1'b0;
            mg_is_t0_d1  <= 1'b0;
            mg_ch_d1     <= '0;
            mg_addr_d1   <= '0;
            z_d1         <= '0;
            v_d1         <= '0;
            hr_out_valid <= 1'b0;
            hr_out_idx   <= '0;
            hr_out_data  <= '0;
        end else begin
            mg_vld_d1   <= mingru_valid;
            mg_is_t0_d1 <= (byte_t == 13'd0);
            mg_ch_d1    <= mingru_ch;
            mg_addr_d1  <= mg_addr;
            z_d1        <= eval_sig_uq16(rk_q8);
            v_d1        <= eval_sp_uq16(rv_q8);

            hr_out_valid <= mg_vld_d1;
            hr_out_idx   <= mg_ch_d1;
            if (mg_vld_d1) begin
                logic [23:0] hp, h_q8;
                logic [40:0] t1, t2, hn;
                hp   = mg_is_t0_d1 ? 24'd0 : h_prev_ram;
                t1   = (17'd65536 - z_d1) * hp;
                t2   = z_d1 * v_d1;
                hn   = (t1 + t2 + 41'd32768) >> 16;
                h_q8 = (hn[23:0] + 24'd128) >> 8; // UQ8.16 -> Q8.8
                hr_out_data <= (h_q8 > 24'd32767) ? 16'sd32767 : h_q8[15:0];
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. Causal Depthwise Conv1D (k=4, 8, 16) Shift Buffer + SiLU FSM
    //    (1-cycle synchronous BRAM read pipeline for conv_ring & conv_w -> RAMB36E1!)
    // -------------------------------------------------------------------------
    // Ring buffer: 16 slots per channel x 288 channels x 2 layers x N_STREAMS
    (* ram_style = "block" *)
    logic signed [7:0] conv_ring [0:N_STREAMS*N_LAYERS*D_MODEL*16-1];

    logic        cv_busy;
    logic [8:0]  cv_ch;
    logic [4:0]  cv_tap;
    logic [4:0]  cv_ksz;
    logic signed [19:0] cv_acc;
    logic [3:0]  ring_wr_ptr [0:N_STREAMS-1][0:N_LAYERS-1];

    // Stage-1 pipeline registers aligned with synchronous BRAM reads
    logic               cv_vld_d1;
    logic [8:0]         cv_ch_d1;
    logic [4:0]         cv_tap_d1, cv_ksz_d1, delay_d1;
    logic signed [7:0]  x_q4_d1, ring_rdata, w_rdata;

    assign xn_rd_addr = cv_ch;

    // Weight address matching export_zybo_v3_mem.py packed order (c4: 0..383, c8: 384..1151, c16: 1152..2687)
    logic [13:0] w_addr_comb;
    logic [4:0]  delay_comb;
    logic [14:0] wr_raddr_comb, rd_raddr_comb;
    logic signed [7:0] x_q4_comb;

    always_comb begin
        logic [12:0]        l_off;
        logic signed [15:0] x_q4_full;
        if (cv_ch < C_GRP) begin
            cv_ksz = 5'd4;
            l_off  = {2'd0, cv_ch, 2'd0} + {8'd0, cv_tap};
        end else if (cv_ch < 2*C_GRP) begin
            cv_ksz = 5'd8;
            l_off  = 13'd384 + ({1'd0, (cv_ch - 9'd96), 3'd0}) + {8'd0, cv_tap};
        end else begin
            cv_ksz = 5'd16;
            l_off  = 13'd1152 + ({(cv_ch - 9'd192), 4'd0}) + {8'd0, cv_tap};
        end
        w_addr_comb   = (layer_id ? 14'd2688 : 14'd0) + {1'b0, l_off};
        x_q4_full     = (xn_rd_data + 16'sd4) >>> 3;
        x_q4_comb     = (x_q4_full > 16'sd127) ? 8'sd127 : ((x_q4_full < -16'sd128) ? -8'sd128 : x_q4_full[7:0]);
        delay_comb    = (cv_ksz - 5'd1) - cv_tap;
        wr_raddr_comb = (stream_id[0] * N_LAYERS + layer_id) * (D_MODEL * 16)
                      + cv_ch * 16 + ring_wr_ptr[stream_id][layer_id];
        rd_raddr_comb = (stream_id[0] * N_LAYERS + layer_id) * (D_MODEL * 16)
                      + cv_ch * 16 + ((ring_wr_ptr[stream_id][layer_id] - delay_comb[3:0]) & 4'hF);
    end

    // Synchronous 1R1W BRAM accesses (clean RAMB36E1 / RAMB18E1 inference!)
    always_ff @(posedge clk) begin
        if (cv_busy && (cv_tap == 5'd0)) conv_ring[wr_raddr_comb] <= x_q4_comb;
        ring_rdata <= conv_ring[rd_raddr_comb];
        w_rdata    <= conv_w[w_addr_comb];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cv_busy      <= 1'b0;
            cv_ch        <= '0;
            cv_tap       <= '0;
            cv_acc       <= '0;
            cv_vld_d1    <= 1'b0;
            cv_ch_d1     <= '0;
            cv_tap_d1    <= '0;
            cv_ksz_d1    <= '0;
            delay_d1     <= '0;
            x_q4_d1      <= '0;
            hc_out_valid <= 1'b0;
            hc_out_idx   <= '0;
            hc_out_data  <= '0;
            conv_done    <= 1'b0;
            for (int s = 0; s < N_STREAMS; s++)
                for (int l = 0; l < N_LAYERS; l++)
                    ring_wr_ptr[s][l] <= '0;
        end else begin
            hc_out_valid <= 1'b0;
            conv_done    <= 1'b0;
            cv_vld_d1    <= 1'b0;

            if (blk_reset) begin
                ring_wr_ptr[stream_id][0] <= '0;
                ring_wr_ptr[stream_id][1] <= '0;
            end else begin
                // Stage 0: Issue BRAM reads & advance (ch, tap)
                if (conv_start && !cv_busy) begin
                    cv_busy <= 1'b1;
                    cv_ch   <= '0;
                    cv_tap  <= '0;
                end else if (cv_busy) begin
                    cv_vld_d1 <= 1'b1;
                    cv_ch_d1  <= cv_ch;
                    cv_tap_d1 <= cv_tap;
                    cv_ksz_d1 <= cv_ksz;
                    delay_d1  <= delay_comb;
                    x_q4_d1   <= x_q4_comb;
                    if (cv_tap == cv_ksz - 5'd1) begin
                        cv_tap <= '0;
                        if (cv_ch == D_MODEL - 1) cv_busy <= 1'b0;
                        else                      cv_ch   <= cv_ch + 9'd1;
                    end else begin
                        cv_tap <= cv_tap + 5'd1;
                    end
                end

                // Stage 1: Accumulate MAC + SiLU PWL LUT
                if (cv_vld_d1) begin
                    logic signed [7:0]  tap_val;
                    logic signed [19:0] prod_t, next_acc;
                    if (delay_d1 == 5'd0)               tap_val = x_q4_d1;
                    else if ({8'd0, delay_d1} > byte_t) tap_val = 8'sd0;
                    else                                tap_val = ring_rdata;

                    prod_t   = $signed(tap_val) * $signed(w_rdata);
                    next_acc = (cv_tap_d1 == 5'd0) ? prod_t : (cv_acc + prod_t);

                    if (cv_tap_d1 == cv_ksz_d1 - 5'd1) begin
                        logic signed [19:0] y_q8;
                        logic signed [15:0] y_sat;
                        y_q8  = ((next_acc + 20'sd2) >>> 2) + $signed({{4{conv_b[layer_id*D_MODEL + cv_ch_d1][15]}}, conv_b[layer_id*D_MODEL + cv_ch_d1]});
                        y_sat = (y_q8 > 20'sd32767) ? 16'sd32767 : ((y_q8 < -20'sd32768) ? -16'sd32768 : y_q8[15:0]);
                        hc_out_valid <= 1'b1;
                        hc_out_idx   <= cv_ch_d1;
                        hc_out_data  <= eval_silu_q8(y_sat);
                        cv_acc       <= '0;
                        if (cv_ch_d1 == D_MODEL - 1) begin
                            conv_done <= 1'b1;
                            ring_wr_ptr[stream_id][layer_id] <= ring_wr_ptr[stream_id][layer_id] + 4'd1;
                        end
                    end else begin
                        cv_acc <= next_acc;
                    end
                end
            end
        end
    end
endmodule
