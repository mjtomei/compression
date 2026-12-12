`timescale 1ns/1ps
// Monograph D2 Closure: REAL End-to-End Neural Encode -> Decode Round-Trip Proof on #1 U0
// Links 100% REAL post-route 7nm ASAP7 SLVT/custom silicon netlists (98,607 real cells, ZERO black boxes!):
//   - u0_gpu_w1_0              (11,770 cells, real GPU-weight-baked U0_K2_1L_gpu_sp65.npz['w1'])
//   - blk_exactnorm_96_p6_u60  (24,702 cells, BUG-03-clean 96-dim ExactNorm)
//   - u0_gpu_head_0            ( 7,363 cells, real GPU-weight-baked head[0:52])
//   - u0_gpu_head_1            ( 7,500 cells, real GPU-weight-baked head[52:104])
//   - 4x blk_nibble_softmax_p10_u60 (34,564 cells, 64ths integer softmax + prefix-sum CDF)
//   - 4x blk_tans4b_p7_u60     (12,708 cells, 12-bit bijective rANS range encoder/decoder)
//   - sram_copy_24kb_8t        (%53 B11 8T SRAM, storing 2-way LRU TinyCopy (2,4)-gram tables)
//   - rom_lean_4p75kb          (%53 Via-ROM, storing calibrated 4.75KB nb_emb + hi_to_lo_lut0/1)
module tb_u0_d2_roundtrip;
    `ifndef N_PAGES
      `define N_PAGES 6
    `endif
    localparam integer NUM_PAGES = `N_PAGES;

    // 250 MHz nominal clock (4.0 ns period, 0.50V TT signoff-safe) + glitch-free negedge-latched ICGs
    reg clk = 1'b0;
    always #2.0 clk = ~clk;

    reg en_nn = 1'b1, en_sm = 1'b1, en_tans = 1'b1;
    reg en_nn_lat = 1'b1, en_sm_lat = 1'b1, en_tans_lat = 1'b1;
    always @(negedge clk) begin
        en_nn_lat   <= en_nn;
        en_sm_lat   <= en_sm;
        en_tans_lat <= en_tans;
    end
    wire clk_nn   = clk & en_nn_lat;
    wire clk_sm   = clk & en_sm_lat;
    wire clk_tans = clk & en_tans_lat;

    // =========================================================================
    // 1. REAL POST-ROUTE SILICON MACRO INSTANTIATIONS (ZERO BLACK BOXES!)
    // =========================================================================
    // 1a. Real %53 B11 8T Copy SRAM (2048 x 64b)
    reg         cp_ce = 1'b0, cp_we = 1'b0;
    reg  [10:0] cp_addr = 11'd0;
    reg  [63:0] cp_wdata = 64'd0;
    wire [63:0] cp_rdata;
    sram_copy_24kb_8t u_copy_sram (
        .clk(clk), .ce(cp_ce), .we(cp_we), .addr(cp_addr), .wdata(cp_wdata), .rdata(cp_rdata)
    );

    // 1b. Real %53 Lean 4.75KB Via-ROM (1024 x 48b)
    reg         rm_ce = 1'b0;
    reg  [9:0]  rm_addr = 10'd0;
    wire [47:0] rm_rdata;
    rom_lean_4p75kb u_lean_rom (
        .clk(clk), .ce(rm_ce), .addr(rm_addr), .rdata(rm_rdata)
    );

    // 1c. Real Post-Route GPU-Weight-Baked u0_gpu_w1_0 (96x48, 4-stage pipeline)
    reg  [191:0] w1_x_in = 192'd0;
    wire [383:0] w1_y_out;
    u0_gpu_w1_0 u_w1 (
        .clk(clk_nn), .x_in(w1_x_in), .y_out(w1_y_out)
    );

    // 0-gate wire shift (w1_y >> 1 per 4-bit lane) converts unsigned relu2 {0..12} -> {0..6}
    // so blk_exactnorm_96_p6_u60 signed 4-bit input never sign-wraps on relu2={9,12}!
    wire [383:0] en_x_in;
    genvar gi;
    generate
        for (gi = 0; gi < 96; gi = gi + 1) begin : gen_sh1
            assign en_x_in[gi*4 +: 4] = {1'b0, w1_y_out[gi*4+3 : gi*4+1]};
        end
    endgenerate

    // 1d. Real Post-Route BUG-03-Clean blk_exactnorm_96_p6_u60 (6-stage pipeline)
    wire [383:0] en_y_out;
    blk_exactnorm_96_p6_u60 u_exactnorm (
        .clk(clk_nn), .x_in(en_x_in), .y_out(en_y_out)
    );

    // Pack 96 x positive 3-bit unsigned [0..7] into u0_gpu_head_{0,1} (288 bits)
    wire [287:0] head_x_in;
    generate
        for (gi = 0; gi < 96; gi = gi + 1) begin : gen_u3
            assign head_x_in[gi*3 +: 3] = en_y_out[gi*4+3] ? 3'd0 : en_y_out[gi*4 +: 3];
        end
    endgenerate

    // 1e. Real Post-Route GPU-Weight-Baked u0_gpu_head_0 & u0_gpu_head_1 (52x96 each, 4-stage pipeline)
    wire [311:0] h0_y_out, h1_y_out;
    u0_gpu_head_0 u_head0 (.clk(clk_nn), .x_in(head_x_in), .y_out(h0_y_out));
    u0_gpu_head_1 u_head1 (.clk(clk_nn), .x_in(head_x_in), .y_out(h1_y_out));

    // 1f. Real Post-Route 4x blk_nibble_softmax_p10_u60 (10-stage pipeline, 64ths freq + CDF)
    reg  [95:0] sm_lg0 = 96'd0, sm_lg1 = 96'd0, sm_lg2 = 96'd0, sm_lg3 = 96'd0;
    wire [95:0] sm_f0, sm_c0, sm_f1, sm_c1, sm_f2, sm_c2, sm_f3, sm_c3;
    blk_nibble_softmax_p10_u60 u_sm0 (.clk(clk_sm), .logits_in(sm_lg0), .freq_out(sm_f0), .cdf_out(sm_c0));
    blk_nibble_softmax_p10_u60 u_sm1 (.clk(clk_sm), .logits_in(sm_lg1), .freq_out(sm_f1), .cdf_out(sm_c1));
    blk_nibble_softmax_p10_u60 u_sm2 (.clk(clk_sm), .logits_in(sm_lg2), .freq_out(sm_f2), .cdf_out(sm_c2));
    blk_nibble_softmax_p10_u60 u_sm3 (.clk(clk_sm), .logits_in(sm_lg3), .freq_out(sm_f3), .cdf_out(sm_c3));

    // 1g. Real Post-Route 4x blk_tans4b_p7_u60 (7-stage pipeline, 12-bit bijective rANS)
    reg         tans_rst_n = 1'b0, tans_mode_dec = 1'b0;
    reg  [3:0]  tans_sid_hi = 4'd15, tans_sid_lo = 4'd15;
    reg  [3:0]  tans_sym0 = 4'd0, tans_sym1 = 4'd0, tans_sym2 = 4'd0, tans_sym3 = 4'd0;
    reg  [5:0]  tans_ib0  = 6'd0, tans_ib1  = 6'd0, tans_ib2  = 6'd0, tans_ib3  = 6'd0;
    reg  [95:0] tans_f0   = 96'd0, tans_c0  = 96'd0;
    reg  [95:0] tans_f1   = 96'd0, tans_c1  = 96'd0;
    reg  [95:0] tans_f2   = 96'd0, tans_c2  = 96'd0;
    reg  [95:0] tans_f3   = 96'd0, tans_c3  = 96'd0;

    wire [3:0]  tans_so0, tans_so1, tans_so2, tans_so3;
    wire [5:0]  tans_ob0, tans_ob1, tans_ob2, tans_ob3;
    wire        tans_ov0, tans_ov1, tans_ov2, tans_ov3;
    wire        tans_ni0, tans_ni1, tans_ni2, tans_ni3;
    wire [11:0] tans_st0, tans_st1, tans_st2, tans_st3;

    blk_tans4b_p7_u60 u_tans0 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_hi),
        .sym_in(tans_sym0), .in_bits(tans_ib0), .freq_in(tans_f0), .cdf_in(tans_c0),
        .sym_out(tans_so0), .out_bits(tans_ob0), .out_valid(tans_ov0), .need_in(tans_ni0), .state_out(tans_st0)
    );
    blk_tans4b_p7_u60 u_tans1 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_lo),
        .sym_in(tans_sym1), .in_bits(tans_ib1), .freq_in(tans_f1), .cdf_in(tans_c1),
        .sym_out(tans_so1), .out_bits(tans_ob1), .out_valid(tans_ov1), .need_in(tans_ni1), .state_out(tans_st1)
    );
    blk_tans4b_p7_u60 u_tans2 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_hi),
        .sym_in(tans_sym2), .in_bits(tans_ib2), .freq_in(tans_f2), .cdf_in(tans_c2),
        .sym_out(tans_so2), .out_bits(tans_ob2), .out_valid(tans_ov2), .need_in(tans_ni2), .state_out(tans_st2)
    );
    blk_tans4b_p7_u60 u_tans3 (
        .clk(clk_tans), .rst_n(tans_rst_n), .mode_dec(tans_mode_dec), .stream_id(tans_sid_lo),
        .sym_in(tans_sym3), .in_bits(tans_ib3), .freq_in(tans_f3), .cdf_in(tans_c3),
        .sym_out(tans_so3), .out_bits(tans_ob3), .out_valid(tans_ov3), .need_in(tans_ni3), .state_out(tans_st3)
    );

    // =========================================================================
    // 2. TESTBENCH BUFFERS & HELPER FUNCTIONS (ZERO ORACLE PEEKING IN DECODE!)
    // =========================================================================
    reg [7:0]  all_pages [0:6*512-1];
    reg [7:0]  orig_page [0:511];
    reg [7:0]  dec_page  [0:511];

    // Encoder Pass-1 probability buffer (256 steps x 4 nibbles)
    reg [95:0] buf_f0 [0:255], buf_c0 [0:255];
    reg [95:0] buf_f1 [0:255], buf_c1 [0:255];
    reg [95:0] buf_f2 [0:255], buf_c2 [0:255];
    reg [95:0] buf_f3 [0:255], buf_c3 [0:255];

    // Compressed 4-stream LIFO 6-bit bitstream buffers + 4x12b final states
    reg [5:0]  bs0 [0:511], bs1 [0:511], bs2 [0:511], bs3 [0:511];
    integer    sp0, sp1, sp2, sp3;
    reg [11:0] fin_st0, fin_st1, fin_st2, fin_st3;
    reg [11:0] dec_end_st0, dec_end_st1, dec_end_st2, dec_end_st3;

    // Step working registers
    reg [7:0]  lc0_b [0:15], lc1_b [0:15];
    reg        lc0_v [0:15], lc1_v [0:15];
    reg [7:0]  cp0_b [0:3],  cp1_b [0:3];
    reg        cp0_h [0:3],  cp1_h [0:3];
    reg [311:0] cur_h0, cur_h1;

    integer xprop_errs = 0;
    integer total_bit_mism = 0;
    integer total_cycles = 0;

    function [31:0] mix32(input [31:0] h, input [31:0] x);
        begin
            mix32 = h ^ (x + 32'h9e3779b9 + (h << 6) + (h >> 2));
        end
    endfunction

    task automatic step_clk_dom(input integer n, input e_nn, input e_sm, input e_ta);
        integer k;
        begin
            en_nn = e_nn; en_sm = e_sm; en_tans = e_ta;
            for (k = 0; k < n; k = k + 1) begin
                @(posedge clk); #0.2;
                total_cycles = total_cycles + 1;
            end
            en_nn = 1'b0; en_sm = 1'b0; en_tans = 1'b0;
        end
    endtask

    task automatic step_clk(input integer n);
        begin
            step_clk_dom(n, 1'b0, 1'b0, 1'b0);
        end
    endtask

    // Clear all 256 active sets in REAL sram_copy_24kb_8t via its real write port
    task automatic clear_copy_sram;
        integer a;
        begin
            for (a = 0; a < 256; a = a + 1) begin
                cp_ce = 1'b1; cp_we = 1'b1; cp_addr = a[10:0]; cp_wdata = 64'd0;
                step_clk(1);
            end
            cp_ce = 1'b0; cp_we = 1'b0; cp_addr = 11'd0; cp_wdata = 64'd0;
        end
    endtask

    // Reset all 4 REAL blk_tans4b_p7_u60 macros cleanly (explicit 1'bx -> 12'd64)
    task automatic reset_tans;
        begin
            tans_rst_n = 1'b0; tans_mode_dec = 1'b0; tans_sid_hi = 4'd15; tans_sid_lo = 4'd15;
            tans_sym0 = 0; tans_sym1 = 0; tans_sym2 = 0; tans_sym3 = 0;
            tans_ib0  = 0; tans_ib1  = 0; tans_ib2  = 0; tans_ib3  = 0;
            tans_f0 = 96'd0; tans_c0 = 96'd0;
            tans_f1 = 96'd0; tans_c1 = 96'd0;
            tans_f2 = 96'd0; tans_c2 = 96'd0;
            tans_f3 = 96'd0; tans_c3 = 96'd0;
            step_clk_dom(10, 1'b0, 1'b0, 1'b1);
            tans_rst_n = 1'b1;
            step_clk_dom(8, 1'b0, 1'b0, 1'b1);
        end
    endtask

    // Build special 1-cycle state-load freq/cdf: sym0 has cdf=0 & freq=st[11:6], sym1..15 have cdf=1
    function [95:0] make_load_cdf;
        integer k;
        reg [95:0] tmp;
        begin
            tmp = 96'd0;
            for (k = 1; k < 16; k = k + 1) tmp[k*6 +: 6] = 6'd1;
            make_load_cdf = tmp;
        end
    endfunction

    function [95:0] make_load_freq(input [11:0] target_st);
        reg [95:0] tmp;
        begin
            tmp = 96'd0;
            tmp[5:0] = target_st[11:6];
            make_load_freq = tmp;
        end
    endfunction

    // Load 4x12-bit final encode states into REAL blk_tans4b_p7_u60 via REAL pins (ZERO force!)
    task automatic load_tans_decode_states(
        input [11:0] s0, input [11:0] s1, input [11:0] s2, input [11:0] s3
    );
        begin
            tans_mode_dec = 1'b1; tans_sid_hi = 4'd0; tans_sid_lo = 4'd0;
            tans_f0 = make_load_freq(s0); tans_c0 = make_load_cdf(); tans_ib0 = s0[5:0];
            tans_f1 = make_load_freq(s1); tans_c1 = make_load_cdf(); tans_ib1 = s1[5:0];
            tans_f2 = make_load_freq(s2); tans_c2 = make_load_cdf(); tans_ib2 = s2[5:0];
            tans_f3 = make_load_freq(s3); tans_c3 = make_load_cdf(); tans_ib3 = s3[5:0];
            step_clk_dom(1, 1'b0, 1'b0, 1'b1);
            tans_sid_hi = 4'd15; tans_sid_lo = 4'd15;
            step_clk_dom(6, 1'b0, 1'b0, 1'b1);
            if (tans_st0 !== s0 || tans_st1 !== s1 || tans_st2 !== s2 || tans_st3 !== s3) begin
                $display("FATAL STATE LOAD MISMATCH: got (%0d,%0d,%0d,%0d) exp (%0d,%0d,%0d,%0d)",
                    tans_st0, tans_st1, tans_st2, tans_st3, s0, s1, s2, s3);
                $fatal(1);
            end
        end
    endtask

    // Read a causal byte from either orig_page (use_dec=0) or dec_page (use_dec=1)
    function [8:0] get_causal_byte(input integer idx, input use_dec);
        begin
            if (idx < 0) get_causal_byte = 9'd256;
            else get_causal_byte = use_dec ? {1'b0, dec_page[idx]} : {1'b0, orig_page[idx]};
        end
    endfunction

    // Update + query REAL sram_copy_24kb_8t for step t (pos = 2*t), strictly causal (< pos)!
    task automatic run_copy_sram_step(input integer t, input use_dec);
        integer pos, hi, ng, p, k, w;
        reg [31:0] seed, h1, h2;
        reg [8:0]  bv;
        reg [6:0]  set_idx;
        reg [7:0]  tag, c0, c1, ev_t, eb0, eb1;
        reg [63:0] rd_word;
        reg [24:0] w0_old, w0_new, ent;
        begin
            pos = 2 * t;
            for (hi = 0; hi < 2; hi = hi + 1) begin
                ng = (hi == 0) ? 2 : 4;
                seed = 32'h243f6a88 ^ (hi * 32'h85ebca6b);
                // Insert completed causal pairs p = pos-3, pos-2
                for (p = pos - 3; p <= pos - 2; p = p + 1) begin
                    if (p >= ng && p + 1 < pos) begin
                        h1 = seed; h2 = seed ^ 32'h9e3779b9;
                        for (k = 0; k < ng; k = k + 1) begin
                            bv = get_causal_byte(p - 1 - k, use_dec);
                            h1 = mix32(h1, {24'd0, bv[7:0]});
                            h2 = mix32(h2, {24'd0, bv[7:0]} ^ (k * 37 + 13));
                        end
                        set_idx = h1[6:0];
                        tag = h2[15:8];
                        bv = get_causal_byte(p, use_dec);     c0 = bv[7:0];
                        bv = get_causal_byte(p + 1, use_dec); c1 = bv[7:0];

                        // Read existing 64b set from REAL sram_copy_24kb_8t
                        cp_ce = 1'b1; cp_we = 1'b0; cp_addr = {3'd0, hi[0], set_idx};
                        step_clk(1);
                        rd_word = cp_rdata;
                        w0_old = rd_word[24:0];
                        w0_new = {1'b1, tag, c0, c1};
                        if (!(w0_old[24] && w0_old[23:16] == tag && w0_old[15:8] == c0 && w0_old[7:0] == c1)) begin
                            cp_ce = 1'b1; cp_we = 1'b1; cp_addr = {3'd0, hi[0], set_idx};
                            cp_wdata = {7'd0, w0_old, 7'd0, w0_new};
                            step_clk(1);
                        end
                        cp_ce = 1'b0; cp_we = 1'b0;
                    end
                end
                // Query n-gram ending at pos-1
                if (pos >= ng) begin
                    h1 = seed; h2 = seed ^ 32'h9e3779b9;
                    for (k = 0; k < ng; k = k + 1) begin
                        bv = get_causal_byte(pos - 1 - k, use_dec);
                        h1 = mix32(h1, {24'd0, bv[7:0]});
                        h2 = mix32(h2, {24'd0, bv[7:0]} ^ (k * 37 + 13));
                    end
                    set_idx = h1[6:0];
                    tag = h2[15:8];
                    cp_ce = 1'b1; cp_we = 1'b0; cp_addr = {3'd0, hi[0], set_idx};
                    step_clk(1);
                    rd_word = cp_rdata;
                    cp_ce = 1'b0;
                    for (w = 0; w < 2; w = w + 1) begin
                        ent = (w == 0) ? rd_word[24:0] : rd_word[56:32];
                        if (ent[24] && ent[23:16] == tag) begin
                            cp0_b[hi*2 + w] = ent[15:8]; cp0_h[hi*2 + w] = 1'b1;
                            cp1_b[hi*2 + w] = ent[7:0];  cp1_h[hi*2 + w] = 1'b1;
                        end else begin
                            cp0_b[hi*2 + w] = 8'd0; cp0_h[hi*2 + w] = 1'b0;
                            cp1_b[hi*2 + w] = 8'd0; cp1_h[hi*2 + w] = 1'b0;
                        end
                    end
                end else begin
                    cp0_b[hi*2 + 0] = 8'd0; cp0_h[hi*2 + 0] = 1'b0;
                    cp0_b[hi*2 + 1] = 8'd0; cp0_h[hi*2 + 1] = 1'b0;
                    cp1_b[hi*2 + 0] = 8'd0; cp1_h[hi*2 + 0] = 1'b0;
                    cp1_b[hi*2 + 1] = 8'd0; cp1_h[hi*2 + 1] = 1'b0;
                end
            end
        end
    endtask

    // Gather 16 local/stride predictors (strictly causal < 2*t)
    task automatic compute_local_preds(input integer t, input use_dec);
        integer pos, j, off0, off1, st;
        reg [8:0] b1, b2;
        integer offs0 [0:9];
        integer offs1 [0:9];
        integer sts0  [0:3];
        integer sts1  [0:3];
        begin
            offs0[0]=1; offs0[1]=2; offs0[2]=3; offs0[3]=4; offs0[4]=6;
            offs0[5]=8; offs0[6]=12; offs0[7]=16; offs0[8]=24; offs0[9]=32;
            offs1[0]=1; offs1[1]=2; offs1[2]=3; offs1[3]=4; offs1[4]=6;
            offs1[5]=8; offs1[6]=12; offs1[7]=16; offs1[8]=24; offs1[9]=32; // d-1 for LOCAL_OFFS_1!
            sts0[0]=1; sts0[1]=2; sts0[2]=4; sts0[3]=8;
            sts1[0]=2; sts1[1]=4; sts1[2]=8; sts1[3]=16;

            pos = 2 * t;
            for (j = 0; j < 10; j = j + 1) begin
                b1 = get_causal_byte(pos - offs0[j], use_dec);
                lc0_b[j] = (b1 < 9'd256) ? b1[7:0] : 8'd0;
                lc0_v[j] = (b1 < 9'd256);
                b2 = get_causal_byte(pos - offs1[j], use_dec);
                lc1_b[j] = (b2 < 9'd256) ? b2[7:0] : 8'd0;
                lc1_v[j] = (b2 < 9'd256);
            end
            lc0_b[10] = 8'h00; lc0_v[10] = 1'b1;
            lc0_b[11] = 8'hFF; lc0_v[11] = 1'b1;
            lc1_b[10] = 8'h00; lc1_v[10] = 1'b1;
            lc1_b[11] = 8'hFF; lc1_v[11] = 1'b1;
            for (j = 0; j < 4; j = j + 1) begin
                st = sts0[j];
                b1 = get_causal_byte(pos - st, use_dec);
                b2 = get_causal_byte(pos - 2*st, use_dec);
                lc0_b[12 + j] = (b1 < 9'd256 && b2 < 9'd256) ? ((2*b1[7:0] - b2[7:0]) & 8'hFF) : 8'd0;
                lc0_v[12 + j] = (b1 < 9'd256 && b2 < 9'd256);

                st = sts1[j];
                b1 = get_causal_byte(pos - (st - 1), use_dec);
                b2 = get_causal_byte(pos - (2*st - 1), use_dec);
                lc1_b[12 + j] = (b1 < 9'd256 && b2 < 9'd256) ? ((2*b1[7:0] - b2[7:0]) & 8'hFF) : 8'd0;
                lc1_v[12 + j] = (b1 < 9'd256 && b2 < 9'd256);
            end
        end
    endtask

    // Run REAL ROM + u0_gpu_w1_0 -> blk_exactnorm -> u0_gpu_head_{0,1} + TinyCopy SRAM for step t
    task automatic eval_hw_neural_step(input integer t, input use_dec);
        integer ti, pos;
        integer taps [0:7];
        reg [8:0] bv;
        reg [191:0] x_pack;
        begin
            taps[0]=1; taps[1]=2; taps[2]=3; taps[3]=4; taps[4]=6; taps[5]=8; taps[6]=12; taps[7]=16;
            pos = 2 * t;
            x_pack = 192'd0;
            // Read 8 causal tap embeddings from REAL rom_lean_4p75kb (addr 0..256, 24b = 6 x 4b signed)
            for (ti = 0; ti < 8; ti = ti + 1) begin
                bv = get_causal_byte(pos - taps[ti], use_dec);
                rm_ce = 1'b1; rm_addr = {1'b0, bv};
                step_clk(1);
                x_pack[ti*24 +: 24] = rm_rdata[23:0];
            end
            rm_ce = 1'b0;

            // Feed packed 192b into REAL post-route u0_gpu_w1_0 -> blk_exactnorm -> u0_gpu_head_{0,1} (4+6+4 = 14 cyc)
            w1_x_in = x_pack;
            step_clk_dom(14, 1'b1, 1'b0, 1'b0);
            if (^h0_y_out === 1'bx || ^h1_y_out === 1'bx) begin
                xprop_errs = xprop_errs + 1;
            end
            cur_h0 = h0_y_out;
            cur_h1 = h1_y_out;

            // Update & query REAL sram_copy_24kb_8t + local predictors
            run_copy_sram_step(t, use_dec);
            compute_local_preds(t, use_dec);
        end
    endtask

    // Combine 52x6b head outputs + local/copy gates into 16x6b signed hi-nibble logits
    function [95:0] build_hi_logits(input [311:0] h_vec, input is_b1);
        integer k, j;
        integer acc [0:15];
        integer g, nib, cl;
        reg [95:0] out_lg;
        reg signed [5:0] hval, gval;
        begin
            for (k = 0; k < 16; k = k + 1) begin
                hval = h_vec[k*6 +: 6];
                acc[k] = hval;
            end
            for (j = 0; j < 16; j = j + 1) begin
                gval = h_vec[(32 + j)*6 +: 6];
                g = gval;
                if (g > 0) begin
                    if (!is_b1 && lc0_v[j]) begin nib = lc0_b[j][7:4]; acc[nib] = acc[nib] + g; end
                    if ( is_b1 && lc1_v[j]) begin nib = lc1_b[j][7:4]; acc[nib] = acc[nib] + g; end
                end
            end
            for (j = 0; j < 4; j = j + 1) begin
                gval = h_vec[(48 + j)*6 +: 6];
                g = gval;
                if (g > 0) begin
                    if (!is_b1 && cp0_h[j]) begin nib = cp0_b[j][7:4]; acc[nib] = acc[nib] + g; end
                    if ( is_b1 && cp1_h[j]) begin nib = cp1_b[j][7:4]; acc[nib] = acc[nib] + g; end
                end
            end
            for (k = 0; k < 16; k = k + 1) begin
                cl = (acc[k] > 31) ? 31 : ((acc[k] < -32) ? -32 : acc[k]);
                out_lg[k*6 +: 6] = cl[5:0];
            end
            build_hi_logits = out_lg;
        end
    endfunction

    // Combine 52x6b head outputs + REAL rom_lean_4p75kb hi_to_lo_lut (48b = 16x3b signed * 2) + matched local/copy gates
    function [95:0] build_lo_logits(input [311:0] h_vec, input [47:0] lut_word, input [3:0] y_hi, input is_b1);
        integer k, j;
        integer acc [0:15];
        integer g, nib, cl;
        reg [95:0] out_lg;
        reg signed [5:0] hval, gval;
        reg signed [2:0] lval;
        begin
            for (k = 0; k < 16; k = k + 1) begin
                hval = h_vec[(16 + k)*6 +: 6];
                lval = lut_word[k*3 +: 3];
                acc[k] = hval + (lval * 2);
            end
            for (j = 0; j < 16; j = j + 1) begin
                gval = h_vec[(32 + j)*6 +: 6];
                g = gval;
                if (g > 0) begin
                    if (!is_b1 && lc0_v[j] && lc0_b[j][7:4] == y_hi) begin nib = lc0_b[j][3:0]; acc[nib] = acc[nib] + g; end
                    if ( is_b1 && lc1_v[j] && lc1_b[j][7:4] == y_hi) begin nib = lc1_b[j][3:0]; acc[nib] = acc[nib] + g; end
                end
            end
            for (j = 0; j < 4; j = j + 1) begin
                gval = h_vec[(48 + j)*6 +: 6];
                g = gval;
                if (g > 0) begin
                    if (!is_b1 && cp0_h[j] && cp0_b[j][7:4] == y_hi) begin nib = cp0_b[j][3:0]; acc[nib] = acc[nib] + g; end
                    if ( is_b1 && cp1_h[j] && cp1_b[j][7:4] == y_hi) begin nib = cp1_b[j][3:0]; acc[nib] = acc[nib] + g; end
                end
            end
            for (k = 0; k < 16; k = k + 1) begin
                cl = (acc[k] > 31) ? 31 : ((acc[k] < -32) ? -32 : acc[k]);
                out_lg[k*6 +: 6] = cl[5:0];
            end
            build_lo_logits = out_lg;
        end
    endfunction

    // =========================================================================
    // 3. MAIN REAL HARDWARE ENCODE -> DECODE ROUND-TRIP LOOP
    // =========================================================================
    integer p, p_start, p_end, p_arg, i, t, bit_mism, k;
    reg [3:0] prev_hi, y0h, y0l, y1h, y1l, dy0h, dy0l, dy1h, dy1l;
    reg [47:0] lut0_w, lut1_w;
    reg [8:0] prev_b;
    integer total_6b_words, total_bits_no_hdr, coded_bytes_raw;
    integer t0_x_ok;

    initial begin
        if ($value$plusargs("PAGE=%d", p_arg)) begin
            p_start = p_arg; p_end = p_arg + 1;
        end else begin
            p_start = 0; p_end = NUM_PAGES;
        end

        // Verify explicit t=0 1'bx boot of real ASAP7 SLVT/custom FFs
        #0.1;
        t0_x_ok = (^w1_y_out === 1'bx && ^en_y_out === 1'bx && ^h0_y_out === 1'bx && ^tans_st0 === 1'bx);
        $display("T0_EXPLICIT_X_BOOT=%0d", t0_x_ok);

        // Program real rom_lean_4p75kb Via-ROM with calibrated 4.75KB tables & load 6 real 512B test pages
        $readmemh("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip/rom_lean_u0_d2.hex", u_lean_rom.rom);
        $readmemh("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip/pages_512b.hex", all_pages);

        // Flush neural + softmax pipelines with zeros so no t=0 X remains
        w1_x_in = 192'd0;
        sm_lg0 = 96'd0; sm_lg1 = 96'd0; sm_lg2 = 96'd0; sm_lg3 = 96'd0;
        reset_tans();
        step_clk_dom(20, 1'b1, 1'b1, 1'b1);

        for (p = p_start; p < p_end; p = p + 1) begin
            for (i = 0; i < 512; i = i + 1) begin
                orig_page[i] = all_pages[p*512 + i];
                dec_page[i]  = 8'h00;
            end

            // -----------------------------------------------------------------
            // HARDWARE ENCODE PASS 1: Causal neural + 4x blk_nibble_softmax_p10
            // -----------------------------------------------------------------
            clear_copy_sram();
            for (t = 0; t < 256; t = t + 1) begin
                eval_hw_neural_step(t, 1'b0);
                prev_b  = get_causal_byte(2*t - 1, 1'b0);
                prev_hi = (prev_b < 9'd256) ? prev_b[7:4] : 4'd0;
                y0h = orig_page[2*t][7:4];
                y1h = orig_page[2*t + 1][7:4];

                // Read hi_to_lo_lut0 & lut1 from REAL rom_lean_4p75kb (addr 512..767 & 768..1023)
                rm_ce = 1'b1; rm_addr = {2'b10, prev_hi, y0h}; step_clk(1); lut0_w = rm_rdata;
                rm_ce = 1'b1; rm_addr = {2'b11, prev_hi, y1h}; step_clk(1); lut1_w = rm_rdata;
                rm_ce = 1'b0;

                // Feed all 4 nibble logit vectors into REAL 4x blk_nibble_softmax_p10_u60 (10 cyc)
                sm_lg0 = build_hi_logits(cur_h0, 1'b0);
                sm_lg1 = build_lo_logits(cur_h0, lut0_w, y0h, 1'b0);
                sm_lg2 = build_hi_logits(cur_h1, 1'b1);
                sm_lg3 = build_lo_logits(cur_h1, lut1_w, y1h, 1'b1);
                step_clk_dom(10, 1'b0, 1'b1, 1'b0);

                if (^sm_f0 === 1'bx || ^sm_c0 === 1'bx || ^sm_f1 === 1'bx || ^sm_f2 === 1'bx || ^sm_f3 === 1'bx)
                    xprop_errs = xprop_errs + 1;

                buf_f0[t] = sm_f0; buf_c0[t] = sm_c0;
                buf_f1[t] = sm_f1; buf_c1[t] = sm_c1;
                buf_f2[t] = sm_f2; buf_c2[t] = sm_c2;
                buf_f3[t] = sm_f3; buf_c3[t] = sm_c3;
            end

            // -----------------------------------------------------------------
            // HARDWARE ENCODE PASS 2: Reverse rANS via REAL 4x blk_tans4b_p7_u60
            // -----------------------------------------------------------------
            reset_tans();
            sp0 = 0; sp1 = 0; sp2 = 0; sp3 = 0;
            for (t = 255; t >= 0; t = t - 1) begin
                y0h = orig_page[2*t][7:4];     y0l = orig_page[2*t][3:0];
                y1h = orig_page[2*t + 1][7:4]; y1l = orig_page[2*t + 1][3:0];

                tans_mode_dec = 1'b0; tans_sid_hi = 4'd0; tans_sid_lo = 4'd0;
                tans_sym0 = y0h; tans_f0 = buf_f0[t]; tans_c0 = buf_c0[t];
                tans_sym1 = y0l; tans_f1 = buf_f1[t]; tans_c1 = buf_c1[t];
                tans_sym2 = y1h; tans_f2 = buf_f2[t]; tans_c2 = buf_c2[t];
                tans_sym3 = y1l; tans_f3 = buf_f3[t]; tans_c3 = buf_c3[t];
                step_clk_dom(1, 1'b0, 1'b0, 1'b1);
                tans_sid_hi = 4'd15; tans_sid_lo = 4'd15;
                step_clk_dom(6, 1'b0, 1'b0, 1'b1);

                if (^tans_st0 === 1'bx || ^tans_st1 === 1'bx || ^tans_st2 === 1'bx || ^tans_st3 === 1'bx)
                    xprop_errs = xprop_errs + 1;
                if (tans_ov0) begin bs0[sp0] = tans_ob0; sp0 = sp0 + 1; end
                if (tans_ov1) begin bs1[sp1] = tans_ob1; sp1 = sp1 + 1; end
                if (tans_ov2) begin bs2[sp2] = tans_ob2; sp2 = sp2 + 1; end
                if (tans_ov3) begin bs3[sp3] = tans_ob3; sp3 = sp3 + 1; end
            end
            fin_st0 = tans_st0; fin_st1 = tans_st1; fin_st2 = tans_st2; fin_st3 = tans_st3;
            total_6b_words = sp0 + sp1 + sp2 + sp3;
            total_bits_no_hdr = total_6b_words * 6 + 48;
            coded_bytes_raw = (total_bits_no_hdr + 7) / 8;

            // -----------------------------------------------------------------
            // HARDWARE DECODE: 100% AUTOREGRESSIVE (ZERO ACCESS TO orig_page!)
            // -----------------------------------------------------------------
            clear_copy_sram();
            reset_tans();
            load_tans_decode_states(fin_st0, fin_st1, fin_st2, fin_st3);

            for (t = 0; t < 256; t = t + 1) begin
                // 1. Run REAL hardware neural pipeline on ONLY previously decoded dec_page[0 .. 2t-1]
                eval_hw_neural_step(t, 1'b1);
                prev_b  = get_causal_byte(2*t - 1, 1'b1);
                prev_hi = (prev_b < 9'd256) ? prev_b[7:4] : 4'd0;

                // 2. Decode hi-nibbles (dy0h, dy1h) via REAL u_sm0, u_sm2 -> REAL u_tans0, u_tans2
                sm_lg0 = build_hi_logits(cur_h0, 1'b0);
                sm_lg2 = build_hi_logits(cur_h1, 1'b1);
                step_clk_dom(10, 1'b0, 1'b1, 1'b0);

                tans_mode_dec = 1'b1; tans_sid_hi = 4'd0; tans_sid_lo = 4'd15;
                tans_f0 = sm_f0; tans_c0 = sm_c0; tans_ib0 = (sp0 > 0) ? bs0[sp0 - 1] : 6'd0;
                tans_f2 = sm_f2; tans_c2 = sm_c2; tans_ib2 = (sp2 > 0) ? bs2[sp2 - 1] : 6'd0;
                step_clk_dom(1, 1'b0, 1'b0, 1'b1);
                tans_sid_hi = 4'd15; tans_sid_lo = 4'd15;
                step_clk_dom(6, 1'b0, 1'b0, 1'b1);

                if (^tans_so0 === 1'bx || ^tans_so2 === 1'bx || ^tans_st0 === 1'bx || ^tans_st2 === 1'bx)
                    xprop_errs = xprop_errs + 1;
                dy0h = tans_so0;
                dy1h = tans_so2;
                dec_end_st0 = tans_st0;
                dec_end_st2 = tans_st2;
                if (tans_ni0) sp0 = sp0 - 1;
                if (tans_ni2) sp2 = sp2 - 1;

                // 3. Using JUST-DECODED dy0h, dy1h, read REAL rom_lean_4p75kb LUT0/1 -> REAL u_sm1, u_sm3 -> REAL u_tans1, u_tans3
                rm_ce = 1'b1; rm_addr = {2'b10, prev_hi, dy0h}; step_clk(1); lut0_w = rm_rdata;
                rm_ce = 1'b1; rm_addr = {2'b11, prev_hi, dy1h}; step_clk(1); lut1_w = rm_rdata;
                rm_ce = 1'b0;

                sm_lg1 = build_lo_logits(cur_h0, lut0_w, dy0h, 1'b0);
                sm_lg3 = build_lo_logits(cur_h1, lut1_w, dy1h, 1'b1);
                step_clk_dom(10, 1'b0, 1'b1, 1'b0);

                tans_mode_dec = 1'b1; tans_sid_hi = 4'd15; tans_sid_lo = 4'd0;
                tans_f1 = sm_f1; tans_c1 = sm_c1; tans_ib1 = (sp1 > 0) ? bs1[sp1 - 1] : 6'd0;
                tans_f3 = sm_f3; tans_c3 = sm_c3; tans_ib3 = (sp3 > 0) ? bs3[sp3 - 1] : 6'd0;
                step_clk_dom(1, 1'b0, 1'b0, 1'b1);
                tans_sid_hi = 4'd15; tans_sid_lo = 4'd15;
                step_clk_dom(6, 1'b0, 1'b0, 1'b1);

                if (^tans_so1 === 1'bx || ^tans_so3 === 1'bx || ^tans_st1 === 1'bx || ^tans_st3 === 1'bx)
                    xprop_errs = xprop_errs + 1;
                dy0l = tans_so1;
                dy1l = tans_so3;
                dec_end_st1 = tans_st1;
                dec_end_st3 = tans_st3;
                if (tans_ni1) sp1 = sp1 - 1;
                if (tans_ni3) sp3 = sp3 - 1;

                dec_page[2*t]     = {dy0h, dy0l};
                dec_page[2*t + 1] = {dy1h, dy1l};
            end

            // -----------------------------------------------------------------
            // BIT-FOR-BIT VERIFICATION: decoded_512B == original_512B
            // -----------------------------------------------------------------
            bit_mism = 0;
            for (i = 0; i < 512; i = i + 1) begin
                for (k = 0; k < 8; k = k + 1) begin
                    if (dec_page[i][k] !== orig_page[i][k]) bit_mism = bit_mism + 1;
                end
            end
            total_bit_mism = total_bit_mism + bit_mism;

            $display("PAGE_RESULT page=%0d bit_mism=%0d words=%0d bits_raw=%0d bytes_raw=%0d fin_st=(%0d,%0d,%0d,%0d) dec_end_st=(%0d,%0d,%0d,%0d) rem_sp=(%0d,%0d,%0d,%0d) xprop=%0d",
                p, bit_mism, total_6b_words, total_bits_no_hdr, coded_bytes_raw,
                fin_st0, fin_st1, fin_st2, fin_st3,
                dec_end_st0, dec_end_st1, dec_end_st2, dec_end_st3,
                sp0, sp1, sp2, sp3, xprop_errs);
        end

        $display("D2_SUMMARY pages=%0d total_bit_mism=%0d total_xprop=%0d total_cycles=%0d",
            NUM_PAGES, total_bit_mism, xprop_errs, total_cycles);
        if (total_bit_mism == 0 && xprop_errs == 0 && t0_x_ok == 1)
            $display("U0_D2_NEURAL_ROUNDTRIP_PASS");
        else
            $display("U0_D2_NEURAL_ROUNDTRIP_FAIL");
        $finish;
    end
endmodule
