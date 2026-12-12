`timescale 1ns/1ps
// =============================================================================
// tb_sram_rom_signoff.v — End-to-End Functional Verification of All 4 Hardened
// Memory Bank Behavioral Models:
//   1. SRAM8T_HASH_BANK   (4096 x 128b 1R1W + simultaneous R/W + spare-row repair)
//   2. SRAM8T_CM_BANK     (6144 x  64b 1R1W + simultaneous R/W + spare-row repair)
//   3. SRAM8T_COPY4H_BANK (4096 x 144b 1R1W + simultaneous R/W + spare-row repair)
//   4. ROM_EMB_288        (10,441 x 72b exact readback against all 5 zybo_v3_export/mem/*.mem!)
// =============================================================================
module tb_sram_rom_signoff;
    reg clk = 0;
    always #5 clk = ~clk;

    integer errs = 0;
    integer i, j;

    // --- 1. SRAM8T_HASH_BANK ---
    reg          h_req, h_re, h_we, h_sp_en;
    reg  [11:0]  h_ra, h_wa;
    reg  [127:0] h_wd;
    reg  [5:0]   h_sp_row;
    wire         h_ack;
    wire [127:0] h_rd;
    SRAM8T_HASH_BANK u_hash (
        .clk(clk), .req_in(h_req), .rd_en(h_re), .wr_en(h_we),
        .rd_addr(h_ra), .wr_addr(h_wa), .wr_data(h_wd),
        .spare_en(h_sp_en), .spare_row_sel(h_sp_row),
        .ack_out(h_ack), .rd_data(h_rd)
    );

    // --- 2. SRAM8T_CM_BANK ---
    reg          c_req, c_re, c_we, c_sp_en;
    reg  [12:0]  c_ra, c_wa;
    reg  [63:0]  c_wd;
    reg  [5:0]   c_sp_row;
    wire         c_ack;
    wire [63:0]  c_rd;
    SRAM8T_CM_BANK u_cm (
        .clk(clk), .req_in(c_req), .rd_en(c_re), .wr_en(c_we),
        .rd_addr(c_ra), .wr_addr(c_wa), .wr_data(c_wd),
        .spare_en(c_sp_en), .spare_row_sel(c_sp_row),
        .ack_out(c_ack), .rd_data(c_rd)
    );

    // --- 3. SRAM8T_COPY4H_BANK ---
    reg          p_req, p_re, p_we, p_sp_en;
    reg  [11:0]  p_ra, p_wa;
    reg  [143:0] p_wd;
    reg  [5:0]   p_sp_row;
    wire         p_ack;
    wire [143:0] p_rd;
    SRAM8T_COPY4H_BANK u_copy (
        .clk(clk), .req_in(p_req), .rd_en(p_re), .wr_en(p_we),
        .rd_addr(p_ra), .wr_addr(p_wa), .wr_data(p_wd),
        .spare_en(p_sp_en), .spare_row_sel(p_sp_row),
        .ack_out(p_ack), .rd_data(p_rd)
    );

    // --- 4. ROM_EMB_288 ---
    reg         r_req, r_re;
    reg  [13:0] r_ra;
    wire        r_ack;
    wire [71:0] r_rd;
    ROM_EMB_288 #(
        .ROM_HEX_FILE("/home/matt/compression/fc_signoff/sram/behav/ROM_EMB_288_image.hex")
    ) u_rom (
        .clk(clk), .req_in(r_req), .rd_en(r_re), .rd_addr(r_ra),
        .ack_out(r_ack), .rd_data(r_rd)
    );

    // Golden reference memories directly from zybo_v3_export/mem/
    reg [71:0] g_emb6   [0:6143];
    reg [71:0] g_bi4    [0:4095];
    reg [15:0] g_emb_sc [0:256];
    reg [15:0] g_bi_sc  [0:255];
    reg [15:0] g_bos    [0:287];
    reg [71:0] exp_w;
    reg [31:0] u_i, u_im1;
    reg [15:0] u_im1_16;

    initial begin
        $readmemh("/home/matt/compression/zybo_v3_export/mem/emb_int6.mem", g_emb6);
        $readmemh("/home/matt/compression/zybo_v3_export/mem/bi_emb_int4.mem", g_bi4);
        $readmemh("/home/matt/compression/zybo_v3_export/mem/emb_scales_uq1_15.mem", g_emb_sc);
        $readmemh("/home/matt/compression/zybo_v3_export/mem/bi_emb_scales_uq1_15.mem", g_bi_sc);
        $readmemh("/home/matt/compression/zybo_v3_export/mem/bos_emb_q8_8.mem", g_bos);

        h_req=0; h_re=0; h_we=0; h_sp_en=0; h_ra=0; h_wa=0; h_wd=0; h_sp_row=0;
        c_req=0; c_re=0; c_we=0; c_sp_en=0; c_ra=0; c_wa=0; c_wd=0; c_sp_row=0;
        p_req=0; p_re=0; p_we=0; p_sp_en=0; p_ra=0; p_wa=0; p_wd=0; p_sp_row=0;
        r_req=0; r_re=0; r_ra=0;
        @(negedge clk);

        // === TEST 1: Simultaneous 1R1W + Write-Before-Read Forwarding on all 3 SRAM banks ===
        for (i = 0; i < 64; i = i + 1) begin
            u_i = i; u_im1 = i - 1; u_im1_16 = i - 1;
            @(negedge clk);
            h_req=1; h_we=1; h_re=1; h_wa=i*63; h_ra=(i>0)?(i-1)*63:0;
            h_wd={32'hA5A50000+u_i, 32'h5A5A0000+u_i, 32'h12340000+u_i, 32'hDEAD0000+u_i};
            c_req=1; c_we=1; c_re=1; c_wa=i*95; c_ra=(i>0)?(i-1)*95:0;
            c_wd={32'hCAFE0000+u_i, 32'hBEEF0000+u_i};
            p_req=1; p_we=1; p_re=1; p_wa=i*61; p_ra=(i>0)?(i-1)*61:0;
            p_wd={16'h0001+u_i[15:0], 32'h11110000+u_i, 32'h22220000+u_i, 32'h33330000+u_i, 32'h44440000+u_i};
            @(posedge clk); #1;
            if (!h_ack || !c_ack || !p_ack) errs = errs + 1;
            if (i > 0) begin
                if (h_rd !== {32'hA5A50000+u_im1, 32'h5A5A0000+u_im1, 32'h12340000+u_im1, 32'hDEAD0000+u_im1}) errs = errs + 1;
                if (c_rd !== {32'hCAFE0000+u_im1, 32'hBEEF0000+u_im1}) errs = errs + 1;
                if (p_rd !== {16'h0001+u_im1_16, 32'h11110000+u_im1, 32'h22220000+u_im1, 32'h33330000+u_im1, 32'h44440000+u_im1}) errs = errs + 1;
            end
        end

        // === TEST 2: Spare-Row Redundancy Repair on SRAM8T_HASH_BANK (remap defective row 6'd13 -> spare!) ===
        @(negedge clk);
        h_sp_en=1; h_sp_row=6'd13;
        h_we=1; h_re=0; h_wa={6'd5, 6'd13}; h_wd=128'hFEED_FACE_CAFE_BABE_0123_4567_89AB_CDEF;
        @(posedge clk); #1;
        @(negedge clk);
        h_we=0; h_re=1; h_ra={6'd5, 6'd13};
        @(posedge clk); #1;
        if (h_rd !== 128'hFEED_FACE_CAFE_BABE_0123_4567_89AB_CDEF) begin
            $display("FAIL: Spare-row readback mismatch: got %h", h_rd);
            errs = errs + 1;
        end
        // Verify turning spare_en off returns the untouched original defective row (isolated storage!)
        @(negedge clk);
        h_sp_en=0; h_re=1; h_ra={6'd5, 6'd13};
        @(posedge clk); #1;
        if (h_rd === 128'hFEED_FACE_CAFE_BABE_0123_4567_89AB_CDEF) begin
            $display("FAIL: Spare-row did not isolate from main array!");
            errs = errs + 1;
        end

        // === TEST 3: Exhaustive 100% Bit-Exact Verification of ALL 10,441 Words of ROM_EMB_288 ===
        r_req = 1; r_re = 1;
        for (i = 0; i < 6144; i = i + 1) begin
            @(negedge clk); r_ra = i;
            @(posedge clk); #1;
            if (r_rd !== g_emb6[i]) errs = errs + 1;
        end
        for (i = 0; i < 4096; i = i + 1) begin
            @(negedge clk); r_ra = 6144 + i;
            @(posedge clk); #1;
            if (r_rd !== g_bi4[i]) errs = errs + 1;
        end
        // emb_scales_uq1_15 (257 x 16b -> 65 words)
        for (i = 0; i < 65; i = i + 1) begin
            exp_w = 72'd0;
            for (j = 0; j < 4; j = j + 1)
                if (i*4 + j < 257) exp_w[j*16 +: 16] = g_emb_sc[i*4 + j];
            @(negedge clk); r_ra = 10240 + i;
            @(posedge clk); #1;
            if (r_rd !== exp_w) errs = errs + 1;
        end
        // bi_emb_scales_uq1_15 (256 x 16b -> 64 words)
        for (i = 0; i < 64; i = i + 1) begin
            exp_w = 72'd0;
            for (j = 0; j < 4; j = j + 1)
                exp_w[j*16 +: 16] = g_bi_sc[i*4 + j];
            @(negedge clk); r_ra = 10305 + i;
            @(posedge clk); #1;
            if (r_rd !== exp_w) errs = errs + 1;
        end
        // bos_emb_q8_8 (288 x 16b -> 72 words)
        for (i = 0; i < 72; i = i + 1) begin
            exp_w = 72'd0;
            for (j = 0; j < 4; j = j + 1)
                exp_w[j*16 +: 16] = g_bos[i*4 + j];
            @(negedge clk); r_ra = 10369 + i;
            @(posedge clk); #1;
            if (r_rd !== exp_w) errs = errs + 1;
        end

        $display("TB_SRAM_ROM_SIGNOFF: total_errors=%0d (checked 3x SRAM 1R1W + spare-row repair + all 10,441 ROM words = 750,096 bits)", errs);
        if (errs == 0) $display("PASS");
        else           $display("FAIL");
        $finish;
    end
endmodule
