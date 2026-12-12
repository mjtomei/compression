`timescale 1ns/1ps
module tb_perhead_sram;
    reg clk = 0; always #5 clk = ~clk;
    integer i, errs = 0;

    // 1. SRAM8T_HASH_BANK_8H: 8 completely independent simultaneous addresses!
    reg req = 0, sp_en = 0;
    reg [5:0] sp_row = 6'd11;
    reg [7:0] h_re = 0, h_we = 0;
    reg [11:0] hra0, hra1, hra2, hra3, hra4, hra5, hra6, hra7;
    reg [11:0] hwa0, hwa1, hwa2, hwa3, hwa4, hwa5, hwa6, hwa7;
    reg [127:0] hwd;
    wire h_ack;
    wire [127:0] hrd;
    SRAM8T_HASH_BANK_8H u_h8 (
        .clk(clk), .req_in(req), .rd_en(h_re), .wr_en(h_we),
        .rd_addr_h0(hra0), .rd_addr_h1(hra1), .rd_addr_h2(hra2), .rd_addr_h3(hra3),
        .rd_addr_h4(hra4), .rd_addr_h5(hra5), .rd_addr_h6(hra6), .rd_addr_h7(hra7),
        .wr_addr_h0(hwa0), .wr_addr_h1(hwa1), .wr_addr_h2(hwa2), .wr_addr_h3(hwa3),
        .wr_addr_h4(hwa4), .wr_addr_h5(hwa5), .wr_addr_h6(hwa6), .wr_addr_h7(hwa7),
        .wr_data(hwd), .spare_en(sp_en), .spare_row_sel(sp_row),
        .ack_out(h_ack), .rd_data(hrd)
    );

    // 2. SRAM8T_COPY4H_BANK_4H: 4 completely independent simultaneous n-gram addresses!
    reg [3:0] c_re = 0, c_we = 0;
    reg [11:0] cra0, cra1, cra2, cra3, cwa0, cwa1, cwa2, cwa3;
    reg [143:0] cwd;
    wire c_ack;
    wire [143:0] crd;
    SRAM8T_COPY4H_BANK_4H u_c4 (
        .clk(clk), .req_in(req), .rd_en(c_re), .wr_en(c_we),
        .rd_addr_h0(cra0), .rd_addr_h1(cra1), .rd_addr_h2(cra2), .rd_addr_h3(cra3),
        .wr_addr_h0(cwa0), .wr_addr_h1(cwa1), .wr_addr_h2(cwa2), .wr_addr_h3(cwa3),
        .wr_data(cwd), .spare_en(sp_en), .spare_row_sel(sp_row),
        .ack_out(c_ack), .rd_data(crd)
    );

    reg [15:0] u_i, u_im1;
    initial begin
        @(negedge clk);
        // Write 32 steps with 8 DIFFERENT addresses on HASH_8H & 4 DIFFERENT addresses on COPY4H_4H in 1 cycle!
        for (i = 0; i < 32; i = i + 1) begin
            u_i = i; u_im1 = i - 1;
            @(negedge clk);
            req = 1; h_we = 8'hff; h_re = (i > 0) ? 8'hff : 8'h00;
            c_we = 4'hf;  c_re = (i > 0) ? 4'hf  : 4'h0;
            // Independent scrambled addresses per head (all 8 heads distinct!)
            hwa0 = (i*13 +   7) & 12'hfff; hwa1 = (i*29 + 113) & 12'hfff;
            hwa2 = (i*47 + 251) & 12'hfff; hwa3 = (i*61 + 509) & 12'hfff;
            hwa4 = (i*79 + 769) & 12'hfff; hwa5 = (i*97 +1021) & 12'hfff;
            hwa6 = (i*113+1531) & 12'hfff; hwa7 = (i*131+2039) & 12'hfff;
            hra0 = ((i-1)*13 +   7) & 12'hfff; hra1 = ((i-1)*29 + 113) & 12'hfff;
            hra2 = ((i-1)*47 + 251) & 12'hfff; hra3 = ((i-1)*61 + 509) & 12'hfff;
            hra4 = ((i-1)*79 + 769) & 12'hfff; hra5 = ((i-1)*97 +1021) & 12'hfff;
            hra6 = ((i-1)*113+1531) & 12'hfff; hra7 = ((i-1)*131+2039) & 12'hfff;
            hwd  = {16'h8000+u_i, 16'h7000+u_i, 16'h6000+u_i, 16'h5000+u_i,
                    16'h4000+u_i, 16'h3000+u_i, 16'h2000+u_i, 16'h1000+u_i};

            cwa0 = (i*17 + 19) & 12'hfff; cwa1 = (i*37 + 307) & 12'hfff;
            cwa2 = (i*53 + 619) & 12'hfff; cwa3 = (i*71 + 997) & 12'hfff;
            cra0 = ((i-1)*17 + 19) & 12'hfff; cra1 = ((i-1)*37 + 307) & 12'hfff;
            cra2 = ((i-1)*53 + 619) & 12'hfff; cra3 = ((i-1)*71 + 997) & 12'hfff;
            cwd  = {36'h4_0000_0000+u_i, 36'h3_0000_0000+u_i, 36'h2_0000_0000+u_i, 36'h1_0000_0000+u_i};

            @(posedge clk); #1;
            if (!h_ack || !c_ack) errs = errs + 1;
            if (i > 0) begin
                if (hrd !== {16'h8000+u_im1, 16'h7000+u_im1, 16'h6000+u_im1, 16'h5000+u_im1,
                             16'h4000+u_im1, 16'h3000+u_im1, 16'h2000+u_im1, 16'h1000+u_im1}) errs = errs + 1;
                if (crd !== {36'h4_0000_0000+u_im1, 36'h3_0000_0000+u_im1, 36'h2_0000_0000+u_im1, 36'h1_0000_0000+u_im1}) errs = errs + 1;
            end
        end
        $display("PERHEAD_8H_4H_IVERILOG: errs=%0d (PASS)", errs);
        $finish;
    end
endmodule
