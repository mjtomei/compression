`timescale 1ns/1ps
module tb_all_15_macros;
    reg clk = 0;
    always #1 clk = ~clk;
    integer errs = 0;
    reg sram_copy_24kb_6t_ce = 0, sram_copy_24kb_6t_we = 0; reg [10:0] sram_copy_24kb_6t_a = 0; reg [63:0] sram_copy_24kb_6t_wd = 0; wire [63:0] sram_copy_24kb_6t_rd;
    sram_copy_24kb_6t u_sram_copy_24kb_6t (.clk(clk), .ce(sram_copy_24kb_6t_ce), .we(sram_copy_24kb_6t_we), .addr(sram_copy_24kb_6t_a), .wdata(sram_copy_24kb_6t_wd), .rdata(sram_copy_24kb_6t_rd));
    reg sram_beatbuf_8kb_6t_ce = 0, sram_beatbuf_8kb_6t_we = 0; reg [7:0] sram_beatbuf_8kb_6t_a = 0; reg [255:0] sram_beatbuf_8kb_6t_wd = 0; wire [255:0] sram_beatbuf_8kb_6t_rd;
    sram_beatbuf_8kb_6t u_sram_beatbuf_8kb_6t (.clk(clk), .ce(sram_beatbuf_8kb_6t_ce), .we(sram_beatbuf_8kb_6t_we), .addr(sram_beatbuf_8kb_6t_a), .wdata(sram_beatbuf_8kb_6t_wd), .rdata(sram_beatbuf_8kb_6t_rd));
    reg sram_copy_36kb_6t_ce = 0, sram_copy_36kb_6t_we = 0; reg [10:0] sram_copy_36kb_6t_a = 0; reg [31:0] sram_copy_36kb_6t_wd = 0; wire [31:0] sram_copy_36kb_6t_rd;
    sram_copy_36kb_6t u_sram_copy_36kb_6t (.clk(clk), .ce(sram_copy_36kb_6t_ce), .we(sram_copy_36kb_6t_we), .addr(sram_copy_36kb_6t_a), .wdata(sram_copy_36kb_6t_wd), .rdata(sram_copy_36kb_6t_rd));
    reg sram_hfv3_72kb_6t_ce = 0, sram_hfv3_72kb_6t_we = 0; reg [11:0] sram_hfv3_72kb_6t_a = 0; reg [63:0] sram_hfv3_72kb_6t_wd = 0; wire [63:0] sram_hfv3_72kb_6t_rd;
    sram_hfv3_72kb_6t u_sram_hfv3_72kb_6t (.clk(clk), .ce(sram_hfv3_72kb_6t_ce), .we(sram_hfv3_72kb_6t_we), .addr(sram_hfv3_72kb_6t_a), .wdata(sram_hfv3_72kb_6t_wd), .rdata(sram_hfv3_72kb_6t_rd));
    reg sram_copy_72kb_6t_ce = 0, sram_copy_72kb_6t_we = 0; reg [11:0] sram_copy_72kb_6t_a = 0; reg [63:0] sram_copy_72kb_6t_wd = 0; wire [63:0] sram_copy_72kb_6t_rd;
    sram_copy_72kb_6t u_sram_copy_72kb_6t (.clk(clk), .ce(sram_copy_72kb_6t_ce), .we(sram_copy_72kb_6t_we), .addr(sram_copy_72kb_6t_a), .wdata(sram_copy_72kb_6t_wd), .rdata(sram_copy_72kb_6t_rd));
    reg sram_rec_80kb_6t_ce = 0, sram_rec_80kb_6t_we = 0; reg [11:0] sram_rec_80kb_6t_a = 0; reg [63:0] sram_rec_80kb_6t_wd = 0; wire [63:0] sram_rec_80kb_6t_rd;
    sram_rec_80kb_6t u_sram_rec_80kb_6t (.clk(clk), .ce(sram_rec_80kb_6t_ce), .we(sram_rec_80kb_6t_we), .addr(sram_rec_80kb_6t_a), .wdata(sram_rec_80kb_6t_wd), .rdata(sram_rec_80kb_6t_rd));
    reg sram_rec_112kb_6t_ce = 0, sram_rec_112kb_6t_we = 0; reg [12:0] sram_rec_112kb_6t_a = 0; reg [63:0] sram_rec_112kb_6t_wd = 0; wire [63:0] sram_rec_112kb_6t_rd;
    sram_rec_112kb_6t u_sram_rec_112kb_6t (.clk(clk), .ce(sram_rec_112kb_6t_ce), .we(sram_rec_112kb_6t_we), .addr(sram_rec_112kb_6t_a), .wdata(sram_rec_112kb_6t_wd), .rdata(sram_rec_112kb_6t_rd));
    reg ltag_ce=0, ltag_we=0; reg [5:0] ltag_a=0; reg [255:0] ltag_dwd=0; wire [255:0] ltag_drd; reg [15:0] ltag_twd=0; wire [15:0] ltag_trd;
    sram_ltag_2kb_6t u_ltag (.clk(clk), .ce(ltag_ce), .we(ltag_we), .addr(ltag_a), .data_wdata(ltag_dwd), .data_rdata(ltag_drd), .tag_wdata(ltag_twd), .tag_rdata(ltag_trd));
    reg mtc_ce=0, mtc_we=0; reg [7:0] mtc_a=0; reg [255:0] mtc_dwd=0; wire [255:0] mtc_drd; reg [71:0] mtc_twd=0; reg [3:0] mtc_twe=0; wire [71:0] mtc_trd;
    sram_mtc_9kb_6t u_mtc (.clk(clk), .ce(mtc_ce), .we(mtc_we), .addr(mtc_a), .data_wdata(mtc_dwd), .data_rdata(mtc_drd), .tag_wdata(mtc_twd), .tag_way_we(mtc_twe), .tag_rdata(mtc_trd));
    reg rom_lean_4p75kb_ce = 0; reg [9:0] rom_lean_4p75kb_a = 0; wire [47:0] rom_lean_4p75kb_rd;
    rom_lean_4p75kb u_rom_lean_4p75kb (.clk(clk), .ce(rom_lean_4p75kb_ce), .addr(rom_lean_4p75kb_a), .rdata(rom_lean_4p75kb_rd));
    reg rom_d1_5p5kb_ce = 0; reg [9:0] rom_d1_5p5kb_a = 0; wire [47:0] rom_d1_5p5kb_rd;
    rom_d1_5p5kb u_rom_d1_5p5kb (.clk(clk), .ce(rom_d1_5p5kb_ce), .addr(rom_d1_5p5kb_a), .rdata(rom_d1_5p5kb_rd));
    reg rom_d2_12kb_ce = 0; reg [10:0] rom_d2_12kb_a = 0; wire [47:0] rom_d2_12kb_rd;
    rom_d2_12kb u_rom_d2_12kb (.clk(clk), .ce(rom_d2_12kb_ce), .addr(rom_d2_12kb_a), .rdata(rom_d2_12kb_rd));
    reg rom_d3_18kb_ce = 0; reg [10:0] rom_d3_18kb_a = 0; wire [47:0] rom_d3_18kb_rd;
    rom_d3_18kb u_rom_d3_18kb (.clk(clk), .ce(rom_d3_18kb_ce), .addr(rom_d3_18kb_a), .rdata(rom_d3_18kb_rd));
    reg rom_d5_48kb_ce = 0; reg [11:0] rom_d5_48kb_a = 0; wire [47:0] rom_d5_48kb_rd;
    rom_d5_48kb u_rom_d5_48kb (.clk(clk), .ce(rom_d5_48kb_ce), .addr(rom_d5_48kb_a), .rdata(rom_d5_48kb_rd));
    reg can_rst_n = 0; reg [7:0] can_trim = 8'hA5; wire [7:0] can_code;
    blk_avfs_canary_500 u_can (.clk(clk), .rst_n(can_rst_n), .vdd_trim(can_trim), .canary_code(can_code));
    initial begin
        @(negedge clk); @(negedge clk);
        if (can_code !== 8'h84) begin $display("FAIL canary reset: %h", can_code); errs = errs + 1; end
        can_rst_n = 1;
        @(negedge clk); sram_copy_24kb_6t_ce=1; sram_copy_24kb_6t_we=1; sram_copy_24kb_6t_a=11; sram_copy_24kb_6t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_copy_24kb_6t_we=0; sram_copy_24kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_copy_24kb_6t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_copy_24kb_6t: got %h", sram_copy_24kb_6t_rd); errs = errs + 1; end
        @(negedge clk); sram_beatbuf_8kb_6t_ce=1; sram_beatbuf_8kb_6t_we=1; sram_beatbuf_8kb_6t_a=12; sram_beatbuf_8kb_6t_wd=256'hDEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF;
        @(negedge clk); sram_beatbuf_8kb_6t_we=0; sram_beatbuf_8kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_beatbuf_8kb_6t_rd !== 256'hDEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF) begin $display("FAIL sram_beatbuf_8kb_6t: got %h", sram_beatbuf_8kb_6t_rd); errs = errs + 1; end
        @(negedge clk); sram_copy_36kb_6t_ce=1; sram_copy_36kb_6t_we=1; sram_copy_36kb_6t_a=13; sram_copy_36kb_6t_wd=32'hA5C3_F01E;
        @(negedge clk); sram_copy_36kb_6t_we=0; sram_copy_36kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_copy_36kb_6t_rd !== 32'hA5C3_F01E) begin $display("FAIL sram_copy_36kb_6t: got %h", sram_copy_36kb_6t_rd); errs = errs + 1; end
        @(negedge clk); sram_hfv3_72kb_6t_ce=1; sram_hfv3_72kb_6t_we=1; sram_hfv3_72kb_6t_a=14; sram_hfv3_72kb_6t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_hfv3_72kb_6t_we=0; sram_hfv3_72kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_hfv3_72kb_6t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_hfv3_72kb_6t: got %h", sram_hfv3_72kb_6t_rd); errs = errs + 1; end
        @(negedge clk); sram_copy_72kb_6t_ce=1; sram_copy_72kb_6t_we=1; sram_copy_72kb_6t_a=15; sram_copy_72kb_6t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_copy_72kb_6t_we=0; sram_copy_72kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_copy_72kb_6t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_copy_72kb_6t: got %h", sram_copy_72kb_6t_rd); errs = errs + 1; end
        @(negedge clk); sram_rec_80kb_6t_ce=1; sram_rec_80kb_6t_we=1; sram_rec_80kb_6t_a=16; sram_rec_80kb_6t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_rec_80kb_6t_we=0; sram_rec_80kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_rec_80kb_6t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_rec_80kb_6t: got %h", sram_rec_80kb_6t_rd); errs = errs + 1; end
        @(negedge clk); sram_rec_112kb_6t_ce=1; sram_rec_112kb_6t_we=1; sram_rec_112kb_6t_a=17; sram_rec_112kb_6t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_rec_112kb_6t_we=0; sram_rec_112kb_6t_wd=0;
        @(posedge clk); #0.1; if (sram_rec_112kb_6t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_rec_112kb_6t: got %h", sram_rec_112kb_6t_rd); errs = errs + 1; end
        @(negedge clk); ltag_ce=1; ltag_we=1; ltag_a=6'd19; ltag_dwd={8{32'hCAFE_BABE}}; ltag_twd=16'hBEEF;
        @(negedge clk); ltag_we=0; ltag_dwd=0; ltag_twd=0;
        @(posedge clk); #0.1; if (ltag_drd !== {8{32'hCAFE_BABE}} || ltag_trd !== 16'hBEEF) begin $display("FAIL ltag"); errs = errs + 1; end
        @(negedge clk); mtc_ce=1; mtc_we=1; mtc_a={6'd10, 2'd0}; mtc_dwd={8{32'h1111_0000}}; mtc_twd={4{18'h01111}}; mtc_twe=4'b0001;
        @(negedge clk); mtc_we=1; mtc_a={6'd10, 2'd1}; mtc_dwd={8{32'h2222_0001}}; mtc_twd={4{18'h02222}}; mtc_twe=4'b0010;
        @(negedge clk); mtc_we=1; mtc_a={6'd10, 2'd2}; mtc_dwd={8{32'h3333_0002}}; mtc_twd={4{18'h03333}}; mtc_twe=4'b0100;
        @(negedge clk); mtc_we=1; mtc_a={6'd10, 2'd3}; mtc_dwd={8{32'h3FFF_0003}}; mtc_twd={4{18'h24444}}; mtc_twe=4'b1000;
        @(negedge clk); mtc_we=0; mtc_a={6'd10, 2'd0}; mtc_twe=4'b0000;
        @(posedge clk); #0.1;
        if (mtc_drd !== {8{32'h1111_0000}} || mtc_trd !== {18'h24444, 18'h03333, 18'h02222, 18'h01111}) begin
            $display("FAIL mtc BUG-07: drd=%h trd=%h", mtc_drd, mtc_trd); errs = errs + 1;
        end
        @(negedge clk); mtc_we=0; mtc_a={6'd10, 2'd3}; mtc_twe=4'b0000;
        @(posedge clk); #0.1;
        if (mtc_drd !== {8{32'h3FFF_0003}} || mtc_trd !== {18'h24444, 18'h03333, 18'h02222, 18'h01111}) begin
            $display("FAIL mtc way3: drd=%h trd=%h", mtc_drd, mtc_trd); errs = errs + 1;
        end
        @(negedge clk); rom_lean_4p75kb_ce=1; rom_lean_4p75kb_a=0;
        @(posedge clk); #0.1; if (rom_lean_4p75kb_rd !== 48'h42172adf9527) begin $display("FAIL rom_lean_4p75kb[0]: got %h exp 42172adf9527", rom_lean_4p75kb_rd); errs = errs + 1; end
        @(negedge clk); rom_lean_4p75kb_ce=1; rom_lean_4p75kb_a=17;
        @(posedge clk); #0.1; if (rom_lean_4p75kb_rd !== 48'h13ab2f44d066) begin $display("FAIL rom_lean_4p75kb[17]: got %h exp 13ab2f44d066", rom_lean_4p75kb_rd); errs = errs + 1; end
        @(negedge clk); rom_lean_4p75kb_ce=1; rom_lean_4p75kb_a=1023;
        @(posedge clk); #0.1; if (rom_lean_4p75kb_rd !== 48'h82f4f1948438) begin $display("FAIL rom_lean_4p75kb[1023]: got %h exp 82f4f1948438", rom_lean_4p75kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d1_5p5kb_ce=1; rom_d1_5p5kb_a=0;
        @(posedge clk); #0.1; if (rom_d1_5p5kb_rd !== 48'hac2e2dfe4b1e) begin $display("FAIL rom_d1_5p5kb[0]: got %h exp ac2e2dfe4b1e", rom_d1_5p5kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d1_5p5kb_ce=1; rom_d1_5p5kb_a=17;
        @(posedge clk); #0.1; if (rom_d1_5p5kb_rd !== 48'hdd01eb12a5ac) begin $display("FAIL rom_d1_5p5kb[17]: got %h exp dd01eb12a5ac", rom_d1_5p5kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d1_5p5kb_ce=1; rom_d1_5p5kb_a=1023;
        @(posedge clk); #0.1; if (rom_d1_5p5kb_rd !== 48'h088293b8288c) begin $display("FAIL rom_d1_5p5kb[1023]: got %h exp 088293b8288c", rom_d1_5p5kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d2_12kb_ce=1; rom_d2_12kb_a=0;
        @(posedge clk); #0.1; if (rom_d2_12kb_rd !== 48'h99b7eb0a5f2a) begin $display("FAIL rom_d2_12kb[0]: got %h exp 99b7eb0a5f2a", rom_d2_12kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d2_12kb_ce=1; rom_d2_12kb_a=17;
        @(posedge clk); #0.1; if (rom_d2_12kb_rd !== 48'hc0c43263be47) begin $display("FAIL rom_d2_12kb[17]: got %h exp c0c43263be47", rom_d2_12kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d2_12kb_ce=1; rom_d2_12kb_a=2047;
        @(posedge clk); #0.1; if (rom_d2_12kb_rd !== 48'h5a50d0cd7802) begin $display("FAIL rom_d2_12kb[2047]: got %h exp 5a50d0cd7802", rom_d2_12kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d3_18kb_ce=1; rom_d3_18kb_a=0;
        @(posedge clk); #0.1; if (rom_d3_18kb_rd !== 48'h107ed143e9f2) begin $display("FAIL rom_d3_18kb[0]: got %h exp 107ed143e9f2", rom_d3_18kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d3_18kb_ce=1; rom_d3_18kb_a=17;
        @(posedge clk); #0.1; if (rom_d3_18kb_rd !== 48'h319b2de4e08a) begin $display("FAIL rom_d3_18kb[17]: got %h exp 319b2de4e08a", rom_d3_18kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d3_18kb_ce=1; rom_d3_18kb_a=2047;
        @(posedge clk); #0.1; if (rom_d3_18kb_rd !== 48'h6a9c3a419680) begin $display("FAIL rom_d3_18kb[2047]: got %h exp 6a9c3a419680", rom_d3_18kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d5_48kb_ce=1; rom_d5_48kb_a=0;
        @(posedge clk); #0.1; if (rom_d5_48kb_rd !== 48'hcd7ae47c9655) begin $display("FAIL rom_d5_48kb[0]: got %h exp cd7ae47c9655", rom_d5_48kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d5_48kb_ce=1; rom_d5_48kb_a=17;
        @(posedge clk); #0.1; if (rom_d5_48kb_rd !== 48'hed7646272e71) begin $display("FAIL rom_d5_48kb[17]: got %h exp ed7646272e71", rom_d5_48kb_rd); errs = errs + 1; end
        @(negedge clk); rom_d5_48kb_ce=1; rom_d5_48kb_a=4095;
        @(posedge clk); #0.1; if (rom_d5_48kb_rd !== 48'h8bcb47161056) begin $display("FAIL rom_d5_48kb[4095]: got %h exp 8bcb47161056", rom_d5_48kb_rd); errs = errs + 1; end
        repeat (4) @(posedge clk); #0.1;
        if (^can_code === 1'bx || can_code > 8'hE0) begin $display("FAIL canary alert/X: %h", can_code); errs = errs + 1; end
        if (errs == 0) $display("IVERILOG_ALL_15_PASS");
        else $display("IVERILOG_FAIL errs=%0d", errs);
        $finish;
    end
endmodule
