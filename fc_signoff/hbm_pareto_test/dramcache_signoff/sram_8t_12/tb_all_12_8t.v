`timescale 1ns/1ps
module tb_all_12_8t;
    reg clk = 0; always #1 clk = ~clk;
    integer errs = 0;
    reg sram_beatbuf_8kb_8t_ce=0, sram_beatbuf_8kb_8t_we=0; reg [7:0] sram_beatbuf_8kb_8t_a=0; reg [255:0] sram_beatbuf_8kb_8t_wd=0; wire [255:0] sram_beatbuf_8kb_8t_rd;
    sram_beatbuf_8kb_8t u_sram_beatbuf_8kb_8t (.clk(clk), .ce(sram_beatbuf_8kb_8t_ce), .we(sram_beatbuf_8kb_8t_we), .addr(sram_beatbuf_8kb_8t_a), .wdata(sram_beatbuf_8kb_8t_wd), .rdata(sram_beatbuf_8kb_8t_rd));
    reg sram_mbpf_512b_8t_ce=0, sram_mbpf_512b_8t_we=0; reg [10:0] sram_mbpf_512b_8t_a=0; reg [1:0] sram_mbpf_512b_8t_wd=0; wire [1:0] sram_mbpf_512b_8t_rd;
    sram_mbpf_512b_8t u_sram_mbpf_512b_8t (.clk(clk), .ce(sram_mbpf_512b_8t_ce), .we(sram_mbpf_512b_8t_we), .addr(sram_mbpf_512b_8t_a), .wdata(sram_mbpf_512b_8t_wd), .rdata(sram_mbpf_512b_8t_rd));
    reg sram_copy_24kb_8t_ce=0, sram_copy_24kb_8t_we=0; reg [10:0] sram_copy_24kb_8t_a=0; reg [63:0] sram_copy_24kb_8t_wd=0; wire [63:0] sram_copy_24kb_8t_rd;
    sram_copy_24kb_8t u_sram_copy_24kb_8t (.clk(clk), .ce(sram_copy_24kb_8t_ce), .we(sram_copy_24kb_8t_we), .addr(sram_copy_24kb_8t_a), .wdata(sram_copy_24kb_8t_wd), .rdata(sram_copy_24kb_8t_rd));
    reg sram_copy_36kb_8t_ce=0, sram_copy_36kb_8t_we=0; reg [10:0] sram_copy_36kb_8t_a=0; reg [31:0] sram_copy_36kb_8t_wd=0; wire [31:0] sram_copy_36kb_8t_rd;
    sram_copy_36kb_8t u_sram_copy_36kb_8t (.clk(clk), .ce(sram_copy_36kb_8t_ce), .we(sram_copy_36kb_8t_we), .addr(sram_copy_36kb_8t_a), .wdata(sram_copy_36kb_8t_wd), .rdata(sram_copy_36kb_8t_rd));
    reg sram_hfv3_72kb_8t_ce=0, sram_hfv3_72kb_8t_we=0; reg [11:0] sram_hfv3_72kb_8t_a=0; reg [63:0] sram_hfv3_72kb_8t_wd=0; wire [63:0] sram_hfv3_72kb_8t_rd;
    sram_hfv3_72kb_8t u_sram_hfv3_72kb_8t (.clk(clk), .ce(sram_hfv3_72kb_8t_ce), .we(sram_hfv3_72kb_8t_we), .addr(sram_hfv3_72kb_8t_a), .wdata(sram_hfv3_72kb_8t_wd), .rdata(sram_hfv3_72kb_8t_rd));
    reg sram_copy_72kb_8t_ce=0, sram_copy_72kb_8t_we=0; reg [11:0] sram_copy_72kb_8t_a=0; reg [63:0] sram_copy_72kb_8t_wd=0; wire [63:0] sram_copy_72kb_8t_rd;
    sram_copy_72kb_8t u_sram_copy_72kb_8t (.clk(clk), .ce(sram_copy_72kb_8t_ce), .we(sram_copy_72kb_8t_we), .addr(sram_copy_72kb_8t_a), .wdata(sram_copy_72kb_8t_wd), .rdata(sram_copy_72kb_8t_rd));
    reg sram_rec_80kb_8t_ce=0, sram_rec_80kb_8t_we=0; reg [11:0] sram_rec_80kb_8t_a=0; reg [63:0] sram_rec_80kb_8t_wd=0; wire [63:0] sram_rec_80kb_8t_rd;
    sram_rec_80kb_8t u_sram_rec_80kb_8t (.clk(clk), .ce(sram_rec_80kb_8t_ce), .we(sram_rec_80kb_8t_we), .addr(sram_rec_80kb_8t_a), .wdata(sram_rec_80kb_8t_wd), .rdata(sram_rec_80kb_8t_rd));
    reg sram_rec_112kb_8t_ce=0, sram_rec_112kb_8t_we=0; reg [12:0] sram_rec_112kb_8t_a=0; reg [63:0] sram_rec_112kb_8t_wd=0; wire [63:0] sram_rec_112kb_8t_rd;
    sram_rec_112kb_8t u_sram_rec_112kb_8t (.clk(clk), .ce(sram_rec_112kb_8t_ce), .we(sram_rec_112kb_8t_we), .addr(sram_rec_112kb_8t_a), .wdata(sram_rec_112kb_8t_wd), .rdata(sram_rec_112kb_8t_rd));
    reg ltag_ce=0, ltag_we=0; reg [5:0] ltag_a=0; reg [255:0] ltag_dwd=0; wire [255:0] ltag_drd; reg [15:0] ltag_twd=0; wire [15:0] ltag_trd;
    sram_ltag_2kb_8t u_ltag (.clk(clk), .ce(ltag_ce), .we(ltag_we), .addr(ltag_a), .data_wdata(ltag_dwd), .data_rdata(ltag_drd), .tag_wdata(ltag_twd), .tag_rdata(ltag_trd));
    reg m9_ce=0, m9_we=0; reg [7:0] m9_a=0; reg [255:0] m9_dwd=0; wire [255:0] m9_drd; reg [71:0] m9_twd=0; reg [3:0] m9_twe=0; wire [71:0] m9_trd;
    sram_mtc_9kb_8t u_m9 (.clk(clk), .ce(m9_ce), .we(m9_we), .addr(m9_a), .data_wdata(m9_dwd), .data_rdata(m9_drd), .tag_wdata(m9_twd), .tag_way_we(m9_twe), .tag_rdata(m9_trd));
    reg m16_ce=0, m16_we=0; reg [8:0] m16_a=0; reg [255:0] m16_dwd=0; wire [255:0] m16_drd; reg [71:0] m16_twd=0; reg [3:0] m16_twe=0; wire [71:0] m16_trd;
    sram_mtc_16kb_8t u_m16 (.clk(clk), .ce(m16_ce), .we(m16_we), .addr(m16_a), .data_wdata(m16_dwd), .data_rdata(m16_drd), .tag_wdata(m16_twd), .tag_way_we(m16_twe), .tag_rdata(m16_trd));
    reg dbc_ce=0, dbc_we=0; reg [8:0] dbc_a=0; reg [255:0] dbc_dwd=0; wire [255:0] dbc_drd; reg [95:0] dbc_twd=0; reg [3:0] dbc_twe=0; wire [95:0] dbc_trd;
    sram_dbc_16kb_8t u_dbc (.clk(clk), .ce(dbc_ce), .we(dbc_we), .addr(dbc_a), .data_wdata(dbc_dwd), .data_rdata(dbc_drd), .tag_wdata(dbc_twd), .tag_way_we(dbc_twe), .tag_rdata(dbc_trd));
    initial begin
        @(negedge clk); sram_beatbuf_8kb_8t_ce=1; sram_beatbuf_8kb_8t_we=1; sram_beatbuf_8kb_8t_a=13; sram_beatbuf_8kb_8t_wd={8{32'hDEADBEEF}};
        @(negedge clk); sram_beatbuf_8kb_8t_we=0; sram_beatbuf_8kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_beatbuf_8kb_8t_rd !== {8{32'hDEADBEEF}}) begin $display("FAIL sram_beatbuf_8kb_8t"); errs = errs + 1; end
        @(negedge clk); sram_mbpf_512b_8t_ce=1; sram_mbpf_512b_8t_we=1; sram_mbpf_512b_8t_a=14; sram_mbpf_512b_8t_wd=2'b10;
        @(negedge clk); sram_mbpf_512b_8t_we=0; sram_mbpf_512b_8t_wd=0;
        @(posedge clk); #0.1; if (sram_mbpf_512b_8t_rd !== 2'b10) begin $display("FAIL sram_mbpf_512b_8t"); errs = errs + 1; end
        @(negedge clk); sram_copy_24kb_8t_ce=1; sram_copy_24kb_8t_we=1; sram_copy_24kb_8t_a=15; sram_copy_24kb_8t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_copy_24kb_8t_we=0; sram_copy_24kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_copy_24kb_8t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_copy_24kb_8t"); errs = errs + 1; end
        @(negedge clk); sram_copy_36kb_8t_ce=1; sram_copy_36kb_8t_we=1; sram_copy_36kb_8t_a=16; sram_copy_36kb_8t_wd=32'hA5C3_F01E;
        @(negedge clk); sram_copy_36kb_8t_we=0; sram_copy_36kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_copy_36kb_8t_rd !== 32'hA5C3_F01E) begin $display("FAIL sram_copy_36kb_8t"); errs = errs + 1; end
        @(negedge clk); sram_hfv3_72kb_8t_ce=1; sram_hfv3_72kb_8t_we=1; sram_hfv3_72kb_8t_a=17; sram_hfv3_72kb_8t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_hfv3_72kb_8t_we=0; sram_hfv3_72kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_hfv3_72kb_8t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_hfv3_72kb_8t"); errs = errs + 1; end
        @(negedge clk); sram_copy_72kb_8t_ce=1; sram_copy_72kb_8t_we=1; sram_copy_72kb_8t_a=18; sram_copy_72kb_8t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_copy_72kb_8t_we=0; sram_copy_72kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_copy_72kb_8t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_copy_72kb_8t"); errs = errs + 1; end
        @(negedge clk); sram_rec_80kb_8t_ce=1; sram_rec_80kb_8t_we=1; sram_rec_80kb_8t_a=19; sram_rec_80kb_8t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_rec_80kb_8t_we=0; sram_rec_80kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_rec_80kb_8t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_rec_80kb_8t"); errs = errs + 1; end
        @(negedge clk); sram_rec_112kb_8t_ce=1; sram_rec_112kb_8t_we=1; sram_rec_112kb_8t_a=20; sram_rec_112kb_8t_wd=64'hA5C3_F01E_9876_5432;
        @(negedge clk); sram_rec_112kb_8t_we=0; sram_rec_112kb_8t_wd=0;
        @(posedge clk); #0.1; if (sram_rec_112kb_8t_rd !== 64'hA5C3_F01E_9876_5432) begin $display("FAIL sram_rec_112kb_8t"); errs = errs + 1; end
        // LTAG 2KB
        @(negedge clk); ltag_ce=1; ltag_we=1; ltag_a=6'd21; ltag_dwd={8{32'hCAFE_BABE}}; ltag_twd=16'hBEEF;
        @(negedge clk); ltag_we=0; @(posedge clk); #0.1;
        if (ltag_drd !== {8{32'hCAFE_BABE}} || ltag_trd !== 16'hBEEF) begin $display("FAIL ltag"); errs = errs + 1; end
        // MTC 9KB (BUG-07 4-way set-indexing check)
        @(negedge clk); m9_ce=1; m9_we=1; m9_a={6'd12,2'd0}; m9_dwd={8{32'h1111_0000}}; m9_twd={4{18'h21111}}; m9_twe=4'b0001;
        @(negedge clk); m9_a={6'd12,2'd3}; m9_dwd={8{32'h3333_0003}}; m9_twd={4{18'h24444}}; m9_twe=4'b1000;
        @(negedge clk); m9_we=0; m9_twe=4'b0000; m9_a={6'd12,2'd0}; @(posedge clk); #0.1;
        if (m9_drd !== {8{32'h1111_0000}} || m9_trd[17:0] !== 18'h21111 || m9_trd[71:54] !== 18'h24444) begin $display("FAIL m9"); errs = errs + 1; end
        // MTC 16KB (BUG-07 4-way set-indexing check)
        @(negedge clk); m16_ce=1; m16_we=1; m16_a={7'd99,2'd1}; m16_dwd={8{32'h2222_1111}}; m16_twd={4{18'h22222}}; m16_twe=4'b0010;
        @(negedge clk); m16_a={7'd99,2'd2}; m16_dwd={8{32'h3333_2222}}; m16_twd={4{18'h23333}}; m16_twe=4'b0100;
        @(negedge clk); m16_we=0; m16_twe=4'b0000; m16_a={7'd99,2'd1}; @(posedge clk); #0.1;
        if (m16_drd !== {8{32'h2222_1111}} || m16_trd[35:18] !== 18'h22222 || m16_trd[53:36] !== 18'h23333) begin $display("FAIL m16"); errs = errs + 1; end
        // DBC 16KB (BUG-07 4-way set-indexing check)
        @(negedge clk); dbc_ce=1; dbc_we=1; dbc_a={3'd6,2'd0,4'd9}; dbc_dwd={8{32'hD009_0000}}; dbc_twd={4{24'h81_1111}}; dbc_twe=4'b0001;
        @(negedge clk); dbc_a={3'd6,2'd3,4'd14}; dbc_dwd={8{32'hD30E_3333}}; dbc_twd={4{24'hC4_4444}}; dbc_twe=4'b1000;
        @(negedge clk); dbc_we=0; dbc_twe=4'b0000; dbc_a={3'd6,2'd0,4'd9}; @(posedge clk); #0.1;
        if (dbc_drd !== {8{32'hD009_0000}} || dbc_trd[23:0] !== 24'h81_1111 || dbc_trd[95:72] !== 24'hC4_4444) begin $display("FAIL dbc"); errs = errs + 1; end
        if (errs == 0) $display("IVERILOG_ALL_12_8T_PASS");
        else $display("IVERILOG_8T_FAIL errs=%0d", errs);
        $finish;
    end
endmodule
