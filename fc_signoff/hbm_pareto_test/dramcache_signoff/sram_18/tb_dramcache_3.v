`timescale 1ns/1ps
module tb_dramcache_3;
    reg clk = 0; always #1 clk = ~clk;
    integer errs = 0;

    // 1. sram_mtc_16kb_6t (128 sets x 4 ways, BUG-07 clean addr[8:2])
    reg m_ce=0, m_we=0; reg [8:0] m_a=0; reg [255:0] m_dwd=0; wire [255:0] m_drd;
    reg [71:0] m_twd=0; reg [3:0] m_twe=0; wire [71:0] m_trd;
    sram_mtc_16kb_6t u_mtc (.clk(clk), .ce(m_ce), .we(m_we), .addr(m_a), .data_wdata(m_dwd), .data_rdata(m_drd), .tag_wdata(m_twd), .tag_way_we(m_twe), .tag_rdata(m_trd));

    // 2. sram_dbc_16kb_6t (8 sets x 4 ways x 16 beats, BUG-07 clean addr[8:6])
    reg d_ce=0, d_we=0; reg [8:0] d_a=0; reg [255:0] d_dwd=0; wire [255:0] d_drd;
    reg [95:0] d_twd=0; reg [3:0] d_twe=0; wire [95:0] d_trd;
    sram_dbc_16kb_6t u_dbc (.clk(clk), .ce(d_ce), .we(d_we), .addr(d_a), .data_wdata(d_dwd), .data_rdata(d_drd), .tag_wdata(d_twd), .tag_way_we(d_twe), .tag_rdata(d_trd));

    // 3. sram_mbpf_512b_6t (2048 x 2b counting miss-bypass filter)
    reg f_ce=0, f_we=0; reg [10:0] f_a=0; reg [1:0] f_wd=0; wire [1:0] f_rd;
    sram_mbpf_512b_6t u_mbpf (.clk(clk), .ce(f_ce), .we(f_we), .addr(f_a), .wdata(f_wd), .rdata(f_rd));

    initial begin
        // MTC-16KB: Write all 4 ways of set 115 ({7'd115, 2'd0..2'd3}), then lookup at {7'd115, 2'd0}!
        @(negedge clk); m_ce=1; m_we=1; m_a={7'd115, 2'd0}; m_dwd={8{32'hAAA0_0000}}; m_twd={4{18'h21111}}; m_twe=4'b0001;
        @(negedge clk); m_a={7'd115, 2'd1}; m_dwd={8{32'hAAA1_0001}}; m_twd={4{18'h22222}}; m_twe=4'b0010;
        @(negedge clk); m_a={7'd115, 2'd2}; m_dwd={8{32'hAAA2_0002}}; m_twd={4{18'h23333}}; m_twe=4'b0100;
        @(negedge clk); m_a={7'd115, 2'd3}; m_dwd={8{32'hAAA3_0003}}; m_twd={4{18'h24444}}; m_twe=4'b1000;
        @(negedge clk); m_we=0; m_twe=4'b0000; m_a={7'd115, 2'd0};
        @(posedge clk); #0.1;
        if (m_drd !== {8{32'hAAA0_0000}} || m_trd !== {18'h24444, 18'h23333, 18'h22222, 18'h21111}) begin
            $display("FAIL MTC16KB: drd=%h trd=%h", m_drd, m_trd); errs = errs + 1;
        end
        @(negedge clk); m_a={7'd115, 2'd3};
        @(posedge clk); #0.1;
        if (m_drd !== {8{32'hAAA3_0003}} || m_trd !== {18'h24444, 18'h23333, 18'h22222, 18'h21111}) begin
            $display("FAIL MTC16KB way3"); errs = errs + 1;
        end

        // DBC-16KB: Write beats on set 5 across all 4 ways ({3'd5, way, beat}), then lookup tag at {3'd5, 2'd0, 4'd0}!
        @(negedge clk); d_ce=1; d_we=1; d_a={3'd5, 2'd0, 4'd7};  d_dwd={8{32'hD007_0000}}; d_twd={4{24'h81_1111}}; d_twe=4'b0001;
        @(negedge clk); d_a={3'd5, 2'd1, 4'd15}; d_dwd={8{32'hD10F_1111}}; d_twd={4{24'hC2_2222}}; d_twe=4'b0010;
        @(negedge clk); d_a={3'd5, 2'd2, 4'd3};  d_dwd={8{32'hD203_2222}}; d_twd={4{24'h83_3333}}; d_twe=4'b0100;
        @(negedge clk); d_a={3'd5, 2'd3, 4'd12}; d_dwd={8{32'hD30C_3333}}; d_twd={4{24'hC4_4444}}; d_twe=4'b1000;
        @(negedge clk); d_we=0; d_twe=4'b0000; d_a={3'd5, 2'd1, 4'd15};
        @(posedge clk); #0.1;
        if (d_drd !== {8{32'hD10F_1111}} || d_trd !== {24'hC4_4444, 24'h83_3333, 24'hC2_2222, 24'h81_1111}) begin
            $display("FAIL DBC16KB: drd=%h trd=%h", d_drd, d_trd); errs = errs + 1;
        end

        // MBPF-512B: Exercise low/mid/high addresses of 2048 x 2b counter table
        @(negedge clk); f_ce=1; f_we=1; f_a=11'd0;    f_wd=2'b01;
        @(negedge clk); f_a=11'd1023; f_wd=2'b10;
        @(negedge clk); f_a=11'd2047; f_wd=2'b11;
        @(negedge clk); f_we=0; f_a=11'd0;
        @(posedge clk); #0.1; if (f_rd !== 2'b01) begin $display("FAIL MBPF 0"); errs = errs + 1; end
        @(negedge clk); f_a=11'd1023;
        @(posedge clk); #0.1; if (f_rd !== 2'b10) begin $display("FAIL MBPF 1023"); errs = errs + 1; end
        @(negedge clk); f_a=11'd2047;
        @(posedge clk); #0.1; if (f_rd !== 2'b11) begin $display("FAIL MBPF 2047"); errs = errs + 1; end

        if (errs == 0) $display("IVERILOG_DRAMCACHE_3_PASS");
        else $display("IVERILOG_DRAMCACHE_FAIL errs=%0d", errs);
        $finish;
    end
endmodule
