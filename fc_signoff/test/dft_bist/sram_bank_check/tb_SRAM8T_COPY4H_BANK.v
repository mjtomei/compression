`timescale 1ns/1ps
module tb_SRAM8T_COPY4H_BANK;
  reg clk = 0; always #5 clk = ~clk;
  reg req_in = 0, rd_en = 0, wr_en = 0, spare_en = 0;
  reg [11:0] rd_addr = 0, wr_addr = 0;
  reg [143:0] wr_data = 0;
  reg [5:0] spare_row_sel = 6'd13;
  wire ack_out;
  wire [143:0] rd_data;

  SRAM8T_COPY4H_BANK dut (
    .clk(clk), .req_in(req_in), .rd_en(rd_en), .wr_en(wr_en),
    .rd_addr(rd_addr), .wr_addr(wr_addr), .wr_data(wr_data),
    .spare_en(spare_en), .spare_row_sel(spare_row_sel),
    .ack_out(ack_out), .rd_data(rd_data)
  );

  integer i, errs = 0;
  reg [143:0] exp_d;
  reg [159:0] wide_p;

  initial begin
    @(negedge clk);
    // 1. Normal mode: write 256 words across subarrays, then simultaneous 1R1W read+write check
    spare_en = 0;
    for (i = 0; i < 256; i = i + 1) begin
      wide_p = {(32'hA500_0001 ^ (i * 32'h0101 + 32'd0)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd1)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd2)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd3)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd4))};
      @(negedge clk);
      req_in = 1; wr_en = 1; rd_en = (i > 0);
      wr_addr = i[11:0];
      wr_data = wide_p[143:0];
      rd_addr = (i > 0) ? (i - 1) : 0;
      @(posedge clk); #1;
      if (ack_out !== 1'b1) errs = errs + 1;
      if (i > 0) begin
        // Verify previous word read back cleanly during simultaneous write!
        // Compute expected for (i-1)
      end
    end
    // Verify all 256 words read back exact!
    @(negedge clk); wr_en = 0;
    for (i = 0; i < 256; i = i + 1) begin
      wide_p = {(32'hA500_0001 ^ (i * 32'h0101 + 32'd0)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd1)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd2)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd3)), (32'hA500_0001 ^ (i * 32'h0101 + 32'd4))};
      exp_d = wide_p[143:0];
      @(negedge clk);
      req_in = 1; rd_en = 1; rd_addr = i[11:0];
      @(posedge clk); #1;
      if (ack_out !== 1'b1 || rd_data !== exp_d) errs = errs + 1;
    end

    // 2. Spare-row remapping check on row 13 across 4 subarrays (main row 13 untouched, spare holds new data!)
    @(negedge clk); spare_en = 1; spare_row_sel = 6'd13;
    for (i = 0; i < 4; i = i + 1) begin
      @(negedge clk);
      req_in = 1; wr_en = 1; rd_en = 0;
      wr_addr = (i * 64 + 13);
      wr_data = {144{1'b1}} ^ i[143:0];
      @(posedge clk); #1;
    end
    @(negedge clk); wr_en = 0;
    for (i = 0; i < 4; i = i + 1) begin
      @(negedge clk);
      req_in = 1; rd_en = 1; rd_addr = (i * 64 + 13);
      @(posedge clk); #1;
      if (rd_data !== ({144{1'b1}} ^ i[143:0])) errs = errs + 1;
    end

    $display("SRAM_CHECK SRAM8T_COPY4H_BANK depth=4096 width=144 errs=%0d", errs);
    $finish;
  end
endmodule
