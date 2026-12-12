`timescale 1ns/1ps
module tb_ROM_EMB_288;
  reg clk = 0; always #5 clk = ~clk;
  reg req_in = 0, rd_en = 0;
  reg [13:0] rd_addr = 0;
  wire ack_out;
  wire [71:0] rd_data;

  ROM_EMB_288 #(.ROM_HEX_FILE("/home/matt/compression/fc_signoff/sram/behav/ROM_EMB_288_image.hex")) dut (
    .clk(clk), .req_in(req_in), .rd_en(rd_en), .rd_addr(rd_addr),
    .ack_out(ack_out), .rd_data(rd_data)
  );

  reg [71:0] exp_rom [0:10440];
  integer a, errs = 0;
  initial begin
    $readmemh("/home/matt/compression/fc_signoff/test/dft_bist/sram_bank_check/exp_rom_emb_288.hex", exp_rom);
    for (a = 0; a < 10441; a = a + 1) begin
      @(negedge clk);
      req_in = 1; rd_en = 1; rd_addr = a[13:0];
      @(posedge clk); #1;
      if (ack_out !== 1'b1 || rd_data !== exp_rom[a]) errs = errs + 1;
    end
    $display("ROM_CHECK ROM_EMB_288 words=10441 bits=751752 errs=%0d", errs);
    $finish;
  end
endmodule
