`timescale 1ps/1ps
module tb_gls_sdf;
  reg clk = 0;
  reg [7:0] a = 0, b = 0, c = 0;
  wire [7:0] sum_q;
  gls_csa_slice_gate dut (.clk(clk), .a(a), .b(b), .c(c), .sum_q(sum_q));

  integer i, errs = 0, seed = 12345;
  reg [7:0] exp_sum;

  initial begin
    $sdf_annotate("/home/matt/compression/fc_signoff/test/gls_sdf/gls_csa_slice_TT_0340_55C.sdf", tb_gls_sdf);
    #100;
    for (i = 0; i < 100; i = i + 1) begin
      a = $random(seed);
      b = $random(seed);
      c = $random(seed);
      exp_sum = a + b + c;
      #14500;
      clk = 1'b1;
      #14500;
      if (sum_q !== exp_sum) errs = errs + 1;
      clk = 1'b0;
    end
    $display("GLS_SDF_TT_0340_55C vectors=100 period_ps=29000 errs=%0d", errs);
    $finish;
  end
endmodule
