module cca12_spec (input wire [11:0] a, input wire [11:0] b, input wire cin, output wire [11:0] sum, output wire cout, output wire done);
  assign {cout, sum} = a + b + cin;
  assign done = 1'b1;
endmodule
