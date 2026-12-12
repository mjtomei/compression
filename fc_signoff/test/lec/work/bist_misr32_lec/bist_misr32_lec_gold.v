module bist_misr32_lec (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        en,
  input  wire [31:0] data_in,
  output reg  [31:0] sig
);
  wire fb = sig[31] ^ sig[21] ^ sig[1] ^ sig[0];
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) sig <= 32'hACE1_2032;
    else if (en) sig <= {sig[30:0], fb} ^ data_in;
  end
endmodule
