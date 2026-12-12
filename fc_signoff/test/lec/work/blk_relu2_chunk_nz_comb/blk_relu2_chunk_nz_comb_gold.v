module blk_relu2_chunk_nz_comb (
  input  wire [8*12-1:0] u_in_8,
  output wire [8*12-1:0] r2_out_8,
  output wire [7:0]      lane_nz,
  output wire            chunk_nz
);
  genvar i;
  generate
    for (i = 0; i < 8; i = i + 1) begin : g_l
      wire signed [11:0] u = u_in_8[i*12 +: 12];
      wire [7:0]  pos = u[11] ? 8'd0 : u[7:0];
      wire [15:0] sq  = pos * pos;
      assign r2_out_8[i*12 +: 12] = sq[15:4];
      assign lane_nz[i] = |pos;
    end
  endgenerate
  assign chunk_nz = |lane_nz;
endmodule
