module lags_csa_fold_comb (
  input  wire [8*12-1:0] s_in_8,
  input  wire [8*12-1:0] c_in_8,
  output wire [8*12-1:0] acc_out_8
);
  genvar r;
  generate
    for (r = 0; r < 8; r = r + 1) begin : g_r
      wire [11:0] si = s_in_8[r*12 +: 12];
      wire [11:0] ci = c_in_8[r*12 +: 12];
      wire [11:0] bk = 12'd90 + r[11:0];
      wire [11:0] cs_s  = si ^ ci ^ bk;
      wire [11:0] cs_cr = (si & ci) | (ci & bk) | (si & bk);
      wire [11:0] cs_c  = {cs_cr[10:0], 1'b0};
      assign acc_out_8[r*12 +: 12] = cs_s + cs_c;
    end
  endgenerate
endmodule
