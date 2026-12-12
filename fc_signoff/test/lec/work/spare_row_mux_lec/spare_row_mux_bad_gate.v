module spare_row_mux_lec (
  input  wire       spare0_en,
  input  wire       spare1_en,
  input  wire [8:0] spare0_addr,
  input  wire [8:0] spare1_addr,
  input  wire [8:0] req_addr,
  output wire [1:0] hit_sel,
  output wire       remapped
);
  wire h0 = spare0_en & (req_addr == spare0_addr);
  wire h1 = (~h0) & spare1_en & (req_addr == spare1_addr);
  assign hit_sel  = {h1, h0};
  assign remapped = h0 ^ (~h1);
endmodule
