module wallace15_spec (input wire [14:0] x, output wire [3:0] cnt);
  wire b0, b1, b2, b3;
  MIRROR1F_POP15_4_GDS u_p15 (
    .X0(x[0]), .X1(x[1]), .X2(x[2]), .X3(x[3]), .X4(x[4]),
    .X5(x[5]), .X6(x[6]), .X7(x[7]), .X8(x[8]), .X9(x[9]),
    .X10(x[10]), .X11(x[11]), .X12(x[12]), .X13(x[13]), .X14(x[14]),
    .B0(b0), .B1(b1), .B2(b2), .B3(b3)
  );
  assign cnt = {b3, b2, b1, b0};
endmodule
