module comp42_spec (input wire x0, x1, x2, x3, ci, output wire [2:0] total);
  wire s, c, co;
  MIRROR1F_COMP42_GDS u_c42 (.X0(x0), .X1(x1), .X2(x2), .X3(x3), .CI(ci), .S(s), .C(c), .CO(co));
  wire sn, con, s1, c1;
  FA24_1F_CUST u_fa (.A(c), .B(co), .CI(1'b0), .SN(sn), .CON(con));
  INV_1F_CUST u_i0 (.A(sn), .Y(s1));
  INV_1F_CUST u_i1 (.A(con), .Y(c1));
  assign total = {c1, s1, s};
endmodule
