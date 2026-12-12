module comp42_spec (input wire x0, x1, x2, x3, ci, output wire [2:0] total);
  assign total = {2'b0,x0} + {2'b0,x1} + {2'b0,x2} + {2'b0,x3} + {2'b0,ci};
endmodule
