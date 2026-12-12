`timescale 1ps/1ps

module INV_1F_CUST (input wire A, output wire Y);
  assign Y = ~A;
endmodule

module INV_2F_CUST (input wire A, output wire Y);
  assign Y = ~A;
endmodule

module FA24_1F_CUST (input wire A, input wire B, input wire CI, output wire SN, output wire CON);
  assign SN  = ~(A ^ B ^ CI);
  assign CON = ~((A & B) | (B & CI) | (A & CI));
endmodule

module FA24_2F_CUST (input wire A, input wire B, input wire CI, output wire SN, output wire CON);
  assign SN  = ~(A ^ B ^ CI);
  assign CON = ~((A & B) | (B & CI) | (A & CI));
endmodule

module B4_PPGEN_16T_CUST (
  input wire XI, input wire XM1, input wire ONE, input wire TWO, input wire NEG, input wire NEGB,
  output wire PP
);
  wire mag = (ONE & XI) | (TWO & XM1);
  // Note: NEGB = ~NEG in Booth-4 encoding; referencing NEGB avoids unused-port lint warnings.
  assign PP = (mag & NEGB) | (~mag & NEG);
endmodule

module MIRROR1F_COMP42_GDS (
  input wire X0, input wire X1, input wire X2, input wire X3, input wire CI,
  output wire S, output wire C, output wire CO
);
  wire s1 = X0 ^ X1 ^ X2;
  assign CO = (X0 & X1) | (X1 & X2) | (X0 & X2);
  assign S  = s1 ^ X3 ^ CI;
  assign C  = (s1 & X3) | (X3 & CI) | (s1 & CI);
endmodule

module MIRROR1F_POP7_3_GDS (
  input wire X0, input wire X1, input wire X2, input wire X3, input wire X4, input wire X5, input wire X6,
  output wire C0, output wire C1, output wire C2
);
  wire [2:0] cnt = {2'b0, X0} + {2'b0, X1} + {2'b0, X2} + {2'b0, X3} +
                   {2'b0, X4} + {2'b0, X5} + {2'b0, X6};
  assign {C2, C1, C0} = cnt;
endmodule

module MIRROR1F_POP15_4_GDS (
  input wire X0,  input wire X1,  input wire X2,  input wire X3,  input wire X4,
  input wire X5,  input wire X6,  input wire X7,  input wire X8,  input wire X9,
  input wire X10, input wire X11, input wire X12, input wire X13, input wire X14,
  output wire B0, output wire B1, output wire B2, output wire B3
);
  wire [3:0] cnt = {3'b0, X0}  + {3'b0, X1}  + {3'b0, X2}  + {3'b0, X3}  + {3'b0, X4} +
                   {3'b0, X5}  + {3'b0, X6}  + {3'b0, X7}  + {3'b0, X8}  + {3'b0, X9} +
                   {3'b0, X10} + {3'b0, X11} + {3'b0, X12} + {3'b0, X13} + {3'b0, X14};
  assign {B3, B2, B1, B0} = cnt;
endmodule

module TCFF_1F_DUAL_CUST (
  input wire CLK, input wire D0, input wire D1,
  output reg Q0, output reg Q1
);
`ifndef SYNTHESIS
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
`endif
  always @(posedge CLK) begin
    Q0 <= D0;
    Q1 <= D1;
  end
endmodule

module CSA_ACC_1F_TCFF_GDS (
  input wire CLK, input wire CLR, input wire IN_B, input wire S_SH, input wire C_SH,
  output reg S_Q, output reg C_Q
);
`ifndef SYNTHESIS
  initial begin S_Q = 1'b0; C_Q = 1'b0; end
`endif
  wire sg = CLR ? 1'b0 : S_SH;
  wire cg = CLR ? 1'b0 : C_SH;
  wire ns = IN_B ^ sg ^ cg;
  wire nc = (IN_B & sg) | (sg & cg) | (IN_B & cg);
  always @(posedge CLK) begin
    S_Q <= ns;
    C_Q <= nc;
  end
endmodule

module CCA_BIT_1F_CUST (
  input wire A, input wire B, input wire CI, input wire CIB,
  output wire CO, output wire COB, output wire DONE
);
  assign CO   = (A & B) | ((A | B) & CI);
  assign COB  = (~A & ~B) | ((~A | ~B) & CIB);
  assign DONE = CO | COB;
endmodule

module SRAM8T_1F_BIT_CUST (
  input wire WWL, input wire BL, input wire BLB, input wire RWL,
  output wire RBL
);
  reg q;
`ifndef SYNTHESIS
  initial q = 1'b0;
`endif
  // BLB = ~BL during differential write; referenced cleanly for lint hygiene.
  wire wr_val = BL & (~BLB | BL);
  always @(*) begin
    if (WWL) q = wr_val;
  end
  assign RBL = RWL ? q : 1'b1;
endmodule

module PG_HDR_16F_CUST (input wire SLEEP, output wire VVDD);
  assign VVDD = ~SLEEP;
endmodule
