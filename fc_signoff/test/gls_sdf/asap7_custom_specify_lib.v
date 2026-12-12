`timescale 1ps/1ps
module INV_SPEC (input wire A, output wire Y);
  assign Y = ~A;
  specify
    (A => Y) = (18, 18);
  endspecify
endmodule

module AND2_SPEC (input wire A, input wire B, output wire Y);
  assign Y = A & B;
  specify
    (A => Y) = (28, 28);
    (B => Y) = (28, 28);
  endspecify
endmodule

module XOR2_SPEC (input wire A, input wire B, output wire Y);
  assign Y = A ^ B;
  specify
    (A => Y) = (32, 32);
    (B => Y) = (32, 32);
  endspecify
endmodule

module FA24_1F_SPEC (input wire A, input wire B, input wire CI, output wire SN, output wire CON);
  assign SN  = ~(A ^ B ^ CI);
  assign CON = ~((A & B) | (B & CI) | (A & CI));
  specify
    (A  => SN)  = (48, 48);
    (B  => SN)  = (48, 48);
    (CI => SN)  = (48, 48);
    (A  => CON) = (44, 44);
    (B  => CON) = (44, 44);
    (CI => CON) = (44, 44);
  endspecify
endmodule

module TCFF_1F_DUAL_SPEC (input wire CLK, input wire D0, input wire D1, output reg Q0, output reg Q1);
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
  always @(posedge CLK) begin Q0 <= D0; Q1 <= D1; end
  specify
    (posedge CLK => (Q0 +: D0)) = (38, 38);
    (posedge CLK => (Q1 +: D1)) = (38, 38);
  endspecify
endmodule
