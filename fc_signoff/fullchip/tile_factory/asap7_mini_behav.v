`timescale 1ps/1ps
module TIELOx1_ASAP7_75t_R (output wire L); assign L = 1'b0; endmodule
module TIEHIx1_ASAP7_75t_R (output wire H); assign H = 1'b1; endmodule
module INVx1_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx2_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx4_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module INVx6_ASAP7_75t_R   (input wire A, output wire Y); assign Y = ~A; endmodule
module BUFx4_ASAP7_75t_R   (input wire A, output wire Y); assign Y = A; endmodule
module BUFx6f_ASAP7_75t_R  (input wire A, output wire Y); assign Y = A; endmodule
module AND2x2_ASAP7_75t_R  (input wire A, input wire B, output wire Y); assign Y = A & B; endmodule
module AND2x4_ASAP7_75t_R  (input wire A, input wire B, output wire Y); assign Y = A & B; endmodule
module OR2x6_ASAP7_75t_R   (input wire A, input wire B, output wire Y); assign Y = A | B; endmodule
module XOR2x2_ASAP7_75t_R  (input wire A, input wire B, output wire Y); assign Y = A ^ B; endmodule
module NOR2xp33_ASAP7_75t_R(input wire A, input wire B, output wire Y); assign Y = ~(A | B); endmodule
