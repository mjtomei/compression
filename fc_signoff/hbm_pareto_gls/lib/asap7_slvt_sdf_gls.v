`timescale 1ns/1ps
// Auto-generated Official ASAP7 7nm SLVT/RVT + Custom Cell SDF-GLS Library
// Compatible with iverilog -g2012 -gspecify -ginterconnect + OpenSTA IEEE 1497 SDF 3.0


module TIEHIx1_ASAP7_75t_SL (output wire H);
  assign H = 1'b1;
endmodule

module TIELOx1_ASAP7_75t_SL (output wire L);
  assign L = 1'b0;
endmodule

// Official ASAP7 DFFASRHQNx1: active-low RESETN (Q=0 -> QN=1), active-low SETN (Q=1 -> QN=0), posedge CLK (QN <= ~D)
// Explicit 1'bx initialization at t=0 + real $setup/$hold/$recovery/$removal -> notifier X-injection!
module DFFASRHQNx1_ASAP7_75t_SL (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (SETN === 1'b0)        QN <= 1'b0;
    else if (RESETN === 1'b0) QN <= 1'b1;
    else if (SETN === 1'b1 && RESETN === 1'b1) QN <= ~D;
    else                      QN <= 1'bx;
  end
  always @(notifier) begin
    if ($time > 0 && RESETN === 1'b1 && SETN === 1'b1)
      QN <= 1'bx;
  end
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    (negedge RESETN => (QN +: 1'b1)) = (0, 0);
    (negedge SETN => (QN +: 1'b0)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
    $recovery(posedge RESETN, posedge CLK, 0, notifier);
    $removal(posedge RESETN, posedge CLK, 0, notifier);
    $recovery(posedge SETN, posedge CLK, 0, notifier);
    $removal(posedge SETN, posedge CLK, 0, notifier);
  endspecify
endmodule

module DFFASRHQNx2_ASAP7_75t_SL (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (SETN === 1'b0)        QN <= 1'b0;
    else if (RESETN === 1'b0) QN <= 1'b1;
    else if (SETN === 1'b1 && RESETN === 1'b1) QN <= ~D;
    else                      QN <= 1'bx;
  end
  always @(notifier) begin
    if ($time > 0 && RESETN === 1'b1 && SETN === 1'b1)
      QN <= 1'bx;
  end
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    (negedge RESETN => (QN +: 1'b1)) = (0, 0);
    (negedge SETN => (QN +: 1'b0)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
    $recovery(posedge RESETN, posedge CLK, 0, notifier);
    $removal(posedge RESETN, posedge CLK, 0, notifier);
    $recovery(posedge SETN, posedge CLK, 0, notifier);
    $removal(posedge SETN, posedge CLK, 0, notifier);
  endspecify
endmodule

// Unreset pipeline flops: EXPLICIT 1'bx at t=0 (strict X-prop!) + live $setup/$hold X-injection!
module DFFHQNx1_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFHQNx2_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFHQNx3_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFLQNx1_ASAP7_75t_SL (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(negedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (negedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, negedge CLK, 0, notifier);
    $setup(negedge D, negedge CLK, 0, notifier);
    $hold(negedge CLK, posedge D, 0, notifier);
    $hold(negedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module ICGx1_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx2_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx2p67DC_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx3_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx4DC_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx4_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx5_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx5p33DC_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx6p67DC_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx8DC_ASAP7_75t_SL (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule


module TIEHIx1_ASAP7_75t_R (output wire H);
  assign H = 1'b1;
endmodule

module TIELOx1_ASAP7_75t_R (output wire L);
  assign L = 1'b0;
endmodule

// Official ASAP7 DFFASRHQNx1: active-low RESETN (Q=0 -> QN=1), active-low SETN (Q=1 -> QN=0), posedge CLK (QN <= ~D)
// Explicit 1'bx initialization at t=0 + real $setup/$hold/$recovery/$removal -> notifier X-injection!
module DFFASRHQNx1_ASAP7_75t_R (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (SETN === 1'b0)        QN <= 1'b0;
    else if (RESETN === 1'b0) QN <= 1'b1;
    else if (SETN === 1'b1 && RESETN === 1'b1) QN <= ~D;
    else                      QN <= 1'bx;
  end
  always @(notifier) begin
    if ($time > 0 && RESETN === 1'b1 && SETN === 1'b1)
      QN <= 1'bx;
  end
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    (negedge RESETN => (QN +: 1'b1)) = (0, 0);
    (negedge SETN => (QN +: 1'b0)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
    $recovery(posedge RESETN, posedge CLK, 0, notifier);
    $removal(posedge RESETN, posedge CLK, 0, notifier);
    $recovery(posedge SETN, posedge CLK, 0, notifier);
    $removal(posedge SETN, posedge CLK, 0, notifier);
  endspecify
endmodule

module DFFASRHQNx2_ASAP7_75t_R (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (SETN === 1'b0)        QN <= 1'b0;
    else if (RESETN === 1'b0) QN <= 1'b1;
    else if (SETN === 1'b1 && RESETN === 1'b1) QN <= ~D;
    else                      QN <= 1'bx;
  end
  always @(notifier) begin
    if ($time > 0 && RESETN === 1'b1 && SETN === 1'b1)
      QN <= 1'bx;
  end
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    (negedge RESETN => (QN +: 1'b1)) = (0, 0);
    (negedge SETN => (QN +: 1'b0)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
    $recovery(posedge RESETN, posedge CLK, 0, notifier);
    $removal(posedge RESETN, posedge CLK, 0, notifier);
    $recovery(posedge SETN, posedge CLK, 0, notifier);
    $removal(posedge SETN, posedge CLK, 0, notifier);
  endspecify
endmodule

// Unreset pipeline flops: EXPLICIT 1'bx at t=0 (strict X-prop!) + live $setup/$hold X-injection!
module DFFHQNx1_ASAP7_75t_R (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFHQNx2_ASAP7_75t_R (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFHQNx3_ASAP7_75t_R (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFLQNx1_ASAP7_75t_R (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(negedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (negedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, negedge CLK, 0, notifier);
    $setup(negedge D, negedge CLK, 0, notifier);
    $hold(negedge CLK, posedge D, 0, notifier);
    $hold(negedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module ICGx1_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx2_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx2p67DC_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx3_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx4DC_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx4_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx5_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx5p33DC_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx6p67DC_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx8DC_ASAP7_75t_R (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule


module TIEHIx1_ASAP7_75t_L (output wire H);
  assign H = 1'b1;
endmodule

module TIELOx1_ASAP7_75t_L (output wire L);
  assign L = 1'b0;
endmodule

// Official ASAP7 DFFASRHQNx1: active-low RESETN (Q=0 -> QN=1), active-low SETN (Q=1 -> QN=0), posedge CLK (QN <= ~D)
// Explicit 1'bx initialization at t=0 + real $setup/$hold/$recovery/$removal -> notifier X-injection!
module DFFASRHQNx1_ASAP7_75t_L (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (SETN === 1'b0)        QN <= 1'b0;
    else if (RESETN === 1'b0) QN <= 1'b1;
    else if (SETN === 1'b1 && RESETN === 1'b1) QN <= ~D;
    else                      QN <= 1'bx;
  end
  always @(notifier) begin
    if ($time > 0 && RESETN === 1'b1 && SETN === 1'b1)
      QN <= 1'bx;
  end
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    (negedge RESETN => (QN +: 1'b1)) = (0, 0);
    (negedge SETN => (QN +: 1'b0)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
    $recovery(posedge RESETN, posedge CLK, 0, notifier);
    $removal(posedge RESETN, posedge CLK, 0, notifier);
    $recovery(posedge SETN, posedge CLK, 0, notifier);
    $removal(posedge SETN, posedge CLK, 0, notifier);
  endspecify
endmodule

module DFFASRHQNx2_ASAP7_75t_L (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (SETN === 1'b0)        QN <= 1'b0;
    else if (RESETN === 1'b0) QN <= 1'b1;
    else if (SETN === 1'b1 && RESETN === 1'b1) QN <= ~D;
    else                      QN <= 1'bx;
  end
  always @(notifier) begin
    if ($time > 0 && RESETN === 1'b1 && SETN === 1'b1)
      QN <= 1'bx;
  end
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    (negedge RESETN => (QN +: 1'b1)) = (0, 0);
    (negedge SETN => (QN +: 1'b0)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
    $recovery(posedge RESETN, posedge CLK, 0, notifier);
    $removal(posedge RESETN, posedge CLK, 0, notifier);
    $recovery(posedge SETN, posedge CLK, 0, notifier);
    $removal(posedge SETN, posedge CLK, 0, notifier);
  endspecify
endmodule

// Unreset pipeline flops: EXPLICIT 1'bx at t=0 (strict X-prop!) + live $setup/$hold X-injection!
module DFFHQNx1_ASAP7_75t_L (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFHQNx2_ASAP7_75t_L (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFHQNx3_ASAP7_75t_L (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(posedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (posedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, posedge CLK, 0, notifier);
    $setup(negedge D, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge D, 0, notifier);
    $hold(posedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module DFFLQNx1_ASAP7_75t_L (output reg QN, input wire D, input wire CLK);
  reg notifier = 1'b0;
  initial QN = 1'bx;
  always @(negedge CLK) QN <= ~D;
  always @(notifier) if ($time > 0) QN <= 1'bx;
  specify
    (negedge CLK => (QN -: D)) = (0, 0);
    $setup(posedge D, negedge CLK, 0, notifier);
    $setup(negedge D, negedge CLK, 0, notifier);
    $hold(negedge CLK, posedge D, 0, notifier);
    $hold(negedge CLK, negedge D, 0, notifier);
  endspecify
endmodule

module ICGx1_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx2_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx2p67DC_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx3_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx4DC_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx4_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx5_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx5p33DC_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx6p67DC_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule

module ICGx8DC_ASAP7_75t_L (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  reg notifier;
  always @(*) if (!CLK) en_lat = ENA | SE;
  always @(notifier) en_lat <= 1'bx;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
    $setup(posedge ENA, posedge CLK, 0, notifier);
    $setup(negedge ENA, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge ENA, 0, notifier);
    $hold(posedge CLK, negedge ENA, 0, notifier);
    $setup(posedge SE, posedge CLK, 0, notifier);
    $setup(negedge SE, posedge CLK, 0, notifier);
    $hold(posedge CLK, posedge SE, 0, notifier);
    $hold(posedge CLK, negedge SE, 0, notifier);
  endspecify
endmodule


//==============================================================================
// Custom 7nm Cells (Pessimistic 4-State + Full Specify IOPATH & $setup/$hold)
// STRICT X-PROP: TCFF_1F_QUAD_CUST starts at explicit 1'bx on Q0..Q3 at t=0!
//==============================================================================
module INV_1F_CUST (output wire Y, input wire A);
  not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INV_2F_CUST (output wire Y, input wire A);
  not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module FA24_1F_CUST (input wire A, input wire B, input wire CI, output wire SN, output wire CON);
  wire ab_x, s0, ab_a, bc_a, ac_a, co0;
  xor (ab_x, A, B);
  xor (s0, ab_x, CI);
  not (SN, s0);
  and (ab_a, A, B);
  and (bc_a, B, CI);
  and (ac_a, A, CI);
  or  (co0, ab_a, bc_a, ac_a);
  not (CON, co0);
  specify
    (A  => SN)  = (0, 0);
    (B  => SN)  = (0, 0);
    (CI => SN)  = (0, 0);
    (A  => CON) = (0, 0);
    (B  => CON) = (0, 0);
    (CI => CON) = (0, 0);
  endspecify
endmodule

module FA24_2F_CUST (input wire A, input wire B, input wire CI, output wire SN, output wire CON);
  wire ab_x, s0, ab_a, bc_a, ac_a, co0;
  xor (ab_x, A, B);
  xor (s0, ab_x, CI);
  not (SN, s0);
  and (ab_a, A, B);
  and (bc_a, B, CI);
  and (ac_a, A, CI);
  or  (co0, ab_a, bc_a, ac_a);
  not (CON, co0);
  specify
    (A  => SN)  = (0, 0);
    (B  => SN)  = (0, 0);
    (CI => SN)  = (0, 0);
    (A  => CON) = (0, 0);
    (B  => CON) = (0, 0);
    (CI => CON) = (0, 0);
  endspecify
endmodule

module MIRROR1F_COMP42_GDS (input wire X0, input wire X1, input wire X2, input wire X3, input wire CI, output wire S, output wire C, output wire CO);
  wire s1, ab_a, bc_a, ac_a, p1, p2, p3;
  xor (s1, X0, X1, X2);
  and (ab_a, X0, X1);
  and (bc_a, X1, X2);
  and (ac_a, X0, X2);
  or  (CO, ab_a, bc_a, ac_a);
  xor (S, s1, X3, CI);
  and (p1, s1, X3);
  and (p2, X3, CI);
  and (p3, s1, CI);
  or  (C, p1, p2, p3);
  specify
    (X0 => S)  = (0, 0); (X0 => C)  = (0, 0); (X0 => CO) = (0, 0);
    (X1 => S)  = (0, 0); (X1 => C)  = (0, 0); (X1 => CO) = (0, 0);
    (X2 => S)  = (0, 0); (X2 => C)  = (0, 0); (X2 => CO) = (0, 0);
    (X3 => S)  = (0, 0); (X3 => C)  = (0, 0); (X3 => CO) = (0, 0);
    (CI => S)  = (0, 0); (CI => C)  = (0, 0); (CI => CO) = (0, 0);
  endspecify
endmodule

module MIRROR1F_POP7_3_GDS (
  input wire X0, input wire X1, input wire X2, input wire X3,
  input wire X4, input wire X5, input wire X6,
  output wire C0, output wire C1, output wire C2
);
  // Gate-level 4-state pessimistic 7:3 popcount (exact X propagation on any X input!)
  wire sa, ca, sb, cb, s1, c1, c2a;
  // FA(X0, X1, X2) -> (sa, ca)
  wire a01, a12, a02;
  xor (sa, X0, X1, X2);
  and (a01, X0, X1); and (a12, X1, X2); and (a02, X0, X2);
  or  (ca, a01, a12, a02);
  // FA(X3, X4, X5) -> (sb, cb)
  wire b34, b45, b35;
  xor (sb, X3, X4, X5);
  and (b34, X3, X4); and (b45, X4, X5); and (b35, X3, X5);
  or  (cb, b34, b45, b35);
  // FA(sa, sb, X6) -> (C0, c1)
  wire d01, d12, d02;
  xor (C0, sa, sb, X6);
  and (d01, sa, sb); and (d12, sb, X6); and (d02, sa, X6);
  or  (c1, d01, d12, d02);
  // FA(ca, cb, c1) -> (C1, C2)
  wire e01, e12, e02;
  xor (C1, ca, cb, c1);
  and (e01, ca, cb); and (e12, cb, c1); and (e02, ca, c1);
  or  (C2, e01, e12, e02);
  specify
    (X0 => C0) = (0, 0); (X0 => C1) = (0, 0); (X0 => C2) = (0, 0);
    (X1 => C0) = (0, 0); (X1 => C1) = (0, 0); (X1 => C2) = (0, 0);
    (X2 => C0) = (0, 0); (X2 => C1) = (0, 0); (X2 => C2) = (0, 0);
    (X3 => C0) = (0, 0); (X3 => C1) = (0, 0); (X3 => C2) = (0, 0);
    (X4 => C0) = (0, 0); (X4 => C1) = (0, 0); (X4 => C2) = (0, 0);
    (X5 => C0) = (0, 0); (X5 => C1) = (0, 0); (X5 => C2) = (0, 0);
    (X6 => C0) = (0, 0); (X6 => C1) = (0, 0); (X6 => C2) = (0, 0);
  endspecify
endmodule

module TCFF_1F_QUAD_CUST (
  input wire CLK,
  input wire D0, input wire D1, input wire D2, input wire D3,
  output reg Q0, output reg Q1, output reg Q2, output reg Q3
);
  reg n0 = 1'b0, n1 = 1'b0, n2 = 1'b0, n3 = 1'b0;
  // STRICT X-PROP: explicitly uninitialized (1'bx) at t=0!
  initial begin
    Q0 = 1'bx; Q1 = 1'bx; Q2 = 1'bx; Q3 = 1'bx;
  end
  always @(posedge CLK) begin
    Q0 <= D0; Q1 <= D1; Q2 <= D2; Q3 <= D3;
  end
  always @(n0) if ($time > 0) Q0 <= 1'bx;
  always @(n1) if ($time > 0) Q1 <= 1'bx;
  always @(n2) if ($time > 0) Q2 <= 1'bx;
  always @(n3) if ($time > 0) Q3 <= 1'bx;
  specify
    (posedge CLK => (Q0 +: D0)) = (0, 0);
    (posedge CLK => (Q1 +: D1)) = (0, 0);
    (posedge CLK => (Q2 +: D2)) = (0, 0);
    (posedge CLK => (Q3 +: D3)) = (0, 0);
    $setup(posedge D0, posedge CLK, 0, n0); $setup(negedge D0, posedge CLK, 0, n0);
    $hold(posedge CLK, posedge D0, 0, n0);  $hold(posedge CLK, negedge D0, 0, n0);
    $setup(posedge D1, posedge CLK, 0, n1); $setup(negedge D1, posedge CLK, 0, n1);
    $hold(posedge CLK, posedge D1, 0, n1);  $hold(posedge CLK, negedge D1, 0, n1);
    $setup(posedge D2, posedge CLK, 0, n2); $setup(negedge D2, posedge CLK, 0, n2);
    $hold(posedge CLK, posedge D2, 0, n2);  $hold(posedge CLK, negedge D2, 0, n2);
    $setup(posedge D3, posedge CLK, 0, n3); $setup(negedge D3, posedge CLK, 0, n3);
    $hold(posedge CLK, posedge D3, 0, n3);  $hold(posedge CLK, negedge D3, 0, n3);
  endspecify
endmodule

module A2O1A1Ixp33_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module A2O1A1Ixp33_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module A2O1A1O1Ixp25_ASAP7_75t_SL (Y, A1, A2, B, C, D);
output Y;
	input A1, A2, B, C, D;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, D__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (D__bar, D);
	not (C__bar, C);
	and (int_fwire_0, C__bar, D__bar);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar, D__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar, D__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module A2O1A1O1Ixp25_ASAP7_75t_R (Y, A1, A2, B, C, D);
output Y;
	input A1, A2, B, C, D;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, D__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (D__bar, D);
	not (C__bar, C);
	and (int_fwire_0, C__bar, D__bar);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar, D__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar, D__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module AND2x2_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AND2x2_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AND2x4_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AND2x4_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AND2x6_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AND2x6_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AND3x1_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AND3x1_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AND3x2_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AND3x2_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AND3x4_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AND3x4_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AND4x1_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	and (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module AND4x1_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	and (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module AND4x2_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	and (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module AND4x2_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	and (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module AND5x1_ASAP7_75t_SL (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	and (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module AND5x1_ASAP7_75t_R (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	and (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module AND5x2_ASAP7_75t_SL (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	and (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module AND5x2_ASAP7_75t_R (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	and (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module AO211x2_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO211x2_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO21x1_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AO21x1_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AO21x2_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AO21x2_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AO221x1_ASAP7_75t_SL (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO221x1_ASAP7_75t_R (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO221x2_ASAP7_75t_SL (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO221x2_ASAP7_75t_R (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO222x2_ASAP7_75t_SL (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2);
	and (int_fwire_2, A1, A2);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO222x2_ASAP7_75t_R (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2);
	and (int_fwire_2, A1, A2);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO22x1_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO22x1_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO22x2_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO22x2_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO31x2_ASAP7_75t_SL (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2, A3);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AO31x2_ASAP7_75t_R (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2, A3);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AO322x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO322x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO32x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO32x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO32x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO32x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AO331x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C);
output Y;
	input A1, A2, A3, B1, B2, B3, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO331x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C);
output Y;
	input A1, A2, A3, B1, B2, B3, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO331x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C);
output Y;
	input A1, A2, A3, B1, B2, B3, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO331x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C);
output Y;
	input A1, A2, A3, B1, B2, B3, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AO332x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO332x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO332x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO332x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AO333x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2, C3);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module AO333x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2, C3);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module AO333x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2, C3);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module AO333x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2, C3);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module AO33x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module AO33x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module AOI211x1_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI211x1_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI211xp5_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI211xp5_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI21x1_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI21x1_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI21xp33_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI21xp33_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI21xp5_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI21xp5_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI221x1_ASAP7_75t_SL (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar, C__bar);
	and (int_fwire_3, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI221x1_ASAP7_75t_R (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar, C__bar);
	and (int_fwire_3, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI221xp5_ASAP7_75t_SL (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar, C__bar);
	and (int_fwire_3, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI221xp5_ASAP7_75t_R (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar, C__bar);
	and (int_fwire_3, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI222xp33_ASAP7_75t_SL (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C1__bar, C2__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7;

	not (C2__bar, C2);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A2__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A2__bar, B1__bar, C2__bar);
	and (int_fwire_3, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar, C2__bar);
	and (int_fwire_5, A1__bar, B2__bar, C1__bar);
	and (int_fwire_6, A1__bar, B1__bar, C2__bar);
	and (int_fwire_7, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AOI222xp33_ASAP7_75t_R (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C1__bar, C2__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7;

	not (C2__bar, C2);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A2__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A2__bar, B1__bar, C2__bar);
	and (int_fwire_3, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar, C2__bar);
	and (int_fwire_5, A1__bar, B2__bar, C1__bar);
	and (int_fwire_6, A1__bar, B1__bar, C2__bar);
	and (int_fwire_7, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AOI22x1_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI22x1_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI22xp33_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI22xp33_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI22xp5_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI22xp5_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI311xp33_ASAP7_75t_SL (Y, A1, A2, A3, B, C);
output Y;
	input A1, A2, A3, B, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (C__bar, C);
	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar, C__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI311xp33_ASAP7_75t_R (Y, A1, A2, A3, B, C);
output Y;
	input A1, A2, A3, B, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (C__bar, C);
	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar, C__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI31xp33_ASAP7_75t_SL (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI31xp33_ASAP7_75t_R (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI31xp67_ASAP7_75t_SL (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI31xp67_ASAP7_75t_R (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module AOI321xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, C);
output Y;
	input A1, A2, A3, B1, B2, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A3__bar, B1__bar, C__bar);
	not (A2__bar, A2);
	and (int_fwire_2, A2__bar, B2__bar, C__bar);
	and (int_fwire_3, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar, C__bar);
	and (int_fwire_5, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI321xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, C);
output Y;
	input A1, A2, A3, B1, B2, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A3__bar, B1__bar, C__bar);
	not (A2__bar, A2);
	and (int_fwire_2, A2__bar, B2__bar, C__bar);
	and (int_fwire_3, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar, C__bar);
	and (int_fwire_5, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module AOI322xp5_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C1__bar;
	wire C2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3, int_fwire_4;
	wire int_fwire_5, int_fwire_6, int_fwire_7;
	wire int_fwire_8, int_fwire_9, int_fwire_10;
	wire int_fwire_11;

	not (C2__bar, C2);
	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar, C2__bar);
	and (int_fwire_3, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_4, A2__bar, B2__bar, C2__bar);
	and (int_fwire_5, A2__bar, B2__bar, C1__bar);
	and (int_fwire_6, A2__bar, B1__bar, C2__bar);
	and (int_fwire_7, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_8, A1__bar, B2__bar, C2__bar);
	and (int_fwire_9, A1__bar, B2__bar, C1__bar);
	and (int_fwire_10, A1__bar, B1__bar, C2__bar);
	and (int_fwire_11, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AOI322xp5_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C1__bar;
	wire C2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3, int_fwire_4;
	wire int_fwire_5, int_fwire_6, int_fwire_7;
	wire int_fwire_8, int_fwire_9, int_fwire_10;
	wire int_fwire_11;

	not (C2__bar, C2);
	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar, C2__bar);
	and (int_fwire_3, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_4, A2__bar, B2__bar, C2__bar);
	and (int_fwire_5, A2__bar, B2__bar, C1__bar);
	and (int_fwire_6, A2__bar, B1__bar, C2__bar);
	and (int_fwire_7, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_8, A1__bar, B2__bar, C2__bar);
	and (int_fwire_9, A1__bar, B2__bar, C1__bar);
	and (int_fwire_10, A1__bar, B1__bar, C2__bar);
	and (int_fwire_11, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AOI32xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;
	wire int_fwire_4, int_fwire_5;

	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A3__bar, B1__bar);
	not (A2__bar, A2);
	and (int_fwire_2, A2__bar, B2__bar);
	and (int_fwire_3, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar);
	and (int_fwire_5, A1__bar, B1__bar);
	or (Y, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI32xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;
	wire int_fwire_4, int_fwire_5;

	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A3__bar, B1__bar);
	not (A2__bar, A2);
	and (int_fwire_2, A2__bar, B2__bar);
	and (int_fwire_3, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar);
	and (int_fwire_5, A1__bar, B1__bar);
	or (Y, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module AOI331xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3, int_fwire_4;
	wire int_fwire_5, int_fwire_6, int_fwire_7;
	wire int_fwire_8;

	not (C1__bar, C1);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_1, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_3, A2__bar, B3__bar, C1__bar);
	and (int_fwire_4, A2__bar, B2__bar, C1__bar);
	and (int_fwire_5, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_6, A1__bar, B3__bar, C1__bar);
	and (int_fwire_7, A1__bar, B2__bar, C1__bar);
	and (int_fwire_8, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module AOI331xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3, int_fwire_4;
	wire int_fwire_5, int_fwire_6, int_fwire_7;
	wire int_fwire_8;

	not (C1__bar, C1);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_1, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_3, A2__bar, B3__bar, C1__bar);
	and (int_fwire_4, A2__bar, B2__bar, C1__bar);
	and (int_fwire_5, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_6, A1__bar, B3__bar, C1__bar);
	and (int_fwire_7, A1__bar, B2__bar, C1__bar);
	and (int_fwire_8, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module AOI332xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;
	wire int_fwire_4, int_fwire_5, int_fwire_6;
	wire int_fwire_7, int_fwire_8, int_fwire_9;
	wire int_fwire_10, int_fwire_11, int_fwire_12;
	wire int_fwire_13, int_fwire_14, int_fwire_15;
	wire int_fwire_16, int_fwire_17;

	not (C2__bar, C2);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_2, A3__bar, B2__bar, C2__bar);
	and (int_fwire_3, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_4, A3__bar, B1__bar, C2__bar);
	and (int_fwire_5, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_6, A2__bar, B3__bar, C2__bar);
	and (int_fwire_7, A2__bar, B3__bar, C1__bar);
	and (int_fwire_8, A2__bar, B2__bar, C2__bar);
	and (int_fwire_9, A2__bar, B2__bar, C1__bar);
	and (int_fwire_10, A2__bar, B1__bar, C2__bar);
	and (int_fwire_11, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_12, A1__bar, B3__bar, C2__bar);
	and (int_fwire_13, A1__bar, B3__bar, C1__bar);
	and (int_fwire_14, A1__bar, B2__bar, C2__bar);
	and (int_fwire_15, A1__bar, B2__bar, C1__bar);
	and (int_fwire_16, A1__bar, B1__bar, C2__bar);
	and (int_fwire_17, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AOI332xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;
	wire int_fwire_4, int_fwire_5, int_fwire_6;
	wire int_fwire_7, int_fwire_8, int_fwire_9;
	wire int_fwire_10, int_fwire_11, int_fwire_12;
	wire int_fwire_13, int_fwire_14, int_fwire_15;
	wire int_fwire_16, int_fwire_17;

	not (C2__bar, C2);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_2, A3__bar, B2__bar, C2__bar);
	and (int_fwire_3, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_4, A3__bar, B1__bar, C2__bar);
	and (int_fwire_5, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_6, A2__bar, B3__bar, C2__bar);
	and (int_fwire_7, A2__bar, B3__bar, C1__bar);
	and (int_fwire_8, A2__bar, B2__bar, C2__bar);
	and (int_fwire_9, A2__bar, B2__bar, C1__bar);
	and (int_fwire_10, A2__bar, B1__bar, C2__bar);
	and (int_fwire_11, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_12, A1__bar, B3__bar, C2__bar);
	and (int_fwire_13, A1__bar, B3__bar, C1__bar);
	and (int_fwire_14, A1__bar, B2__bar, C2__bar);
	and (int_fwire_15, A1__bar, B2__bar, C1__bar);
	and (int_fwire_16, A1__bar, B1__bar, C2__bar);
	and (int_fwire_17, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module AOI333xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, C3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	not (C3__bar, C3);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C3__bar);
	not (C2__bar, C2);
	and (int_fwire_1, A3__bar, B3__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_2, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_3, A3__bar, B2__bar, C3__bar);
	and (int_fwire_4, A3__bar, B2__bar, C2__bar);
	and (int_fwire_5, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_6, A3__bar, B1__bar, C3__bar);
	and (int_fwire_7, A3__bar, B1__bar, C2__bar);
	and (int_fwire_8, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_9, A2__bar, B3__bar, C3__bar);
	and (int_fwire_10, A2__bar, B3__bar, C2__bar);
	and (int_fwire_11, A2__bar, B3__bar, C1__bar);
	and (int_fwire_12, A2__bar, B2__bar, C3__bar);
	and (int_fwire_13, A2__bar, B2__bar, C2__bar);
	and (int_fwire_14, A2__bar, B2__bar, C1__bar);
	and (int_fwire_15, A2__bar, B1__bar, C3__bar);
	and (int_fwire_16, A2__bar, B1__bar, C2__bar);
	and (int_fwire_17, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_18, A1__bar, B3__bar, C3__bar);
	and (int_fwire_19, A1__bar, B3__bar, C2__bar);
	and (int_fwire_20, A1__bar, B3__bar, C1__bar);
	and (int_fwire_21, A1__bar, B2__bar, C3__bar);
	and (int_fwire_22, A1__bar, B2__bar, C2__bar);
	and (int_fwire_23, A1__bar, B2__bar, C1__bar);
	and (int_fwire_24, A1__bar, B1__bar, C3__bar);
	and (int_fwire_25, A1__bar, B1__bar, C2__bar);
	and (int_fwire_26, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module AOI333xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, C3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	not (C3__bar, C3);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C3__bar);
	not (C2__bar, C2);
	and (int_fwire_1, A3__bar, B3__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_2, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_3, A3__bar, B2__bar, C3__bar);
	and (int_fwire_4, A3__bar, B2__bar, C2__bar);
	and (int_fwire_5, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_6, A3__bar, B1__bar, C3__bar);
	and (int_fwire_7, A3__bar, B1__bar, C2__bar);
	and (int_fwire_8, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_9, A2__bar, B3__bar, C3__bar);
	and (int_fwire_10, A2__bar, B3__bar, C2__bar);
	and (int_fwire_11, A2__bar, B3__bar, C1__bar);
	and (int_fwire_12, A2__bar, B2__bar, C3__bar);
	and (int_fwire_13, A2__bar, B2__bar, C2__bar);
	and (int_fwire_14, A2__bar, B2__bar, C1__bar);
	and (int_fwire_15, A2__bar, B1__bar, C3__bar);
	and (int_fwire_16, A2__bar, B1__bar, C2__bar);
	and (int_fwire_17, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_18, A1__bar, B3__bar, C3__bar);
	and (int_fwire_19, A1__bar, B3__bar, C2__bar);
	and (int_fwire_20, A1__bar, B3__bar, C1__bar);
	and (int_fwire_21, A1__bar, B2__bar, C3__bar);
	and (int_fwire_22, A1__bar, B2__bar, C2__bar);
	and (int_fwire_23, A1__bar, B2__bar, C1__bar);
	and (int_fwire_24, A1__bar, B1__bar, C3__bar);
	and (int_fwire_25, A1__bar, B1__bar, C2__bar);
	and (int_fwire_26, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module AOI33xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar);
	not (B2__bar, B2);
	and (int_fwire_1, A3__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar);
	not (A2__bar, A2);
	and (int_fwire_3, A2__bar, B3__bar);
	and (int_fwire_4, A2__bar, B2__bar);
	and (int_fwire_5, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_6, A1__bar, B3__bar);
	and (int_fwire_7, A1__bar, B2__bar);
	and (int_fwire_8, A1__bar, B1__bar);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module AOI33xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar);
	not (B2__bar, B2);
	and (int_fwire_1, A3__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar);
	not (A2__bar, A2);
	and (int_fwire_3, A2__bar, B3__bar);
	and (int_fwire_4, A2__bar, B2__bar);
	and (int_fwire_5, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_6, A1__bar, B3__bar);
	and (int_fwire_7, A1__bar, B2__bar);
	and (int_fwire_8, A1__bar, B1__bar);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module BUFx10_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx10_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx12_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx12_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx12f_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx12f_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx16f_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx16f_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx24_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx24_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx2_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx2_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx3_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx3_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx4_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx4_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx4f_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx4f_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx5_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx5_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx6f_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx6f_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx8_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module BUFx8_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx10_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx10_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx11_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx11_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx12_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx12_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx14_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx14_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx16_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx16_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx20_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx20_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx5p33_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx5p33_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx6p67_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx6p67_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx8_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx8_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx9p33_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module CKINVDCx9p33_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module FAx1_ASAP7_75t_SL (CON, SN, A, B, CI);
output CON, SN;
	input A, B, CI;

	
	wire A__bar, B__bar, CI__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6;

	not (CI__bar, CI);
	not (B__bar, B);
	and (int_fwire_0, B__bar, CI__bar);
	not (A__bar, A);
	and (int_fwire_1, A__bar, CI__bar);
	and (int_fwire_2, A__bar, B__bar);
	or (CON, int_fwire_2, int_fwire_1, int_fwire_0);
	and (int_fwire_3, A__bar, B__bar, CI__bar);
	and (int_fwire_4, A__bar, B, CI);
	and (int_fwire_5, A, B__bar, CI);
	and (int_fwire_6, A, B, CI__bar);
	or (SN, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3);
  specify
    (A => CON) = (0, 0);
    (A => SN) = (0, 0);
    (B => CON) = (0, 0);
    (B => SN) = (0, 0);
    (CI => CON) = (0, 0);
    (CI => SN) = (0, 0);
  endspecify
endmodule

module FAx1_ASAP7_75t_R (CON, SN, A, B, CI);
output CON, SN;
	input A, B, CI;

	
	wire A__bar, B__bar, CI__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6;

	not (CI__bar, CI);
	not (B__bar, B);
	and (int_fwire_0, B__bar, CI__bar);
	not (A__bar, A);
	and (int_fwire_1, A__bar, CI__bar);
	and (int_fwire_2, A__bar, B__bar);
	or (CON, int_fwire_2, int_fwire_1, int_fwire_0);
	and (int_fwire_3, A__bar, B__bar, CI__bar);
	and (int_fwire_4, A__bar, B, CI);
	and (int_fwire_5, A, B__bar, CI);
	and (int_fwire_6, A, B, CI__bar);
	or (SN, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3);
  specify
    (A => CON) = (0, 0);
    (A => SN) = (0, 0);
    (B => CON) = (0, 0);
    (B => SN) = (0, 0);
    (CI => CON) = (0, 0);
    (CI => SN) = (0, 0);
  endspecify
endmodule

module HAxp5_ASAP7_75t_SL (CON, SN, A, B);
output CON, SN;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	or (CON, A__bar, B__bar);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (SN, int_fwire_1, int_fwire_0);
  specify
    (A => CON) = (0, 0);
    (A => SN) = (0, 0);
    (B => CON) = (0, 0);
    (B => SN) = (0, 0);
  endspecify
endmodule

module HAxp5_ASAP7_75t_R (CON, SN, A, B);
output CON, SN;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	or (CON, A__bar, B__bar);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (SN, int_fwire_1, int_fwire_0);
  specify
    (A => CON) = (0, 0);
    (A => SN) = (0, 0);
    (B => CON) = (0, 0);
    (B => SN) = (0, 0);
  endspecify
endmodule

module HB1xp67_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB1xp67_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB2xp67_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB2xp67_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB3xp67_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB3xp67_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB4xp67_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module HB4xp67_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx11_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx11_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx13_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx13_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx1_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx1_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx2_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx2_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx3_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx3_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx4_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx4_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx5_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx5_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx6_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx6_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx8_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVx8_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVxp33_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVxp33_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVxp67_ASAP7_75t_SL (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module INVxp67_ASAP7_75t_R (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule

module MAJIxp5_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A__bar, A);
	and (int_fwire_1, A__bar, C__bar);
	and (int_fwire_2, A__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module MAJIxp5_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A__bar, A);
	and (int_fwire_1, A__bar, C__bar);
	and (int_fwire_2, A__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module MAJx2_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, B, C);
	and (int_fwire_1, A, C);
	and (int_fwire_2, A, B);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module MAJx2_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, B, C);
	and (int_fwire_1, A, C);
	and (int_fwire_2, A, B);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module MAJx3_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, B, C);
	and (int_fwire_1, A, C);
	and (int_fwire_2, A, B);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module MAJx3_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, B, C);
	and (int_fwire_1, A, C);
	and (int_fwire_2, A, B);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND2x1_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2x1_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2x1p5_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2x1p5_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2x2_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2x2_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2xp33_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2xp33_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2xp5_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2xp5_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2xp67_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND2xp67_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NAND3x1_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND3x1_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND3x2_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND3x2_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND3xp33_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND3xp33_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NAND4xp25_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NAND4xp25_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NAND4xp75_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NAND4xp75_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NAND5xp2_ASAP7_75t_SL (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar, E__bar;

	not (E__bar, E);
	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar, E__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module NAND5xp2_ASAP7_75t_R (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar, E__bar;

	not (E__bar, E);
	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar, E__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module NOR2x1_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2x1_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2x1p5_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2x1p5_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2x2_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2x2_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2xp33_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2xp33_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2xp67_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR2xp67_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module NOR3x1_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NOR3x1_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NOR3x2_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NOR3x2_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NOR3xp33_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NOR3xp33_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module NOR4xp25_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NOR4xp25_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NOR4xp75_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NOR4xp75_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module NOR5xp2_ASAP7_75t_SL (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar, E__bar;

	not (E__bar, E);
	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar, E__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module NOR5xp2_ASAP7_75t_R (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar, E__bar;

	not (E__bar, E);
	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar, E__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module O2A1O1Ixp33_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module O2A1O1Ixp33_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module O2A1O1Ixp5_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module O2A1O1Ixp5_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OA211x2_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, A2, B, C);
	and (int_fwire_1, A1, B, C);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OA211x2_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, A2, B, C);
	and (int_fwire_1, A1, B, C);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OA21x2_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, A2, B);
	and (int_fwire_1, A1, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OA21x2_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, A2, B);
	and (int_fwire_1, A1, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OA221x2_ASAP7_75t_SL (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3;

	and (int_fwire_0, A2, B2, C);
	and (int_fwire_1, A2, B1, C);
	and (int_fwire_2, A1, B2, C);
	and (int_fwire_3, A1, B1, C);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OA221x2_ASAP7_75t_R (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3;

	and (int_fwire_0, A2, B2, C);
	and (int_fwire_1, A2, B1, C);
	and (int_fwire_2, A1, B2, C);
	and (int_fwire_3, A1, B1, C);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OA222x2_ASAP7_75t_SL (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7;

	and (int_fwire_0, A2, B2, C2);
	and (int_fwire_1, A2, B2, C1);
	and (int_fwire_2, A2, B1, C2);
	and (int_fwire_3, A2, B1, C1);
	and (int_fwire_4, A1, B2, C2);
	and (int_fwire_5, A1, B2, C1);
	and (int_fwire_6, A1, B1, C2);
	and (int_fwire_7, A1, B1, C1);
	or (Y, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OA222x2_ASAP7_75t_R (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7;

	and (int_fwire_0, A2, B2, C2);
	and (int_fwire_1, A2, B2, C1);
	and (int_fwire_2, A2, B1, C2);
	and (int_fwire_3, A2, B1, C1);
	and (int_fwire_4, A1, B2, C2);
	and (int_fwire_5, A1, B2, C1);
	and (int_fwire_6, A1, B1, C2);
	and (int_fwire_7, A1, B1, C1);
	or (Y, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OA22x2_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3;

	and (int_fwire_0, A2, B2);
	and (int_fwire_1, A2, B1);
	and (int_fwire_2, A1, B2);
	and (int_fwire_3, A1, B1);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OA22x2_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3;

	and (int_fwire_0, A2, B2);
	and (int_fwire_1, A2, B1);
	and (int_fwire_2, A1, B2);
	and (int_fwire_3, A1, B1);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OA31x2_ASAP7_75t_SL (Y, A1, A2, A3, B1);
output Y;
	input A1, A2, A3, B1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, A3, B1);
	and (int_fwire_1, A2, B1);
	and (int_fwire_2, A1, B1);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
  endspecify
endmodule

module OA31x2_ASAP7_75t_R (Y, A1, A2, A3, B1);
output Y;
	input A1, A2, A3, B1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, A3, B1);
	and (int_fwire_1, A2, B1);
	and (int_fwire_2, A1, B1);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
  endspecify
endmodule

module OA331x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3, C1);
	and (int_fwire_1, A3, B2, C1);
	and (int_fwire_2, A3, B1, C1);
	and (int_fwire_3, A2, B3, C1);
	and (int_fwire_4, A2, B2, C1);
	and (int_fwire_5, A2, B1, C1);
	and (int_fwire_6, A1, B3, C1);
	and (int_fwire_7, A1, B2, C1);
	and (int_fwire_8, A1, B1, C1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OA331x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3, C1);
	and (int_fwire_1, A3, B2, C1);
	and (int_fwire_2, A3, B1, C1);
	and (int_fwire_3, A2, B3, C1);
	and (int_fwire_4, A2, B2, C1);
	and (int_fwire_5, A2, B1, C1);
	and (int_fwire_6, A1, B3, C1);
	and (int_fwire_7, A1, B2, C1);
	and (int_fwire_8, A1, B1, C1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OA331x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3, C1);
	and (int_fwire_1, A3, B2, C1);
	and (int_fwire_2, A3, B1, C1);
	and (int_fwire_3, A2, B3, C1);
	and (int_fwire_4, A2, B2, C1);
	and (int_fwire_5, A2, B1, C1);
	and (int_fwire_6, A1, B3, C1);
	and (int_fwire_7, A1, B2, C1);
	and (int_fwire_8, A1, B1, C1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OA331x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3, C1);
	and (int_fwire_1, A3, B2, C1);
	and (int_fwire_2, A3, B1, C1);
	and (int_fwire_3, A2, B3, C1);
	and (int_fwire_4, A2, B2, C1);
	and (int_fwire_5, A2, B1, C1);
	and (int_fwire_6, A1, B3, C1);
	and (int_fwire_7, A1, B2, C1);
	and (int_fwire_8, A1, B1, C1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OA332x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;

	and (int_fwire_0, A3, B3, C2);
	and (int_fwire_1, A3, B3, C1);
	and (int_fwire_2, A3, B2, C2);
	and (int_fwire_3, A3, B2, C1);
	and (int_fwire_4, A3, B1, C2);
	and (int_fwire_5, A3, B1, C1);
	and (int_fwire_6, A2, B3, C2);
	and (int_fwire_7, A2, B3, C1);
	and (int_fwire_8, A2, B2, C2);
	and (int_fwire_9, A2, B2, C1);
	and (int_fwire_10, A2, B1, C2);
	and (int_fwire_11, A2, B1, C1);
	and (int_fwire_12, A1, B3, C2);
	and (int_fwire_13, A1, B3, C1);
	and (int_fwire_14, A1, B2, C2);
	and (int_fwire_15, A1, B2, C1);
	and (int_fwire_16, A1, B1, C2);
	and (int_fwire_17, A1, B1, C1);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OA332x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;

	and (int_fwire_0, A3, B3, C2);
	and (int_fwire_1, A3, B3, C1);
	and (int_fwire_2, A3, B2, C2);
	and (int_fwire_3, A3, B2, C1);
	and (int_fwire_4, A3, B1, C2);
	and (int_fwire_5, A3, B1, C1);
	and (int_fwire_6, A2, B3, C2);
	and (int_fwire_7, A2, B3, C1);
	and (int_fwire_8, A2, B2, C2);
	and (int_fwire_9, A2, B2, C1);
	and (int_fwire_10, A2, B1, C2);
	and (int_fwire_11, A2, B1, C1);
	and (int_fwire_12, A1, B3, C2);
	and (int_fwire_13, A1, B3, C1);
	and (int_fwire_14, A1, B2, C2);
	and (int_fwire_15, A1, B2, C1);
	and (int_fwire_16, A1, B1, C2);
	and (int_fwire_17, A1, B1, C1);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OA332x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;

	and (int_fwire_0, A3, B3, C2);
	and (int_fwire_1, A3, B3, C1);
	and (int_fwire_2, A3, B2, C2);
	and (int_fwire_3, A3, B2, C1);
	and (int_fwire_4, A3, B1, C2);
	and (int_fwire_5, A3, B1, C1);
	and (int_fwire_6, A2, B3, C2);
	and (int_fwire_7, A2, B3, C1);
	and (int_fwire_8, A2, B2, C2);
	and (int_fwire_9, A2, B2, C1);
	and (int_fwire_10, A2, B1, C2);
	and (int_fwire_11, A2, B1, C1);
	and (int_fwire_12, A1, B3, C2);
	and (int_fwire_13, A1, B3, C1);
	and (int_fwire_14, A1, B2, C2);
	and (int_fwire_15, A1, B2, C1);
	and (int_fwire_16, A1, B1, C2);
	and (int_fwire_17, A1, B1, C1);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OA332x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;

	and (int_fwire_0, A3, B3, C2);
	and (int_fwire_1, A3, B3, C1);
	and (int_fwire_2, A3, B2, C2);
	and (int_fwire_3, A3, B2, C1);
	and (int_fwire_4, A3, B1, C2);
	and (int_fwire_5, A3, B1, C1);
	and (int_fwire_6, A2, B3, C2);
	and (int_fwire_7, A2, B3, C1);
	and (int_fwire_8, A2, B2, C2);
	and (int_fwire_9, A2, B2, C1);
	and (int_fwire_10, A2, B1, C2);
	and (int_fwire_11, A2, B1, C1);
	and (int_fwire_12, A1, B3, C2);
	and (int_fwire_13, A1, B3, C1);
	and (int_fwire_14, A1, B2, C2);
	and (int_fwire_15, A1, B2, C1);
	and (int_fwire_16, A1, B1, C2);
	and (int_fwire_17, A1, B1, C1);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OA333x1_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	and (int_fwire_0, A3, B3, C3);
	and (int_fwire_1, A3, B3, C2);
	and (int_fwire_2, A3, B3, C1);
	and (int_fwire_3, A3, B2, C3);
	and (int_fwire_4, A3, B2, C2);
	and (int_fwire_5, A3, B2, C1);
	and (int_fwire_6, A3, B1, C3);
	and (int_fwire_7, A3, B1, C2);
	and (int_fwire_8, A3, B1, C1);
	and (int_fwire_9, A2, B3, C3);
	and (int_fwire_10, A2, B3, C2);
	and (int_fwire_11, A2, B3, C1);
	and (int_fwire_12, A2, B2, C3);
	and (int_fwire_13, A2, B2, C2);
	and (int_fwire_14, A2, B2, C1);
	and (int_fwire_15, A2, B1, C3);
	and (int_fwire_16, A2, B1, C2);
	and (int_fwire_17, A2, B1, C1);
	and (int_fwire_18, A1, B3, C3);
	and (int_fwire_19, A1, B3, C2);
	and (int_fwire_20, A1, B3, C1);
	and (int_fwire_21, A1, B2, C3);
	and (int_fwire_22, A1, B2, C2);
	and (int_fwire_23, A1, B2, C1);
	and (int_fwire_24, A1, B1, C3);
	and (int_fwire_25, A1, B1, C2);
	and (int_fwire_26, A1, B1, C1);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module OA333x1_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	and (int_fwire_0, A3, B3, C3);
	and (int_fwire_1, A3, B3, C2);
	and (int_fwire_2, A3, B3, C1);
	and (int_fwire_3, A3, B2, C3);
	and (int_fwire_4, A3, B2, C2);
	and (int_fwire_5, A3, B2, C1);
	and (int_fwire_6, A3, B1, C3);
	and (int_fwire_7, A3, B1, C2);
	and (int_fwire_8, A3, B1, C1);
	and (int_fwire_9, A2, B3, C3);
	and (int_fwire_10, A2, B3, C2);
	and (int_fwire_11, A2, B3, C1);
	and (int_fwire_12, A2, B2, C3);
	and (int_fwire_13, A2, B2, C2);
	and (int_fwire_14, A2, B2, C1);
	and (int_fwire_15, A2, B1, C3);
	and (int_fwire_16, A2, B1, C2);
	and (int_fwire_17, A2, B1, C1);
	and (int_fwire_18, A1, B3, C3);
	and (int_fwire_19, A1, B3, C2);
	and (int_fwire_20, A1, B3, C1);
	and (int_fwire_21, A1, B2, C3);
	and (int_fwire_22, A1, B2, C2);
	and (int_fwire_23, A1, B2, C1);
	and (int_fwire_24, A1, B1, C3);
	and (int_fwire_25, A1, B1, C2);
	and (int_fwire_26, A1, B1, C1);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module OA333x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	and (int_fwire_0, A3, B3, C3);
	and (int_fwire_1, A3, B3, C2);
	and (int_fwire_2, A3, B3, C1);
	and (int_fwire_3, A3, B2, C3);
	and (int_fwire_4, A3, B2, C2);
	and (int_fwire_5, A3, B2, C1);
	and (int_fwire_6, A3, B1, C3);
	and (int_fwire_7, A3, B1, C2);
	and (int_fwire_8, A3, B1, C1);
	and (int_fwire_9, A2, B3, C3);
	and (int_fwire_10, A2, B3, C2);
	and (int_fwire_11, A2, B3, C1);
	and (int_fwire_12, A2, B2, C3);
	and (int_fwire_13, A2, B2, C2);
	and (int_fwire_14, A2, B2, C1);
	and (int_fwire_15, A2, B1, C3);
	and (int_fwire_16, A2, B1, C2);
	and (int_fwire_17, A2, B1, C1);
	and (int_fwire_18, A1, B3, C3);
	and (int_fwire_19, A1, B3, C2);
	and (int_fwire_20, A1, B3, C1);
	and (int_fwire_21, A1, B2, C3);
	and (int_fwire_22, A1, B2, C2);
	and (int_fwire_23, A1, B2, C1);
	and (int_fwire_24, A1, B1, C3);
	and (int_fwire_25, A1, B1, C2);
	and (int_fwire_26, A1, B1, C1);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module OA333x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	and (int_fwire_0, A3, B3, C3);
	and (int_fwire_1, A3, B3, C2);
	and (int_fwire_2, A3, B3, C1);
	and (int_fwire_3, A3, B2, C3);
	and (int_fwire_4, A3, B2, C2);
	and (int_fwire_5, A3, B2, C1);
	and (int_fwire_6, A3, B1, C3);
	and (int_fwire_7, A3, B1, C2);
	and (int_fwire_8, A3, B1, C1);
	and (int_fwire_9, A2, B3, C3);
	and (int_fwire_10, A2, B3, C2);
	and (int_fwire_11, A2, B3, C1);
	and (int_fwire_12, A2, B2, C3);
	and (int_fwire_13, A2, B2, C2);
	and (int_fwire_14, A2, B2, C1);
	and (int_fwire_15, A2, B1, C3);
	and (int_fwire_16, A2, B1, C2);
	and (int_fwire_17, A2, B1, C1);
	and (int_fwire_18, A1, B3, C3);
	and (int_fwire_19, A1, B3, C2);
	and (int_fwire_20, A1, B3, C1);
	and (int_fwire_21, A1, B2, C3);
	and (int_fwire_22, A1, B2, C2);
	and (int_fwire_23, A1, B2, C1);
	and (int_fwire_24, A1, B1, C3);
	and (int_fwire_25, A1, B1, C2);
	and (int_fwire_26, A1, B1, C1);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module OA33x2_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3);
	and (int_fwire_1, A3, B2);
	and (int_fwire_2, A3, B1);
	and (int_fwire_3, A2, B3);
	and (int_fwire_4, A2, B2);
	and (int_fwire_5, A2, B1);
	and (int_fwire_6, A1, B3);
	and (int_fwire_7, A1, B2);
	and (int_fwire_8, A1, B1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module OA33x2_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3);
	and (int_fwire_1, A3, B2);
	and (int_fwire_2, A3, B1);
	and (int_fwire_3, A2, B3);
	and (int_fwire_4, A2, B2);
	and (int_fwire_5, A2, B1);
	and (int_fwire_6, A1, B3);
	and (int_fwire_7, A1, B2);
	and (int_fwire_8, A1, B1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module OAI211xp5_ASAP7_75t_SL (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OAI211xp5_ASAP7_75t_R (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OAI21x1_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI21x1_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI21xp33_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI21xp33_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI21xp5_ASAP7_75t_SL (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI21xp5_ASAP7_75t_R (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI221xp5_ASAP7_75t_SL (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1;

	not (C__bar, C);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OAI221xp5_ASAP7_75t_R (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1;

	not (C__bar, C);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OAI222xp33_ASAP7_75t_SL (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C1__bar, C2__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OAI222xp33_ASAP7_75t_R (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C1__bar, C2__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OAI22x1_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI22x1_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI22xp33_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI22xp33_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI22xp5_ASAP7_75t_SL (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI22xp5_ASAP7_75t_R (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI311xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, C1);
output Y;
	input A1, A2, A3, B1, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, C1__bar, int_fwire_0;

	not (C1__bar, C1);
	not (B1__bar, B1);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B1__bar, C1__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OAI311xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, C1);
output Y;
	input A1, A2, A3, B1, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, C1__bar, int_fwire_0;

	not (C1__bar, C1);
	not (B1__bar, B1);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B1__bar, C1__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OAI31xp33_ASAP7_75t_SL (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0;

	not (B__bar, B);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI31xp33_ASAP7_75t_R (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0;

	not (B__bar, B);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI31xp67_ASAP7_75t_SL (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0;

	not (B__bar, B);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI31xp67_ASAP7_75t_R (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0;

	not (B__bar, B);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OAI321xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, C);
output Y;
	input A1, A2, A3, B1, B2, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C__bar;
	wire int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OAI321xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, C);
output Y;
	input A1, A2, A3, B1, B2, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C__bar;
	wire int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OAI322xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C1__bar;
	wire C2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OAI322xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C1__bar;
	wire C2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OAI32xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, int_fwire_0;
	wire int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI32xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, int_fwire_0;
	wire int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule

module OAI331xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, int_fwire_0, int_fwire_1;

	not (C1__bar, C1);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0, C1__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OAI331xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, int_fwire_0, int_fwire_1;

	not (C1__bar, C1);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0, C1__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule

module OAI332xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OAI332xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule

module OAI333xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, C3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C3__bar, C3);
	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar, C3__bar);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module OAI333xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, C3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C3__bar, C3);
	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar, C3__bar);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule

module OAI33xp33_ASAP7_75t_SL (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire int_fwire_0, int_fwire_1;

	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module OAI33xp33_ASAP7_75t_R (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire int_fwire_0, int_fwire_1;

	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule

module OR2x2_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OR2x2_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OR2x4_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OR2x4_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OR2x6_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OR2x6_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module OR3x1_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OR3x1_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OR3x2_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OR3x2_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OR3x4_ASAP7_75t_SL (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OR3x4_ASAP7_75t_R (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule

module OR4x1_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	or (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module OR4x1_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	or (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module OR4x2_ASAP7_75t_SL (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	or (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module OR4x2_ASAP7_75t_R (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	or (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule

module OR5x1_ASAP7_75t_SL (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	or (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module OR5x1_ASAP7_75t_R (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	or (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module OR5x2_ASAP7_75t_SL (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	or (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module OR5x2_ASAP7_75t_R (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	or (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule

module XNOR2x1_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XNOR2x1_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XNOR2x2_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XNOR2x2_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XNOR2xp5_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XNOR2xp5_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XOR2x1_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XOR2x1_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XOR2x2_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XOR2x2_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XOR2xp5_ASAP7_75t_SL (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module XOR2xp5_ASAP7_75t_R (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule

module ANT_DIODE_2F_CUST (input A);
endmodule

module TAPCELL_ASAP7_75t_SL;
endmodule

// === Auto-mirrored LVT (_ASAP7_75t_L) modules for Rev-3 Physical MIXED_LVT_SLVT ===

module A2O1A1Ixp33_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module A2O1A1O1Ixp25_ASAP7_75t_L (Y, A1, A2, B, C, D);
output Y;
	input A1, A2, B, C, D;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, D__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (D__bar, D);
	not (C__bar, C);
	and (int_fwire_0, C__bar, D__bar);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar, D__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar, D__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module AND2x2_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AND2x4_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AND2x6_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	and (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AND3x1_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AND3x2_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AND3x4_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	and (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AND4x1_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	and (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module AND4x2_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	and (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module AND5x1_ASAP7_75t_L (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	and (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule


module AND5x2_ASAP7_75t_L (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	and (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule


module AO211x2_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AO21x1_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AO21x2_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AO221x1_ASAP7_75t_L (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AO221x2_ASAP7_75t_L (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AO222x2_ASAP7_75t_L (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2);
	and (int_fwire_2, A1, A2);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AO22x1_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AO22x2_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AO31x2_ASAP7_75t_L (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire int_fwire_0;

	and (int_fwire_0, A1, A2, A3);
	or (Y, int_fwire_0, B);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AO322x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AO32x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AO32x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AO331x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C);
output Y;
	input A1, A2, A3, B1, B2, B3, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AO331x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C);
output Y;
	input A1, A2, A3, B1, B2, B3, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0, C);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AO332x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AO332x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AO333x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2, C3);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule


module AO333x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, C1, C2, C3);
	and (int_fwire_1, B1, B2, B3);
	and (int_fwire_2, A1, A2, A3);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule


module AO33x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, B1, B2, B3);
	and (int_fwire_1, A1, A2, A3);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule


module AOI211x1_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AOI211xp5_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AOI21x1_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AOI21xp33_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AOI21xp5_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0, int_fwire_1;

	not (B__bar, B);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AOI221x1_ASAP7_75t_L (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar, C__bar);
	and (int_fwire_3, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AOI221xp5_ASAP7_75t_L (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar, C__bar);
	and (int_fwire_3, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AOI222xp33_ASAP7_75t_L (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C1__bar, C2__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7;

	not (C2__bar, C2);
	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A2__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A2__bar, B1__bar, C2__bar);
	and (int_fwire_3, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar, C2__bar);
	and (int_fwire_5, A1__bar, B2__bar, C1__bar);
	and (int_fwire_6, A1__bar, B1__bar, C2__bar);
	and (int_fwire_7, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AOI22x1_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AOI22xp33_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AOI22xp5_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3;

	not (B2__bar, B2);
	not (A2__bar, A2);
	and (int_fwire_0, A2__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B2__bar);
	and (int_fwire_3, A1__bar, B1__bar);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AOI311xp33_ASAP7_75t_L (Y, A1, A2, A3, B, C);
output Y;
	input A1, A2, A3, B, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, C__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (C__bar, C);
	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar, C__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar, C__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AOI31xp33_ASAP7_75t_L (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AOI31xp67_ASAP7_75t_L (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (B__bar, B);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B__bar);
	not (A2__bar, A2);
	and (int_fwire_1, A2__bar, B__bar);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module AOI321xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, C);
output Y;
	input A1, A2, A3, B1, B2, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;

	not (C__bar, C);
	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar, C__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A3__bar, B1__bar, C__bar);
	not (A2__bar, A2);
	and (int_fwire_2, A2__bar, B2__bar, C__bar);
	and (int_fwire_3, A2__bar, B1__bar, C__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar, C__bar);
	and (int_fwire_5, A1__bar, B1__bar, C__bar);
	or (Y, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module AOI322xp5_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C1__bar;
	wire C2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3, int_fwire_4;
	wire int_fwire_5, int_fwire_6, int_fwire_7;
	wire int_fwire_8, int_fwire_9, int_fwire_10;
	wire int_fwire_11;

	not (C2__bar, C2);
	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar, C2__bar);
	and (int_fwire_3, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_4, A2__bar, B2__bar, C2__bar);
	and (int_fwire_5, A2__bar, B2__bar, C1__bar);
	and (int_fwire_6, A2__bar, B1__bar, C2__bar);
	and (int_fwire_7, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_8, A1__bar, B2__bar, C2__bar);
	and (int_fwire_9, A1__bar, B2__bar, C1__bar);
	and (int_fwire_10, A1__bar, B1__bar, C2__bar);
	and (int_fwire_11, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AOI32xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;
	wire int_fwire_4, int_fwire_5;

	not (B2__bar, B2);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_1, A3__bar, B1__bar);
	not (A2__bar, A2);
	and (int_fwire_2, A2__bar, B2__bar);
	and (int_fwire_3, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_4, A1__bar, B2__bar);
	and (int_fwire_5, A1__bar, B1__bar);
	or (Y, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module AOI331xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2, int_fwire_3, int_fwire_4;
	wire int_fwire_5, int_fwire_6, int_fwire_7;
	wire int_fwire_8;

	not (C1__bar, C1);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_1, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_3, A2__bar, B3__bar, C1__bar);
	and (int_fwire_4, A2__bar, B2__bar, C1__bar);
	and (int_fwire_5, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_6, A1__bar, B3__bar, C1__bar);
	and (int_fwire_7, A1__bar, B2__bar, C1__bar);
	and (int_fwire_8, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule


module AOI332xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2, int_fwire_3;
	wire int_fwire_4, int_fwire_5, int_fwire_6;
	wire int_fwire_7, int_fwire_8, int_fwire_9;
	wire int_fwire_10, int_fwire_11, int_fwire_12;
	wire int_fwire_13, int_fwire_14, int_fwire_15;
	wire int_fwire_16, int_fwire_17;

	not (C2__bar, C2);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_1, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_2, A3__bar, B2__bar, C2__bar);
	and (int_fwire_3, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_4, A3__bar, B1__bar, C2__bar);
	and (int_fwire_5, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_6, A2__bar, B3__bar, C2__bar);
	and (int_fwire_7, A2__bar, B3__bar, C1__bar);
	and (int_fwire_8, A2__bar, B2__bar, C2__bar);
	and (int_fwire_9, A2__bar, B2__bar, C1__bar);
	and (int_fwire_10, A2__bar, B1__bar, C2__bar);
	and (int_fwire_11, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_12, A1__bar, B3__bar, C2__bar);
	and (int_fwire_13, A1__bar, B3__bar, C1__bar);
	and (int_fwire_14, A1__bar, B2__bar, C2__bar);
	and (int_fwire_15, A1__bar, B2__bar, C1__bar);
	and (int_fwire_16, A1__bar, B1__bar, C2__bar);
	and (int_fwire_17, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module AOI333xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, C3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	not (C3__bar, C3);
	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar, C3__bar);
	not (C2__bar, C2);
	and (int_fwire_1, A3__bar, B3__bar, C2__bar);
	not (C1__bar, C1);
	and (int_fwire_2, A3__bar, B3__bar, C1__bar);
	not (B2__bar, B2);
	and (int_fwire_3, A3__bar, B2__bar, C3__bar);
	and (int_fwire_4, A3__bar, B2__bar, C2__bar);
	and (int_fwire_5, A3__bar, B2__bar, C1__bar);
	not (B1__bar, B1);
	and (int_fwire_6, A3__bar, B1__bar, C3__bar);
	and (int_fwire_7, A3__bar, B1__bar, C2__bar);
	and (int_fwire_8, A3__bar, B1__bar, C1__bar);
	not (A2__bar, A2);
	and (int_fwire_9, A2__bar, B3__bar, C3__bar);
	and (int_fwire_10, A2__bar, B3__bar, C2__bar);
	and (int_fwire_11, A2__bar, B3__bar, C1__bar);
	and (int_fwire_12, A2__bar, B2__bar, C3__bar);
	and (int_fwire_13, A2__bar, B2__bar, C2__bar);
	and (int_fwire_14, A2__bar, B2__bar, C1__bar);
	and (int_fwire_15, A2__bar, B1__bar, C3__bar);
	and (int_fwire_16, A2__bar, B1__bar, C2__bar);
	and (int_fwire_17, A2__bar, B1__bar, C1__bar);
	not (A1__bar, A1);
	and (int_fwire_18, A1__bar, B3__bar, C3__bar);
	and (int_fwire_19, A1__bar, B3__bar, C2__bar);
	and (int_fwire_20, A1__bar, B3__bar, C1__bar);
	and (int_fwire_21, A1__bar, B2__bar, C3__bar);
	and (int_fwire_22, A1__bar, B2__bar, C2__bar);
	and (int_fwire_23, A1__bar, B2__bar, C1__bar);
	and (int_fwire_24, A1__bar, B1__bar, C3__bar);
	and (int_fwire_25, A1__bar, B1__bar, C2__bar);
	and (int_fwire_26, A1__bar, B1__bar, C1__bar);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule


module AOI33xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	not (B3__bar, B3);
	not (A3__bar, A3);
	and (int_fwire_0, A3__bar, B3__bar);
	not (B2__bar, B2);
	and (int_fwire_1, A3__bar, B2__bar);
	not (B1__bar, B1);
	and (int_fwire_2, A3__bar, B1__bar);
	not (A2__bar, A2);
	and (int_fwire_3, A2__bar, B3__bar);
	and (int_fwire_4, A2__bar, B2__bar);
	and (int_fwire_5, A2__bar, B1__bar);
	not (A1__bar, A1);
	and (int_fwire_6, A1__bar, B3__bar);
	and (int_fwire_7, A1__bar, B2__bar);
	and (int_fwire_8, A1__bar, B1__bar);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule


module BUFx10_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx12_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx12f_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx16f_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx24_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx2_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx3_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx4_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx4f_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx5_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx6f_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module BUFx8_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx10_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx11_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx12_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx14_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx16_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx20_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx5p33_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx6p67_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx8_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module CKINVDCx9p33_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module FAx1_ASAP7_75t_L (CON, SN, A, B, CI);
output CON, SN;
	input A, B, CI;

	
	wire A__bar, B__bar, CI__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6;

	not (CI__bar, CI);
	not (B__bar, B);
	and (int_fwire_0, B__bar, CI__bar);
	not (A__bar, A);
	and (int_fwire_1, A__bar, CI__bar);
	and (int_fwire_2, A__bar, B__bar);
	or (CON, int_fwire_2, int_fwire_1, int_fwire_0);
	and (int_fwire_3, A__bar, B__bar, CI__bar);
	and (int_fwire_4, A__bar, B, CI);
	and (int_fwire_5, A, B__bar, CI);
	and (int_fwire_6, A, B, CI__bar);
	or (SN, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3);
  specify
    (A => CON) = (0, 0);
    (A => SN) = (0, 0);
    (B => CON) = (0, 0);
    (B => SN) = (0, 0);
    (CI => CON) = (0, 0);
    (CI => SN) = (0, 0);
  endspecify
endmodule


module HAxp5_ASAP7_75t_L (CON, SN, A, B);
output CON, SN;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	or (CON, A__bar, B__bar);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (SN, int_fwire_1, int_fwire_0);
  specify
    (A => CON) = (0, 0);
    (A => SN) = (0, 0);
    (B => CON) = (0, 0);
    (B => SN) = (0, 0);
  endspecify
endmodule


module HB1xp67_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module HB2xp67_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module HB3xp67_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module HB4xp67_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	buf (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx11_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx13_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx1_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx2_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx3_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx4_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx5_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx6_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVx8_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVxp33_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module INVxp67_ASAP7_75t_L (Y, A);
output Y;
	input A;

	
	not (Y, A);
  specify
    (A => Y) = (0, 0);
  endspecify
endmodule


module MAJIxp5_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A__bar, A);
	and (int_fwire_1, A__bar, C__bar);
	and (int_fwire_2, A__bar, B__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module MAJx2_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, B, C);
	and (int_fwire_1, A, C);
	and (int_fwire_2, A, B);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module MAJx3_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, B, C);
	and (int_fwire_1, A, C);
	and (int_fwire_2, A, B);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NAND2x1_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NAND2x1p5_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NAND2x2_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NAND2xp33_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NAND2xp5_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NAND2xp67_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NAND3x1_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NAND3x2_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NAND3xp33_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NAND4xp25_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module NAND4xp75_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module NAND5xp2_ASAP7_75t_L (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar, E__bar;

	not (E__bar, E);
	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	or (Y, A__bar, B__bar, C__bar, D__bar, E__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule


module NOR2x1_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NOR2x1p5_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NOR2x2_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NOR2xp33_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NOR2xp67_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar;

	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module NOR3x1_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NOR3x2_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NOR3xp33_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	wire A__bar, B__bar, C__bar;

	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module NOR4xp25_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module NOR4xp75_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar;

	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module NOR5xp2_ASAP7_75t_L (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	wire A__bar, B__bar, C__bar;
	wire D__bar, E__bar;

	not (E__bar, E);
	not (D__bar, D);
	not (C__bar, C);
	not (B__bar, B);
	not (A__bar, A);
	and (Y, A__bar, B__bar, C__bar, D__bar, E__bar);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule


module O2A1O1Ixp33_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module O2A1O1Ixp5_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B__bar, B);
	and (int_fwire_0, B__bar, C__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, C__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OA211x2_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, A2, B, C);
	and (int_fwire_1, A1, B, C);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OA21x2_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire int_fwire_0, int_fwire_1;

	and (int_fwire_0, A2, B);
	and (int_fwire_1, A1, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OA221x2_ASAP7_75t_L (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3;

	and (int_fwire_0, A2, B2, C);
	and (int_fwire_1, A2, B1, C);
	and (int_fwire_2, A1, B2, C);
	and (int_fwire_3, A1, B1, C);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OA222x2_ASAP7_75t_L (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7;

	and (int_fwire_0, A2, B2, C2);
	and (int_fwire_1, A2, B2, C1);
	and (int_fwire_2, A2, B1, C2);
	and (int_fwire_3, A2, B1, C1);
	and (int_fwire_4, A1, B2, C2);
	and (int_fwire_5, A1, B2, C1);
	and (int_fwire_6, A1, B1, C2);
	and (int_fwire_7, A1, B1, C1);
	or (Y, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module OA22x2_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3;

	and (int_fwire_0, A2, B2);
	and (int_fwire_1, A2, B1);
	and (int_fwire_2, A1, B2);
	and (int_fwire_3, A1, B1);
	or (Y, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module OA31x2_ASAP7_75t_L (Y, A1, A2, A3, B1);
output Y;
	input A1, A2, A3, B1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	and (int_fwire_0, A3, B1);
	and (int_fwire_1, A2, B1);
	and (int_fwire_2, A1, B1);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
  endspecify
endmodule


module OA331x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3, C1);
	and (int_fwire_1, A3, B2, C1);
	and (int_fwire_2, A3, B1, C1);
	and (int_fwire_3, A2, B3, C1);
	and (int_fwire_4, A2, B2, C1);
	and (int_fwire_5, A2, B1, C1);
	and (int_fwire_6, A1, B3, C1);
	and (int_fwire_7, A1, B2, C1);
	and (int_fwire_8, A1, B1, C1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule


module OA331x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3, C1);
	and (int_fwire_1, A3, B2, C1);
	and (int_fwire_2, A3, B1, C1);
	and (int_fwire_3, A2, B3, C1);
	and (int_fwire_4, A2, B2, C1);
	and (int_fwire_5, A2, B1, C1);
	and (int_fwire_6, A1, B3, C1);
	and (int_fwire_7, A1, B2, C1);
	and (int_fwire_8, A1, B1, C1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule


module OA332x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;

	and (int_fwire_0, A3, B3, C2);
	and (int_fwire_1, A3, B3, C1);
	and (int_fwire_2, A3, B2, C2);
	and (int_fwire_3, A3, B2, C1);
	and (int_fwire_4, A3, B1, C2);
	and (int_fwire_5, A3, B1, C1);
	and (int_fwire_6, A2, B3, C2);
	and (int_fwire_7, A2, B3, C1);
	and (int_fwire_8, A2, B2, C2);
	and (int_fwire_9, A2, B2, C1);
	and (int_fwire_10, A2, B1, C2);
	and (int_fwire_11, A2, B1, C1);
	and (int_fwire_12, A1, B3, C2);
	and (int_fwire_13, A1, B3, C1);
	and (int_fwire_14, A1, B2, C2);
	and (int_fwire_15, A1, B2, C1);
	and (int_fwire_16, A1, B1, C2);
	and (int_fwire_17, A1, B1, C1);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module OA332x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;

	and (int_fwire_0, A3, B3, C2);
	and (int_fwire_1, A3, B3, C1);
	and (int_fwire_2, A3, B2, C2);
	and (int_fwire_3, A3, B2, C1);
	and (int_fwire_4, A3, B1, C2);
	and (int_fwire_5, A3, B1, C1);
	and (int_fwire_6, A2, B3, C2);
	and (int_fwire_7, A2, B3, C1);
	and (int_fwire_8, A2, B2, C2);
	and (int_fwire_9, A2, B2, C1);
	and (int_fwire_10, A2, B1, C2);
	and (int_fwire_11, A2, B1, C1);
	and (int_fwire_12, A1, B3, C2);
	and (int_fwire_13, A1, B3, C1);
	and (int_fwire_14, A1, B2, C2);
	and (int_fwire_15, A1, B2, C1);
	and (int_fwire_16, A1, B1, C2);
	and (int_fwire_17, A1, B1, C1);
	or (Y, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module OA333x1_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	and (int_fwire_0, A3, B3, C3);
	and (int_fwire_1, A3, B3, C2);
	and (int_fwire_2, A3, B3, C1);
	and (int_fwire_3, A3, B2, C3);
	and (int_fwire_4, A3, B2, C2);
	and (int_fwire_5, A3, B2, C1);
	and (int_fwire_6, A3, B1, C3);
	and (int_fwire_7, A3, B1, C2);
	and (int_fwire_8, A3, B1, C1);
	and (int_fwire_9, A2, B3, C3);
	and (int_fwire_10, A2, B3, C2);
	and (int_fwire_11, A2, B3, C1);
	and (int_fwire_12, A2, B2, C3);
	and (int_fwire_13, A2, B2, C2);
	and (int_fwire_14, A2, B2, C1);
	and (int_fwire_15, A2, B1, C3);
	and (int_fwire_16, A2, B1, C2);
	and (int_fwire_17, A2, B1, C1);
	and (int_fwire_18, A1, B3, C3);
	and (int_fwire_19, A1, B3, C2);
	and (int_fwire_20, A1, B3, C1);
	and (int_fwire_21, A1, B2, C3);
	and (int_fwire_22, A1, B2, C2);
	and (int_fwire_23, A1, B2, C1);
	and (int_fwire_24, A1, B1, C3);
	and (int_fwire_25, A1, B1, C2);
	and (int_fwire_26, A1, B1, C1);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule


module OA333x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;
	wire int_fwire_9, int_fwire_10, int_fwire_11;
	wire int_fwire_12, int_fwire_13, int_fwire_14;
	wire int_fwire_15, int_fwire_16, int_fwire_17;
	wire int_fwire_18, int_fwire_19, int_fwire_20;
	wire int_fwire_21, int_fwire_22, int_fwire_23;
	wire int_fwire_24, int_fwire_25, int_fwire_26;

	and (int_fwire_0, A3, B3, C3);
	and (int_fwire_1, A3, B3, C2);
	and (int_fwire_2, A3, B3, C1);
	and (int_fwire_3, A3, B2, C3);
	and (int_fwire_4, A3, B2, C2);
	and (int_fwire_5, A3, B2, C1);
	and (int_fwire_6, A3, B1, C3);
	and (int_fwire_7, A3, B1, C2);
	and (int_fwire_8, A3, B1, C1);
	and (int_fwire_9, A2, B3, C3);
	and (int_fwire_10, A2, B3, C2);
	and (int_fwire_11, A2, B3, C1);
	and (int_fwire_12, A2, B2, C3);
	and (int_fwire_13, A2, B2, C2);
	and (int_fwire_14, A2, B2, C1);
	and (int_fwire_15, A2, B1, C3);
	and (int_fwire_16, A2, B1, C2);
	and (int_fwire_17, A2, B1, C1);
	and (int_fwire_18, A1, B3, C3);
	and (int_fwire_19, A1, B3, C2);
	and (int_fwire_20, A1, B3, C1);
	and (int_fwire_21, A1, B2, C3);
	and (int_fwire_22, A1, B2, C2);
	and (int_fwire_23, A1, B2, C1);
	and (int_fwire_24, A1, B1, C3);
	and (int_fwire_25, A1, B1, C2);
	and (int_fwire_26, A1, B1, C1);
	or (Y, int_fwire_26, int_fwire_25, int_fwire_24, int_fwire_23, int_fwire_22, int_fwire_21, int_fwire_20, int_fwire_19, int_fwire_18, int_fwire_17, int_fwire_16, int_fwire_15, int_fwire_14, int_fwire_13, int_fwire_12, int_fwire_11, int_fwire_10, int_fwire_9, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule


module OA33x2_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire int_fwire_0, int_fwire_1, int_fwire_2;
	wire int_fwire_3, int_fwire_4, int_fwire_5;
	wire int_fwire_6, int_fwire_7, int_fwire_8;

	and (int_fwire_0, A3, B3);
	and (int_fwire_1, A3, B2);
	and (int_fwire_2, A3, B1);
	and (int_fwire_3, A2, B3);
	and (int_fwire_4, A2, B2);
	and (int_fwire_5, A2, B1);
	and (int_fwire_6, A1, B3);
	and (int_fwire_7, A1, B2);
	and (int_fwire_8, A1, B1);
	or (Y, int_fwire_8, int_fwire_7, int_fwire_6, int_fwire_5, int_fwire_4, int_fwire_3, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule


module OAI211xp5_ASAP7_75t_L (Y, A1, A2, B, C);
output Y;
	input A1, A2, B, C;

	
	wire A1__bar, A2__bar, B__bar;
	wire C__bar, int_fwire_0;

	not (C__bar, C);
	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OAI21x1_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OAI21xp33_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OAI21xp5_ASAP7_75t_L (Y, A1, A2, B);
output Y;
	input A1, A2, B;

	
	wire A1__bar, A2__bar, B__bar;
	wire int_fwire_0;

	not (B__bar, B);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OAI221xp5_ASAP7_75t_L (Y, A1, A2, B1, B2, C);
output Y;
	input A1, A2, B1, B2, C;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C__bar, int_fwire_0;
	wire int_fwire_1;

	not (C__bar, C);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OAI222xp33_ASAP7_75t_L (Y, A1, A2, B1, B2, C1, C2);
output Y;
	input A1, A2, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, C1__bar, C2__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module OAI22x1_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module OAI22xp33_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module OAI22xp5_ASAP7_75t_L (Y, A1, A2, B1, B2);
output Y;
	input A1, A2, B1, B2;

	
	wire A1__bar, A2__bar, B1__bar;
	wire B2__bar, int_fwire_0, int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module OAI311xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, C1);
output Y;
	input A1, A2, A3, B1, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, C1__bar, int_fwire_0;

	not (C1__bar, C1);
	not (B1__bar, B1);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B1__bar, C1__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule


module OAI31xp33_ASAP7_75t_L (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0;

	not (B__bar, B);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OAI31xp67_ASAP7_75t_L (Y, A1, A2, A3, B);
output Y;
	input A1, A2, A3, B;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B__bar, int_fwire_0;

	not (B__bar, B);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_0, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_0, B__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OAI321xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, C);
output Y;
	input A1, A2, A3, B1, B2, C;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C__bar;
	wire int_fwire_0, int_fwire_1;

	not (C__bar, C);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0, C__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OAI322xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, C1__bar;
	wire C2__bar, int_fwire_0, int_fwire_1;
	wire int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module OAI32xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2);
output Y;
	input A1, A2, A3, B1, B2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, int_fwire_0;
	wire int_fwire_1;

	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
  endspecify
endmodule


module OAI331xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1);
output Y;
	input A1, A2, A3, B1, B2, B3, C1;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, int_fwire_0, int_fwire_1;

	not (C1__bar, C1);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0, C1__bar);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
  endspecify
endmodule


module OAI332xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, int_fwire_0;
	wire int_fwire_1, int_fwire_2;

	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
  endspecify
endmodule


module OAI333xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3, C1, C2, C3);
output Y;
	input A1, A2, A3, B1, B2, B3, C1, C2, C3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire C1__bar, C2__bar, C3__bar;
	wire int_fwire_0, int_fwire_1, int_fwire_2;

	not (C3__bar, C3);
	not (C2__bar, C2);
	not (C1__bar, C1);
	and (int_fwire_0, C1__bar, C2__bar, C3__bar);
	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_1, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_2, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_2, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
    (C1 => Y) = (0, 0);
    (C2 => Y) = (0, 0);
    (C3 => Y) = (0, 0);
  endspecify
endmodule


module OAI33xp33_ASAP7_75t_L (Y, A1, A2, A3, B1, B2, B3);
output Y;
	input A1, A2, A3, B1, B2, B3;

	
	wire A1__bar, A2__bar, A3__bar;
	wire B1__bar, B2__bar, B3__bar;
	wire int_fwire_0, int_fwire_1;

	not (B3__bar, B3);
	not (B2__bar, B2);
	not (B1__bar, B1);
	and (int_fwire_0, B1__bar, B2__bar, B3__bar);
	not (A3__bar, A3);
	not (A2__bar, A2);
	not (A1__bar, A1);
	and (int_fwire_1, A1__bar, A2__bar, A3__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A1 => Y) = (0, 0);
    (A2 => Y) = (0, 0);
    (A3 => Y) = (0, 0);
    (B1 => Y) = (0, 0);
    (B2 => Y) = (0, 0);
    (B3 => Y) = (0, 0);
  endspecify
endmodule


module OR2x2_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OR2x4_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OR2x6_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	or (Y, A, B);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module OR3x1_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OR3x2_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OR3x4_ASAP7_75t_L (Y, A, B, C);
output Y;
	input A, B, C;

	
	or (Y, A, B, C);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
  endspecify
endmodule


module OR4x1_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	or (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module OR4x2_ASAP7_75t_L (Y, A, B, C, D);
output Y;
	input A, B, C, D;

	
	or (Y, A, B, C, D);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
  endspecify
endmodule


module OR5x1_ASAP7_75t_L (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	or (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule


module OR5x2_ASAP7_75t_L (Y, A, B, C, D, E);
output Y;
	input A, B, C, D, E;

	
	or (Y, A, B, C, D, E);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
    (C => Y) = (0, 0);
    (D => Y) = (0, 0);
    (E => Y) = (0, 0);
  endspecify
endmodule


module XNOR2x1_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module XNOR2x2_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module XNOR2xp5_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (B__bar, B);
	not (A__bar, A);
	and (int_fwire_0, A__bar, B__bar);
	and (int_fwire_1, A, B);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module XOR2x1_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module XOR2x2_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module XOR2xp5_ASAP7_75t_L (Y, A, B);
output Y;
	input A, B;

	
	wire A__bar, B__bar, int_fwire_0;
	wire int_fwire_1;

	not (A__bar, A);
	and (int_fwire_0, A__bar, B);
	not (B__bar, B);
	and (int_fwire_1, A, B__bar);
	or (Y, int_fwire_1, int_fwire_0);
  specify
    (A => Y) = (0, 0);
    (B => Y) = (0, 0);
  endspecify
endmodule


module TAPCELL_ASAP7_75t_L;
endmodule
