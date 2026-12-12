#!/usr/bin/env python3
"""Build SDF-annotated 4-state ASAP7 7nm SLVT/RVT + Custom Cell Verilog Library for iverilog -g2012 -gspecify -ginterconnect.

Key Signoff Guarantees (Matt's Strict Gate-Level X-Prop & SDF Requirements):
  1. Official ASAP7 PDK combinational gate truth tables (pessimistic 4-state Verilog primitives).
  2. Clean unconditional `specify` IOPATH arcs for 100% OpenSTA SDF back-annotation.
  3. EVERY sequential element (DFFASRHQNx1/2, DFFHQNx1/2/3, DFFLQNx1, TCFF_1F_QUAD_CUST)
     explicitly starts at 1'bx at t=0 (including unreset pipeline flops!).
  4. Full `$setup`, `$hold`, `$recovery`, `$removal` timing checks with `notifier` -> 1'bx
     corruption on violation!
"""
from __future__ import annotations

import re
from pathlib import Path

PDK_NET_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/netlists")
OUT_LIB = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls/lib/asap7_slvt_sdf_gls.v")


def parse_pdk_comb_modules() -> dict[str, tuple[str, list[str], list[str], str]]:
    files = [
        PDK_NET_DIR / "asap7sc7p5t_INVBUF_RVT_TT_201020.v",
        PDK_NET_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_201020.v",
        PDK_NET_DIR / "asap7sc7p5t_AO_RVT_TT_201020.v",
        PDK_NET_DIR / "asap7sc7p5t_OA_RVT_TT_201020.v",
    ]
    mods = {}
    for fp in files:
        txt = fp.read_text()
        txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        txt = re.sub(r"//.*", "", txt)
        txt = re.sub(r"\bspecify\b.*?\bendspecify\b", "", txt, flags=re.S)
        for m in re.finditer(r"\bmodule\s+(\w+)\s*\(([^)]*)\)\s*;(.*?)\bendmodule\b", txt, re.S):
            mname, ports_str, body = m.group(1), m.group(2).strip(), m.group(3)
            body = re.sub(r"`\w+.*", "", body).strip()
            inputs: list[str] = []
            outputs: list[str] = []
            for dm in re.finditer(r"\b(input|output)\s+(?:wire\s+)?([^;]+);", body):
                direction = dm.group(1)
                names = [n.strip() for n in dm.group(2).split(",") if n.strip()]
                if direction == "input":
                    inputs.extend(names)
                else:
                    outputs.extend(names)
            mods[mname] = (ports_str, inputs, outputs, body)
    return mods


def build_specify_block(inputs: list[str], outputs: list[str]) -> str:
    arcs = []
    for inp in inputs:
        for outp in outputs:
            arcs.append(f"    ({inp} => {outp}) = (0, 0);")
    if not arcs:
        return ""
    return "  specify\n" + "\n".join(arcs) + "\n  endspecify"


SEQ_AND_TIE_TEMPLATE = """
module TIEHIx1_ASAP7_75t_{vt} (output wire H);
  assign H = 1'b1;
endmodule

module TIELOx1_ASAP7_75t_{vt} (output wire L);
  assign L = 1'b0;
endmodule

// Official ASAP7 DFFASRHQNx1: active-low RESETN (Q=0 -> QN=1), active-low SETN (Q=1 -> QN=0), posedge CLK (QN <= ~D)
// Explicit 1'bx initialization at t=0 + real $setup/$hold/$recovery/$removal -> notifier X-injection!
module DFFASRHQNx1_ASAP7_75t_{vt} (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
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

module DFFASRHQNx2_ASAP7_75t_{vt} (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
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
module DFFHQNx1_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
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

module DFFHQNx2_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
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

module DFFHQNx3_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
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

module DFFLQNx1_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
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

module ICGx1_ASAP7_75t_{vt} (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  always @(*) if (!CLK) en_lat = ENA | SE;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
  endspecify
endmodule

module ICGx2_ASAP7_75t_{vt} (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat = 1'bx;
  always @(*) if (!CLK) en_lat = ENA | SE;
  and (GCLK, CLK, en_lat);
  specify
    (CLK => GCLK) = (0, 0);
  endspecify
endmodule
"""

CUSTOM_CELLS_V = """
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
"""


def main() -> None:
    OUT_LIB.parent.mkdir(parents=True, exist_ok=True)
    mods = parse_pdk_comb_modules()
    lines = [
        "`timescale 1ns/1ps",
        "// Auto-generated Official ASAP7 7nm SLVT/RVT + Custom Cell SDF-GLS Library",
        "// Compatible with iverilog -g2012 -gspecify -ginterconnect + OpenSTA IEEE 1497 SDF 3.0",
        "",
    ]
    for vt in ("SL", "R", "L"):
        lines.append(SEQ_AND_TIE_TEMPLATE.format(vt=vt))
    lines.append(CUSTOM_CELLS_V)

    comb_count = 0
    for mname, (ports_str, inputs, outputs, body) in sorted(mods.items()):
        if not mname.endswith("_75t_R"):
            continue
        if mname.startswith("TIE"):
            continue
        spec = build_specify_block(inputs, outputs)
        for vt in ("SL", "R"):
            vname = mname[:-1] + vt
            lines.append(f"module {vname} ({ports_str});\n{body}\n{spec}\nendmodule\n")
            comb_count += 1

    OUT_LIB.write_text("\n".join(lines))
    print(f"Wrote {OUT_LIB} ({OUT_LIB.stat().st_size / 1024:.1f} KB, {comb_count} comb + seq + custom cells)")


if __name__ == "__main__":
    main()
