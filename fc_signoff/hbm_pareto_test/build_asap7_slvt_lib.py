#!/usr/bin/env python3
"""Generate clean ASAP7 SLVT (_SL) & RVT (_R) behavioral Verilog library from official ASAP7 PDK files.

Emits:
  - asap7_slvt_iverilog.v  : Official ASAP7 combinational truth tables + X-propagating DFFASRHQNx1 (for iverilog gate-level X-prop audit!)
  - asap7_slvt_verilator.v : Clean zero-UDP Verilog for high-speed Verilator simulation of 32-PC post-route netlists!
"""
from __future__ import annotations

import re
from pathlib import Path

NET_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/netlists")


def parse_pdk_comb_modules() -> dict[str, tuple[str, list[str], str]]:
    """Extract all combinational modules from official ASAP7 PDK *_RVT_TT_*.v (excluding specify blocks & delays)."""
    files = [
        NET_DIR / "asap7sc7p5t_INVBUF_RVT_TT_201020.v",
        NET_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_201020.v",
        NET_DIR / "asap7sc7p5t_AO_RVT_TT_201020.v",
        NET_DIR / "asap7sc7p5t_OA_RVT_TT_201020.v",
    ]
    mods = {}
    for fp in files:
        txt = fp.read_text()
        # Remove // comments and /* */ comments
        txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        txt = re.sub(r"//.*", "", txt)
        # Strip specify ... endspecify blocks (timing annotations)
        txt = re.sub(r"\bspecify\b.*?\bendspecify\b", "", txt, flags=re.S)
        for m in re.finditer(r"\bmodule\s+(\w+)\s*\(([^)]*)\)\s*;(.*?)\bendmodule\b", txt, re.S):
            mname, ports, body = m.group(1), m.group(2), m.group(3)
            # Clean out `ifdef / `else / `endif and `#(...)` delays if any
            body = re.sub(r"`\w+.*", "", body)
            mods[mname] = (ports.strip(), body.strip())
    return mods


def emit_libs():
    mods = parse_pdk_comb_modules()
    print(f"Parsed {len(mods)} combinational modules from official ASAP7 PDK Verilog.")

    # Sequential + tie cells used by OpenROAD SLVT/RVT flows
    seq_common = """
module TIEHIx1_ASAP7_75t_SL (output wire H);
  assign H = 1'b1;
endmodule
module TIELOx1_ASAP7_75t_SL (output wire L);
  assign L = 1'b0;
endmodule
module TIEHIx1_ASAP7_75t_R (output wire H);
  assign H = 1'b1;
endmodule
module TIELOx1_ASAP7_75t_R (output wire L);
  assign L = 1'b0;
endmodule
"""
    # Exact ASAP7 DFFASRHQNx1 truth table:
    #   RESETN = active-LOW async reset (RESETN==0 -> Q=0 -> QN=1!)
    #   SETN   = active-LOW async set   (SETN==0   -> Q=1 -> QN=0!)
    #   CLK    = posedge clock          (QN <= ~D!)
    #   Notice: in iverilog, reg qn starts as 1'bx until rst_n pulses low -> TRUE X-propagation audit!
    seq_cells_template = """
module DFFASRHQNx1_ASAP7_75t_{vt} (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (!SETN)        QN <= #0.02 1'b0;
    else if (!RESETN) QN <= #0.02 1'b1;
    else              QN <= #0.02 ~D;
  end
endmodule
module DFFASRHQNx2_ASAP7_75t_{vt} (output reg QN, input wire D, input wire RESETN, input wire SETN, input wire CLK);
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (!SETN)        QN <= #0.02 1'b0;
    else if (!RESETN) QN <= #0.02 1'b1;
    else              QN <= #0.02 ~D;
  end
endmodule
module DFFHQNx1_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
  always @(posedge CLK) QN <= #0.02 ~D;
endmodule
module DFFHQNx2_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
  always @(posedge CLK) QN <= #0.02 ~D;
endmodule
module DFFHQNx3_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
  always @(posedge CLK) QN <= #0.02 ~D;
endmodule
module DFFLQNx1_ASAP7_75t_{vt} (output reg QN, input wire D, input wire CLK);
  always @(negedge CLK) QN <= #0.02 ~D;
endmodule
module ICGx1_ASAP7_75t_{vt} (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat;
  always @(*) if (!CLK) en_lat = ENA | SE;
  assign GCLK = CLK & en_lat;
endmodule
module ICGx2_ASAP7_75t_{vt} (output wire GCLK, input wire CLK, input wire ENA, input wire SE);
  reg en_lat;
  always @(*) if (!CLK) en_lat = ENA | SE;
  assign GCLK = CLK & en_lat;
endmodule
"""

    lines = ["`timescale 1ns/1ps", "// Auto-generated Official ASAP7 7nm SLVT + RVT Behavioral Sim Library", seq_common]
    for vt in ("SL", "R", "L"):
        lines.append(seq_cells_template.format(vt=vt))

    for mname, (ports, body) in sorted(mods.items()):
        if not mname.endswith("_75t_R"):
            continue
        if mname.startswith("TIE"):
            continue
        for vt in ("SL", "R"):
            vname = mname[:-1] + vt
            lines.append(f"module {vname} ({ports});\n{body}\nendmodule\n")

    out_p = NET_DIR / "asap7_slvt_behav.v"
    out_p.write_text("\n".join(lines))
    print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    emit_libs()
