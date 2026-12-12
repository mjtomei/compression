#!/usr/bin/env python3
"""Step 1 of compression-cells: Audit & Unify all 17 Custom ASAP7 7nm GDS Cells.

Runs on windows-wsl (using /home/matt/eda/layout_venv/bin/python3) to:
  1. Merge all 17 existing custom GDS cells into one unified GDS:
     /home/matt/eda/fc_signoff/cells/gds/v5_custom_cells_ASAP7.gds
  2. Re-verify 48-rule KLayout DRC (=0) and KLayout LayoutToNetlist FinFET LVS (=exact)
     directly on every cell in the unified GDS.
  3. Extract clean 2.5D RC PEX subcircuits for all 17 cells into:
     /home/matt/eda/fc_signoff/cells/pex/<CELL>_pex.sp
  4. Emit one unified, TritonRoute-clean LEF:
     /home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef
  5. Emit one clean behavioral Verilog (iverilog/Verilator/Yosys-clean):
     /home/matt/eda/fc_signoff/cells/verilog/v5_custom_cells_behav.v
  6. Save audit JSON to /home/matt/eda/fc_signoff/cells/unify_audit.json
"""
import json
import sys
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
from gds_v5_drc_lvs_pex import LAYERS, run_asap7_drc, extract_lvs_and_pex

OUT_ROOT = Path("/home/matt/eda/fc_signoff/cells")
GDS_OUT  = OUT_ROOT / "gds" / "v5_custom_cells_ASAP7.gds"
LEF_OUT  = OUT_ROOT / "lef" / "v5_custom_cells_ASAP7.lef"
VER_OUT  = OUT_ROOT / "verilog" / "v5_custom_cells_behav.v"
PEX_DIR  = OUT_ROOT / "pex"

for d in (GDS_OUT.parent, LEF_OUT.parent, VER_OUT.parent, PEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Complete 17-cell inventory matching FULLCHIP_SIGNOFF_SPEC.md
# Tuple: (cell_name, src_gds, in_pins, out_pins, clk_pins, pg_out_pins, exp_nfet, exp_pfet, category)
CELL_SPECS = [
    # 1. v5 Physical Leaf & Bitslice Cells (10 cells)
    ("INV_1F_CUST",          "/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_1F_CUST.gds",
     ["A"], ["Y"], [], [], 1, 1, "comb_leaf"),
    ("INV_2F_CUST",          "/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_2F_CUST.gds",
     ["A"], ["Y"], [], [], 1, 1, "comb_leaf"),
    ("FA24_1F_CUST",         "/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_1F_CUST.gds",
     ["A", "B", "CI"], ["SN", "CON"], [], [], 12, 12, "comb_leaf"),
    ("FA24_2F_CUST",         "/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_2F_CUST.gds",
     ["A", "B", "CI"], ["SN", "CON"], [], [], 12, 12, "comb_leaf"),
    ("TCFF_1F_DUAL_CUST",    "/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/TCFF_1F_DUAL_CUST.gds",
     ["D0", "D1"], ["Q0", "Q1"], ["CLK"], [], 17, 17, "seq_ff"),
    ("B4_PPGEN_16T_CUST",    "/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/B4_PPGEN_16T_CUST.gds",
     ["XI", "XM1", "ONE", "TWO", "NEG", "NEGB"], ["PP"], [], [], 8, 8, "comb_leaf"),
    ("MIRROR1F_COMP42_GDS",  "/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_COMP42_GDS.gds",
     ["X0", "X1", "X2", "X3", "CI"], ["S", "C", "CO"], [], [], 27, 27, "comb_macro"),
    ("MIRROR1F_POP7_3_GDS",  "/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP7_3_GDS.gds",
     [f"X{i}" for i in range(7)], ["C0", "C1", "C2"], [], [], 50, 50, "comb_macro"),
    ("MIRROR1F_POP15_4_GDS", "/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP15_4_GDS.gds",
     [f"X{i}" for i in range(15)], ["B0", "B1", "B2", "B3"], [], [], 141, 141, "comb_macro"),
    ("CSA_ACC_1F_TCFF_GDS",  "/home/matt/eda/unrolled_v3_2m_v5_gds/macros/CSA_ACC_1F_TCFF_GDS.gds",
     ["CLR", "IN_B", "S_SH", "C_SH"], ["S_Q", "C_Q"], ["CLK"], [], 38, 38, "seq_ff"),

    # 2. 2-Phase Latch Cells (2 cells)
    ("LAT_H_1F_DUAL_CUST",   "/home/matt/eda/unrolled_v3_2m_v5_gds/latch_cells/LAT_H_1F_DUAL_CUST.gds",
     ["D0", "D1"], ["Q0", "Q1"], ["CLK"], [], 11, 11, "seq_latch_h"),
    ("LAT_L_1F_DUAL_CUST",   "/home/matt/eda/unrolled_v3_2m_v5_gds/latch_cells/LAT_L_1F_DUAL_CUST.gds",
     ["D0", "D1"], ["Q0", "Q1"], ["CLK"], [], 11, 11, "seq_latch_l"),

    # 3. LAGS Async & SRAM Bitcell (4 cells)
    ("LAGS_CELEM_1F_CUST",   "/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/LAGS_CELEM_1F_CUST.gds",
     ["A", "B"], ["Z"], [], [], 6, 6, "lags_async"),
    ("CCA_BIT_1F_CUST",      "/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/CCA_BIT_1F_CUST.gds",
     ["A", "B", "CI", "CIB"], ["CO", "COB", "DONE"], [], [], 17, 17, "lags_async"),
    ("CCA_BIT_RTZ_1F_CUST",  "/home/matt/eda/hetero_pr/v5_lags_islands/gds_rtz/cells/CCA_BIT_RTZ_1F_CUST.gds",
     ["EVALB", "A", "B", "CI", "CIB"], ["CO", "COB", "DONE"], [], [], 19, 19, "lags_async"),
    # Adopted fixed SRAM8T_ARRAY_BIT.gds from compression-sram (eliminates legacy BL-Q M2 short; 0/48 DRC, WWL=0 isolated!)
    ("SRAM8T_1F_BIT_CUST",   "/home/matt/eda/fc_signoff/sram/cells/SRAM8T_ARRAY_BIT.gds",
     ["WWL", "BL", "BLB", "RWL"], ["RBL"], [], [], 6, 2, "sram_bitcell"),

    # 4. Power-Gating Header (1 cell)
    ("PG_HDR_16F_CUST",      "/home/matt/eda/hetero_pr/v5_lags_opt_final/gds_pg/cells/PG_HDR_16F_CUST.gds",
     ["SLEEP"], [], [], ["VVDD"], 0, 8, "pg_header"),
]


def extract_pin_rects_from_cell(ly: db.Layout, cell: db.Cell, expected_pins: list[str]):
    """Read exact PR boundary (100/0) and M2/M3 pin rectangles directly from the unified GDS cell."""
    dbu = ly.dbu
    li_bnd = ly.find_layer(*LAYERS["bound"])
    bb = db.Region(cell.begin_shapes_rec(li_bnd)).merged().bbox()
    W = round((bb.right - bb.left) * dbu, 4)
    H = round((bb.top - bb.bottom) * dbu, 4)

    li_m2  = ly.find_layer(*LAYERS["m2"])
    li_m3  = ly.find_layer(*LAYERS["m3"])
    li_m2p = ly.find_layer(*LAYERS["m2_pin"])
    li_m3p = ly.find_layer(*LAYERS["m3_pin"])
    m2_reg = db.Region(cell.begin_shapes_rec(li_m2)).merged() if li_m2 is not None else db.Region()
    m3_reg = db.Region(cell.begin_shapes_rec(li_m3)).merged() if li_m3 is not None else db.Region()

    pin_rects = {}
    pin_metrics = {}
    # Extract M2 pins (plus M3 access bar if M2 pad < 54nm)
    if li_m2p is not None:
        for s in cell.shapes(li_m2p).each():
            if not s.is_text():
                continue
            pname = s.text.string
            if pname not in expected_pins:
                continue
            tx, ty = s.text.x, s.text.y
            probe = db.Box(tx - 16, ty - 16, tx + 16, ty + 16)
            hit = m2_reg.interacting(db.Region(probe))
            if not hit.is_empty():
                rects = []
                max_m2_w_nm = 0.0
                for poly in hit.each():
                    boxes = poly.decompose_trapezoids_to_boxes() if hasattr(poly, "decompose_trapezoids_to_boxes") else [poly.bbox()]
                    for b in boxes:
                        r = (round(b.left * dbu, 4), round(b.bottom * dbu, 4),
                             round(b.right * dbu, 4), round(b.top * dbu, 4))
                        rects.append(("M2", *r))
                        max_m2_w_nm = max(max_m2_w_nm, (r[2] - r[0]) * 1000.0)
                has_m3 = False
                if max_m2_w_nm < 54.0 and not m3_reg.is_empty():
                    hit3 = m3_reg.interacting(db.Region(probe))
                    for poly in hit3.each():
                        b = poly.bbox()
                        rects.append(("M3", round(b.left * dbu, 4), round(b.bottom * dbu, 4),
                                      round(b.right * dbu, 4), round(b.top * dbu, 4)))
                        has_m3 = True
                pin_rects[pname] = rects
                pin_metrics[pname] = {"max_m2_w_nm": round(max_m2_w_nm, 1), "has_m3_access": has_m3, "n_rects": len(rects)}

    # Also extract native M3 pins (e.g., orthogonal M3 bitlines BL/BLB/RBL in fixed SRAM8T_1F_BIT_CUST)
    if li_m3p is not None:
        for s in cell.shapes(li_m3p).each():
            if not s.is_text():
                continue
            pname = s.text.string
            if pname not in expected_pins or pname in pin_rects:
                continue
            tx, ty = s.text.x, s.text.y
            probe = db.Box(tx - 16, ty - 16, tx + 16, ty + 16)
            hit3 = m3_reg.interacting(db.Region(probe))
            if not hit3.is_empty():
                rects = []
                max_m3_h_nm = 0.0
                for poly in hit3.each():
                    boxes = poly.decompose_trapezoids_to_boxes() if hasattr(poly, "decompose_trapezoids_to_boxes") else [poly.bbox()]
                    for b in boxes:
                        r = (round(b.left * dbu, 4), round(b.bottom * dbu, 4),
                             round(b.right * dbu, 4), round(b.top * dbu, 4))
                        rects.append(("M3", *r))
                        max_m3_h_nm = max(max_m3_h_nm, (r[3] - r[1]) * 1000.0)
                pin_rects[pname] = rects
                pin_metrics[pname] = {"max_m2_w_nm": 0.0, "has_m3_access": True, "max_m3_h_nm": round(max_m3_h_nm, 1), "n_rects": len(rects)}

    missing = [p for p in expected_pins if p not in pin_rects]
    if missing:
        raise RuntimeError(f"Cell {cell.name} missing M2/M3 pin rectangles for {missing}")
    return W, H, pin_rects, pin_metrics


def build_unified():
    # 1. Create unified GDSII library (dbu = 0.00025 um = 4 dbu/nm, ASAP7 standard)
    uly = db.Layout()
    uly.dbu = 0.00025

    for cname, src_gds, *_ in CELL_SPECS:
        sly = db.Layout()
        sly.read(src_gds)
        assert abs(sly.dbu - uly.dbu) < 1e-9, f"DBU mismatch on {cname}: {sly.dbu} vs {uly.dbu}"
        scell = sly.cell(cname)
        if scell is None and cname == "SRAM8T_1F_BIT_CUST":
            scell = sly.cell("SRAM8T_ARRAY_BIT")
        assert scell is not None, f"Cell {cname} not found in {src_gds}"
        ucell = uly.create_cell(cname)
        # Copy all shapes on all layers into unified layout (normalize WBL/WBLB -> BL/BLB for SRAM8T_1F_BIT_CUST)
        for li_src in sly.layer_indices():
            linfo = sly.get_info(li_src)
            li_dst = uly.layer(linfo.layer, linfo.datatype)
            for shape in scell.shapes(li_src).each():
                if cname == "SRAM8T_1F_BIT_CUST" and shape.is_text():
                    t = shape.text
                    if t.string == "WBL":
                        ucell.shapes(li_dst).insert(db.Text("BL", t.trans))
                        continue
                    elif t.string == "WBLB":
                        ucell.shapes(li_dst).insert(db.Text("BLB", t.trans))
                        continue
                ucell.shapes(li_dst).insert(shape)

    uly.write(str(GDS_OUT))
    print(f"Wrote unified GDS (17 cells): {GDS_OUT}")

    # 2. Re-read unified GDS from disk and run full DRC + LVS + PEX + LEF extraction
    vly = db.Layout()
    vly.read(str(GDS_OUT))

    lef_lines = [
        "# Unified ASAP7 7nm Custom Cell Library (17 Signoff-Grade GDS Cells)",
        "VERSION 5.8 ;",
        'BUSBITCHARS "[]" ;',
        'DIVIDERCHAR "/" ;',
        "UNITS",
        "  DATABASE MICRONS 1000 ;",
        "END UNITS",
        "",
    ]

    audit = {}
    for cname, src_gds, in_pins, out_pins, clk_pins, pg_out_pins, exp_n, exp_p, cat in CELL_SPECS:
        cell = vly.cell(cname)
        assert cell is not None, f"Unified GDS missing {cname}"
        all_sig_pins = clk_pins + in_pins + out_pins + pg_out_pins

        drc = run_asap7_drc(vly, cell)
        pex = extract_lvs_and_pex(vly, cell, cname, pin_order=all_sig_pins + ["VDD", "VSS"])
        W, H, pin_rects, pin_metrics = extract_pin_rects_from_cell(vly, cell, all_sig_pins)

        assert drc["total_drc_errs"] == 0, f"DRC FAILED on {cname}: {drc}"
        assert pex["n_nfet"] == exp_n and pex["n_pfet"] == exp_p, (
            f"LVS FET count mismatch on {cname}: got {pex['n_nfet']}N+{pex['n_pfet']}P, exp {exp_n}N+{exp_p}P"
        )
        w_grid_ok = abs(W / 0.054 - round(W / 0.054)) < 1e-4
        h_grid_ok = abs(H / 0.270 - round(H / 0.270)) < 1e-4
        assert w_grid_ok and h_grid_ok, f"Grid mismatch on {cname}: {W}x{H}"

        # Write extracted 2.5D PEX subcircuit
        pex_path = PEX_DIR / f"{cname}_pex.sp"
        pex_path.write_text(pex["pex_subckt"])

        # Emit LEF MACRO
        lef_lines += [
            f"MACRO {cname}",
            "  CLASS CORE ;",
            f"  FOREIGN {cname} 0.000 0.000 ;",
            "  ORIGIN 0.000 0.000 ;",
            f"  SIZE {W:.4f} BY {H:.4f} ;",
            "  SYMMETRY X Y ;",
            "  SITE asap7sc7p5t ;",
        ]
        for pn in all_sig_pins:
            if pn in pg_out_pins:
                pdir, puse = "INOUT", "POWER"
            elif pn in out_pins:
                pdir, puse = "OUTPUT", "SIGNAL"
            elif pn in clk_pins:
                pdir, puse = "INPUT", "CLOCK"
            else:
                pdir, puse = "INPUT", "SIGNAL"
            lef_lines += [
                f"  PIN {pn}",
                f"    DIRECTION {pdir} ;",
                f"    USE {puse} ;",
                "    PORT",
            ]
            for lyr in ("M2", "M3"):
                lrects = [(x0, y0, x1, y1) for rl, x0, y0, x1, y1 in pin_rects[pn] if rl == lyr]
                if lrects:
                    lef_lines.append(f"      LAYER {lyr} ;")
                    for x0, y0, x1, y1 in lrects:
                        lef_lines.append(f"        RECT {x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f} ;")
            lef_lines += [
                "    END",
                f"  END {pn}",
            ]

        # Standard ASAP7 7.5T M1 abutment rails (VSS at even rows 0, 2, ...; VDD at odd rows 1, 3, ...)
        n_rows = max(1, int(round(H / 0.270)))
        vss_rects = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(0, n_rows + 1, 2)]
        vdd_rects = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(1, n_rows + 1, 2)]
        lef_lines += [
            "  PIN VDD",
            "    DIRECTION INOUT ;",
            "    USE POWER ;",
            "    SHAPE ABUTMENT ;",
            "    PORT",
            "      LAYER M1 ;",
            *vdd_rects,
            "    END",
            "  END VDD",
            "  PIN VSS",
            "    DIRECTION INOUT ;",
            "    USE GROUND ;",
            "    SHAPE ABUTMENT ;",
            "    PORT",
            "      LAYER M1 ;",
            *vss_rects,
            "    END",
            "  END VSS",
            "  OBS",
            "    LAYER M1 ;",
            f"      RECT 0.0180 0.0180 {W - 0.0180:.4f} {H - 0.0180:.4f} ;",
            "  END",
            f"END {cname}",
            "",
        ]

        audit[cname] = {
            "category": cat,
            "src_gds": src_gds,
            "pex_sp": str(pex_path),
            "w_um": W,
            "h_um": H,
            "area_um2": round(W * H, 5),
            "n_cpp": int(round(W / 0.054)),
            "n_rows": n_rows,
            "drc_errs": drc["total_drc_errs"],
            "drc_rules_checked": drc["rules_checked"],
            "n_nfet": pex["n_nfet"],
            "n_pfet": pex["n_pfet"],
            "n_fets": pex["n_fets"],
            "fin_hist": pex["fin_hist"],
            "tot_sig_cap_ff": pex["tot_sig_cap_ff"],
            "in_pins": in_pins,
            "out_pins": out_pins,
            "clk_pins": clk_pins,
            "pg_out_pins": pg_out_pins,
            "pin_metrics": pin_metrics,
        }
        print(
            f"  [OK] {cname:22s}: {W:.3f}x{H:.3f} ({W*H:.4f}um2) | DRC=0/{drc['rules_checked']} | "
            f"LVS={pex['n_nfet']:3d}N+{pex['n_pfet']:3d}P | SigCap={pex['tot_sig_cap_ff']:6.2f}fF"
        )

    lef_lines.append("END LIBRARY")
    LEF_OUT.write_text("\n".join(lef_lines) + "\n")
    print(f"Wrote unified LEF (17 cells): {LEF_OUT}")

    # 3. Emit unified, clean behavioral Verilog for all 17 cells (matching exact Liberty pin names & polarities)
    behav_v = """// Unified Behavioral Verilog for All 17 Custom ASAP7 7nm GDS Cells
// Clean for iverilog, Verilator (--lint-only / sim), and Yosys LEC.
`timescale 1ps/1ps

// 1. Leaf Combinational Cells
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

// 2. Fused Bit-Slice Combinational Macros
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

// 3. Sequential Flip-Flop & Fused CSA Accumulator Cells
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

// 4. 2-Phase Transparent Latch Cells
/* verilator lint_off LATCH */
module LAT_H_1F_DUAL_CUST (
  input wire CLK, input wire D0, input wire D1,
  output reg Q0, output reg Q1
);
`ifndef SYNTHESIS
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
`endif
  always @(*) begin
    if (CLK) begin
      Q0 = D0;
      Q1 = D1;
    end
  end
endmodule

module LAT_L_1F_DUAL_CUST (
  input wire CLK, input wire D0, input wire D1,
  output reg Q0, output reg Q1
);
`ifndef SYNTHESIS
  initial begin Q0 = 1'b0; Q1 = 1'b0; end
`endif
  always @(*) begin
    if (!CLK) begin
      Q0 = D0;
      Q1 = D1;
    end
  end
endmodule

// 5. LAGS Asynchronous Handshake, Dual-Rail CCA, & 8T SRAM Bitcell
module LAGS_CELEM_1F_CUST (input wire A, input wire B, output reg Z);
`ifndef SYNTHESIS
  initial Z = 1'b0;
`endif
  always @(*) begin
    if (A & B)        Z = 1'b1;
    else if (~A & ~B) Z = 1'b0;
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

module CCA_BIT_RTZ_1F_CUST (
  input wire EVALB, input wire A, input wire B, input wire CI, input wire CIB,
  output wire CO, output wire COB, output wire DONE
);
  assign CO   = (~EVALB) & ((A & B) | ((A | B) & CI));
  assign COB  = (~EVALB) & ((~A & ~B) | ((~A | ~B) & CIB));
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
/* verilator lint_on LATCH */

// 6. MTCMOS Power-Gating Header Switch
module PG_HDR_16F_CUST (input wire SLEEP, output wire VVDD);
  assign VVDD = ~SLEEP;
endmodule
"""
    VER_OUT.write_text(behav_v)
    print(f"Wrote unified behavioral Verilog (17 cells): {VER_OUT}")

    audit_path = OUT_ROOT / "unify_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"Wrote audit JSON: {audit_path}")


if __name__ == "__main__":
    build_unified()
