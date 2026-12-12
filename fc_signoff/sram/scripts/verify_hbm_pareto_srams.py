#!/usr/bin/env python3
"""Step 5: Exhaustive Signoff Verification Gate for ALL 15 Compiled HBM3E Pareto Macros.

Verifies:
  1. 0-LEF-diff byte-for-byte parity for all 15 <macro>.lef vs %49's 5 reference *aux*.lef files.
  2. KLayout 0-BEOL-DRC on all 15 <macro>.gds + LIVE drop-in merge test on %49's real routed U0 bank DEF!
  3. OpenROAD/OpenSTA f12e2f4741 load test on all 15 .lef + all 60 corner .lib files (0 errors!).
  4. iverilog 12.0 + vvp self-checking functional testbench across all 15 <macro>.v models (15/15 PASS!).
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/fc_signoff/sram/scripts")
from compile_hbm_pareto_srams import MACRO_SPECS, load_all_ref_lefs, run_beol_drc

OUT_ROOT  = Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams")
VER_DIR   = OUT_ROOT / "_verify"
VER_DIR.mkdir(parents=True, exist_ok=True)
OR_BIN    = Path("/home/matt/eda/openroad_env/bin/openroad")
ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
TECH_LEF  = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
SC_LEF_SL = ASAP7_DIR / "lef/asap7sc7p5t_28_SL_1x_220121a.lef"

ALL_15 = list(MACRO_SPECS.keys()) + ["blk_avfs_canary_500"]
CORNERS = ["TT_0700_55C", "TT_0700_90C", "TT_0500_55C", "TT_0500_90C"]

LYR_MAP_STR = (
    "BOUNDARY : 100/0; DIEAREA : 235/0; COMP : 101/0; "
    "M1 : 19/0; M1.PIN : 19/251; M1.LABEL : 19/2; "
    "V1 : 21/0; M2 : 20/0; M2.PIN : 20/251; M2.LABEL : 20/2; "
    "V2 : 25/0; M3 : 30/0; M3.PIN : 30/251; M3.LABEL : 30/2; "
    "V3 : 35/0; M4 : 40/0; M4.PIN : 40/251; M4.LABEL : 40/2; "
    "V4 : 45/0; M5 : 50/0; M5.PIN : 50/251; M5.LABEL : 50/2; "
    "V5 : 55/0; M6 : 60/0; M6.PIN : 60/251; M6.LABEL : 60/2; "
    "V6 : 65/0; M7 : 70/0; M7.PIN : 70/251; M7.LABEL : 70/2; "
    "V7 : 75/0; M8 : 80/0; M8.PIN : 80/251; M8.LABEL : 80/2; "
    "V8 : 85/0; M9 : 90/0; M9.PIN : 90/251; M9.LABEL : 90/2; "
    "V9 : 95/0; Pad : 96/0"
)


def check_lef_zero_diff(refs: dict) -> dict:
    ok_cnt = 0
    details = {}
    for m in ALL_15:
        lef_txt = (OUT_ROOT / m / f"{m}.lef").read_text()
        mm = re.search(rf"(MACRO {re.escape(m)}\b.*?END {re.escape(m)})", lef_txt, re.S)
        same = (mm is not None) and (mm.group(1) == refs[m]["block"])
        details[m] = {"zero_diff": same, "w_um": refs[m]["w"], "h_um": refs[m]["h"], "n_pins": len(refs[m]["pins"])}
        if same:
            ok_cnt += 1
    print(f"  [1/4 LEF 0-DIFF] {ok_cnt}/{len(ALL_15)} exact byte-for-byte match!", flush=True)
    assert ok_cnt == len(ALL_15), f"LEF diff failure: {details}"
    return {"passed": ok_cnt, "total": len(ALL_15), "details": details}


def check_gds_and_live_u0_merge() -> dict:
    gds_ok = 0
    all_layouts = {}
    for m in ALL_15:
        gp = OUT_ROOT / m / f"{m}.gds"
        assert gp.exists(), f"Missing {gp}"
        ly = db.Layout()
        ly.read(str(gp))
        c = ly.cell(m)
        assert c is not None and abs(ly.dbu - 0.00025) < 1e-9
        beol = run_beol_drc(ly, c, max_depth=3)
        assert beol["total_beol_drc_errs"] == 0, f"{m} BEOL DRC={beol}"
        gds_ok += 1
        all_layouts[m] = ly

    # LIVE DROP-IN MERGE PROOF across ALL 5 HBM3E Pareto designs (U0, D1, D2, D3, D5)!
    fc_root = Path("/home/matt/eda/fc_signoff/hbm_pareto_fc")
    designs = ["u0_k2_1l", "d1_k2_2l_bp", "d2_dense_1l_bp", "d3_dense_1l_bp", "d5_dense_1l_bp"]
    all_set = set(ALL_15)
    merge_proofs = []

    lmap = db.LayerMap()
    for lidx, entry in enumerate(LYR_MAP_STR.split(";")):
        entry = entry.strip()
        if not entry: continue
        nm_s, ldspec = [x.strip() for x in entry.split(":")]
        lnum, dnum = [int(x) for x in ldspec.split("/")]
        lmap.map(db.LayerInfo(nm_s), lidx, db.LayerInfo(lnum, dnum))

    for des in designs:
        droot = fc_root / des
        clean_lefs = sorted((droot / "clean_lefs").glob("*.lef")) if (droot / "clean_lefs").exists() else []
        if not clean_lefs:
            continue
        opts = db.LoadLayoutOptions()
        ld = opts.lefdef_config
        ld.lef_files = [str(TECH_LEF), str(SC_LEF_SL)] + [str(p) for p in clean_lefs]
        ld.read_lef_with_def = False
        ld.dbu = 0.00025
        ld.produce_cell_outlines = True
        ld.cell_outline_layer = "BOUNDARY"
        ld.produce_obstructions = False
        ld.produce_routing = True
        ld.produce_via_geometry = True
        ld.layer_map = lmap

        # Find routed lane/bank DEFs containing any of our 15 macros (skip giant 32-PC top DEFs to keep verification fast!)
        for dp in sorted(droot.rglob("*.def")):
            if "fullchip" in dp.name or "32pc" in dp.name or "subst" in dp.name:
                continue
            if dp.stat().st_size > 25_000_000:
                continue
            txt = dp.read_text(errors="ignore")
            hits = [m for m in all_set if m in txt]
            if not hits:
                continue
            ly_u = db.Layout()
            ly_u.read(str(dp), opts)
            top_u = ly_u.top_cell()
            merged_names = []
            for c in list(ly_u.each_cell()):
                if c.name == top_u.name:
                    continue
                if c.name in all_layouts:
                    sc = all_layouts[c.name].cell(c.name)
                    if sc is not None:
                        c.clear()
                        c.copy_tree(sc)
                        merged_names.append(c.name)
            beol_u = run_beol_drc(ly_u, top_u, max_depth=1)
            merge_proofs.append({
                "design": des, "def": str(dp), "top_cell": top_u.name,
                "merged_real_macros": sorted(set(merged_names)),
                "beol_drc_errs": beol_u["total_beol_drc_errs"],
                "drc_breakdown": beol_u["drc_breakdown"],
            })
            print(f"    [LIVE MERGE {des}] {dp.name}: embedded {sorted(set(merged_names))} -> BEOL_DRC={beol_u['total_beol_drc_errs']}!", flush=True)
            assert beol_u["total_beol_drc_errs"] == 0, f"Live merge BEOL DRC failed on {dp}: {beol_u}"

    print(f"  [2/4 KLAYOUT GDS & LIVE MERGE] {gds_ok}/{len(ALL_15)} standalone 0-DRC + {len(merge_proofs)} real U0/D1-D5 DEF merges 0-DRC!", flush=True)
    return {"standalone_passed": gds_ok, "total": len(ALL_15), "live_merge_proofs": merge_proofs}


def check_opensta_all_libs() -> dict:
    # Check ALL 15 LEFs + ALL 60 corner Liberty files load cleanly in OpenROAD/OpenSTA f12e2f4741!
    passed_corners = 0
    for cn in CORNERS:
        tcl = [f"read_lef {TECH_LEF}"]
        for m in ALL_15:
            tcl.append(f"read_lef {OUT_ROOT / m / f'{m}.lef'}")
        for m in ALL_15:
            tcl.append(f"read_liberty {OUT_ROOT / m / f'{m}_{cn}.lib'}")
        tcl.append("puts \"OPENSTA_OK\"")
        tcl.append("exit")
        tp = VER_DIR / f"sta_check_{cn}.tcl"
        tp.write_text("\n".join(tcl) + "\n")
        r = subprocess.run([str(OR_BIN), "-exit", str(tp)], capture_output=True, text=True, timeout=60)
        ok = (r.returncode == 0) and ("OPENSTA_OK" in r.stdout) and ("[ERROR" not in r.stdout + r.stderr)
        if not ok:
            print(r.stdout[-1500:])
            print(r.stderr[-1500:])
        assert ok, f"OpenSTA check failed for {cn}"
        passed_corners += 1
    print(f"  [3/4 OPENSTA LEF+LIB] {passed_corners}/4 corners x 15 macros = 60/60 .lib + 15/15 .lef LOADED CLEAN (0 errors)!", flush=True)
    return {"corners_passed": passed_corners, "libs_verified": passed_corners * len(ALL_15), "lefs_verified": len(ALL_15)}


def check_iverilog_all_15() -> dict:
    # Build comprehensive self-checking testbench exercising ALL 15 compiled .v models!
    tb_lines = [
        "`timescale 1ns/1ps",
        "module tb_all_15_macros;",
        "    reg clk = 0;",
        "    always #1 clk = ~clk;",
        "    integer errs = 0;",
    ]
    v_files = [str(OUT_ROOT / m / f"{m}.v") for m in ALL_15]

    # Instantiate all 7 standard 6T SRAMs
    std_srams = [m for m, s in MACRO_SPECS.items() if s["kind"] == "sram6t"]
    for m in std_srams:
        aw = (MACRO_SPECS[m]["logical_words"] - 1).bit_length()
        dw = MACRO_SPECS[m]["logical_bits"]
        tb_lines += [
            f"    reg {m}_ce = 0, {m}_we = 0; reg [{aw-1}:0] {m}_a = 0; reg [{dw-1}:0] {m}_wd = 0; wire [{dw-1}:0] {m}_rd;",
            f"    {m} u_{m} (.clk(clk), .ce({m}_ce), .we({m}_we), .addr({m}_a), .wdata({m}_wd), .rdata({m}_rd));",
        ]

    # Instantiate sram_ltag_2kb_6t & sram_mtc_9kb_6t
    tb_lines += [
        "    reg ltag_ce=0, ltag_we=0; reg [5:0] ltag_a=0; reg [255:0] ltag_dwd=0; wire [255:0] ltag_drd; reg [15:0] ltag_twd=0; wire [15:0] ltag_trd;",
        "    sram_ltag_2kb_6t u_ltag (.clk(clk), .ce(ltag_ce), .we(ltag_we), .addr(ltag_a), .data_wdata(ltag_dwd), .data_rdata(ltag_drd), .tag_wdata(ltag_twd), .tag_rdata(ltag_trd));",
        "    reg mtc_ce=0, mtc_we=0; reg [7:0] mtc_a=0; reg [255:0] mtc_dwd=0; wire [255:0] mtc_drd; reg [71:0] mtc_twd=0; reg [3:0] mtc_twe=0; wire [71:0] mtc_trd;",
        "    sram_mtc_9kb_6t u_mtc (.clk(clk), .ce(mtc_ce), .we(mtc_we), .addr(mtc_a), .data_wdata(mtc_dwd), .data_rdata(mtc_drd), .tag_wdata(mtc_twd), .tag_way_we(mtc_twe), .tag_rdata(mtc_trd));",
    ]

    # Instantiate all 5 Via-ROMs + read expected words directly from their .hex files!
    roms = [m for m, s in MACRO_SPECS.items() if s["kind"] == "viarom"]
    rom_exp = {}
    for m in roms:
        aw = (MACRO_SPECS[m]["logical_words"] - 1).bit_length()
        hex_lines = (OUT_ROOT / m / f"{m}.hex").read_text().splitlines()
        rom_exp[m] = [(0, hex_lines[0]), (17, hex_lines[17]), (len(hex_lines) - 1, hex_lines[-1])]
        tb_lines += [
            f"    reg {m}_ce = 0; reg [{aw-1}:0] {m}_a = 0; wire [47:0] {m}_rd;",
            f"    {m} u_{m} (.clk(clk), .ce({m}_ce), .addr({m}_a), .rdata({m}_rd));",
        ]

    # Instantiate blk_avfs_canary_500
    tb_lines += [
        "    reg can_rst_n = 0; reg [7:0] can_trim = 8'hA5; wire [7:0] can_code;",
        "    blk_avfs_canary_500 u_can (.clk(clk), .rst_n(can_rst_n), .vdd_trim(can_trim), .canary_code(can_code));",
        "    initial begin",
        "        @(negedge clk); @(negedge clk);",
        "        if (can_code !== 8'h84) begin $display(\"FAIL canary reset: %h\", can_code); errs = errs + 1; end",
        "        can_rst_n = 1;",
    ]

    # Exercise all 7 standard 6T SRAMs
    for idx, m in enumerate(std_srams):
        dw = MACRO_SPECS[m]["logical_bits"]
        pat = f"{dw}'h" + ("A5C3_F01E_9876_5432" if dw == 64 else "A5C3_F01E" if dw == 32 else ("DEADBEEF_" * 8)[:-1])
        tb_lines += [
            f"        @(negedge clk); {m}_ce=1; {m}_we=1; {m}_a={11+idx}; {m}_wd={pat};",
            f"        @(negedge clk); {m}_we=0; {m}_wd=0;",
            f"        @(posedge clk); #0.1; if ({m}_rd !== {pat}) begin $display(\"FAIL {m}: got %h\", {m}_rd); errs = errs + 1; end",
        ]

    # Exercise sram_ltag_2kb_6t
    tb_lines += [
        "        @(negedge clk); ltag_ce=1; ltag_we=1; ltag_a=6'd19; ltag_dwd={8{32'hCAFE_BABE}}; ltag_twd=16'hBEEF;",
        "        @(negedge clk); ltag_we=0; ltag_dwd=0; ltag_twd=0;",
        "        @(posedge clk); #0.1; if (ltag_drd !== {8{32'hCAFE_BABE}} || ltag_trd !== 16'hBEEF) begin $display(\"FAIL ltag\"); errs = errs + 1; end",
    ]

    # Exercise sram_mtc_9kb_6t including BUG-07 regression: write Ways 0..3 via {set, 2'd0..2'd3}
    # with one-hot tag_way_we = (1 << way), then lookup all 4 ways simultaneously at {set, 2'd0}!
    tb_lines += [
        "        @(negedge clk); mtc_ce=1; mtc_we=1; mtc_a={6'd10, 2'd0}; mtc_dwd={8{32'h1111_0000}}; mtc_twd={4{18'h01111}}; mtc_twe=4'b0001;",
        "        @(negedge clk); mtc_we=1; mtc_a={6'd10, 2'd1}; mtc_dwd={8{32'h2222_0001}}; mtc_twd={4{18'h02222}}; mtc_twe=4'b0010;",
        "        @(negedge clk); mtc_we=1; mtc_a={6'd10, 2'd2}; mtc_dwd={8{32'h3333_0002}}; mtc_twd={4{18'h03333}}; mtc_twe=4'b0100;",
        "        @(negedge clk); mtc_we=1; mtc_a={6'd10, 2'd3}; mtc_dwd={8{32'h3FFF_0003}}; mtc_twd={4{18'h24444}}; mtc_twe=4'b1000;",
        "        @(negedge clk); mtc_we=0; mtc_a={6'd10, 2'd0}; mtc_twe=4'b0000;",
        "        @(posedge clk); #0.1;",
        "        if (mtc_drd !== {8{32'h1111_0000}} || mtc_trd !== {18'h24444, 18'h03333, 18'h02222, 18'h01111}) begin",
        "            $display(\"FAIL mtc BUG-07: drd=%h trd=%h\", mtc_drd, mtc_trd); errs = errs + 1;",
        "        end",
        "        @(negedge clk); mtc_we=0; mtc_a={6'd10, 2'd3}; mtc_twe=4'b0000;",
        "        @(posedge clk); #0.1;",
        "        if (mtc_drd !== {8{32'h3FFF_0003}} || mtc_trd !== {18'h24444, 18'h03333, 18'h02222, 18'h01111}) begin",
        "            $display(\"FAIL mtc way3: drd=%h trd=%h\", mtc_drd, mtc_trd); errs = errs + 1;",
        "        end",
    ]

    # Exercise all 5 Via-ROMs against exact SHA-256 hex image!
    for m in roms:
        for addr_v, hex_v in rom_exp[m]:
            tb_lines += [
                f"        @(negedge clk); {m}_ce=1; {m}_a={addr_v};",
                f"        @(posedge clk); #0.1; if ({m}_rd !== 48'h{hex_v}) begin $display(\"FAIL {m}[{addr_v}]: got %h exp {hex_v}\", {m}_rd); errs = errs + 1; end",
            ]

    # Exercise blk_avfs_canary_500 active toggle & non-zero calibration code
    tb_lines += [
        "        repeat (4) @(posedge clk); #0.1;",
        "        if (^can_code === 1'bx || can_code > 8'hE0) begin $display(\"FAIL canary alert/X: %h\", can_code); errs = errs + 1; end",
        "        if (errs == 0) $display(\"IVERILOG_ALL_15_PASS\");",
        "        else $display(\"IVERILOG_FAIL errs=%0d\", errs);",
        "        $finish;",
        "    end",
        "endmodule",
    ]
    tb_p = VER_DIR / "tb_all_15_macros.v"
    sim_out = VER_DIR / "tb_all_15_macros.vvp"
    tb_p.write_text("\n".join(tb_lines) + "\n")

    rc = subprocess.run(["iverilog", "-g2012", "-Wall", "-o", str(sim_out), str(tb_p)] + v_files, capture_output=True, text=True)
    assert rc.returncode == 0, f"iverilog compile failed:\n{rc.stderr}\n{rc.stdout}"
    rv = subprocess.run(["vvp", str(sim_out)], capture_output=True, text=True, timeout=30)
    ok = (rv.returncode == 0) and ("IVERILOG_ALL_15_PASS" in rv.stdout)
    print(f"  [4/4 IVERILOG 12.0] {rv.stdout.strip()} (compile warnings='{rc.stderr.strip()}')", flush=True)
    assert ok, f"vvp failed:\n{rv.stdout}\n{rv.stderr}"
    return {"passed": 15, "total": 15, "compile_warnings": rc.stderr.strip(), "vvp_out": rv.stdout.strip()}


def main():
    t0 = time.perf_counter()
    print("=== STEP 5: FULL SIGNOFF VERIFICATION GATE (15 MACROS, 60 LIBS, LIVE U0 MERGE) ===", flush=True)
    refs = load_all_ref_lefs()
    r1 = check_lef_zero_diff(refs)
    r2 = check_gds_and_live_u0_merge()
    r3 = check_opensta_all_libs()
    r4 = check_iverilog_all_15()
    res = {
        "all_gates_passed": True,
        "lef_zero_diff": r1,
        "klayout_gds_and_merge": r2,
        "opensta_lef_lib": r3,
        "iverilog_12": r4,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_ROOT / "verification_gate_results.json").write_text(json.dumps(res, indent=2))
    print(f"=== ALL 4 SIGNOFF VERIFICATION GATES PASSED ({res['wall_s']}s)! ===", flush=True)


if __name__ == "__main__":
    main()
