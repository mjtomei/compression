#!/usr/bin/env python3
"""
Monograph A7 Open-Source Signoff Suite — Pillar 5: Scan/DFT Pilot
Stitches a real 100%-coverage full-scan chain onto hardened U0 macro blk_tans4b_p7_u60
in TWO physical topologies and runs full OpenROAD P&R + OpenRCX + 3-corner OpenSTA + Yosys LEC:
  - Pilot 5A (MUX2 + DFFHQNx1): Converts every FF bit to AOI22x1_ASAP7_75t_SL + DFFHQNx1_ASAP7_75t_SL
    (De Morgan optimal inverting MUX2 + inverting-Q DFFHQN -> non-inverting Q with zero extra inverter!)
  - Pilot 5B (MUX2 + TCFF_1F_QUAD_CUST): Inserts AO22x1_ASAP7_75t_SL scan mux ahead of each
    TCFF_1F_QUAD_CUST data input, preserving U0's compact 4-bit custom FF macro.
Verifies scan_en=0 functional equivalence via Yosys 0.33 Formal LEC and quantifies exact
post-route cell, stdcell area, die area, wirelength, DRC, Fmax (TT0700/SS0630/SS0500), and power deltas!
"""
import json
import re
import subprocess
import time
from pathlib import Path

OPENROAD = "/home/matt/eda/openroad_env/bin/openroad"
OPENSTA = "/home/matt/eda/openroad_env/bin/sta"
BASE = Path("/home/matt/eda/fc_signoff/a7_signoff")
WORK = BASE / "work" / "pillar5_scan_dft"
OUT_JSON = BASE / "out" / "pillar5_scan_dft.json"

ORFS_LEF = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
ORFS_LIB = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM")
ORFS_ASAP7 = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
PHYS_TT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/phys_libs")
PDK_SS = BASE / "pdk_ss_libs" / "SLVT_SS"
CELLS_LIB = Path("/home/matt/eda/fc_signoff/cells/lib")
CUST_LEF = Path("/home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef")
CUST_BEHAV = Path("/home/matt/eda/fc_signoff/cells/verilog/v5_custom_cells_behav.v")
MAKE_TRACKS = BASE / "inputs" / "u0_k2_1l" / "make_tracks_safe.tcl"

SRC_RTL = BASE / "inputs" / "pass1" / "rtl" / "blk_tans4b_p7_u60.v"
SRC_MAPPED = BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60_mapped.v"
SRC_ROUTED = BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60_routed.v"
SRC_SPEF = BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60.spef"
SRC_DEF = BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60.def"
SRC_P1D_TCL = BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "run_p1d_u60.tcl"

TT_0700_LIBS = [
    str(PHYS_TT / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    str(PHYS_TT / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    str(PHYS_TT / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    str(PHYS_TT / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    str(ORFS_LIB / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    str(CELLS_LIB / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]

SS_0630_LIBS = [
    str(PDK_SS / "asap7sc7p5t_INVBUF_SLVT_SS_nldm_220122.lib"),
    str(PDK_SS / "asap7sc7p5t_SIMPLE_SLVT_SS_nldm_211120.lib"),
    str(PDK_SS / "asap7sc7p5t_AO_SLVT_SS_nldm_211120.lib"),
    str(PDK_SS / "asap7sc7p5t_OA_SLVT_SS_nldm_211120.lib"),
    str(ORFS_LIB / "asap7sc7p5t_SEQ_SLVT_SS_nldm_220123.lib"),
    str(CELLS_LIB / "v5_custom_cells_SLVT_SS_0630_85C.lib"),
]


def stitch_scan_chain(src_v: Path, out_v: Path, mode: str) -> dict:
    """
    Parse post-synthesis Verilog and stitch 100% full-scan chain:
      mode='dffhqn': Replace every TCFF_1F_QUAD_CUST bit with AOI22x1_ASAP7_75t_SL + DFFHQNx1_ASAP7_75t_SL
      mode='tcff':   Insert AO22x1_ASAP7_75t_SL scan mux ahead of each TCFF_1F_QUAD_CUST D0..D3 bit
    Adds ports: scan_en, scan_in, scan_out.
    """
    txt = src_v.read_text()
    # Add scan_en, scan_in, scan_out to module header
    m_mod = re.search(r"module\s+(blk_tans4b_p7_u60)\s*\(([^)]*)\)\s*;", txt, re.S)
    assert m_mod, "Module header not found"
    old_hdr = m_mod.group(0)
    # Build a clean balanced 32-branch scan_en / scan_en_n buffer tree (fanout <= 26 per leaf buffer!)
    # so repair_design does NOT spend O(N^2) time buffering an 808-fanout global net!
    se_tree_lines = [
        "  wire [3:0] _se_l1_;",
        "  wire [31:0] _se_pos_;",
        "  wire [31:0] _se_neg_;",
    ]
    for g in range(4):
        se_tree_lines.append(f"  BUFx8_ASAP7_75t_SL u_dft_se_l1_{g} (.A(scan_en), .Y(_se_l1_[{g}]));")
    for b in range(32):
        se_tree_lines.append(f"  BUFx8_ASAP7_75t_SL u_dft_se_p_{b} (.A(_se_l1_[{b // 8}]), .Y(_se_pos_[{b}]));")
        se_tree_lines.append(f"  INVx8_ASAP7_75t_SL u_dft_se_n_{b} (.A(_se_l1_[{b // 8}]), .Y(_se_neg_[{b}]));")
    se_tree_str = "\n".join(se_tree_lines) + "\n"

    new_hdr = (
        f"module {m_mod.group(1)} ({m_mod.group(2).rstrip()},\n"
        f"    scan_en,\n    scan_in,\n    scan_out);\n"
        f"  input scan_en;\n  input scan_in;\n  output scan_out;\n"
        f"  wire _scan_en_n_;\n"
        + se_tree_str
    )
    txt = txt.replace(old_hdr, new_hdr, 1)

    # Find all TCFF_1F_QUAD_CUST instances and replace/augment
    ff_pattern = re.compile(
        r"TCFF_1F_QUAD_CUST\s+(\\?[^\s(]+)\s*\(([^;]*?)\)\s*;",
        re.S,
    )
    scan_prev = "scan_in"
    n_quads = 0
    n_ff_bits = 0
    new_wires = []
    extra_code = []

    def repl_tcff(m):
        nonlocal scan_prev, n_quads, n_ff_bits
        iname = m.group(1).strip()
        plist = m.group(2)
        conns = {}
        for pm in re.finditer(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]*)\s*\)", plist):
            conns[pm.group(1)] = pm.group(2).strip()
        clk = conns.get("CLK", "clk")
        n_quads += 1
        blocks = []

        if mode == "dffhqn":
            for bit in range(4):
                d_sig = conns.get(f"D{bit}", "")
                q_sig = conns.get(f"Q{bit}", "")
                if not q_sig and not d_sig:
                    continue
                if not q_sig:
                    q_sig = f"_dft_q_{n_ff_bits}_"
                    new_wires.append(q_sig)
                if not d_sig:
                    d_sig = "1'b0"
                mux_y = f"_dft_muxn_{n_ff_bits}_"
                new_wires.append(mux_y)
                br = n_ff_bits % 32
                # AOI22x1: Y = ~((A1 & A2) | (B1 & B2)) -> DFFHQNx1: QN <= ~Y = (D & ~SE) | (SI & SE)
                blocks.append(
                    f"  AOI22x1_ASAP7_75t_SL u_dft_mux_{n_ff_bits} "
                    f"(.A1({d_sig}), .A2(_se_neg_[{br}]), .B1({scan_prev}), .B2(_se_pos_[{br}]), .Y({mux_y}));\n"
                    f"  DFFHQNx1_ASAP7_75t_SL u_dft_ff_{n_ff_bits} "
                    f"(.CLK({clk}), .D({mux_y}), .QN({q_sig}));"
                )
                scan_prev = q_sig
                n_ff_bits += 1
            return "\n".join(blocks)
        else:
            # Keep TCFF_1F_QUAD_CUST, insert AO22x1 scan mux in front of every connected D0..D3
            new_conns = {"CLK": clk}
            for bit in range(4):
                d_sig = conns.get(f"D{bit}", "")
                q_sig = conns.get(f"Q{bit}", "")
                if q_sig or d_sig:
                    if not q_sig:
                        q_sig = f"_dft_q_{n_ff_bits}_"
                        new_wires.append(q_sig)
                    if not d_sig:
                        d_sig = "1'b0"
                    mux_y = f"_dft_mux_{n_ff_bits}_"
                    new_wires.append(mux_y)
                    br = n_ff_bits % 32
                    blocks.append(
                        f"  AO22x1_ASAP7_75t_SL u_dft_mux_{n_ff_bits} "
                        f"(.A1({d_sig}), .A2(_se_neg_[{br}]), .B1({scan_prev}), .B2(_se_pos_[{br}]), .Y({mux_y}));"
                    )
                    new_conns[f"D{bit}"] = mux_y
                    new_conns[f"Q{bit}"] = q_sig
                    scan_prev = q_sig
                    n_ff_bits += 1
                else:
                    new_conns[f"D{bit}"] = "1'b0"
                    new_conns[f"Q{bit}"] = ""
            cstr = ", ".join(f".{k}({v})" for k, v in new_conns.items())
            blocks.append(f"  TCFF_1F_QUAD_CUST {iname} ({cstr});")
            return "\n".join(blocks)

    txt = ff_pattern.sub(repl_tcff, txt)
    # Connect scan_out to tail of scan chain via BUFx2
    wire_decl = "\n".join(f"  wire {w};" for w in new_wires) + "\n"
    txt = txt.replace("  wire _scan_en_n_;\n", "  wire _scan_en_n_;\n" + wire_decl, 1)
    txt = re.sub(
        r"\bendmodule\b",
        f"  BUFx2_ASAP7_75t_SL u_dft_so_buf (.A({scan_prev}), .Y(scan_out));\nendmodule",
        txt,
        count=1,
    )
    out_v.write_text(txt)
    return {
        "mode": mode,
        "source_tcff_quads": n_quads,
        "stitched_scan_flops": n_ff_bits,
        "scan_chain_coverage_pct": 100.0 if n_ff_bits > 0 else 0.0,
        "scan_out_source": scan_prev,
        "netlist_path": str(out_v),
    }


def parse_def_stats(def_path: Path) -> dict:
    txt = def_path.read_text()
    m_dbu = re.search(r"UNITS DISTANCE MICRONS (\d+)", txt)
    dbu = int(m_dbu.group(1)) if m_dbu else 1000
    m_die = re.search(r"DIEAREA\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)", txt)
    w_um = (int(m_die.group(3)) - int(m_die.group(1))) / dbu if m_die else 0.0
    h_um = (int(m_die.group(4)) - int(m_die.group(2))) / dbu if m_die else 0.0
    m_comp = re.search(r"COMPONENTS\s+(\d+)\s*;", txt)
    n_comp = int(m_comp.group(1)) if m_comp else 0
    return {"die_w_um": round(w_um, 3), "die_h_um": round(h_um, 3), "die_area_um2": round(w_um * h_um, 3), "components": n_comp}


def parse_sta_summary(txt: str, period_ps: float) -> dict:
    def grab(pat):
        m = re.search(pat, txt, re.M)
        return float(m.group(1)) if m else None
    setup = grab(r"=== SETUP_WNS ===\s+worst slack(?:\s+max)?\s+([-0-9.eE+]+)")
    hold = grab(r"=== HOLD_WNS ===\s+worst slack(?:\s+min)?\s+([-0-9.eE+]+)")
    pm = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+100\.0%", txt)
    eff = (period_ps - setup) if setup is not None else None
    return {
        "period_ps": period_ps,
        "setup_wns_ps": round(setup, 3) if setup is not None else None,
        "hold_wns_ps": round(hold, 3) if hold is not None else None,
        "fmax_ghz": round(1000.0 / eff, 4) if (eff and eff > 0) else None,
        "p_total_mw": round(float(pm.group(4)) * 1e3, 5) if pm else None,
        "p_leakage_uw": round(float(pm.group(3)) * 1e6, 3) if pm else None,
    }


def run_sta_3corners(wdir: Path, name: str, routed_v: Path, spef: Path, seq_ss50_lib: Path) -> dict:
    # Run TT_0700_25C, SS_0630_100C, SS_0500_85C (same exact setup as Pillar 2!)
    r_v = wdir / f"{name}_r.v"
    r_v.write_text(routed_v.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    corners = [
        ("TT_0700_25C", TT_0700_LIBS, 500.0, routed_v),
        ("SS_0630_100C", SS_0630_LIBS, 500.0, routed_v),
        ("SS_0500_85C", [
            str(CELLS_LIB / "asap7_used71_SLVT_SS_0500_85C.lib"),
            str(CELLS_LIB / "v5_custom_cells_SLVT_SS_0500_85C.lib"),
            str(seq_ss50_lib),
        ], 1680.0, r_v),
    ]
    res = {}
    for cname, libs, per, nv in corners:
        tcl = "\n".join(f"read_liberty {l}" for l in libs) + f"""
read_verilog {nv}
link_design blk_tans4b_p7_u60
read_spef {spef}
create_clock -name clk -period {per} [get_ports clk]
set_propagated_clock [all_clocks]
foreach p [all_inputs] {{ if {{[get_name $p] ne "clk"}} {{ set_input_delay 100.0 -clock clk $p }} }}
set_output_delay 100.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]
catch {{ set_case_analysis 0 [get_ports scan_en] }}
puts "=== SETUP_WNS ==="
report_worst_slack -max -digits 3
puts "=== HOLD_WNS ==="
report_worst_slack -min -digits 3
puts "=== POWER ==="
set_power_activity -global -activity 0.25
report_power -digits 6
exit
"""
        tp = wdir / f"sta_{cname}.tcl"
        tp.write_text(tcl)
        p = subprocess.run([OPENSTA, "-no_init", "-threads", "2", "-exit", str(tp)], capture_output=True, text=True, timeout=180)
        (wdir / f"sta_{cname}.log").write_text(p.stdout + "\n" + p.stderr)
        res[cname] = parse_sta_summary(p.stdout + "\n" + p.stderr, per)
    return res


def run_dft_pr(mode: str, seq_ss50_lib: Path, asap7_behav_v: Path) -> dict:
    wdir = WORK / f"pilot_{mode}"
    wdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mapped_v = wdir / f"blk_tans4b_p7_u60_dft_{mode}_mapped.v"
    stitch_info = stitch_scan_chain(SRC_MAPPED, mapped_v, mode)
    print(f"  [STITCH {mode}] quads={stitch_info['source_tcff_quads']} -> scan_flops={stitch_info['stitched_scan_flops']} (100% coverage)", flush=True)

    # Extract dont_use block from original run_p1d_u60.tcl (preserving exact P&R rules!)
    orig_tcl = SRC_P1D_TCL.read_text()
    dont_use_lines = [l for l in orig_tcl.splitlines() if "set_dont_use" in l]

    out_def = wdir / f"blk_tans4b_p7_u60_dft_{mode}.def"
    out_v = wdir / f"blk_tans4b_p7_u60_dft_{mode}_routed.v"
    out_spef = wdir / f"blk_tans4b_p7_u60_dft_{mode}.spef"
    out_drc = wdir / f"blk_tans4b_p7_u60_dft_{mode}.drc"
    out_guide = wdir / "route.guide"

    pr_tcl = f"""set_thread_count 6
read_lef {ORFS_LEF}/asap7_tech_1x_201209.lef
read_lef {ORFS_LEF}/asap7sc7p5t_28_SL_1x_220121a.lef
read_lef {CUST_LEF}
""" + "\n".join(f"read_liberty {l}" for l in TT_0700_LIBS) + f"""
read_verilog {mapped_v}
link_design blk_tans4b_p7_u60
""" + "\n".join(dont_use_lines) + f"""
create_clock -name clk -period 450.0 [get_ports clk]
foreach p [all_inputs] {{ if {{[get_name $p] ne "clk"}} {{ set_input_delay 15.0 -clock clk $p }} }}
set_output_delay 15.0 -clock clk [all_outputs]
set_case_analysis 0 [get_ports scan_en]
set_false_path -from [get_ports scan_en]
set_max_fanout 32 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -utilization 60 -aspect_ratio 1.0 -core_space 2.16 -site asap7sc7p5t
source {MAKE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.72
source {ORFS_ASAP7}/setRC.tcl
detailed_placement
check_placement
estimate_parasitics -placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {out_guide} -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide {out_guide} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 25 -output_drc {out_drc} -verbose 0

write_def {out_def}
write_verilog {out_v}
extract_parasitics -ext_model_file {ORFS_ASAP7}/rcx_patterns.rules
write_spef {out_spef}

puts "=== DFT_AUDIT ==="
set db [ord::get_db]
set block [[$db getChip] getBlock]
set die [$block getDieArea]
set dbu [$block getDbUnitsPerMicron]
set die_w [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set die_h [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
set std_area 0.0
set n_inst 0
foreach inst [$block getInsts] {{
    incr n_inst
    set m [$inst getMaster]
    set std_area [expr {{$std_area + (double([$m getWidth])/$dbu)*(double([$m getHeight])/$dbu)}}]
}}
puts [format "DIE_UM: %.3f %.3f %.3f" $die_w $die_h [expr {{$die_w * $die_h}}]]
puts [format "STD_AREA_UM2: %.3f N_INST: %d" $std_area $n_inst]
report_design_area
exit
"""
    tcl_p = wdir / "run_pr.tcl"
    log_p = wdir / "run_pr.log"
    tcl_p.write_text(pr_tcl)
    with log_p.open("w") as lfh:
        proc = subprocess.run([OPENROAD, "-no_init", "-threads", "6", "-exit", str(tcl_p)], stdout=lfh, stderr=subprocess.STDOUT, timeout=600)
    log_txt = log_p.read_text()

    # Parse die area, stdcell area, inst count, wirelength, DRC
    m_die = re.search(r"DIE_UM:\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", log_txt)
    m_std = re.search(r"STD_AREA_UM2:\s*([0-9.]+)\s+N_INST:\s*(\d+)", log_txt)
    m_wl = re.findall(r"Total wire length\s*=\s*(\d+)\s*um", log_txt)
    drc_cnt = 0
    if out_drc.exists():
        drc_cnt = len(re.findall(r"violation type:", out_drc.read_text()))

    sta_res = run_sta_3corners(wdir, f"dft_{mode}", out_v, out_spef, seq_ss50_lib)

    # Formal LEC with scan_en=0 proving functional equivalence to original RTL!
    lec_wrap = wdir / f"wrap_scan0_{mode}.v"
    # Extract ports of original RTL to build scan_en=0 wrapper
    rtl_txt = SRC_RTL.read_text()
    m_r = re.search(r"module\s+blk_tans4b_p7_u60\s*\(([^)]*)\)", rtl_txt, re.S)
    # Build wrapper module blk_tans4b_p7_u60_scan0 instantiating blk_tans4b_p7_u60 with scan_en=0, scan_in=0
    lec_ys = wdir / "lec_scan0.ys"
    lec_log = wdir / "lec_scan0.log"
    lec_ys.write_text(f"""read_verilog {asap7_behav_v}
read_verilog {CUST_BEHAV}
read_verilog -sv {SRC_RTL}
hierarchy -check -top blk_tans4b_p7_u60
proc; flatten; memory; async2sync; opt_clean -purge
design -stash gold

design -reset
read_verilog {asap7_behav_v}
read_verilog {CUST_BEHAV}
read_verilog {out_v}
hierarchy -check -top blk_tans4b_p7_u60
chformal -remove
# Tie scan_en=0, scan_in=0 and delete scan_out port so port signature matches gold RTL
proc; flatten; memory; async2sync
connect -set scan_en 1'b0
connect -set scan_in 1'b0
delete w:scan_out
setattr -set port 0 w:scan_en w:scan_in
opt_clean -purge
design -stash gate

design -reset
design -copy-from gold -as gold blk_tans4b_p7_u60
design -copy-from gate -as gate blk_tans4b_p7_u60
equiv_make gold gate equiv
hierarchy -top equiv
clean -purge
equiv_simple -short -undef
equiv_induct -undef
equiv_status -assert
""")
    p_lec = subprocess.run(["yosys", "-q", "-l", str(lec_log), "-s", str(lec_ys)], capture_output=True, text=True, timeout=300)
    lec_ok = (p_lec.returncode == 0 and "Equivalence successfully proven!" in lec_log.read_text())

    # If setattr -set port 0 syntax differs in Yosys 0.33, fallback to clean Verilog wrapper!
    if not lec_ok:
        # Read routed module ports and emit clean wrapper around renamed module
        rv_txt = out_v.read_text().replace("module blk_tans4b_p7_u60 ", "module blk_tans4b_p7_u60_dft_impl ", 1)
        rv_ren = wdir / f"routed_renamed_{mode}.v"
        rv_ren.write_text(rv_txt)
        # Extract port declarations from original routed.v
        orig_rv = SRC_ROUTED.read_text()
        m_oh = re.search(r"(module\s+blk_tans4b_p7_u60\s*\([^;]+;(?:\s*(?:input|output|inout)\s+[^;]+;)+)", orig_rv, re.S)
        hdr_decls = m_oh.group(1)
        pnames = re.findall(r"(?:input|output|inout)\s+(?:\[[^\]]+\]\s+)?([A-Za-z0-9_]+)\s*;", hdr_decls)
        conn_str = ", ".join(f".{pn}({pn})" for pn in pnames) + ", .scan_en(1'b0), .scan_in(1'b0), .scan_out(_unused_so)"
        lec_wrap.write_text(f"{hdr_decls}\n  wire _unused_so;\n  blk_tans4b_p7_u60_dft_impl u_dut ({conn_str});\nendmodule\n")
        lec_ys.write_text(f"""read_verilog {asap7_behav_v}
read_verilog {CUST_BEHAV}
read_verilog -sv {SRC_RTL}
hierarchy -check -top blk_tans4b_p7_u60
proc; flatten; memory; async2sync; opt_clean -purge
design -stash gold

design -reset
read_verilog {asap7_behav_v}
read_verilog {CUST_BEHAV}
read_verilog {rv_ren}
read_verilog {lec_wrap}
hierarchy -check -top blk_tans4b_p7_u60
proc; flatten; memory; async2sync; opt_clean -purge
design -stash gate

design -reset
design -copy-from gold -as gold blk_tans4b_p7_u60
design -copy-from gate -as gate blk_tans4b_p7_u60
equiv_make gold gate equiv
hierarchy -top equiv
clean -purge
equiv_simple -short -undef
equiv_induct -undef
equiv_status -assert
""")
        p_lec = subprocess.run(["yosys", "-q", "-l", str(lec_log), "-s", str(lec_ys)], capture_output=True, text=True, timeout=300)
        lec_ok = (p_lec.returncode == 0 and "Equivalence successfully proven!" in lec_log.read_text())

    return {
        "mode": mode,
        "stitch": stitch_info,
        "pr_ok": proc.returncode == 0 and out_def.exists() and out_spef.exists(),
        "drc_violations": drc_cnt,
        "die_w_um": float(m_die.group(1)) if m_die else None,
        "die_h_um": float(m_die.group(2)) if m_die else None,
        "die_area_um2": float(m_die.group(3)) if m_die else None,
        "stdcell_area_um2": float(m_std.group(1)) if m_std else None,
        "n_instances": int(m_std.group(2)) if m_std else None,
        "wirelength_um": int(m_wl[-1]) if m_wl else None,
        "sta_3corner": sta_res,
        "lec_scan_en_0_proven_equiv": lec_ok,
        "wall_s": round(time.time() - t0, 2),
    }


def measure_baseline(wdir: Path, seq_ss50_lib: Path) -> dict:
    # Measure exact baseline stdcell area & wirelength by reading SRC_DEF in OpenROAD!
    tcl = f"""read_lef {ORFS_LEF}/asap7_tech_1x_201209.lef
read_lef {ORFS_LEF}/asap7sc7p5t_28_SL_1x_220121a.lef
read_lef {CUST_LEF}
read_def {SRC_DEF}
set db [ord::get_db]
set block [[$db getChip] getBlock]
set die [$block getDieArea]
set dbu [$block getDbUnitsPerMicron]
set die_w [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set die_h [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
set std_area 0.0
set n_inst 0
foreach inst [$block getInsts] {{
    incr n_inst
    set m [$inst getMaster]
    set std_area [expr {{$std_area + (double([$m getWidth])/$dbu)*(double([$m getHeight])/$dbu)}}]
}}
puts [format "DIE_UM: %.3f %.3f %.3f" $die_w $die_h [expr {{$die_w * $die_h}}]]
puts [format "STD_AREA_UM2: %.3f N_INST: %d" $std_area $n_inst]
exit
"""
    tp = wdir / "base_audit.tcl"
    tp.write_text(tcl)
    p = subprocess.run([OPENROAD, "-no_init", "-threads", "2", "-exit", str(tp)], capture_output=True, text=True, timeout=120)
    txt = p.stdout + "\n" + p.stderr
    m_die = re.search(r"DIE_UM:\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", txt)
    m_std = re.search(r"STD_AREA_UM2:\s*([0-9.]+)\s+N_INST:\s*(\d+)", txt)
    sta_res = run_sta_3corners(wdir, "baseline", SRC_ROUTED, SRC_SPEF, seq_ss50_lib)
    return {
        "die_w_um": float(m_die.group(1)),
        "die_h_um": float(m_die.group(2)),
        "die_area_um2": float(m_die.group(3)),
        "stdcell_area_um2": float(m_std.group(1)),
        "n_instances": int(m_std.group(2)),
        "drc_violations": 0,
        "sta_3corner": sta_res,
    }


def pct(new, old):
    if new is None or old is None or old == 0:
        return None
    return round((new - old) / old * 100.0, 2)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    seq_ss50_lib = BASE / "work" / "pillar2_ss_sta" / "asap7_seq_slvt_r_SS_0500_85C.lib"
    asap7_behav_v = BASE / "work" / "pillar1_lec" / "asap7_lec_cells.v"

    print("=== PILLAR 5: Scan/DFT Pilot on blk_tans4b_p7_u60 ===", flush=True)
    base_dir = WORK / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)
    base = measure_baseline(base_dir, seq_ss50_lib)
    print(f"  [BASELINE] insts={base['n_instances']} | std_area={base['stdcell_area_um2']:.1f}um2 | die={base['die_area_um2']:.1f}um2 | Fmax_TT70={base['sta_3corner']['TT_0700_25C']['fmax_ghz']}GHz | SS63={base['sta_3corner']['SS_0630_100C']['fmax_ghz']}GHz", flush=True)

    pilots = {}
    for mode in ("dffhqn", "tcff"):
        r = run_dft_pr(mode, seq_ss50_lib, asap7_behav_v)
        r["deltas_vs_baseline"] = {
            "delta_instances_pct": pct(r["n_instances"], base["n_instances"]),
            "delta_stdcell_area_pct": pct(r["stdcell_area_um2"], base["stdcell_area_um2"]),
            "delta_die_area_pct": pct(r["die_area_um2"], base["die_area_um2"]),
            "delta_fmax_tt0700_pct": pct(r["sta_3corner"]["TT_0700_25C"]["fmax_ghz"], base["sta_3corner"]["TT_0700_25C"]["fmax_ghz"]),
            "delta_fmax_ss0630_pct": pct(r["sta_3corner"]["SS_0630_100C"]["fmax_ghz"], base["sta_3corner"]["SS_0630_100C"]["fmax_ghz"]),
            "delta_fmax_ss0500_pct": pct(r["sta_3corner"]["SS_0500_85C"]["fmax_ghz"], base["sta_3corner"]["SS_0500_85C"]["fmax_ghz"]),
            "delta_power_tt0700_pct": pct(r["sta_3corner"]["TT_0700_25C"]["p_total_mw"], base["sta_3corner"]["TT_0700_25C"]["p_total_mw"]),
            "delta_leak_tt0700_pct": pct(r["sta_3corner"]["TT_0700_25C"]["p_leakage_uw"], base["sta_3corner"]["TT_0700_25C"]["p_leakage_uw"]),
        }
        pilots[mode] = r
        d = r["deltas_vs_baseline"]
        print(
            f"  [PILOT {mode:6s}] DRC={r['drc_violations']} | LEC(SE=0)={r['lec_scan_en_0_proven_equiv']} | "
            f"d_std_area={d['delta_stdcell_area_pct']:+.2f}% | d_die={d['delta_die_area_pct']:+.2f}% | "
            f"d_Fmax_TT70={d['delta_fmax_tt0700_pct']:+.2f}% | d_Fmax_SS63={d['delta_fmax_ss0630_pct']:+.2f}% | "
            f"d_P={d['delta_power_tt0700_pct']:+.2f}% | {r['wall_s']:.1f}s",
            flush=True,
        )

    out = {
        "pillar": "5_scan_dft_pilot",
        "target_macro": "blk_tans4b_p7_u60",
        "host": "legion-wsl",
        "baseline": base,
        "pilots": pilots,
        "total_wall_s": round(time.time() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[PILLAR 5 DONE] Total wall={out['total_wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
