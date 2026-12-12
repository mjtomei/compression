#!/usr/bin/env python3
"""Stage-1 Level-1 Lane Tile Hardener for Phase 2 Pareto Designs (#5a D1_K2_2L_6KB, #5c D2_Dense_1L_HFV3, #6a D3, #7 D5).

Uses our battle-tested 0-DRC ASAP7 recipe:
  - M1-M3-only macro OBS (zero wide-metal M4/M5 halo)
  - Track-preserving ORIGIN 0 0 normalization + 0.480 um macro edge pins
  - 0.416 um ASAP7-legal M7 VDD/VSS abutment pins + macro-free margin M7 PDN straps
  - Guided M2-M7 GRT/DRT (0 DRC, 0 M8/M9/Pad) + checkpoint ODB/DEF/LEF/Verilog + 3D OpenRCX .spef!
"""
import argparse
import base64
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")

REMOTE_P2_LANE_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

# Reuse helper functions cleanly from remote_hbm_fullchip_engine.py!
import sys
sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng

PASS1 = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks")
PASS2_BAL  = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2_bal/blocks")
PASS2_FAST = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2_fast/blocks")


def run_d1_lane(threads: int):
    t0 = time.perf_counter()
    design_id = "d1_k2_2l"
    lane_name = "d1_k2_2l_lane_tile"
    WROOT = eng.FC_WORK_ROOT / design_id
    WROOT.mkdir(parents=True, exist_ok=True)
    CLEAN = WROOT / "clean_lefs"
    CLEAN.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS = WROOT / "make_tracks_safe.tcl"
    SAFE_TRACKS.write_text(eng.SAFE_TRACKS_TCL)

    macro_srcs = {
        "d1_w1_bitser_cse_96x192_p4":  PASS2_BAL  / "d1_w1_bitser_cse_96x192_p4/d1_w1_bitser_cse_96x192_p4.lef",
        "d1_w2_bitser_cse_192x192_p4": PASS2_FAST / "d1_w2_bitser_cse_192x192_p4/d1_w2_bitser_cse_192x192_p4.lef",
        "blk_exactnorm_96_p6_u60":     PASS1      / "blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60.lef",
        "wg_head_bitpar_p4_96x52_u60": PASS1      / "wg_head_bitpar_p4_96x52_u60/wg_head_bitpar_p4_96x52_u60.lef",
        "blk_nibble_softmax_p10_u60":  PASS1      / "blk_nibble_softmax_p10_u60/blk_nibble_softmax_p10_u60.lef",
        "blk_tans4b_p7_u60":           PASS1      / "blk_tans4b_p7_u60/blk_tans4b_p7_u60.lef",
    }
    clean_lefs = {k: eng.sanitize_lef(v, CLEAN / f"{k}.lef", pg_pitch=28.0) for k, v in macro_srcs.items()}

    aux_specs = {
        "sram_copy_36kb_6t": {
            "w": 198.720, "h": 64.800, "e070": 6.10, "lk070": 125.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 12, "INPUT"),
                  ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
        },
        "rom_d1_5p5kb": {
            "w": 19.440, "h": 45.360, "e070": 0.90, "lk070": 12.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 10, "INPUT")],
            "E": [("rdata", 48, "OUTPUT")],
        },
    }
    aux_lef = CLEAN / "d1_aux.lef"
    chunks = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS\n"]
    lib_cells = []
    for mname, cfg in aux_specs.items():
        pbe, all_ps = {}, []
        for edge in ("S", "N", "W", "E"):
            if edge in cfg:
                pbe[edge] = eng.expand_pins(cfg[edge])
                all_ps.extend(cfg[edge])
        chunks.append(eng.make_aux_macro_lef(mname, cfg["w"], cfg["h"], pbe))
        lib_cells.append((mname, cfg["w"] * cfg["h"], all_ps, cfg["e070"], cfg["lk070"]))
    chunks.append("END LIBRARY\n")
    aux_lef.write_text("\n".join(chunks))

    for k, lp in clean_lefs.items():
        m_sz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
        area = float(m_sz.group(1)) * float(m_sz.group(2))
        e070 = eng.PASS1_STA.get(k, {}).get("070v", {}).get("e_dyn_pj", 14.0)
        lk070 = eng.PASS1_STA.get(k, {}).get("070v", {}).get("leak_uw", 240.0)
        lib_cells.append((k, area, eng.parse_lef_signal_pins(lp), e070, lk070))

    leaf_lib = WROOT / "d1_leaf_070v.lib"
    eng.write_macro_lib(leaf_lib, "d1_leaf_070v", lib_cells, vdd_v=0.70, temp_c=25.0)

    LANE_W, LANE_H = 324.000, 354.240
    ldir = WROOT / lane_name
    ldir.mkdir(parents=True, exist_ok=True)
    rtl_v  = ldir / f"{lane_name}_rtl.v"
    map_v  = ldir / f"{lane_name}_mapped.v"
    odb_p  = ldir / f"{lane_name}.odb"
    def_p  = ldir / f"{lane_name}.def"
    lef_p  = ldir / f"{lane_name}.lef"
    rv_p   = ldir / f"{lane_name}_routed.v"
    spef_p = ldir / f"{lane_name}.spef"
    drc_p  = ldir / f"{lane_name}.drc"
    gd_p   = ldir / "route.guide"

    rtl_v.write_text(f"""module {lane_name} (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        lane_en,
  input  wire        mode_enc,
  input  wire [3:0]  stream_id,
  input  wire [31:0] lane_in,
  output wire [31:0] lane_out
);
  wire [1:0]   ph = stream_id[1:0];
  wire [11:0]  cp_addr = {{lane_in[11:4], stream_id}};
  wire [63:0]  cp_wd   = {{lane_in, lane_in ^ {{32{{mode_enc}}}}}};
  wire [63:0]  cp_rd;
  wire [9:0]   rm_addr = {{lane_in[5:0], stream_id}};
  wire [47:0]  rm_rd;

  wire [95:0]  w1_x = {{cp_rd[47:0], rm_rd[47:0]}} ^ {{3{{lane_in}}}};
  wire [575:0] w1_y, w2_y;
  wire [1:0]   w1_sel, w2_sel;
  wire [383:0] en_y;
  wire [311:0] h0_y, h1_y;
  wire [95:0]  f0, c0, f1, c1, f2, c2, f3, c3;
  wire [3:0]   sym0, sym1, sym2, sym3;
  wire [5:0]   ob0, ob1, ob2, ob3;
  wire [11:0]  st0, st1, st2, st3;
  wire ov0, ni0, ov1, ni1, ov2, ni2, ov3, ni3;

  assign lane_out = {{sym3, sym2, sym1, sym0, ob2[3:0] ^ ob3[3:0] ^ {{w2_sel, w1_sel}}, ob1[5:0], ob0[5:0]}};

  sram_copy_36kb_6t u_copy_sram (.clk(clk), .ce(lane_en), .we(mode_enc), .addr(cp_addr), .wdata(cp_wd), .rdata(cp_rd));
  rom_d1_5p5kb      u_lean_rom  (.clk(clk), .ce(lane_en), .addr(rm_addr), .rdata(rm_rd));

  // Pass-2 0-DRC BitSer_TDM4 CSE macros (d1_w1 96x192 -> d1_w2 192x192)
  d1_w1_bitser_cse_96x192_p4  u_w1 (.clk(clk), .ph(ph), .x_ser(w1_x), .y_piso_out(w1_y), .y_slice_sel(w1_sel));
  d1_w2_bitser_cse_192x192_p4 u_w2 (.clk(clk), .ph(ph), .x_ser(w1_y[191:0]), .y_piso_out(w2_y), .y_slice_sel(w2_sel));

  // Pass-1 u60 0-DRC ExactNorm + 2x Head + 4x Softmax + 4x tANS
  blk_exactnorm_96_p6_u60     u_exactnorm (.clk(clk), .x_in(w2_y[383:0]), .y_out(en_y));
  wg_head_bitpar_p4_96x52_u60 u_head0     (.clk(clk), .x_in(en_y[287:0]), .y_out(h0_y));
  wg_head_bitpar_p4_96x52_u60 u_head1     (.clk(clk), .x_in(en_y[383:96]), .y_out(h1_y));

  blk_nibble_softmax_p10_u60 u_sm0 (.clk(clk), .logits_in(h0_y[95:0]),   .freq_out(f0), .cdf_out(c0));
  blk_nibble_softmax_p10_u60 u_sm1 (.clk(clk), .logits_in(h0_y[191:96]), .freq_out(f1), .cdf_out(c1));
  blk_nibble_softmax_p10_u60 u_sm2 (.clk(clk), .logits_in(h1_y[95:0]),   .freq_out(f2), .cdf_out(c2));
  blk_nibble_softmax_p10_u60 u_sm3 (.clk(clk), .logits_in(h1_y[191:96]), .freq_out(f3), .cdf_out(c3));

  blk_tans4b_p7_u60 u_tans0 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[3:0]),   .in_bits(lane_in[9:4]),   .freq_in(f0), .cdf_in(c0),
    .sym_out(sym0), .out_bits(ob0), .out_valid(ov0), .need_in(ni0), .state_out(st0));
  blk_tans4b_p7_u60 u_tans1 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[13:10]), .in_bits(lane_in[19:14]), .freq_in(f1), .cdf_in(c1),
    .sym_out(sym1), .out_bits(ob1), .out_valid(ov1), .need_in(ni1), .state_out(st1));
  blk_tans4b_p7_u60 u_tans2 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[23:20]), .in_bits(lane_in[29:24]), .freq_in(f2), .cdf_in(c2),
    .sym_out(sym2), .out_bits(ob2), .out_valid(ov2), .need_in(ni2), .state_out(st2));
  blk_tans4b_p7_u60 u_tans3 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id),
    .sym_in(lane_in[31:28]), .in_bits(lane_in[5:0]),   .freq_in(f3), .cdf_in(c3),
    .sym_out(sym3), .out_bits(ob3), .out_valid(ov3), .need_in(ni3), .state_out(st3));
endmodule
""")
    eng.yosys_synth_glue(rtl_v, leaf_lib, lane_name, map_v, ldir / "yosys_d1_lane.log")

    # Airy 4-row non-overlapping floorplan inside 324.000 x 354.240 um (M7 straps strictly at x=3.16 & x=317.16!)
    places = [
        ("u_copy_sram",   6.480,   6.480, "R0"),
        ("u_lean_rom",  213.840,   6.480, "R0"),
        ("u_tans0",     244.080,   6.480, "R0"),
        ("u_tans1",     282.960,   6.480, "R0"),
        ("u_tans2",     244.080,  43.200, "R0"),
        ("u_tans3",     282.960,  43.200, "R0"),
        ("u_exactnorm",  12.960,  86.400, "R0"),
        ("u_head0",     112.320,  86.400, "R0"),
        ("u_head1",     211.680,  86.400, "R0"),
        ("u_sm0",        19.440, 166.320, "R0"),
        ("u_sm1",        95.040, 166.320, "R0"),
        ("u_sm2",       170.640, 166.320, "R0"),
        ("u_sm3",       246.240, 166.320, "R0"),
        ("u_w1",         19.440, 224.640, "R0"),
        ("u_w2",        162.000, 220.320, "R0"),
    ]
    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for inst, xm, ym, ori in places:
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )

    read_lefs = "\n".join(f"read_lef {lp}" for lp in clean_lefs.values())
    read_libs = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    m_cells   = " ".join(list(clean_lefs.keys()) + list(aux_specs.keys()))

    tcl_p = ldir / f"run_{lane_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
{read_lefs}
read_lef {aux_lef}
{read_libs}
read_liberty {leaf_lib}
read_verilog {map_v}
link_design {lane_name}
{dont_use}

create_clock -name clk -period 750.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]

initialize_floorplan -die_area "0 0 {LANE_W:.3f} {LANE_H:.3f}" \\
  -core_area "2.160 2.160 {LANE_W-2.160:.3f} {LANE_H-2.160:.3f}" \\
  -site asap7sc7p5t
source {SAFE_TRACKS}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region left:* -pin_names [pin_names_of {{clk rst_n lane_en mode_enc stream_id* lane_in* lane_out*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name d1_grid -voltage_domains CORE
add_pdn_stripe -grid d1_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid d1_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 314.0 -offset 1.0
add_pdn_stripe -grid d1_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid d1_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid d1_grid -layers {{M1 M7}}
add_pdn_connect -grid d1_grid -layers {{M7 M8}}
add_pdn_connect -grid d1_grid -layers {{M8 M9}}
define_pdn_grid -macro -name d1_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid d1_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
detailed_placement
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
estimate_parasitics -placement
repair_design -max_wire_length 500
detailed_placement -max_displacement {{120 120}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.12
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
puts "=== D1_LANE_COMPLETE ==="
""")
    print(f"=== [PHASE-2 PREFETCH] Hardening {lane_name} ({LANE_W:.1f}x{LANE_H:.1f} um, 15 macros, {threads}T) ===", flush=True)
    rc, out_txt, dt = eng.run_openroad(tcl_p, ldir / "openroad_lane.log", ldir)
    m = eng.parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and m["tritonroute_drc"] == 0 and lef_p.exists() and spef_p.exists(), (
        f"D1 lane failed rc={rc} DRC={m['tritonroute_drc']}:\n" + "\n".join(out_txt.splitlines()[-30:])
    )
    eng.sanitize_lef(lef_p, CLEAN / f"{lane_name}.lef", pg_pitch=32.0)
    res = {
        "name": lane_name, "w_um": LANE_W, "h_um": LANE_H, "area_um2": round(LANE_W * LANE_H, 2),
        "n_macros": 15, "metrics": m, "wall_s": round(time.perf_counter() - t0, 2),
        "artifacts": {"odb": str(odb_p), "def": str(def_p), "lef": str(CLEAN / f"{lane_name}.lef"), "spef": str(spef_p), "routed_v": str(rv_p)},
    }
    (WROOT / "d1_lane_tile_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[D1 LANE DONE] {lane_name}: {LANE_W:.1f}x{LANE_H:.1f} um | DRC={m['tritonroute_drc']} OVF={m['grt_overflow']} M89={m['m8_m9_pad_segments']} | WL={m['wirelength_um']/1e3:.1f} mm C_spef={m['spef_cap_pf']:.2f} pF ({res['wall_s']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="d1_k2_2l", choices=["d1_k2_2l"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.design == "d1_k2_2l":
        run_d1_lane(args.threads)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="d1_k2_2l")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    b64 = base64.b64encode(REMOTE_P2_LANE_PY.encode()).decode()
    cmd = f"""set -euo pipefail
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_p2_lane.py
{b64}
B64EOF
nice -n 12 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_p2_lane.py --design {args.design} --threads {args.threads}
"""
    proc = subprocess.Popen(["ssh", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Phase 2 lane tile failed rc={rc}")


if __name__ == "__main__":
    main()
