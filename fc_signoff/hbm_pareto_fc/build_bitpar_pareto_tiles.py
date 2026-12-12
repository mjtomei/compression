#!/usr/bin/env python3
"""Build Level-1 Lane Tiles for Tiled 4-cut BitPar_TDM1 Pareto Designs (#5a D1, #5c D2, #6a D3, #7 D5)
on windows-wsl — reusing 100% of %8's ALREADY-HARDENED 0-DRC u=60% 2.18-2.62 GHz Pass 1 BitPar_TDM1 macros!

Every leaf macro is ALREADY 0-DRC hardened & SPICE-MC v2.0 signed off (from pass1_sta_final_all5.json):
  - wg_w1_bitpar_p4_48x96_u60    (66.624 x 70.848 um, 4,608 wt, 2.621 GHz @ 0.70V SLVT)
  - wg_head_bitpar_p4_96x52_u60  (62.784 x 62.784 um, 4,992 wt, 2.565 GHz @ 0.70V SLVT)
  - blk_exactnorm_96_p6_u60      (65.280 x 65.280 um, d=96,     2.177 GHz @ 0.70V SLVT)
  - blk_nibble_softmax_p10_u60   (40.704 x 39.744 um,           2.238 GHz @ 0.70V SLVT)
  - blk_tans4b_p7_u60            (27.648 x 24.960 um,           2.587 GHz @ 0.70V SLVT)
"""
import argparse
import base64
import subprocess
import time
from pathlib import Path

REMOTE_BITPAR_TILES_PY = r'''#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng

U0_CLEFS = eng.FC_WORK_ROOT / "u0_k2_1l/clean_lefs"
def get_sz(lp: Path):
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    return float(m.group(1)), float(m.group(2))


PASS1_NAMES = [
    "wg_w1_bitpar_p4_48x96_u60",
    "wg_head_bitpar_p4_96x52_u60",
    "blk_exactnorm_96_p6_u60",
    "blk_nibble_softmax_p10_u60",
    "blk_tans4b_p7_u60",
]


def ensure_clean_pass1(clefs: Path):
    out = {}
    for name in PASS1_NAMES:
        src = U0_CLEFS / f"{name}.lef"
        dst = clefs / f"{name}.lef"
        dst.write_text(src.read_text())
        out[name] = dst
    return out


def make_aux_lef(path: Path, specs: dict):
    blocks = ['VERSION 5.8 ;\nBUSBITCHARS "[]" ;\nDIVIDERCHAR "/" ;\nUNITS\n  DATABASE MICRONS 1000 ;\nEND UNITS\n']
    for name, sp in specs.items():
        pbe = {}
        for edge in ("N", "S", "E", "W"):
            if edge in sp:
                flat = []
                for nm, w, dr in sp[edge]:
                    if w == 1:
                        flat.append((nm, dr))
                    else:
                        for b in range(w):
                            flat.append((f"{nm}[{b}]", dr))
                pbe[edge] = flat
        blocks.append(eng.make_aux_macro_lef(name, sp["w"], sp["h"], pbe))
    blocks.append("END LIBRARY\n")
    path.write_text("\n".join(blocks))


def run_lane_tile(design_id: str, lane_name: str, lane_w: float, lane_h: float,
                  aux_specs: dict, placements: list, verilog_src: str,
                  extra_lefs: list, extra_lib_cells: list, threads: int):
    t0 = time.perf_counter()
    wroot = eng.FC_WORK_ROOT / design_id
    clefs = wroot / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    tracks = wroot / "make_tracks_safe.tcl"
    tracks.write_text(eng.SAFE_TRACKS_TCL)

    p1_lefs = ensure_clean_pass1(clefs)
    aux_lef = clefs / f"{design_id}_aux.lef"
    if aux_specs:
        make_aux_lef(aux_lef, aux_specs)

    # Build Liberty for all leaf macros
    lib_cells = []
    for mn, lp in p1_lefs.items():
        mw, mh = get_sz(lp)
        ed = eng.PASS1_STA[mn]["070v"]["e_dyn_pj"]
        lk = eng.PASS1_STA[mn]["070v"]["leak_uw"]
        lib_cells.append((mn, mw * mh, eng.parse_lef_signal_pins(lp), ed, lk))
    for mn, sp in aux_specs.items():
        pins = []
        for s in ("N", "S", "E", "W"):
            pins.extend(sp.get(s, []))
        lib_cells.append((mn, sp["w"] * sp["h"], pins, sp["e070"], sp["lk070"]))
    for mn, lp, ed, lk in extra_lib_cells:
        mw, mh = get_sz(lp)
        lib_cells.append((mn, mw * mh, eng.parse_lef_signal_pins(lp), ed, lk))

    tile_lib = wroot / f"{lane_name}_macros_070v.lib"
    eng.write_macro_lib(tile_lib, f"{lane_name}_macros_070v", lib_cells, vdd_v=0.70, temp_c=25.0)

    ldir = wroot / lane_name
    ldir.mkdir(parents=True, exist_ok=True)
    rtl_v  = ldir / f"{lane_name}_rtl.v"
    net_v  = ldir / f"{lane_name}_mapped.v"
    odb_p  = ldir / f"{lane_name}.odb"
    def_p  = ldir / f"{lane_name}.def"
    lef_p  = ldir / f"{lane_name}.lef"
    rv_p   = ldir / f"{lane_name}_routed.v"
    spef_p = ldir / f"{lane_name}.spef"
    drc_p  = ldir / f"{lane_name}.drc"
    gd_p   = ldir / "route.guide"
    rtl_v.write_text(verilog_src)
    eng.yosys_synth_glue(rtl_v, tile_lib, lane_name, net_v, ldir / "yosys_lane.log")

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    used_masters = set()
    for inst, master, xm, ym, ori in placements:
        used_masters.add(master)
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )

    read_lefs = [f"read_lef {eng.TECH_LEF}", f"read_lef {eng.SC_LEF_SL}"]
    for lp in p1_lefs.values():
        read_lefs.append(f"read_lef {lp}")
    if aux_specs:
        read_lefs.append(f"read_lef {aux_lef}")
    for lp in extra_lefs:
        read_lefs.append(f"read_lef {lp}")

    read_libs = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    m_cells   = " ".join(sorted(used_masters))

    tcl_p = ldir / f"run_{lane_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
{chr(10).join(read_lefs)}
{read_libs}
read_liberty {tile_lib}
read_verilog {net_v}
link_design {lane_name}
{dont_use}

create_clock -name clk -period 500.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 900.0 [current_design]

initialize_floorplan -die_area "0 0 {lane_w:.3f} {lane_h:.3f}" \\
  -core_area "2.160 2.160 {lane_w-2.160:.3f} {lane_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {tracks}
{chr(10).join(pl_tcl)}

# Place ALL lane pins strictly on West edge using M4 ONLY (zero M6 off-track edge risks!)
set all_pnames {{}}
foreach p [get_ports *] {{ lappend all_pnames [get_name $p] }}
set_io_pin_constraint -region left:* -pin_names $all_pnames
place_pins -hor_layers {{M4}} -ver_layers {{M5}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name lane_grid -voltage_domains CORE
add_pdn_ring -grid lane_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid lane_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid lane_grid -layer M7 -width 0.416 -spacing 0.416 -pitch {lane_w-6.0:.3f} -offset 1.2
add_pdn_stripe -grid lane_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_stripe -grid lane_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_connect -grid lane_grid -layers {{M1 M7}}
add_pdn_connect -grid lane_grid -layers {{M7 M8}}
add_pdn_connect -grid lane_grid -layers {{M8 M9}}
define_pdn_grid -macro -name lane_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid lane_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
set_placement_padding -global -left 2 -right 2
detailed_placement
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M5
set_wire_rc -clock -layer M5
estimate_parasitics -placement
repair_design -max_wire_length 900
detailed_placement -max_displacement {{80 80}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M3 0.35
set_global_routing_layer_adjustment M4-M7 0.10
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 15 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
puts "=== BITPAR_TILE_COMPLETE ==="
""")
    print(f"=== [BITPAR-L1 {threads}T] Hardening {lane_name} ({lane_w:.2f}x{lane_h:.2f} um, {len(placements)} macros) ===", flush=True)
    rc, txt, dt = eng.run_openroad(tcl_p, ldir / "openroad_lane.log", ldir)
    lm = eng.parse_or_metrics(txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and lm["tritonroute_drc"] == 0 and lef_p.exists() and spef_p.exists(), (
        f"{lane_name} failed rc={rc} DRC={lm['tritonroute_drc']}:\n" + "\n".join(txt.splitlines()[-30:])
    )
    clean_lef = eng.sanitize_lef(lef_p, clefs / f"{lane_name}.lef", pg_pitch=32.0)
    res = {
        "design_id": design_id, "lane_name": lane_name, "arch": "Tiled_4cut_BitPar_TDM1",
        "w_um": lane_w, "h_um": lane_h, "area_um2": round(lane_w * lane_h, 2),
        "n_macros": len(placements), "metrics": lm, "wall_s": round(time.perf_counter() - t0, 2),
        "artifacts": {"odb": str(odb_p), "def": str(def_p), "lef": str(clean_lef), "spef": str(spef_p), "routed_v": str(rv_p), "drc": str(drc_p)},
    }
    (wroot / f"{lane_name}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[BITPAR-L1 DONE] {lane_name}: {lane_w:.1f}x{lane_h:.1f} um ({lane_w*lane_h/1e6:.4f} mm2) | "
        f"DRC={lm['tritonroute_drc']} OVF={lm['grt_overflow']} M89={lm['m8_m9_pad_segments']} HB={lm['hb_hold_buf_leaks']} | "
        f"WL={lm['wirelength_um']/1e3:.1f} mm C={lm['spef_cap_pf']:.2f} pF ({res['wall_s']}s)",
        flush=True,
    )
    return res


def build_d1_bitpar(threads: int):
    """#5a D1_K2_2L_6KB (Tiled 4-cut BitPar_TDM1):
       12x wg_w1_bitpar_p4_48x96_u60 (4x W1 + 8x W2 = 55.3K wt)
     +  4x wg_head_bitpar_p4_96x52_u60 (20.0K wt)
     +  3x blk_exactnorm_96_p6_u60
     +  4x blk_nibble_softmax_p10_u60 + 4x blk_tans4b_p7_u60
     + 36 KB 6T Copy SRAM + 5.51 KB ROM = 29 hardened macros!
       Size: 324.000 x 432.000 um = 0.1400 mm2/lane -> 256 lanes @ 2.0 GHz = 1,024 GB/s (~40 mm2/TB)!
    """
    lane_w, lane_h = 324.000, 432.000
    aux_specs = {
        "sram_copy_36kb_6t": {
            "w": 220.320, "h": 54.000, "e070": 6.2, "lk070": 120.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 11, "INPUT"),
                  ("wdata", 32, "INPUT"), ("rdata", 32, "OUTPUT")],
        },
        "rom_d1_5p5kb": {
            "w": 25.920, "h": 41.040, "e070": 0.9, "lk070": 14.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 10, "INPUT")],
            "E": [("rdata", 48, "OUTPUT")],
        },
    }
    # Clean 6-row grid inside 324 x 432 um (every macro snapped to exact 1.728/8.640 grid!)
    placements = [
        # Row 0 (y=8.64, h=54): 36 KB Copy SRAM + 5.51 KB ROM
        ("u_copy_sram", "sram_copy_36kb_6t", 8.640, 8.640, "R0"),
        ("u_rom",       "rom_d1_5p5kb",     250.560, 8.640, "R0"),
    ]
    # Rows 1..3 (y=77.76, 155.52, 233.28): 12x wg_w1 (4 columns x 3 rows; each 66.624x70.848, pitch X=77.76, Y=77.76)
    xs4 = [8.640, 86.400, 164.160, 241.920]
    for r, yw in enumerate([77.760, 155.520, 233.280]):
        for c, xw in enumerate(xs4):
            placements.append((f"u_w1_{r*4+c}", "wg_w1_bitpar_p4_48x96_u60", xw, yw, "R0"))
    # Row 4 (y=311.04): 4x wg_head (62.784x62.784)
    for c, xh in enumerate(xs4):
        placements.append((f"u_head_{c}", "wg_head_bitpar_p4_96x52_u60", xh, 311.040, "R0"))
    # Row 5 (y=380.16): Wait! 380.16 + 65.28 = 445.44 > 432! Bump lane_h to 466.560 (54 x 8.640) so Row 5 fits 3x ExactNorm + 4x Softmax + 4x tANS cleanly!
    lane_h = 501.120  # 58 x 8.640 um!
    # Row 5 (y=380.16): 3x ExactNorm (65.28x65.28) + 2x Softmax? Put 3x ExactNorm on Row 5 (y=380.16) + 4x Softmax & 4x tANS on Row 6 (y=457.92)?
    # Better: check height: 380.16 + 65.28 = 445.44 -> next row at 449.28 (52*8.64) + 39.744 = 489.02 < 501.12!
    # And put 4x tANS (27.648x24.96) next to the 3x ExactNorm on Row 5 (3*77.76 = 233.28, leaving 82 um on right for 2x2 tANS!!)!
    for c in range(3):
        placements.append((f"u_en_{c}", "blk_exactnorm_96_p6_u60", 8.640 + c * 76.032, 380.160, "R0"))
    # 4x tANS in 2x2 block at x=241.92, 278.208; y=380.16, 414.72 (fits cleanly inside 324 x 445!)
    placements += [
        ("u_tans_0", "blk_tans4b_p7_u60", 241.920, 380.160, "R0"),
        ("u_tans_1", "blk_tans4b_p7_u60", 279.936, 380.160, "R0"),
        ("u_tans_2", "blk_tans4b_p7_u60", 241.920, 414.720, "R0"),
        ("u_tans_3", "blk_tans4b_p7_u60", 279.936, 414.720, "R0"),
    ]
    # Row 6 (y=449.28): 4x Softmax (40.704x39.744) spaced cleanly across 324 um
    for c in range(4):
        placements.append((f"u_sm_{c}", "blk_nibble_softmax_p10_u60", 17.280 + c * 76.032, 449.280, "R0"))

    # Structural Verilog connecting all 29 macros cleanly (exact Pass-1 u60 port names!)
    v = [
        "module d1_k2_2l_bitpar_lane_tile (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire [3:0] stream_id, input wire [31:0] lane_in, output wire [31:0] lane_out",
        ");",
        "  wire [31:0] copy_rdata; wire [47:0] rom_rdata;",
        "  sram_copy_36kb_6t u_copy_sram (.clk(clk), .ce(lane_en), .we(mode_enc), .addr({stream_id, lane_in[6:0]}), .wdata(lane_in), .rdata(copy_rdata));",
        "  rom_d1_5p5kb u_rom (.clk(clk), .ce(lane_en), .addr({stream_id, lane_in[5:0]}), .rdata(rom_rdata));",
    ]
    for i in range(12):
        v.append(f"  wire [383:0] w1_y_{i};")
    for i in range(12):
        src_in = "{rom_rdata[47:16], copy_rdata[31:16], lane_in[31:0], rom_rdata[31:0], copy_rdata[31:0], lane_in[31:0], rom_rdata[15:0]}" if i == 0 else f"w1_y_{i-1}[191:0]"
        v.append(f"  wg_w1_bitpar_p4_48x96_u60 u_w1_{i} (.clk(clk), .x_in({src_in}), .y_out(w1_y_{i}));")
    for i in range(3):
        v.append(f"  wire [383:0] en_y_{i};")
        src_en = "w1_y_11" if i == 0 else f"en_y_{i-1}"
        v.append(f"  blk_exactnorm_96_p6_u60 u_en_{i} (.clk(clk), .x_in({src_en}), .y_out(en_y_{i}));")
    for i in range(4):
        v.append(f"  wire [311:0] hd_y_{i};")
        v.append(f"  wg_head_bitpar_p4_96x52_u60 u_head_{i} (.clk(clk), .x_in(en_y_2[287:0]), .y_out(hd_y_{i}));")
    for i in range(4):
        v.append(f"  wire [95:0] f_{i}, c_{i}; wire [3:0] sym_{i}; wire [5:0] ob_{i}; wire [11:0] st_{i}; wire ov_{i}, ni_{i};")
        v.append(f"  blk_nibble_softmax_p10_u60 u_sm_{i} (.clk(clk), .logits_in(hd_y_{i}[95:0]), .freq_out(f_{i}), .cdf_out(c_{i}));")
        v.append(f"  blk_tans4b_p7_u60 u_tans_{i} (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[{i*4+3}:{i*4}]), .in_bits(lane_in[{i*6+5}:{i*6}]), .freq_in(f_{i}), .cdf_in(c_{i}), .sym_out(sym_{i}), .out_bits(ob_{i}), .out_valid(ov_{i}), .need_in(ni_{i}), .state_out(st_{i}));")
    v.append("  assign lane_out = {sym_3, sym_2, sym_1, sym_0, ob_2[3:0] ^ ob_3[3:0], ob_1[5:0], ob_0[5:0]};")
    v.append("endmodule\n")
    return run_lane_tile("d1_k2_2l_bp", "d1_k2_2l_bitpar_lane_tile", lane_w, lane_h, aux_specs, placements, "\n".join(v), [], [], threads)


def build_d2_bitpar(threads: int):
    """#5c D2_Dense_1L_HFV3 (Tiled 4-cut BitPar_TDM1, 105.6K params, d=78, d_ff=256, K=1 B/cyc):
       16x wg_w1_bitpar_p4_48x96_u60 (73.7K wt tiled W1+W2+Rec/Attn)
     +  2x wg_head_bitpar_p4_96x52_u60 (10.0K wt)
     +  2x blk_exactnorm_96_p6_u60 + 2x Softmax + 2x tANS
     + 72 KB HFV3 6T SRAM + 12 KB ROM = 26 hardened macros!
       Size: 324.000 x 561.600 um (0.1820 mm2/lane) -> 512 lanes @ 2.0 GHz = 1,024 GB/s (~112-124 mm2/TB)!
    """
    lane_w, lane_h = 324.000, 561.600  # 65 x 8.640 um!
    aux_specs = {
        "sram_hfv3_72kb_6t": {
            "w": 216.000, "h": 108.000, "e070": 11.5, "lk070": 240.0,
            "N": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("we", 1, "INPUT"), ("addr", 12, "INPUT"),
                  ("wdata", 64, "INPUT"), ("rdata", 64, "OUTPUT")],
        },
        "rom_d2_12kb": {
            "w": 32.400, "h": 45.360, "e070": 1.4, "lk070": 20.0,
            "W": [("clk", 1, "INPUT"), ("ce", 1, "INPUT"), ("addr", 11, "INPUT")],
            "E": [("rdata", 48, "OUTPUT")],
        },
    }
    xs4 = [8.640, 86.400, 164.160, 241.920]
    placements = [
        ("u_hfv3_sram", "sram_hfv3_72kb_6t", 8.640, 8.640, "R0"),
        ("u_rom",       "rom_d2_12kb",    248.832, 8.640, "R0"),
        # 2x tANS tucked right above u_rom inside y=69.12..116!
        ("u_tans_0", "blk_tans4b_p7_u60", 241.920, 69.120, "R0"),
        ("u_tans_1", "blk_tans4b_p7_u60", 279.936, 69.120, "R0"),
    ]
    # Rows 1..4 (y=129.60, 207.36, 285.12, 362.88): 16x wg_w1 (4x4 array!)
    for r, yw in enumerate([129.600, 207.360, 285.120, 362.880]):
        for c, xw in enumerate(xs4):
            placements.append((f"u_w1_{r*4+c}", "wg_w1_bitpar_p4_48x96_u60", xw, yw, "R0"))
    # Row 5 (y=440.64): 2x ExactNorm + 2x wg_head
    placements += [
        ("u_en_0",   "blk_exactnorm_96_p6_u60",     8.640, 440.640, "R0"),
        ("u_en_1",   "blk_exactnorm_96_p6_u60",    86.400, 440.640, "R0"),
        ("u_head_0", "wg_head_bitpar_p4_96x52_u60",164.160, 440.640, "R0"),
        ("u_head_1", "wg_head_bitpar_p4_96x52_u60",241.920, 440.640, "R0"),
    ]
    # Row 6 (y=518.40): 2x Softmax (518.40 + 39.744 = 558.14 < 561.60!)
    placements += [
        ("u_sm_0", "blk_nibble_softmax_p10_u60", 43.200, 518.400, "R0"),
        ("u_sm_1", "blk_nibble_softmax_p10_u60", 164.160, 518.400, "R0"),
    ]

    v = [
        "module d2_dense_1l_bitpar_lane_tile (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire [3:0] stream_id, input wire [15:0] lane_in, output wire [15:0] lane_out",
        ");",
        "  wire [63:0] sram_rdata; wire [47:0] rom_rdata;",
        "  sram_hfv3_72kb_6t u_hfv3_sram (.clk(clk), .ce(lane_en), .we(mode_enc), .addr({stream_id, lane_in[7:0]}), .wdata({4{lane_in}}), .rdata(sram_rdata));",
        "  rom_d2_12kb u_rom (.clk(clk), .ce(lane_en), .addr({stream_id, lane_in[6:0]}), .rdata(rom_rdata));",
    ]
    for i in range(16):
        v.append(f"  wire [383:0] w1_y_{i};")
    for i in range(16):
        src_in = "{sram_rdata, rom_rdata, sram_rdata[63:16], lane_in, lane_in}" if i == 0 else f"w1_y_{i-1}[191:0]"
        v.append(f"  wg_w1_bitpar_p4_48x96_u60 u_w1_{i} (.clk(clk), .x_in({src_in}), .y_out(w1_y_{i}));")
    v += [
        "  wire [383:0] en_y_0, en_y_1;",
        "  blk_exactnorm_96_p6_u60 u_en_0 (.clk(clk), .x_in(w1_y_15), .y_out(en_y_0));",
        "  blk_exactnorm_96_p6_u60 u_en_1 (.clk(clk), .x_in(en_y_0), .y_out(en_y_1));",
        "  wire [311:0] hd_y_0, hd_y_1;",
        "  wg_head_bitpar_p4_96x52_u60 u_head_0 (.clk(clk), .x_in(en_y_1[287:0]), .y_out(hd_y_0));",
        "  wg_head_bitpar_p4_96x52_u60 u_head_1 (.clk(clk), .x_in(en_y_1[383:96]), .y_out(hd_y_1));",
        "  wire [95:0] f_0, c_0, f_1, c_1; wire [3:0] sym_0, sym_1; wire [5:0] ob_0, ob_1; wire [11:0] st_0, st_1; wire ov_0, ni_0, ov_1, ni_1;",
        "  blk_nibble_softmax_p10_u60 u_sm_0 (.clk(clk), .logits_in(hd_y_0[95:0]), .freq_out(f_0), .cdf_out(c_0));",
        "  blk_nibble_softmax_p10_u60 u_sm_1 (.clk(clk), .logits_in(hd_y_1[95:0]), .freq_out(f_1), .cdf_out(c_1));",
        "  blk_tans4b_p7_u60 u_tans_0 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[3:0]), .in_bits(lane_in[9:4]), .freq_in(f_0), .cdf_in(c_0), .sym_out(sym_0), .out_bits(ob_0), .out_valid(ov_0), .need_in(ni_0), .state_out(st_0));",
        "  blk_tans4b_p7_u60 u_tans_1 (.clk(clk), .rst_n(rst_n), .mode_dec(mode_enc), .stream_id(stream_id), .sym_in(lane_in[7:4]), .in_bits(lane_in[15:10]), .freq_in(f_1), .cdf_in(c_1), .sym_out(sym_1), .out_bits(ob_1), .out_valid(ov_1), .need_in(ni_1), .state_out(st_1));",
        "  assign lane_out = {sym_1, sym_0, ob_1[3:0], ob_0[3:0]};",
        "endmodule\n",
    ]
    return run_lane_tile("d2_dense_1l_bp", "d2_dense_1l_bitpar_lane_tile", lane_w, lane_h, aux_specs, placements, "\n".join(v), [], [], threads)


def build_d3_matvec_quad(threads: int):
    """Reusable 12x wg_w1_bitpar_p4_48x96_u60 super-tile (55.3K weights, 324 x 241.92 um, 2.62 GHz)
       for hierarchical #6a D3_Dense_1L_d162 (7x quad = 387K wt) & #7 D5_Dense_1L_d384!
    """
    lane_w, lane_h = 324.000, 241.920  # 28 x 8.640 um!
    xs4 = [8.640, 86.400, 164.160, 241.920]
    placements = []
    for r, yw in enumerate([8.640, 86.400, 164.160]):
        for c, xw in enumerate(xs4):
            placements.append((f"u_w1_{r*4+c}", "wg_w1_bitpar_p4_48x96_u60", xw, yw, "R0"))
    v = [
        "module bitpar_matvec_12x_tile (",
        "  input wire clk, input wire [191:0] x_in, output wire [191:0] y_out",
        ");",
    ]
    for i in range(12):
        v.append(f"  wire [383:0] w1_y_{i};")
    for i in range(12):
        src = "x_in" if i == 0 else f"w1_y_{i-1}[191:0]"
        v.append(f"  wg_w1_bitpar_p4_48x96_u60 u_w1_{i} (.clk(clk), .x_in({src}), .y_out(w1_y_{i}));")
    v.append("  assign y_out = w1_y_11[191:0];")
    v.append("endmodule\n")
    return run_lane_tile("d3_dense_1l_bp", "bitpar_matvec_12x_tile", lane_w, lane_h, {}, placements, "\n".join(v), [], [], threads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=["d1", "d2"], choices=["d1", "d2", "d3_quad"])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    fn_map = {"d1": build_d1_bitpar, "d2": build_d2_bitpar, "d3_quad": build_d3_matvec_quad}
    if len(args.jobs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.jobs)) as ex:
            futs = [ex.submit(fn_map[j], args.threads) for j in args.jobs]
            for f in futs:
                f.result()
    else:
        fn_map[args.jobs[0]](args.threads)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=["d1", "d2"])
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_BITPAR_TILES_PY.encode()).decode()
    jstr = " ".join(args.jobs)
    cmd = f"""set -euo pipefail
mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_bitpar_tiles.py
{b64}
B64EOF
chmod +x /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_bitpar_tiles.py
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_bitpar_tiles.py --jobs {jstr} --threads {args.threads}
"""
    t0 = time.perf_counter()
    proc = subprocess.Popen(["ssh", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"BitPar L1 tiles failed rc={rc}")
    print(f"[BITPAR TILES COMPLETE] {args.jobs} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
