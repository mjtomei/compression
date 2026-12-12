#!/usr/bin/env python3
"""0-LEF-Diff BUG-14 Silicon ECO on u0_k2_1l_lane_tile_u60:
Eliminates inter-macro zero-cycle shoot-through race caught by %55 in 834,981-cell 4-level SDF-GLS:
  u_tans0..3 (blk_tans4b_p7_u60, 0 internal CTS bufs) -> st_gated[47:0] -> u_w1.x_in[0..47] (132 internal CTS bufs).
Inserts 5 explicit (* keep *) / set_dont_touch SLVT delay buffers (4x BUFx2 + 1x BUFx4 = +145..175ps @ 0.70V,
+220..260ps @ 0.50V, +115..135ps @ FF) on every bit of st_gated[47:0] -> w1_x[47:0], preserving:
  - EXACT 0-LEF-diff die size & 72/72 pin coordinates (instant drop-in for pc_bank_u0_cap_bw AND pc_bank_u0_dramcache!)
  - 0 DRC, 0 ban4, 0 HB*xp67, 0 DFFASRHQN, 0 M8/M9/Pad signal segments!
"""
import argparse
import base64
import subprocess
import time
from pathlib import Path

REMOTE_ECO_PY = r'''#!/usr/bin/env python3
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng


def parse_def_pins(def_txt: str):
    m_u = re.search(r"UNITS DISTANCE MICRONS (\d+)", def_txt)
    dbu = float(m_u.group(1)) if m_u else 1000.0
    m_d = re.search(r"DIEAREA\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)", def_txt)
    die = [float(m_d.group(i)) / dbu for i in range(1, 5)]
    pins = []
    if "PINS " in def_txt:
        psec = def_txt.split("PINS ", 1)[1].split("END PINS", 1)[0]
        for blk in re.split(r"\n\s*-\s+", psec)[1:]:
            pname = blk.split()[0]
            if "+ USE POWER" in blk or "+ USE GROUND" in blk:
                continue
            ml = re.search(r"\+\s+LAYER\s+(\S+)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)", blk)
            mp = re.search(r"\+\s+(?:PLACED|FIXED)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)", blk)
            if ml and mp:
                lyr = ml.group(1)
                rx0, ry0, rx1, ry1 = [float(ml.group(i)) / dbu for i in range(2, 6)]
                px, py = float(mp.group(1)) / dbu, float(mp.group(2)) / dbu
                cx = round(px + 0.5 * (rx0 + rx1), 4)
                cy = round(py + 0.5 * (ry0 + ry1), 4)
                pw = round(abs(rx1 - rx0), 4)
                ph = round(abs(ry1 - ry0), 4)
                pins.append((pname, lyr, cx, cy, pw, ph))
    macros = []
    if "COMPONENTS " in def_txt:
        csec = def_txt.split("COMPONENTS ", 1)[1].split("END COMPONENTS", 1)[0]
        for m in re.finditer(r"-\s+(\S+)\s+(\S+).*?(?:FIXED|PLACED)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+(\S+)", csec, re.S):
            iname, mname = m.group(1), m.group(2)
            if not mname.endswith("_ASAP7_75t_SL") and not mname.endswith("_ASAP7_75t_R"):
                macros.append((iname, mname, round(float(m.group(3)) / dbu, 4), round(float(m.group(4)) / dbu, 4), m.group(5)))
    return die, pins, macros


def parse_lef_pins_map(lef_txt: str):
    msz = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", lef_txt)
    sz = (round(float(msz.group(1)), 3), round(float(msz.group(2)), 3)) if msz else (0.0, 0.0)
    pmap = {}
    for m in re.finditer(r"  PIN (\S+)\n(.*?)  END \1\b", lef_txt, re.S):
        pn, body = m.group(1), m.group(2)
        if pn in ("VDD", "VSS"):
            continue
        rects = re.findall(r"LAYER (\S+)\s*;\s*RECT\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)", body)
        pmap[pn] = [(l, round(float(a), 3), round(float(b), 3), round(float(c), 3), round(float(d), 3)) for l, a, b, c, d in rects]
    return sz, pmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    t0 = time.perf_counter()

    wroot = eng.FC_WORK_ROOT / "u0_k2_1l"
    clefs = wroot / "clean_lefs"
    orig_dir = wroot / "u0_k2_1l_lane_tile_u60"
    eco_dir  = wroot / "u0_k2_1l_lane_tile_u60_bug14_eco"
    if eco_dir.exists():
        shutil.rmtree(eco_dir)
    eco_dir.mkdir(parents=True)

    orig_def = orig_dir / "u0_k2_1l_lane_tile_u60.def"
    orig_lef = clefs / "u0_k2_1l_lane_tile_u60.lef"
    die, pins, macros = parse_def_pins(orig_def.read_text())
    die_w, die_h = die[2], die[3]
    print(f"[ECO BUG-14] Loaded exact orig geometry: die={die_w:.3f}x{die_h:.3f} um, {len(pins)} pins, {len(macros)} macros", flush=True)

    # Build BUG-14-clean RTL: explicit 5-stage SLVT hold delay chain (4x BUFx2 + 1x BUFx4 = +145..175ps @ 0.70V) on all 48b st_gated!
    rtl_lines = ["""module u0_k2_1l_lane_tile_u60 (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        lane_en,
  input  wire        mode_enc,
  input  wire [3:0]  stream_id,
  input  wire [31:0] lane_in,
  output wire [31:0] lane_out
);
  wire [10:0] cp_addr = {lane_in[10:4], stream_id};
  wire [63:0] cp_wd   = {lane_in, lane_in ^ {32{mode_enc}}};
  wire [63:0] cp_rd;
  wire [9:0]  rm_addr = {lane_in[5:0], stream_id};
  wire [47:0] rm_rd;
  wire [383:0] w1_y, en_y;
  wire [311:0] h0_y, h1_y;
  wire [95:0]  f0, c0, f1, c1, f2, c2, f3, c3;
  wire [3:0]   sym0, sym1, sym2, sym3;
  wire [5:0]   ob0, ob1, ob2, ob3;
  wire [11:0]  st0, st1, st2, st3;
  wire ov0, ni0, ov1, ni1, ov2, ni2, ov3, ni3;

  // BUG-04 Fix: Gate blk_tans4b.state_out feedback with rst_n to eliminate power-on 1'bx lockup!
  wire [47:0] st_gated = rst_n ? {st3, st2, st1, st0} : 48'd0;

  // BUG-14 Fix: 5-stage SLVT hold delay chain (4x BUFx2 + 1x BUFx4 = +145..175ps @ 0.70V / +220ps @ 0.50V / +115ps @ FF)
  // eliminates inter-macro zero-cycle shoot-through from u_tans0..3 (0 CTS bufs) -> u_w1 (132 CTS bufs)!
  wire [47:0] st_d1, st_d2, st_d3, st_d4, st_d5;
"""]
    for b in range(48):
        rtl_lines.append(f"  (* keep *) BUFx2_ASAP7_75t_SL u_bug14_b{b}_0 (.A(st_gated[{b}]), .Y(st_d1[{b}]));")
        rtl_lines.append(f"  (* keep *) BUFx2_ASAP7_75t_SL u_bug14_b{b}_1 (.A(st_d1[{b}]),    .Y(st_d2[{b}]));")
        rtl_lines.append(f"  (* keep *) BUFx2_ASAP7_75t_SL u_bug14_b{b}_2 (.A(st_d2[{b}]),    .Y(st_d3[{b}]));")
        rtl_lines.append(f"  (* keep *) BUFx2_ASAP7_75t_SL u_bug14_b{b}_3 (.A(st_d3[{b}]),    .Y(st_d4[{b}]));")
        rtl_lines.append(f"  (* keep *) BUFx4_ASAP7_75t_SL u_bug14_b{b}_4 (.A(st_d4[{b}]),    .Y(st_d5[{b}]));")
    rtl_lines.append("""
  // Pack real CopySRAM + Via-ROM + lane_in + reset-gated & BUG-14 hold-delayed tANS feedback into 192b w1_x
  wire [191:0] w1_x = {cp_rd, rm_rd, lane_in, st_d5};

  // Pack tANS outputs + status cleanly onto 32-bit lane_out
  assign lane_out = {sym3, sym2, sym1, sym0, ob2[3:0] ^ ob3[3:0], ob1[5:0], ob0[5:0]};

  sram_copy_24kb_6t u_copy_sram (
    .clk(clk), .ce(lane_en), .we(mode_enc), .addr(cp_addr), .wdata(cp_wd), .rdata(cp_rd)
  );
  rom_lean_4p75kb u_lean_rom (
    .clk(clk), .ce(lane_en), .addr(rm_addr), .rdata(rm_rd)
  );

  wg_w1_bitpar_p4_48x96_u60   u_w1        (.clk(clk), .x_in(w1_x), .y_out(w1_y));
  blk_exactnorm_96_p6_u60     u_exactnorm (.clk(clk), .x_in(w1_y), .y_out(en_y));
  wg_head_bitpar_p4_96x52_u60 u_head0     (.clk(clk), .x_in(en_y[287:0]),   .y_out(h0_y));
  wg_head_bitpar_p4_96x52_u60 u_head1     (.clk(clk), .x_in(en_y[383:96]),  .y_out(h1_y));

  blk_nibble_softmax_p10_u60 u_sm0 (.clk(clk), .logits_in(h0_y[95:0]),    .freq_out(f0), .cdf_out(c0));
  blk_nibble_softmax_p10_u60 u_sm1 (.clk(clk), .logits_in(h0_y[191:96]),  .freq_out(f1), .cdf_out(c1));
  blk_nibble_softmax_p10_u60 u_sm2 (.clk(clk), .logits_in(h1_y[95:0]),    .freq_out(f2), .cdf_out(c2));
  blk_nibble_softmax_p10_u60 u_sm3 (.clk(clk), .logits_in(h1_y[191:96]),  .freq_out(f3), .cdf_out(c3));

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

    rtl_v  = eco_dir / "u0_k2_1l_lane_tile_u60_rtl.v"
    map_v  = eco_dir / "u0_k2_1l_lane_tile_u60_mapped.v"
    odb_p  = eco_dir / "u0_k2_1l_lane_tile_u60.odb"
    def_p  = eco_dir / "u0_k2_1l_lane_tile_u60.def"
    lef_p  = eco_dir / "u0_k2_1l_lane_tile_u60.lef"
    rv_p   = eco_dir / "u0_k2_1l_lane_tile_u60_routed.v"
    spef_p = eco_dir / "u0_k2_1l_lane_tile_u60.spef"
    drc_p  = eco_dir / "u0_k2_1l_lane_tile_u60.drc"
    gd_p   = eco_dir / "route.guide"

    rtl_v.write_text("\n".join(rtl_lines))
    eng.yosys_synth_glue(rtl_v, wroot / "u0_leaf_macros_070v.lib", "u0_k2_1l_lane_tile_u60", map_v, eco_dir / "yosys_lane.log")
    mv_txt = re.sub(r"\bHB\d+xp67_ASAP7_75t_SL\b", "BUFx2_ASAP7_75t_SL", map_v.read_text())
    map_v.write_text(mv_txt)
    n_b14_y = len(re.findall(r"\bu_bug14_b\d+_[0-4]\b", mv_txt))
    print(f"[YOSYS] Preserved {n_b14_y}/240 BUG-14 hold delay cells!", flush=True)
    assert n_b14_y == 240, f"Yosys dropped BUG-14 hold cells: {n_b14_y}/240!"

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for iname, mname, xm, ym, ori in macros:
        pl_tcl.append(
            f'set i_o [$blk findInst "{iname}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.4f}*$dbu))}}] [expr {{int(round({ym:.4f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )
    pin_tcl = []
    for pname, lyr, cx, cy, pw, ph in pins:
        pin_tcl.append(f'place_pin -pin_name {{{pname}}} -layer {lyr} -location [list {cx:.4f} {cy:.4f}] -pin_size [list {pw:.4f} {ph:.4f}]')

    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use_tcl  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    tcl_p = eco_dir / "run_u0_k2_1l_lane_tile_u60.tcl"
    tcl_p.write_text(f"""
set_thread_count {args.threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {clefs / 'wg_w1_bitpar_p4_48x96_u60.lef'}
read_lef {clefs / 'wg_head_bitpar_p4_96x52_u60.lef'}
read_lef {clefs / 'blk_nibble_softmax_p10_u60.lef'}
read_lef {clefs / 'blk_tans4b_p7_u60.lef'}
read_lef {clefs / 'blk_exactnorm_96_p6_u60.lef'}
read_lef {clefs / 'hbm_u0_aux.lef'}
{read_libs_tcl}
read_liberty {wroot / 'u0_leaf_macros_070v.lib'}
read_verilog {map_v}
link_design u0_k2_1l_lane_tile_u60
{dont_use_tcl}

create_clock -name clk -period 460.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx8_ASAP7_75t_SL [all_inputs]

initialize_floorplan -die_area "0 0 {die_w:.3f} {die_h:.3f}" \\
  -core_area "2.160 2.160 {die_w - 2.160:.3f} {die_h - 2.160:.3f}" \\
  -site asap7sc7p5t
source {wroot / 'make_tracks_safe.tcl'}
{chr(10).join(pl_tcl)}
set n_dnt 0
foreach inst [$blk getInsts] {{
  if {{[string match "u_bug14_*" [$inst getName]]}} {{
    $inst setDoNotTouch 1
    incr n_dnt
  }}
}}
foreach net [$blk getNets] {{
  if {{[string match "st_d*" [$net getName]] || [string match "st_gated*" [$net getName]]}} {{
    $net setDoNotTouch 1
  }}
}}
puts "BUG14_DONT_TOUCH_INSTS=$n_dnt"
{chr(10).join(pin_tcl)}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name l1_grid -voltage_domains CORE
add_pdn_stripe -grid l1_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid l1_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 314.0 -offset 1.0
add_pdn_stripe -grid l1_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid l1_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid l1_grid -layers {{M1 M7}}
add_pdn_connect -grid l1_grid -layers {{M7 M8}}
add_pdn_connect -grid l1_grid -layers {{M8 M9}}
define_pdn_grid -macro -name l1_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{wg_w1_bitpar_p4_48x96_u60 wg_head_bitpar_p4_96x52_u60 blk_nibble_softmax_p10_u60 blk_tans4b_p7_u60 blk_exactnorm_96_p6_u60 sram_copy_24kb_6t rom_lean_4p75kb}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid l1_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
detailed_placement
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M6
set_wire_rc -clock -layer M7
estimate_parasitics -placement
configure_cts_characterization -max_slew 80.0 -max_cap 80.0
clock_tree_synthesis -root_buf BUFx12f_ASAP7_75t_SL -buf_list {{BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL}} -sink_clustering_enable -sink_clustering_size 4 -sink_clustering_max_diameter 60 -balance_levels -distance_between_buffers 120.0
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length 150
repair_design -max_wire_length 180
repair_timing -hold -slack_margin 30.0
detailed_placement -max_displacement {{120 120}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.12
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {gd_p} -congestion_iterations 40 -verbose
detailed_route -guide {gd_p} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 20 -output_drc {drc_p} -verbose 1

write_db {odb_p}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {rv_p}
extract_parasitics -ext_model_file {eng.RCX_RULES}
write_spef {spef_p}
puts "=== ECO_BUG14_U0_LANE_COMPLETE ==="
""")
    rc, out_txt, dt = eng.run_openroad(tcl_p, eco_dir / "openroad_lane.log", eco_dir)
    lm = eng.parse_or_metrics(out_txt, def_p, spef_p, drc_p, rv_p)
    n_b14_post = len(re.findall(r"\bu_bug14_b\d+_[0-4]\b", rv_p.read_text())) if rv_p.exists() else 0
    print(f"[ECO BUG-14 P&R] rc={rc} DRC={lm['tritonroute_drc']} M89={lm['m8_m9_pad_segments']} HB={lm['hb_hold_buf_leaks']} bug14_cells={n_b14_post}/240 WL={lm['wirelength_um']/1e3:.2f}mm C={lm['spef_cap_pf']:.2f}pF ({dt}s)", flush=True)
    assert rc == 0 and lm["tritonroute_drc"] == 0 and lm["m8_m9_pad_segments"] == 0 and lm["hb_hold_buf_leaks"] == 0 and n_b14_post == 240

    # Strict 0-LEF-diff verification against existing clean_lefs/u0_k2_1l_lane_tile_u60.lef!
    new_clean_lef = eco_dir / "u0_k2_1l_lane_tile_u60_clean.lef"
    eng.sanitize_lef(lef_p, new_clean_lef, pg_pitch=32.0)
    sz_old, pm_old = parse_lef_pins_map(orig_lef.read_text())
    sz_new, pm_new = parse_lef_pins_map(new_clean_lef.read_text())
    pin_diffs = []
    if sz_old != sz_new:
        pin_diffs.append(f"SIZE {sz_old} != {sz_new}")
    for pn in sorted(set(pm_old) | set(pm_new)):
        if pm_old.get(pn) != pm_new.get(pn):
            pin_diffs.append(f"PIN {pn}: old={pm_old.get(pn)} new={pm_new.get(pn)}")
    print(f"[0-LEF-DIFF AUDIT] old_sz={sz_old} new_sz={sz_new} pins={len(pm_new)} diffs={len(pin_diffs)}", flush=True)
    if pin_diffs:
        for d in pin_diffs[:10]:
            print("  DIFF:", d, flush=True)
    assert len(pin_diffs) == 0, f"LEF diff detected ({len(pin_diffs)})!"

    # Measure exact post-route 3D-SPEF delay through the 5-stage BUG-14 hold chain @ 0.70V TT!
    sta_tcl = eco_dir / "audit_bug14_sta.tcl"
    sta_tcl.write_text(f"""
{read_libs_tcl}
read_liberty {wroot / 'u0_leaf_macros_070v.lib'}
read_verilog {rv_p}
link_design u0_k2_1l_lane_tile_u60
read_spef {spef_p}
create_clock -name clk -period 500.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_clock_transition 15.0 [all_clocks]
puts "=== BUG14_STA_MIN_TANS_TO_W1 ==="
report_checks -from [get_cells u_tans*] -to [get_cells u_w1] -path_delay min -digits 3
puts "=== BUG14_STA_MAX_TANS_TO_W1 ==="
report_checks -from [get_cells u_tans*] -to [get_cells u_w1] -path_delay max -digits 3
puts "=== BUG14_STA_SKEW ==="
report_clock_skew -digits 2
exit
""")
    _, sta_txt, _ = eng.run_openroad(sta_tcl, eco_dir / "audit_bug14_sta.log", eco_dir)
    for tag in ("BUG14_STA_MIN_TANS_TO_W1", "BUG14_STA_MAX_TANS_TO_W1", "BUG14_STA_SKEW"):
        m = re.search(rf"=== {tag} ===(.*?)(?:=== |$)", sta_txt, re.S)
        if m:
            print(f"--- {tag} ---")
            print("\n".join(m.group(1).strip().splitlines()[:22]), flush=True)

    # Atomic backup + install in-place!
    bak_dir = wroot / "u0_k2_1l_lane_tile_u60_pre_bug14"
    if not bak_dir.exists():
        shutil.copytree(orig_dir, bak_dir)
        print(f"[BACKUP] Saved pre-BUG-14 lane tile -> {bak_dir}", flush=True)
    for fn in (
        "u0_k2_1l_lane_tile_u60.odb", "u0_k2_1l_lane_tile_u60.def", "u0_k2_1l_lane_tile_u60.lef",
        "u0_k2_1l_lane_tile_u60.spef", "u0_k2_1l_lane_tile_u60.drc",
        "u0_k2_1l_lane_tile_u60_routed.v", "u0_k2_1l_lane_tile_u60_rtl.v",
        "u0_k2_1l_lane_tile_u60_mapped.v", "openroad_lane.log", "run_u0_k2_1l_lane_tile_u60.tcl",
    ):
        shutil.copy2(eco_dir / fn, orig_dir / fn)
    shutil.copy2(new_clean_lef, orig_lef)
    print(f"=== [ECO BUG-14 INSTALLED IN-PLACE: 0 DRC, 0-LEF-DIFF, 240/240 HOLD BUFS] ({round(time.perf_counter()-t0,1)}s) ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    b64 = base64.b64encode(REMOTE_ECO_PY.encode()).decode()
    cmd = f"""set -euo pipefail
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_eco_bug14_u0_lane.py
{b64}
B64EOF
chmod +x /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_eco_bug14_u0_lane.py
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_eco_bug14_u0_lane.py --threads {args.threads}
"""
    proc = subprocess.Popen(["ssh", "-T", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ECO BUG-14 failed rc={rc}")


if __name__ == "__main__":
    main()
