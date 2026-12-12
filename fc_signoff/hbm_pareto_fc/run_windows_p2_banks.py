#!/usr/bin/env python3
"""Run Phase-2 Level-2 1-PC Unified Design B + Pass-Through Banks (pc_bank_d1_cap_bw & pc_bank_d2_cap_bw)
in parallel on windows-wsl (10 threads each) using the proven 1.728/8.640 um M6/M7 track-aligned recipe!
"""
import argparse
import base64
import subprocess
import time
from pathlib import Path

REMOTE_WIN_BANKS_PY = r'''#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/hbm_pareto_fc")
import remote_hbm_fullchip_engine as eng

CTRL_LEF_SRC = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/pc_hbm3e_ctrl_cap_bw.lef")
AUX_LEF_SRC  = Path("/home/matt/eda/fc_signoff/hbm_pareto_fc/u0_k2_1l/clean_lefs/hbm_u0_aux.lef")


def get_sz(lp: Path):
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
    return float(m.group(1)), float(m.group(2))


def run_bank(design_id: str, threads: int):
    t0 = time.perf_counter()
    cfg_map = {
        "d1_k2_2l":    {"lane_name": "d1_k2_2l_lane_tile",    "lane_lef": eng.FC_WORK_ROOT / "d1_k2_2l/clean_lefs/d1_k2_2l_lane_tile.lef",       "n_lanes": 8, "e_lane": 82.0, "lk_lane": 1950.0},
        "d2_dense_1l": {"lane_name": "d2_dense_1l_lane_tile", "lane_lef": eng.FC_WORK_ROOT / "d2_dense_1l/clean_lefs/d2_dense_1l_lane_tile.lef", "n_lanes": 8, "e_lane": 76.0, "lk_lane": 1700.0},
    }
    dc = cfg_map[design_id]
    lane_name, lane_lef, n_lanes = dc["lane_name"], dc["lane_lef"], dc["n_lanes"]
    tag = design_id.split("_")[0]
    bank_name = f"pc_bank_{tag}_cap_bw"
    ctrl_name = "pc_hbm3e_ctrl_cap_bw"

    wroot = eng.FC_WORK_ROOT / design_id
    clefs = wroot / "clean_lefs"
    clefs.mkdir(parents=True, exist_ok=True)
    tracks = wroot / "make_tracks_safe.tcl"
    tracks.write_text(eng.SAFE_TRACKS_TCL)

    # Sanitize updated Pass-Through controller LEF with 3.0 um Y-inset on M7 PG pins
    ctrl_lef = eng.sanitize_lef(CTRL_LEF_SRC, clefs / f"{ctrl_name}.lef", pg_pitch=32.0)
    # Bump M7 PG pin y-margin to 3.0 um on ctrl_lef so M7 edge signal pins are 100% clear
    ct = ctrl_lef.read_text().replace(" 1.500 ", " 3.000 ").replace(" 67.620 ", " 66.120 ")
    ctrl_lef.write_text(ct)

    lane_w, lane_h = get_sz(lane_lef)
    ctrl_w, ctrl_h = get_sz(ctrl_lef)
    meta_w, meta_h = 75.600, 45.360
    buf_w,  buf_h  = 69.120, 43.200
    avfs_w, avfs_h = 21.600, 23.760

    PC_W = 343.872
    LANE_PITCH_Y = eng.snap(lane_h + 8.640, 8.640)
    y_south = 8.640
    x_meta = 6.912
    x_ctrl = eng.snap(x_meta + meta_w + 10.800, 1.728)
    x_buf  = eng.snap(x_ctrl + ctrl_w + 8.640, 1.728)
    if x_buf + buf_w + 4.320 + avfs_w <= PC_W - 3.456:
        x_avfs = eng.snap(x_buf + buf_w + 4.320, 1.728); y_avfs = y_south
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_south + buf_h, y_avfs + avfs_h)
    else:
        x_avfs = x_buf; y_avfs = eng.snap(y_south + buf_h + 4.320, 8.640)
        south_top = max(y_south + ctrl_h, y_south + meta_h, y_avfs + avfs_h)

    y_lane_start = eng.snap(south_top + 21.600, 8.640)
    bank_h = eng.snap(y_lane_start + n_lanes * LANE_PITCH_Y + 8.640, 8.640)

    aux_txt = AUX_LEF_SRC.read_text()
    lib_cells = []
    for mn, ed, lk in [("sram_mtc_9kb_6t", 4.2, 45.0), ("sram_beatbuf_8kb_6t", 3.5, 35.0), ("blk_avfs_canary_500", 0.4, 15.0)]:
        m_blk = re.search(rf"MACRO {mn}\b.*?END {mn}", aux_txt, re.S)
        tmp_p = clefs / f"_tmp_{mn}.lef"
        tmp_p.write_text(m_blk.group(0))
        mw, mh = get_sz(tmp_p)
        lib_cells.append((mn, mw * mh, eng.parse_lef_signal_pins(tmp_p), ed, lk))
        tmp_p.unlink()
    lib_cells.append((ctrl_name, ctrl_w * ctrl_h, eng.parse_lef_signal_pins(ctrl_lef), 15.914, 586.0))
    lib_cells.append((lane_name, lane_w * lane_h, eng.parse_lef_signal_pins(lane_lef), dc["e_lane"], dc["lk_lane"]))

    bank_lib = wroot / f"{bank_name}_macros_070v.lib"
    eng.write_macro_lib(bank_lib, f"{bank_name}_macros_070v", lib_cells, vdd_v=0.70, temp_c=25.0)

    bdir = wroot / bank_name
    bdir.mkdir(parents=True, exist_ok=True)
    net_v  = bdir / f"{bank_name}.v"
    odb_p  = bdir / f"{bank_name}.odb"
    def_p  = bdir / f"{bank_name}.def"
    lef_p  = bdir / f"{bank_name}.lef"
    rv_p   = bdir / f"{bank_name}_routed.v"
    spef_p = bdir / f"{bank_name}.spef"
    drc_p  = bdir / f"{bank_name}.drc"
    gd_p   = bdir / "route.guide"

    v = [
        f"module {bank_name} (",
        "  input wire clk, input wire rst_n,",
        "  output wire hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,",
        "  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,",
        "  output wire hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,",
        "  input wire hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,",
        "  input wire host_req_valid, output wire host_req_ready, input wire host_req_wr,",
        "  input wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,",
        "  input wire host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,",
        "  output wire host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,",
        "  output wire host_resp_valid, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_mode4k, output wire host_resp_passthrough,",
        "  output wire host_resp_bypass, output wire [7:0] host_resp_bursts,",
        "  input wire csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,",
        "  input wire [1:0] csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,",
        "  output wire avfs_alert,",
        "  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id, output wire host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace, output wire compact_req, output wire [13:0] compact_slab_id",
        ");",
        "  wire tie_hi, tie_lo;",
        "  TIEHIx1_ASAP7_75t_SL u_tiehi (.H(tie_hi));",
        "  TIELOx1_ASAP7_75t_SL u_tielo (.L(tie_lo));",
        "  wire [7:0] comp_bursts_c = {tie_lo, tie_hi, tie_lo, tie_lo, tie_lo, tie_lo, tie_hi, tie_hi};",
        "  wire [7:0] avfs_canary_code, avfs_vdd_trim;",
        "  wire buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr; wire [255:0] buf_sram_wdata, buf_sram_rdata;",
        "  wire codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k; wire [2:0] codec_lane_id; wire [3:0] codec_stream_id;",
        "  wire [7:0] codec_in_bursts; wire codec_in_valid, codec_out_ready; wire [255:0] codec_in_data, lane_out_bus;",
        "  wire [15:0] stat_hits, stat_misses, stat_pt_ops;",
        "  wire mtc_sram_ce, mtc_sram_we; wire [7:0] mtc_sram_addr; wire [255:0] mtc_data_wdata, mtc_data_rdata;",
        "  wire [71:0] mtc_tag_wdata, mtc_tag_rdata; wire [3:0] mtc_tag_way_we;",
        "  wire [13:0] stat_active_slab; wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;",
        "  blk_avfs_canary_500 u_avfs (.clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));",
        "  sram_beatbuf_8kb_6t u_buf_sram (.clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr), .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));",
        "  sram_mtc_9kb_6t u_meta_sram (.clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr), .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata), .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));",
        """  pc_hbm3e_ctrl_cap_bw u_ctrl (
    .clk(clk), .rst_n(rst_n),
    .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
    .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
    .cfg_passthrough_all(cfg_passthrough_all),
    .cfg_btt_base_burst(cfg_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
    .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
    .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_wr(host_req_wr),
    .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr),
    .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
    .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
    .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
    .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
    .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k), .host_resp_passthrough(host_resp_passthrough),
    .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
    .host_resp_bypass(host_resp_bypass), .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
    .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
    .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
    .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
    .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
    .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
    .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
    .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_rdata(mtc_tag_rdata),
    .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
    .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
    .codec_clk_en(codec_clk_en),
    .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(tie_hi), .codec_cmd_enc(codec_cmd_enc),
    .codec_cmd_mode4k(codec_cmd_mode4k), .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id),
    .codec_in_bursts(codec_in_bursts), .codec_in_valid(codec_in_valid), .codec_in_ready(tie_hi), .codec_in_data(codec_in_data),
    .codec_out_valid(tie_hi), .codec_out_ready(codec_out_ready), .codec_out_data(lane_out_bus),
    .codec_done(codec_in_valid), .codec_bypass_flag(tie_lo), .codec_out_bursts(comp_bursts_c),
    .compact_req(compact_req), .compact_slab_id(compact_slab_id),
    .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
    .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_hits), .stat_mtc_misses(stat_misses),
    .stat_pt_ops(stat_pt_ops)
  );""",
    ]
    for ln in range(n_lanes):
        lo, hi = ln * 32, ln * 32 + 31
        v.append(f"  {lane_name} u_lane_{ln} (.clk(clk), .rst_n(rst_n), .lane_en(codec_clk_en), .mode_enc(codec_cmd_enc), .stream_id(codec_stream_id), .lane_in(codec_in_data[{hi}:{lo}]), .lane_out(lane_out_bus[{hi}:{lo}]));")
    v.append("endmodule\n")
    net_v.write_text("\n".join(v))

    placements = [("u_meta_sram", x_meta, y_south, "R0"), ("u_ctrl", x_ctrl, y_south, "R0"),
                  ("u_buf_sram", x_buf, y_south, "R0"), ("u_avfs", x_avfs, y_avfs, "R0")]
    for ln in range(n_lanes):
        placements.append((f"u_lane_{ln}", 17.280, round(y_lane_start + ln * LANE_PITCH_Y, 3), "R0"))

    pl_tcl = ["set db [ord::get_db]; set blk [[$db getChip] getBlock]; set dbu [$blk getDbUnitsPerMicron]"]
    for inst, xm, ym, ori in placements:
        pl_tcl.append(
            f'set i_o [$blk findInst "{inst}"]; $i_o setOrient {ori}; '
            f'$i_o setLocation [expr {{int(round({xm:.3f}*$dbu))}}] [expr {{int(round({ym:.3f}*$dbu))}}]; '
            f'$i_o setPlacementStatus FIRM'
        )
    read_libs = "\n".join(f"read_liberty {lb}" for lb in eng.SL_LIBS)
    dont_use  = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in eng.SL_BANNED) + "\nset_dont_use [get_lib_cells */HB*xp67_*]\n"
    m_cells   = f"{lane_name} {ctrl_name} sram_mtc_9kb_6t sram_beatbuf_8kb_6t blk_avfs_canary_500"
    max_rows_sp = max(400, int((bank_h - y_lane_start - 24.0) / 2.70))

    tcl_p = bdir / f"run_{bank_name}.tcl"
    tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {eng.TECH_LEF}
read_lef {eng.SC_LEF_SL}
read_lef {lane_lef}
read_lef {ctrl_lef}
read_lef {AUX_LEF_SRC}
{read_libs}
read_liberty {bank_lib}
read_verilog {net_v}
link_design {bank_name}
{dont_use}

create_clock -name clk -period 750.0 [get_ports clk]
set_clock_transition 15.0 [all_clocks]
set_driving_cell -lib_cell BUFx12f_ASAP7_75t_SL [all_inputs]
set_max_transition 900.0 [current_design]

initialize_floorplan -die_area "0 0 {PC_W:.3f} {bank_h:.3f}" \\
  -core_area "2.160 2.160 {PC_W-2.160:.3f} {bank_h-2.160:.3f}" \\
  -site asap7sc7p5t
source {tracks}
{chr(10).join(pl_tcl)}

proc pin_names_of {{pats}} {{
  set res {{}}
  foreach pat $pats {{ foreach p [get_ports -quiet $pat] {{ lappend res [get_name $p] }} }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [pin_names_of {{clk rst_n hbm_* avfs_*}}]
set_io_pin_constraint -region top:*    -pin_names [pin_names_of {{host_* csr_* cfg_* compact_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M5 M7}}

add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name pc_grid -voltage_domains CORE
add_pdn_ring -grid pc_grid -layers {{M8 M9}} -widths {{0.480 0.480}} -spacings {{0.480 0.480}} -core_offsets {{0.480 0.480}}
add_pdn_stripe -grid pc_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid pc_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 335.0 -offset 1.5
add_pdn_stripe -grid pc_grid -layer M8 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_stripe -grid pc_grid -layer M9 -width 0.480 -spacing 0.480 -pitch 32.0 -offset 4.0
add_pdn_connect -grid pc_grid -layers {{M1 M7}}
add_pdn_connect -grid pc_grid -layers {{M7 M8}}
add_pdn_connect -grid pc_grid -layers {{M8 M9}}
define_pdn_grid -macro -name pc_macro_grid -grid_over_pg_pins -voltage_domains CORE -cells {{{m_cells}}} -orient {{R0 R180 MX MY}} -halo {{1.500 1.500}}
add_pdn_connect -grid pc_macro_grid -layers {{M7 M8}}
pdngen

global_placement -skip_nesterov_place
set_placement_padding -global -left 2 -right 2
detailed_placement
source {eng.ASAP7_RC}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
estimate_parasitics -placement
repair_design -max_wire_length 1200

set blk [[[ord::get_db] getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set chan_ys {{}}
lappend chan_ys [expr {{int(round(({south_top} + 4.320) * $dbu))}}]
for {{set k 0}} {{$k < {n_lanes}}} {{incr k}} {{
  set cy [expr {{int(round(({y_lane_start} + $k * {LANE_PITCH_Y} + {lane_h} + 3.240) * $dbu))}}]
  lappend chan_ys $cy
}}
set ch_cells [dict create]
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] != "BLOCK"}} {{
    set loc [$inst getLocation]
    set ix [lindex $loc 0]; set iy [lindex $loc 1]
    set best_c 0; set best_d [expr {{abs($iy - [lindex $chan_ys 0])}}]
    for {{set c 1}} {{$c < [llength $chan_ys]}} {{incr c}} {{
      set d [expr {{abs($iy - [lindex $chan_ys $c])}}]
      if {{$d < $best_d}} {{ set best_d $d; set best_c $c }}
    }}
    dict lappend ch_cells $best_c [list $ix $inst]
  }}
}}
set moved_sp 0
dict for {{c clist}} $ch_cells {{
  set sorted_c [lsort -integer -index 0 $clist]
  set cy [lindex $chan_ys $c]
  set n_c [llength $sorted_c]
  set n_rows 5
  set n_cols [expr {{($n_c + $n_rows - 1) / $n_rows}}]
  set step_x [expr {{$n_cols > 1 ? min(4.320, max(1.404, 308.0 / double($n_cols - 1))) : 1.404}}]
  set idx 0
  foreach pair $sorted_c {{
    set inst [lindex $pair 1]
    set r [expr {{$idx % $n_rows}}]
    set col [expr {{$idx / $n_rows}}]
    set ix_new [expr {{int(round((19.440 + ($col % 220) * $step_x) * $dbu))}}]
    set iy_new [expr {{$cy + $r * int(round(1.080 * $dbu))}}]
    $inst setLocation $ix_new $iy_new
    $inst setPlacementStatus PLACED
    incr idx; incr moved_sp
  }}
}}
puts "SNAPPED_TO_INTERLANE_ZERO_OVERLAP=$moved_sp"
detailed_placement -max_displacement {{40 40}}

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M3 0.40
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
puts "=== WIN_BANK_COMPLETE ==="
""")
    print(f"=== [WINDOWS-WSL {threads}T] Hardening {bank_name} ({PC_W:.2f}x{bank_h:.2f} um, {n_lanes}x {lane_name} + Pass-Through {ctrl_name}) ===", flush=True)
    rc, txt, dt = eng.run_openroad(tcl_p, bdir / "openroad_bank.log", bdir)
    bm = eng.parse_or_metrics(txt, def_p, spef_p, drc_p, rv_p)
    assert rc == 0 and bm["tritonroute_drc"] == 0 and lef_p.exists() and spef_p.exists(), (
        f"{bank_name} failed rc={rc} DRC={bm['tritonroute_drc']}:\n" + "\n".join(txt.splitlines()[-30:])
    )
    clean_bank_lef = eng.sanitize_lef(lef_p, clefs / f"{bank_name}.lef", pg_pitch=32.0)
    res = {
        "bank_name": bank_name, "design_id": design_id, "host": "windows-wsl",
        "w_um": PC_W, "h_um": bank_h, "area_mm2": round(PC_W * bank_h / 1e6, 5),
        "n_lanes": n_lanes, "metrics": bm, "wall_s": round(time.perf_counter() - t0, 2),
        "artifacts": {"odb": str(odb_p), "def": str(def_p), "lef": str(clean_bank_lef), "spef": str(spef_p), "routed_v": str(rv_p), "drc": str(drc_p)},
    }
    (wroot / f"{bank_name}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[WIN BANK DONE] {bank_name}: {PC_W:.1f}x{bank_h:.1f} um ({res['area_mm2']:.4f} mm2/PC) | DRC={bm['tritonroute_drc']} M89={bm['m8_m9_pad_segments']} | WL={bm['wirelength_um']/1e3:.1f} mm C={bm['spef_cap_pf']:.2f} pF ({res['wall_s']}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=["d1_k2_2l", "d2_dense_1l"])
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.designs)) as ex:
        futs = [ex.submit(run_bank, d, args.threads) for d in args.designs]
        for f in futs:
            f.result()


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=["d1_k2_2l", "d2_dense_1l"])
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()

    b64 = base64.b64encode(REMOTE_WIN_BANKS_PY.encode()).decode()
    dstr = " ".join(args.designs)
    cmd = f"""set -euo pipefail
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_win_p2_banks.py
{b64}
B64EOF
nice -n 10 python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/remote_win_p2_banks.py --designs {dstr} --threads {args.threads}
"""
    proc = subprocess.Popen(["ssh", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Windows P2 banks failed rc={rc}")


if __name__ == "__main__":
    main()
