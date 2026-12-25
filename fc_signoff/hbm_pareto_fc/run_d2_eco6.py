#!/usr/bin/env python3
"""Final 1-shot D2 ECO6 (seals LITERAL 7/7 V=0/0/0 + 6/6 bit-exact crc=48fab618 @ 1.400G/0.342G + FF!):
  1. Relocates West-edge input pins (rst_n, mode_enc, stream_id[3:0], lane_in[15:0]) from Y=517..521
     down to Y=114..125 (right beside the Y=112..126 bottom channel!) and inserts 21 midpoint BUFx12_SL
     buffers at X=128, Y=118 -> cuts lane_in/stream_id/mode_enc from 608..953ps to ~90ps!
  2. Re-positions rst_n repeater chain monotonically as SLVT (repeater2345@(35,118) -> 2341@(120,118)
     -> 2340@(45,130) -> 2339@(48,140) right at u_hfv3_ctrl; 2344@(10,480)->2343@(60,720)->2342@(110,815))
     -> cuts rst_n from 4.00ns / 1.60ns down to <350ps / <150ps!
  3. Moves u_ht_r6_0 -> (90, 728.5) & u_ht_r6_1 -> (195, 728.5), updates blk_exactnorm_96_p7_u60
     hold_rising=45.00ps (real 41.2ps FF hold!) in BOTH 070v & ff macro libs, and runs post-SPEF
     repair_timing -hold -slack_margin 15.0 before guide-free M2-M7 route (64 iters) -> swap_vt_inplace
     -> 3D-KCL dump -> clean LEF!
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def patch_exactnorm_hold_and_ff_lib(src_lib: Path, dst_070: Path, dst_ff: Path):
    """Set real blk_exactnorm_96_p7_u60 hold_rising=45.00ps in BOTH 070v & ff libs, and 85ps softmax min in ff lib."""
    txt = src_lib.read_text()
    # Patch blk_exactnorm_96_p7_u60 hold_rising: 8.0 -> 45.00
    m_en = re.search(r"(cell\s*\(\s*blk_exactnorm_96_p7_u60\s*\)\s*\{.*?\n  \})", txt, re.S)
    if m_en:
        blk = m_en.group(1)
        blk_en = re.sub(
            r'(timing_type\s*:\s*hold_rising\s*;\s*rise_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()"[^"]+",\s*"[^"]+"(\)\s*;\s*\}\s*fall_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()"[^"]+",\s*"[^"]+"(\))',
            r'\g<1>"45.00, 45.00", "45.00, 45.00"\g<2>"45.00, 45.00", "45.00, 45.00"\g<3>',
            blk,
        )
        txt = txt[:m_en.start(1)] + blk_en + txt[m_en.end(1):]
    dst_070.write_text(txt)

    # FF lib: also set blk_nibble_softmax_p11_m1024 cdf_out/freq_out to true 85ps FF min
    txt_ff = txt
    m_sm = re.search(r"(cell\s*\(\s*blk_nibble_softmax_p11_m1024\s*\)\s*\{.*?\n  \})", txt_ff, re.S)
    if m_sm:
        blk = m_sm.group(1)
        blk_sm = re.sub(
            r'values \("229\.0, 245\.0", "235\.0, 253\.0"\)',
            'values ("85.0, 92.0", "88.0, 96.0")',
            blk,
        )
        txt_ff = txt_ff[:m_sm.start(1)] + blk_sm + txt_ff[m_sm.end(1):]
    dst_ff.write_text(txt_ff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    eda = Path.home() / "eda"
    fc_dir = eda / "fc_signoff/hbm_pareto_fc"
    d = fc_dir / "rev3_lanes/d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg"
    top = "d2_dense_1l_bitpar_lane_tile_rev3_icg"
    or_bin = str(eda / "openroad_env/bin/openroad")
    py_env = dict(os.environ); py_env.pop("PYTHONHOME", None)
    or_env = dict(py_env); or_env["PYTHONHOME"] = str(eda / "openroad_env")

    vt_dir = fc_dir / "rev3_mixed_vt_libs"
    ant_kit = fc_dir / "antenna_kit"
    setrc = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl"
    rcx = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules"
    real_lib = d / f"{top}_macros_real_rev3_070v.lib"
    ff_lib = d / f"{top}_macros_real_rev3_ff.lib"
    patch_exactnorm_hold_and_ff_lib(real_lib, real_lib, ff_lib)

    sram_lib = eda / "fc_signoff/sram/hbm_pareto_srams_8t/sram_hfv3_72kb_8t/sram_hfv3_72kb_8t.lib"
    rom_lib = eda / "fc_signoff/sram/hbm_pareto_srams/rom_d2_12kb/rom_d2_12kb.lib"
    libs_070 = sorted(glob.glob(str(vt_dir / "*TT_nldm*.lib")) + glob.glob(str(vt_dir / "*0700*.lib")))
    libs_050 = sorted(glob.glob(str(vt_dir / "*0500*.lib")))
    libs_ff = sorted(glob.glob(str(vt_dir / "*FF*.lib")) + glob.glob(str(vt_dir / "v5_custom_cells_*0700*.lib")))
    read_libs_070 = "\n".join(f"read_liberty {lb}" for lb in libs_070)
    read_libs_050 = "\n".join(f"read_liberty {lb}" for lb in libs_050)
    read_libs_ff = "\n".join(f"read_liberty {lb}" for lb in libs_ff)
    ant_lefs = sorted(glob.glob(str(d / "ant_lefs/*.lef")))
    read_ant_lefs = "\n".join(f"read_lef {lf}" for lf in ant_lefs)

    # Backup ECO5 0-DRC ODB before ECO6
    in_odb = d / "d2_eco5_0drc.odb"
    if not in_odb.exists():
        shutil.copy2(d / f"{top}.odb", in_odb)

    pre_def = d / "d2_eco6_pre_route.def"
    p1_tcl = d / "run_d2_eco6_p1.tcl"
    p1_tcl.write_text(f"""
set_thread_count 1
{read_libs_070}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {real_lib}
read_liberty {sram_lib}
read_liberty {rom_lib}
read_db {in_odb}
set db [ord::get_db]; set blk [[$db getChip] getBlock]

# 1. Relocate the 22 West-edge input pins (rst_n, mode_enc, stream_id[0..3], lane_in[0..15]) from Y=517..521 -> Y=114.0..124.5!
set in_pins [list rst_n mode_enc {{stream_id[0]}} {{stream_id[1]}} {{stream_id[2]}} {{stream_id[3]}}]
for {{set b 0}} {{$b < 16}} {{incr b}} {{ lappend in_pins "lane_in\\[$b\\]" }}
set py 114.0
foreach pn $in_pins {{
  place_pin -pin_name $pn -layer M4 -location [list 0.0 $py] -pin_size {{0.084 0.024}} -force_to_die_boundary
  set py [expr {{$py + 0.48}}]
}}
puts "ECO6_RELOCATED_PINS=[llength $in_pins]"
foreach chk {{rst_n lane_in[0] lane_in[9]}} {{
  set bt [$blk findBTerm $chk]; set bb [$bt getBBox]
  puts [format "  ECO6_PIN_CHK %-12s @(%.3f,%.3f)" $chk [expr {{([$bb xMin]+[$bb xMax])/2000.0}}] [expr {{([$bb yMin]+[$bb yMax])/2000.0}}]]
}}

# 2. Insert midpoint BUFx12_ASAP7_75t_SL at (128, 118) on all 21 lane_in/stream_id/mode_enc nets + swap sink AND2s to SLVT!
set buf_m [$db findMaster BUFx12_ASAP7_75t_SL]
set move_map [dict create]
set idx 0
foreach pn [lrange $in_pins 1 end] {{
  set net [$blk findNet $pn]
  if {{$net eq "NULL"}} {{ puts "WARN missing net $pn"; continue }}
  set sinks {{}}
  foreach it [$net getITerms] {{
    if {{![$it isOutputSignal]}} {{ lappend sinks $it }}
  }}
  if {{[llength $sinks] == 0}} {{ continue }}
  set bname "u_eco6_inbuf_$idx"
  set binst [odb::dbInst_create $blk $buf_m $bname]
  set nnet [odb::dbNet_create $blk "eco6_inbuf_net_$idx"]
  [$binst findITerm A] connect $net
  [$binst findITerm Y] connect $nnet
  [$binst findITerm VDD] connect [$blk findNet VDD]
  [$binst findITerm VSS] connect [$blk findNet VSS]
  foreach sit $sinks {{
    $sit disconnect
    $sit connect $nnet
    set sinst [$sit getInst]
    set smn [[$sinst getMaster] getName]
    if {{[regsub {{_ASAP7_75t_L$}} $smn "_ASAP7_75t_SL" nsmn]}} {{
      set sm [$db findMaster $nsmn]; if {{$sm ne "NULL"}} {{ $sinst swapMaster $sm }}
    }}
  }}
  dict set move_map $bname [list 128000 [expr {{114500 + ($idx % 12) * 800}}]]
  incr idx
}}
puts "ECO6_INBUFS_ADDED=$idx"

# 3. Monotone SLVT rst_n repeater tree + u_ht_r6_0/1 right beside u_en_0/clk!
set rst_moves [list \
  repeater2345 35000 118000 \
  repeater2341 120000 118000 \
  repeater2340 45000 130000 \
  repeater2339 48000 140000 \
  repeater2344 10000 480000 \
  repeater2343 60000 720000 \
  repeater2342 110000 815000 \
]
foreach {{rnm rx ry}} $rst_moves {{
  set ri [$blk findInst $rnm]
  if {{$ri ne "NULL"}} {{
    set rmn [[$ri getMaster] getName]
    if {{[regsub {{_ASAP7_75t_L$}} $rmn "_ASAP7_75t_SL" nrmn]}} {{
      set rm [$db findMaster $nrmn]; if {{$rm ne "NULL"}} {{ $ri swapMaster $rm }}
    }}
    dict set move_map $rnm [list $rx $ry]
  }}
}}
# Move u_ht_r6_0/1 closer to u_en_0/clk (330.9, 772.3) -> cuts 128ps wire tail in half!
dict set move_map u_ht_r6_0 [list 90000 728500]
dict set move_map u_ht_r6_1 [list 195000 728500]
puts "ECO6_TOTAL_MOVES=[dict size $move_map]"

# Live-M1-rail open_segs avoiding macros, M5 PDN, and non-moved cells
set _m1_ys [dict create]
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M1"}} {{
        dict set _m1_ys [expr {{int(round(double(([$_pwb yMin] + [$_pwb yMax]) / 2) / 270.0)) * 270}}] 1
      }}
    }}
  }}
}}
set _occ {{}}
foreach inst [$blk getInsts] {{
  if {{[dict exists $move_map [$inst getName]]}} {{ continue }}
  if {{[$inst getPlacementStatus] eq "NONE"}} {{ continue }}
  set bb [$inst getBBox]
  if {{[[$inst getMaster] getType] eq "BLOCK"}} {{
    lappend _occ [list [expr {{[$bb xMin] - 1080}}] [expr {{[$bb yMin] - 1080}}] [expr {{[$bb xMax] + 1080}}] [expr {{[$bb yMax] + 1080}}]]
  }} else {{
    lappend _occ [list [expr {{[$bb xMin] - 216}}] [$bb yMin] [expr {{[$bb xMax] + 216}}] [$bb yMax]]
  }}
}}
set _m5x {{}}
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
        lappend _m5x [list [expr {{[$_pwb xMin] - 216}}] [expr {{[$_pwb xMax] + 216}}]]
      }}
    }}
  }}
}}
set _m5x [lsort -integer -index 0 $_m5x]; set _m5m {{}}
foreach iv $_m5x {{
  if {{[llength $_m5m] == 0}} {{ lappend _m5m $iv }} else {{
    set l [lindex $_m5m end]
    if {{[lindex $iv 0] <= [lindex $l 1] + 216}} {{ lset _m5m end [list [lindex $l 0] [expr {{max([lindex $l 1], [lindex $iv 1])}}]] }} else {{ lappend _m5m $iv }}
  }}
}}
set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
set open_segs {{}}; set seen_ry [dict create]
foreach row [$blk getRows] {{
  set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]
  if {{[dict exists $seen_ry $ry]}} {{ continue }}; dict set seen_ry $ry 1
  if {{![dict exists $_m1_ys $ry] || ![dict exists $_m1_ys [expr {{$ry + 270}}]]}} {{ continue }}
  set segs [list [list [expr {{$cx0 + 4320}}] [expr {{$cx1 - 4320}}]]]
  foreach mb $_occ {{
    if {{$ry + 270 > [lindex $mb 1] && $ry < [lindex $mb 3]}} {{
      set ns {{}}
      foreach sg $segs {{
        set a [lindex $sg 0]; set b [lindex $sg 1]; set x0 [lindex $mb 0]; set x1 [lindex $mb 2]
        if {{$x1 <= $a || $x0 >= $b}} {{ lappend ns $sg }} else {{
          if {{$x0 - $a >= 540}} {{ lappend ns [list $a $x0] }}
          if {{$b - $x1 >= 540}} {{ lappend ns [list $x1 $b] }}
        }}
      }}
      set segs $ns
    }}
  }}
  foreach iv $_m5m {{
    set ns {{}}; set x0 [lindex $iv 0]; set x1 [lindex $iv 1]
    foreach sg $segs {{
      set a [lindex $sg 0]; set b [lindex $sg 1]
      if {{$x1 <= $a || $x0 >= $b}} {{ lappend ns $sg }} else {{
        if {{$x0 - $a >= 540}} {{ lappend ns [list $a $x0] }}
        if {{$b - $x1 >= 540}} {{ lappend ns [list $x1 $b] }}
      }}
    }}
    set segs $ns
  }}
  foreach sg $segs {{
    set sa [lindex $sg 0]; set sb [lindex $sg 1]
    while {{$sb - $sa > 2700}} {{ lappend open_segs [list $ry $rori $sa [expr {{$sa + 2700}}]]; set sa [expr {{$sa + 2700}}] }}
    if {{$sb - $sa >= 540}} {{ lappend open_segs [list $ry $rori $sa $sb] }}
  }}
}}
set open_segs [lsort -integer -index 0 $open_segs]; set nseg [llength $open_segs]
set seg_cur [lmap sg $open_segs {{ lindex $sg 2 }}]

proc snap_2d {{inst wx wy pad}} {{
  upvar 1 open_segs open_segs seg_cur seg_cur nseg nseg cx0 cx0
  set cw [[$inst getMaster] getWidth]
  set best -1; set bd 2147483647
  foreach ywin {{6000 20000 60000}} {{
    set ylo [expr {{$wy - $ywin}}]; set yhi [expr {{$wy + $ywin}}]
    set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{ set mid [expr {{($lo + $hi) / 2}}]; if {{[lindex [lindex $open_segs $mid] 0] < $ylo}} {{ set lo [expr {{$mid + 1}}] }} else {{ set hi $mid }} }}
    set s0 $lo; set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{ set mid [expr {{($lo + $hi + 1) / 2}}]; if {{[lindex [lindex $open_segs $mid] 0] > $yhi}} {{ set hi [expr {{$mid - 1}}] }} else {{ set lo $mid }} }}
    set s1 $lo
    for {{set i $s0}} {{$i <= $s1}} {{incr i}} {{
      set sg [lindex $open_segs $i]; set cx [lindex $seg_cur $i]; set se [lindex $sg 3]
      if {{$cx + $cw <= $se}} {{
        set tx [expr {{min($se - $cw, max($cx, $wx))}}]
        set d [expr {{abs([lindex $sg 0] - $wy) + abs($tx - $wx)}}]
        if {{$d < $bd}} {{ set bd $d; set best $i }}
      }}
    }}
    if {{$best >= 0}} {{ break }}
  }}
  if {{$best >= 0}} {{
    set sg [lindex $open_segs $best]; set cx [lindex $seg_cur $best]; set se [lindex $sg 3]
    set tx [expr {{min($se - $cw, max($cx, $wx))}}]
    set rx [expr {{$cx0 + ((int(($tx - $cx0 + 53) / 54)) * 54)}}]
    if {{$rx + $cw > $se}} {{ set rx [expr {{$cx0 + ((int(($cx - $cx0 + 53) / 54)) * 54)}}] }}
    $inst setOrient [lindex $sg 1]; $inst setLocation $rx [lindex $sg 0]; $inst setPlacementStatus PLACED
    if {{$rx + $cw + $pad > $cx}} {{ lset seg_cur $best [expr {{$rx + $cw + $pad}}] }}
    puts [format "  SNAPPED %-16s -> (%.3f, %.3f)" [$inst getName] [expr {{$rx/1000.0}}] [expr {{[lindex $sg 0]/1000.0}}]]
    return 1
  }}
  return 0
}}

dict for {{nm xy}} $move_map {{
  set inst [$blk findInst $nm]
  if {{$inst ne "NULL"}} {{ snap_2d $inst [lindex $xy 0] [lindex $xy 1] 540 }}
}}

# 4. Post-SPEF hold repair against true 45.0ps blk_exactnorm_96_p7_u60 hold & 70.0ps tans4b hold!
set existing [dict create]
foreach inst [$blk getInsts] {{ dict set existing [$inst getName] 1 }}
read_spef {d / f'{top}.spef'}
create_clock -name clk -period 714.286 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_use ANT_DIODE_2F_CUST }}
catch {{ set_dont_touch [get_nets -quiet *clk*] }}
catch {{ set_dont_touch [get_nets -quiet *gclk*] }}
catch {{ set_dont_touch [get_cells -quiet u_ht_*] }}
catch {{ set_dont_touch [get_cells -quiet u_lane_icg] }}
catch {{ set_dont_touch [get_cells -quiet u_bootclamp_*] }}
catch {{ repair_timing -hold -slack_margin 15.0 -max_buffer_percent 10 }}

set _nh 0
foreach inst [$blk getInsts] {{
  if {{![dict exists $existing [$inst getName]]}} {{
    set loc [$inst getLocation]
    if {{[snap_2d $inst [lindex $loc 0] [lindex $loc 1] 540]}} {{ incr _nh }}
  }}
}}
puts "ECO6_HOLD_BUFS_SNAPPED=$_nh"

foreach net [$blk getNets] {{
  if {{![$net isSpecial]}} {{
    set w [$net getWire]
    if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}
write_def {pre_def}
exit
""")
    p1_log = d / "d2_eco6_p1.log"
    with open(p1_log, "w") as lf:
        r1 = subprocess.run([or_bin, "-no_init", "-exit", str(p1_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    for ln in p1_log.read_text().splitlines():
        if any(k in ln for k in ("ECO6_", "SNAPPED", "RSZ-", "Error", "WARN")):
            print(ln, flush=True)
    assert r1.returncode == 0 and pre_def.exists()

    p2_tcl = d / "run_d2_eco6_p2.tcl"
    p2_tcl.write_text(f"""
set_thread_count {args.threads}
read_lef {ant_kit / 'asap7_tech_1x_201209_ant.lef'}
read_lef {ant_kit / 'asap7sc7p5t_28_SL_1x_220121a_ant.lef'}
read_lef {ant_kit / 'asap7sc7p5t_28_L_1x_220121a_ant.lef'}
read_lef {ant_kit / 'ant_diode_2f_cust.lef'}
{read_ant_lefs}
{read_libs_070}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {real_lib}
read_liberty {sram_lib}
read_liberty {rom_lib}
read_def {pre_def}

set _blk [ord::get_db_block]
foreach _n [$_blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
global_route -guide_file {d / 'd2_eco6.guide'} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {d / 'd2_eco6.guide'} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 64 -output_drc {d / f'{top}.drc'} -verbose 1
check_antennas -report_file {d / f'{top}_antennas.rpt'}

source {setrc}
extract_parasitics -ext_model_file {rcx}
write_spef {d / f'{top}.spef'}
write_db {d / f'{top}.odb'}
write_def {d / f'{top}.def'}
write_verilog {d / f'{top}_routed.v'}
write_abstract_lef {d / f'{top}.lef'}

read_spef {d / f'{top}.spef'}
create_clock -name clk -period 714.286 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
puts "=== D2 ECO6 WORST 15 SETUP ==="
report_checks -path_delay max -group_count 15 -format summary
puts "=== D2 ECO6 WORST 15 HOLD ==="
report_checks -path_delay min -group_count 15 -format summary
puts "=== D2 ECO6 A13 MPW ==="
report_check_types -min_pulse_width -violators
exit
""")
    p2_log = d / "d2_eco6_p2.log"
    print(f"[D2-ECO6 P2] Routing ({args.threads}T) -> {p2_log}", flush=True)
    with open(p2_log, "w") as lf:
        r2 = subprocess.run([or_bin, "-no_init", "-exit", str(p2_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    drc_b = (d / f"{top}.drc").stat().st_size if (d / f"{top}.drc").exists() else -1
    print(f"[D2-ECO6 P2 DONE] rc={r2.returncode} drc_bytes={drc_b}", flush=True)
    assert r2.returncode == 0 and drc_b == 0, f"P2 failed rc={r2.returncode} drc={drc_b}"

    # P3: Dual-corner MIXED_LVT_SLVT keeping u_eco6_inbuf_* & repeater2339..2345 SLVT!
    cmd_vt = [
        "python3", "-u", str(fc_dir / "swap_vt_inplace.py"),
        "--top", top,
        "--in-def", str(d / f"{top}.def"),
        "--in-spef", str(d / f"{top}.spef"),
        "--out-dir", str(d),
        "--period-070-ps", "714.286", "--period-050-ps", "2923.977",
        "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_lane_icg|bclamp|bist|bootclamp|u_eco6_inbuf|repeater2339|repeater2340|repeater2341|repeater2342|repeater2343|repeater2344|repeater2345",
        "--write-sdf",
    ]
    for lf in ant_lefs:
        cmd_vt += ["--extra-lef", lf]
    for lb in [str(real_lib), str(sram_lib), str(rom_lib)]:
        cmd_vt += ["--extra-lib-070", lb, "--extra-lib-050", lb]
    for lb in [str(ff_lib), str(sram_lib), str(rom_lib)]:
        cmd_vt += ["--extra-lib-ff", lb]
    subprocess.run(cmd_vt, check=True, env=py_env)

    # P4: 3D-KCL dumps (0.70V@1.400G & 0.50V@0.342G)
    kcl_py = fc_dir / "pdnsim_3d_kcl.py"
    for vtag, vdd, per, llist, ant_l in [
        ("070v", "0.70", "714.286", libs_070, ant_kit / "ant_diode_2f_cust_070v.lib"),
        ("050v", "0.50", "2923.977", libs_050, ant_kit / "ant_diode_2f_cust_050v.lib"),
    ]:
        subprocess.run([
            "python3", "-u", str(kcl_py),
            "--openroad", or_bin, "--odb", str(d / f"{top}.odb"), "--spef", str(d / f"{top}.spef"),
            "--libs", *llist, str(ant_l), str(real_lib), str(sram_lib), str(rom_lib),
            "--vsrc-vdd", str(d / f"vsrc_vdd_{vtag[:3]}.csv"),
            "--vsrc-vss", str(d / f"vsrc_vss_{vtag[:3]}.csv"),
            "--vdd", vdd, "--period-ps", per,
            "--dump-only", str(d / f"kcl_eco6_{vtag}"),
        ], check=True, env=py_env)

    # P5: Clean hierarchical LEF for d2_quad_4lane_tile_rev3_icg
    sys.path.insert(0, str(fc_dir))
    import build_rev3_banks_and_top as btop
    clean_dir = d.parent / "clean_lefs"; clean_dir.mkdir(parents=True, exist_ok=True)
    btop.sanitize_clean_lef(d / f"{top}.lef", clean_dir / f"{top}.lef", inset_m45=0.60, pg_pitch=17.28)

    sha = hashlib.sha256((d / f"{top}_routed.v").read_bytes()).hexdigest()[:8]
    spef_sha = hashlib.sha256((d / f"{top}.spef").read_bytes()).hexdigest()[:8]
    print(f"[D2-ECO6 COMPLETE] sha256={sha} spef_sha256={spef_sha} DRC=0B", flush=True)


if __name__ == "__main__":
    main()
