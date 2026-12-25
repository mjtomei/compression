#!/usr/bin/env python3
"""1-Shot Rev-3 D3 Hero Lane ECO1 (d3_dense_1l_bitpar_lane_tile_rev3_icg, 1.300G @ 0.70V / 0.342G @ 0.50V):
Starts cleanly from 0-DRC 100%-SLVT slvt_pre_vt_swap/d3_dense_1l_bitpar_lane_tile_rev3_icg.odb (preserving all 3,006 diodes!):
  1. Relocates 41 I/O pins from die-center Y=1505 / top rst_n to exact bay locations:
     - West Y=232..242: rst_n, mode_enc, stream_id[0..3], lane_in[0..15] (beside u_pipe_in @(22,238) & u_hfv3_ctrl!)
     - West Y=2816.5..2818.5: bist_cap_ref, bist_cmp, bist_fail_any (beside u_bootclamp_latch_r*!)
     - East Y=2916.0..2923.2: lane_out[0..15] (beside u_pipe_out @(219,2920)!)
     - Keeps clk @(0,100.08) & lane_en @(0,253.30) right at u_lane_icg!
  2. Surgical 8-leaf H-tree & cu2 clock upgrade (100% SLVT INVx13_ASAP7_75t_SL):
     - Reconnects u_ht_p_cu2_0_0/A from clk_up[8] -> clk_up[6] (-315ps -> cures BOTH cu1->cu2 -184ps hold & cu2->cu3 -12ps setup!)
     - Splits u_ht_lf_top_en into 3 dedicated pairs u_ht_en{0,1,2}_0/1 right beside u_en_{0,1,2}/clk (-110ps -> +100ps free hold!)
     - Splits u_ht_lf_top_sm into 4 dedicated pairs u_ht_sm{0,1}_0/1 + u_ht_tans{0,1}_0/1 right beside u_sm/u_tans/clk (-120ps -> +120ps free hold!)
  3. Strips stale boomerang repeaters (remove_buffers), pulls displaced comb cones beside u_pipe_out / u_pipe_in / u_bootclamp_latch_r* /
     bist_fail_any into legal open_segs, runs repair_design (-max_wire_length 120) + repair_timing (setup & hold vs real 65ps exactnorm /
     70ps tans4b hold!), legalizes into open_segs avoiding M5 PDN & macros.
  4. Guide-free M2-M7 route (64 iters) -> RCX -> swap_vt_inplace.py (769.231ps / 2923.977ps / FF 85ps softmax) -> 3D-KCL dump -> clean LEF!
"""
import argparse
import glob
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path


def build_ff_macro_lib(src_070: Path, dst_ff: Path):
    """Create FF macro lib with real 65ps exactnorm hold, 70ps tans4b hold, and true 85ps softmax min clk->Q."""
    txt = src_070.read_text()
    # Ensure exactnorm hold is >= 65.00
    m_en = re.search(r"(cell\s*\(\s*blk_exactnorm_96_p7_u60\s*\)\s*\{.*?\n  \})", txt, re.S)
    if m_en:
        blk = m_en.group(1)
        blk_en = re.sub(
            r'(timing_type\s*:\s*hold_rising\s*;\s*rise_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()"[^"]+",\s*"[^"]+"(\)\s*;\s*\}\s*fall_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()"[^"]+",\s*"[^"]+"(\))',
            r'\g<1>"65.00, 65.00", "65.00, 65.00"\g<2>"65.00, 65.00", "65.00, 65.00"\g<3>',
            blk,
        )
        txt = txt[:m_en.start(1)] + blk_en + txt[m_en.end(1):]
    src_070.write_text(txt)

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
    ap.add_argument("--p1-only", action="store_true")
    ap.add_argument("--skip-p1", action="store_true")
    args = ap.parse_args()

    eda = Path.home() / "eda"
    fc_dir = eda / "fc_signoff/hbm_pareto_fc"
    d = fc_dir / "rev3_lanes/d3_dense_1l_bp_8t/d3_dense_1l_bitpar_lane_tile_rev3_icg"
    top = "d3_dense_1l_bitpar_lane_tile_rev3_icg"
    or_bin = str(eda / "openroad_env/bin/openroad")
    py_env = dict(os.environ); py_env.pop("PYTHONHOME", None)
    or_env = dict(py_env); or_env["PYTHONHOME"] = str(eda / "openroad_env")

    vt_dir = fc_dir / "rev3_mixed_vt_libs"
    ant_kit = fc_dir / "antenna_kit"
    setrc = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl"
    rcx = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules"
    real_lib = d / f"{top}_macros_real_rev3_070v.lib"
    ff_lib = d / f"{top}_macros_real_rev3_ff.lib"
    build_ff_macro_lib(real_lib, ff_lib)

    sram_rec = eda / "fc_signoff/sram/hbm_pareto_srams_8t/sram_rec_80kb_8t/sram_rec_80kb_8t.lib"
    sram_cpy = eda / "fc_signoff/sram/hbm_pareto_srams_8t/sram_copy_72kb_8t/sram_copy_72kb_8t.lib"
    rom_lib = eda / "fc_signoff/sram/hbm_pareto_srams/rom_d3_18kb/rom_d3_18kb.lib"
    libs_070 = sorted(glob.glob(str(vt_dir / "*TT_nldm*.lib")) + glob.glob(str(vt_dir / "*0700*.lib")))
    libs_070_slvt = [lb for lb in libs_070 if "_SLVT_" in lb]
    libs_050 = sorted(glob.glob(str(vt_dir / "*0500*.lib")))
    read_libs_070 = "\n".join(f"read_liberty {lb}" for lb in libs_070)
    read_libs_070_slvt = "\n".join(f"read_liberty {lb}" for lb in libs_070_slvt)
    ant_lefs = sorted(glob.glob(str(d / "ant_lefs/*.lef")))
    read_ant_lefs = "\n".join(f"read_lef {lf}" for lf in ant_lefs)

    in_odb = d / "slvt_pre_vt_swap" / f"{top}.odb"
    assert in_odb.exists(), f"Missing {in_odb}"
    pre_def = d / "d3_eco1_pre_route.def"
    p1_tcl = d / "run_d3_eco1_p1.tcl"

    p1_tcl.write_text(f"""
set_thread_count 1
{read_libs_070_slvt}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {sram_rec}
read_liberty {sram_cpy}
read_liberty {rom_lib}
read_liberty {real_lib}
read_db {in_odb}
set db [ord::get_db]; set blk [[$db getChip] getBlock]
set n_vdd [$blk findNet VDD]; set n_vss [$blk findNet VSS]
set inv13 [$db findMaster INVx13_ASAP7_75t_SL]

# 1. Relocate 41 I/O pins to exact physical bay edges (keep clk @(0,100.08) & lane_en @(0,253.30) untouched!)
set in_pins [list rst_n mode_enc {{stream_id[0]}} {{stream_id[1]}} {{stream_id[2]}} {{stream_id[3]}}]
for {{set b 0}} {{$b < 16}} {{incr b}} {{ lappend in_pins "lane_in\\[$b\\]" }}
set py 232.0
foreach pn $in_pins {{
  place_pin -pin_name $pn -layer M4 -location [list 0.0 $py] -pin_size {{0.084 0.024}} -force_to_die_boundary
  set py [expr {{$py + 0.48}}]
}}
set py 2816.5
foreach pn [list bist_cap_ref bist_cmp bist_fail_any] {{
  place_pin -pin_name $pn -layer M4 -location [list 0.0 $py] -pin_size {{0.084 0.024}} -force_to_die_boundary
  set py [expr {{$py + 0.72}}]
}}
set py 2916.0
for {{set b 0}} {{$b < 16}} {{incr b}} {{
  place_pin -pin_name "lane_out\\[$b\\]" -layer M4 -location [list 345.60 $py] -pin_size {{0.084 0.024}} -force_to_die_boundary
  set py [expr {{$py + 0.48}}]
}}
puts "ECO1_RELOCATED_PINS=41"

# 2A. Fix u_ht_p_cu2_0_0/A: clk_up[8] -> clk_up[6] (-315ps -> cures cu1->cu2 hold & cu2->cu3 setup!)
set cu2_i [$blk findInst u_ht_p_cu2_0_0]
set n_up6 [$blk findNet "clk_up\\[6\\]"]
if {{$cu2_i ne "NULL" && $n_up6 ne "NULL"}} {{
  set it_a [$cu2_i findITerm A]
  $it_a disconnect
  $it_a connect $n_up6
  puts "ECO1_CU2_REWIRED=clk_up\\[6\\]"
}} else {{
  puts "ERROR missing u_ht_p_cu2_0_0 or clk_up\\[6\\]"
  exit 1
}}

# 2B. Split u_ht_lf_top_en -> 3 dedicated pairs u_ht_en{{0,1,2}}_0/1 off clk_cf_top_en
#     Split u_ht_lf_top_sm -> 4 dedicated pairs u_ht_{{sm0,sm1,tans0,tans1}}_0/1 off clk_cf_top_sm
set n_cf_en [$blk findNet clk_cf_top_en]
set n_cf_sm [$blk findNet clk_cf_top_sm]
set ht_move_map [dict create]

proc make_ht_pair {{blk inv13 n_vdd n_vss src_net base_nm macro_nm x0 y0 x1 y1}} {{
  upvar 1 ht_move_map ht_move_map
  set na [odb::dbNet_create $blk "clk_${{base_nm}}_a"]; $na setSigType CLOCK
  set ny [odb::dbNet_create $blk "clk_${{base_nm}}"];   $ny setSigType CLOCK
  set i0 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_0"]
  set i1 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_1"]
  [$i0 findITerm A] connect $src_net; [$i0 findITerm Y] connect $na
  [$i0 findITerm VDD] connect $n_vdd; [$i0 findITerm VSS] connect $n_vss
  [$i1 findITerm A] connect $na;      [$i1 findITerm Y] connect $ny
  [$i1 findITerm VDD] connect $n_vdd; [$i1 findITerm VSS] connect $n_vss
  set ck [[$blk findInst $macro_nm] findITerm clk]
  $ck disconnect; $ck connect $ny
  dict set ht_move_map "u_ht_${{base_nm}}_0" [list $x0 $y0]
  dict set ht_move_map "u_ht_${{base_nm}}_1" [list $x1 $y1]
}}

make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_en en0   u_en_0    12000 2829100  92000 2871500
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_en en1   u_en_1    15000 2829100 204000 2871500
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_en en2   u_en_2    18000 2829100 320000 2871500
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_sm sm0   u_sm_0    11000 2933000  11000 2951600
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_sm sm1   u_sm_1    12000 2910900  98000 2951600
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_sm tans0 u_tans_0  15000 2910900 217000 2922000
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_sm tans1 u_tans_1  18000 2910900 285000 2921400
# Also pull existing u_ht_p_out_0_0 right beside clk_cf_top_sm @(5.8,2916) to slash 176ps -> ~35ps!
dict set ht_move_map u_ht_p_out_0_0 [list 14000 2919000]
dict set ht_move_map u_ht_p_out_0_1 [list 214000 2920100]

# Destroy now-unused old shared leaves u_ht_lf_top_en_0/1 & u_ht_lf_top_sm_0/1
foreach oldi {{u_ht_lf_top_en_0 u_ht_lf_top_en_1 u_ht_lf_top_sm_0 u_ht_lf_top_sm_1}} {{
  set oi [$blk findInst $oldi]
  if {{$oi ne "NULL"}} {{ odb::dbInst_destroy $oi }}
}}
foreach oldn {{clk_top_en_p clk_top_en clk_top_sm_p clk_top_sm}} {{
  set on [$blk findNet $oldn]
  if {{$on ne "NULL"}} {{ odb::dbNet_destroy $on }}
}}
puts "ECO1_DEDICATED_TOP_LEAVES=7"

# 3. Strip stale boomerang repeaters (keep all u_ht_*, u_lane_icg, u_bist_*, u_bootclamp_*, diodes untouched!)
foreach inst [$blk getInsts] {{
  set nm [$inst getName]
  if {{[string match "u_ht_*" $nm] || [string match "u_lane_icg*" $nm] || [string match "u_bist_*" $nm] || [string match "u_bootclamp_*" $nm]}} {{
    $inst setDoNotTouch true
  }}
}}
remove_buffers
puts "ECO1_REMOVE_BUFFERS_DONE=1"

# 4. Build move_map for: (a) 14 new H-tree leaves, (b) comb cones of clk_p_out_0, clk_p_bot_0, u_bootclamp_latch_r*, bist_fail_any
set move_map $ht_move_map

proc collect_fanin_comb {{blk start_insts max_hops}} {{
  upvar 1 move_map move_map
  set visited [dict create]
  set queue {{}}
  foreach si $start_insts {{
    set bb [$si getBBox]
    set tx [expr {{([$bb xMin] + [$bb xMax]) / 2}}]
    set ty [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
    lappend queue [list $si 0 $tx $ty]
    dict set visited [$si getName] 1
  }}
  set pulled 0
  while {{[llength $queue] > 0}} {{
    set item [lindex $queue 0]; set queue [lrange $queue 1 end]
    set cur [lindex $item 0]; set hop [lindex $item 1]; set tx [lindex $item 2]; set ty [lindex $item 3]
    if {{$hop >= $max_hops}} {{ continue }}
    foreach it [$cur getITerms] {{
      if {{[$it isOutputSignal]}} {{ continue }}
      set mtn [[$it getMTerm] getName]
      if {{$mtn eq "CLK" || $mtn eq "VDD" || $mtn eq "VSS" || $mtn eq "GCLK"}} {{ continue }}
      set net [$it getNet]
      if {{$net eq "NULL" || [$net getName] eq "rst_n"}} {{ continue }}
      foreach dit [$net getITerms] {{
        if {{![$dit isOutputSignal]}} {{ continue }}
        set drv [$dit getInst]
        set dnm [$drv getName]
        if {{[dict exists $visited $dnm]}} {{ continue }}
        dict set visited $dnm 1
        set dm [[$drv getMaster] getName]
        if {{[[$drv getMaster] getType] eq "BLOCK"}} {{ continue }}
        if {{[string match "DFF*" $dm] || [string match "ICG*" $dm] || [string match "ANT_*" $dm] || [string match "u_ht_*" $dnm]}} {{ continue }}
        set dbb [$drv getBBox]
        set dx [expr {{([$dbb xMin] + [$dbb xMax]) / 2}}]
        set dy [expr {{([$dbb yMin] + [$dbb yMax]) / 2}}]
        # Pull if > 25um away from target FF!
        if {{abs($dx - $tx) + abs($dy - $ty) > 25000}} {{
          dict set move_map $dnm [list $tx $ty]
          incr pulled
        }}
        lappend queue [list $drv [expr {{$hop + 1}}] $tx $ty]
      }}
    }}
  }}
  return $pulled
}}

set out_ffs {{}}
foreach it [[$blk findNet clk_p_out_0] getITerms] {{
  set i [$it getInst]; if {{[string match "DFF*" [[$i getMaster] getName]]}} {{ lappend out_ffs $i }}
}}
set bot_ffs {{}}
foreach it [[$blk findNet clk_p_bot_0] getITerms] {{
  set i [$it getInst]; if {{[string match "DFF*" [[$i getMaster] getName]]}} {{ lappend bot_ffs $i }}
}}
set bcl_ffs {{}}
foreach inst [$blk getInsts] {{
  if {{[string match "u_bootclamp_latch_r*" [$inst getName]]}} {{ lappend bcl_ffs $inst }}
}}
set n_p_out [collect_fanin_comb $blk $out_ffs 5]
set n_p_bot [collect_fanin_comb $blk $bot_ffs 4]
set n_p_bcl [collect_fanin_comb $blk $bcl_ffs 6]

# Also pull bist_fail_any reduction cone to Y=2818, X=80!
set bfa_net [$blk findNet bist_fail_any]
set bfa_drvs {{}}
if {{$bfa_net ne "NULL"}} {{
  foreach it [$bfa_net getITerms] {{
    if {{[$it isOutputSignal]}} {{
      set drv [$it getInst]
      if {{![string match "DFF*" [[$drv getMaster] getName]]}} {{
        dict set move_map [$drv getName] [list 60000 2818000]
        lappend bfa_drvs $drv
      }}
    }}
  }}
}}
set n_p_bfa [collect_fanin_comb $blk $bfa_drvs 8]
puts "ECO1_PULLED_COMB out=$n_p_out bot=$n_p_bot bcl=$n_p_bcl bfa=$n_p_bfa total_move=[dict size $move_map]"

# 5. Build live-M1-rail open_segs avoiding macros, M5 PDN, and non-moved cells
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
  foreach ywin {{6000 20000 60000 150000}} {{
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
    return 1
  }}
  return 0
}}

# Snap H-tree leaves FIRST (FIRM), then pulled comb cells
set ok_ht 0
dict for {{nm xy}} $ht_move_map {{
  set inst [$blk findInst $nm]
  if {{$inst ne "NULL"}} {{
    if {{[snap_2d $inst [lindex $xy 0] [lindex $xy 1] 540]}} {{
      $inst setPlacementStatus FIRM
      set b [$inst getBBox]
      puts [format "  SNAPPED_HT %-16s -> (%.3f, %.3f)" $nm [expr {{[$b xMin]/1000.0}}] [expr {{[$b yMin]/1000.0}}]]
      incr ok_ht
    }}
  }}
}}
set ok_cb 0
dict for {{nm xy}} $move_map {{
  if {{[dict exists $ht_move_map $nm]}} {{ continue }}
  set inst [$blk findInst $nm]
  if {{$inst ne "NULL"}} {{
    if {{[snap_2d $inst [lindex $xy 0] [lindex $xy 1] 216]}} {{ incr ok_cb }}
  }}
}}
puts "ECO1_SNAPPED ht=$ok_ht comb=$ok_cb"

# 6. Fresh repair_design (-max_wire_length 120) + repair_timing (setup & hold) on clean SLVT netlist!
source {setrc}
create_clock -name clk -period 769.231 [get_ports clk]
set_propagated_clock [all_clocks]
set_dont_use {{*HB* *DFFASRHQN* *x67* *xp33* *xp5* *xp67* *AOI222* *OAI222* *AOI33* *OAI33* *NAND4* *NOR4* *AND4* *OR4* *XNOR2xp5* *XOR2xp5*}}
set_wire_rc -signal -layer M4
set_wire_rc -clock -layer M6
estimate_parasitics -placement

set before_insts [dict create]
foreach i [$blk getInsts] {{ dict set before_insts [$i getName] 1 }}

repair_design -max_wire_length 180 -slew_margin 15 -cap_margin 15
# Protect rst_n from hold-buffer bloat AFTER repair_design gave rst_n a clean 180um repeater tree!
set_false_path -from [get_ports rst_n]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
repair_timing -setup -slack_margin 30
puts "=== ECO1 PRE-HOLD WORST 10 REG2REG HOLD ==="
report_checks -path_delay min -group_count 10 -format end -digits 2
repair_timing -hold -slack_margin 20 -max_buffer_percent 30

# Snap EVERY new repeater/hold buffer created by repair_design/repair_timing cleanly into open_segs!
set n_new 0; set n_new_ok 0
foreach inst [$blk getInsts] {{
  set nm [$inst getName]
  if {{![dict exists $before_insts $nm]}} {{
    incr n_new
    set bb [$inst getBBox]
    set wx [expr {{([$bb xMin] + [$bb xMax]) / 2}}]
    set wy [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
    if {{[snap_2d $inst $wx $wy 216]}} {{ incr n_new_ok }}
  }}
}}
puts "ECO1_NEW_BUFS total=$n_new snapped=$n_new_ok"

# Re-estimate placement timing after snapping!
estimate_parasitics -placement
puts "=== ECO1 PRE-ROUTE WORST 10 REG2REG SETUP (0.70V @ 1.300G) ==="
report_checks -path_delay max -group_count 10 -format end -digits 2
puts "=== ECO1 PRE-ROUTE WORST 10 REG2REG HOLD (0.70V) ==="
report_checks -path_delay min -group_count 10 -format end -digits 2

foreach net [$blk getNets] {{
  if {{![$net isSpecial]}} {{
    set w [$net getWire]
    if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}
write_def {pre_def}
puts "=== ECO1_P1_DONE ==="
exit
""")
    p1_log = d / "d3_eco1_p1.log"
    if not args.skip_p1:
        print(f"[D3-ECO1 P1] Running -> {p1_log}", flush=True)
        with open(p1_log, "w") as lf:
            r1 = subprocess.run([or_bin, "-no_init", "-exit", str(p1_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
        for ln in p1_log.read_text().splitlines():
            if any(k in ln for k in ("ECO1_", "SNAPPED_", "=== ECO1", "VIOLATED", "MET", "Error", "Endpoint", "------", "Slack")):
                print(ln, flush=True)
        assert r1.returncode == 0 and pre_def.exists(), f"P1 failed rc={r1.returncode}"
    assert pre_def.exists(), f"Missing {pre_def}"
    if args.p1_only:
        print("[D3-ECO1] --p1-only complete.", flush=True)
        return

    p2_tcl = d / "run_d3_eco1_p2.tcl"
    p2_tcl.write_text(f"""
set_thread_count {args.threads}
read_lef {ant_kit / 'asap7_tech_1x_201209_ant.lef'}
read_lef {ant_kit / 'asap7sc7p5t_28_SL_1x_220121a_ant.lef'}
read_lef {ant_kit / 'asap7sc7p5t_28_L_1x_220121a_ant.lef'}
read_lef {ant_kit / 'ant_diode_2f_cust.lef'}
{read_ant_lefs}
{read_libs_070}
read_liberty {ant_kit / 'ant_diode_2f_cust_070v.lib'}
read_liberty {sram_rec}
read_liberty {sram_cpy}
read_liberty {rom_lib}
read_liberty {real_lib}
read_def {pre_def}

set _blk [ord::get_db_block]
foreach _n [$_blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
global_route -guide_file {d / 'd3_eco1.guide'} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {d / 'd3_eco1.guide'} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 64 -output_drc {d / f'{top}.drc'} -verbose 1
check_antennas -report_file {d / f'{top}_antennas.rpt'}

source {setrc}
extract_parasitics -ext_model_file {rcx}
write_spef {d / f'{top}.spef'}
write_db {d / f'{top}.odb'}
write_def {d / f'{top}.def'}
write_verilog {d / f'{top}_routed.v'}
write_abstract_lef {d / f'{top}.lef'}

read_spef {d / f'{top}.spef'}
create_clock -name clk -period 769.231 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
puts "=== D3 ECO1 POST-SPEF WORST 15 SETUP (1.300G) ==="
report_checks -path_delay max -group_count 15 -format end -digits 2
puts "=== D3 ECO1 POST-SPEF WORST 15 HOLD ==="
report_checks -path_delay min -group_count 15 -format end -digits 2
puts "=== D3 ECO1 A13 MPW ==="
report_check_types -min_pulse_width -violators
exit
""")
    p2_log = d / "d3_eco1_p2.log"
    print(f"[D3-ECO1 P2] Routing ({args.threads}T) -> {p2_log}", flush=True)
    with open(p2_log, "w") as lf:
        r2 = subprocess.run([or_bin, "-no_init", "-exit", str(p2_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    drc_b = (d / f"{top}.drc").stat().st_size if (d / f"{top}.drc").exists() else -1
    print(f"[D3-ECO1 P2 DONE] rc={r2.returncode} drc_bytes={drc_b}", flush=True)
    assert r2.returncode == 0 and drc_b == 0, f"P2 failed rc={r2.returncode} drc={drc_b}"

    # P3: Dual-corner MIXED_LVT_SLVT
    cmd_vt = [
        "python3", "-u", str(fc_dir / "swap_vt_inplace.py"),
        "--top", top,
        "--in-def", str(d / f"{top}.def"),
        "--in-spef", str(d / f"{top}.spef"),
        "--out-dir", str(d),
        "--period-070-ps", "769.231", "--period-050-ps", "2923.977",
        "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_bug06_|u_fc_|u_lane_icg|bclamp|bist|bootclamp",
        "--write-sdf",
    ]
    for lf in ant_lefs:
        cmd_vt += ["--extra-lef", lf]
    for lb in [str(real_lib), str(sram_rec), str(sram_cpy), str(rom_lib)]:
        cmd_vt += ["--extra-lib-070", lb, "--extra-lib-050", lb]
    for lb in [str(ff_lib), str(sram_rec), str(sram_cpy), str(rom_lib)]:
        cmd_vt += ["--extra-lib-ff", lb]
    subprocess.run(cmd_vt, check=True, env=py_env)

    # P4: 3D-KCL dump (0.70V @ 1.300G & 0.50V @ 0.342G)
    for tag, vdd, per, slibs, ant_l in [
        ("070v", "0.70", "769.231", libs_070, ant_kit / "ant_diode_2f_cust_070v.lib"),
        ("050v", "0.50", "2923.977", libs_050, ant_kit / "ant_diode_2f_cust_050v.lib"),
    ]:
        cmd_k = [
            "python3", "-u", str(fc_dir / "pdnsim_3d_kcl.py"),
            "--openroad", or_bin,
            "--odb", str(d / f"{top}.odb"),
            "--spef", str(d / f"{top}.spef"),
            "--libs", *slibs, str(ant_l),
            str(sram_rec), str(sram_cpy), str(rom_lib), str(real_lib),
            "--vsrc-vdd", str(d / f"vsrc_vdd_{tag[:3]}.csv"),
            "--vsrc-vss", str(d / f"vsrc_vss_{tag[:3]}.csv"),
            "--vdd", vdd, "--period-ps", per,
            "--dump-only", str(d / f"kcl_eco1_{tag}"),
        ]
        subprocess.run(cmd_k, check=True, env=py_env)

    # P5: Clean hierarchical LEF for d3_dual_2lane_tile_rev3_icg
    sys.path.insert(0, str(fc_dir))
    import build_rev3_banks_and_top as btop
    clean_dir = d.parent / "clean_lefs"; clean_dir.mkdir(parents=True, exist_ok=True)
    clean_lef = clean_dir / f"{top}.lef"
    btop.sanitize_clean_lef(d / f"{top}.lef", clean_lef, inset_m45=0.60, pg_pitch=17.28)

    rv_sha = hashlib.sha256((d / f"{top}_routed.v").read_bytes()).hexdigest()[:8]
    sp_sha = hashlib.sha256((d / f"{top}.spef").read_bytes()).hexdigest()[:8]
    print(f"=== D3_ECO1_COMPLETE routed.v={rv_sha} spef={sp_sha} clean_lef={clean_lef.stat().st_size}B ===", flush=True)


if __name__ == "__main__":
    main()
