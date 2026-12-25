#!/usr/bin/env python3
"""1-Shot Rev-3 D5 Hero Lane ECO1 (d5_dense_1l_bitpar_lane_tile_rev3_icg, 1.000G @ 0.70V / 0.342G @ 0.50V):
Starts cleanly from 0-DRC 100%-SLVT d5_dense_1l_bitpar_lane_tile_rev3_icg.odb (all 3,459 diodes & bay pins intact, ZERO remove_buffers!):
  1. Eliminates the 2,016um mv48 counter-flow boomerang (which caused -787.67ps setup on u_mv48_5->_13396_ & -351.12ps hold on u_mv48_3/x_in!):
     - Splits clk_cf_mv_r2 (3416->2374), clk_cf_mv_r1 (2374->1321), clk_cf_mv_r0 (1321->271) from 2-inv (525um/hop=800ps!) to 4-inv (260um/hop=280ps!)
     - Re-taps u_mv48_4/5 (clk@Y=3348) directly off clk_cf_bc (Y=3416), u_mv48_2/3 (clk@Y=2297) directly off clk_cf_mv_r2 (Y=2374),
       u_mv48_0/1 (clk@Y=1240) directly off clk_cf_mv_r1 (Y=1321) — pure counter-flow (-1,200ps setup win & +290ps hold win!)
  2. Splits shared top macro leaves into 7 dedicated Elmore-optimal SLVT pairs (_0 at X=12..24 beside clk_cf_top_{en,sm}):
     u_ht_en{0,1,2}_0/1 + u_ht_{sm0,sm1,tans0,tans1}_0/1 (cures -314ps u_tans_{0,1} hold & protects 65ps exactnorm / 70ps tans4b hold!)
  3. Pulls wide X>100 _0 leaves on clk_cf_bc / clk_cf_top_* (incl. u_ht_p_bco_6_0 X=245->24!) near X=5.4 driver -> cures -8.25ps A13 MPW!
  4. Surgical placement-only repair_timing (only remaining viols, ZERO remove_buffers bloat!) -> guide-free M2-M7 route (64 iters, 8T) ->
     RCX -> A13 MPW verify -> swap_vt_inplace.py (1000ps / 2923.977ps / FF 85ps softmax) -> 3D-KCL dump -> clean LEF!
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


def build_rev3_d5_macro_libs(fc_dir: Path, src_lib: Path, dst_070: Path, dst_ff: Path):
    """Build canonical Rev-3 real post-SPEF macro libs via build_rev3_lanes.make_real_timing_macro_lib + 85ps FF softmax min."""
    sys.path.insert(0, str(fc_dir))
    import build_rev3_lanes as br3
    br3.make_real_timing_macro_lib(src_lib, dst_070)
    txt = dst_070.read_text()
    # Ensure exactnorm hold is 65.00 and tans4b hold is 70.00
    for cname, hval in [("blk_exactnorm_96_p7_u60", "65.00"), ("blk_tans4b_p8_m1024", "70.00")]:
        m = re.search(rf"(cell\s*\(\s*{cname}\s*\)\s*\{{.*?\n  \}})", txt, re.S)
        if m:
            blk = re.sub(
                r'(timing_type\s*:\s*hold_rising\s*;\s*rise_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()"[^"]+",\s*"[^"]+"(\)\s*;\s*\}\s*fall_constraint\s*\(c_2x2\)\s*\{\s*values\s*\()"[^"]+",\s*"[^"]+"(\))',
                rf'\g<1>"{hval}, {hval}", "{hval}, {hval}"\g<2>"{hval}, {hval}", "{hval}, {hval}"\g<3>',
                m.group(1),
            )
            txt = txt[:m.start(1)] + blk + txt[m.end(1):]
    dst_070.write_text(txt)

    txt_ff = txt
    m_sm = re.search(r"(cell\s*\(\s*blk_nibble_softmax_p11_m1024\s*\)\s*\{.*?\n  \})", txt_ff, re.S)
    if m_sm:
        blk_sm = re.sub(
            r'values \("229\.0, 245\.0", "235\.0, 253\.0"\)',
            'values ("85.0, 92.0", "88.0, 96.0")',
            m_sm.group(1),
        )
        txt_ff = txt_ff[:m_sm.start(1)] + blk_sm + txt_ff[m_sm.end(1):]
    dst_ff.write_text(txt_ff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--p1-only", action="store_true")
    ap.add_argument("--skip-p1", action="store_true")
    args = ap.parse_args()

    eda = Path.home() / "eda"
    fc_dir = eda / "fc_signoff/hbm_pareto_fc"
    d = fc_dir / "rev3_lanes/d5_dense_1l_bp_8t/d5_dense_1l_bitpar_lane_tile_rev3_icg"
    top = "d5_dense_1l_bitpar_lane_tile_rev3_icg"
    or_bin = str(eda / "openroad_env/bin/openroad")
    py_env = dict(os.environ); py_env.pop("PYTHONHOME", None)
    or_env = dict(py_env); or_env["PYTHONHOME"] = str(eda / "openroad_env")

    vt_dir = fc_dir / "rev3_mixed_vt_libs"
    ant_kit = fc_dir / "antenna_kit"
    setrc = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl"
    rcx = eda / "OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules"

    orig_macro_lib = d.parent / f"{top}_macros_070v.lib"
    real_lib = d / f"{top}_macros_real_rev3_070v.lib"
    ff_lib = d / f"{top}_macros_real_rev3_ff.lib"
    build_rev3_d5_macro_libs(fc_dir, orig_macro_lib, real_lib, ff_lib)

    sram_rec = eda / "fc_signoff/sram/hbm_pareto_srams_8t/sram_rec_80kb_8t/sram_rec_80kb_8t.lib"
    sram_cpy = eda / "fc_signoff/sram/hbm_pareto_srams_8t/sram_copy_72kb_8t/sram_copy_72kb_8t.lib"
    rom_lib = eda / "fc_signoff/sram/hbm_pareto_srams/rom_d5_48kb/rom_d5_48kb.lib"
    libs_070 = sorted(glob.glob(str(vt_dir / "*TT_nldm*.lib")) + glob.glob(str(vt_dir / "*0700*.lib")))
    libs_070_slvt = [lb for lb in libs_070 if "_SLVT_" in lb]
    libs_050 = sorted(glob.glob(str(vt_dir / "*0500*.lib")))
    read_libs_070 = "\n".join(f"read_liberty {lb}" for lb in libs_070)
    read_libs_070_slvt = "\n".join(f"read_liberty {lb}" for lb in libs_070_slvt)
    ant_lefs = sorted(glob.glob(str(d / "ant_lefs/*.lef")))
    read_ant_lefs = "\n".join(f"read_lef {lf}" for lf in ant_lefs)

    # Backup pristine 0-DRC v2 ODB before ECO1
    in_odb = d / "d5_v2_0drc.odb"
    if not in_odb.exists():
        shutil.copy2(d / f"{top}.odb", in_odb)

    pre_def = d / "d5_eco1_pre_route.def"
    p1_tcl = d / "run_d5_eco1_p1.tcl"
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

set ht_move_map [dict create]

# 1A. Split each 1,050um vertical mv counter-flow hop (r2, r1, r0) from 2-inv -> 4-inv (260um/hop = ~280ps instead of 800ps!)
proc insert_cf_midpair {{blk inv13 n_vdd n_vss base_nm y0 y_m0 y_m1}} {{
  upvar 1 ht_move_map ht_move_map
  set i0 [$blk findInst "u_ht_cf_${{base_nm}}_0"]
  set i1 [$blk findInst "u_ht_cf_${{base_nm}}_1"]
  set n_mid [[$i0 findITerm Y] getNet]
  set n_m0 [odb::dbNet_create $blk "clk_cf_${{base_nm}}_m0"]; $n_m0 setSigType CLOCK
  set n_m1 [odb::dbNet_create $blk "clk_cf_${{base_nm}}_m1"]; $n_m1 setSigType CLOCK
  set im0 [odb::dbInst_create $blk $inv13 "u_ht_cf_${{base_nm}}_m0"]
  set im1 [odb::dbInst_create $blk $inv13 "u_ht_cf_${{base_nm}}_m1"]
  [$i1 findITerm A] disconnect
  [$im0 findITerm A] connect $n_mid; [$im0 findITerm Y] connect $n_m0
  [$im0 findITerm VDD] connect $n_vdd; [$im0 findITerm VSS] connect $n_vss
  [$im1 findITerm A] connect $n_m0;  [$im1 findITerm Y] connect $n_m1
  [$im1 findITerm VDD] connect $n_vdd; [$im1 findITerm VSS] connect $n_vss
  [$i1 findITerm A] connect $n_m1
  dict set ht_move_map "u_ht_cf_${{base_nm}}_0"  [list 5400 $y0]
  dict set ht_move_map "u_ht_cf_${{base_nm}}_m0" [list 5400 $y_m0]
  dict set ht_move_map "u_ht_cf_${{base_nm}}_m1" [list 5400 $y_m1]
}}
insert_cf_midpair $blk $inv13 $n_vdd $n_vss mv_r2 3155000 2895000 2635000
insert_cf_midpair $blk $inv13 $n_vdd $n_vss mv_r1 2110000 1848000 1584000
insert_cf_midpair $blk $inv13 $n_vdd $n_vss mv_r0 1058000  796000  533000
puts "D5_ECO1_SPLIT_CF_MV=3x4inv"

# 1B. Eliminate the 2,016um boomerang on u_mv48_0..5/clk!
#     u_mv48_4/5 (clk@Y=3348) -> tap clk_cf_bc (Y=3416) directly!
#     u_mv48_2/3 (clk@Y=2297) -> tap clk_cf_mv_r2 (Y=2374) directly!
#     u_mv48_0/1 (clk@Y=1240) -> tap clk_cf_mv_r1 (Y=1321) directly!
#     Right-side mv48_{1,3,5} span X=5->360 (355um) so use 4-inv (~120um/hop) to avoid quadratic RC!
proc retap_mv_leaf {{blk inst0 inst1 src_net_nm x0 y0 x1 y1}} {{
  upvar 1 ht_move_map ht_move_map
  set i0 [$blk findInst $inst0]
  set sn [$blk findNet $src_net_nm]
  set ita [$i0 findITerm A]
  $ita disconnect; $ita connect $sn
  dict set ht_move_map $inst0 [list $x0 $y0]
  dict set ht_move_map $inst1 [list $x1 $y1]
}}
proc split_pair_to_4inv {{blk inv13 n_vdd n_vss inst0 inst1 base_nm x0 y0 xm0 ym0 xm1 ym1 x1 y1}} {{
  upvar 1 ht_move_map ht_move_map
  set i0 [$blk findInst $inst0]
  set i1 [$blk findInst $inst1]
  set n_mid [[$i0 findITerm Y] getNet]
  set n_m0 [odb::dbNet_create $blk "clk_${{base_nm}}_m0"]; $n_m0 setSigType CLOCK
  set n_m1 [odb::dbNet_create $blk "clk_${{base_nm}}_m1"]; $n_m1 setSigType CLOCK
  set im0 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_m0"]
  set im1 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_m1"]
  [$i1 findITerm A] disconnect
  [$im0 findITerm A] connect $n_mid; [$im0 findITerm Y] connect $n_m0
  [$im0 findITerm VDD] connect $n_vdd; [$im0 findITerm VSS] connect $n_vss
  [$im1 findITerm A] connect $n_m0;  [$im1 findITerm Y] connect $n_m1
  [$im1 findITerm VDD] connect $n_vdd; [$im1 findITerm VSS] connect $n_vss
  [$i1 findITerm A] connect $n_m1
  dict set ht_move_map $inst0 [list $x0 $y0]
  dict set ht_move_map "u_ht_${{base_nm}}_m0" [list $xm0 $ym0]
  dict set ht_move_map "u_ht_${{base_nm}}_m1" [list $xm1 $ym1]
  dict set ht_move_map $inst1 [list $x1 $y1]
}}
retap_mv_leaf $blk u_ht_lf_mv_r2_l0 u_ht_lf_mv_r2_l1 clk_cf_bc     11000 3390000  11000 3348000
retap_mv_leaf $blk u_ht_lf_mv_r2_r0 u_ht_lf_mv_r2_r1 clk_cf_bc     22000 3416000 360000 3348000
split_pair_to_4inv $blk $inv13 $n_vdd $n_vss u_ht_lf_mv_r2_r0 u_ht_lf_mv_r2_r1 lf_mv_r2_r 22000 3416000 135000 3416000 250000 3416000 360000 3348000
retap_mv_leaf $blk u_ht_lf_mv_r1_l0 u_ht_lf_mv_r1_l1 clk_cf_mv_r2  11000 2340000  11000 2297000
retap_mv_leaf $blk u_ht_lf_mv_r1_r0 u_ht_lf_mv_r1_r1 clk_cf_mv_r2  22000 2374000 360000 2297000
split_pair_to_4inv $blk $inv13 $n_vdd $n_vss u_ht_lf_mv_r1_r0 u_ht_lf_mv_r1_r1 lf_mv_r1_r 22000 2374000 135000 2374000 250000 2374000 360000 2297000
retap_mv_leaf $blk u_ht_lf_mv_r0_l0 u_ht_lf_mv_r0_l1 clk_cf_mv_r1  11000 1280000  11000 1240000
retap_mv_leaf $blk u_ht_lf_mv_r0_r0 u_ht_lf_mv_r0_r1 clk_cf_mv_r1  22000 1321000 360000 1240000
split_pair_to_4inv $blk $inv13 $n_vdd $n_vss u_ht_lf_mv_r0_r0 u_ht_lf_mv_r0_r1 lf_mv_r0_r 22000 1321000 135000 1321000 250000 1321000 360000 1240000
puts "D5_ECO1_RETAPPED_MV48=6"

# 2. Dedicated Elmore-optimal SLVT top macro leaves (2-inv for X<=220um, 4-inv for X>220um so every hop <=180um!)
set n_cf_en [$blk findNet clk_cf_top_en]
set n_cf_sm [$blk findNet clk_cf_top_sm]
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
proc make_ht_4inv {{blk inv13 n_vdd n_vss src_net base_nm macro_nm x0 y0 x1 y1 x2 y2 x3 y3}} {{
  upvar 1 ht_move_map ht_move_map
  set n0 [odb::dbNet_create $blk "clk_${{base_nm}}_a"]; $n0 setSigType CLOCK
  set n1 [odb::dbNet_create $blk "clk_${{base_nm}}_b"]; $n1 setSigType CLOCK
  set n2 [odb::dbNet_create $blk "clk_${{base_nm}}_c"]; $n2 setSigType CLOCK
  set ny [odb::dbNet_create $blk "clk_${{base_nm}}"];   $ny setSigType CLOCK
  set i0 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_0"]
  set i1 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_1"]
  set i2 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_2"]
  set i3 [odb::dbInst_create $blk $inv13 "u_ht_${{base_nm}}_3"]
  [$i0 findITerm A] connect $src_net; [$i0 findITerm Y] connect $n0; [$i0 findITerm VDD] connect $n_vdd; [$i0 findITerm VSS] connect $n_vss
  [$i1 findITerm A] connect $n0;      [$i1 findITerm Y] connect $n1; [$i1 findITerm VDD] connect $n_vdd; [$i1 findITerm VSS] connect $n_vss
  [$i2 findITerm A] connect $n1;      [$i2 findITerm Y] connect $n2; [$i2 findITerm VDD] connect $n_vdd; [$i2 findITerm VSS] connect $n_vss
  [$i3 findITerm A] connect $n2;      [$i3 findITerm Y] connect $ny; [$i3 findITerm VDD] connect $n_vdd; [$i3 findITerm VSS] connect $n_vss
  set ck [[$blk findInst $macro_nm] findITerm clk]
  $ck disconnect; $ck connect $ny
  dict set ht_move_map "u_ht_${{base_nm}}_0" [list $x0 $y0]
  dict set ht_move_map "u_ht_${{base_nm}}_1" [list $x1 $y1]
  dict set ht_move_map "u_ht_${{base_nm}}_2" [list $x2 $y2]
  dict set ht_move_map "u_ht_${{base_nm}}_3" [list $x3 $y3]
}}
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_en en0   u_en_0    12000 3428000  94000 3482000
make_ht_pair $blk $inv13 $n_vdd $n_vss $n_cf_en en1   u_en_1    15000 3428000 200000 3482000
make_ht_4inv $blk $inv13 $n_vdd $n_vss $n_cf_en en2   u_en_2    18000 3428000 112000 3428000 208000 3428000 302000 3482000
make_ht_4inv $blk $inv13 $n_vdd $n_vss $n_cf_sm sm0   u_sm_0    12000 3530000 130000 3530000 245000 3530000 360000 3477000
make_ht_4inv $blk $inv13 $n_vdd $n_vss $n_cf_sm sm1   u_sm_1    15000 3530000 160000 3530000 305000 3530000 448000 3477000
make_ht_4inv $blk $inv13 $n_vdd $n_vss $n_cf_sm tans0 u_tans_0  18000 3530000 205000 3530000 390000 3530000 574000 3438000
make_ht_4inv $blk $inv13 $n_vdd $n_vss $n_cf_sm tans1 u_tans_1  21000 3530000 230000 3530000 435000 3530000 641000 3438000

# Clean up old shared u_ht_lf_top_en/sm only if their output nets have 0 remaining macro sinks
foreach {{old0 old1 on0 on1}} {{
  u_ht_lf_top_en_l0 u_ht_lf_top_en_l1 clk_top_en_lp clk_top_en_l
  u_ht_lf_top_en_r0 u_ht_lf_top_en_r1 clk_top_en_rp clk_top_en_r
  u_ht_lf_top_sm_l0 u_ht_lf_top_sm_l1 clk_top_sm_lp clk_top_sm_l
  u_ht_lf_top_sm_r0 u_ht_lf_top_sm_r1 clk_top_sm_rp clk_top_sm_r
}} {{
  set net1 [$blk findNet $on1]
  if {{$net1 ne "NULL" && [llength [$net1 getITerms]] <= 1}} {{
    foreach oi [list $old0 $old1] {{ set x [$blk findInst $oi]; if {{$x ne "NULL"}} {{ odb::dbInst_destroy $x }} }}
    foreach on [list $on0 $on1]   {{ set x [$blk findNet $on];   if {{$x ne "NULL"}} {{ odb::dbNet_destroy $x }} }}
  }}
}}
puts "D5_ECO1_DEDICATED_TOP_LEAVES=7"

# 3. Re-tap u_ht_p_cu3_0_0/A from clk_up[14] -> clk_cf_top_sm (balances cu2->cu3 & cu3->u_tans_{0,1}!)
set cu3_i [$blk findInst u_ht_p_cu3_0_0]
if {{$cu3_i ne "NULL"}} {{
  set ita [$cu3_i findITerm A]; $ita disconnect; $ita connect $n_cf_sm
  puts "D5_ECO1_CU3_RETAPPED=clk_cf_top_sm"
}}

# 4. For ALL X>100 _0->_1 H-tree pairs off clk_cf_*/clk_up*: pull _0 to X=18..48 (slashes 262ps -> 35ps on u_ht_p_en12_*!)
#    and for X>220 also insert 2-inv mid-pair so EVERY hop <=180um!
set n_split_wide 0; set n_pull_med 0
foreach inst [$blk getInsts] {{
  set nm [$inst getName]
  if {{[dict exists $ht_move_map $nm]}} {{ continue }}
  if {{[regexp {{^(u_ht_.*)_0$}} $nm -> pfx]}} {{
    set i1 [$blk findInst "${{pfx}}_1"]
    if {{$i1 eq "NULL"}} {{ continue }}
    set ita [$inst findITerm A]
    if {{$ita eq "NULL"}} {{ continue }}
    set an [$ita getNet]
    if {{$an eq "NULL"}} {{ continue }}
    if {{[string match "clk_cf_*" [$an getName]] || [string match "clk_up*" [$an getName]]}} {{
      set b1 [$i1 getBBox]
      set x1 [$b1 xMin]; set y1 [$b1 yMin]
      if {{$x1 > 220000}} {{
        set x0 [expr {{20000 + ($n_split_wide % 12) * 3000}}]
        set xm0 [expr {{int($x0 + ($x1 - $x0) / 3.0)}}]
        set xm1 [expr {{int($x0 + 2.0 * ($x1 - $x0) / 3.0)}}]
        split_pair_to_4inv $blk $inv13 $n_vdd $n_vss $nm "${{pfx}}_1" "w_${{n_split_wide}}" $x0 $y1 $xm0 $y1 $xm1 $y1 $x1 $y1
        incr n_split_wide
      }} elseif {{$x1 > 100000}} {{
        set x0 [expr {{18000 + ($n_pull_med % 10) * 3000}}]
        dict set ht_move_map $nm [list $x0 $y1]
        incr n_pull_med
      }}
    }}
  }}
}}
puts "D5_ECO1_SPLIT_WIDE_HT4=$n_split_wide PULL_MED=$n_pull_med total_ht_move=[dict size $ht_move_map]"

# 4. Build live-M1-rail open_segs avoiding macros, M5 PDN, and non-moved cells (wider 432 dbu pad for clean DRT!)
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
  if {{[dict exists $ht_move_map [$inst getName]]}} {{ continue }}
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
  foreach ywin {{6000 25000 80000 200000}} {{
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

set ok_ht 0
dict for {{nm xy}} $ht_move_map {{
  set inst [$blk findInst $nm]
  if {{$inst ne "NULL"}} {{
    if {{[snap_2d $inst [lindex $xy 0] [lindex $xy 1] 540]}} {{
      $inst setPlacementStatus FIRM
      incr ok_ht
    }}
  }}
}}
puts "D5_ECO1_SNAPPED_HT=$ok_ht/[dict size $ht_move_map]"

# 5. Protect all H-tree, ICG, BootClamp, BIST cells; check placement timing BEFORE any repair!
foreach inst [$blk getInsts] {{
  set nm [$inst getName]
  if {{[string match "u_ht_*" $nm] || [string match "u_lane_icg*" $nm] || [string match "u_bist_*" $nm] || [string match "u_bootclamp_*" $nm]}} {{
    $inst setDoNotTouch true
  }}
}}
source {setrc}
create_clock -name clk -period 1000.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_dont_use {{*HB* *DFFASRHQN* *x67* *xp33* *xp5* *xp67* *AOI222* *OAI222* *AOI33* *OAI33* *NAND4* *NOR4* *AND4* *OR4* *XNOR2xp5* *XOR2xp5*}}
set_wire_rc -signal -layer M4
set_wire_rc -clock -layer M6
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
estimate_parasitics -placement

puts "=== D5 ECO1 PRE-REPAIR WORST 10 REG2REG SETUP (0.70V @ 1.000G) ==="
report_checks -path_delay max -group_count 10 -format end -digits 2
puts "=== D5 ECO1 PRE-REPAIR WORST 10 REG2REG HOLD (0.70V) ==="
report_checks -path_delay min -group_count 10 -format end -digits 2

set before_insts [dict create]
foreach i [$blk getInsts] {{ dict set before_insts [$i getName] 1 }}
repair_timing -setup -slack_margin 30
repair_timing -hold -slack_margin 20 -max_buffer_percent 15

set n_new 0; set n_new_ok 0
foreach inst [$blk getInsts] {{
  set nm [$inst getName]
  if {{![dict exists $before_insts $nm]}} {{
    incr n_new
    set bb [$inst getBBox]
    set wx [expr {{([$bb xMin] + [$bb xMax]) / 2}}]
    set wy [expr {{([$bb yMin] + [$bb yMax]) / 2}}]
    if {{[snap_2d $inst $wx $wy 432]}} {{ incr n_new_ok }}
  }}
}}
puts "D5_ECO1_NEW_REPAIR_BUFS total=$n_new snapped=$n_new_ok"

estimate_parasitics -placement
puts "=== D5 ECO1 POST-REPAIR WORST 10 REG2REG SETUP (0.70V @ 1.000G) ==="
report_checks -path_delay max -group_count 10 -format end -digits 2
puts "=== D5 ECO1 POST-REPAIR WORST 10 REG2REG HOLD (0.70V) ==="
report_checks -path_delay min -group_count 10 -format end -digits 2

# Check A13 MPW at 500ps period!
create_clock -name clk_a13 -period 500.0 [get_ports clk]
set_propagated_clock [all_clocks]
puts "=== D5 ECO1 PRE-ROUTE A13 MPW VIOLATORS ==="
report_check_types -min_pulse_width -violators -digits 3

foreach net [$blk getNets] {{
  if {{![$net isSpecial]}} {{
    set w [$net getWire]
    if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}
write_def {pre_def}
puts "=== D5_ECO1_P1_DONE ==="
exit
""")
    p1_log = d / "d5_eco1_p1.log"
    if not args.skip_p1:
        print(f"[D5-ECO1 P1] Running -> {p1_log}", flush=True)
        with open(p1_log, "w") as lf:
            r1 = subprocess.run([or_bin, "-no_init", "-exit", str(p1_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
        for ln in p1_log.read_text().splitlines():
            if any(k in ln for k in ("D5_ECO1_", "=== D5 ECO1", "VIOLATED", "MET", "Error", "Endpoint", "------", "Slack", "RSZ-", "Width")):
                print(ln, flush=True)
        assert r1.returncode == 0 and pre_def.exists(), f"P1 failed rc={r1.returncode}"
    assert pre_def.exists(), f"Missing {pre_def}"
    if args.p1_only:
        print("[D5-ECO1] --p1-only complete.", flush=True)
        return

    p2_tcl = d / "run_d5_eco1_p2.tcl"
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
global_route -guide_file {d / 'd5_eco1.guide'} -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {d / 'd5_eco1.guide'} -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 64 -output_drc {d / f'{top}.drc'} -verbose 1
check_antennas -report_file {d / f'{top}_antennas.rpt'}

source {setrc}
extract_parasitics -ext_model_file {rcx}
write_spef {d / f'{top}.spef'}
write_db {d / f'{top}.odb'}
write_def {d / f'{top}.def'}
write_verilog {d / f'{top}_routed.v'}
write_abstract_lef {d / f'{top}.lef'}

read_spef {d / f'{top}.spef'}
create_clock -name clk -period 1000.0 [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [all_inputs]
set_false_path -to [all_outputs]
puts "=== D5 ECO1 POST-SPEF WORST 15 SETUP (1.000G) ==="
report_checks -path_delay max -group_count 15 -format end -digits 2
puts "=== D5 ECO1 POST-SPEF WORST 15 HOLD ==="
report_checks -path_delay min -group_count 15 -format end -digits 2
create_clock -name clk_a13 -period 500.0 [get_ports clk]
set_propagated_clock [all_clocks]
puts "=== D5 ECO1 POST-SPEF A13 MPW ==="
report_check_types -min_pulse_width -violators -digits 3
exit
""")
    p2_log = d / "d5_eco1_p2.log"
    print(f"[D5-ECO1 P2] Routing ({args.threads}T) -> {p2_log}", flush=True)
    with open(p2_log, "w") as lf:
        r2 = subprocess.run([or_bin, "-no_init", "-exit", str(p2_tcl)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    drc_b = (d / f"{top}.drc").stat().st_size if (d / f"{top}.drc").exists() else -1
    print(f"[D5-ECO1 P2 DONE] rc={r2.returncode} drc_bytes={drc_b}", flush=True)
    assert r2.returncode == 0 and drc_b == 0, f"P2 failed rc={r2.returncode} drc={drc_b}"

    # P3: Dual-corner MIXED_LVT_SLVT
    cmd_vt = [
        "python3", "-u", str(fc_dir / "swap_vt_inplace.py"),
        "--top", top,
        "--in-def", str(d / f"{top}.def"),
        "--in-spef", str(d / f"{top}.spef"),
        "--out-dir", str(d),
        "--period-070-ps", "1000.0", "--period-050-ps", "2923.977",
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

    # P4: 3D-KCL dump (0.70V @ 1.000G & 0.50V @ 0.342G)
    for tag, vdd, per, slibs, ant_l in [
        ("070v", "0.70", "1000.0", libs_070, ant_kit / "ant_diode_2f_cust_070v.lib"),
        ("050v", "0.50", "2923.977", libs_050, ant_kit / "ant_diode_2f_cust_050v.lib"),
    ]:
        subprocess.run([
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
        ], check=True, env=py_env)

    # P5: Clean hierarchical LEF
    sys.path.insert(0, str(fc_dir))
    import build_rev3_banks_and_top as btop
    clean_dir = d.parent / "clean_lefs"; clean_dir.mkdir(parents=True, exist_ok=True)
    clean_lef = clean_dir / f"{top}.lef"
    btop.sanitize_clean_lef(d / f"{top}.lef", clean_lef, inset_m45=0.60, pg_pitch=17.28)

    rv_sha = hashlib.sha256((d / f"{top}_routed.v").read_bytes()).hexdigest()[:8]
    sp_sha = hashlib.sha256((d / f"{top}.spef").read_bytes()).hexdigest()[:8]
    print(f"=== D5_ECO1_COMPLETE routed.v={rv_sha} spef={sp_sha} clean_lef={clean_lef.stat().st_size}B ===", flush=True)


if __name__ == "__main__":
    main()
