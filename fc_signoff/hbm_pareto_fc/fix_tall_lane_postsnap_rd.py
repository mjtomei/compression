#!/usr/bin/env python3
"""Post-FF-Snap repair_design + repair_timing + 2D-legalize + M2-M7 GRT/DRT + MIXED_LVT_SLVT + 3D-KCL dump
for tall Rev-3 Hero Lanes (D2, D3, D5) whose initial build ran repair_design BEFORE tall_mode FF snapping.

Reuses 100% of existing PDN, nudged macros, FIRM H-tree, and <=18um-HPWL FFs — zero re-synthesis or PDN rebuild!
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def detect_eda_root() -> Path:
    return Path.home() / "eda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane-dir", required=True)
    ap.add_argument("--top", required=True)
    ap.add_argument("--period-070-ps", type=float, required=True)
    ap.add_argument("--period-050-ps", type=float, default=2923.977)
    ap.add_argument("--max-wl", type=int, default=180)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-repair-timing", action="store_true")
    args = ap.parse_args()

    eda = detect_eda_root()
    fc_dir = eda / "fc_signoff/hbm_pareto_fc"
    sys.path.insert(0, str(fc_dir))
    import build_rev3_lanes as b3

    d = Path(args.lane_dir)
    top = args.top
    wroot = d.parent
    or_bin = str(eda / "openroad_env/bin/openroad")
    py_env = dict(os.environ)
    py_env.pop("PYTHONHOME", None)
    or_env = dict(py_env)
    if (eda / "openroad_env/lib").exists():
        or_env["PYTHONHOME"] = str(eda / "openroad_env")

    # 1. Backup pre-ECO directory once
    bak = Path(str(d) + "_pre_postsnap_rd")
    if not bak.exists():
        shutil.copytree(d, bak)
        print(f"[BACKUP] {d} -> {bak}", flush=True)

    # 2. Build real-timing Rev-3 macro lib (exact %55 9-macro 0.70V setup/clk2Q!)
    src_lib = wroot / f"{top}_macros_070v.lib"
    if not src_lib.exists():
        src_lib = d / f"{top}_macros_synth.lib"
    real_lib = b3.make_real_timing_macro_lib(src_lib, d / f"{top}_macros_real_rev3_070v.lib")
    print(f"[REAL-LIB] {real_lib}", flush=True)

    # 3. Collect ASAP7 libs + macro LEFs + SRAM/ROM libs from run_<top>.tcl
    libs_hit = subprocess.check_output(
        f"find {eda} -maxdepth 5 -name 'asap7sc7p5t_SEQ_SLVT_TT*.lib' 2>/dev/null",
        shell=True, text=True
    ).splitlines()[0].strip()
    libs_dir = Path(libs_hit).parent
    asap_070 = [l for l in sorted(glob.glob(f"{libs_dir}/*.lib"))
                if ("_SLVT_TT_" in l or "_LVT_TT_" in l) and "FAKE" not in l and "0500" not in l]
    ant_lib = str(fc_dir / "antenna_kit/ant_diode_2f_cust_070v.lib")

    tcl_orig = (d / f"run_{top}.tcl").read_text()
    extra_lefs, extra_libs = [], []
    for line in tcl_orig.splitlines():
        s = line.strip()
        if s.startswith("read_lef "):
            lp = s.split()[1]
            if "asap7" not in lp and "ant_diode" not in lp:
                extra_lefs.append(lp)
        elif s.startswith("read_liberty "):
            lb = s.split()[1]
            if "sram" in lb or "rom" in lb:
                extra_libs.append(lb)
    extra_libs.append(str(real_lib))
    extra_lefs = sorted(set(extra_lefs))
    extra_libs = sorted(set(extra_libs))

    setrc = str(eda / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl")
    rcx_rules = str(eda / "OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules")

    # 4. Write Post-Snap repair_design + repair_timing + 2D-snap + GRT/DRT TCL
    repair_timing_cmd = "" if args.skip_repair_timing else (
        "catch { repair_timing -setup -slack_margin 15.0 -max_buffer_percent 20 }\n"
    )
    tcl_lines = [f"set_thread_count {args.threads}"]
    for lb in asap_070 + [ant_lib] + extra_libs:
        tcl_lines.append(f"read_liberty {lb}")
    tcl_lines.append(f"read_db {d}/{top}.odb")
    tcl_lines.append(f'''
set db [ord::get_db]
set blk [ord::get_db_block]

# Ban HB*, DFFASRHQN, >=4-stack, and LVT during sizing (we run dual-corner MIXED_LVT_SLVT right after DRT!)
set_dont_use {{*DFFASRHQN* *HB* *NAND4* *NOR4* *AND4* *OR4* *AOI222* *OAI222* *AOI32* *OAI32* *AOI33* *OAI33* *AOI2211* *OAI2211* *AOI311* *OAI311* *_ASAP7_75t_L}}

# 1. Strip old signal/clock wires & old ANT_DIODE_2F_CUST cells
set _rm_ant 0
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getName] eq "ANT_DIODE_2F_CUST"}} {{
    odb::dbInst_destroy $inst
    incr _rm_ant
  }}
}}
foreach net [$blk getNets] {{
  if {{![$net isSpecial]}} {{
    set w [$net getWire]
    if {{$w ne "NULL"}} {{ odb::dbWire_destroy $w }}
  }}
}}
puts "STRIPPED_OLD_ANT_DIODES=$_rm_ant"

# 2. Swap any _L stdcells back to _SL temporarily for fast SLVT sizing, and lock ALL FFs + H-tree + ICG + BootClamp FIRM!
set _ff_locked 0; set _comb_unlocked 0; set _to_slvt 0
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] eq "BLOCK"}} {{ continue }}
  set mn [[$inst getMaster] getName]
  if {{[string match "*_ASAP7_75t_L" $mn]}} {{
    set slm [$db findMaster "[string range $mn 0 end-2]_SL"]
    if {{$slm ne "NULL"}} {{ $inst swapMaster $slm; incr _to_slvt }}
  }}
  set nm [$inst getName]
  if {{[$inst findITerm CLK] ne "NULL" || [string match "u_ht_*" $nm] || [string match "u_lane_icg*" $nm] || [string match "u_icg_*" $nm] || [string match "*bclamp*" $nm] || [string match "*bist*" $nm]}} {{
    $inst setPlacementStatus FIRM
    incr _ff_locked
  }} else {{
    $inst setPlacementStatus PLACED
    incr _comb_unlocked
  }}
}}
puts "LOCKED_FIRM=$_ff_locked UNLOCKED_COMB=$_comb_unlocked TO_SLVT=$_to_slvt"

# 3. Run remove_buffers FIRST so true logic gates (not transient old repeaters) are directly attached to FIRM FFs,
#    then pull every DFFHQN/QN-driven AND DFFHQN/D-driving logic gate (e.g. sync-reset AND2!) beside its FIRM FF BEFORE repair_design!
source {setrc}
set_wire_rc -signal -layer M7
set_wire_rc -clock -layer M7
create_clock -name clk -period {args.period_070_ps} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
set_max_transition 180.0 [current_design]
catch {{ set_dont_touch [get_nets -quiet *clk*] }}
catch {{ set_dont_touch [get_nets -quiet *gclk*] }}
catch {{ set_dont_touch [get_cells -quiet u_ht_*] }}
catch {{ set_dont_touch [get_cells -quiet u_lane_icg] }}
catch {{ set_dont_touch [get_cells -quiet *bclamp*] }}
catch {{ set_dont_touch [get_cells -quiet *bist*] }}
remove_buffers

set _qn_pulled 0; set _d_pulled 0
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] ne "BLOCK" && [$inst getPlacementStatus] eq "FIRM"}} {{
    set floc [$inst getLocation]; set fx [lindex $floc 0]; set fy [lindex $floc 1]
    set qnit [$inst findITerm QN]
    if {{$qnit ne "NULL" && [$qnit getNet] ne "NULL"}} {{
      foreach it [[$qnit getNet] getITerms] {{
        set dst [$it getInst]
        if {{$dst eq $inst || [$dst getPlacementStatus] eq "FIRM" || [[$dst getMaster] getType] eq "BLOCK"}} {{ continue }}
        $dst setLocation $fx $fy; incr _qn_pulled
      }}
    }}
    set dit [$inst findITerm D]
    if {{$dit ne "NULL" && [$dit getNet] ne "NULL"}} {{
      foreach it [[$dit getNet] getITerms] {{
        if {{![$it isOutputSignal]}} {{ continue }}
        set src [$it getInst]
        if {{$src eq $inst || [$src getPlacementStatus] eq "FIRM" || [[$src getMaster] getType] eq "BLOCK"}} {{ continue }}
        $src setLocation $fx $fy; incr _d_pulled
      }}
    }}
  }}
}}
puts "PULLED_QN_DRIVEN_CELLS=$_qn_pulled PULLED_D_DRIVING_CELLS=$_d_pulled"

# 4. Run repair_design + repair_timing on EXACT FIRM FF & MACRO POSITIONS!
estimate_parasitics -placement
repair_design -max_wire_length {args.max_wl}
{repair_timing_cmd}

# 5. Build exact macro-free, M5-PDN-free, FIRM-cell-free, LIVE-M1-RAIL-ONLY 2D open_segs and snap ALL PLACED comb/repeater cells FIRST!
set _m1_ys [dict create]
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M1"}} {{
        set _ym [expr {{([$_pwb yMin] + [$_pwb yMax]) / 2}}]
        # Snap to nearest 270nm rail grid
        set _yg [expr {{int(round(double($_ym) / 270.0)) * 270}}]
        dict set _m1_ys $_yg 1
      }}
    }}
  }}
}}
puts "LIVE_M1_RAIL_Y_COUNT=[dict size $_m1_ys]"
set _mboxes {{}}
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] eq "BLOCK"}} {{
    set bb [$inst getBBox]
    lappend _mboxes [list [expr {{[$bb xMin] - 1080}}] [expr {{[$bb yMin] - 1080}}] [expr {{[$bb xMax] + 1080}}] [expr {{[$bb yMax] + 1080}}]]
  }} elseif {{[$inst getPlacementStatus] eq "FIRM"}} {{
    set bb [$inst getBBox]
    lappend _mboxes [list [expr {{[$bb xMin] - 216}}] [$bb yMin] [expr {{[$bb xMax] + 216}}] [$bb yMax]]
  }}
}}
set _pdn_m5x {{}}
foreach _pnn {{VDD VSS}} {{
  set _pnt [$blk findNet $_pnn]
  if {{$_pnt eq "NULL"}} {{ continue }}
  foreach _psw [$_pnt getSWires] {{
    foreach _pwb [$_psw getWires] {{
      if {{![$_pwb isVia] && [[$_pwb getTechLayer] getName] eq "M5"}} {{
        lappend _pdn_m5x [list [expr {{[$_pwb xMin] - 216}}] [expr {{[$_pwb xMax] + 216}}]]
      }}
    }}
  }}
}}
set _pdn_m5x [lsort -integer -index 0 $_pdn_m5x]
set _pdn_m5m {{}}
foreach _iv $_pdn_m5x {{
  if {{[llength $_pdn_m5m] == 0}} {{ lappend _pdn_m5m $_iv }} else {{
    set _lst [lindex $_pdn_m5m end]
    if {{[lindex $_iv 0] <= [lindex $_lst 1] + 216}} {{
      lset _pdn_m5m end [list [lindex $_lst 0] [expr {{max([lindex $_lst 1], [lindex $_iv 1])}}]]
    }} else {{ lappend _pdn_m5m $_iv }}
  }}
}}
set cbox [$blk getCoreArea]; set cx0 [$cbox xMin]; set cx1 [$cbox xMax]
set open_segs {{}}; set _seen_ry [dict create]
foreach row [$blk getRows] {{
  set ry [lindex [$row getOrigin] 1]; set rori [$row getOrient]
  if {{[dict exists $_seen_ry $ry]}} {{ continue }}
  dict set _seen_ry $ry 1
  # HARD PDN GUARD: Require BOTH bottom (ry) AND top (ry+270) M1 VDD/VSS followpins to exist on this row!
  if {{![dict exists $_m1_ys $ry] || ![dict exists $_m1_ys [expr {{$ry + 270}}]]}} {{ continue }}
  set segs [list [list [expr {{$cx0 + 4320}}] [expr {{$cx1 - 4320}}]]]
  foreach mb $_mboxes {{
    if {{$ry + 270 > [lindex $mb 1] && $ry < [lindex $mb 3]}} {{
      set new_s {{}}
      foreach sg $segs {{
        set a [lindex $sg 0]; set b [lindex $sg 1]
        set x0 [lindex $mb 0]; set x1 [lindex $mb 2]
        if {{$x1 <= $a || $x0 >= $b}} {{ lappend new_s $sg }} else {{
          if {{$x0 - $a >= 540}} {{ lappend new_s [list $a $x0] }}
          if {{$b - $x1 >= 540}} {{ lappend new_s [list $x1 $b] }}
        }}
      }}
      set segs $new_s
    }}
  }}
  foreach _iv $_pdn_m5m {{
    set new_s {{}}
    set x0 [lindex $_iv 0]; set x1 [lindex $_iv 1]
    foreach sg $segs {{
      set a [lindex $sg 0]; set b [lindex $sg 1]
      if {{$x1 <= $a || $x0 >= $b}} {{ lappend new_s $sg }} else {{
        if {{$x0 - $a >= 540}} {{ lappend new_s [list $a $x0] }}
        if {{$b - $x1 >= 540}} {{ lappend new_s [list $x1 $b] }}
      }}
    }}
    set segs $new_s
  }}
  foreach sg $segs {{
    set _sa [lindex $sg 0]; set _sb [lindex $sg 1]
    while {{$_sb - $_sa > 2700}} {{
      lappend open_segs [list $ry $rori $_sa [expr {{$_sa + 2700}}]]
      set _sa [expr {{$_sa + 2700}}]
    }}
    if {{$_sb - $_sa >= 540}} {{ lappend open_segs [list $ry $rori $_sa $_sb] }}
  }}
}}
set open_segs [lsort -integer -index 0 $open_segs]
set nseg [llength $open_segs]
set seg_cur [lmap sg $open_segs {{ lindex $sg 2 }}]

set _moved 0; set _failed 0
foreach inst [$blk getInsts] {{
  if {{[[$inst getMaster] getType] eq "BLOCK" || [$inst getPlacementStatus] eq "FIRM"}} {{ continue }}
  set loc [$inst getLocation]; set ix [lindex $loc 0]; set iy [lindex $loc 1]; set cw [[$inst getMaster] getWidth]
  set _iname [$inst getName]
  set _is_rsz_buf [regexp {{^(repeater|wire|hold|load_slew|max_cap|max_length|fanout|input|output|clone|split)[0-9_]*}} $_iname]
  # Keep non-repeater DFFHQN/QN-driven AND DFFHQN/D-driving logic gates beside their FIRM FF; preserve repair_design repeater spacing!
  if {{!$_is_rsz_buf}} {{
    set _snapped_to_ff 0
    set _ait [$inst findITerm A]
    if {{$_ait ne "NULL" && [$_ait getNet] ne "NULL"}} {{
      foreach _dit [[$_ait getNet] getITerms] {{
        if {{[[$_dit getMTerm] getName] eq "QN" && [[$_dit getInst] getPlacementStatus] eq "FIRM"}} {{
          set _floc [[$_dit getInst] getLocation]
          set ix [lindex $_floc 0]; set iy [lindex $_floc 1]; set _snapped_to_ff 1; break
        }}
      }}
    }}
    if {{!$_snapped_to_ff}} {{
      set _yit [$inst findITerm Y]
      if {{$_yit ne "NULL" && [$_yit getNet] ne "NULL"}} {{
        foreach _dit [[$_yit getNet] getITerms] {{
          if {{[[$_dit getMTerm] getName] eq "D" && [[$_dit getInst] getPlacementStatus] eq "FIRM"}} {{
            set _floc [[$_dit getInst] getLocation]
            set ix [lindex $_floc 0]; set iy [lindex $_floc 1]; break
          }}
        }}
      }}
    }}
  }}
  set best -1; set bdist 2147483647
  foreach _ywin {{4050 12000 32000}} {{
    set y_lo [expr {{$iy - $_ywin}}]; set y_hi [expr {{$iy + $_ywin}}]
    set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{
      set mid [expr {{($lo + $hi) / 2}}]
      if {{[lindex [lindex $open_segs $mid] 0] < $y_lo}} {{ set lo [expr {{$mid + 1}}] }} else {{ set hi $mid }}
    }}
    set s0 $lo
    set lo 0; set hi [expr {{$nseg - 1}}]
    while {{$lo < $hi}} {{
      set mid [expr {{($lo + $hi + 1) / 2}}]
      if {{[lindex [lindex $open_segs $mid] 0] > $y_hi}} {{ set hi [expr {{$mid - 1}}] }} else {{ set lo $mid }}
    }}
    set s1 $lo
    for {{set i $s0}} {{$i <= $s1}} {{incr i}} {{
      set sg [lindex $open_segs $i]; set curx [lindex $seg_cur $i]; set s_end [lindex $sg 3]
      if {{$curx + $cw <= $s_end}} {{
        set wantx [expr {{min($s_end - $cw, max($curx, $ix))}}]
        set d [expr {{abs([lindex $sg 0] - $iy) + abs($wantx - $ix)}}]
        if {{$d < $bdist}} {{ set bdist $d; set best $i }}
      }}
    }}
    if {{$best >= 0}} {{ break }}
  }}
  if {{$best < 0}} {{
    for {{set i 0}} {{$i < $nseg}} {{incr i}} {{
      set sg [lindex $open_segs $i]; set curx [lindex $seg_cur $i]; set s_end [lindex $sg 3]
      if {{$curx + $cw <= $s_end}} {{
        set wantx [expr {{min($s_end - $cw, max($curx, $ix))}}]
        set d [expr {{abs([lindex $sg 0] - $iy) + abs($wantx - $ix)}}]
        if {{$d < $bdist}} {{ set bdist $d; set best $i }}
      }}
    }}
  }}
  if {{$best >= 0}} {{
    set sg [lindex $open_segs $best]; set curx [lindex $seg_cur $best]; set s_end [lindex $sg 3]
    set wantx [expr {{min($s_end - $cw, max($curx, $ix))}}]
    set rx [expr {{$cx0 + ((int(($wantx - $cx0 + 53) / 54)) * 54)}}]
    if {{$rx + $cw > $s_end}} {{ set rx [expr {{$cx0 + ((int(($curx - $cx0 + 53) / 54)) * 54)}}] }}
    $inst setOrient [lindex $sg 1]; $inst setLocation $rx [lindex $sg 0]; $inst setPlacementStatus PLACED
    if {{$rx + $cw + 540 > $curx}} {{ lset seg_cur $best [expr {{$rx + $cw + 540}}] }}
    incr _moved
  }} else {{
    incr _failed
  }}
}}
puts "SNAPPED_POSTSNAP_COMB=$_moved FAILED=$_failed open_segs=$nseg"

# 6. NOW insert lean non-clock antenna diodes on genuinely long >=220um POST-SNAP nets (skipping clk/gclk!) & snap into open_segs!
set _dm [$db findMaster ANT_DIODE_2F_CUST]
set _pre_di 0; set _di_snapped 0
if {{$_dm ne "NULL"}} {{
  foreach _net [$blk getNets] {{
    if {{[$_net isSpecial]}} {{ continue }}
    if {{[regexp {{(clk|gclk)}} [$_net getName]]}} {{ continue }}
    set _xmin 2147483647; set _ymin 2147483647; set _xmax -2147483647; set _ymax -2147483647
    set _in_its {{}}
    foreach _it [$_net getITerms] {{
      set _bb [$_it getBBox]
      if {{[$_bb xMin] < $_xmin}} {{ set _xmin [$_bb xMin] }}; if {{[$_bb yMin] < $_ymin}} {{ set _ymin [$_bb yMin] }}
      if {{[$_bb xMax] > $_xmax}} {{ set _xmax [$_bb xMax] }}; if {{[$_bb yMax] > $_ymax}} {{ set _ymax [$_bb yMax] }}
      if {{[[$_it getMTerm] getIoType] eq "INPUT" && [[[$_it getInst] getMaster] getName] ne "ANT_DIODE_2F_CUST"}} {{
        lappend _in_its $_it
      }}
    }}
    if {{[llength $_in_its] == 0 || $_xmax < $_xmin}} {{ continue }}
    if {{($_xmax - $_xmin) + ($_ymax - $_ymin) >= 220000}} {{
      set _it [lindex $_in_its 0]
      set _ibb [$_it getBBox]
      set ix [expr {{([$_ibb xMin] + [$_ibb xMax]) / 2}}]
      set iy [expr {{([$_ibb yMin] + [$_ibb yMax]) / 2}}]
      set _di [odb::dbInst_create $blk $_dm "u_ant_pre_${{_pre_di}}"]
      [$_di findITerm A] connect $_net
      set cw [[$_di getMaster] getWidth]
      set best -1; set bdist 2147483647
      foreach _ywin {{4050 12000 32000}} {{
        set y_lo [expr {{$iy - $_ywin}}]; set y_hi [expr {{$iy + $_ywin}}]
        set lo 0; set hi [expr {{$nseg - 1}}]
        while {{$lo < $hi}} {{
          set mid [expr {{($lo + $hi) / 2}}]
          if {{[lindex [lindex $open_segs $mid] 0] < $y_lo}} {{ set lo [expr {{$mid + 1}}] }} else {{ set hi $mid }}
        }}
        set s0 $lo
        set lo 0; set hi [expr {{$nseg - 1}}]
        while {{$lo < $hi}} {{
          set mid [expr {{($lo + $hi + 1) / 2}}]
          if {{[lindex [lindex $open_segs $mid] 0] > $y_hi}} {{ set hi [expr {{$mid - 1}}] }} else {{ set lo $mid }}
        }}
        set s1 $lo
        for {{set i $s0}} {{$i <= $s1}} {{incr i}} {{
          set sg [lindex $open_segs $i]; set curx [lindex $seg_cur $i]; set s_end [lindex $sg 3]
          if {{$curx + $cw <= $s_end}} {{
            set wantx [expr {{min($s_end - $cw, max($curx, $ix))}}]
            set d [expr {{abs([lindex $sg 0] - $iy) + abs($wantx - $ix)}}]
            if {{$d < $bdist}} {{ set bdist $d; set best $i }}
          }}
        }}
        if {{$best >= 0}} {{ break }}
      }}
      if {{$best >= 0}} {{
        set sg [lindex $open_segs $best]; set curx [lindex $seg_cur $best]; set s_end [lindex $sg 3]
        set wantx [expr {{min($s_end - $cw, max($curx, $ix))}}]
        set rx [expr {{$cx0 + ((int(($wantx - $cx0 + 53) / 54)) * 54)}}]
        if {{$rx + $cw > $s_end}} {{ set rx [expr {{$cx0 + ((int(($curx - $cx0 + 53) / 54)) * 54)}}] }}
        $_di setOrient [lindex $sg 1]; $_di setLocation $rx [lindex $sg 0]; $_di setPlacementStatus PLACED
        if {{$rx + $cw + 540 > $curx}} {{ lset seg_cur $best [expr {{$rx + $cw + 540}}] }}
        incr _di_snapped
      }} else {{
        odb::dbInst_destroy $_di
      }}
      incr _pre_di
    }}
  }}
}}
puts "INSERTED_POSTSNAP_ANT_DIODES=$_pre_di SNAPPED=$_di_snapped"

# 7. Mark all clk/gclk nets CLOCK and write guide-free DEF for fresh-process GRT+DRT (100% immune to DRT-0218 & DRT-0155!)
foreach net [$blk getNets] {{
  if {{[regexp {{(clk|gclk)}} [$net getName]]}} {{ $net setSigType CLOCK }}
}}
write_def {d}/postsnap_pre_route.def
exit
''')

    tcl_p1 = d / f"run_postsnap_p1_{top}.tcl"
    tcl_p1.write_text("\n".join(tcl_lines))
    log_p1 = d / f"postsnap_p1_{top}.log"
    print(f"[P1-OPT] {or_bin} {tcl_p1} -> {log_p1}", flush=True)
    with open(log_p1, "w") as lf:
        p1 = subprocess.run([or_bin, "-no_init", "-exit", str(tcl_p1)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    txt1 = log_p1.read_text()
    for ln in txt1.splitlines():
        if any(k in ln for k in ["STRIPPED_", "LOCKED_FIRM", "PULLED_QN", "LIVE_M1_RAIL", "RSZ-003", "INSERTED_POSTSNAP", "SNAPPED_POSTSNAP", "Error"]):
            print(ln, flush=True)
    assert p1.returncode == 0, f"Post-snap P1 failed rc={p1.returncode}"

    # Process 2: Fresh OpenROAD loads guide-free postsnap_pre_route.def -> GRT + DRT + RCX + STA!
    lefs_orig = [ln.strip() for ln in tcl_orig.splitlines() if ln.strip().startswith("read_lef ")]
    tcl2_lines = [f"set_thread_count {args.threads}"] + lefs_orig
    for lb in asap_070 + [ant_lib] + extra_libs:
        tcl2_lines.append(f"read_liberty {lb}")
    tcl2_lines.append(f"read_def {d}/postsnap_pre_route.def")
    tcl2_lines.append(f'''
set _blk [ord::get_db_block]
foreach _n [$_blk getNets] {{ if {{[regexp {{(clk|gclk)}} [$_n getName]]}} {{ $_n setSigType CLOCK }} }}
set_routing_layers -signal M2-M7 -clock M6-M7
set_global_routing_layer_adjustment M2-M3 0.40
set_global_routing_layer_adjustment M4-M5 0.15
set_global_routing_layer_adjustment M6-M7 0.00
global_route -guide_file {d}/postsnap_route.guide -congestion_iterations 40 -allow_congestion -verbose
detailed_route -guide {d}/postsnap_route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 45 -output_drc {d}/{top}.drc -verbose 1
check_antennas -report_file {d}/{top}_postsnap_ant.rpt

source {setrc}
extract_parasitics -ext_model_file {rcx_rules}
write_spef {d}/{top}.spef
write_db {d}/{top}.odb
write_def {d}/{top}.def
write_verilog {d}/{top}_routed.v
write_abstract_lef {d}/{top}.lef

read_spef {d}/{top}.spef
create_clock -name clk -period {args.period_070_ps} [get_ports clk]
set_propagated_clock [all_clocks]
set_false_path -from [get_ports rst_n]
puts "=== POSTSNAP_RD WORST 15 SETUP PATHS (REAL LIB) ==="
report_checks -path_delay max -group_count 15 -format summary
puts "=== POSTSNAP_RD WORST 10 HOLD PATHS ==="
report_checks -path_delay min -group_count 10 -format summary
exit
''')
    tcl_p2 = d / f"run_postsnap_p2_{top}.tcl"
    tcl_p2.write_text("\n".join(tcl2_lines))
    log_p = d / f"postsnap_rd_{top}.log"
    print(f"[P2-ROUTE] {or_bin} {tcl_p2} ({args.threads}T) -> {log_p}", flush=True)
    with open(log_p, "w") as lf:
        p = subprocess.run([or_bin, "-no_init", "-exit", str(tcl_p2)], stdout=lf, stderr=subprocess.STDOUT, env=or_env)
    txt = log_p.read_text()
    for ln in txt.splitlines():
        if any(k in ln for k in ["Number of violations", "Pin violations", "Net violations", "POSTSNAP_RD", "Startpoint", "Error"]):
            print(ln, flush=True)
    drc_sz = (d / f"{top}.drc").stat().st_size if (d / f"{top}.drc").exists() else -1
    print(f"[ROUTE DONE] rc={p.returncode} DRC_BYTES={drc_sz}", flush=True)
    assert p.returncode == 0 and drc_sz == 0, f"Post-snap route failed rc={p.returncode} drc={drc_sz}"

    # 10. Dual-corner MIXED_LVT_SLVT swap using REAL Rev-3 macro lib!
    pre_dir = d / "slvt_pre_vt_swap"
    pre_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".def", ".odb", ".spef", "_routed.v", ".lef"):
        fp = d / f"{top}{ext}"
        if fp.exists():
            shutil.copy2(fp, pre_dir / fp.name)
    vt_cmd = [
        "python3", "-u", str(fc_dir / "swap_vt_inplace.py"),
        "--top", top,
        "--in-def", str(pre_dir / f"{top}.def"),
        "--in-spef", str(pre_dir / f"{top}.spef"),
        "--in-lef", str(pre_dir / f"{top}.lef"),
        "--out-dir", str(d),
        "--period-070-ps", str(args.period_070_ps),
        "--period-050-ps", str(args.period_050_ps),
        "--margin-070-ps", "60.0",
        "--guard-070-ps", "30.0",
        "--guard-050-ps", "730.0",
        "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_lane_icg|u_icg_|bclamp|bist|bootclamp",
    ]
    for lp in extra_lefs:
        vt_cmd += ["--extra-lef", lp]
    for lb in extra_libs:
        vt_cmd += ["--extra-lib-070", lb, "--extra-lib-050", lb, "--extra-lib-ff", lb]
    print("[VT-SWAP] Running dual-corner MIXED_LVT_SLVT...", flush=True)
    pv = subprocess.run(vt_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=py_env)
    (d / "vt_swap_lane.log").write_text(pv.stdout)
    print(pv.stdout[-1200:], flush=True)
    assert pv.returncode == 0

    # 11. Dump 3D-KCL for 0.70V & 0.50V!
    all_libs = sorted(set(asap_070 + [ant_lib] + extra_libs))
    for tag, vdd, per in [("070v", 0.70, args.period_070_ps), ("050v", 0.50, args.period_050_ps)]:
        subprocess.run([
            "python3", str(fc_dir / "pdnsim_3d_kcl.py"),
            "--openroad", or_bin,
            "--odb", str(d / f"{top}.odb"),
            "--spef", str(d / f"{top}.spef"),
            "--libs", *all_libs,
            "--vsrc-vdd", str(d / f"vsrc_vdd_{tag[:3]}.csv"),
            "--vsrc-vss", str(d / f"vsrc_vss_{tag[:3]}.csv"),
            "--vdd", str(vdd),
            "--period-ps", str(per),
            "--dump-only", str(d / f"kcl_postsnap_{tag}"),
        ], check=True, env=py_env)
    sha = hashlib.sha256((d / f"{top}_routed.v").read_bytes()).hexdigest()[:8]
    print(f"[ALL DONE] {top} SHA256={sha} DRC_BYTES=0", flush=True)


if __name__ == "__main__":
    main()
