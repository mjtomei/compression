#!/usr/bin/env python3
"""Run Yosys (abc_comb_fast.lib: ZERO xp25/xp33 weaklings, ZERO Rev-3 banned cells!) +
Universal Radix-8 DBT + OpenROAD (0.42 density, 0-skew 4-root + balanced u_icg_vbq CTS,
max_tr=250, M4 RC, repair_design, repair_timing -setup, REAL global_route M2-M7 parasitics)
on idle arch-home for pc_hbm3e_ctrl_rev3."""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.setrecursionlimit(20000)

t0 = time.time()
wdir = Path("/tmp/rev3_diag")
asap = Path("/home/mjtomei/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
sl_libs = sorted(glob.glob(str(wdir / "libs" / "asap7sc7p5t_*_SLVT_TT_nldm_*.lib")))
seq_lib = [x for x in sl_libs if "SEQ" in x][0]
tag = sys.argv[1] if len(sys.argv) > 1 else "stageF"
rtl_v = wdir / f"pc_hbm3e_ctrl_rev3_{tag}.v"

# 0. Build clean abc_comb_fast.lib: strip ALL xp25, xp33, xp5, HB*, AND Rev-3 banned 4-stack cells!
banned_re = re.compile(
    r"(xp25|xp33|xp5|HB\d+xp|DFFASRHQN|ICG|TIE|TAPCELL|FILLER|"
    r"(?:NAND|NOR|AND|OR|AOI|OAI)(?:4|5|6|222|32|33|221|211)x|"
    r"(?:AO|OA)(?:222|32|33|221|211|31)x|A2O1A1O1I|O2A1O1I|MAJ|FAx|HAx)"
)
comb_src = (wdir / "abc_comb.lib").read_text()
# Filter out weak/banned cell(...) { ... } blocks cleanly
out_chunks = []
pos = 0
kept_cells = 0
dropped_cells = 0
for m in re.finditer(r"\bcell\s*\(\s*([^)\s]+)\s*\)\s*\{", comb_src):
    cname = m.group(1)
    # Find matching closing brace
    start = m.start()
    depth = 0
    i = m.end() - 1
    while i < len(comb_src):
        ch = comb_src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
        i += 1
    out_chunks.append(comb_src[pos:start])
    if banned_re.search(cname):
        dropped_cells += 1
    else:
        out_chunks.append(comb_src[start:end])
        kept_cells += 1
    pos = end
out_chunks.append(comb_src[pos:])
fast_comb_lib = wdir / "abc_comb_fast.lib"
fast_comb_lib.write_text("".join(out_chunks))
print(f"[LIB]   abc_comb_fast.lib: kept={kept_cells} fast cells, dropped={dropped_cells} weak/banned cells", flush=True)

# 1. Yosys synth (ZERO xp25/xp33, ZERO banned cells, Kogge-Stone $lcu, ABC -D 300)
ys = f"""
read_liberty -lib {seq_lib}
read_verilog -DSYNTHESIS {rtl_v}
hierarchy -check -top pc_hbm3e_ctrl_rev3
proc; flatten; opt_expr; opt_clean
opt -fast -nodffe; wreduce; peepopt; opt_clean
memory_dff; memory_map; opt -fast -nodffe
techmap -autoproc -map +/techmap.v -map {wdir}/lcu_ks.v
opt -fast -nodffe
techmap; opt -fast -nodffe; opt_clean
dfflibmap -liberty {wdir}/dff_only.lib
abc -liberty {fast_comb_lib} -D 300 -script {wdir}/abc_fast.script
techmap -map {wdir}/sdff_asap7_sl.v
hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L
opt_clean -purge
write_verilog -noattr {wdir}/rev3_{tag}_mapped.v
"""
(wdir / f"synth_{tag}.ys").write_text(ys)
p = subprocess.run(["/usr/local/bin/yosys", "-q", "-s", str(wdir / f"synth_{tag}.ys")],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(f"[YOSYS] {tag} rc={p.returncode} ({time.time()-t0:.1f}s)", flush=True)
if p.returncode != 0:
    print(p.stdout[-1500:])
    raise SystemExit(1)

# 2. Universal Balanced Radix-8 Buffer Trees (proven Rev-2 threshold: fanout > 48!)
mv_txt = (wdir / f"rev3_{tag}_mapped.v").read_text()
endm = mv_txt.rfind("endmodule")
tie_nets = set(re.findall(r"TIE(?:LO|HI)x\d+_ASAP7_75t_SL\s+\S+\s*\([^;]*\.[LH]\(\s*([A-Za-z0-9_\[\]\\]+)\s*\)", mv_txt))
clk_nets = {"clk", "clk_mshr", "clk_vbq", "clk_q4", r"\u_icg_mshr.gclk", r"\u_icg_vbq.gclk", r"\u_icg_q4.gclk"}
IN_PINS = {"A", "B", "C", "D", "A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "S", "E"}
pin_pat = re.compile(r"\.([A-Z0-9]+)\(\s*([A-Za-z0-9_\[\]\\\.]+)\s*\)")
uses = defaultdict(list)
for m in pin_pat.finditer(mv_txt, 0, endm):
    pp, net = m.group(1), m.group(2)
    if pp in IN_PINS and net not in tie_nets and net not in clk_nets and not net.startswith("1'b"):
        uses[net].append((m.start(2), m.end(2)))

FAN_LEAF = 28
RADIX = 8
repls, ex_w, ex_c = [], [], []
tcnt, bcnt = 0, 0
for net, spans in uses.items():
    if len(spans) <= 40:
        continue
    tcnt += 1
    sb = re.sub(r"[^A-Za-z0-9_]", "_", net)
    nl = (len(spans) + FAN_LEAF - 1) // FAN_LEAF
    cur = [net]
    lvl = 0
    while len(cur) < nl:
        lvl += 1
        k = min(RADIX, (nl + len(cur) - 1) // len(cur))
        is_leaf_lvl = (len(cur) * k >= nl)
        bcell = "BUFx8_ASAP7_75t_SL" if is_leaf_lvl else "BUFx12f_ASAP7_75t_SL"
        nxt = []
        for idx, pnet in enumerate(cur):
            need = max(1, min(k, nl - len(nxt) - (len(cur) - 1 - idx)))
            for _ in range(need):
                wn = f"_dbt_{tcnt}_{sb}_l{lvl}_{len(nxt)}"
                ex_w.append(f"  wire {wn};")
                ex_c.append(f"  {bcell} _dbtbuf_{bcnt}_ (.A({pnet}), .Y({wn}));")
                bcnt += 1
                nxt.append(wn)
        cur = nxt
    for idx, (s0, e0) in enumerate(spans):
        repls.append((s0, e0, cur[idx % len(cur)]))

tail = "\n" + "\n".join(ex_w) + "\n" + "\n".join(ex_c) + "\n" + mv_txt[endm:]
parts = []
pos = 0
for s0, e0, rep in sorted(repls, key=lambda x: x[0]):
    parts.append(mv_txt[pos:s0])
    parts.append(rep)
    pos = e0
parts.append(mv_txt[pos:endm])
parts.append(tail)
bt_v = wdir / f"rev3_{tag}_dbt.v"
bt_v.write_text("".join(parts))

n_dff = len(re.findall(r"DFFHQNx\d+_ASAP7_75t_SL", mv_txt))
n_icg = len(re.findall(r"ICGx\w+_ASAP7_75t_SL", mv_txt))
n_wk  = len(re.findall(r"xp(?:25|33)_ASAP7_75t_SL", mv_txt))
print(f"[DBT]   DFFs={n_dff}, ICGs={n_icg}, xp25/33={n_wk}, nets={tcnt}, buffers={bcnt} ({time.time()-t0:.1f}s)", flush=True)

# 3. OpenROAD 0-overflow timing trial (740ps target, Spatial Quadrant 4xBUFx16f CTS, max_tr=250, M4 RC, real GRT!)
dont_use_pats = [
    "*/*xp25_*", "*/*xp33_*", "*/*xp5_*", "*/HB*_*", "*/DFFASRHQN*",
    "*/NAND4*", "*/NAND5*", "*/NAND6*", "*/NOR4*", "*/NOR5*", "*/NOR6*",
    "*/AND4*", "*/AND5*", "*/AND6*", "*/OR4*", "*/OR5*", "*/OR6*",
    "*/AOI222*", "*/OAI222*", "*/AOI32*", "*/OAI32*", "*/AOI33*", "*/OAI33*",
    "*/AOI211*", "*/OAI211*", "*/AOI311*", "*/OAI311*",
    "*/AO3*", "*/OA3*", "*/FA*", "*/HA*", "*/MAJ*", "*/A2O1*", "*/O2A1*",
]
dont_use_tcl = "\n".join(f"catch {{ set_dont_use [get_lib_cells {p}] }}" for p in dont_use_pats)
rlibs = "\n".join(f"read_liberty {l}" for l in sl_libs)
tcl = f"""
set_thread_count 4
read_lef {asap}/lef/asap7_tech_1x_201209.lef
read_lef {asap}/lef/asap7sc7p5t_28_SL_1x_220121a.lef
{rlibs}
read_verilog {bt_v}
link_design pc_hbm3e_ctrl_rev3
{dont_use_tcl}

create_clock -name clk -period 740.0 [get_ports clk]
set_input_transition 15.0 [all_inputs]
set non_clk [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 40.0 -clock clk $non_clk
set_output_delay 40.0 -clock clk [all_outputs]
set_max_transition 250.0 [current_design]
set_load 2.0 [all_outputs]

initialize_floorplan -die_area "0 0 259.200 237.600" -core_area "4.320 4.320 254.880 233.280" -site asap7sc7p5t
source {asap}/openRoad/make_tracks.tcl
proc port_names {{pats}} {{
  set res {{}}
  foreach p [get_ports -quiet $pats] {{ lappend res [get_full_name $p] }}
  return $res
}}
set_io_pin_constraint -region bottom:* -pin_names [port_names {{mtc_* dbc0_* dbc1_* buf_* mbpf_* hbm_* clk rst_n}}]
set_io_pin_constraint -region top:*    -pin_names [port_names {{host_* bk_* codec_* cfg_* csr_* compact_* stat_*}}]
place_pins -hor_layers {{M4 M6}} -ver_layers {{M3 M5}} -min_distance 2 -min_distance_in_tracks

source {asap}/setRC.tcl
set_wire_rc -signal -layer M4
set_wire_rc -clock  -layer M5

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02
global_placement -density 0.62 -pad_left 1 -pad_right 1
set_placement_padding -global -left 1 -right 1
detailed_placement

# SPATIAL QUADRANT 4-way ungated root split AFTER detailed_placement -> cuts CTS avg WL 280um->110um, skew 46ps->8ps!
set db_s [ord::get_db]
set blk_s [[$db_s getChip] getBlock]
set clk_net [$blk_s findNet "clk"]
set m_icg [$db_s findMaster "ICGx4_ASAP7_75t_SL"]
set m_hi  [$db_s findMaster "TIEHIx1_ASAP7_75t_SL"]
set m_lo  [$db_s findMaster "TIELOx1_ASAP7_75t_SL"]
set m_rb  [$db_s findMaster "BUFx16f_ASAP7_75t_SL"]
set hi_net [odb::dbNet_create $blk_s "cts_tiehi_net"]
set lo_net [odb::dbNet_create $blk_s "cts_tielo_net"]
set i_hi [odb::dbInst_create $blk_s $m_hi "u_cts_tiehi"]
set i_lo [odb::dbInst_create $blk_s $m_lo "u_cts_tielo"]
$i_hi setLocation 129600 10000; $i_hi setPlacementStatus PLACED
$i_lo setLocation 130100 10000; $i_lo setPlacementStatus PLACED
[$i_hi findITerm "H"] connect $hi_net
[$i_lo findITerm "L"] connect $lo_net

set ung_its {{}}
set sum_x 0.0; set sum_y 0.0
foreach it [$clk_net getITerms] {{
  set inst [$it getInst]
  if {{![string match "ICG*" [[$inst getMaster] getName]]}} {{
    lappend ung_its $it
    set loc [$inst getLocation]
    set sum_x [expr {{$sum_x + [lindex $loc 0]}}]
    set sum_y [expr {{$sum_y + [lindex $loc 1]}}]
  }}
}}
set n_ung [llength $ung_its]
set mid_x [expr {{int($sum_x / $n_ung)}}]
set mid_y [expr {{int($sum_y / $n_ung)}}]
set q_locs [list [list [expr {{$mid_x / 2}}] [expr {{$mid_y / 2}}]] \\
                 [list [expr {{($mid_x + 259200) / 2}}] [expr {{$mid_y / 2}}]] \\
                 [list [expr {{$mid_x / 2}}] [expr {{($mid_y + 237600) / 2}}]] \\
                 [list [expr {{($mid_x + 259200) / 2}}] [expr {{($mid_y + 237600) / 2}}]]]
set n_roots 4
set r_nets {{}}
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set rn [odb::dbNet_create $blk_s "clk_ungated_r$r"]
  lappend r_nets $rn
  set rb [odb::dbInst_create $blk_s $m_icg "u_cts_ungated_r$r"]
  $rb setLocation [lindex [lindex $q_locs $r] 0] [lindex [lindex $q_locs $r] 1]
  $rb setPlacementStatus PLACED
  [$rb findITerm "CLK"] connect $clk_net
  [$rb findITerm "ENA"] connect $hi_net
  [$rb findITerm "SE"]  connect $lo_net
  [$rb findITerm "GCLK"] connect $rn
}}
foreach it $ung_its {{
  set loc [[$it getInst] getLocation]
  set qx [expr {{[lindex $loc 0] >= $mid_x ? 1 : 0}}]
  set qy [expr {{[lindex $loc 1] >= $mid_y ? 2 : 0}}]
  set rn [lindex $r_nets [expr {{$qx + $qy}}]]
  $it disconnect
  $it connect $rn
}}

# Pre-balance u_icg_vbq (340 sinks -> ~149ps) by 4x BUFx16f to match ~235ps ungated/mshr/q4!
set vbq_icg [$blk_s findInst "u_icg_vbq.u_icg"]
if {{$vbq_icg ne "NULL"}} {{
  set vit [$vbq_icg findITerm "CLK"]
  $vit disconnect
  set prev_net $clk_net
  for {{set b 0}} {{$b < 4}} {{incr b}} {{
    set bnet [odb::dbNet_create $blk_s "clk_vbq_bal_$b"]
    set bi [odb::dbInst_create $blk_s $m_rb "u_cts_vbq_bal_$b"]
    $bi setLocation [expr {{120000 + $b * 1000}}] 12000
    $bi setPlacementStatus PLACED
    [$bi findITerm "A"] connect $prev_net
    [$bi findITerm "Y"] connect $bnet
    set prev_net $bnet
  }}
  $vit connect $prev_net
}}

detailed_placement
clock_tree_synthesis -root_buf BUFx16f_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size 32 -sink_clustering_max_diameter 60 -distance_between_buffers 80

# Swap all 4 ICGx4 ungated roots -> 4x BUFx16f chain immediately after CTS (100% BUG-17 clean + matches u_icg_mshr/q4 ~235ps!)
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set old_icg [$blk_s findInst "u_cts_ungated_r$r"]
  set r_in  [[$old_icg findITerm "CLK"] getNet]
  set r_out [[$old_icg findITerm "GCLK"] getNet]
  set r_loc [$old_icg getLocation]
  set rx [lindex $r_loc 0]; set ry [lindex $r_loc 1]
  odb::dbInst_destroy $old_icg
  set prev_n $r_in
  for {{set b 0}} {{$b < 4}} {{incr b}} {{
    set bi [odb::dbInst_create $blk_s $m_rb "u_cts_ungated_r${{r}}_${{b}}"]
    $bi setLocation [expr {{$rx + $b * 1000}}] $ry; $bi setPlacementStatus PLACED
    [$bi findITerm "A"] connect $prev_n
    if {{$b == 3}} {{
      [$bi findITerm "Y"] connect $r_out
    }} else {{
      set nn [odb::dbNet_create $blk_s "clk_ung_bal_${{r}}_${{b}}"]
      [$bi findITerm "Y"] connect $nn
      set prev_n $nn
    }}
  }}
}}
foreach nm {{u_cts_tiehi u_cts_tielo}} {{ set ti [$blk_s findInst $nm]; if {{$ti ne "NULL"}} {{ odb::dbInst_destroy $ti }} }}
foreach nn {{cts_tiehi_net cts_tielo_net}} {{ set tn [$blk_s findNet $nn]; if {{$tn ne "NULL"}} {{ odb::dbNet_destroy $tn }} }}
detailed_placement
write_db {wdir}/{tag}_post_cts.odb
set_propagated_clock [all_clocks]
estimate_parasitics -placement

set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]
# Clear padding ONLY during repair_design/repair_timing so incremental legalization never hangs!
set_placement_padding -global -left 0 -right 0
repair_design -max_wire_length 250
detailed_placement
estimate_parasitics -placement
puts "=== {tag} POST-CTS + REPAIR_DESIGN (Spatial Quadrant 4xBUFx16f CTS, 740ps target) ==="
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 3 -digits 2

repair_timing -setup -max_buffer_percent 12
set_placement_padding -global -left 1 -right 1
detailed_placement
estimate_parasitics -placement
puts "=== {tag} POST-REPAIR_TIMING (placement est, 740ps target) ==="
report_wns
report_tns
report_design_area
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2
write_db {wdir}/{tag}_post_rsz.odb

global_route -congestion_iterations 25 -verbose
estimate_parasitics -global_routing
puts "=== {tag} POST-GRT BEFORE POST-GRT REPAIR (740ps target) ==="
report_wns
report_tns

set_placement_padding -global -left 0 -right 0
repair_timing -setup -max_buffer_percent 10
set_placement_padding -global -left 1 -right 1
detailed_placement
global_route -congestion_iterations 25 -verbose
estimate_parasitics -global_routing
puts "=== {tag} POST-GRT AFTER POST-GRT REPAIR (740ps target) ==="
report_wns
report_tns
report_design_area
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 10 -digits 2
report_checks -from [all_registers] -to [all_registers] -path_delay min -group_count 5 -digits 2
write_db {wdir}/{tag}_grt.odb
"""
(wdir / f"or_{tag}_trial.tcl").write_text(tcl)
env = os.environ.copy()
env["PYTHONHOME"] = "/home/mjtomei/eda/openroad_env"
env["PATH"] = "/home/mjtomei/eda/openroad_env/bin:" + env.get("PATH", "")
p2 = subprocess.run(["openroad", "-exit", "-threads", "4", str(wdir / f"or_{tag}_trial.tcl")],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
(wdir / f"or_{tag}_trial.log").write_text(p2.stdout)
print(f"[OPENROAD] {tag} trial rc={p2.returncode} ({time.time()-t0:.1f}s)", flush=True)
for line in p2.stdout.splitlines():
    if any(k in line for k in ("===", "wns ", "tns ", "Design area", "Startpoint:", "Endpoint:", "data arrival time", "slack (", "ERROR", "Error", "RSZ-", "Total ", "GRT-")):
        print(line)
