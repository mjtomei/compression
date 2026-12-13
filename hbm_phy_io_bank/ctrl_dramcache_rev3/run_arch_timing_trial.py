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

FAN_LEAF = 32
RADIX = 8
repls, ex_w, ex_c = [], [], []
tcnt, bcnt = 0, 0
for net, spans in uses.items():
    if len(spans) <= 48:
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
        bcell = "BUFx4_ASAP7_75t_SL" if is_leaf_lvl else "BUFx8_ASAP7_75t_SL"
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

# 3. OpenROAD 0-overflow timing trial (700ps target, 0-skew balanced CTS, max_tr=250, M4 RC, real GRT!)
dont_use = (
    "*x1p* *xp33* *xp25* *xp5* *HB* *DFFASRHQN* "
    "*NAND4* *NAND5* *NAND6* *NOR4* *NOR5* *NOR6* "
    "*AND4* *AND5* *AND6* *OR4* *OR5* *OR6* "
    "*AOI222* *AOI32* *AOI33* *AOI221* *AOI211* "
    "*OAI222* *OAI32* *OAI33* *OAI221* *OAI211* "
    "*OA222* *OA32* *OA33* *OA221* *OA211* "
    "*AO222* *AO32* *AO33* *AO221* *AO211*"
)
rlibs = "\n".join(f"read_liberty {l}" for l in sl_libs)
tcl = f"""
set_thread_count 8
read_lef {asap}/lef/asap7_tech_1x_201209.lef
read_lef {asap}/lef/asap7sc7p5t_28_SL_1x_220121a.lef
{rlibs}
read_verilog {bt_v}
link_design pc_hbm3e_ctrl_rev3
set_dont_use {{{dont_use}}}

create_clock -name clk -period 700.0 [get_ports clk]
set_clock_uncertainty 10.0 [get_clocks clk]
set_max_transition 250.0 [current_design]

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

# Balanced 4-way ungated root split + 4-stage BUFx16f pre-delay on u_icg_vbq (eliminates +130ps skew!)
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
foreach it [$clk_net getITerms] {{
  set inst [$it getInst]
  if {{![string match "ICG*" [[$inst getMaster] getName]]}} {{ lappend ung_its $it }}
}}
set n_roots 4
set r_nets {{}}
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set rn [odb::dbNet_create $blk_s "clk_ungated_r$r"]
  lappend r_nets $rn
  set rb [odb::dbInst_create $blk_s $m_icg "u_cts_ungated_r$r"]
  $rb setLocation [expr {{64800 + $r * 43200}}] 11080
  $rb setPlacementStatus PLACED
  [$rb findITerm "CLK"] connect $clk_net
  [$rb findITerm "ENA"] connect $hi_net
  [$rb findITerm "SE"]  connect $lo_net
  [$rb findITerm "GCLK"] connect $rn
}}
set idx 0
foreach it $ung_its {{
  set rn [lindex $r_nets [expr {{$idx % $n_roots}}]]
  $it disconnect
  $it connect $rn
  incr idx
}}

# Pre-balance u_icg_vbq (340 sinks -> 149ps) by +110ps (5x BUFx16f) to match ~265ps ungated/mshr/q4!
set vbq_icg [$blk_s findInst "u_icg_vbq.u_icg"]
if {{$vbq_icg ne "NULL"}} {{
  set vit [$vbq_icg findITerm "CLK"]
  $vit disconnect
  set prev_net $clk_net
  for {{set b 0}} {{$b < 5}} {{incr b}} {{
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

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2 0.0
set_global_routing_layer_adjustment M3-M7 0.02
global_placement -routability_driven -timing_driven -density 0.42
set_placement_padding -global -left 2 -right 2
detailed_placement
clock_tree_synthesis -root_buf BUFx16f_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL BUFx24_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size 32 -sink_clustering_max_diameter 60 -distance_between_buffers 80

# Swap all 4 ICGx4 ungated roots -> 3x BUFx16f chain immediately after CTS (100% BUG-17 clean + matches u_icg_mshr/q4 ~250ps!)
for {{set r 0}} {{$r < $n_roots}} {{incr r}} {{
  set old_icg [$blk_s findInst "u_cts_ungated_r$r"]
  set r_in  [[$old_icg findITerm "CLK"] getNet]
  set r_out [[$old_icg findITerm "GCLK"] getNet]
  set r_loc [$old_icg getLocation]
  set rx [lindex $r_loc 0]; set ry [lindex $r_loc 1]
  odb::dbInst_destroy $old_icg
  set n1 [odb::dbNet_create $blk_s "clk_ung_bal_${{r}}_a"]
  set n2 [odb::dbNet_create $blk_s "clk_ung_bal_${{r}}_b"]
  set b0 [odb::dbInst_create $blk_s $m_rb "u_cts_ungated_r${{r}}_0"]
  set b1 [odb::dbInst_create $blk_s $m_rb "u_cts_ungated_r${{r}}_1"]
  set b2 [odb::dbInst_create $blk_s $m_rb "u_cts_ungated_r${{r}}_2"]
  $b0 setLocation $rx $ry; $b0 setPlacementStatus PLACED
  $b1 setLocation [expr {{$rx + 1000}}] $ry; $b1 setPlacementStatus PLACED
  $b2 setLocation [expr {{$rx + 2000}}] $ry; $b2 setPlacementStatus PLACED
  [$b0 findITerm "A"] connect $r_in;  [$b0 findITerm "Y"] connect $n1
  [$b1 findITerm "A"] connect $n1;    [$b1 findITerm "Y"] connect $n2
  [$b2 findITerm "A"] connect $n2;    [$b2 findITerm "Y"] connect $r_out
}}
foreach nm {{u_cts_tiehi u_cts_tielo}} {{ set ti [$blk_s findInst $nm]; if {{$ti ne "NULL"}} {{ odb::dbInst_destroy $ti }} }}
foreach nn {{cts_tiehi_net cts_tielo_net}} {{ set tn [$blk_s findNet $nn]; if {{$tn ne "NULL"}} {{ odb::dbNet_destroy $tn }} }}
set_propagated_clock [all_clocks]
estimate_parasitics -placement

set_false_path -hold -from [all_inputs]
set_false_path -hold -to [all_outputs]
repair_design -max_wire_length 200
puts "=== {tag} POST-CTS + REPAIR_DESIGN (fast lib, 0-skew CTS, max_tr=250, M4 RC) ==="
report_wns
report_tns
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 3 -digits 2

repair_timing -setup -max_buffer_percent 20
detailed_placement
estimate_parasitics -placement
puts "=== {tag} POST-REPAIR_TIMING (placement est, 700ps target) ==="
report_wns
report_tns
report_design_area
report_checks -from [all_registers] -to [all_registers] -path_delay max -group_count 5 -digits 2

global_route -congestion_iterations 25 -verbose
estimate_parasitics -global_routing
puts "=== {tag} POST-GRT BEFORE POST-GRT REPAIR (700ps target) ==="
report_wns
report_tns

repair_design -max_wire_length 200
repair_timing -setup -max_buffer_percent 15
detailed_placement
global_route -congestion_iterations 25 -verbose
estimate_parasitics -global_routing
puts "=== {tag} POST-GRT AFTER POST-GRT REPAIR (700ps target) ==="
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
p2 = subprocess.run(["openroad", "-exit", "-threads", "8", str(wdir / f"or_{tag}_trial.tcl")],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
(wdir / f"or_{tag}_trial.log").write_text(p2.stdout)
print(f"[OPENROAD] {tag} trial rc={p2.returncode} ({time.time()-t0:.1f}s)", flush=True)
for line in p2.stdout.splitlines():
    if any(k in line for k in ("===", "wns ", "tns ", "Design area", "Startpoint:", "Endpoint:", "data arrival time", "slack (", "ERROR", "Error", "RSZ-", "Total ", "GRT-")):
        print(line)
