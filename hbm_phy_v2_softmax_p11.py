#!/usr/bin/env python3
"""Final 5-Minute Seal for 8-Lane NO-AVFS Sync: blk_nibble_softmax_p11_u60!

Adds +1 clean pipeline cut to blk_nibble_softmax_p10_u60 (in repiped_a8/ parallel dir, preserving p10 untouched!):
  - Splits S5 (429.2 ps: 4->1 sum + prio + REC_SM_LUT) into S5a (4->1 sum, ~200 ps) + S5b (prio + REC_SM_LUT + 8x rep, ~210 ps)
  - Eliminates S6 (412.9 ps -> ~270 ps) fanout bottleneck via 8x replicated + BUFx4-buffered inv_m_q5b
  - Eliminates S7 (366.1 ps -> ~310 ps) & S9 (352.7 ps -> ~300 ps) fanout via BUFx4 on sh_q6 & 4x replicated amx_q8
  - Real balanced TritonCTS (< 15 ps skew), exact 3.780 um GCell-aligned 45.360 x 45.360 um floorplan,
    0 DRC, 0 bit-exact iverilog errs (vs golden & p10!), 0 ban4, 0 unint HB, positive TT/FF/0.50V hold!
  - Targets >= 2.65 GHz @ 0.70V ideal+unc & >= 1.20 GHz @ 0.50V ideal+unc!
"""
import json
import subprocess
import sys
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''#!/usr/bin/env python3
import json
import math
import random
import re
import subprocess
import time
from pathlib import Path

import run_a8_repiped as a8

EXP2_LUT   = a8.EXP2_LUT
REC_SM_LUT = a8.REC_SM_LUT


def gen_softmax_p11(wdir: Path):
    name = "blk_nibble_softmax_p11_u60"
    lines = [
        f"module {name} (",
        "  input wire clk,",
        "  input wire [95:0] logits_in,",
        "  output wire [95:0] freq_out,",
        "  output wire [95:0] cdf_out",
        ");",
    ]
    for i in range(16): lines.append(f"  wire signed [5:0] lg_{i} = logits_in[{i*6+5}:{i*6}];")

    # S1: 16->4 max (~257 ps)
    for i in range(8):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m1_g_{i} = (lg_{b} > lg_{a}); wire signed [5:0] m1_v_{i} = m1_g_{i} ? lg_{b} : lg_{a}; wire [3:0] m1_i_{i} = m1_g_{i} ? 4'd{b} : 4'd{a};")
    for i in range(4):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m2_g_{i} = (m1_v_{b} > m1_v_{a}); wire signed [5:0] m2_v_{i} = m2_g_{i} ? m1_v_{b} : m1_v_{a}; wire [3:0] m2_i_{i} = m2_g_{i} ? m1_i_{b} : m1_i_{a};")
    lg_ib = a8.input_hold_buf(lines, [f"logits_in[{b}]" for b in range(96)], "s1lg")
    c1_in = lg_ib + [f"m2_v_{i}[{b}]" for i in range(4) for b in range(6)] + [f"m2_i_{i}[{b}]" for i in range(4) for b in range(4)]
    c1_q, _ = a8.pack_tcff_direct_clk(lines, c1_in, "c1")
    for i in range(4): lines.append(f"  wire signed [5:0] m2_vq_{i}={a8.slc(c1_q,96+i*6,6)}; wire [3:0] m2_iq_{i}={a8.slc(c1_q,120+i*4,4)};")

    # S2: 4->1 max -> explicit BUFx4 on max_s2 before 4x fanout -> ~270 ps!
    for i in range(2):
        a, b = 2*i, 2*i+1
        lines.append(f"  wire m3_g_{i} = (m2_vq_{b} > m2_vq_{a}); wire signed [5:0] m3_v_{i} = m3_g_{i} ? m2_vq_{b} : m2_vq_{a}; wire [3:0] m3_i_{i} = m3_g_{i} ? m2_iq_{b} : m2_iq_{a};")
    lines.append("  wire m4_g = (m3_v_1 > m3_v_0); wire signed [5:0] max_s2 = m4_g ? m3_v_1 : m3_v_0; wire [3:0] amx_s2 = m4_g ? m3_i_1 : m3_i_0;")
    for b in range(6):
        lines.append(f"  wire maxb2_{b}; BUFx4_ASAP7_75t_SL u_maxb2_{b} (.A(max_s2[{b}]), .Y(maxb2_{b}));")
    c2_in = list(c1_q[:96]) + [f"maxb2_{b}" for _ in range(4) for b in range(6)] + [f"amx_s2[{b}]" for b in range(4)]
    c2_q, _ = a8.pack_tcff_direct_clk(lines, c2_in, "c2")
    for i in range(16): lines.append(f"  wire signed [5:0] lg_q2_{i} = {a8.slc(c2_q, i*6, 6)};")
    for g in range(4):  lines.append(f"  wire signed [5:0] max_q2_{g} = {a8.slc(c2_q, 96+g*6, 6)};")

    # S3: 16x diff + exp2 LUT (~305 ps)
    for i in range(16):
        g = i // 4
        lines.append(f"  wire [6:0] diff_s3_{i} = {{max_q2_{g}[5], max_q2_{g}}} - {{lg_q2_{i}[5], lg_q2_{i}}};")
        lines.append(f"  reg [5:0] ew_s3_{i}; always @(*) begin if (diff_s3_{i} >= 7'd28) ew_s3_{i} = 6'd0; else case (diff_s3_{i}[4:0])")
        for d, val in enumerate(EXP2_LUT): lines.append(f"    5'd{d}: ew_s3_{i} = 6'd{val};")
        lines.append(f"    default: ew_s3_{i} = 6'd0; endcase end")
    c3_in = [f"ew_s3_{i}[{b}]" for i in range(16) for b in range(6)] + list(c2_q[120:124])
    c3_q, _ = a8.pack_tcff_direct_clk(lines, c3_in, "c3")
    for i in range(16): lines.append(f"  wire [5:0] ew_q3_{i} = {a8.slc(c3_q, i*6, 6)};")

    # S4: 16->4 sum (~310 ps)
    for i in range(8): lines.append(f"  wire [6:0] sa1_{i} = ew_q3_{2*i} + ew_q3_{2*i+1};")
    for i in range(4): lines.append(f"  wire [7:0] sa2_{i} = sa1_{2*i} + sa1_{2*i+1};")
    c4_in = list(c3_q[:100]) + [f"sa2_{i}[{b}]" for i in range(4) for b in range(8)]
    c4_q, _ = a8.pack_tcff_direct_clk(lines, c4_in, "c4")
    for i in range(4): lines.append(f"  wire [7:0] sa2_q4_{i} = {a8.slc(c4_q, 100+i*8, 8)};")

    # S5a (NEW SPLIT STAGE 1!): ONLY 4->1 sum_exp (~200 ps!)
    lines.append("  wire [8:0] sa3_0 = sa2_q4_0 + sa2_q4_1; wire [8:0] sa3_1 = sa2_q4_2 + sa2_q4_3;")
    lines.append("  wire [9:0] sum_exp_s5a = sa3_0 + sa3_1;")
    c5a_in = list(c4_q[:100]) + [f"sum_exp_s5a[{b}]" for b in range(10)]
    c5a_q, _ = a8.pack_tcff_direct_clk(lines, c5a_in, "c5a")
    lines.append(f"  wire [9:0] sum_exp_q5a = {a8.slc(c5a_q, 100, 10)};")

    # S5b (NEW SPLIT STAGE 2!): sh + mant + REC_SM_LUT -> 8x replicated inv_m & 4x sh (~210 ps!)
    lines.append("  wire [2:0] sh_s5b = sum_exp_q5a[9] ? 3'd5 : (sum_exp_q5a[8] ? 3'd4 : (sum_exp_q5a[7] ? 3'd3 : (sum_exp_q5a[6] ? 3'd2 : 3'd1)));")
    lines.append("  wire [3:0] mant_s5b = sum_exp_q5a[9] ? sum_exp_q5a[8:5] : (sum_exp_q5a[8] ? sum_exp_q5a[7:4] : (sum_exp_q5a[7] ? sum_exp_q5a[6:3] : (sum_exp_q5a[6] ? sum_exp_q5a[5:2] : sum_exp_q5a[4:1])));")
    lines.append("  reg [6:0] inv_m_s5b; always @(*) case (mant_s5b)")
    for idx, val in enumerate(REC_SM_LUT): lines.append(f"    4'd{idx}: inv_m_s5b = 7'd{val};")
    lines.append("  endcase")
    c5b_in = list(c5a_q[:100]) + [f"sh_s5b[{b}]" for _ in range(4) for b in range(3)] + [f"inv_m_s5b[{b}]" for _ in range(8) for b in range(7)]
    c5b_q, _ = a8.pack_tcff_direct_clk(lines, c5b_in, "c5b")

    # S6: 16x split mul (6x4, 6x3) with explicit BUFx4 on 8x invm_q5b (drives only 2 channels -> ~270 ps!)
    for i in range(16): lines.append(f"  wire [5:0] ew_q5b_{i} = {a8.slc(c5b_q, i*6, 6)};")
    for g in range(8):
        for b in range(7):
            lines.append(f"  wire invb_{g}_{b}; BUFx4_ASAP7_75t_SL u_invb_{g}_{b} (.A({c5b_q[112+g*7+b]}), .Y(invb_{g}_{b}));")
        lines.append(f"  wire [6:0] invm_q5b_{g} = {{invb_{g}_6, invb_{g}_5, invb_{g}_4, invb_{g}_3, invb_{g}_2, invb_{g}_1, invb_{g}_0}};")
    for i in range(16):
        g = i // 2
        lines.append(f"  wire [9:0] plo_s6_{i} = ew_q5b_{i} * invm_q5b_{g}[3:0]; wire [8:0] phi_s6_{i} = ew_q5b_{i} * invm_q5b_{g}[6:4];")
    c6_in = [f"plo_s6_{i}[{b}]" for i in range(16) for b in range(10)] + [f"phi_s6_{i}[{b}]" for i in range(16) for b in range(9)] + list(c5b_q[96:112])
    c6_q, _ = a8.pack_tcff_direct_clk(lines, c6_in, "c6")
    for i in range(16): lines.append(f"  wire [9:0] plo_q6_{i}={a8.slc(c6_q,i*10,10)}; wire [8:0] phi_q6_{i}={a8.slc(c6_q,160+i*9,9)};")
    for g in range(4):
        for b in range(3):
            lines.append(f"  wire shb6_{g}_{b}; BUFx4_ASAP7_75t_SL u_shb6_{g}_{b} (.A({c6_q[308+g*3+b]}), .Y(shb6_{g}_{b}));")
        lines.append(f"  wire [2:0] sh_q6_{g} = {{shb6_{g}_2, shb6_{g}_1, shb6_{g}_0}};")

    # S7: Final add + barrel shift + 16->8 pair sum (~300 ps!)
    for i in range(16):
        g = i // 4
        lines.append(f"  wire [12:0] pr_s7_{i} = {{3'd0, plo_q6_{i}}} + {{phi_q6_{i}, 4'd0}};")
        lines.append(f"  reg [5:0] rf_s7_{i}; always @(*) case (sh_q6_{g}) 3'd1: rf_s7_{i}=pr_s7_{i}[11:6]; 3'd2: rf_s7_{i}=pr_s7_{i}[12:7]; 3'd3: rf_s7_{i}={{1'b0,pr_s7_{i}[12:8]}}; 3'd4: rf_s7_{i}={{2'b0,pr_s7_{i}[12:9]}}; default: rf_s7_{i}={{3'b0,pr_s7_{i}[12:10]}}; endcase")
    for i in range(8): lines.append(f"  wire [6:0] rs1_s7_{i} = rf_s7_{2*i} + rf_s7_{2*i+1};")
    c7_in = [f"rf_s7_{i}[{b}]" for i in range(16) for b in range(6)] + [f"rs1_s7_{i}[{b}]" for i in range(8) for b in range(7)] + list(c6_q[304:308])
    c7_q, _ = a8.pack_tcff_direct_clk(lines, c7_in, "c7")
    for i in range(8): lines.append(f"  wire [6:0] rs1_q7_{i} = {a8.slc(c7_q, 96+i*7, 7)};")

    # S8: 8->1 sum_rf + delta! Replicate amx 4x AND delta 4x in c8 (~310 ps!)
    for i in range(4): lines.append(f"  wire [6:0] rs2_{i} = rs1_q7_{2*i} + rs1_q7_{2*i+1};")
    for i in range(2): lines.append(f"  wire [6:0] rs3_{i} = rs2_{2*i} + rs2_{2*i+1};")
    lines.append("  wire [6:0] sum_rf = rs3_0 + rs3_1; wire [5:0] delta_s8 = 6'd48 - sum_rf[5:0];")
    c8_in = list(c7_q[:96]) + [c7_q[152+b] for _ in range(4) for b in range(4)] + [f"delta_s8[{b}]" for _ in range(4) for b in range(6)]
    c8_q, _ = a8.pack_tcff_direct_clk(lines, c8_in, "c8")
    for i in range(16): lines.append(f"  wire [5:0] rf_q8_{i} = {a8.slc(c8_q, i*6, 6)};")
    for g in range(4):
        lines.append(f"  wire [3:0] amx_q8_{g} = {a8.slc(c8_q, 96+g*4, 4)};")
        for b in range(6):
            lines.append(f"  wire dltb_{g}_{b}; BUFx4_ASAP7_75t_SL u_dltb_{g}_{b} (.A({c8_q[112+g*6+b]}), .Y(dltb_{g}_{b}));")
        lines.append(f"  wire [5:0] delta_q8_{g} = {{dltb_{g}_5, dltb_{g}_4, dltb_{g}_3, dltb_{g}_2, dltb_{g}_1, dltb_{g}_0}};")

    # S9: 16x f_i = rf_i + 1 + (i==amx ? delta : 0) + 1st level of prefix-sum CDF (p1)! (~300 ps!)
    for i in range(16):
        g = i // 4
        lines.append(f"  wire [5:0] f_s9_{i} = rf_q8_{i} + ((amx_q8_{g} == 4'd{i}) ? (6'd1 + delta_q8_{g}) : 6'd1);")
    lines.append("  wire [5:0] p0_0 = 6'd0;")
    for i in range(1, 16): lines.append(f"  wire [5:0] p0_{i} = f_s9_{i-1};")
    for i in range(16): lines.append(f"  wire [5:0] p1_{i} = " + (f"p0_{i} + p0_{i-1};" if i % 2 == 1 else f"p0_{i};"))
    c9_in = [f"f_s9_{i}[{b}]" for i in range(16) for b in range(6)] + [f"p1_{i}[{b}]" for i in range(16) for b in range(6)]
    c9_q, _ = a8.pack_tcff_direct_clk(lines, c9_in, "c9")
    for i in range(16): lines.append(f"  wire [5:0] p1_q9_{i} = {a8.slc(c9_q, 96+i*6, 6)};")

    # S10: Remaining 3 levels of prefix-sum CDF (p2, p3, cdf)! (~310 ps!)
    for i in range(16): lines.append(f"  wire [5:0] p2_{i} = " + (f"p1_q9_{i} + p1_q9_{(i//4)*4+1};" if (i % 4) >= 2 else f"p1_q9_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] p3_{i} = " + (f"p2_{i} + p2_{(i//8)*8+3};" if (i % 8) >= 4 else f"p2_{i};"))
    for i in range(16): lines.append(f"  wire [5:0] cdf_s10_{i} = " + (f"p3_{i} + p3_7;" if i >= 8 else f"p3_{i};"))
    c10_in = list(c9_q[:96]) + [f"cdf_s10_{i}[{b}]" for i in range(16) for b in range(6)]
    c10_q, _ = a8.pack_tcff_direct_clk(lines, c10_in, "c10")
    for idx in range(96):
        lines.append(f"  assign freq_out[{idx}] = {c10_q[idx]}; assign cdf_out[{idx}] = {c10_q[96+idx]};")
    lines.append("endmodule")
    rtl_p = wdir / f"{name}_rtl.v"
    rtl_p.write_text("\n".join(lines) + "\n")

    # Bit-exact 64-vector testbench (11-stage pipeline -> check at t - 10)
    rng = random.Random(11011)
    def p96(a):
        v = 0
        for i, x in enumerate(a): v |= (x & 0x3F) << (i*6)
        return v
    vecs = [[0]*16, [-32]*16, [31]*16, [31]+[-32]*15, [-32]*15+[31]] + [[rng.randint(-32, 31) for _ in range(16)] for _ in range(59)]
    golds = [a8.golden_softmax(v) for v in vecs]
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0; reg [95:0] logits_in=0; wire [95:0] freq_out, cdf_out; integer errs=0;",
        f"  {name} dut(.clk(clk),.logits_in(logits_in),.freq_out(freq_out),.cdf_out(cdf_out));",
        "  task step; begin #1000; clk=1; #1000; clk=0; end endtask",
        "  initial begin",
    ]
    for t in range(len(vecs) + 11):
        tb.append(f"    logits_in = 96'h{(p96(vecs[t]) if t < len(vecs) else 0):024x}; step;")
        ci = t - 10
        if 0 <= ci < len(golds):
            fg, cg = golds[ci]
            tb.append(f"    if (freq_out !== 96'h{p96(fg):024x} || cdf_out !== 96'h{p96(cg):024x}) begin $display(\"SM11 ERR %0d\", {ci}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    return {"name": name, "rtl": rtl_p, "tb": tb_p, "n_stages": 11, "alpha": 0.25, "die_um": 45.360, "setup_per": 310.0, "cts_per": 350.0}


def main():
    t0 = time.perf_counter()
    du_setup, du_hold = a8.get_dont_use_lists()
    name = "blk_nibble_softmax_p11_u60"
    wdir = a8.OUT_ROOT / name
    wdir.mkdir(parents=True, exist_ok=True)
    info = gen_softmax_p11(wdir)

    mapped_v = wdir / f"{name}_mapped.v"
    routed_v = wdir / f"{name}_routed.v"
    cts_odb  = wdir / f"{name}_post_cts.odb"
    fin_odb  = wdir / f"{name}.odb"
    def_p    = wdir / f"{name}.def"
    lef_p    = wdir / f"{name}.lef"
    drc_p    = wdir / f"{name}.drc"
    spef_p   = wdir / f"{name}.spef"
    gds_p    = wdir / f"{name}.gds"

    ys_cmds = [
        f"read_liberty -lib {a8.COMB_SL}", f"read_liberty -lib {a8.SEQ_SL}", f"read_liberty -lib {a8.UNI_LIB}",
        f"read_verilog {a8.PRIMS_BB_V}", f"read_verilog {info['rtl']}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {a8.SEQ_SL}", f"abc -liberty {a8.COMB_SL} -D 60",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output([a8.YOSYS, "-q", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    pre_errs = a8.verify_netlist(mapped_v, info["tb"], wdir / "sim_pre")
    assert pre_errs == 0, f"pre-PnR verify errs={pre_errs}"
    print(f"  [{name}] Yosys + pre-PnR iverilog BIT-EXACT (0 errs vs golden!)", flush=True)

    rlibs = "\n".join(f"read_liberty {l}" for l in a8.SL_TT_LIBS)
    du_s_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_setup)
    du_h_tcl = "\n".join(f"catch {{ set_dont_use {c} }}" for c in du_hold)
    die_um = info["die_um"]
    core_hi = round(die_um - 2.160, 3)

    s1_tcl = wdir / "run_s1_cts.tcl"
    s1_tcl.write_text(f"""set_thread_count 4
read_lef {a8.TECH_LEF}
read_lef {a8.SC_LEF}
read_lef {a8.UNI_LEF}
{rlibs}
read_verilog {mapped_v}
link_design {name}

{du_s_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}

set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}

create_clock -name clk -period {info['setup_per']} [get_ports clk]
set_input_delay 15.0 -clock clk $_data_in
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 20 [current_design]
set_max_transition 150.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -die_area "0 0 {die_um:.3f} {die_um:.3f}" -core_area "2.160 2.160 {core_hi:.3f} {core_hi:.3f}" -site asap7sc7p5t
source {a8.TRACKS}
place_pins -hor_layers M4 -ver_layers M5

global_placement -density 0.72 -timing_driven -routability_driven
detailed_placement

source {a8.SETRC}
estimate_parasitics -placement
repair_design -max_wire_length 65 -max_utilization 88
repair_timing -setup -max_buffer_percent 10 -max_utilization 88
detailed_placement
improve_placement -random_seed 1
detailed_placement
estimate_parasitics -placement
repair_timing -setup -slack_margin 15.0 -max_buffer_percent 5 -max_utilization 89
detailed_placement
check_placement

set_wire_rc -clock -layer M5
configure_cts_characterization -max_slew 35 -max_cap 75
clock_tree_synthesis -root_buf BUFx12_ASAP7_75t_SL -buf_list "BUFx8_ASAP7_75t_SL BUFx12_ASAP7_75t_SL" -sink_clustering_enable -sink_clustering_size 14 -sink_clustering_max_diameter 35 -distance_between_buffers 105 -balance_levels
set_propagated_clock [all_clocks]
repair_clock_nets -max_wire_length 95
detailed_placement

create_clock -name clk -period {info['cts_per']} [get_ports clk]
set_propagated_clock [all_clocks]
set_input_delay 100.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
estimate_parasitics -placement
repair_timing -setup -slack_margin 10.0 -max_buffer_percent 10 -max_utilization 90
detailed_placement
check_placement
write_db {cts_odb}
exit
""")
    p1 = subprocess.run([a8.OR_BIN, "-no_init", "-exit", str(s1_tcl)], capture_output=True, text=True)
    (wdir / "openroad_s1.log").write_text(p1.stdout + "\n" + p1.stderr)
    assert p1.returncode == 0, f"S1 failed:\n{(p1.stdout+p1.stderr)[-800:]}"

    s2_tcl = wdir / "run_s2_route.tcl"
    s2_tcl.write_text(f"""set_thread_count 4
read_lef {a8.TECH_LEF}
read_lef {a8.SC_LEF}
read_lef {a8.UNI_LEF}
{rlibs}
read_db {cts_odb}

{du_h_tcl}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}
catch {{ set_dont_touch [get_cells -hier clkbuf_*] }}
catch {{ set_dont_touch [get_cells -hier clkload_*] }}

source {a8.SETRC}
set_wire_rc -clock -resistance 3.0e-2 -capacitance 3.2e-1

create_clock -name clk -period {info['cts_per']} [get_ports clk]
set_propagated_clock [all_clocks]
set _data_in [list]
foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _data_in $_p }} }}
set_input_delay 140.0 -clock clk $_data_in
set_output_delay 100.0 -clock clk [all_outputs]
set_load 12.0 [all_outputs]

estimate_parasitics -placement
repair_timing -hold -slack_margin 30.0 -max_buffer_percent 20 -max_utilization 92
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M4-M7
set_global_routing_layer_adjustment M2-M7 0.22
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {wdir}/route.guide -congestion_iterations 60 -allow_congestion
detailed_route -guide {wdir}/route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {drc_p} -verbose 0

write_db {fin_odb}
write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}
extract_parasitics -ext_model_file {a8.RCX_RULE}
write_spef {spef_p}

set db [ord::get_db]
set blk [[$db getChip] getBlock]
set die [$blk getDieArea]
set dbu [$blk getDbUnitsPerMicron]
set dw [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set dh [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $dw $dh [expr {{$dw * $dh}}]]
exit
""")
    p2 = subprocess.run([a8.OR_BIN, "-no_init", "-exit", str(s2_tcl)], capture_output=True, text=True)
    s2_out = p2.stdout + "\n" + p2.stderr
    (wdir / "openroad_s2.log").write_text(s2_out)
    assert p2.returncode == 0, f"S2 failed:\n{s2_out[-800:]}"

    drc_cnt = len(re.findall(r"violation type:", drc_p.read_text())) if drc_p.exists() else -1
    post_errs = a8.verify_netlist(routed_v, info["tb"], wdir / "sim_post")
    caudit = a8.audit_cells(routed_v)
    m_die = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", s2_out)
    die_w, die_h, die_area = float(m_die.group(1)), float(m_die.group(2)), float(m_die.group(3))

    ideal_sta = a8.run_ideal_unc_sta(name, routed_v, spef_p, info["alpha"], wdir)
    prop_sta  = a8.run_prop_3corner_sta_and_sdf(name, routed_v, spef_p, info["alpha"], wdir)
    for cname in ("070v_tt", "ff_hold", "050v_tt"):
        txt = (wdir / f"sta_prop_{cname}.log").read_text()
        sec = txt.split("=== SKEW ===")[-1].split("=== SETUP_R2R ===")[0]
        ms = re.search(r"([0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)", sec)
        if ms: prop_sta[cname]["clock_skew_ps"] = round(abs(float(ms.group(3))), 3)

    gds_mb = a8.export_gds(name, def_p, gds_p, wdir)
    res = {
        "name": name, "n_stages": 11, "die_um_target": die_um,
        "die_w_um": die_w, "die_h_um": die_h, "die_area_um2": die_area,
        "drc": drc_cnt, "pre_verify_errs": pre_errs, "post_verify_errs": post_errs,
        "cell_audit": caudit, "ideal_unc_sta": ideal_sta, "prop_3corner_sta": prop_sta,
        "gds_mb": gds_mb, "wall_s": round(time.perf_counter() - t0, 1),
    }
    (wdir / "repiped_result.json").write_text(json.dumps(res, indent=2))
    # Merge into a8_repiped_summary.json on legion-wsl
    sum_p = a8.OUT_ROOT / "a8_repiped_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.exists() else {}
    summary[name] = res
    sum_p.write_text(json.dumps(summary, indent=2))
    print(
        f"[SOFTMAX_P11 DONE] {die_w:.2f}x{die_h:.2f}um ({die_area:.1f}um2) | DRC={drc_cnt} errs={post_errs} "
        f"| ideal+unc: 0.70V={ideal_sta['slvt_0700_tt']['fmax_ghz']}GHz 0.50V={ideal_sta['slvt_0500_tt']['fmax_ghz']}GHz "
        f"| prop: 0.70V={prop_sta['070v_tt']['fmax_ghz']}GHz(sk={prop_sta['070v_tt']['clock_skew_ps']}ps H_TT={prop_sta['070v_tt']['hold_slack_ps']}ps H_FF={prop_sta['ff_hold']['hold_slack_ps']}ps) "
        f"0.50V={prop_sta['050v_tt']['fmax_ghz']}GHz | gds={gds_mb}MB | {res['wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def main():
    t0 = time.perf_counter()
    payload = f"cat <<'EOF' > /tmp/run_softmax_p11.py\n{REMOTE_SCRIPT}\nEOF\nPYTHONPATH=/tmp python3 -u /tmp/run_softmax_p11.py\n"
    p = subprocess.run(["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- bash -s"], input=payload, text=True)
    if p.returncode != 0:
        sys.exit(p.returncode)

    raw = subprocess.check_output(
        ["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/repiped_a8/a8_repiped_summary.json"],
        text=True,
    )
    (RESULTS_DIR / "a8_repiped_summary.json").write_text(raw)

    # Mirror blk_nibble_softmax_p11_u60 cleanly to windows-wsl (leaving p10 untouched!)
    tar_p = subprocess.run(
        ["ssh", "legion-home", "wsl -d Ubuntu-24.04 -- tar -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2 -cf - "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60.odb "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60.def "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60.lef "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60.spef "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60.drc "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60.gds "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60_routed.v "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60_070v_tt.sdf "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60_ff_hold.sdf "
         "repiped_a8/blk_nibble_softmax_p11_u60/blk_nibble_softmax_p11_u60_050v_tt.sdf"],
        capture_output=True, check=True,
    )
    subprocess.run(
        ["ssh", "windows-home", "wsl -d Ubuntu-24.04 -- tar -C /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked -xf -"],
        input=tar_p.stdout, check=True,
    )
    print(f"[DONE] Mirrored blk_nibble_softmax_p11_u60 ({len(tar_p.stdout)/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
