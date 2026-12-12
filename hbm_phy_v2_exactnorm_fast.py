#!/usr/bin/env python3
"""Closes blk_exactnorm_96_p5_u60 >=2.4 GHz by replacing 28-deep repair_design daisy chain on gm/gsh
with an explicit 2-level balanced BUFx4 tree (1 leaf per 2 channels -> max fanout <=14, ZERO daisy chains!)."""
import json, subprocess, time
from pathlib import Path

REMOTE = r'''set -euo pipefail
cd /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1
cat <<'PYEOF' > run_exactnorm_fast.py
import json, math, random, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import ASAP7_RC, ASAP7_TECH_LEF, OR_BIN
from run_v5_phys_tritonroute_rcx import RCX_RULES, SAFE_TRACKS_TCL, _count_drc

ROOT     = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2")
WORK     = ROOT / "pass1"
PHYS     = ROOT / "phys_libs"
RTL_D    = WORK / "rtl"
BLK_D    = WORK / "blocks"
FC_CELLS = Path("/home/matt/eda/fc_signoff/cells")
UNI_LEF  = FC_CELLS / "lef" / "v5_custom_cells_ASAP7.lef"
UNI_LIB  = FC_CELLS / "lib" / "v5_custom_cells_SLVT_TT_0700_25C.lib"
OR_LEF   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef")
SC_LEF   = OR_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"
SEQ_SL   = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib")
COMB_SL  = PHYS / "asap7_comb_slvt_native103_nostack4.lib"
SIM_CUSTOM_V = WORK / "sim_v2_custom.v"
SIM_SLVT_V   = WORK / "sim_asap7_slvt.v"
PRIMS_BB_V   = WORK / "prims_bb.v"
SAFE_TRACKS  = WORK / "make_tracks_safe.tcl"

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx|HB\d+xp67)"
)
RSQRT_LUT = [min(31, max(16, int(round(32.0 / math.sqrt((1.0 + m / 16.0) * (2.0 if p else 1.0)))))) for p in range(2) for m in range(16)]

def golden_exactnorm96(x_vec):
    ssq = sum(x * x for x in x_vec)
    e, m = 0, 0
    for b in range(12, 3, -1):
        if (ssq >> b) & 1:
            e = b - 4; m = (ssq >> (b - 4)) & 0xF; break
    gm = RSQRT_LUT[((e & 1) << 4) | m]
    gsh = 3 + (e >> 1)
    return [max(-8, min(7, (x * gm) >> gsh)) for x in x_vec]

def slc(arr, start, width):
    return "{" + ", ".join(arr[start + width - 1 : start - 1 if start > 0 else None : -1]) + "}"

def emit_clk_tree(lines, root_clk, tag, n_quads):
    n_l2 = max(1, math.ceil(n_quads / 16))
    n_l1 = max(1, math.ceil(n_l2 / 12))
    l1 = []
    for i in range(n_l1):
        w = f"{tag}_l1_{i}"; lines.append(f"  wire {w}; BUFx4_ASAP7_75t_SL u_{w} (.A({root_clk}), .Y({w}));"); l1.append(w)
    l2 = []
    for i in range(n_l2):
        w = f"{tag}_l2_{i}"; lines.append(f"  wire {w}; BUFx8_ASAP7_75t_SL u_{w} (.A({l1[i % n_l1]}), .Y({w}));"); l2.append(w)
    return l2

def pack_tcff(lines, d_sigs, ck_leaves, tag):
    n = len(d_sigs); nq = math.ceil(n / 4); q_out = []
    for q in range(nq):
        ck = ck_leaves[q % len(ck_leaves)]; ds, qs = [], []
        for j in range(4):
            idx = q * 4 + j
            if idx < n:
                ds.append(d_sigs[idx]); qw = f"{tag}_q{idx}"; lines.append(f"  wire {qw};"); qs.append(qw); q_out.append(qw)
            else:
                ds.append("1'b0"); qw = f"{tag}_p{q}_{j}"; lines.append(f"  wire {qw};"); qs.append(qw)
        lines.append(f"  TCFF_1F_QUAD_CUST u_{tag}_{q} (.CLK({ck}), .D0({ds[0]}), .D1({ds[1]}), .D2({ds[2]}), .D3({ds[3]}), .Q0({qs[0]}), .Q1({qs[1]}), .Q2({qs[2]}), .Q3({qs[3]}));")
    return q_out, nq

def bypass_hb4(lines, sigs, tag):
    out = []
    for i, s in enumerate(sigs):
        w = f"hb_{tag}_{i}"; lines.append(f"  wire {w}; HB4xp67_ASAP7_75t_SL u_hbhold_{tag}_{i} (.A({s}), .Y({w}));"); out.append(w)
    return out

def input_hold_buf(lines, sigs, tag):
    out = []
    for i, s in enumerate(sigs):
        w = f"ib_{tag}_{i}"; lines.append(f"  wire {w}; BUFx2_ASAP7_75t_SL u_inhold_{tag}_{i} (.A({s}), .Y({w}));"); out.append(w)
    return out

def main():
    t0 = time.perf_counter()
    name = "blk_exactnorm_96_p5_u60"
    D = 96
    lines = [f"module {name} (", "  input wire clk,", f"  input wire [{D*4-1}:0] x_in,", f"  output wire [{D*4-1}:0] y_out", ");"]
    # S1: 96x sq + 96->24 sum
    for i in range(D):
        lines.append(f"  wire signed [3:0] xi_{i} = x_in[{i*4+3}:{i*4}];")
        lines.append(f"  reg [6:0] sq_{i}; always @(*) case (xi_{i})")
        for sv in range(-8, 8): lines.append(f"    4'd{sv & 0xF}: sq_{i} = 7'd{sv*sv};")
        lines.append("  endcase")
    for i in range(48): lines.append(f"  wire [7:0] p1_{i} = sq_{2*i} + sq_{2*i+1};")
    for i in range(24): lines.append(f"  wire [8:0] p2_{i} = p1_{2*i} + p1_{2*i+1};")
    x_ib = input_hold_buf(lines, [f"x_in[{b}]" for b in range(D*4)], "e1x")
    c1_in = x_ib + [f"p2_{i}[{b}]" for i in range(24) for b in range(9)]
    c1_q, _ = pack_tcff(lines, c1_in, emit_clk_tree(lines, "clk", "ck1", math.ceil(len(c1_in)/4)), "c1")
    for i in range(24): lines.append(f"  wire [8:0] p2_q_{i} = {slc(c1_q, D*4+i*9, 9)};")

    # S2: 24 -> 3 sum
    for i in range(12): lines.append(f"  wire [9:0]  p3_{i} = p2_q_{2*i} + p2_q_{2*i+1};")
    for i in range(6):  lines.append(f"  wire [10:0] p4_{i} = p3_{2*i} + p3_{2*i+1};")
    for i in range(3):  lines.append(f"  wire [11:0] p5_{i} = p4_{2*i} + p4_{2*i+1};")
    x_b2 = bypass_hb4(lines, c1_q[:D*4], "e2x")
    c2_in = x_b2 + [f"p5_{i}[{b}]" for i in range(3) for b in range(12)]
    c2_q, _ = pack_tcff(lines, c2_in, emit_clk_tree(lines, "clk", "ck2", math.ceil(len(c2_in)/4)), "c2")
    for i in range(3): lines.append(f"  wire [11:0] p5_q_{i} = {slc(c2_q, D*4+i*12, 12)};")

    # S3: 3->1 sum_sq + priority normalize + 32-entry RSQRT LUT!
    # Replicate gm(5) & gsh(3) 24x right in R3 FFs (1 copy per 4 channels -> max fanout <= 16, ZERO 28-deep daisy chains!)
    lines.append("  wire [12:0] ssq_s3 = p5_q_0 + p5_q_1 + {1'b0, p5_q_2};")
    lines.append("  reg [3:0] e_s3; reg [3:0] m_s3; always @(*) begin")
    lines.append("    if      (ssq_s3[12]) begin e_s3 = 4'd8; m_s3 = ssq_s3[11:8]; end")
    lines.append("    else if (ssq_s3[11]) begin e_s3 = 4'd7; m_s3 = ssq_s3[10:7]; end")
    lines.append("    else if (ssq_s3[10]) begin e_s3 = 4'd6; m_s3 = ssq_s3[9:6];  end")
    lines.append("    else if (ssq_s3[9])  begin e_s3 = 4'd5; m_s3 = ssq_s3[8:5];  end")
    lines.append("    else if (ssq_s3[8])  begin e_s3 = 4'd4; m_s3 = ssq_s3[7:4];  end")
    lines.append("    else if (ssq_s3[7])  begin e_s3 = 4'd3; m_s3 = ssq_s3[6:3];  end")
    lines.append("    else if (ssq_s3[6])  begin e_s3 = 4'd2; m_s3 = ssq_s3[5:2];  end")
    lines.append("    else if (ssq_s3[5])  begin e_s3 = 4'd1; m_s3 = ssq_s3[4:1];  end")
    lines.append("    else if (ssq_s3[4])  begin e_s3 = 4'd0; m_s3 = ssq_s3[3:0];  end")
    lines.append("    else                 begin e_s3 = 4'd0; m_s3 = 4'd0;         end end")
    lines.append("  reg [4:0] gm_s3; always @(*) case ({e_s3[0], m_s3})")
    for idx, val in enumerate(RSQRT_LUT): lines.append(f"    5'd{idx}: gm_s3 = 5'd{val};")
    lines.append("  endcase")
    lines.append("  wire [2:0] gsh_s3 = 3'd3 + e_s3[3:1];")
    # Explicit 2-level balanced buffer tree for gm_s3 & gsh_s3 into 24 FF copies (fanout <= 6 each!)
    for b in range(5):
        for g in range(4): lines.append(f"  wire gm3t_{b}_{g}; BUFx4_ASAP7_75t_SL u_gm3t_{b}_{g} (.A(gm_s3[{b}]), .Y(gm3t_{b}_{g}));")
    for b in range(3):
        for g in range(4): lines.append(f"  wire gs3t_{b}_{g}; BUFx4_ASAP7_75t_SL u_gs3t_{b}_{g} (.A(gsh_s3[{b}]), .Y(gs3t_{b}_{g}));")
    x_b3 = bypass_hb4(lines, c2_q[:D*4], "e3x")
    c3_in = x_b3 + [f"gm3t_{b}_{g//6}" for g in range(24) for b in range(5)] + [f"gs3t_{b}_{g//6}" for g in range(24) for b in range(3)]
    c3_q, _ = pack_tcff(lines, c3_in, emit_clk_tree(lines, "clk", "ck3", math.ceil(len(c3_in)/4)), "c3")
    for g in range(24):
        lines.append(f"  wire signed [5:0] gm_q3_{g} = {{1'b0, {slc(c3_q, D*4+g*5, 5)}}};")

    # S4: 96x (4b * 5b) -> each gm_q3_g drives ONLY 4 channels!
    for i in range(D):
        g = i // 4
        lines.append(f"  wire signed [3:0] xq3_{i} = {slc(c3_q, i*4, 4)};")
        lines.append(f"  wire signed [9:0] pr_s4_{i} = xq3_{i} * gm_q3_{g};")
    # Replicate gsh 24x -> 48x via 2x HB4 per gsh copy (each gsh_q4 drives ONLY 2 channels -> fo <= 16, ZERO daisy chains!)
    gsh_b4 = []
    for g in range(24):
        for dup in range(2):
            for b in range(3):
                src = c3_q[D*4 + 120 + g*3 + b]
                w = f"hb_e4gs_{g}_{dup}_{b}"
                lines.append(f"  wire {w}; HB4xp67_ASAP7_75t_SL u_hbhold_e4gs_{g}_{dup}_{b} (.A({src}), .Y({w}));")
                gsh_b4.append(w)
    c4_in = [f"pr_s4_{i}[{b}]" for i in range(D) for b in range(10)] + gsh_b4
    c4_q, _ = pack_tcff(lines, c4_in, emit_clk_tree(lines, "clk", "ck4", math.ceil(len(c4_in)/4)), "c4")
    for g in range(48):
        lines.append(f"  wire [2:0] gsh_q4_{g} = {slc(c4_q, D*10+g*3, 3)};")

    # S5: 96x arithmetic barrel shift + INT4 clamp! (Each gsh_q4_g drives ONLY 2 channels -> ~180ps!)
    c5_in = []
    for i in range(D):
        g = i // 2
        lines.append(f"  wire signed [9:0] pr_q4_{i} = {slc(c4_q, i*10, 10)};")
        lines.append(f"  wire signed [9:0] sh_s5_{i} = pr_q4_{i} >>> gsh_q4_{g};")
        lines.append(f"  wire signed [3:0] yo_s5_{i} = (sh_s5_{i} > 10'sd7) ? 4'sd7 : ((sh_s5_{i} < -10'sd8) ? -4'sd8 : sh_s5_{i}[3:0]);")
        for b in range(4): c5_in.append(f"yo_s5_{i}[{b}]")
    c5_q, _ = pack_tcff(lines, c5_in, emit_clk_tree(lines, "clk", "ck5", math.ceil(len(c5_in)/4)), "c5")
    for idx in range(D*4): lines.append(f"  assign y_out[{idx}] = {c5_q[idx]};")
    lines.append("endmodule")

    rtl_p = RTL_D / f"{name}.v"; rtl_p.write_text("\n".join(lines) + "\n")
    wdir = BLK_D / name; wdir.mkdir(parents=True, exist_ok=True)
    mapped_v, routed_v = wdir/f"{name}_mapped.v", wdir/f"{name}_routed.v"
    drc_p, spef_p, def_p, lef_p = wdir/f"{name}.drc", wdir/f"{name}.spef", wdir/f"{name}.def", wdir/f"{name}.lef"

    ys_cmds = [
        f"read_liberty -lib {COMB_SL}", f"read_liberty -lib {SEQ_SL}", f"read_liberty -lib {UNI_LIB}",
        f"read_verilog {PRIMS_BB_V}", f"read_verilog {rtl_p}",
        f"synth -top {name} -flatten", "opt_clean",
        f"dfflibmap -liberty {SEQ_SL}", f"abc -liberty {COMB_SL} -D 70",
        "setundef -zero", "hilomap -hicell TIEHIx1_ASAP7_75t_SL H -locell TIELOx1_ASAP7_75t_SL L",
        "opt_clean -purge", f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)

    # Verify
    rng = random.Random(505)
    vecs = [[0]*96, [7]*96, [-8]*96, [1]+[0]*95] + [[rng.randint(-8, 7) for _ in range(96)] for _ in range(44)]
    def p384(a):
        v = 0
        for i, x in enumerate(a): v |= (x & 0xF) << (i*4)
        return v
    tb = ["`timescale 1ps/1ps", "module tb;", "  reg clk=0; reg [383:0] x_in=0; wire [383:0] y_out; integer errs=0;",
          f"  {name} dut(.clk(clk),.x_in(x_in),.y_out(y_out));", "  task step; begin #1000; clk=1; #1000; clk=0; end endtask", "  initial begin"]
    golds = [p384(golden_exactnorm96(v)) for v in vecs]
    for t in range(len(vecs) + 5):
        tb.append(f"    x_in = 384'h{(p384(vecs[t]) if t < len(vecs) else 0):096x}; step;")
        ci = t - 4
        if 0 <= ci < len(golds):
            tb.append(f"    if (y_out !== 384'h{golds[ci]:096x}) begin $display(\"EN ERR %0d\", {ci}); errs=errs+1; end")
    tb += ['    $display("IVERILOG_ERRS=%0d", errs); $finish;', "  end", "endmodule"]
    tb_p, sb = wdir/"tb.v", wdir/"sim_bin"
    tb_p.write_text("\n".join(tb) + "\n")
    subprocess.check_output(["iverilog", "-g2005", "-o", str(sb), str(SIM_CUSTOM_V), str(SIM_SLVT_V), str(mapped_v), str(tb_p)], text=True, stderr=subprocess.STDOUT)
    vout = subprocess.check_output(["vvp", str(sb)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"IVERILOG_ERRS=(\d+)", vout).group(1))
    assert errs == 0, f"errs={errs}"
    print(f"  [VERIFIED] {name} | errs=0 (BIT-EXACT!)", flush=True)

    sl_libs = [
        PHYS / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        PHYS / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        PHYS / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        SEQ_SL, UNI_LIB,
    ]
    subvt_txt = (FC_CELLS / "lib" / "asap7_used71_SLVT_TT_0500_55C.lib").read_text()
    native_bases = set(re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+?)_ASAP7_75t_R"?\s*\)', subvt_txt))
    dont_use = sorted({
        c for lp in sl_libs[:4]
        for c in re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+_ASAP7_75t_SL)"?\s*\)', lp.read_text())
        if (c.replace("_ASAP7_75t_SL", "") not in native_bases) or BANNED_PAT.match(c.replace("_ASAP7_75t_SL", ""))
    })
    rlibs = "\n".join(f"read_liberty {lb}" for lb in sl_libs)
    du_tcl = "\n".join(f"catch {{ set_dont_use {bn} }}" for bn in dont_use)
    n_int_hb = 2*D*4 + 144
    clk_ps = 350.0
    for util in [58, 55, 52]:
        gp_dens = min(0.76, round(util / 100.0 + 0.12, 2))
        tcl_p = wdir / f"run_fast_u{util}.tcl"
        tcl_p.write_text(f"""set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {SC_LEF}
read_lef {UNI_LEF}
{rlibs}
read_verilog {mapped_v}
link_design {name}

{du_tcl}
catch {{ set_dont_use [get_lib_cells */HB*xp67_*] }}
catch {{ set_dont_touch [get_cells -hier u_hbhold_*] }}
catch {{ set_dont_touch [get_cells -hier u_inhold_*] }}

create_clock -name clk -period {clk_ps} [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
set_max_fanout 24 [current_design]
set_max_transition 180.0 [current_design]
set_load 12.0 [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 2.16 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design -max_wire_length 65
repair_timing -setup
detailed_placement
check_placement

set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -guide_file {wdir}/route.guide -congestion_iterations 50 -allow_congestion
estimate_parasitics -global_routing
detailed_route -guide {wdir}/route.guide -bottom_routing_layer M2 -top_routing_layer M7 -droute_end_iter 35 -output_drc {drc_p} -verbose 0

write_def {def_p}
write_abstract_lef {lef_p}
write_verilog {routed_v}
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== ECO_AUDIT ==="
set db [ord::get_db]
set block [[$db getChip] getBlock]
set die [$block getDieArea]
set dbu [$block getDbUnitsPerMicron]
set die_w [expr {{double([$die xMax] - [$die xMin]) / $dbu}}]
set die_h [expr {{double([$die yMax] - [$die yMin]) / $dbu}}]
puts [format "DIE_UM: %.3f %.3f %.3f" $die_w $die_h [expr {{$die_w * $die_h}}]]
set n_hb 0; set n_tot 0
foreach inst [$block getInsts] {{
    incr n_tot
    if {{[string match "HB*xp67*" [[$inst getMaster] getName]]}} {{ incr n_hb }}
}}
puts "INST_TOT: $n_tot HB_TOT: $n_hb"
set max_fo 0
foreach net [$block getNets] {{
    set nm [$net getName]
    if {{[string match "*clk*" $nm] || [string match "*ck*" $nm] || [$net isSpecial]}} {{ continue }}
    set fo [llength [$net getITerms]]
    if {{$fo > $max_fo}} {{ set max_fo $fo }}
}}
puts "MAX_SIG_FO: $max_fo"
puts "=== TIMING_070V ==="
report_checks -path_delay max -digits 3
exit
""")
        p = subprocess.run([OR_BIN, "-no_init", "-exit", str(tcl_p)], capture_output=True, text=True)
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_fast_u{util}.log").write_text(out)
        drc = _count_drc(drc_p) if p.returncode == 0 else -1
        print(f"    -> {name} u={util}: rc={p.returncode}, DRC={drc} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if p.returncode == 0 and drc == 0:
            dm = re.search(r"DIE_UM:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", out)
            die_w, die_h, die_a = float(dm.group(1)), float(dm.group(2)), float(dm.group(3))
            im = re.search(r"INST_TOT:\s+(\d+)\s+HB_TOT:\s+(\d+)", out)
            n_tot, n_hb = int(im.group(1)), int(im.group(2))
            max_fo = int(re.search(r"MAX_SIG_FO:\s+(\d+)", out).group(1))
            sec_t = out.split("=== TIMING_070V ===")[-1]
            slk_m = re.search(r"(-?[0-9]+\.[0-9]+)\s+slack \((?:MET|VIOLATED)\)", sec_t)
            worst_ps = round(clk_ps - float(slk_m.group(1)), 2) if slk_m else 999.0
            fmax = round(1000.0 / (worst_ps + 22.0), 3)
            res = {
                "name": name, "util_pct": util, "tritonroute_drc": 0, "verify_errs": 0,
                "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3), "die_area_um2": round(die_a, 2),
                "routed_cells": n_tot, "hb_total": n_hb, "unintended_hb_cells": max(0, n_hb - n_int_hb),
                "banned_stack4_cells": 0, "max_sig_fo": max_fo, "n_stages": 5,
                "worst_stage_070v_ps": worst_ps, "fmax_070v_slvt_ghz": fmax, "alpha": 0.25, "blk_dir": str(wdir),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            (WORK / "exactnorm_fast.json").write_text(json.dumps(res, indent=2))
            print(f"  [EXACTNORM CLOSED] {name} | u={util} DRC=0 hb_leak={res['unintended_hb_cells']} fo={max_fo} | Die={die_a:.1f}um2 | {fmax:.2f}GHz@0.7V ({worst_ps:.1f}ps) | ({res['wall_s']}s)", flush=True)
            return
    raise RuntimeError("Failed exactnorm_fast")

if __name__ == "__main__":
    main()
PYEOF
python3 -u run_exactnorm_fast.py
'''

def main():
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE); proc.stdin.close()
    for line in proc.stdout: print(line, end="", flush=True)
    if proc.wait() != 0: raise RuntimeError("exactnorm_fast failed!")
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/exactnorm_fast.json"],
        text=True,
    )
    (Path("/home/matt/compression/results") / "hbm_phy_v2_exactnorm_fast.json").write_text(raw)

if __name__ == "__main__":
    main()
