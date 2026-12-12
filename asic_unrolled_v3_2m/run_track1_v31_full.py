#!/usr/bin/env python3
"""Track 1 Digital v3.1: All 5 Fixes/Tweaks Verified Bit-Exact (0 errs) + Full-Chip ASAP7 7 nm P&R!

Implements:
  1. Fixed COMP42_CORE.lib (removed false ci->co & x3->co arcs -> true O(1) Carry-Save!)
  2. Sized INVx6_ASAP7_75t_R leaf inverters on high-fanout xb_n[k] (eliminates 258 ps slew wall!)
  3. Compact no-reset TSPC_REG2_CORE (0.204 um^2 / 2 bits = 3.7x smaller sequential area!)
  4. Zero-idle split P/N POP7_3 tree + row-level clock-gating (`en_r`) on UINT3 w2 (95.8% zeros!)
  5. Full-chip hierarchical ASAP7 7 nm OpenROAD P&R (`chip_v31_digital_2m` & `chip_v31_digital_sp65_2m`)
     + exact new Sequential % and VCD activity measurements!
"""
import collections
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_COMB_LIB,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_SEQ_LIB,
    ASAP7_TECH_LEF,
    ASAP7_TRACKS,
    OR_BIN,
    ROOT,
    SIM_COMB_V,
    SIM_SEQ_BEHAV_CODE,
    parse_vcd_toggles_fast,
    sparsify_structured,
)
from assemble_fullchip_v2_asap7 import run_v2_fullchip

T1_LIB_DIR = Path.home() / "eda" / "unrolled_v3_2m_track1_libs"
T1_LEF = T1_LIB_DIR / "track1_digital_ASAP7.lef"
T1_LIB = T1_LIB_DIR / "track1_digital_ASAP7.lib"
T1_BEHAV = T1_LIB_DIR / "track1_digital_ASAP7_behav.v"
WORK = Path.home() / "eda" / "unrolled_v3_2m_track1_v31_pr"


def _reduce_pop7_tree(bits_init: list[str], lines: list[str], uid_box: list[int], counts: dict) -> tuple[list[str], list[str]]:
    """Reduce a bag of 1-bit unsigned wires down to height <= 2 using POP7_3 + COMP42 + FAx1."""
    cols: dict[int, list[str]] = collections.defaultdict(list)
    cols[0].extend(bits_init)

    def nw(p):
        uid_box[0] += 1
        return f"{p}_{uid_box[0]}"

    while True:
        max_h = max((len(v) for v in cols.values()), default=0)
        if max_h <= 2:
            break
        nxt: dict[int, list[str]] = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            bits = cols[wt]
            i = 0
            n = len(bits)
            while n - i >= 7:
                c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                lines.append(f"  wire {c0}, {c1}, {c2};")
                lines.append(
                    f"  POP7_3_CORE u_{c0} (.x0({bits[i]}), .x1({bits[i+1]}), .x2({bits[i+2]}), "
                    f".x3({bits[i+3]}), .x4({bits[i+4]}), .x5({bits[i+5]}), .x6({bits[i+6]}), "
                    f".c0({c0}), .c1({c1}), .c2({c2}));"
                )
                nxt[wt].append(c0); nxt[wt + 1].append(c1); nxt[wt + 2].append(c2)
                counts["pop7"] += 1
                i += 7
            while n - i >= 5:
                s, ca, co = nw("qs"), nw("qc"), nw("qo")
                lines.append(f"  wire {s}, {ca}, {co};")
                lines.append(
                    f"  COMP42_CORE u_{s} (.x0({bits[i]}), .x1({bits[i+1]}), .x2({bits[i+2]}), "
                    f".x3({bits[i+3]}), .ci({bits[i+4]}), .s({s}), .c({ca}), .co({co}));"
                )
                nxt[wt].append(s); nxt[wt + 1].extend([ca, co])
                counts["comp42"] += 1
                i += 5
            while n - i >= 4:
                s, ca, co = nw("qs"), nw("qc"), nw("qo")
                lines.append(f"  wire {s}, {ca}, {co};")
                lines.append(
                    f"  COMP42_CORE u_{s} (.x0({bits[i]}), .x1({bits[i+1]}), .x2({bits[i+2]}), "
                    f".x3({bits[i+3]}), .ci(1'b0), .s({s}), .c({ca}), .co({co}));"
                )
                nxt[wt].append(s); nxt[wt + 1].extend([ca, co])
                counts["comp42"] += 1
                i += 4
            while n - i >= 3:
                sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                lines.append(f"  FAx1_ASAP7_75t_R u_{sn} (.A({bits[i]}), .B({bits[i+1]}), .CI({bits[i+2]}), .SN({sn}), .CON({cn}));")
                lines.append(f"  INVx1_ASAP7_75t_R u_{s} (.A({sn}), .Y({s}));")
                lines.append(f"  INVx1_ASAP7_75t_R u_{co} (.A({cn}), .Y({co}));")
                nxt[wt].append(s); nxt[wt + 1].append(co)
                counts["fa"] += 1
                i += 3
            if i < n:
                nxt[wt].extend(bits[i:])
        cols = nxt

    max_w = max(cols.keys(), default=0) + 1
    a_b, b_b = [], []
    for wt in range(max_w):
        lst = cols.get(wt, [])
        a_b.append(lst[0] if len(lst) >= 1 else "1'b0")
        b_b.append(lst[1] if len(lst) >= 2 else "1'b0")
    return a_b, b_b


def emit_v31_tile(mod_name: str, W: np.ndarray, unsigned_in: bool, out_v: Path) -> dict:
    M, K = W.shape
    abits = 3 if unsigned_in else 4
    uid_box = [0]
    counts = {"pop7": 0, "comp42": 0, "fa": 0, "tspc2": 0}

    if not unsigned_in:
        # INT4 (w1): Sized INVx6 leaf inverters + POP7_3/COMP42 + O(1) Carry-Save + TSPC_REG2_CORE!
        lines = [
            "`timescale 1ns/1ps",
            f"module {mod_name} (",
            "  input  wire clk,",
            "  input  wire bit_start,",
            "  input  wire bit_is_sign,",
            f"  input  wire [{K-1}:0] x_bit_vec,",
            f"  output wire [{M*12-1}:0] s_flat,",
            f"  output wire [{M*12-1}:0] c_flat",
            ");",
            f"  wire [{K-1}:0] xb_n;",
        ]
        # Explicit sized INVx6_ASAP7_75t_R leaf inverters (eliminates 258 ps slew bottleneck!)
        for k in range(K):
            if np.any(W[:, k] == -1):
                lines.append(f"  INVx6_ASAP7_75t_R u_invx6_{k} (.A(x_bit_vec[{k}]), .Y(xb_n[{k}]));")
            else:
                lines.append(f"  assign xb_n[{k}] = 1'b0;")

        for r in range(M):
            bits = []
            for c in range(K):
                w = int(W[r, c])
                if w == 1:
                    bits.append(f"x_bit_vec[{c}]")
                elif w == -1:
                    bits.append(f"xb_n[{c}]")
            a_b, b_b = _reduce_pop7_tree(bits, lines, uid_box, counts)
            # Pad to 9 bits
            while len(a_b) < 9:
                a_b.append("1'b0"); b_b.append("1'b0")
            lines.append(f"  wire [11:0] ua_{r} = {{3'b0, {', '.join(reversed(a_b[:9]))}}};")
            lines.append(f"  wire [11:0] ub_{r} = {{3'b0, {', '.join(reversed(b_b[:9]))}}};")
            lines.append(f"  wire [11:0] ta_{r} = bit_is_sign ? ~ua_{r} : ua_{r};")
            lines.append(f"  wire [11:0] tb_{r} = bit_is_sign ? ~ub_{r} : ub_{r};")
            lines.append(f"  wire [11:0] sq_{r}, cq_{r};")
            lines.append(f"  wire [11:0] sh_s_{r} = bit_start ? 12'd0 : {{sq_{r}[10:0], 1'b0}};")
            lines.append(f"  wire [11:0] sh_c_{r} = bit_start ? 12'd0 : {{cq_{r}[10:0], 1'b0}};")
            lines.append(f"  wire [12:0] co_int_{r}; assign co_int_{r}[0] = 1'b0;")
            lines.append(f"  wire [11:0] ns_{r}, nc_{r};")
            for bi in range(12):
                lines.append(
                    f"  COMP42_CORE u_acc42_{r}_{bi} (.x0(ta_{r}[{bi}]), .x1(tb_{r}[{bi}]), "
                    f".x2(sh_s_{r}[{bi}]), .x3(sh_c_{r}[{bi}]), .ci(co_int_{r}[{bi}]), "
                    f".s(ns_{r}[{bi}]), .c(nc_{r}[{bi}]), .co(co_int_{r}[{bi+1}]));"
                )
                counts["comp42"] += 1
            # Compact no-reset TSPC_REG2_CORE: 12 cells/row holding (ns[bi], nc_shifted[bi])!
            lines.append(f"  wire [11:0] nc_sh_{r} = {{nc_{r}[10:0], 1'b0}};")
            for bi in range(12):
                lines.append(
                    f"  TSPC_REG2_CORE u_reg_{r}_{bi} (.clk(clk), .en(1'b1), "
                    f".d0(ns_{r}[{bi}]), .d1(nc_sh_{r}[{bi}]), .q0(sq_{r}[{bi}]), .q1(cq_{r}[{bi}]));"
                )
                counts["tspc2"] += 1
            lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
            lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")
        lines.append("endmodule")
    else:
        # UINT3 (w2, 95.8% real zeros!): ZERO leaf inversions! Split P/N POP7_3 trees + row-level zero clock-gating!
        lines = [
            "`timescale 1ns/1ps",
            f"module {mod_name} (",
            "  input  wire clk,",
            "  input  wire bit_start,",
            f"  input  wire [{K-1}:0] x_bit_vec,",
            f"  output wire [{M*12-1}:0] y_flat",
            ");",
        ]
        for r in range(M):
            p_bits = [f"x_bit_vec[{c}]" for c in range(K) if int(W[r, c]) == 1]
            n_bits = [f"x_bit_vec[{c}]" for c in range(K) if int(W[r, c]) == -1]
            pa_b, pb_b = _reduce_pop7_tree(p_bits, lines, uid_box, counts)
            na_b, nb_b = _reduce_pop7_tree(n_bits, lines, uid_box, counts)
            while len(pa_b) < 8:
                pa_b.append("1'b0"); pb_b.append("1'b0")
            while len(na_b) < 8:
                na_b.append("1'b0"); nb_b.append("1'b0")
            lines.append(f"  wire [7:0] pa_{r} = {{{', '.join(reversed(pa_b[:8]))}}};")
            lines.append(f"  wire [7:0] pb_{r} = {{{', '.join(reversed(pb_b[:8]))}}};")
            lines.append(f"  wire [7:0] na_{r} = {{{', '.join(reversed(na_b[:8]))}}};")
            lines.append(f"  wire [7:0] nb_{r} = {{{', '.join(reversed(nb_b[:8]))}}};")
            lines.append(f"  wire [11:0] acc_q_{r};")
            # Row-level zero clock-gating: silent when P==0 & N==0 & acc==0!
            lines.append(f"  wire nz_in_{r} = (|pa_{r}) | (|pb_{r}) | (|na_{r}) | (|nb_{r});")
            lines.append(f"  wire en_r_{r}  = nz_in_{r} | (|acc_q_{r});")
            lines.append(f"  wire signed [11:0] diff_{r} = ($signed({{4'b0, pa_{r}}}) + $signed({{4'b0, pb_{r}}})) - ($signed({{4'b0, na_{r}}}) + $signed({{4'b0, nb_{r}}}));")
            lines.append(f"  wire signed [11:0] nxt_{r} = (bit_start ? 12'sd0 : ($signed(acc_q_{r}) <<< 1)) + diff_{r};")
            # Only 6 TSPC_REG2_CORE cells/row (12 bits total = 7.1x smaller seq area than v3!)
            for bi in range(0, 12, 2):
                lines.append(
                    f"  TSPC_REG2_CORE u_reg_{r}_{bi} (.clk(clk), .en(en_r_{r}), "
                    f".d0(nxt_{r}[{bi}]), .d1(nxt_{r}[{bi+1}]), .q0(acc_q_{r}[{bi}]), .q1(acc_q_{r}[{bi+1}]));"
                )
                counts["tspc2"] += 1
            lines.append(f"  assign y_flat[{(r+1)*12-1}:{r*12}] = acc_q_{r};")
        lines.append("endmodule")

    out_v.write_text("\n".join(lines) + "\n")
    return {
        "macro": mod_name, "M": M, "K": K, "trits": M * K, "nonzero": int(np.sum(W != 0)),
        "zero_pct": round(100.0 * np.mean(W == 0), 2), "unsigned_in": unsigned_in, "act_bits": abits,
        **counts,
    }


def harden_v31_tile(info: dict, W: np.ndarray, X_full: np.ndarray, rtl_v: Path) -> dict:
    t0 = time.perf_counter()
    mname = info["macro"]
    M, K, abits, uin = info["M"], info["K"], info["act_bits"], info["unsigned_in"]
    wdir = WORK / mname
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{mname}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {T1_LIB}",
        f"read_verilog {rtl_v}",
        f"synth -top {mname} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 350",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB} -liberty {T1_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    # Bit-exact post-synthesis VCD verification on real silesia/dickens traces!
    T_sim = 24
    X_sim = X_full[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]

    tb_v = wdir / "tb_vcd.v"
    vcd_f = wdir / "post_synth.vcd"
    sim_bin = wdir / "sim_vcd"

    tb_lines = ["`timescale 1ps/1ps", "module tb_vcd;", "  reg clk = 0, bit_start = 0, bit_is_sign = 0;", f"  reg [{K-1}:0] x_bit_vec = 0;"]
    if not uin:
        tb_lines += [
            f"  wire [{M*12-1}:0] s_flat, c_flat;",
            f"  {mname} dut(.clk(clk), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .x_bit_vec(x_bit_vec), .s_flat(s_flat), .c_flat(c_flat));",
        ]
    else:
        tb_lines += [
            f"  wire [{M*12-1}:0] y_flat;",
            f"  {mname} dut(.clk(clk), .bit_start(bit_start), .x_bit_vec(x_bit_vec), .y_flat(y_flat));",
        ]
    tb_lines += [
        "  integer errs = 0; reg [11:0] got_sum;",
        "  initial begin",
        f'    $dumpfile("{vcd_f}");',
        "    $dumpvars(0, dut);",
        "    #50000;",
    ]
    mask_a = (1 << abits) - 1
    hex_k = (K + 3) // 4
    for t in range(T_sim):
        xv = X_sim[t]
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
            is_st = 1 if bi == abits - 1 else 0
            is_sg = 1 if (bi == abits - 1 and not uin) else 0
            tb_lines.append(
                f"    bit_start = 1'b{is_st}; bit_is_sign = 1'b{is_sg}; "
                f"x_bit_vec = {K}'h{bvec:0{hex_k}x}; #50000; clk = 1; #50000; clk = 0;"
            )
        for r in range(M):
            exp_u = int(Y_exp[t, r]) & 0xFFF
            if not uin:
                bias_u = (row_neg_cnt[r] + 16) & 0xFFF
                tb_lines.append(
                    f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias_u:03x}; "
                    f"if (got_sum !== 12'h{exp_u:03x}) errs = errs + 1;"
                )
            else:
                tb_lines.append(f"    if (y_flat[{(r+1)*12-1}:{r*12}] !== 12'h{exp_u:03x}) errs = errs + 1;")
    tb_lines += [f'    $display("POST_SYNTH_ERRS=%0d CHECKED=%0d", errs, {T_sim*M});', "    $finish;", "  end", "endmodule"]
    tb_v.write_text("\n".join(tb_lines) + "\n")

    sim_seq = WORK / "asap7_seq_behav.v"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(T1_BEHAV), str(mapped_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m_err = re.search(r"POST_SYNTH_ERRS=(\d+)", sim_out)
    errs = int(m_err.group(1)) if m_err else -1
    if errs != 0:
        raise RuntimeError(f"BIT-EXACT VERIFICATION FAILED for {mname}: {sim_out}")

    a_unit, a_zero = parse_vcd_toggles_fast(vcd_f, T_sim * abits, cycle_ps=100000)
    try:
        vcd_f.unlink()
    except OSError:
        pass

    # Real OpenROAD ASAP7 7 nm P&R!
    clk_period_ps = 1000.0
    clk_period_s = 1e-9
    io_delay_ps = 20.0
    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS) + f"\nread_liberty {T1_LIB}"
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {T1_LEF}
{read_libs_tcl}
read_verilog {mapped_v}
link_design {mname}

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay {io_delay_ps} -clock clk $non_clk_in
set_output_delay {io_delay_ps} -clock clk [all_outputs]

initialize_floorplan -utilization 50 -aspect_ratio 1.0 -core_space 2.70 -site asap7sc7p5t
source {ASAP7_TRACKS}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density 0.65
detailed_placement
set_routing_layers -signal M2-M7
global_route -congestion_iterations 40 -allow_congestion -verbose
source {ASAP7_RC}
estimate_parasitics -global_routing

puts "=== METRIC_AREA ==="
report_design_area
puts "=== METRIC_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== METRIC_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== METRIC_POWER ==="
set_power_activity -global -activity 1.0 -duty 0.5
report_power
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)

    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2", pr_out)
    active_area = float(m_area.group(1)) if m_area else 0.0
    m_dw = re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out)
    m_dh = re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out)
    m_da = re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out)
    die_w = float(m_dw.group(1)) if m_dw else 0.0
    die_h = float(m_dh.group(1)) if m_dh else 0.0
    die_area = float(m_da.group(1)) if m_da else 0.0
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)
    delay_ps = max(0.0, float(m_arr.group(1)) - io_delay_ps) if m_arr else 0.0

    pwr_sec = pr_out.split("=== METRIC_POWER ===")[-1]
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pwr_sec, re.M)
    p_int = float(m_tp.group(1)) if m_tp else 0.0
    p_sw = float(m_tp.group(2)) if m_tp else 0.0
    p_leak = float(m_tp.group(3)) if m_tp else 0.0
    e_dyn_100_pj = (p_int + p_sw) * clk_period_s * 1e12
    e_tok_unit_pj = e_dyn_100_pj * a_unit * abits
    e_unit_fj_mac = (e_tok_unit_pj * 1000.0) / info["trits"]
    seq_area_um2 = info["tspc2"] * 0.2041

    dt = time.perf_counter() - t0
    res = {
        **info,
        "n_cells": n_cells, "active_area_um2": round(active_area, 2),
        "seq_area_um2": round(seq_area_um2, 2),
        "seq_area_pct": round(100.0 * seq_area_um2 / max(1.0, active_area), 2),
        "die_area_um2": round(die_area, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_um2_per_mac": round(die_area / info["trits"], 3),
        "active_um2_per_mac": round(active_area / info["trits"], 3),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf, "delay_ps": round(delay_ps, 1),
        "leakage_uW": round(p_leak * 1e6, 3), "alpha_unit": round(a_unit, 4), "alpha_zero": round(a_zero, 4),
        "e_tok_unit_pj": round(e_tok_unit_pj, 3), "e_unit_fj_per_mac": round(e_unit_fj_mac, 3),
        "post_synth_errs": errs, "wall_s": round(dt, 1),
    }
    print(
        f"  [V3.1 DONE {dt:5.1f}s] {mname:18s} | cells={n_cells:5d} | seq={res['seq_area_pct']:4.1f}% | "
        f"die={die_w:5.1f}x{die_h:5.1f}um ({res['die_um2_per_mac']:.3f} um2/MAC) | ovf={ovf} | "
        f"dly={delay_ps:5.0f}ps | a_u={a_unit:.3f} (a_z={a_zero:.3f}) | VCD_u={e_unit_fj_mac:5.2f} fJ/MAC | errs={errs}",
        flush=True,
    )
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "asap7_seq_behav.v").write_text(SIM_SEQ_BEHAV_CODE)
    rtl_dir = WORK / "rtl"
    rtl_dir.mkdir(parents=True, exist_ok=True)

    W_w1 = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X_w1 = np.load(ROOT / "traces/L0_w1.npy")
    W_w2 = np.load(ROOT / "tiles/hmacro_L0_w2_W.npy")
    X_w2 = np.load(ROOT / "traces/L0_w2.npy")

    cfgs = [
        ("w1_v31", W_w1, X_w1, False),
        ("w1_v31_sp65", sparsify_structured(W_w1, 0.65, seed=65), X_w1, False),
        ("w2_v31", W_w2, X_w2, True),
        ("w2_v31_sp65", sparsify_structured(W_w2, 0.65, seed=65), X_w2, True),
    ]
    jobs = []
    for name, W, X, uin in cfgs:
        rv = rtl_dir / f"{name}.v"
        info = emit_v31_tile(name, W, uin, rv)
        jobs.append((info, W, X, rv))

    print("Hardening all 4 Track 1 Digital v3.1 tiles (O(1) COMP42 + INVx6 + TSPC_REG2 + w2 split-P/N zero-gate)...", flush=True)
    mat_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(harden_v31_tile, info, W, X, rv) for info, W, X, rv in jobs]
        for fut in concurrent.futures.as_completed(futs):
            mat_res.append(fut.result())
    mat_res.sort(key=lambda r: r["macro"])
    mat_map = {r["macro"]: r for r in mat_res}

    # Now assemble BOTH Track 1 v3.1 full-chip hierarchical ASAP7 7 nm P&R layouts!
    v3_blks = json.loads((ROOT / "asap7_track1_v3_blocks.json").read_text())
    nm_v3_map = {r["name"]: r for r in v3_blks["nonmatmul_v3_digital"]}
    nm_tdm4_map = {r["name"]: r for r in json.loads((ROOT / "asap7_hardened_nonmatmul_tdm4.json").read_text())}
    nm_base_map = {r["name"]: r for r in json.loads((ROOT / "asap7_hardened_nonmatmul.json").read_text())}

    merged_nm = dict(nm_tdm4_map)
    merged_nm["blk_row_rescale_32_tdm4"] = nm_v3_map["blk_row_rescale_32_v3"]
    merged_nm["blk_rmsnorm_lane32_tdm4"] = nm_v3_map["blk_rmsnorm_lane32_v3"]
    merged_nm["blk_relu2_lane32_tdm4"] = nm_v3_map["blk_relu2_lane32_v3"]
    merged_nm["blk_conv_mingru_ch16_tdm4"] = nm_v3_map["blk_conv_mingru_ch16_v3"]

    res_real = run_v2_fullchip("chip_v31_digital_2m", mat_map["w1_v31"], mat_map["w2_v31"], merged_nm, nm_base_map, n_streams_sram=8)
    res_sp65 = run_v2_fullchip("chip_v31_digital_sp65_2m", mat_map["w1_v31_sp65"], mat_map["w2_v31_sp65"], merged_nm, nm_base_map, n_streams_sram=8)

    out = {"tiles_v31": mat_res, "fullchip_v31_real_2m": res_real, "fullchip_v31_sp65_2m": res_sp65}
    (ROOT / "asap7_track1_v31_results.json").write_text(json.dumps(out, indent=2))
    print("\nALL TRACK 1 DIGITAL v3.1 TILES & FULL CHIPS DONE -> asap7_track1_v31_results.json!", flush=True)


if __name__ == "__main__":
    main()
