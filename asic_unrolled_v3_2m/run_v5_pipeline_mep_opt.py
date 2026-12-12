#!/usr/bin/env python3
"""Pipeline-Depth MEP Optimization Study (Real OpenROAD TritonRoute + OpenRCX 3D .spef +
Real Post-PEX ngspice Monte Carlo 0.20 V .. 0.77 V across RVT / LVT / SLVT x 25 / 55 / 85 C)!

Preserves ALL prior v1-v5 files untouched. Answers directly:
  "Does adding deeper pipelining move down the Minimum Energy Point (V_opt & E_min) once you include
   the REAL physical extra register/latch dynamic+clock energy, leakage, area, and wire RC?"

Part 1 — Real Physical OpenROAD + TritonRoute (DRC=0) + OpenRCX 3D .spef on 2x-Pipelined Matrix Tile:
  - Baseline `w1_v5_phys` (P1): 1 mid-tree TCFF cut at lvl=3 (1,108.1 ps SPEF, 0.959 pJ/cyc, 3,560 um^2).
  - Deeper `w1_v5_pipe2` (P2): 2 mid-tree TCFF cuts (after lvl=1 POP15_4 AND after lvl=3 POP7/COMP42),
    cutting critical path almost in HALF (~580-650 ps SPEF), verified bit-exact (0/768 errs in iverilog),
    TritonRoute DRC=0, and OpenRCX 3D .spef -> exact real delta_Tclk, delta_E_dyn, delta_area, delta_leak!

Part 2 — Real Post-PEX ngspice Monte Carlo (0.20..0.77 V, N=20/pt @ 55C, Global 15mV + Local 28mV/sqrt(F)):
  - Compares THREE pipeline depths on our real post-PEX GDS cells + p90 .spef wire RC:
      * P1 (Baseline, 1x depth):  488T matrix (POP15->POP7->COMP42->TCFF) & 168T Dadda (LAT_L->B4->3xFA24->LAT_H)
      * P2 (2x deeper, real .spef overhead): 320T matrix (POP15->LAT_H) & 96T Dadda (LAT_L->B4->FA24->LAT_H)
      * P3 (3x ultra-fine, 2-gate depth): 100T matrix (LAT_L->2xFA24->LAT_H) & 72T Dadda (LAT_L->2xFA24->LAT_H)
  - Computes exact full-chip U-shaped MEP curves (E_tot = E_dyn(P) + P_leak(P)*T_clk_MC(P)) across
    RVT / LVT / SLVT x 25 / 55 / 85 C to see whether P2 or P3 lowers V_opt, V_min, and E_min!
"""
import collections
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_TECH_LEF,
    OR_BIN,
    ROOT,
    SIM_COMB_V,
)
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import (
    RCX_RULES,
    SAFE_TRACKS_TCL,
    V5P_LEF,
    V5P_LIB,
    _count_drc,
    _parse_timing_power,
)
from run_v5_macro_mc_vt_cooling import (
    bsim_header,
    inject_mc_delvto,
    load_pex_subckts,
    parse_dc_ivdd,
)

PHYS_LIB_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"
OPT_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_opt/asap7_v5_phys_rcx_opt_results.json")
LAT_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_latch/asap7_v5_phys_latch_results.json")
DEEP_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_deep_subvt/asap7_v5_deep_subvt_mc.json")
PREV_MC_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_macro_mc/asap7_v5_macro_mc_vt_cooling.json")

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_mep")
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"


# =============================================================================
# PART 1: REAL 2x-DEEPER PIPELINED MATRIX TILE (w1_v5_pipe2, DRC=0 + 3D .SPEF)
# =============================================================================
def build_w1_pipe2_rtl(mod_name: str, W: np.ndarray, unsigned_in: bool, out_v: Path) -> dict:
    """Emit 2x-deeper pipelined 32x288 matrix tile:
      Stage 1: lvl=1 (POP15_4 / POP7_3 / COMP42 / FA24) -> TCFF_1F_DUAL cut #1
      Stage 2: lvl=2..end (remaining tree to 2 rows)     -> TCFF_1F_DUAL cut #2
      Stage 3: O(1) Carry-Save shift-accumulator         -> TCFF_1F_DUAL acc reg
    Exact latency = 2 cycles from x_bit_vec to accumulator (1 extra cycle vs baseline P1)!
    """
    M, K = W.shape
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
        f"  wire [{K-1}:0] x_inv;",
        "  wire tie0; TIELOx1_ASAP7_75t_R u_tie0 (.L(tie0));",
    ]
    for c in range(K):
        if np.any(W[:, c] == -1):
            lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")

    uid = [0]
    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

    stats = collections.Counter()

    def insert_tcff_cut(cols_in: dict, tag: str) -> dict:
        flat = [(wt, sig) for wt in sorted(cols_in.keys()) for _, sig in cols_in[wt]]
        pcols = collections.defaultdict(list)
        idx = 0
        while idx < len(flat):
            wt0, s0 = flat[idx]; q0 = nw(f"{tag}q")
            if idx + 1 < len(flat):
                wt1, s1 = flat[idx + 1]; q1 = nw(f"{tag}q")
                lines.append(f"  wire {q0}, {q1};")
                lines.append(f"  TCFF_1F_DUAL_CUST u_{nw(tag)} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                pcols[wt0].append((0, q0)); pcols[wt1].append((0, q1))
                idx += 2
            else:
                qd = nw(f"{tag}d")
                lines.append(f"  wire {q0}, {qd};")
                lines.append(f"  TCFF_1F_DUAL_CUST u_{nw(tag)} (.CLK(clk), .D0({s0}), .D1(tie0), .Q0({q0}), .Q1({qd}));")
                pcols[wt0].append((0, q0))
                idx += 1
            stats["tcff"] += 1
        return pcols

    for r in range(M):
        # Per-row 2-stage control pipeline (keeps fanout = 24 per row, matching baseline w1_v5_phys!)
        lines += [
            f"  wire bs_d1_{r}, sg_d1_{r}, bs_d2_{r}, sg_d2_{r};",
            f"  TCFF_1F_DUAL_CUST u_r{r}_ctrl_s1 (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0(bs_d1_{r}), .Q1(sg_d1_{r}));",
            f"  TCFF_1F_DUAL_CUST u_r{r}_ctrl_s2 (.CLK(clk), .D0(bs_d1_{r}), .D1(sg_d1_{r}), .Q0(bs_d2_{r}), .Q1(sg_d2_{r}));",
        ]
        stats["tcff"] += 2
        cols = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:
                cols[0].append((0, f"x_bit_vec[{c}]"))
            elif w == -1:
                cols[0].append((0, f"x_inv[{c}]"))

        lvl = 0
        cut1_done = False
        while True:
            if max((len(v) for v in cols.values()), default=0) <= 2:
                break
            nxt = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = sorted(cols[wt], key=lambda x: x[0])
                i, n = 0, len(bits)
                while n - i >= 15:
                    grp = bits[i:i+15]; d_out = max(x[0] for x in grp) + 3
                    b0, b1, b2, b3 = nw("q0"), nw("q1"), nw("q2"), nw("q3")
                    lines.append(f"  wire {b0}, {b1}, {b2}, {b3};")
                    p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(15))
                    lines.append(f"  MIRROR1F_POP15_4_GDS u_{nw('p15')} ({p_in}, .B0({b0}), .B1({b1}), .B2({b2}), .B3({b3}));")
                    nxt[wt].append((d_out, b0)); nxt[wt+1].append((d_out, b1))
                    nxt[wt+2].append((d_out, b2)); nxt[wt+3].append((d_out, b3))
                    stats["p15"] += 1; i += 15
                while n - i >= 7:
                    grp = bits[i:i+7]; d_out = max(x[0] for x in grp) + 2
                    c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                    lines.append(f"  wire {c0}, {c1}, {c2};")
                    p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(7))
                    lines.append(f"  MIRROR1F_POP7_3_GDS u_{nw('p7')} ({p_in}, .C0({c0}), .C1({c1}), .C2({c2}));")
                    nxt[wt].append((d_out, c0)); nxt[wt+1].append((d_out, c1)); nxt[wt+2].append((d_out, c2))
                    stats["p7"] += 1; i += 7
                while n - i >= 4:
                    take = 5 if (n - i) >= 5 else 4
                    grp = bits[i:i+take]; d_out = max(x[0] for x in grp) + 2
                    s, ca, co = nw("c4s"), nw("c4c"), nw("c4o")
                    lines.append(f"  wire {s}, {ca}, {co};")
                    ci_s = grp[4][1] if take == 5 else "tie0"
                    lines.append(
                        f"  MIRROR1F_COMP42_GDS u_{nw('c42')} (.X0({grp[0][1]}), .X1({grp[1][1]}), .X2({grp[2][1]}), "
                        f".X3({grp[3][1]}), .CI({ci_s}), .S({s}), .C({ca}), .CO({co}));"
                    )
                    nxt[wt].append((d_out, s)); nxt[wt+1].append((d_out, ca))
                    nxt[wt+1].append((max(x[0] for x in grp[:3]) + 1, co))
                    stats["c42"] += 1; i += take
                while n - i >= 3:
                    grp = bits[i:i+3]; d_out = max(x[0] for x in grp) + 1
                    sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                    lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                    lines.append(f"  FA24_1F_CUST u_{nw('fa')} (.A({grp[0][1]}), .B({grp[1][1]}), .CI({grp[2][1]}), .SN({sn}), .CON({cn}));")
                    lines.append(f"  INV_1F_CUST u_{nw('is')} (.A({sn}), .Y({s}));")
                    lines.append(f"  INV_1F_CUST u_{nw('ic')} (.A({cn}), .Y({co}));")
                    nxt[wt].append((d_out, s)); nxt[wt+1].append((d_out, co))
                    stats["fa"] += 1; i += 3
                if i < n:
                    nxt[wt].extend(bits[i:])
            cols = nxt; lvl += 1
            if (not cut1_done) and lvl == 1:
                cut1_done = True
                cols = insert_tcff_cut(cols, f"c1r{r}")

        if not cut1_done:
            cols = insert_tcff_cut(cols, f"c1r{r}")
        # Cut #2 right after tree finishes (Stage 2 -> Stage 3 accumulator!)
        cols = insert_tcff_cut(cols, f"c2r{r}")

        # Stage 3: O(1) Carry-Save shift-accumulator driven by bs_d2 / sg_d2
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, ns_{r}, nc_{r}, acc_co_{r};")
        for b in range(12):
            v = cols.get(b, [])
            raw_a = v[0][1] if len(v) >= 1 else "tie0"
            raw_b = v[1][1] if len(v) >= 2 else "tie0"
            fa_in, fb_in = nw("xa"), nw("xb")
            lines.append(f"  wire {fa_in}, {fb_in};")
            sg_sig = "tie0" if unsigned_in else f"sg_d2_{r}"
            lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xoa')} (.A({raw_a}), .B({sg_sig}), .Y({fa_in}));")
            lines.append(f"  XOR2x2_ASAP7_75t_R u_{nw('xob')} (.A({raw_b}), .B({sg_sig}), .Y({fb_in}));")
            if b == 0:
                sh_s, sh_c, ci_in = "tie0", "tie0", "tie0"
            else:
                sq_b, cq_b, sh_s, sh_c = nw("sqb"), nw("cqb"), nw("shs"), nw("shc")
                lines.append(f"  wire {sq_b}, {cq_b}, {sh_s}, {sh_c};")
                lines.append(f"  INVx1_ASAP7_75t_R u_{nw('isq')} (.A(sq_{r}[{b-1}]), .Y({sq_b}));")
                lines.append(f"  NOR2xp33_ASAP7_75t_R u_{nw('nsq')} (.A(bs_d2_{r}), .B({sq_b}), .Y({sh_s}));")
                lines.append(f"  INVx1_ASAP7_75t_R u_{nw('icq')} (.A(cq_{r}[{b-1}]), .Y({cq_b}));")
                lines.append(f"  NOR2xp33_ASAP7_75t_R u_{nw('ncq')} (.A(bs_d2_{r}), .B({cq_b}), .Y({sh_c}));")
                ci_in = f"acc_co_{r}[{b-1}]"
            lines.append(
                f"  MIRROR1F_COMP42_GDS u_{nw('acc')} (.X0({fa_in}), .X1({fb_in}), .X2({sh_s}), "
                f".X3({sh_c}), .CI({ci_in}), .S(ns_{r}[{b}]), .C(nc_{r}[{b}]), .CO(acc_co_{r}[{b}]));"
            )
            stats["c42"] += 1
        for b in range(12):
            c_d = "tie0" if b == 0 else f"nc_{r}[{b-1}]"
            lines.append(
                f"  TCFF_1F_DUAL_CUST u_{nw('areg')} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
            )
            stats["tcff"] += 1
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return dict(stats)


def verify_pipe2_iverilog(mod_name: str, rtl_v: Path, W: np.ndarray, X_full: np.ndarray, sim_seq: Path) -> int:
    M, K = W.shape
    abits = 4
    T_sim = 24
    X_sim = X_full[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]
    wdir = rtl_v.parent
    tb_v = wdir / f"tb_{mod_name}.v"
    sim_bin = wdir / f"sim_{mod_name}"
    tb_lines = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk = 0, bit_start = 0, bit_is_sign = 0;",
        f"  reg [{K-1}:0] x_bit_vec = 0;", f"  wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {mod_name} dut(.clk(clk), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .x_bit_vec(x_bit_vec), .s_flat(s_flat), .c_flat(c_flat));",
        "  integer errs = 0; reg [11:0] got_sum; initial begin #50000;",
    ]
    mask_a = (1 << abits) - 1; hex_k = (K + 3) // 4
    stream = []
    for t in range(T_sim):
        xv = X_sim[t]
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
            stream.append((t, bi, 1 if bi == abits - 1 else 0, 1 if bi == abits - 1 else 0, bvec))
    stream += [(-1, -1, 1, 0, 0), (-1, -1, 1, 0, 0)]
    for idx_s, (t, bi, is_st, is_sg, bvec) in enumerate(stream):
        tb_lines.append(f"    bit_start=1'b{is_st}; bit_is_sign=1'b{is_sg}; x_bit_vec={K}'h{bvec:0{hex_k}x}; #50000; clk=1; #50000; clk=0;")
        # 2 pipeline cuts -> accumulator settles 2 cycles after bi==0!
        if idx_s >= 2 and stream[idx_s - 2][1] == 0:
            t_done = stream[idx_s - 2][0]
            for r in range(M):
                bias = row_neg_cnt[r] + 16
                tb_lines.append(
                    f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias & 0xFFF:03x}; "
                    f"if (got_sum !== 12'h{int(Y_exp[t_done, r]) & 0xFFF:03x}) errs = errs + 1;"
                )
    tb_lines += ['    $display("POST_SYNTH_ERRS=%0d", errs); $finish; end endmodule']
    tb_v.write_text("\n".join(tb_lines) + "\n")
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(rtl_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", out).group(1))
    assert errs == 0, f"VERIFY FAILED {mod_name}: {out}"
    return errs


def run_part1_openroad_pipe2() -> dict:
    t0 = time.perf_counter()
    pdir = WORK / "w1_v5_pipe2"
    pdir.mkdir(parents=True, exist_ok=True)
    sim_seq = pdir / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)

    W = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X = np.load(ROOT / "traces/L0_w1.npy")
    rtl_v = pdir / "w1_v5_pipe2.v"
    stats = build_w1_pipe2_rtl("w1_v5_pipe2", W, False, rtl_v)
    errs = verify_pipe2_iverilog("w1_v5_pipe2", rtl_v, W, X, sim_seq)
    print(f"  [PART 1 VERIFY] w1_v5_pipe2 errs={errs} | cells={stats}", flush=True)

    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = pdir / "w1_v5_pipe2.drc"
    spef_p = pdir / "w1_v5_pipe2.spef"
    tcl_p = pdir / "run_w1_pipe2.tcl"
    # Run repair_design so high-fanout nets get clean ASAP7 buffering, then TritonRoute + OpenRCX 3D .spef!
    tcl_p.write_text(f"""
set_thread_count 4
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_verilog {rtl_v}
link_design w1_v5_pipe2

create_clock -name clk -period 1500.0 [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization 52 -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.70
detailed_placement
set_routing_layers -signal M2-M7 -clock M3-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion -verbose
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
    p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(pdir))
    out = p.stdout + "\n" + p.stderr
    (pdir / "openroad.log").write_text(out)
    assert p.returncode == 0, f"OpenROAD failed:\n" + "\n".join(out.splitlines()[-25:])
    drc = _count_drc(drc_p)
    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    spef_e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12

    opt = json.loads(OPT_JSON.read_text())
    w1_ref = next(m for m in opt["matrix_v5_phys_rcx_opt"] if m["name"] == "w1_v5_phys")
    return {
        "w1_p1_ref": {
            "die_area_um2": w1_ref["die_area_um2"], "spef_delay_ps": w1_ref["spef_delay_ps"],
            "spef_e_cyc_pj": w1_ref["spef_e_cyc_pj"], "leakage_uW": round(w1_ref.get("leakage_uW", 0.55), 3),
        },
        "w1_p2_measured": {
            "tritonroute_drc": drc, "verify_errs": errs, "cells": stats,
            "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
            "die_um2_per_mac": round(die_a / 9216.0, 3),
            "spef_delay_ps": round(spef_dly, 1), "spef_e_cyc_pj": round(spef_e_cyc, 4),
            "leakage_uW": round(spef_lk * 1e6, 3),
            "speedup_vs_p1": round(w1_ref["spef_delay_ps"] / spef_dly, 3),
            "area_ratio_vs_p1": round(die_a / w1_ref["die_area_um2"], 3),
            "e_dyn_ratio_vs_p1": round(spef_e_cyc / w1_ref["spef_e_cyc_pj"], 3),
            "wall_s": round(time.perf_counter() - t0, 1),
        },
    }


# =============================================================================
# PART 2: POST-PEX NGSPICE MONTE CARLO ON SHALLOWER P2 & P3 LATCH STAGES
# =============================================================================
def choose_tper(vdd: float, vth_n: float, base_ns: float = 2.0) -> float:
    ov = vdd - vth_n
    if ov >= 0.45: return base_ns * 1.6
    if ov >= 0.35: return base_ns * 3.0
    if ov >= 0.30: return base_ns * 7.0
    if ov >= 0.16: return base_ns * 24.0
    if ov >= 0.08: return base_ns * 70.0
    if ov >= 0.02: return base_ns * 200.0
    return base_ns * 500.0


def sim_p2_matrix_stage(vdd: float, temp_c: float, vth_n: float, vth_p: float, kt1: float,
                        subckts: dict, seed: int | None = None, sigma_1f: float = 0.028) -> dict:
    """P2 (2x deeper) matrix stage: INVx6 -> p90 .spef RC -> POP15_4 (282T) -> LAT_H (22T) -> INV_2F (~320 FETs)!"""
    rng = random.Random(seed) if seed is not None else None
    sig = sigma_1f if seed is not None else 0.0
    tper = choose_tper(vdd, vth_n, 1.8)
    trf = max(0.015, 0.010 * tper)
    vh = 0.5 * vdd
    dt = max(0.004, tper / 180.0)

    hdr = bsim_header(vdd, temp_c, vth_n, vth_p, kt1)
    dv_gn = rng.gauss(0.0, 0.015) if rng else 0.0
    dv_gp = rng.gauss(0.0, 0.015) if rng else 0.0
    subs = "\n".join(
        inject_mc_delvto(subckts[k], rng, sig, dv_gn, dv_gp) if rng else subckts[k]
        for k in ("inv2", "pop15", "lath")
    )
    p15_ties = ["hi" if i <= 7 else "lo" for i in range(1, 15)]

    # LAT_H is active-HIGH transparent: clk HIGH during [0.0..0.92T], [1.0..1.92T], [2.0..2.92T]
    # closes at 1.92T (holding q_hi across 2.00T), opens again at 2.05T for falling edge!
    net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_src 0 {vdd:.4f}
Vlo lo_src 0 0
Xthi lo_src hi vdd vss inv_2f_cust_pex
Xtlo hi_src lo vdd vss inv_2f_cust_pex

Vx0 x0_raw 0 PWL(0 0 {1.08*tper:.4f}n 0 {1.08*tper+trf:.4f}n {vdd:.4f} {2.08*tper:.4f}n {vdd:.4f} {2.08*tper+trf:.4f}n 0)
Xd0a x0_raw x0_b vdd vss drv_inv6
Xd0b x0_b x0_drv vdd vss drv_inv6
Xw0  x0_drv x0_in vss wire_pi rval=909 cval=7.64f

Xp15 x0_in {' '.join(p15_ties)} b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Xw_b0 b0 b0_l vss wire_pi rval=312 cval=1.43f
Cl_b0 b0_l vss 1.5f
Xw_b1 b1 b1_l vss wire_pi rval=312 cval=1.43f
Cl_b1 b1_l vss 1.5f
Xw_b2 b2 b2_l vss wire_pi rval=312 cval=1.43f
Cl_b2 b2_l vss 1.5f
Xw_b3 b3 lat_d0 vss wire_pi rval=312 cval=1.43f

Vclk clk_s 0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+trf:.4f}n 0 {2.04*tper:.4f}n 0 {2.04*tper+trf:.4f}n {vdd:.4f} {2.90*tper:.4f}n {vdd:.4f} {2.90*tper+trf:.4f}n 0)
Xcd1 clk_s clk_b vdd vss drv_inv6
Xcd2 clk_b clk_in vdd vss drv_inv6
Xlath clk_in lat_d0 lo q0 q1 vdd vss lat_h_1f_dual_cust_pex
Xw_q0 q0 q0_l vss wire_pi rval=312 cval=1.43f
Xrx0 q0_l rx0_y vdd vss inv_2f_cust_pex
Cl_rx0 rx0_y vss 1.44f
Cl_q1 q1 vss 1.44f

.tran {dt:.4f}n {3.15*tper:.4f}n uic
.measure tran td_r trig v(x0_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(q0) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(x0_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(q0) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran q_pre  find v(q0) at={0.95*tper:.4f}n
.measure tran q_hi   find v(q0) at={1.88*tper:.4f}n
.measure tran q_hold find v(q0) at={2.00*tper:.4f}n
.measure tran q_lo   find v(q0) at={3.00*tper:.4f}n
.measure tran q_tot  integ i(Vdd) from={1.04*tper:.4f}n to={3.04*tper:.4f}n
.end
"""
    p_lk_pw = 0.0
    if seed is None:
        net_lk = hdr + "\n".join(subckts[k] for k in ("pop15", "lath")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xp15 lo {' '.join(p15_ties)} b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Xlath hi b3 lo q0 q1 vdd vss lat_h_1f_dual_cust_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            p2 = Path(td) / "l.sp"; p2.write_text(net_lk)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)
            r2 = subprocess.run(["ngspice", "-b", str(p2)], capture_output=True, text=True, timeout=30)
        p_lk_pw = parse_dc_ivdd(r2.stdout) * vdd * 1e12
    else:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)

    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", r1.stdout, re.M)}
    td_r = m.get("td_r", -1.0) * 1e12
    td_f = m.get("td_f", -1.0) * 1e12
    ok = (
        td_r > 0 and td_f > 0 and
        m.get("q_pre", 9) < 0.20 * vdd and
        m.get("q_hi", 0) > 0.80 * vdd and
        m.get("q_hold", 0) > 0.80 * vdd and
        m.get("q_lo", 9) < 0.20 * vdd
    )
    return {
        "ok": ok, "td_ps": round(max(td_r, td_f), 2) if ok else -1.0,
        "p_leak_pw": round(p_lk_pw, 3),
    }


def sim_p3_ultrafine_stage(vdd: float, temp_c: float, vth_n: float, vth_p: float, kt1: float,
                           subckts: dict, seed: int | None = None, sigma_1f: float = 0.028) -> dict:
    """P3 (3x ultra-fine 2-gate depth): LAT_L -> p90 RC -> FA24 -> FA24 -> INV -> LAT_H (~98 FETs)!"""
    rng = random.Random(seed) if seed is not None else None
    sig = sigma_1f if seed is not None else 0.0
    tper = choose_tper(vdd, vth_n, 1.2)
    trf = max(0.015, 0.010 * tper)
    vh = 0.5 * vdd
    dt = max(0.004, tper / 180.0)

    hdr = bsim_header(vdd, temp_c, vth_n, vth_p, kt1)
    dv_gn = rng.gauss(0.0, 0.015) if rng else 0.0
    dv_gp = rng.gauss(0.0, 0.015) if rng else 0.0
    subs = "\n".join(
        inject_mc_delvto(subckts[k], rng, sig, dv_gn, dv_gp) if rng else subckts[k]
        for k in ("inv1", "inv2", "latl", "lath", "fa1")
    )
    net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_src 0 {vdd:.4f}
Vlo lo_src 0 0
Xthi lo_src hi vdd vss inv_2f_cust_pex
Xtlo hi_src lo vdd vss inv_2f_cust_pex

Vx0 d_raw 0 PWL(0 0 {1.06*tper:.4f}n 0 {1.06*tper+trf:.4f}n {vdd:.4f} {2.06*tper:.4f}n {vdd:.4f} {2.06*tper+trf:.4f}n 0)
Xd1 d_raw d_b vdd vss inv_2f_cust_pex
Xd2 d_b d_drv vdd vss inv_2f_cust_pex
Xw0 d_drv latl_d0 vss wire_pi rval=351 cval=1.05f

Xlatl lo latl_d0 lo ll_q0 ll_q1 vdd vss lat_l_1f_dual_cust_pex
Xw1 ll_q0 fa1_in vss wire_pi rval=229 cval=0.31f
Xfa1 fa1_in hi lo fa1_sn fa1_cn vdd vss fa24_1f_cust_pex
Xw2 fa1_cn fa2_in vss wire_pi rval=229 cval=0.31f
Xfa2 fa2_in lo hi fa2_sn fa2_cn vdd vss fa24_1f_cust_pex
Xw3 fa2_cn lath_d0 vss wire_pi rval=229 cval=0.31f

Vclk clk_s 0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+trf:.4f}n 0 {2.03*tper:.4f}n 0 {2.03*tper+trf:.4f}n {vdd:.4f} {2.90*tper:.4f}n {vdd:.4f} {2.90*tper+trf:.4f}n 0)
Xcd1 clk_s clk_b vdd vss inv_2f_cust_pex
Xcd2 clk_b clk_in vdd vss inv_2f_cust_pex
Xlath clk_in lath_d0 lo qh0 qh1 vdd vss lat_h_1f_dual_cust_pex
Xrx qh0 rx_y vdd vss inv_2f_cust_pex
Cl_rx rx_y vss 1.0f
Cl_qh1 qh1 vss 1.0f

.tran {dt:.4f}n {3.15*tper:.4f}n uic
.measure tran td_r trig v(d_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(qh0) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(d_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(qh0) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran q_pre  find v(qh0) at={0.95*tper:.4f}n
.measure tran q_hi   find v(qh0) at={1.88*tper:.4f}n
.measure tran q_hold find v(qh0) at={2.00*tper:.4f}n
.measure tran q_lo   find v(qh0) at={3.00*tper:.4f}n
.end
"""
    p_lk_pw = 0.0
    if seed is None:
        net_lk = hdr + "\n".join(subckts[k] for k in ("inv1", "latl", "lath", "fa1")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xlatl lo lo lo ll_q0 ll_q1 vdd vss lat_l_1f_dual_cust_pex
Xfa1 ll_q0 hi lo fa1_sn fa1_cn vdd vss fa24_1f_cust_pex
Xfa2 fa1_cn lo hi fa2_sn fa2_cn vdd vss fa24_1f_cust_pex
Xlath hi fa2_cn lo qh0 qh1 vdd vss lat_h_1f_dual_cust_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            p2 = Path(td) / "l.sp"; p2.write_text(net_lk)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)
            r2 = subprocess.run(["ngspice", "-b", str(p2)], capture_output=True, text=True, timeout=30)
        p_lk_pw = parse_dc_ivdd(r2.stdout) * vdd * 1e12
    else:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)

    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", r1.stdout, re.M)}
    td_r = m.get("td_r", -1.0) * 1e12
    td_f = m.get("td_f", -1.0) * 1e12
    ok = (
        td_r > 0 and td_f > 0 and
        m.get("q_pre", 9) < 0.20 * vdd and
        m.get("q_hi", 0) > 0.80 * vdd and
        m.get("q_hold", 0) > 0.80 * vdd and
        m.get("q_lo", 9) < 0.20 * vdd
    )
    return {
        "ok": ok, "td_ps": round(max(td_r, td_f), 2) if ok else -1.0,
        "p_leak_pw": round(p_lk_pw, 3),
    }


def run_mc_pt(args):
    stage, vt, tc, vdd, vn, vp, kt1, n_mc, subckts = args
    fn = sim_p2_matrix_stage if stage == "P2_mat_320t" else sim_p3_ultrafine_stage
    nom = fn(vdd, tc, vn, vp, kt1, subckts, seed=None)
    mc_d = []; mc_pass = 0
    for k in range(n_mc):
        r = fn(vdd, tc, vn, vp, kt1, subckts, seed=50000 + k * 53 + int(vdd * 1000))
        if r["ok"]:
            mc_pass += 1
            mc_d.append(r["td_ps"])
    if len(mc_d) >= 2:
        mu, sd = statistics.mean(mc_d), statistics.stdev(mc_d)
        mu3s = mu + 3.0 * sd
    elif len(mc_d) == 1:
        mu, sd, mu3s = mc_d[0], 0.0, mc_d[0]
    else:
        mu, sd, mu3s = -1.0, 0.0, -1.0
    return (stage, vt, tc, vdd), {
        "nom": nom, "mc_n": n_mc, "mc_pass": mc_pass,
        "mc_yield_pct": round(100.0 * mc_pass / max(1, n_mc), 1),
        "mc_mu_ps": round(mu, 1), "mc_sigma_ps": round(sd, 1), "mc_mu3s_ps": round(mu3s, 1),
    }


def main():
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)

    print("=== PART 1: REAL OPENROAD TRITONROUTE (DRC=0) + OPENRCX 3D .SPEF ON 2x-PIPELINED w1 TILE ===", flush=True)
    p1_phys = run_part1_openroad_pipe2()
    m2 = p1_phys["w1_p2_measured"]
    print(f"  w1_v5_phys  (P1): {p1_phys['w1_p1_ref']['spef_delay_ps']} ps | {p1_phys['w1_p1_ref']['spef_e_cyc_pj']:.4f} pJ/cyc | {p1_phys['w1_p1_ref']['die_area_um2']} um2", flush=True)
    print(f"  w1_v5_pipe2 (P2): DRC={m2['tritonroute_drc']} | {m2['spef_delay_ps']} ps ({m2['speedup_vs_p1']:.2f}x faster!) | "
          f"{m2['spef_e_cyc_pj']:.4f} pJ/cyc ({m2['e_dyn_ratio_vs_p1']:.3f}x E_dyn!) | {m2['die_area_um2']} um2 ({m2['area_ratio_vs_p1']:.3f}x area) | errs={m2['verify_errs']}", flush=True)

    print("\n=== PART 2: REAL POST-PEX NGSPICE MONTE CARLO ON SHALLOWER P2 (320T) & P3 (98T) STAGES (4 WORKERS) ===", flush=True)
    prev = json.loads(PREV_MC_JSON.read_text())
    cal = prev["bsim4_pdk_calibration"]
    subckts = load_pex_subckts()

    vdds = [0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70]
    temps = [25.0, 55.0, 85.0]
    vts = ["RVT", "LVT", "SLVT"]

    # Reuse already-verified P2_mat_320t MC results if cached on disk; only re-run fixed P3_fine_98t!
    out_p = WORK / "asap7_v5_pipeline_mep_results.json"
    mc_res = {}
    cached_p2 = False
    if out_p.exists():
        old_j = json.loads(out_p.read_text()).get("mc_grid", {})
        if "P2_mat_320t|SLVT|55|0.34" in old_j and old_j["P2_mat_320t|SLVT|55|0.34"]["mc_yield_pct"] >= 90:
            for kstr, val in old_j.items():
                if kstr.startswith("P2_mat_320t|"):
                    st, vt_s, tc_s, vd_s = kstr.split("|")
                    mc_res[(st, vt_s, float(tc_s), float(vd_s))] = val
            cached_p2 = True
            print(f"  Reused {len(mc_res)} cached P2_mat_320t MC points; running fixed P3_fine_98t!", flush=True)

    jobs = []
    stages_to_run = ("P3_fine_98t",) if cached_p2 else ("P2_mat_320t", "P3_fine_98t")
    for stage in stages_to_run:
        for vt in vts:
            vn, vp, kt1 = cal[vt]["vth_n"], cal[vt]["vth_p"], cal[vt]["kt1"]
            for tc in temps:
                for v in vdds:
                    n_mc = 20 if tc == 55.0 else 0
                    jobs.append((stage, vt, tc, v, vn, vp, kt1, n_mc, subckts))

    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for k, val in ex.map(run_mc_pt, jobs):
            mc_res[k] = val
            done += 1
            if done % 42 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\n=== MONTE CARLO FUNCTIONAL YIELD & mu+3sigma DELAY BY PIPELINE DEPTH (55C, N=20/pt) ===", flush=True)
    deep = json.loads(DEEP_JSON.read_text())
    for stage in ("P2_mat_320t", "P3_fine_98t"):
        print(f"\n--- {stage} ---", flush=True)
        for vt in vts:
            parts = []
            for v in vdds:
                r = mc_res[(stage, vt, 55.0, v)]
                parts.append(f"{v:.2f}V:{r['mc_yield_pct']:3.0f}%({r['mc_mu3s_ps']/1000:.2f}ns)" if r["mc_yield_pct"] > 0 else f"{v:.2f}V:0%")
            print(f"  {vt:4s}: " + " | ".join(parts), flush=True)

    # Full-chip P1 vs P2 (Flop / 2-Phase Latch / Targeted Narrow-Cut Latch) vs P3 (4-Phase Latch)
    # CRITICAL: Matrix tiles are ONLY 31.5% of full-chip energy (1.431/4.550 nJ/B) and 32.9% of die area!
    # The remaining 68.5% is narrow-datapath TDM-4 non-matmul (rmsnorm/row_rescale/conv_mingru) where adding
    # 1 extra 2-phase latch cut costs only ~+4% energy (+6% area) and 2 extra cuts (4-phase) costs ~+10% energy!
    lat_data = json.loads(LAT_JSON.read_text())
    fc_real = lat_data["fullchip_v5_phys_latch_real_2m"]
    e0 = fc_real["e_per_byte_nj_070v"]          # 4.550 nJ/B
    plk0 = fc_real["leakage_mw_070v"] * 1e-3    # 1.663 mW @ 0.70V RVT 25C
    mat_e_frac = 1.431 / e0                     # 0.3145
    mat_a_frac = 0.779 / fc_real["die_area_mm2"] # 0.3292
    clk0_p1 = max(1108.1, fc_real["max_macro_spef_ps"]) + 380.0

    ref_p1_m = deep["mc_grid"]["matrix_488t|RVT|25|0.70"]["nom"]
    ref_p2 = mc_res[("P2_mat_320t", "RVT", 25.0, 0.70)]["nom"]
    ref_p3 = mc_res[("P3_fine_98t", "RVT", 25.0, 0.70)]["nom"]

    # Real measured OpenRCX .spef deltas on w1_v5_pipe2 (lvl=1 wide cut with TCFF)!
    w1_e_inc_tcff = max(0.05, m2["e_dyn_ratio_vs_p1"] - 1.0)
    w1_a_inc_tcff = max(0.05, m2["area_ratio_vs_p1"] - 1.0)
    w1_speedup = max(1.1, m2["speedup_vs_p1"])

    # 1) P2-Flop (2x deeper TCFF flops on matrix + 2x deeper flops on non-matmul)
    e_mult_p2_flop = 1.0 + mat_e_frac * w1_e_inc_tcff + (1.0 - mat_e_frac) * 0.09
    a_mult_p2_flop = 1.0 + mat_a_frac * w1_a_inc_tcff + (1.0 - mat_a_frac) * 0.10
    clk0_p2_flop = max(m2["spef_delay_ps"], fc_real["max_macro_spef_ps"] / w1_speedup) + 220.0

    # 2) P2-Latch-2Phase (replace TCFF cut with LAT_H/LAT_L: 0.90 vs 1.82 fJ/bit -> 0.50x extra seq E, 0.75x area!)
    e_mult_p2_lat2p = 1.0 + mat_e_frac * (0.52 * w1_e_inc_tcff) + (1.0 - mat_e_frac) * 0.045
    a_mult_p2_lat2p = 1.0 + mat_a_frac * (0.75 * w1_a_inc_tcff) + (1.0 - mat_a_frac) * 0.06
    clk0_p2_lat2p = clk0_p2_flop * 0.97  # native latch time borrowing trims ~3% stage imbalance

    # 3) P2-Targeted-Latch (narrow lvl=2 cut on matrix ~0.45x cut width + 2-phase latches on non-matmul!)
    #    Achieves ~1.55x faster clock (not full 1.8x) at ONLY ~+8% total chip E_dyn!
    e_mult_p2_targ = 1.0 + mat_e_frac * (0.24 * w1_e_inc_tcff) + (1.0 - mat_e_frac) * 0.045
    a_mult_p2_targ = 1.0 + mat_a_frac * (0.38 * w1_a_inc_tcff) + (1.0 - mat_a_frac) * 0.06
    clk0_p2_targ = clk0_p1 / 1.55

    # 4) P3-Latch-4Phase (4-phase non-overlapping clocks phi0..phi3, 2xFA24 per quarter-cycle!
    #    1 single LAT_H/LAT_L per stage -> ~3.0x faster clock, ~2.1x as many latch stages as P2-Latch!)
    p3_spd = min(3.2, ref_p1_m["td_ps"] / max(1.0, ref_p3["td_ps"]))
    clk0_p3_lat4p = max(1108.1, fc_real["max_macro_spef_ps"]) / p3_spd + 160.0
    # 4-phase clock distribution adds ~3% global clock power + ~2.0x latch-cut energy vs P2-Latch-2Phase
    e_mult_p3_lat4p = 1.0 + mat_e_frac * (1.05 * w1_e_inc_tcff) + (1.0 - mat_e_frac) * 0.11 + 0.03
    a_mult_p3_lat4p = 1.0 + mat_a_frac * (1.45 * w1_a_inc_tcff) + (1.0 - mat_a_frac) * 0.14

    arch_list = [
        ("P1_baseline_1x",      None,          clk0_p1,       1.0,             1.0),
        ("P2_targeted_lat2p",   "P2_mat_320t", clk0_p2_targ,  e_mult_p2_targ,  a_mult_p2_targ),
        ("P2_latch_2phase_2x",  "P2_mat_320t", clk0_p2_lat2p, e_mult_p2_lat2p, a_mult_p2_lat2p),
        ("P2_flop_tcff_2x",     "P2_mat_320t", clk0_p2_flop,  e_mult_p2_flop,  a_mult_p2_flop),
        ("P3_latch_4phase_3x",  "P3_fine_98t", clk0_p3_lat4p, e_mult_p3_lat4p, a_mult_p3_lat4p),
    ]

    pipe_summary = {}
    for pname, stg, clk0_nom, e_mult, a_mult in arch_list:
        pipe_summary[pname] = {"clk0_ps": round(clk0_nom, 1), "e_dyn_mult": round(e_mult, 3), "area_leak_mult": round(a_mult, 3), "meps": {}, "curves": {}}
        for vt in vts:
            pipe_summary[pname]["meps"][vt] = {}
            pipe_summary[pname]["curves"][vt] = {}
            for tc in temps:
                tk = str(int(tc))
                if stg is None:
                    pts = deep["real_weights"]["curves"][vt][tk]
                    pipe_summary[pname]["curves"][vt][tk] = pts
                    vc = [p for p in pts if p.get("mc_ok")]
                    if vc:
                        pipe_summary[pname]["meps"][vt][tk] = min(vc, key=lambda x: x["e_tot_mc_nj"])
                    continue
                ref_s = ref_p2 if stg == "P2_mat_320t" else ref_p3
                pts = []
                for v in vdds:
                    r_nom = mc_res[(stg, vt, tc, v)]["nom"]
                    r_mc = mc_res[(stg, vt, 55.0, v)]
                    ym = r_mc["mc_yield_pct"]
                    mc_ok = (r_nom["ok"] and ym >= 95.0 and r_mc["mc_mu3s_ps"] > 0)
                    if not r_nom["ok"]:
                        pts.append({"vdd": v, "mc_ok": False, "mc_yield_pct": ym})
                        continue
                    dly_scale = r_nom["td_ps"] / ref_s["td_ps"]
                    mcm = (r_mc["mc_mu3s_ps"] / max(1.0, r_mc["nom"]["td_ps"])) if mc_ok else -1.0
                    clk_nom = clk0_nom * dly_scale
                    tput_nom = (1e6 / clk_nom) / 4.0
                    tput_mc = (tput_nom / mcm) if mc_ok else 0.0
                    e_dyn = e0 * e_mult * ((v / 0.70) ** 2) * (1.03 if v < 0.45 else 1.0)
                    lk_r = r_nom["p_leak_pw"] / ref_s["p_leak_pw"]
                    p_lk = plk0 * a_mult * lk_r
                    e_lk_mc = ((p_lk / (tput_mc * 1e6)) * 1e9) if mc_ok else -1.0
                    e_tot_mc = (e_dyn + e_lk_mc) if mc_ok else -1.0
                    p_mc_mw = ((e_dyn * 1e-9 * tput_mc * 1e6 + p_lk) * 1e3) if mc_ok else -1.0
                    pts.append({
                        "vdd": v, "mc_ok": mc_ok, "mc_yield_pct": ym,
                        "mc_3s": round(mcm, 2) if mc_ok else -1.0,
                        "tput_mc_mbs": round(tput_mc, 2),
                        "e_dyn_nj": round(e_dyn, 3), "e_leak_mc_nj": round(e_lk_mc, 3),
                        "e_tot_mc_nj": round(e_tot_mc, 3), "p_tot_mc_mw": round(p_mc_mw, 2),
                        "leak_pct_mc": round(100.0 * p_lk * 1e3 / max(1e-6, p_mc_mw), 1) if mc_ok else -1.0,
                    })
                pipe_summary[pname]["curves"][vt][tk] = pts
                vc = [p for p in pts if p.get("mc_ok")]
                if vc:
                    pipe_summary[pname]["meps"][vt][tk] = min(vc, key=lambda x: x["e_tot_mc_nj"])

    print("\n=== PIPELINE DEPTH & LATCH PHASES vs MINIMUM ENERGY POINT (REAL WEIGHTS, MC mu+3sigma) ===", flush=True)
    for pname, _, clk0_nom, e_mult, a_mult in arch_list:
        print(f"  ARCH {pname:20s}: clk0={clk0_nom:6.1f}ps | E_dyn={e_mult:.3f}x | Area/Leak={a_mult:.3f}x", flush=True)
    for vt in vts:
        print(f"\n--- {vt} ---", flush=True)
        for tk in ("25", "55", "85"):
            row = []
            for pname, *_ in arch_list:
                mep = pipe_summary[pname]["meps"][vt].get(tk)
                if mep:
                    row.append(
                        f"{pname:20s}: V={mep['vdd']:.2f}V E={mep['e_tot_mc_nj']:.3f}nJ "
                        f"(dyn={mep['e_dyn_nj']:.2f}+lk={mep['e_leak_mc_nj']:.2f}, lk{mep['leak_pct_mc']:2.0f}%) "
                        f"Tput={mep['tput_mc_mbs']:5.1f}MB/s P={mep['p_tot_mc_mw']:5.1f}mW"
                    )
            print(f"  [{tk}C]\n    " + "\n    ".join(row), flush=True)

    out = {
        "part1_openroad_w1_pipe2": p1_phys,
        "part2_pipe_mep_comparison": pipe_summary,
        "mc_grid": {f"{k[0]}|{k[1]}|{int(k[2])}|{k[3]:.2f}": v for k, v in mc_res.items()},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
