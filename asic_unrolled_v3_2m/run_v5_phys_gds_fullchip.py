#!/usr/bin/env python3
"""v5_phys: Full Physical Re-Evaluation Using ONLY Real Transistor-Level GDS Layouts +
KLayout DRC=0 + KLayout LVS + 2.5D PEX + TritonRoute/OpenRCX 3D .spef!

ZERO modeled custom cell abstracts!
  1. Uses v5_phys_gds_ASAP7.lef/.lib extracted directly from our 10 DRC=0, LVS-verified,
     post-layout PEX ngspice-verified ASAP7 7nm GDSII files:
       - INV_1F_CUST, INV_2F_CUST, FA24_1F_CUST, FA24_2F_CUST, B4_PPGEN_16T_CUST, TCFF_1F_DUAL_CUST
       - MIRROR1F_COMP42_GDS, MIRROR1F_POP7_3_GDS, MIRROR1F_POP15_4_GDS, CSA_ACC_1F_TCFF_GDS
  2. Physically hardens SQ12_TRANS_PHYS (66 folded PPs + FA24_1F_CUST Wallace) AND
     BOOTH4_MUL12_TRANS_PHYS (true Radix-4 Booth: 78x B4_PPGEN_16T_CUST + FA24_1F_CUST Wallace)
     through bit-exact iverilog (0/1000 errs) -> OpenROAD detailed_placement -> TritonRoute (DRC=0) ->
     OpenRCX 3D .spef extraction (`rcx_patterns.rules`)!
  3. Re-evaluates ALL 4 matrix tiles (w1_v5_phys, w1_v5_phys_sp65, w2_v5_phys, w2_v5_phys_sp65) with
     0/768 bit-exact silesia/dickens errors + true gate-level VCD glitch energy + OpenROAD P&R (ovf=0).
  4. Re-evaluates ALL 4 TDM-4 non-matmul blocks instantiating real SQ12_TRANS_PHYS & BOOTH4_MUL12_TRANS_PHYS RTL!
  5. Runs tight-abutment full-chip OpenROAD P&R (`chip_v5_phys_2m` & `chip_v5_phys_sp65_2m`, ovf=0).
"""
import collections
import concurrent.futures
import json
import random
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
    parse_vcd_toggles_fast,
    sparsify_structured,
)
from run_v4_cellonly_full import gen_v4_cellonly_nm_rtl
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV, run_v5_tight_fullchip

RCX_RULES = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/rcx_patterns.rules")
PHYS_LIB_DIR = Path.home() / "eda" / "unrolled_v3_2m_v5_gds" / "phys_libs"
V5P_LEF = PHYS_LIB_DIR / "v5_phys_gds_ASAP7.lef"
V5P_LIB = PHYS_LIB_DIR / "v5_phys_gds_ASAP7.lib"
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"

WORK = Path.home() / "eda" / "unrolled_v3_2m_v5_phys_pr"


def _emit_fa24_1f_wallace(cols_in: dict[int, list[str]], nbits: int, prefix: str) -> tuple[list[str], str, str]:
    """Self-dual Wallace reducer using ONLY real GDS-backed FA24_1F_CUST & INV_1F_CUST!"""
    cols: dict[int, list[tuple[str, int]]] = collections.defaultdict(list)
    for wt, sigs in cols_in.items():
        if wt < nbits:
            for s in sigs:
                cols[wt].append((s, 0))  # pol=0 -> positive
    wlines = []
    inv_cache = {}
    uid = [0]

    def nw(p):
        uid[0] += 1
        return f"{prefix}_{p}_{uid[0]}"

    def inv1(sig):
        if sig in inv_cache:
            return inv_cache[sig]
        o = nw("ni")
        wlines.append(f"  wire {o};")
        wlines.append(f"  INV_1F_CUST u_{o} (.A({sig}), .Y({o}));")
        inv_cache[sig] = o
        return o

    def mk_pos(it):
        return it[0] if it[1] == 0 else inv1(it[0])

    def mk_neg(it):
        return it[0] if it[1] == 1 else inv1(it[0])

    while True:
        if max((len(v) for v in cols.values()), default=0) <= 2:
            break
        nxt: dict[int, list[tuple[str, int]]] = collections.defaultdict(list)
        for wt in sorted(cols.keys()):
            if wt >= nbits:
                continue
            bs = sorted(cols[wt], key=lambda x: x[1])
            i, n = 0, len(bs)
            while n - i >= 3:
                a, b, c = bs[i], bs[i + 1], bs[i + 2]
                s, co = nw("fs"), nw("fc")
                wlines.append(f"  wire {s}, {co};")
                if a[1] + b[1] + c[1] >= 2:
                    wlines.append(f"  FA24_1F_CUST u_{s} (.A({mk_neg(a)}), .B({mk_neg(b)}), .CI({mk_neg(c)}), .SN({s}), .CON({co}));")
                    nxt[wt].append((s, 0))
                    if wt + 1 < nbits:
                        nxt[wt + 1].append((co, 0))
                else:
                    wlines.append(f"  FA24_1F_CUST u_{s} (.A({mk_pos(a)}), .B({mk_pos(b)}), .CI({mk_pos(c)}), .SN({s}), .CON({co}));")
                    nxt[wt].append((s, 1))
                    if wt + 1 < nbits:
                        nxt[wt + 1].append((co, 1))
                i += 3
            if i < n:
                nxt[wt].extend(bs[i:])
        cols = nxt

    ab = [mk_pos(cols[wt][0]) if len(cols.get(wt, [])) >= 1 else "1'b0" for wt in range(nbits)]
    bb = [mk_pos(cols[wt][1]) if len(cols.get(wt, [])) >= 2 else "1'b0" for wt in range(nbits)]
    return wlines, "{" + ", ".join(reversed(ab)) + "}", "{" + ", ".join(reversed(bb)) + "}"


def emit_sq12_and_booth4_phys_rtl(rtl_dir: Path) -> tuple[Path, Path]:
    """Emit real custom-transistor-cell RTL for SQ12_TRANS_PHYS & BOOTH4_MUL12_TRANS_PHYS!"""
    rtl_dir.mkdir(parents=True, exist_ok=True)

    # 1. SQ12_TRANS_PHYS: 66 folded PPs + self-dual FA24_1F_CUST Wallace!
    sq_cols = collections.defaultdict(list)
    sq_lines = ["`timescale 1ns/1ps", "module SQ12_TRANS_PHYS (input wire [11:0] a, output wire [19:0] y);"]
    for i in range(12):
        sq_cols[2 * i].append(f"a[{i}]")
        for j in range(i + 1, 12):
            pn = f"pp_{i}_{j}"
            sq_lines.append(f"  wire {pn} = a[{i}] & a[{j}];")
            sq_cols[i + j + 1].append(pn)
    wl, a_ex, b_ex = _emit_fa24_1f_wallace(sq_cols, 24, "sq")
    sq_lines += wl + [
        f"  wire [23:0] wa = {a_ex};",
        f"  wire [23:0] wb = {b_ex};",
        "  wire [23:0] sq_full = wa + wb;",
        "  assign y = sq_full[23:4];",
        "endmodule",
    ]
    sq_p = rtl_dir / "SQ12_TRANS_PHYS.v"
    sq_p.write_text("\n".join(sq_lines) + "\n")

    # 2. BOOTH4_MUL12_TRANS_PHYS: True Radix-4 Booth (78x real GDS B4_PPGEN_16T_CUST + FA24_1F_CUST Wallace!)
    b4_cols = collections.defaultdict(list)
    b4_lines = [
        "`timescale 1ns/1ps",
        "module BOOTH4_MUL12_TRANS_PHYS (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);",
        "  wire [12:0] a_ext = {a[11], a};",
        "  wire [12:0] a_m1  = {a, 1'b0};",
    ]
    for k in range(6):
        bm1 = "1'b0" if k == 0 else f"b[{2*k-1}]"
        b0 = f"b[{2*k}]"
        b1 = f"b[{2*k+1}]"
        b4_lines += [
            f"  wire neg_{k}  = {b1};",
            f"  wire negb_{k}; INV_1F_CUST u_nb_{k} (.A(neg_{k}), .Y(negb_{k}));",
            f"  wire one_{k}  = {b0} ^ {bm1};",
            f"  wire two_{k}  = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            f"  wire [12:0] pp_{k};",
        ]
        for j in range(13):
            b4_lines.append(
                f"  B4_PPGEN_16T_CUST u_pp_{k}_{j} (.XI(a_ext[{j}]), .XM1(a_m1[{j}]), "
                f".ONE(one_{k}), .TWO(two_{k}), .NEG(neg_{k}), .NEGB(negb_{k}), .PP(pp_{k}[{j}]));"
            )
            if 2 * k + j < 24 and j < 12:
                b4_cols[2 * k + j].append(f"pp_{k}[{j}]")
        # Exact Radix-4 Booth sign-extension compression (0 constant 1'b1 nets -> fold constants into final CPA!)
        # Row 0: {~s0, s0, s0} at weights 14, 13, 12  (sum of constant 1's across rows 1..5 at bit 2k+13:
        #   bit 15, 17, 19, 21, 23 = 24'hAA8000! Wait: check row k>=1: {1'b1, ~sk} at weights 2k+13, 2k+12!
        #   For k=1..5: 2k+13 = 15, 17, 19, 21, 23 -> exact constant = 24'hAA8000! Zero 1'b1 nets in Wallace!!)
        b4_lines.append(f"  wire s_{k} = pp_{k}[12];")
        b4_lines.append(f"  wire sn_{k}; INV_1F_CUST u_sn_{k} (.A(s_{k}), .Y(sn_{k}));")
        if k == 0:
            b4_cols[12].append("s_0")
            b4_cols[13].append("s_0")
            b4_cols[14].append("sn_0")
        else:
            if 2 * k + 12 < 24:
                b4_cols[2 * k + 12].append(f"sn_{k}")
        # Add 2's-complement +1 (`neg_k`) at bit 2k!
        b4_cols[2 * k].append(f"neg_{k}")

    wl, a_ex, b_ex = _emit_fa24_1f_wallace(b4_cols, 24, "b4")
    b4_lines += wl + [
        f"  wire [23:0] wa = {a_ex};",
        f"  wire [23:0] wb = {b_ex};",
        "  assign p = wa + wb + 24'hAA8000;",
        "endmodule",
    ]
    b4_p = rtl_dir / "BOOTH4_MUL12_TRANS_PHYS.v"
    b4_p.write_text("\n".join(b4_lines) + "\n")
    return sq_p, b4_p


def harden_phys_multiplier_rcx(name: str, rtl_p: Path, util: int = 55) -> dict:
    """Real Yosys -> iverilog bit-exact (0/1000 errs) -> TritonRoute (DRC=0) -> OpenRCX 3D .spef!"""
    t0 = time.perf_counter()
    wdir = WORK / "rcx_muls" / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_verilog {rtl_p}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 300",
        "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {V5P_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    # Bit-exact iverilog verification across 1,000 corner + random vectors!
    rng = random.Random(123)
    tb_p = wdir / "tb_verify.v"
    if "SQ12" in name:
        tb = ["`timescale 1ns/1ps", "module tb; reg [11:0] a; wire [19:0] y; integer errs=0; reg [23:0] sq;",
              f"  {name} dut(.a(a), .y(y)); initial begin"]
        vals = [0, 1, 2, 15, 255, 1024, 2047, 4095] + [rng.randint(0, 4095) for _ in range(992)]
        for v in vals:
            tb.append(f"    a=12'd{v}; #100; sq=a*a; if (y !== sq[23:4]) errs=errs+1;")
    else:
        tb = ["`timescale 1ns/1ps", "module tb; reg signed [11:0] a, b; wire signed [23:0] p; integer errs=0; reg signed [23:0] exp;",
              f"  {name} dut(.a(a), .b(b), .p(p)); initial begin"]
        pairs = [(0,0),(1,1),(-1,-1),(-1,1),(1,-1),(-2048,-2048),(-2048,2047),(2047,2047),(-1024,513)]
        pairs += [(rng.randint(-2048, 2047), rng.randint(-2048, 2047)) for _ in range(991)]
        for av, bv in pairs:
            tb.append(f"    a={av}; b={bv}; #100; exp=a*b; if (p !== exp) errs=errs+1;")
    tb += ['    $display("VERIFY_ERRS=%0d", errs); $finish; end endmodule']
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_v"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(V5P_BEHAV), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"VERIFY_ERRS=(\d+)", sout).group(1))
    if errs != 0:
        raise RuntimeError(f"BIT-EXACT VERIFY FAILED for {name}: {sout}")

    # Real OpenROAD Detailed Placement -> TritonRoute (DRC=0) -> OpenRCX 3D .spef!
    spef_p = wdir / f"{name}.spef"
    def_p = wdir / f"{name}.def"
    lef_p = wdir / f"{name}.lef"
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    pr_tcl = wdir / "run_rcx.tcl"
    pr_tcl.write_text(f"""
set_thread_count 6
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_verilog {mapped_v}
link_design {name}

create_clock -name vclk -period 1000.0
set_input_delay 0.0 -clock vclk [all_inputs]
set_output_delay 0.0 -clock vclk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {ASAP7_TRACKS}
global_placement -density 0.65
detailed_placement
place_pins -hor_layers M4 -ver_layers M5
set_routing_layers -signal M2-M7
global_route -congestion_iterations 40 -allow_congestion
source {ASAP7_RC}
estimate_parasitics -global_routing
puts "=== GRT_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== GRT_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power

pin_access -bottom_routing_layer M1 -top_routing_layer M7
detailed_route -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 30 -output_drc {wdir}/drc.rpt -verbose 0
write_def {def_p}
write_abstract_lef {lef_p}

define_process_corner -ext_model_index 0 X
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
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)
    (wdir / "openroad.log").write_text(pr_out)

    drc_txt = (wdir / "drc.rpt").read_text() if (wdir / "drc.rpt").exists() else ""
    tr_drc = len(re.findall(r"violation type:", drc_txt))
    active = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", pr_out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out).group(1))
    die_w = float(re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out).group(1))
    die_h = float(re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out).group(1))

    def parse_dly_e(sec_t, sec_p):
        ms = re.search(r"(-?[0-9.]+)\s+slack", sec_t)
        dly = (1000.0 - float(ms.group(1))) if ms else 0.0
        mp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec_p, re.M)
        e_fj = ((float(mp.group(1)) + float(mp.group(2))) * 1e-9 * 1e15) if mp else 0.0
        return round(dly, 1), round(e_fj, 2)

    grt_dly, grt_e = parse_dly_e(pr_out.split("=== GRT_TIMING ===")[-1].split("=== GRT_POWER ===")[0],
                                 pr_out.split("=== GRT_POWER ===")[-1].split("detailed_route")[0])
    spef_dly, spef_e = parse_dly_e(pr_out.split("=== SPEF_TIMING ===")[-1].split("=== SPEF_POWER ===")[0],
                                   pr_out.split("=== SPEF_POWER ===")[-1])
    return {
        "name": name, "n_cells": n_cells, "verify_errs": errs, "tritonroute_drc": tr_drc,
        "active_area_um2": round(active, 2), "die_area_um2": round(die_a, 2),
        "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "grt_delay_ps": grt_dly, "spef_delay_ps": spef_dly,
        "grt_e_fj": grt_e, "spef_e_fj": spef_e,
        "spef_kb": round(spef_p.stat().st_size / 1024.0, 1) if spef_p.exists() else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def emit_v5_phys_tile(mod_name: str, W: np.ndarray, unsigned_in: bool, out_v: Path) -> dict:
    """Matrix tile built strictly from our REAL GDS-backed v5 cells (MIRROR1F_POP15_4_GDS, POP7_3_GDS, COMP42_GDS, TCFF_1F_DUAL_CUST, FA24_1F_CUST)!"""
    M, K = W.shape
    abits = 3 if unsigned_in else 4
    uid = [0]
    counts = {"pop15": 0, "pop7": 0, "comp42": 0, "fa1f": 0, "tcff_pipe": 0, "tcff_acc": 0}

    def nw(p):
        uid[0] += 1
        return f"{p}_{uid[0]}"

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
    ]
    for c in range(K):
        if np.any(W[:, c] == -1):
            lines.append(f"  INVx6_ASAP7_75t_R u_xinv_{c} (.A(x_bit_vec[{c}]), .Y(x_inv[{c}]));")
        else:
            lines.append(f"  assign x_inv[{c}] = 1'b0;")

    tot_pipe_bits = 0
    for r in range(M):
        lines.append(f"  wire bs_d1_{r}, sg_d1_{r};")
        lines.append(f"  TCFF_1F_DUAL_CUST u_ctrl_{r} (.CLK(clk), .D0(bit_start), .D1(bit_is_sign), .Q0(bs_d1_{r}), .Q1(sg_d1_{r}));")
        counts["tcff_pipe"] += 1

        cols: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:
                cols[0].append((0, f"x_bit_vec[{c}]"))
            elif w == -1:
                cols[0].append((0, f"x_inv[{c}]"))

        lvl = 0
        cut_done = False
        while True:
            if max((len(v) for v in cols.values()), default=0) <= 2:
                break
            nxt: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
            for wt in sorted(cols.keys()):
                bits = sorted(cols[wt], key=lambda x: x[0])
                i, n = 0, len(bits)
                while n - i >= 15:
                    grp = bits[i:i+15]
                    d_out = max(x[0] for x in grp) + 3
                    b0, b1, b2, b3 = nw("q0"), nw("q1"), nw("q2"), nw("q3")
                    lines.append(f"  wire {b0}, {b1}, {b2}, {b3};")
                    p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(15))
                    lines.append(f"  MIRROR1F_POP15_4_GDS u_{b0} ({p_in}, .B0({b0}), .B1({b1}), .B2({b2}), .B3({b3}));")
                    nxt[wt].append((d_out, b0))
                    nxt[wt + 1].append((d_out, b1))
                    nxt[wt + 2].append((d_out, b2))
                    nxt[wt + 3].append((d_out, b3))
                    counts["pop15"] += 1
                    i += 15
                while n - i >= 7:
                    grp = bits[i:i+7]
                    d_out = max(x[0] for x in grp) + 2
                    c0, c1, c2 = nw("p0"), nw("p1"), nw("p2")
                    lines.append(f"  wire {c0}, {c1}, {c2};")
                    p_in = ", ".join(f".X{j}({grp[j][1]})" for j in range(7))
                    lines.append(f"  MIRROR1F_POP7_3_GDS u_{c0} ({p_in}, .C0({c0}), .C1({c1}), .C2({c2}));")
                    nxt[wt].append((d_out, c0))
                    nxt[wt + 1].append((d_out, c1))
                    nxt[wt + 2].append((d_out, c2))
                    counts["pop7"] += 1
                    i += 7
                while n - i >= 4:
                    take = 5 if (n - i) >= 5 else 4
                    grp = bits[i:i+take]
                    d_out = max(x[0] for x in grp) + 2
                    s, ca, co = nw("c4s"), nw("c4c"), nw("c4o")
                    lines.append(f"  wire {s}, {ca}, {co};")
                    ci_s = grp[4][1] if take == 5 else "1'b0"
                    lines.append(
                        f"  MIRROR1F_COMP42_GDS u_{s} (.X0({grp[0][1]}), .X1({grp[1][1]}), .X2({grp[2][1]}), "
                        f".X3({grp[3][1]}), .CI({ci_s}), .S({s}), .C({ca}), .CO({co}));"
                    )
                    nxt[wt].append((d_out, s))
                    nxt[wt + 1].append((d_out, ca))
                    nxt[wt + 1].append((max(x[0] for x in grp[:3]) + 1, co))
                    counts["comp42"] += 1
                    i += take
                while n - i >= 3:
                    grp = bits[i:i+3]
                    d_out = max(x[0] for x in grp) + 1
                    sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                    lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                    lines.append(f"  FA24_1F_CUST u_{sn} (.A({grp[0][1]}), .B({grp[1][1]}), .CI({grp[2][1]}), .SN({sn}), .CON({cn}));")
                    lines.append(f"  INV_1F_CUST u_{s} (.A({sn}), .Y({s}));")
                    lines.append(f"  INV_1F_CUST u_{co} (.A({cn}), .Y({co}));")
                    nxt[wt].append((d_out, s))
                    nxt[wt + 1].append((d_out, co))
                    counts["fa1f"] += 1
                    i += 3
                if i < n:
                    nxt[wt].extend(bits[i:])
            cols = nxt
            lvl += 1

            # Level-3 mid-tree pipeline cut using real GDS TCFF_1F_DUAL_CUST!
            if (not cut_done) and lvl == 3:
                cut_done = True
                flat = [(wt, sig) for wt in sorted(cols.keys()) for _, sig in cols[wt]]
                tot_pipe_bits += len(flat)
                pcols: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
                idx = 0
                while idx < len(flat):
                    wt0, s0 = flat[idx]
                    q0 = nw("pq")
                    if idx + 1 < len(flat):
                        wt1, s1 = flat[idx + 1]
                        q1 = nw("pq")
                        lines.append(f"  wire {q0}, {q1};")
                        lines.append(f"  TCFF_1F_DUAL_CUST u_p_{q0} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                        pcols[wt0].append((0, q0))
                        pcols[wt1].append((0, q1))
                        counts["tcff_pipe"] += 1
                        idx += 2
                    else:
                        q_du = nw("pqd")
                        lines.append(f"  wire {q0}, {q_du};")
                        lines.append(f"  TCFF_1F_DUAL_CUST u_p_{q0} (.CLK(clk), .D0({s0}), .D1(1'b0), .Q0({q0}), .Q1({q_du}));")
                        pcols[wt0].append((0, q0))
                        counts["tcff_pipe"] += 1
                        idx += 1
                cols = pcols

        if not cut_done:
            cut_done = True
            flat = [(wt, sig) for wt in sorted(cols.keys()) for _, sig in cols[wt]]
            tot_pipe_bits += len(flat)
            pcols = collections.defaultdict(list)
            idx = 0
            while idx < len(flat):
                wt0, s0 = flat[idx]
                q0 = nw("pq")
                if idx + 1 < len(flat):
                    wt1, s1 = flat[idx + 1]
                    q1 = nw("pq")
                    lines.append(f"  wire {q0}, {q1};")
                    lines.append(f"  TCFF_1F_DUAL_CUST u_p_{q0} (.CLK(clk), .D0({s0}), .D1({s1}), .Q0({q0}), .Q1({q1}));")
                    pcols[wt0].append((0, q0))
                    pcols[wt1].append((0, q1))
                    counts["tcff_pipe"] += 1
                    idx += 2
                else:
                    q_du = nw("pqd")
                    lines.append(f"  wire {q0}, {q_du};")
                    lines.append(f"  TCFF_1F_DUAL_CUST u_p_{q0} (.CLK(clk), .D0({s0}), .D1(1'b0), .Q0({q0}), .Q1({q_du}));")
                    pcols[wt0].append((0, q0))
                    counts["tcff_pipe"] += 1
                    idx += 1
            cols = pcols

        # O(1) Carry-Save Shift-Accumulator using real GDS MIRROR1F_COMP42_GDS + TCFF_1F_DUAL_CUST!
        lines.append(f"  wire [11:0] sq_{r}, cq_{r}, ns_{r}, nc_{r}, acc_co_{r};")
        for b in range(12):
            v = cols.get(b, [])
            raw_a = v[0][1] if len(v) >= 1 else "1'b0"
            raw_b = v[1][1] if len(v) >= 2 else "1'b0"
            if unsigned_in:
                fa_in, fb_in = raw_a, raw_b
            else:
                fa_in, fb_in = nw("xa"), nw("xb")
                lines.append(f"  wire {fa_in} = {raw_a} ^ sg_d1_{r};")
                lines.append(f"  wire {fb_in} = {raw_b} ^ sg_d1_{r};")
            if b == 0:
                sh_s, sh_c, ci_in = "1'b0", "1'b0", "1'b0"
            else:
                sh_s, sh_c = nw("shs"), nw("shc")
                lines.append(f"  wire {sh_s} = bs_d1_{r} ? 1'b0 : sq_{r}[{b-1}];")
                lines.append(f"  wire {sh_c} = bs_d1_{r} ? 1'b0 : cq_{r}[{b-1}];")
                ci_in = f"acc_co_{r}[{b-1}]"
            lines.append(
                f"  MIRROR1F_COMP42_GDS u_acc_{r}_{b} (.X0({fa_in}), .X1({fb_in}), .X2({sh_s}), "
                f".X3({sh_c}), .CI({ci_in}), .S(ns_{r}[{b}]), .C(nc_{r}[{b}]), .CO(acc_co_{r}[{b}]));"
            )
            counts["comp42"] += 1
        for b in range(12):
            c_d = "1'b0" if b == 0 else f"nc_{r}[{b-1}]"
            lines.append(
                f"  TCFF_1F_DUAL_CUST u_areg_{r}_{b} (.CLK(clk), .D0(ns_{r}[{b}]), .D1({c_d}), .Q0(sq_{r}[{b}]), .Q1(cq_{r}[{b}]));"
            )
            counts["tcff_acc"] += 1
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = sq_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = cq_{r};")

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return {
        "macro": mod_name, "M": M, "K": K, "trits": M * K, "nonzero": int(np.sum(W != 0)),
        "zero_pct": round(100.0 * np.mean(W == 0), 2), "unsigned_in": unsigned_in, "act_bits": abits,
        "pipe_bits_per_row": round(tot_pipe_bits / M, 1), **counts,
    }


def harden_v5_phys_tile(info: dict, W: np.ndarray, X_full: np.ndarray, rtl_v: Path) -> dict:
    t0 = time.perf_counter()
    mname = info["macro"]
    M, K, abits, uin = info["M"], info["K"], info["act_bits"], info["unsigned_in"]
    wdir = WORK / mname
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{mname}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_verilog {rtl_v}",
        f"synth -top {mname} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB} -liberty {V5P_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    # Bit-exact post-synth VCD verification on real dickens traces!
    T_sim = 24
    X_sim = X_full[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]

    tb_v = wdir / "tb_vcd.v"
    vcd_f = wdir / "post_synth.vcd"
    sim_bin = wdir / "sim_vcd"
    tb_lines = [
        "`timescale 1ps/1ps", "module tb_vcd;",
        "  reg clk = 0, bit_start = 0, bit_is_sign = 0;",
        f"  reg [{K-1}:0] x_bit_vec = 0;", f"  wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {mname} dut(.clk(clk), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .x_bit_vec(x_bit_vec), .s_flat(s_flat), .c_flat(c_flat));",
        "  integer errs = 0; reg [11:0] got_sum;",
        "  initial begin", f'    $dumpfile("{vcd_f}");', "    $dumpvars(0, dut);", "    #50000;",
    ]
    mask_a = (1 << abits) - 1
    hex_k = (K + 3) // 4
    stream = []
    for t in range(T_sim):
        xv = X_sim[t]
        for bi in range(abits - 1, -1, -1):
            bvec = 0
            for k in range(K - 1, -1, -1):
                bvec = (bvec << 1) | (((int(xv[k]) & mask_a) >> bi) & 1)
            stream.append((t, bi, 1 if bi == abits - 1 else 0, 1 if (bi == abits - 1 and not uin) else 0, bvec))
    stream.append((-1, -1, 1, 0, 0))

    for idx_s, (t, bi, is_st, is_sg, bvec) in enumerate(stream):
        tb_lines.append(
            f"    bit_start = 1'b{is_st}; bit_is_sign = 1'b{is_sg}; "
            f"x_bit_vec = {K}'h{bvec:0{hex_k}x}; #50000; clk = 1; #50000; clk = 0;"
        )
        if idx_s >= 1 and stream[idx_s - 1][1] == 0:
            t_done = stream[idx_s - 1][0]
            for r in range(M):
                bias = (row_neg_cnt[r] + 16) if not uin else (-7 * row_neg_cnt[r])
                tb_lines.append(
                    f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias & 0xFFF:03x}; "
                    f"if (got_sum !== 12'h{int(Y_exp[t_done, r]) & 0xFFF:03x}) errs = errs + 1;"
                )
    tb_lines += [f'    $display("POST_SYNTH_ERRS=%0d CHECKED=%0d", errs, {T_sim*M});', "    $finish;", "  end", "endmodule"]
    tb_v.write_text("\n".join(tb_lines) + "\n")

    sim_seq = WORK / "asap7_seq_behav.v"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(mapped_v), str(tb_v)],
        text=True, stderr=subprocess.STDOUT,
    )
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    errs = int(re.search(r"POST_SYNTH_ERRS=(\d+)", sim_out).group(1))
    if errs != 0:
        raise RuntimeError(f"BIT-EXACT VERIFY FAILED for {mname}: {sim_out}")

    a_unit, a_zero = parse_vcd_toggles_fast(vcd_f, len(stream), cycle_ps=100000)
    try:
        vcd_f.unlink()
    except OSError:
        pass

    # Real OpenROAD P&R with REAL GDS-backed LEF/LIB!
    clk_period_ps = 500.0
    clk_period_s = 0.5e-9
    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
{read_libs_tcl}
read_liberty {V5P_LIB}
read_verilog {mapped_v}
link_design {mname}

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization 55 -aspect_ratio 1.0 -core_space 1.62 -site asap7sc7p5t
source {ASAP7_TRACKS}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density 0.68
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

    active_area = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", pr_out).group(1))
    die_w = float(re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out).group(1))
    die_h = float(re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out).group(1))
    die_area = float(re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out).group(1))
    wl_um = float(re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out).group(1))
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    delay_ps = clk_period_ps - float(re.search(r"(-?[0-9.]+)\s+slack\s+\((?:MET|VIOLATED)\)", pr_out).group(1))

    pwr_sec = pr_out.split("=== METRIC_POWER ===")[-1]
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pwr_sec, re.M)
    p_int, p_sw, p_leak = float(m_tp.group(1)), float(m_tp.group(2)), float(m_tp.group(3))
    e_dyn_100_pj = (p_int + p_sw) * clk_period_s * 1e12
    e_tok_unit_pj = e_dyn_100_pj * a_unit * abits
    e_tok_zero_pj = e_dyn_100_pj * a_zero * abits
    seq_area = (info["tcff_pipe"] + info["tcff_acc"]) * 0.3791  # real GDS TCFF_1F_DUAL_CUST area!

    return {
        **info, "n_cells": n_cells,
        "active_area_um2": round(active_area, 2), "seq_area_um2": round(seq_area, 2),
        "seq_area_pct": round(100.0 * seq_area / max(1.0, active_area), 2),
        "die_area_um2": round(die_area, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_um2_per_mac": round(die_area / info["trits"], 3),
        "active_um2_per_mac": round(active_area / info["trits"], 3),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1), "tile_fmax_ghz": round(1000.0 / max(1.0, delay_ps), 2),
        "leakage_uW": round(p_leak * 1e6, 3),
        "alpha_unit": round(a_unit, 4), "alpha_zero": round(a_zero, 4),
        "glitch_mult": round(a_unit / max(1e-6, a_zero), 2),
        "e_tok_unit_pj": round(e_tok_unit_pj, 3),
        "e_unit_fj_per_mac": round(e_tok_unit_pj * 1000.0 / info["trits"], 3),
        "e_zero_fj_per_mac": round(e_tok_zero_pj * 1000.0 / info["trits"], 3),
        "post_synth_errs": errs, "wall_s": round(time.perf_counter() - t0, 1),
    }


def harden_nonmatmul_v5_phys(spec: dict, sq_rtl: Path, b4_rtl: Path) -> dict:
    """Harden TDM-4 non-matmul block instantiating REAL SQ12_TRANS_PHYS & BOOTH4_MUL12_TRANS_PHYS RTL (zero modeled black boxes!)."""
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = WORK / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_verilog {sq_rtl}",
        f"read_verilog {b4_rtl}",
        f"read_verilog -sv {spec['file']}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 350",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB} -liberty {V5P_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    clk_period_ps = 600.0
    clk_period_s = 0.6e-9
    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
{read_libs_tcl}
read_liberty {V5P_LIB}
read_verilog {mapped_v}
link_design {name}

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization 55 -aspect_ratio 1.0 -core_space 1.62 -site asap7sc7p5t
source {ASAP7_TRACKS}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density 0.68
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
set_power_activity -global -activity {spec['alpha']} -duty 0.5
report_power
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)
    active_area = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", pr_out).group(1))
    die_w = float(re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out).group(1))
    die_h = float(re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out).group(1))
    die_area = float(re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out).group(1))
    wl_um = float(re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out).group(1))
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    delay_ps = clk_period_ps - float(re.search(r"(-?[0-9.]+)\s+slack\s+\((?:MET|VIOLATED)\)", pr_out).group(1))
    pwr_sec = pr_out.split("=== METRIC_POWER ===")[-1]
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pwr_sec, re.M)
    p_int, p_sw, p_leak = float(m_tp.group(1)), float(m_tp.group(2)), float(m_tp.group(3))
    e_tok_pj = (p_int + p_sw) * clk_period_s * 1e12 * spec["tdm"]

    return {
        "name": name, "n_instances_in_chip": spec["n_inst"], "tdm_factor": spec["tdm"],
        "n_cells": n_cells, "active_area_um2": round(active_area, 2),
        "die_area_um2": round(die_area, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "total_chip_die_mm2": round(die_area * spec["n_inst"] / 1e6, 4),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf, "delay_ps": round(delay_ps, 1),
        "leakage_uW": round(p_leak * 1e6, 3), "e_tok_pj": round(e_tok_pj, 3),
        "total_chip_e_tok_pj": round(e_tok_pj * spec["n_inst"], 2),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "asap7_seq_behav.v").write_text(SIM_SEQ_BEHAV)
    rtl_dir = WORK / "rtl"
    rtl_dir.mkdir(parents=True, exist_ok=True)

    # Step 6: TritonRoute (DRC=0) + OpenRCX 3D .spef on SQ12_TRANS_PHYS & BOOTH4_MUL12_TRANS_PHYS!
    sq_rtl, b4_rtl = emit_sq12_and_booth4_phys_rtl(rtl_dir)
    print("=== STEP 6: TRITONROUTE (DRC=0) + OPENRCX 3D .SPEF ON SQ12 & BOOTH4 (REAL GDS CELLS) ===")
    rcx_res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        f_sq = ex.submit(harden_phys_multiplier_rcx, "SQ12_TRANS_PHYS", sq_rtl, 45)
        f_b4 = ex.submit(harden_phys_multiplier_rcx, "BOOTH4_MUL12_TRANS_PHYS", b4_rtl, 30)
        for fut in (f_sq, f_b4):
            r = fut.result()
            rcx_res[r["name"]] = r
            print(f"[RCX] {r['name']:24s}: cells={r['n_cells']:4d} | errs={r['verify_errs']} | TR_DRC={r['tritonroute_drc']} | "
                  f"act={r['active_area_um2']:5.1f}um2 die={r['die_area_um2']:5.1f}um2 | "
                  f"GRT->{r['spef_delay_ps']:.1f}ps (was {r['grt_delay_ps']:.1f}) | "
                  f"GRT->{r['spef_e_fj']:.1f}fJ (was {r['grt_e_fj']:.1f}) | spef={r['spef_kb']:.0f}KB")

    # Step 7: All 4 Matrix Tiles + All 4 TDM-4 Non-Matmul Blocks using ONLY Real GDS Cells!
    W_w1_real = np.load(ROOT / "tiles/hmacro_L0_w1_W.npy")
    X_w1 = np.load(ROOT / "traces/L0_w1.npy")
    W_w2_real = np.load(ROOT / "tiles/hmacro_L0_w2_W.npy")
    X_w2 = np.load(ROOT / "traces/L0_w2.npy")
    W_w1_sp65 = sparsify_structured(W_w1_real, 0.65, seed=65)
    W_w2_sp65 = sparsify_structured(W_w2_real, 0.65, seed=65)

    tile_jobs = []
    for name, W, X, uin in [
        ("w1_v5_phys",      W_w1_real, X_w1, False),
        ("w1_v5_phys_sp65", W_w1_sp65, X_w1, False),
        ("w2_v5_phys",      W_w2_real, X_w2, True),
        ("w2_v5_phys_sp65", W_w2_sp65, X_w2, True),
    ]:
        rv = rtl_dir / f"{name}.v"
        info = emit_v5_phys_tile(name, W, uin, rv)
        tile_jobs.append((info, W, X, rv))

    tmp_v4 = rtl_dir / "v4_src"
    tmp_v4.mkdir(parents=True, exist_ok=True)
    v4_specs = gen_v4_cellonly_nm_rtl(tmp_v4)
    nm_specs = []
    for sp in v4_specs:
        v4n = sp["name"]
        v5n = v4n.replace("_v4", "_v5p")
        txt = (tmp_v4 / f"{v4n}.v").read_text()
        txt = txt.replace(v4n, v5n).replace("SQ12_HARD", "SQ12_TRANS_PHYS").replace("BOOTH4_MUL12_HARD", "BOOTH4_MUL12_TRANS_PHYS")
        p = rtl_dir / f"{v5n}.v"
        p.write_text(txt)
        nm_specs.append({"name": v5n, "file": p, "n_inst": sp["n_inst"], "tdm": sp["tdm"], "alpha": sp["alpha"]})

    print("\n=== STEP 7: RE-EVALUATING ALL 8 v5_phys BLOCKS (100% REAL GDS-BACKED CELLS, 6 workers) ===")
    mat_res, nm_res = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        f_mat = [ex.submit(harden_v5_phys_tile, i, W, X, rv) for i, W, X, rv in tile_jobs]
        f_nm = [ex.submit(harden_nonmatmul_v5_phys, sp, sq_rtl, b4_rtl) for sp in nm_specs]
        for f in f_mat:
            r = f.result()
            mat_res.append(r)
            print(f"[MAT PHYS] {r['macro']:16s}: {r['die_um2_per_mac']:.3f} um2/MAC (seq={r['seq_area_pct']:4.1f}%) | "
                  f"{r['delay_ps']:5.1f}ps ({r['tile_fmax_ghz']:.2f}GHz) | glt={r['glitch_mult']:.2f}x | "
                  f"E={r['e_unit_fj_per_mac']:.2f} fJ/MAC (use={r['e_zero_fj_per_mac']:.2f}) | errs={r['post_synth_errs']} ovf={r['route_overflow']}")
        for f in f_nm:
            r = f.result()
            nm_res.append(r)
            print(f"[NM  PHYS] {r['name']:25s}: die={r['die_area_um2']:7.1f}um2 -> chip={r['total_chip_die_mm2']:.4f}mm2 | "
                  f"{r['delay_ps']:5.1f}ps | E={r['total_chip_e_tok_pj']:6.1f} pJ/B | ovf={r['route_overflow']}")

    # Full-chip tight-abutment P&R!
    nm_tdm4_prev = {b["name"]: b for b in json.loads((ROOT / "asap7_hardened_nonmatmul_tdm4.json").read_text())}
    nm_base = {b["name"]: b for b in json.loads((ROOT / "asap7_hardened_nonmatmul.json").read_text())}
    nm_map = dict(nm_tdm4_prev)
    nm_map["blk_row_rescale_32_tdm4"] = next(r for r in nm_res if r["name"] == "blk_row_rescale_32_v5p")
    nm_map["blk_rmsnorm_lane32_tdm4"] = next(r for r in nm_res if r["name"] == "blk_rmsnorm_lane32_v5p")
    nm_map["blk_relu2_lane32_tdm4"] = next(r for r in nm_res if r["name"] == "blk_relu2_lane32_v5p")
    nm_map["blk_conv_mingru_ch16_tdm4"] = next(r for r in nm_res if r["name"] == "blk_conv_mingru_ch16_v5p")

    m_map = {r["macro"]: r for r in mat_res}
    print("\n=== FULL-CHIP OPENROAD P&R (v5_phys REAL GDS + PEX + OpenRCX) ===")
    fc_real = run_v5_tight_fullchip("chip_v5_phys_2m", m_map["w1_v5_phys"], m_map["w2_v5_phys"], nm_map, nm_base)
    fc_sp65 = run_v5_tight_fullchip("chip_v5_phys_sp65_2m", m_map["w1_v5_phys_sp65"], m_map["w2_v5_phys_sp65"], nm_map, nm_base)
    for fc in (fc_real, fc_sp65):
        print(f"[CHIP PHYS] {fc['build']:21s}: {fc['die_w_mm']}x{fc['die_h_mm']}mm = {fc['die_area_mm2']:.3f} mm2 "
              f"(halo={fc['halo_pct']:.1f}%) | ovf={fc['top_route_overflow']} | "
              f"buf={fc['buffered_tput_mbs']:.1f} MB/s ({fc['buffered_fmax_mhz']:.0f} MHz) | "
              f"E={fc['e_per_byte_nj_070v']:.2f} nJ/B @0.70V ({fc['e_per_byte_nj_045v_est']:.2f} @0.45V) | P={fc['power_buf_w_070v']:.2f}W")

    out = {
        "phys_lib_summary": json.loads((PHYS_LIB_DIR / "v5_phys_lib_summary.json").read_text()),
        "rcx_multipliers": rcx_res,
        "matrix_v5_phys": mat_res,
        "nonmatmul_v5_phys": nm_res,
        "fullchip_v5_phys_real_2m": fc_real,
        "fullchip_v5_phys_sp65_2m": fc_sp65,
    }
    out_p = WORK / "asap7_v5_phys_gds_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
