#!/usr/bin/env python3
"""Experiment 2 (Mission #3): Low-Voltage Adder Architectures + Carry-Save Fusion across w1 -> blk_row_rescale!

Part A — Standalone 12-bit & 24-bit Adder Architectural Shootout (0/1000 iverilog errs + DRC=0 + OpenRCX 3D .spef):
  1. add12_abc_ks              : Yosys/ABC parallel-prefix (Kogge-Stone-style, -D 150) + LAT_H
  2. add12_fa24_rca            : 1-stage self-dual FA24_1F_CUST ripple-carry (ZERO carry-chain inverters!)
  3. add12_fa24_skew_6_6_lat   : Bit-skewed pipelined 6+6 FA24_1F RCA (ONLY 1 carry latch between halves!)
  4. add12_fa24_skew_4_4_4_lat : Bit-skewed pipelined 4+4+4 FA24_1F RCA (ONLY 2 carry latches!)
  5. add24_abc_ks              : 24-bit Yosys/ABC parallel-prefix (-D 200) + LAT_H
  6. add24_fa24_skew_8_8_8_lat : 24-bit bit-skewed pipelined 8+8+8 FA24_1F RCA (ONLY 2 carry latches!)

Part B — Carry-Save Fusion w1 -> blk_row_rescale_32 (0/200 bit-exact vs blk_row_rescale_32_v4 + DRC=0 + 3D .spef):
  1. blk_row_rescale_v6_csa_skew : FA24_1F CSA (s+c+bias) + bit-skewed 6+6 FA24_1F RCA + shared Booth-4 (act_scale*g)
                                   + split BOOTH4_MUL12 (Dadda -> LAT -> FA24_1F 12+12 RCA) in pure 2-phase latches!
  2. blk_row_rescale_v6_deep_444 : Deeper balanced 2.5-cycle 2-phase latch pipeline (4+4+4 FA24 RCA + split BOOTH4)
                                   targeting ~500 ps to match w1_stag_p2!
  3. blk_row_rescale_v6_csbooth  : True Carry-Save Booth-4 fusion (keeps s+c+bias in (S', C') with exact mod-2^12
                                   sign-correction term -(cout12+acc11)*(rs<<12) into unified Booth-4 Dadda tree!)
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

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_COMB_LIB,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_SEQ_LIB,
    ASAP7_TECH_LEF,
    OR_BIN,
    ROOT,
    SIM_COMB_V,
)
from gen_and_harden_nonmatmul_tdm4 import MEM_DIR, read_mem_unsigned
from run_v4_cellonly_full import gen_v4_cellonly_nm_rtl
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import (
    RCX_RULES,
    SAFE_TRACKS_TCL,
    V5P_LEF,
    V5P_LIB,
    _count_drc,
    _parse_timing_power,
)
from run_v5_phys_timing_area_opt import _emit_fa24_1f_dadda

PHYS_LIB_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"
LAT_LEF = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lef"
LAT_LIB = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lib"
LAT_BEHAV = PHYS_LIB_DIR / "v5_phys_latch_ASAP7_behav.v"

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/exp2_adders_rr")
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"


# =============================================================================
# HELPER: SELF-DUAL FA24_1F RIPPLE-CARRY ADDER CHUNK (ZERO CARRY INVERTERS!)
# =============================================================================
def emit_latch_bus(lines: list[str], cell_type: str, prefix: str, d_bits: list[str], q_bits: list[str]) -> int:
    assert len(d_bits) == len(q_bits)
    n_cells = 0
    i = 0
    while i < len(d_bits):
        if i + 1 < len(d_bits):
            lines.append(
                f"  {cell_type} u_{prefix}_{i} (.CLK(clk), .D0({d_bits[i]}), .D1({d_bits[i+1]}), .Q0({q_bits[i]}), .Q1({q_bits[i+1]}));"
            )
            i += 2
        else:
            du = f"{prefix}_du_{i}"
            lines.append(f"  wire {du};")
            lines.append(
                f"  {cell_type} u_{prefix}_{i} (.CLK(clk), .D0({d_bits[i]}), .D1(1'b0), .Q0({q_bits[i]}), .Q1({du}));"
            )
            i += 1
        n_cells += 1
    return n_cells


def emit_selfdual_fa24_rca_chunk(
    lines: list[str],
    prefix: str,
    a_bits: list[str],
    b_bits: list[str],
    cin_sig: str,
    cin_pol: int,  # 0 = positive carry in, 1 = inverted carry in (~cin)
) -> tuple[list[str], str, int]:
    """Emit self-dual FA24_1F_CUST ripple-carry chunk with ZERO inverters on the carry chain!
    Even local step (pol==0): FA24(a, b, c) -> (sn, cn), s = INV_1F(sn), next carry is cn (pol=1).
    Odd  local step (pol==1): FA24(~a, ~b, cn) -> (s, c), next carry is c (pol=0) [~a,~b computed off critical path!].
    Returns (sum_bits_pos, cout_sig, cout_pol).
    """
    assert len(a_bits) == len(b_bits)
    s_out = []
    c_sig, c_pol = cin_sig, cin_pol
    for k, (ab, bb) in enumerate(zip(a_bits, b_bits)):
        if c_pol == 0:
            sn, cn, sp = f"{prefix}_sn_{k}", f"{prefix}_cn_{k}", f"{prefix}_s_{k}"
            lines.append(f"  wire {sn}, {cn}, {sp};")
            lines.append(f"  FA24_1F_CUST u_{prefix}_fa_{k} (.A({ab}), .B({bb}), .CI({c_sig}), .SN({sn}), .CON({cn}));")
            lines.append(f"  INV_1F_CUST  u_{prefix}_si_{k} (.A({sn}), .Y({sp}));")
            s_out.append(sp)
            c_sig, c_pol = cn, 1
        else:
            an, bn, sp, cp = f"{prefix}_an_{k}", f"{prefix}_bn_{k}", f"{prefix}_s_{k}", f"{prefix}_cp_{k}"
            lines.append(f"  wire {an}, {bn}, {sp}, {cp};")
            lines.append(f"  INV_1F_CUST  u_{prefix}_ai_{k} (.A({ab}), .Y({an}));")
            lines.append(f"  INV_1F_CUST  u_{prefix}_bi_{k} (.A({bb}), .Y({bn}));")
            lines.append(f"  FA24_1F_CUST u_{prefix}_fa_{k} (.A({an}), .B({bn}), .CI({c_sig}), .SN({sp}), .CON({cp}));")
            s_out.append(sp)
            c_sig, c_pol = cp, 0
    return s_out, c_sig, c_pol


# =============================================================================
# PART A: STANDALONE LOW-VOLTAGE ADDER ARCHITECTURES (12-BIT & 24-BIT)
# =============================================================================
def gen_standalone_adders(rtl_dir: Path) -> list[dict]:
    rtl_dir.mkdir(parents=True, exist_ok=True)
    specs = []

    # 1. add12_abc_ks (behavioral a+b -> Yosys/ABC parallel-prefix)
    for nbits, abc_d in [(12, 150), (24, 200)]:
        nm = f"add{nbits}_abc_ks"
        lines = [
            "`timescale 1ns/1ps",
            f"module {nm} (input wire clk, input wire [{nbits-1}:0] a, input wire [{nbits-1}:0] b, output wire [{nbits-1}:0] s);",
            f"  wire [{nbits-1}:0] sum_c = a + b;",
        ]
        emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "outl", [f"sum_c[{i}]" for i in range(nbits)], [f"s[{i}]" for i in range(nbits)])
        lines.append("endmodule")
        p = rtl_dir / f"{nm}.v"
        p.write_text("\n".join(lines) + "\n")
        specs.append({"name": nm, "nbits": nbits, "abc_d": abc_d, "file": p, "skew_chunks": [nbits], "n_lat_stages": 1})

    # 2. add12_fa24_rca (1-stage self-dual FA24_1F ripple-carry)
    nm = "add12_fa24_rca"
    lines = [
        "`timescale 1ns/1ps",
        f"module {nm} (input wire clk, input wire [11:0] a, input wire [11:0] b, output wire [11:0] s);",
    ]
    sb, _, _ = emit_selfdual_fa24_rca_chunk(lines, "r0", [f"a[{i}]" for i in range(12)], [f"b[{i}]" for i in range(12)], "1'b0", 0)
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "outl", sb, [f"s[{i}]" for i in range(12)])
    lines.append("endmodule")
    p = rtl_dir / f"{nm}.v"
    p.write_text("\n".join(lines) + "\n")
    specs.append({"name": nm, "nbits": 12, "abc_d": 300, "file": p, "skew_chunks": [12], "n_lat_stages": 1})

    # 3. Bit-skewed pipelined FA24_1F RCAs: 6+6 (1 carry latch!), 4+4+4 (2 carry latches!), and 24-bit 8+8+8 (2 carry latches!)
    # Note: In a bit-skewed datapath, chunk k's inputs a_k, b_k arrive skewed by k half-cycles (2-phase LAT_L/LAT_H),
    # so ONLY the 1-bit carry crosses between chunks! (Zero input/output deskew latches inside the adder!)
    # We verify bit-exactness with bit-skewed input/output timing in iverilog!
    for nm, nbits, chunks in [
        ("add12_fa24_skew_6_6_lat", 12, [6, 6]),
        ("add12_fa24_skew_4_4_4_lat", 12, [4, 4, 4]),
        ("add24_fa24_skew_8_8_8_lat", 24, [8, 8, 8]),
    ]:
        lines = [
            "`timescale 1ns/1ps",
            f"module {nm} (input wire clk, input wire [{nbits-1}:0] a, input wire [{nbits-1}:0] b, output wire [{nbits-1}:0] s);",
        ]
        c_sig, c_pol = "1'b0", 0
        bit_off = 0
        # Alternating 2-phase latches per chunk: chunk 0 -> LAT_L, chunk 1 -> LAT_H, chunk 2 -> LAT_L!
        lat_types = ["LAT_L_1F_DUAL_CUST", "LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST"]
        for ci, cw in enumerate(chunks):
            ab = [f"a[{bit_off+k}]" for k in range(cw)]
            bb = [f"b[{bit_off+k}]" for k in range(cw)]
            sb, cout_s, cout_p = emit_selfdual_fa24_rca_chunk(lines, f"c{ci}", ab, bb, c_sig, c_pol)
            d_bus = list(sb)
            q_bus = [f"s[{bit_off+k}]" for k in range(cw)]
            if ci + 1 < len(chunks):
                cq = f"c_lat_{ci}"
                lines.append(f"  wire {cq};")
                d_bus.append(cout_s)
                q_bus.append(cq)
                c_sig, c_pol = cq, cout_p
            emit_latch_bus(lines, lat_types[ci], f"l{ci}", d_bus, q_bus)
            bit_off += cw
        lines.append("endmodule")
        p = rtl_dir / f"{nm}.v"
        p.write_text("\n".join(lines) + "\n")
        specs.append({"name": nm, "nbits": nbits, "abc_d": 300, "file": p, "skew_chunks": chunks, "n_lat_stages": len(chunks)})

    return specs


def run_standalone_adder(sp: dict) -> dict:
    t0 = time.perf_counter()
    nm = sp["name"]
    nbits = sp["nbits"]
    chunks = sp["skew_chunks"]
    wdir = WORK / "adders" / nm
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{nm}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_liberty -lib {LAT_LIB}",
        f"read_verilog {sp['file']}",
        f"synth -top {nm} -flatten",
        "opt_clean",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D {sp['abc_d']}",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {V5P_LIB} -liberty {LAT_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])

    # Bit-exact iverilog verification (500 random pairs, accounting for half-cycle bit-skew per chunk!)
    rng = random.Random(42 + nbits)
    N_VEC = 400
    A_v = [rng.getrandbits(nbits) for _ in range(N_VEC)] + [0, 0, 0, 0]
    B_v = [rng.getrandbits(nbits) for _ in range(N_VEC)] + [0, 0, 0, 0]
    S_v = [(a + b) & ((1 << nbits) - 1) for a, b in zip(A_v, B_v)]

    tb = [
        "`timescale 1ps/1ps", "module tb;",
        f"  reg clk=0; reg [{nbits-1}:0] a=0, b=0; wire [{nbits-1}:0] s; integer errs=0; integer checks=0;",
        f"  {nm} dut(.clk(clk), .a(a), .b(b), .s(s)); initial begin #20000;",
    ]
    # Half-cycle schedule:
    #   Chunk 0 (LAT_L, open clk=0): inputs driven right after posedge (clk=1), output sampled right after posedge (clk=1) of NEXT cycle!
    #   Chunk 1 (LAT_H, open clk=1): inputs driven right after negedge (clk=0), output sampled right after negedge (clk=0) of NEXT half-cycle!
    #   Chunk 2 (LAT_L, open clk=0): inputs driven right after posedge (clk=1), output sampled right after posedge (clk=1) of NEXT cycle!
    # Specifically for vector idx v:
    #   At cycle v, clk=1: drive chunk0(v), chunk2(v-1) [if 3 chunks]; sample chunk0(v-1) & chunk2(v-2)!
    #   At cycle v, clk=0: drive chunk1(v); sample chunk1(v-1)!
    n_ch = len(chunks)
    offs = []
    o = 0
    for cw in chunks:
        offs.append((o, cw))
        o += cw

    for cyc in range(N_VEC + 2):
        tb.append("    clk=1; #2000;")
        # Sample even chunks (captured on LAT_L which just closed at posedge clk!)
        for ci in range(0, n_ch, 2):
            v_done = cyc - 1 - (ci // 2)
            if 0 <= v_done < N_VEC:
                lo, cw = offs[ci]
                exp = (S_v[v_done] >> lo) & ((1 << cw) - 1)
                tb.append(f"    checks=checks+1; if (s[{lo+cw-1}:{lo}] !== {cw}'h{exp:x}) errs=errs+1;")
        tb.append("    #3000;")
        # Drive even chunks for this cycle!
        for ci in range(0, n_ch, 2):
            v_drv = cyc - (ci // 2)
            lo, cw = offs[ci]
            av = (A_v[v_drv] >> lo) & ((1 << cw) - 1) if 0 <= v_drv < len(A_v) else 0
            bv = (B_v[v_drv] >> lo) & ((1 << cw) - 1) if 0 <= v_drv < len(B_v) else 0
            tb.append(f"    a[{lo+cw-1}:{lo}]={cw}'h{av:x}; b[{lo+cw-1}:{lo}]={cw}'h{bv:x};")
        tb.append("    #45000; clk=0; #2000;")
        # Sample odd chunks (captured on LAT_H which just closed at negedge clk!)
        for ci in range(1, n_ch, 2):
            v_done = cyc - 1 - (ci // 2)
            if 0 <= v_done < N_VEC:
                lo, cw = offs[ci]
                exp = (S_v[v_done] >> lo) & ((1 << cw) - 1)
                tb.append(f"    checks=checks+1; if (s[{lo+cw-1}:{lo}] !== {cw}'h{exp:x}) errs=errs+1;")
        tb.append("    #3000;")
        # Drive odd chunks for this cycle!
        for ci in range(1, n_ch, 2):
            v_drv = cyc - (ci // 2)
            lo, cw = offs[ci]
            av = (A_v[v_drv] >> lo) & ((1 << cw) - 1) if 0 <= v_drv < len(A_v) else 0
            bv = (B_v[v_drv] >> lo) & ((1 << cw) - 1) if 0 <= v_drv < len(B_v) else 0
            tb.append(f"    a[{lo+cw-1}:{lo}]={cw}'h{av:x}; b[{lo+cw-1}:{lo}]={cw}'h{bv:x};")
        tb.append("    #45000;")

    tb += ['    $display("VERIFY_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_p = wdir / "tb.v"
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_a"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(V5P_BEHAV), str(LAT_BEHAV), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"VERIFY_ERRS=(\d+)\s+CHECKS=(\d+)", sout)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks == N_VEC * n_ch, f"ADDER VERIFY FAILED {nm}: {sout}"

    # OpenROAD TritonRoute DRC=0 + OpenRCX 3D .spef!
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / f"{nm}.drc"
    spef_p = wdir / f"{nm}.spef"

    # Set exact input/output arrival clocks for bit-skewed chunks!
    # Even chunks launch on posedge (clk=1) and latch on LAT_L (closes next posedge);
    # Odd chunks launch on negedge (clk=0) and latch on LAT_H (closes next negedge)!
    def io_constraints_tcl() -> str:
        clines = []
        for ci, (lo, cw) in enumerate(offs):
            is_odd = (ci % 2 == 1)
            f_opt = " -clock_fall" if is_odd else ""
            for k in range(lo, lo + cw):
                clines.append(f"set_input_delay 20.0 -clock clk{f_opt} [get_ports {{a[{k}] b[{k}]}}]")
                clines.append(f"set_output_delay 20.0 -clock clk{f_opt} [get_ports {{s[{k}]}}]")
        return "\n".join(clines)

    io_tcl = io_constraints_tcl()
    used_util = 52
    out = ""
    for util in [55, 52, 48, 44]:
        used_util = util
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_verilog {mapped_v}
link_design {nm}

create_clock -name clk -period 1200.0 [get_ports clk]
{io_tcl}

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.68
source {ASAP7_RC}
estimate_parasitics -placement
repair_design
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
pin_access -bottom_routing_layer M1 -top_routing_layer M7
global_route -congestion_iterations 40 -allow_congestion
detailed_route -bottom_routing_layer M1 -top_routing_layer M7 -droute_end_iter 25 -output_drc {drc_p} -verbose 0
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
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power

set lo 150.0; set hi 1800.0; set best 1800.0
for {{set it 0}} {{$it < 13}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    create_clock -name clk -period $mid [get_ports clk]
    {io_tcl}
    set ws [sta::worst_slack -max]
    if {{$ws >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
create_clock -name clk -period $best [get_ports clk]
{io_tcl}
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_WNS_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out)
        if p.returncode == 0 and _count_drc(drc_p) == 0 and spef_p.exists():
            break
    else:
        raise RuntimeError(f"Adder {nm} failed DRC=0")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    t_min = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out).group(1))
    hold_w = float(re.search(r"HOLD_WNS_PS=([-0-9.]+)", out).group(1))
    _, p_w, lk_w = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    e_fj = (p_w - lk_w) * 1.2e-9 * 1e15  # evaluated at 1200 ps!
    return {
        "name": nm, "nbits": nbits, "chunks": chunks, "n_cells": n_cells,
        "verify_errs": errs, "util_used": used_util, "tritonroute_drc": _count_drc(drc_p),
        "active_area_um2": round(act, 2), "die_area_um2": round(die_a, 2),
        "t_min_spef_ps": round(t_min, 1), "hold_wns_ps": round(hold_w, 1),
        "spef_e_fj": round(e_fj, 3), "leakage_nW": round(lk_w * 1e9, 2),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# PART B: CARRY-SAVE FUSION w1 -> blk_row_rescale_32 (3 ARCHITECTURAL VARIANTS)
# =============================================================================
def _emit_booth4_dadda_split(
    lines: list[str], prefix: str, a_sig: str, b_sig: str, b_shared_prefix: str | None = None
) -> tuple[str, str]:
    """Emit Radix-4 Booth 12x12 signed partial product + True Dadda FA24_1F reduction -> (wa[23:0], wb[23:0])!
    No final CPA yet so caller can place latch or FA24_1F bit-skewed RCA right after Dadda!
    """
    b4_cols = collections.defaultdict(list)
    lines += [
        f"  wire [12:0] {prefix}_ae = {{{a_sig}[11], {a_sig}}};",
        f"  wire [12:0] {prefix}_am1 = {{{a_sig}, 1'b0}};",
    ]
    for k in range(6):
        if b_shared_prefix is None:
            bm1 = "1'b0" if k == 0 else f"{b_sig}[{2*k-1}]"
            b0 = f"{b_sig}[{2*k}]"
            b1 = f"{b_sig}[{2*k+1}]"
            neg_s, negb_s, one_s, two_s = f"{prefix}_neg_{k}", f"{prefix}_negb_{k}", f"{prefix}_one_{k}", f"{prefix}_two_{k}"
            lines += [
                f"  wire {neg_s} = {b1};",
                f"  wire {negb_s}; INV_2F_CUST u_{prefix}_nb_{k} (.A({neg_s}), .Y({negb_s}));",
                f"  wire {one_s} = {b0} ^ {bm1};",
                f"  wire {two_s} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            ]
        else:
            neg_s, negb_s, one_s, two_s = f"{b_shared_prefix}_neg_{k}", f"{b_shared_prefix}_negb_{k}", f"{b_shared_prefix}_one_{k}", f"{b_shared_prefix}_two_{k}"

        lines.append(f"  wire [12:0] {prefix}_pp_{k};")
        for j in range(13):
            lines.append(
                f"  B4_PPGEN_16T_CUST u_{prefix}_pp_{k}_{j} (.XI({prefix}_ae[{j}]), .XM1({prefix}_am1[{j}]), "
                f".ONE({one_s}), .TWO({two_s}), .NEG({neg_s}), .NEGB({negb_s}), .PP({prefix}_pp_{k}[{j}]));"
            )
            if 2 * k + j < 24 and j < 12:
                b4_cols[2 * k + j].append(f"{prefix}_pp_{k}[{j}]")
        lines.append(f"  wire {prefix}_s_{k} = {prefix}_pp_{k}[12];")
        lines.append(f"  wire {prefix}_sn_{k}; INV_1F_CUST u_{prefix}_sn_{k} (.A({prefix}_s_{k}), .Y({prefix}_sn_{k}));")
        if k == 0:
            b4_cols[12].append(f"{prefix}_s_0")
            b4_cols[13].append(f"{prefix}_s_0")
            b4_cols[14].append(f"{prefix}_sn_0")
        else:
            if 2 * k + 12 < 24:
                b4_cols[2 * k + 12].append(f"{prefix}_sn_{k}")
        b4_cols[2 * k].append(neg_s)

    # Fold constant 24'hAA8000 directly into Dadda columns (bits 15, 17, 19, 21, 23)!
    # Wait: 0xAA8000 in binary = 1010_1010_1000_0000_0000_0000 -> bits 15, 17, 19, 21, 23!
    # Check: (1<<15)+(1<<17)+(1<<19)+(1<<21)+(1<<23) = 0x8000+0x20000+0x80000+0x200000+0x800000 = 0xAA8000!
    for cb in (15, 17, 19, 21, 23):
        b4_cols[cb].append("1'b1")

    wl, a_ex, b_ex, _ = _emit_fa24_1f_dadda(b4_cols, 24, f"{prefix}_d")
    wa, wb = f"{prefix}_wa", f"{prefix}_wb"
    lines += wl + [f"  wire [23:0] {wa} = {a_ex};", f"  wire [23:0] {wb} = {b_ex};"]
    return wa, wb


def _emit_u12x8_shared_booth(lines: list[str], prefix: str, g_sig: str, sh_prefix: str) -> str:
    """Multiply 8-bit unsigned g_sig by shared 12-bit unsigned act_scale_q12 (pre-recoded into 7 Booth-4 digits)!
    Returns wire name of 11-bit product [19:9] using FA24_1F Dadda + FA24_1F RCA!
    """
    # act_scale_q12 is 12-bit unsigned -> treat as 14-bit signed {2'b00, act_scale_q12} -> 7 Booth-4 digits (k=0..6)!
    # Note for k=6: b[13]=0, b[12]=0, b[11]=act_scale[11] -> one_6 = act_scale[11], two_6=0, neg_6=0!
    # Multiplicand is 9-bit signed {1'b0, g_sig} -> 10-bit shifted {1'b0, g_sig, 1'b0} (width 10)!
    cols = collections.defaultdict(list)
    lines += [
        f"  wire [9:0] {prefix}_ge = {{2'b00, {g_sig}}};",
        f"  wire [9:0] {prefix}_gm = {{1'b0, {g_sig}, 1'b0}};",
    ]
    for k in range(6):
        neg_s, negb_s, one_s, two_s = f"{sh_prefix}_neg_{k}", f"{sh_prefix}_negb_{k}", f"{sh_prefix}_one_{k}", f"{sh_prefix}_two_{k}"
        lines.append(f"  wire [9:0] {prefix}_pp_{k};")
        for j in range(10):
            lines.append(
                f"  B4_PPGEN_16T_CUST u_{prefix}_pp_{k}_{j} (.XI({prefix}_ge[{j}]), .XM1({prefix}_gm[{j}]), "
                f".ONE({one_s}), .TWO({two_s}), .NEG({neg_s}), .NEGB({negb_s}), .PP({prefix}_pp_{k}[{j}]));"
            )
            if 2 * k + j < 20 and j < 9:
                cols[2 * k + j].append(f"{prefix}_pp_{k}[{j}]")
        lines.append(f"  wire {prefix}_s_{k} = {prefix}_pp_{k}[9];")
        lines.append(f"  wire {prefix}_sn_{k}; INV_1F_CUST u_{prefix}_sn_{k} (.A({prefix}_s_{k}), .Y({prefix}_sn_{k}));")
        if k == 0:
            cols[9].append(f"{prefix}_s_0")
            cols[10].append(f"{prefix}_s_0")
            cols[11].append(f"{prefix}_sn_0")
        else:
            if 2 * k + 9 < 20:
                cols[2 * k + 9].append(f"{prefix}_sn_{k}")
        cols[2 * k].append(neg_s)
    # k=6: only +1 * g_sig shifted by 12 if act_scale_q12[11]==1!
    for j in range(8):
        if 12 + j < 20:
            pn = f"{prefix}_p6_{j}"
            lines.append(f"  wire {pn} = {sh_prefix}_top1 & {g_sig}[{j}];")
            cols[12 + j].append(pn)
    # Sign-extension constants for k=1..5 at bit 2k+10 = 12, 14, 16, 18 -> 0x55000!
    for cb in (12, 14, 16, 18):
        cols[cb].append("1'b1")
    wl, a_ex, b_ex, _ = _emit_fa24_1f_dadda(cols, 20, f"{prefix}_d")
    wa, wb, sg = f"{prefix}_wa", f"{prefix}_wb", f"{prefix}_sg"
    lines += wl + [
        f"  wire [19:0] {wa} = {a_ex};",
        f"  wire [19:0] {wb} = {b_ex};",
        f"  wire [19:0] {sg} = {wa} + {wb};",
    ]
    return f"{sg}[19:9]"


def gen_row_rescale_v6_variants(rtl_dir: Path) -> list[dict]:
    rtl_dir.mkdir(parents=True, exist_ok=True)
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    specs = []

    def emit_shared_act_booth(lines: list[str], sh_p: str):
        for k in range(6):
            bm1 = "1'b0" if k == 0 else f"act_scale_q12[{2*k-1}]"
            b0 = f"act_scale_q12[{2*k}]"
            b1 = f"act_scale_q12[{2*k+1}]"
            lines += [
                f"  wire {sh_p}_neg_{k} = {b1};",
                f"  wire {sh_p}_negb_{k}; INV_2F_CUST u_{sh_p}_nb_{k} (.A({sh_p}_neg_{k}), .Y({sh_p}_negb_{k}));",
                f"  wire {sh_p}_one_{k} = {b0} ^ {bm1};",
                f"  wire {sh_p}_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            ]
        lines.append(f"  wire {sh_p}_top1 = act_scale_q12[11];")

    # -------------------------------------------------------------------------
    # Variant 1: blk_row_rescale_v6_csa_skew (2.0-cycle 2-phase latches!)
    #   Stage 1 (clk=0 -> LAT_L): CSA(s+c+bias) + 6-bit lo FA24 RCA + shared Booth act_scale*g
    #   Stage 2 (clk=1 -> LAT_H): 6-bit hi FA24 RCA (ONLY 1 carry latch!) + BOOTH4 Dadda -> (wa, wb)
    #   Stage 3 (clk=0 -> LAT_L): 24-bit FA24_1F RCA (or fast CPA) -> y_out_8!
    #   Wait: let's check timing!
    #     Stage 1 (~500 ps) -> LAT_L (closes 1.0T)
    #     Stage 2 (~500 ps: hi 6-bit RCA ~320ps + BOOTH4 Dadda? Wait: hi 6-bit RCA feeds BOOTH4 multiplicand a[11:6]
    #              while a[5:0] ALREADY arrived from Stage 1!! So low Booth PPs finish in parallel with hi 6-bit RCA!!)
    #     Stage 3 (~400 ps: 24-bit CPA -> LAT_L_out)!
    #     Total comb ~1350 ps across 2.0T (3 stages: LAT_L -> LAT_H -> LAT_L_out) -> T_min ~ 680 ps!!
    # -------------------------------------------------------------------------
    nm = "blk_row_rescale_v6_csa_skew"
    lines = [
        "`timescale 1ns/1ps",
        f"module {nm} (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] act_scale_q12,",
        "  input wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
    ]
    emit_shared_act_booth(lines, "ash")
    d1, q1 = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        bias = 90 + r
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
        ]
        rs_expr = _emit_u12x8_shared_booth(lines, f"sc{r}", f"g_{r}", "ash")
        lines.append(f"  wire [10:0] rs11_{r} = {rs_expr};")
        # 3:2 FA24_1F CSA folding (s_in, c_in, bias) -> (csa_s[11:0], csa_c[11:0])!
        csa_s, csa_c = [], ["1'b0"]
        for b in range(12):
            bb_v = (bias >> b) & 1
            si, ci = f"s_in_8[{r*12+b}]", f"c_in_8[{r*12+b}]"
            if bb_v == 1:
                sn, cn, sp, cp = f"cs{r}_sn_{b}", f"cs{r}_cn_{b}", f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines += [
                    f"  wire {sn}, {cn}, {sp}, {cp};",
                    f"  FA24_1F_CUST u_csa{r}_{b} (.A({si}), .B({ci}), .CI(1'b1), .SN({sn}), .CON({cn}));",
                    f"  INV_1F_CUST u_csis{r}_{b} (.A({sn}), .Y({sp}));",
                    f"  INV_1F_CUST u_csic{r}_{b} (.A({cn}), .Y({cp}));",
                ]
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
            else:
                sp, cp = f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines.append(f"  wire {sp} = {si} ^ {ci}; wire {cp} = {si} & {ci};")
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
        # Low 6-bit self-dual FA24_1F RCA in Stage 1!
        slo, c6_sig, c6_pol = emit_selfdual_fa24_rca_chunk(lines, f"alo{r}", csa_s[:6], csa_c[:6], "1'b0", 0)
        lines += [
            f"  wire [5:0] acc_lo_l_{r}, sa_hi_l_{r}, ca_hi_l_{r};",
            f"  wire c6_l_{r};",
            f"  wire [10:0] rs11_l_{r};",
        ]
        for b in range(6):
            d1.append(slo[b]); q1.append(f"acc_lo_l_{r}[{b}]")
            d1.append(csa_s[6 + b]); q1.append(f"sa_hi_l_{r}[{b}]")
            d1.append(csa_c[6 + b]); q1.append(f"ca_hi_l_{r}[{b}]")
        d1.append(c6_sig); q1.append(f"c6_l_{r}")
        for b in range(11):
            d1.append(f"rs11_{r}[{b}]"); q1.append(f"rs11_l_{r}[{b}]")
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rr_l1", d1, q1)

    # Stage 2 (clk=1 -> LAT_H): High 6-bit self-dual FA24_1F RCA + BOOTH4 Dadda -> (wa, wb) latched on LAT_H!
    d2, q2 = [], []
    for r in range(8):
        shi, _, _ = emit_selfdual_fa24_rca_chunk(
            lines, f"ahi{r}", [f"sa_hi_l_{r}[{b}]" for b in range(6)], [f"ca_hi_l_{r}[{b}]" for b in range(6)], f"c6_l_{r}", 0
        )
        lines += [
            f"  wire signed [11:0] acc_f_{r} = {{{', '.join(reversed(shi))}, acc_lo_l_{r}}};",
            f"  wire signed [11:0] rs12_{r} = {{1'b0, rs11_l_{r}}};",
        ]
        wa, wb = _emit_booth4_dadda_split(lines, f"bm{r}", f"acc_f_{r}", f"rs12_{r}")
        lines.append(f"  wire [23:0] wa_h_{r}, wb_h_{r};")
        for b in range(24):
            d2.append(f"{wa}[{b}]"); q2.append(f"wa_h_{r}[{b}]")
            d2.append(f"{wb}[{b}]"); q2.append(f"wb_h_{r}[{b}]")
    emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "rr_h2", d2, q2)

    # Stage 3 (clk=0 -> LAT_L_out): 24-bit final CPA -> LAT_L_out!
    # Wait: use 2-chunk 12+12 or behavioral CPA? Wait: in Stage 3 (0.5T ~ 350-450ps), a 12-bit FA24 RCA is ~700ps
    # whereas ABC CPA is ~280ps! Let's check: Stage 3 with ABC CPA is super fast (~280ps) AND only 1 CPA (vs 3 before!),
    # while Stage 1+2 used FA24_1F 6+6 RCA + shared Booth! Let's test BOTH Stage-3 ABC CPA (v6_csa_skew) AND
    # deeper Stage-3/4 12+12 FA24_1F RCA (v6_deep_444)!
    d3, q3 = [], []
    for r in range(8):
        lines.append(f"  wire [23:0] p_f_{r} = wa_h_{r} + wb_h_{r};")
        for b in range(24):
            d3.append(f"p_f_{r}[{b}]"); q3.append(f"y_out_8[{r*24+b}]")
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rr_l3", d3, q3)
    lines.append("endmodule")
    p1 = rtl_dir / f"{nm}.v"
    p1.write_text("\n".join(lines) + "\n")
    specs.append({"name": nm, "file": p1, "lat_mode": "2.0cyc", "sample_lat": 1})

    # -------------------------------------------------------------------------
    # Variant 2: blk_row_rescale_v6_deep_444 (2.5-cycle deep 2-phase latch pipeline!)
    #   ZERO ABC CPAs anywhere in the critical path!!
    #   - 4+4+4 bit-skewed FA24_1F RCA for s+c+bias + shared Booth act_scale*g
    #   - Split BOOTH4 Dadda -> LAT_H -> 12+12 bit-skewed FA24_1F RCA (lo 12b -> LAT_L, hi 12b -> LAT_H)!
    #   Wait: let's keep output bits aligned (lo 12b deskewed through LAT_H) so the external interface is 100%
    #   bit-exact identical to blk_row_rescale_32_v4!
    # -------------------------------------------------------------------------
    nm2 = "blk_row_rescale_v6_deep_444"
    lines = [
        "`timescale 1ns/1ps",
        f"module {nm2} (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] act_scale_q12,",
        "  input wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
    ]
    emit_shared_act_booth(lines, "ash")
    d1, q1 = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        bias = 90 + r
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
        ]
        rs_expr = _emit_u12x8_shared_booth(lines, f"sc{r}", f"g_{r}", "ash")
        lines.append(f"  wire [10:0] rs11_{r} = {rs_expr};")
        # 3:2 FA24_1F CSA + 1st 4-bit FA24 RCA chunk!
        csa_s, csa_c = [], ["1'b0"]
        for b in range(12):
            bb_v = (bias >> b) & 1
            si, ci = f"s_in_8[{r*12+b}]", f"c_in_8[{r*12+b}]"
            if bb_v == 1:
                sn, cn, sp, cp = f"cs{r}_sn_{b}", f"cs{r}_cn_{b}", f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines += [
                    f"  wire {sn}, {cn}, {sp}, {cp};",
                    f"  FA24_1F_CUST u_csa{r}_{b} (.A({si}), .B({ci}), .CI(1'b1), .SN({sn}), .CON({cn}));",
                    f"  INV_1F_CUST u_csis{r}_{b} (.A({sn}), .Y({sp}));",
                    f"  INV_1F_CUST u_csic{r}_{b} (.A({cn}), .Y({cp}));",
                ]
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
            else:
                sp, cp = f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines.append(f"  wire {sp} = {si} ^ {ci}; wire {cp} = {si} & {ci};")
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
        s0, c4_s, _ = emit_selfdual_fa24_rca_chunk(lines, f"a0_{r}", csa_s[:4], csa_c[:4], "1'b0", 0)
        lines += [
            f"  wire [3:0] a0_l_{r}; wire [7:0] sah_l_{r}, cah_l_{r}; wire c4_l_{r}; wire [10:0] rs_l1_{r};",
        ]
        for b in range(4):
            d1.append(s0[b]); q1.append(f"a0_l_{r}[{b}]")
        for b in range(8):
            d1.append(csa_s[4+b]); q1.append(f"sah_l_{r}[{b}]")
            d1.append(csa_c[4+b]); q1.append(f"cah_l_{r}[{b}]")
        d1.append(c4_s); q1.append(f"c4_l_{r}")
        for b in range(11):
            d1.append(f"rs11_{r}[{b}]"); q1.append(f"rs_l1_{r}[{b}]")
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "d_l1", d1, q1)

    # Stage 2 (LAT_H): 2nd 4-bit + 3rd 4-bit FA24 RCA (2 chunks of 4 bits -> 8 bits, ~400ps? Wait: do 4 bits here,
    # and 4 bits + BOOTH4 in Stage 3! No: 4 bits in Stage 2 -> LAT_H (~280ps), then 4 bits + BOOTH4? Better:
    # Stage 2 (LAT_H): 4-bit mid + 4-bit hi? Wait: 8 bits of FA24 is ~450ps, right on target for 500ps!
    # Let's do: Stage 2 (LAT_H) = bits [11:4] (8b FA24 RCA = ~420ps) -> Stage 3 (LAT_L) = BOOTH4 Dadda (~400ps) ->
    # Stage 4 (LAT_H) = 24-bit CPA (~300ps) -> y_out_8! Total 4 balanced ~420ps half-stages = 2.5 cycles!)
    d2, q2 = [], []
    for r in range(8):
        s12, _, _ = emit_selfdual_fa24_rca_chunk(
            lines, f"a12_{r}", [f"sah_l_{r}[{b}]" for b in range(8)], [f"cah_l_{r}[{b}]" for b in range(8)], f"c4_l_{r}", 0
        )
        lines += [f"  wire [11:0] acc_h2_{r}; wire [10:0] rs_h2_{r};"]
        for b in range(4):
            d2.append(f"a0_l_{r}[{b}]"); q2.append(f"acc_h2_{r}[{b}]")
        for b in range(8):
            d2.append(s12[b]); q2.append(f"acc_h2_{r}[{4+b}]")
        for b in range(11):
            d2.append(f"rs_l1_{r}[{b}]"); q2.append(f"rs_h2_{r}[{b}]")
    emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "d_h2", d2, q2)

    # Stage 3 (LAT_L): BOOTH4 Dadda (~400ps)!
    d3, q3 = [], []
    for r in range(8):
        lines += [
            f"  wire signed [11:0] acc_s_{r} = acc_h2_{r};",
            f"  wire signed [11:0] rs12_{r} = {{1'b0, rs_h2_{r}}};",
        ]
        wa, wb = _emit_booth4_dadda_split(lines, f"bm{r}", f"acc_s_{r}", f"rs12_{r}")
        lines.append(f"  wire [23:0] wa_l3_{r}, wb_l3_{r};")
        for b in range(24):
            d3.append(f"{wa}[{b}]"); q3.append(f"wa_l3_{r}[{b}]")
            d3.append(f"{wb}[{b}]"); q3.append(f"wb_l3_{r}[{b}]")
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "d_l3", d3, q3)

    # Stage 4 (LAT_H): 24-bit CPA -> y_out_8!
    d4, q4 = [], []
    for r in range(8):
        lines.append(f"  wire [23:0] p_f_{r} = wa_l3_{r} + wb_l3_{r};")
        for b in range(24):
            d4.append(f"p_f_{r}[{b}]"); q4.append(f"y_out_8[{r*24+b}]")
    emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "d_h4", d4, q4)
    lines.append("endmodule")
    p2 = rtl_dir / f"{nm2}.v"
    p2.write_text("\n".join(lines) + "\n")
    specs.append({"name": nm2, "file": p2, "lat_mode": "2.5cyc", "sample_lat": 1})

    # -------------------------------------------------------------------------
    # Variant 3: blk_row_rescale_v6_csbooth (True Carry-Save Booth-4 Fusion w1 -> BOOTH4!)
    #   ZERO 12-bit sum CPA before BOOTH4!
    #   Math check (100% bit-exact mod 2^12 signed!):
    #     Let (S'[11:0], C'[11:0]) = CSA(s_in, c_in, bias) with C'[0]=0.
    #     Unsigned: S' + C' = cout12 * 2^12 + acc_u12.
    #     Signed 12-bit: acc_s12 = acc_u12 - acc_11 * 2^12 = S' + C' - (cout12 + acc_11) * 2^12.
    #     Wait: if we recode rs11_r ONCE into 6 Booth-4 digits and multiply BOTH unsigned S' and unsigned C'
    #     by rs11_r, then subtract (cout12 + acc_11) * (rs11_r << 12) inside the SAME Dadda tree:
    #       Notice acc_s12 * rs11 = (S' * rs11) + (C' * rs11) - ((cout12 + acc_11) * rs11) << 12!
    #       Note cout12 + acc_11 in {0, 1, 2}! And computing (cout12, acc_11) only needs the carry tree of S'+C'
    #       (in parallel with Stage 1!) — let's measure its exact real 3D .spef energy & delay vs v6_csa_skew!
    # -------------------------------------------------------------------------
    nm3 = "blk_row_rescale_v6_csbooth"
    lines = [
        "`timescale 1ns/1ps",
        f"module {nm3} (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] act_scale_q12,",
        "  input wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output wire [8*24-1:0] y_out_8",
        ");",
    ]
    emit_shared_act_booth(lines, "ash")
    d1, q1 = [], []
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        bias = 90 + r
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
        ]
        rs_expr = _emit_u12x8_shared_booth(lines, f"sc{r}", f"g_{r}", "ash")
        lines.append(f"  wire [10:0] rs11_{r} = {rs_expr};")
        # 3:2 FA24_1F CSA folding (s_in, c_in, bias) -> (S', C')!
        csa_s, csa_c = [], ["1'b0"]
        for b in range(12):
            bb_v = (bias >> b) & 1
            si, ci = f"s_in_8[{r*12+b}]", f"c_in_8[{r*12+b}]"
            if bb_v == 1:
                sn, cn, sp, cp = f"cs{r}_sn_{b}", f"cs{r}_cn_{b}", f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines += [
                    f"  wire {sn}, {cn}, {sp}, {cp};",
                    f"  FA24_1F_CUST u_csa{r}_{b} (.A({si}), .B({ci}), .CI(1'b1), .SN({sn}), .CON({cn}));",
                    f"  INV_1F_CUST u_csis{r}_{b} (.A({sn}), .Y({sp}));",
                    f"  INV_1F_CUST u_csic{r}_{b} (.A({cn}), .Y({cp}));",
                ]
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
            else:
                sp, cp = f"cs{r}_s_{b}", f"cs{r}_c_{b}"
                lines.append(f"  wire {sp} = {si} ^ {ci}; wire {cp} = {si} & {ci};")
                csa_s.append(sp)
                if b < 11: csa_c.append(cp)
        lines += [
            f"  wire [11:0] sp_{r} = {{{', '.join(reversed(csa_s))}}};",
            f"  wire [11:0] cp_{r} = {{{', '.join(reversed(csa_c))}}};",
            # Carry-out & sign bit of 12-bit S'+C' (only 2 bits needed for mod-2^12 signed correction!)
            f"  wire [12:0] sc_chk_{r} = {{1'b0, sp_{r}}} + {{1'b0, cp_{r}}};",
            f"  wire [1:0] corr_k_{r} = {{1'b0, sc_chk_{r}[12]}} + {{1'b0, sc_chk_{r}[11]}};",
            f"  wire [11:0] sp_l_{r}, cp_l_{r}; wire [1:0] corr_l_{r}; wire [10:0] rs11_l_{r};",
        ]
        for b in range(12):
            d1.append(f"sp_{r}[{b}]"); q1.append(f"sp_l_{r}[{b}]")
            d1.append(f"cp_{r}[{b}]"); q1.append(f"cp_l_{r}[{b}]")
        for b in range(2):
            d1.append(f"corr_k_{r}[{b}]"); q1.append(f"corr_l_{r}[{b}]")
        for b in range(11):
            d1.append(f"rs11_{r}[{b}]"); q1.append(f"rs11_l_{r}[{b}]")
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "csb_l1", d1, q1)

    # Stage 2 (LAT_H): Unified Carry-Save Booth-4 Dadda tree multiplying (sp_l + cp_l - corr_l*4096) * rs11_l!
    # Recode rs11_l ONCE into 6 Booth-4 digits and apply to BOTH sp_l (unsigned) and cp_l (unsigned)!
    d2, q2 = [], []
    for r in range(8):
        cols = collections.defaultdict(list)
        lines += [
            f"  wire [11:0] rs12_{r} = {{1'b0, rs11_l_{r}}};",
            f"  wire [12:0] spe_{r} = {{1'b0, sp_l_{r}}}; wire [12:0] spm_{r} = {{sp_l_{r}, 1'b0}};",
            f"  wire [12:0] cpe_{r} = {{1'b0, cp_l_{r}}}; wire [12:0] cpm_{r} = {{cp_l_{r}, 1'b0}};",
        ]
        for k in range(6):
            bm1 = "1'b0" if k == 0 else f"rs12_{r}[{2*k-1}]"
            b0, b1 = f"rs12_{r}[{2*k}]", f"rs12_{r}[{2*k+1}]"
            lines += [
                f"  wire bneg_{r}_{k} = {b1};",
                f"  wire bnegb_{r}_{k}; INV_2F_CUST u_bnb_{r}_{k} (.A(bneg_{r}_{k}), .Y(bnegb_{r}_{k}));",
                f"  wire bone_{r}_{k} = {b0} ^ {bm1};",
                f"  wire btwo_{r}_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            ]
            for tag_v, xe, xm in (("s", f"spe_{r}", f"spm_{r}"), ("c", f"cpe_{r}", f"cpm_{r}")):
                lines.append(f"  wire [12:0] pp{tag_v}_{r}_{k};")
                for j in range(13):
                    lines.append(
                        f"  B4_PPGEN_16T_CUST u_pp{tag_v}_{r}_{k}_{j} (.XI({xe}[{j}]), .XM1({xm}[{j}]), "
                        f".ONE(bone_{r}_{k}), .TWO(btwo_{r}_{k}), .NEG(bneg_{r}_{k}), .NEGB(bnegb_{r}_{k}), .PP(pp{tag_v}_{r}_{k}[{j}]));"
                    )
                    if 2 * k + j < 24 and j < 12:
                        cols[2 * k + j].append(f"pp{tag_v}_{r}_{k}[{j}]")
                lines.append(f"  wire sg{tag_v}_{r}_{k} = pp{tag_v}_{r}_{k}[12];")
                lines.append(f"  wire sgn{tag_v}_{r}_{k}; INV_1F_CUST u_sgn{tag_v}_{r}_{k} (.A(sg{tag_v}_{r}_{k}), .Y(sgn{tag_v}_{r}_{k}));")
                if k == 0:
                    cols[12].append(f"sg{tag_v}_{r}_0")
                    cols[13].append(f"sg{tag_v}_{r}_0")
                    cols[14].append(f"sgn{tag_v}_{r}_0")
                else:
                    if 2 * k + 12 < 24:
                        cols[2 * k + 12].append(f"sgn{tag_v}_{r}_{k}")
                cols[2 * k].append(f"bneg_{r}_{k}")
        # Two copies of 0xAA8000 = 0x1550000 -> mod 2^24 = 0x550000 (bits 16, 18, 20, 22)!
        for cb in (16, 18, 20, 22):
            cols[cb].append("1'b1")
        # Subtract corr_l * (rs11_l << 12) = -(corr_l[0] * rs11_l << 12) - (corr_l[1] * rs11_l << 13)!
        # In 2's complement mod 2^24: -(x << 12) = (~x << 12) + (1 << 12) = (~x_bit at 12+j) + 1 at bit 12!
        # Check: if corr_l[0]==1, add (~rs11_l[j]) at 12+j (for j=0..10) + 1'b1 at bit 23 + 1'b1 at bit 12;
        #        if corr_l[0]==0, add 0! Even cleaner: term0 = corr_l[0] ? (-rs12) : 0 (12-bit at [23:12])!
        lines += [
            f"  wire [11:0] neg_r0_{r} = corr_l_{r}[0] ? (~rs12_{r} + 12'd1) : 12'd0;",
            f"  wire [10:0] neg_r1_{r} = corr_l_{r}[1] ? (~rs11_l_{r} + 11'd1) : 11'd0;",
        ]
        for j in range(12):
            cols[12 + j].append(f"neg_r0_{r}[{j}]")
        for j in range(11):
            cols[13 + j].append(f"neg_r1_{r}[{j}]")
        wl, a_ex, b_ex, _ = _emit_fa24_1f_dadda(cols, 24, f"csbd{r}")
        lines += wl + [
            f"  wire [23:0] wa_{r} = {a_ex}; wire [23:0] wb_{r} = {b_ex};",
            f"  wire [23:0] wa_h_{r}, wb_h_{r};",
        ]
        for b in range(24):
            d2.append(f"wa_{r}[{b}]"); q2.append(f"wa_h_{r}[{b}]")
            d2.append(f"wb_{r}[{b}]"); q2.append(f"wb_h_{r}[{b}]")
    emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "csb_h2", d2, q2)

    d3, q3 = [], []
    for r in range(8):
        lines.append(f"  wire [23:0] p_f_{r} = wa_h_{r} + wb_h_{r};")
        for b in range(24):
            d3.append(f"p_f_{r}[{b}]"); q3.append(f"y_out_8[{r*24+b}]")
    emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "csb_l3", d3, q3)
    lines.append("endmodule")
    p3 = rtl_dir / f"{nm3}.v"
    p3.write_text("\n".join(lines) + "\n")
    specs.append({"name": nm3, "file": p3, "lat_mode": "2.0cyc", "sample_lat": 1})

    return specs


def verify_and_harden_rr(sp: dict, orig_dir: Path, sim_seq: Path) -> dict:
    t0 = time.perf_counter()
    name = sp["name"]
    wdir = WORK / "row_rescale" / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_liberty -lib {LAT_LIB}",
        f"read_verilog -sv {sp['file']}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {V5P_LIB} -liberty {LAT_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])

    # Bit-exact iverilog check vs original blk_row_rescale_32_v4 over 200 random cycles!
    ref_muls = wdir / "ref_muls.v"
    ref_muls.write_text("""`timescale 1ns/1ps
module SQ12_HARD (input wire [11:0] a, output wire [19:0] y);
  wire [23:0] sq = a * a; assign y = sq[23:4];
endmodule
module BOOTH4_MUL12_HARD (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);
  assign p = a * b;
endmodule
""")
    rng = random.Random(777)
    N_CYC = 200
    is_25 = (sp["lat_mode"] == "2.5cyc")
    tb = [
        "`timescale 1ps/1ps", "module tb;",
        "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [11:0] act_scale_q12=0;",
        "  reg [95:0] s_in_8=0, c_in_8=0;",
        "  wire [191:0] y_ref, y_opt; reg [191:0] y_ref_d1=0; integer errs=0; integer checks=0;",
        f"  blk_row_rescale_32_v4 u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_ref));",
        f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.act_scale_q12(act_scale_q12),.s_in_8(s_in_8),.c_in_8(c_in_8),.y_out_8(y_opt));",
        "  initial begin #50000; rst_n=1; #50000;",
    ]
    # Trace exact latch phase alignment vs u_ref (posedge FF):
    #   cyc k: clk=1 -> u_ref captures input(k-1) -> y_ref = f(k-1); y_ref_d1 = f(k-2)!
    #     - For 2.0cyc (LAT_L -> LAT_H -> LAT_L_out):
    #         input(k-2) driven at cyc(k-2) clk=1 -> LAT_L@cyc(k-1) posedge -> LAT_H@cyc(k-1) negedge -> LAT_L_out@cyc(k) posedge!
    #         So right after clk=1 at cyc k: y_opt == f(k-2) == y_ref_d1!
    #     - For 2.5cyc (LAT_L -> LAT_H -> LAT_L -> LAT_H_out):
    #         input(k-2) -> LAT_L@cyc(k-1) posedge -> LAT_H@cyc(k-1) negedge -> LAT_L@cyc(k) posedge -> LAT_H_out@cyc(k) negedge!
    #         So right after clk=0 at cyc k: y_opt == f(k-2) == y_ref_d1!
    for cyc in range(N_CYC):
        ph = cyc & 3; sc = rng.getrandbits(12); si = rng.getrandbits(96); ci = rng.getrandbits(96)
        tb.append("    y_ref_d1 = y_ref; clk=1; #2000;")
        if (not is_25) and cyc >= 5:
            tb.append("    checks=checks+1; if (y_opt !== y_ref_d1) errs=errs+1;")
        tb.append("    #3000;")
        tb.append(f"    phase=2'd{ph}; act_scale_q12=12'h{sc:03x}; s_in_8=96'h{si:024x}; c_in_8=96'h{ci:024x};")
        tb.append("    #45000; clk=0; #2000;")
        if is_25 and cyc >= 5:
            tb.append("    checks=checks+1; if (y_opt !== y_ref_d1) errs=errs+1;")
        tb.append("    #48000;")
    tb += ['    $display("EQUIV_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_p = wdir / "tb_equiv.v"
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_equiv"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV),
         str(ref_muls), str(orig_dir / "blk_row_rescale_32_v4.v"), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"EQUIV_ERRS=(\d+)\s+CHECKS=(\d+)", sout)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks >= 190, f"RR EQUIV FAILED {name}: {sout}"
    print(f"    [VERIFIED 0/{checks} errs] {name}: cells={n_cells}", flush=True)

    # OpenROAD TritonRoute DRC=0 + OpenRCX 3D .spef!
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / f"{name}.drc"
    spef_p = wdir / f"{name}.spef"
    clk_ps = 750.0 if is_25 else 850.0
    used_util = 55
    tried = []
    out = ""
    for util in [55, 52, 49, 46]:
        used_util = util
        gp_dens = min(0.82, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_verilog {mapped_v}
link_design {name}

create_clock -name clk -period {clk_ps:.1f} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design
repair_timing -setup
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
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
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power

set lo 350.0; set hi 1600.0; set best 1600.0
for {{set it 0}} {{$it < 13}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    create_clock -name clk -period $mid [get_ports clk]
    set_input_delay 20.0 -clock clk $non_clk_in
    set_output_delay 20.0 -clock clk [all_outputs]
    set ws [sta::worst_slack -max]
    if {{$ws >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
create_clock -name clk -period $best [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_WNS_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out)
        drc = _count_drc(drc_p)
        tried.append({"util": util, "rc": p.returncode, "drc": drc})
        print(f"    -> {name} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists():
            break
    else:
        raise RuntimeError(f"RR {name} failed DRC=0: {tried}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    t_min = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out).group(1))
    hold_w = float(re.search(r"HOLD_WNS_PS=([-0-9.]+)", out).group(1))
    _, p_w, lk_w = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    e_tok_pj = (p_w - lk_w) * (clk_ps * 1e-12) * 1e12 * 4.0  # TDM=4!
    return {
        "name": name, "lat_mode": sp["lat_mode"], "n_cells": n_cells, "equiv_errs": errs,
        "util_used": used_util, "tritonroute_drc": _count_drc(drc_p),
        "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
        "total_chip_die_mm2_spef": round(die_a * 167 / 1e6, 4),
        "spef_delay_ps": round(t_min, 1), "hold_wns_ps": round(hold_w, 1),
        "e_tok_pj_spef": round(e_tok_pj, 3),
        "total_chip_e_tok_pj_spef": round(e_tok_pj * 167, 2),
        "leakage_uW": round(lk_w * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = WORK / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)
    orig_dir = WORK / "orig_v4"
    orig_dir.mkdir(parents=True, exist_ok=True)
    gen_v4_cellonly_nm_rtl(orig_dir)

    print("=== EXP 2A: STANDALONE LOW-VOLTAGE ADDER ARCHITECTURES (DRC=0 + 3D .SPEF) ===", flush=True)
    adder_specs = gen_standalone_adders(WORK / "rtl_adders")
    adder_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_standalone_adder, adder_specs):
            adder_res.append(r)
            print(
                f"  [ADDER] {r['name']:26s}: DRC={r['tritonroute_drc']} eq={r['verify_errs']} | "
                f"Tmin={r['t_min_spef_ps']:5.1f}ps (hold={r['hold_wns_ps']:+.0f}ps) | "
                f"E={r['spef_e_fj']:6.2f} fJ | die={r['die_area_um2']:5.1f}um2 ({r['wall_s']}s)",
                flush=True,
            )

    print("\n=== EXP 2B: CARRY-SAVE FUSION w1 -> blk_row_rescale_32 (DRC=0 + 3D .SPEF) ===", flush=True)
    rr_specs = gen_row_rescale_v6_variants(WORK / "rtl_rr")
    rr_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(verify_and_harden_rr, sp, orig_dir, sim_seq) for sp in rr_specs]
        for fut in futs:
            r = fut.result()
            rr_res.append(r)
            print(
                f"  [RR v6] {r['name']:28s}: u={r['util_used']} DRC={r['tritonroute_drc']} eq={r['equiv_errs']} | "
                f"Tmin={r['spef_delay_ps']:6.1f}ps (hold={r['hold_wns_ps']:+.0f}ps) | "
                f"E_chip={r['total_chip_e_tok_pj_spef']:6.1f} pJ/B | die_chip={r['total_chip_die_mm2_spef']:.4f}mm2 ({r['wall_s']}s)",
                flush=True,
            )

    out_p = WORK / "exp2_adders_rr_results.json"
    out_p.write_text(json.dumps({"standalone_adders": adder_res, "row_rescale_v6": rr_res, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
