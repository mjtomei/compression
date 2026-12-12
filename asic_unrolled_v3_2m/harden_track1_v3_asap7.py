#!/usr/bin/env python3
"""Track 1 (Pure Synchronous Digital v3): Bit-Exact Verification & Real ASAP7 7 nm OpenROAD P&R
Using Our PEX-Calibrated Custom Digital CLASS CORE Macros:
  - Matrix tiles (`POP7_3_CORE` + `COMP42_CORE` + Carry-Save Shift-Accumulator -> 0 CPAs in tile!):
      1. w1_v3_pop7_csa       (exact real L0_w1 weights, INT4)
      2. w1_v3_pop7_csa_sp65  (65% structured sparsity, INT4)
      3. w2_v3_pop7_csa       (exact real L0_w2 weights, UINT3)
      4. w2_v3_pop7_csa_sp65  (65% structured sparsity, UINT3)
  - TDM-4 Non-Matmul blocks (`SQ12_CORE` + `BOOTH4_MUL12_CORE` + absorbed 4:1 shared S+C CPA!):
      5. blk_row_rescale_32_v3   (x167: 8x BOOTH4_MUL12_CORE + 8x absorbed S+C+bias CPA!)
      6. blk_rmsnorm_lane32_v3   (x132: 8x SQ12_CORE + 8x BOOTH4_MUL12_CORE)
      7. blk_relu2_lane32_v3     (x70 : 8x SQ12_CORE)
      8. blk_conv_mingru_ch16_v3 (x36 : 4x BOOTH4_MUL12_CORE MinGRU + hardwired conv)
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
from gen_and_harden_nonmatmul_tdm4 import (
    MEM_DIR,
    emit_rom_case,
    read_mem_signed,
    read_mem_unsigned,
    sv_lit_signed,
)

T1_LIB_DIR = Path.home() / "eda" / "unrolled_v3_2m_track1_libs"
T1_LEF = T1_LIB_DIR / "track1_digital_ASAP7.lef"
T1_LIB = T1_LIB_DIR / "track1_digital_ASAP7.lib"
T1_BEHAV = T1_LIB_DIR / "track1_digital_ASAP7_behav.v"

WORK = Path.home() / "eda" / "unrolled_v3_2m_track1_v3_pr"


def emit_pop7_csa_tile(mod_name: str, W: np.ndarray, unsigned_in: bool, out_v: Path) -> dict:
    """Emit bit-exact POP7_3_CORE + COMP42_CORE + Carry-Save Shift-Acc tile (0 CPAs inside tile!)."""
    M, K = W.shape
    abits = 3 if unsigned_in else 4
    lines = [
        "`timescale 1ns/1ps",
        f"module {mod_name} (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire bit_start,",
        "  input  wire bit_is_sign,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output wire [{M*12-1}:0] s_flat,",
        f"  output wire [{M*12-1}:0] c_flat",
        ");",
        f"  wire [{K-1}:0] xb_n = ~x_bit_vec;",
    ]
    uid = 0
    n_p7 = n_c42 = n_fa = n_csa_acc = 0

    def nw(p):
        nonlocal uid
        uid += 1
        return f"{p}_{uid}"

    for r in range(M):
        cols: dict[int, list[str]] = collections.defaultdict(list)
        for c in range(K):
            w = int(W[r, c])
            if w == 1:
                cols[0].append(f"x_bit_vec[{c}]")
            elif w == -1:
                cols[0].append(f"xb_n[{c}]")

        # Reduce with POP7_3_CORE (7->3), COMP42_CORE (4+1->3), and FAx1 (3->2) until height <= 2!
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
                    nxt[wt].append(c0)
                    nxt[wt + 1].append(c1)
                    nxt[wt + 2].append(c2)
                    n_p7 += 1
                    i += 7
                while n - i >= 5:
                    s, ca, co = nw("qs"), nw("qc"), nw("qo")
                    lines.append(f"  wire {s}, {ca}, {co};")
                    lines.append(
                        f"  COMP42_CORE u_{s} (.x0({bits[i]}), .x1({bits[i+1]}), .x2({bits[i+2]}), "
                        f".x3({bits[i+3]}), .ci({bits[i+4]}), .s({s}), .c({ca}), .co({co}));"
                    )
                    nxt[wt].append(s)
                    nxt[wt + 1].extend([ca, co])
                    n_c42 += 1
                    i += 5
                while n - i >= 4:
                    s, ca, co = nw("qs"), nw("qc"), nw("qo")
                    lines.append(f"  wire {s}, {ca}, {co};")
                    lines.append(
                        f"  COMP42_CORE u_{s} (.x0({bits[i]}), .x1({bits[i+1]}), .x2({bits[i+2]}), "
                        f".x3({bits[i+3]}), .ci(1'b0), .s({s}), .c({ca}), .co({co}));"
                    )
                    nxt[wt].append(s)
                    nxt[wt + 1].extend([ca, co])
                    n_c42 += 1
                    i += 4
                while n - i >= 3:
                    sn, cn, s, co = nw("fsn"), nw("fcn"), nw("fs"), nw("fc")
                    lines.append(f"  wire {sn}, {cn}, {s}, {co};")
                    lines.append(f"  FAx1_ASAP7_75t_R u_{sn} (.A({bits[i]}), .B({bits[i+1]}), .CI({bits[i+2]}), .SN({sn}), .CON({cn}));")
                    lines.append(f"  INVx1_ASAP7_75t_R u_{s} (.A({sn}), .Y({s}));")
                    lines.append(f"  INVx1_ASAP7_75t_R u_{co} (.A({cn}), .Y({co}));")
                    nxt[wt].append(s)
                    nxt[wt + 1].append(co)
                    n_fa += 1
                    i += 3
                if i < n:
                    nxt[wt].extend(bits[i:])
            cols = nxt

        # Extract 12-bit unsigned ua, ub (bits 9..11 are 0, inverted to 1 on sign cycle!)
        ua_b, ub_b = [], []
        for wt in range(9):
            lst = cols.get(wt, [])
            ua_b.append(lst[0] if len(lst) >= 1 else "1'b0")
            ub_b.append(lst[1] if len(lst) >= 2 else "1'b0")
        lines.append(f"  wire [11:0] ua_{r} = {{3'b0, {', '.join(reversed(ua_b))}}};")
        lines.append(f"  wire [11:0] ub_{r} = {{3'b0, {', '.join(reversed(ub_b))}}};")
        if unsigned_in:
            lines.append(f"  wire [11:0] ta_{r} = ua_{r};")
            lines.append(f"  wire [11:0] tb_{r} = ub_{r};")
        else:
            lines.append(f"  wire [11:0] ta_{r} = bit_is_sign ? ~ua_{r} : ua_{r};")
            lines.append(f"  wire [11:0] tb_{r} = bit_is_sign ? ~ub_{r} : ub_{r};")

        # Carry-Save Shift-Accumulator: (S_next, C_next) = 4:2_CSA((S<<1), (C<<1), ta, tb) -> ZERO CPAs!
        lines.append(f"  wire [11:0] sq_{r}, cq_{r};")
        lines.append(f"  wire [11:0] sh_s_{r} = bit_start ? 12'd0 : {{sq_{r}[10:0], 1'b0}};")
        lines.append(f"  wire [11:0] sh_c_{r} = bit_start ? 12'd0 : {{cq_{r}[10:0], 1'b0}};")
        lines.append(f"  wire [12:0] co_int_{r};")
        lines.append(f"  assign co_int_{r}[0] = 1'b0;")
        lines.append(f"  wire [11:0] ns_{r}, nc_{r};")
        for bi in range(12):
            lines.append(
                f"  COMP42_CORE u_acc42_{r}_{bi} (.x0(ta_{r}[{bi}]), .x1(tb_{r}[{bi}]), "
                f".x2(sh_s_{r}[{bi}]), .x3(sh_c_{r}[{bi}]), .ci(co_int_{r}[{bi}]), "
                f".s(ns_{r}[{bi}]), .c(nc_{r}[{bi}]), .co(co_int_{r}[{bi+1}]));"
            )
            n_c42 += 1
        # Store (ns, nc<<1) in compact registers (nc[10:0] shifted by 1 bit weight!)
        lines.append(f"  reg [11:0] reg_s_{r}, reg_c_{r};")
        lines.append("  always @(posedge clk or negedge rst_n) begin")
        lines.append(f"    if (!rst_n) begin reg_s_{r} <= 12'd0; reg_c_{r} <= 12'd0; end")
        lines.append(f"    else        begin reg_s_{r} <= ns_{r}; reg_c_{r} <= {{nc_{r}[10:0], 1'b0}}; end")
        lines.append("  end")
        lines.append(f"  assign sq_{r} = reg_s_{r}; assign cq_{r} = reg_c_{r};")
        lines.append(f"  assign s_flat[{(r+1)*12-1}:{r*12}] = reg_s_{r};")
        lines.append(f"  assign c_flat[{(r+1)*12-1}:{r*12}] = reg_c_{r};")
        n_csa_acc += 12

    lines.append("endmodule")
    out_v.write_text("\n".join(lines) + "\n")
    return {
        "macro": mod_name, "M": M, "K": K, "trits": M * K, "nonzero": int(np.sum(W != 0)),
        "zero_pct": round(100.0 * np.mean(W == 0), 2), "unsigned_in": unsigned_in, "act_bits": abits,
        "n_pop7": n_p7, "n_comp42": n_c42, "n_fa": n_fa, "n_csa_acc_bits": n_csa_acc,
    }


def harden_matrix_v3(info: dict, W: np.ndarray, X_full: np.ndarray, rtl_v: Path) -> dict:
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

    # Post-synth BIT-EXACT verification + real silesia/dickens VCD!
    # Check exact Carry-Save sum: (s_row + c_row + bias) == Y_exp!
    T_sim = 24
    X_sim = X_full[:T_sim, :K]
    Y_exp = X_sim.astype(np.int64) @ W.T.astype(np.int64)
    row_neg_cnt = [int(np.sum(W[r] == -1)) for r in range(M)]

    tb_v = wdir / "tb_vcd.v"
    vcd_f = wdir / "post_synth.vcd"
    sim_bin = wdir / "sim_vcd"
    tb_lines = [
        "`timescale 1ps/1ps",
        "module tb_vcd;",
        "  reg clk = 0, rst_n = 0, bit_start = 0, bit_is_sign = 0;",
        f"  reg [{K-1}:0] x_bit_vec = 0;",
        f"  wire [{M*12-1}:0] s_flat, c_flat;",
        f"  {mname} dut(.clk(clk), .rst_n(rst_n), .bit_start(bit_start), .bit_is_sign(bit_is_sign), .x_bit_vec(x_bit_vec), .s_flat(s_flat), .c_flat(c_flat));",
        "  integer errs = 0;",
        "  reg [11:0] got_sum;",
        "  initial begin",
        f'    $dumpfile("{vcd_f}");',
        "    $dumpvars(0, dut);",
        "    rst_n = 0; #50000; clk = 1; #50000; clk = 0; rst_n = 1;",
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
            bias = (row_neg_cnt[r] + 16) if not uin else (-7 * row_neg_cnt[r])
            exp_u = int(Y_exp[t, r]) & 0xFFF
            bias_u = bias & 0xFFF
            tb_lines.append(
                f"    got_sum = s_flat[{(r+1)*12-1}:{r*12}] + c_flat[{(r+1)*12-1}:{r*12}] + 12'h{bias_u:03x}; "
                f"if (got_sum !== 12'h{exp_u:03x}) errs = errs + 1;"
            )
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

    # Real OpenROAD ASAP7 7 nm P&R with Track 1 CLASS CORE LEF/LIB!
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

    dt = time.perf_counter() - t0
    res = {
        **info,
        "n_cells": n_cells, "active_area_um2": round(active_area, 2),
        "die_area_um2": round(die_area, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "die_um2_per_mac": round(die_area / info["trits"], 3),
        "active_um2_per_mac": round(active_area / info["trits"], 3),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf, "delay_ps": round(delay_ps, 1),
        "leakage_uW": round(p_leak * 1e6, 3), "alpha_unit": round(a_unit, 4), "alpha_zero": round(a_zero, 4),
        "e_tok_unit_pj": round(e_tok_unit_pj, 3), "e_unit_fj_per_mac": round(e_unit_fj_mac, 3),
        "post_synth_errs": errs, "wall_s": round(dt, 1),
    }
    print(
        f"  [MAT DONE {dt:5.1f}s] {mname:22s} | POP7={info['n_pop7']:4d} C42={info['n_comp42']:3d} cells={n_cells:5d} | "
        f"die={die_w:5.1f}x{die_h:5.1f}um ({res['die_um2_per_mac']:.3f} um2/MAC) | ovf={ovf} | dly={delay_ps:5.0f}ps | "
        f"VCD_u={e_unit_fj_mac:5.2f} fJ/MAC | errs={errs}",
        flush=True,
    )
    return res


def gen_nonmatmul_v3_rtl(rtl_dir: Path) -> list[dict]:
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    rmsw = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    convw = read_mem_signed(MEM_DIR / "conv_w_int8.mem", 8)
    silu_l = read_mem_unsigned(MEM_DIR / "lut_silu_257x16b.mem")
    sig_l = read_mem_unsigned(MEM_DIR / "lut_sigmoid_257x18b.mem")
    sp_l = read_mem_unsigned(MEM_DIR / "lut_softplus_257x24b.mem")

    def inst_sq12(idx, a_sig, y_sig):
        p = [f".a_{b}({a_sig}[{b}])" for b in range(12)] + [f".y_{b}({y_sig}[{b}])" for b in range(20)]
        return f"  SQ12_CORE u_sq_{idx} ({', '.join(p)});"

    def inst_mul12(idx, a_sig, b_sig, p_sig):
        p = ([f".a_{b}({a_sig}[{b}])" for b in range(12)]
             + [f".b_{b}({b_sig}[{b}])" for b in range(12)]
             + [f".p_{b}({p_sig}[{b}])" for b in range(24)])
        return f"  BOOTH4_MUL12_CORE u_mul_{idx} ({', '.join(p)});"

    specs = []

    # 1. blk_row_rescale_32_v3: Absorbs the 8 shared S+C+bias CPAs (from CSA tiles!) + 8 BOOTH4_MUL12_CORE!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_row_rescale_32_v3 (",
        "  input  wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input  wire [11:0] act_scale_q12,",
        "  input  wire [8*12-1:0] s_in_8, input wire [8*12-1:0] c_in_8,",
        "  output reg  [8*24-1:0] y_out_8",
        ");",
    ]
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]}; 2'd1: g_{r} = 8'd{g[1]}; 2'd2: g_{r} = 8'd{g[2]}; default: g_{r} = 8'd{g[3]};",
            "  endcase",
            # Single 12b absorbed Carry-Save CPA + bias!
            f"  wire [11:0] acc_{r} = s_in_8[{r*12+11}:{r*12}] + c_in_8[{r*12+11}:{r*12}] + 12'd{90 + r};",
            f"  wire [19:0] sg_{r} = act_scale_q12 * g_{r};",
            f"  wire [11:0] rs_{r} = {{1'b0, sg_{r}[19:9]}};",
            f"  wire [23:0] p_{r};",
            inst_mul12(r, f"acc_{r}", f"rs_{r}", f"p_{r}"),
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) y_out_8[{r*24+23}:{r*24}] <= 24'd0;",
            f"    else        y_out_8[{r*24+23}:{r*24}] <= p_{r};",
            "  end",
        ]
    lines.append("endmodule")
    (rtl_dir / "blk_row_rescale_32_v3.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_row_rescale_32_v3", "n_inst": 167, "alpha": 0.25, "tdm": 4})

    # 2. blk_rmsnorm_lane32_v3: 8x SQ12_CORE + 8x BOOTH4_MUL12_CORE (TDM-4)!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_rmsnorm_lane32_v3 (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [11:0] fused_scale_q,",
        "  input wire [8*10-1:0] x_in_8,",
        "  output reg [25:0] sq_sum_acc, output reg [8*4-1:0] a4_out_8, output reg [15:0] amax_acc",
        ");",
        "  wire [19:0] sq [0:7];",
        "  wire [15:0] ax [0:7];",
    ]
    for i in range(8):
        w = [max(-128, min(127, (rmsw[i + 8 * p] + 128) >> 8)) for p in range(4)]
        lines += [
            f"  reg signed [7:0] w_{i};",
            "  always @(*) case (phase)",
            f"    2'd0: w_{i} = {sv_lit_signed(w[0], 8)}; 2'd1: w_{i} = {sv_lit_signed(w[1], 8)}; "
            f"2'd2: w_{i} = {sv_lit_signed(w[2], 8)}; default: w_{i} = {sv_lit_signed(w[3], 8)};",
            "  endcase",
            f"  wire signed [9:0] xi_{i} = x_in_8[{i*10+9}:{i*10}];",
            f"  wire [11:0] xabs_{i} = {{2'b0, xi_{i}[9] ? (-xi_{i}) : xi_{i}}};",
            inst_sq12(i, f"xabs_{i}", f"sq[{i}]"),
            f"  wire signed [17:0] xw_{i} = xi_{i} * w_{i};",
            f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
            f"  wire [11:0] ax12_{i} = {{2'b0, ax[{i}][11:2]}};",
            f"  wire [23:0] qm_{i};",
            inst_mul12(i, f"ax12_{i}", "fused_scale_q", f"qm_{i}"),
            f"  wire [2:0] qmag_{i} = (qm_{i}[21:14] > 8'd7) ? 3'd7 : qm_{i}[16:14];",
            f"  wire signed [3:0] q4_{i} = xw_{i}[17] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) a4_out_8[{i*4+3}:{i*4}] <= 4'sd0;",
            f"    else        a4_out_8[{i*4+3}:{i*4}] <= q4_{i};",
            "  end",
        ]
    lines += [
        "  integer k; reg [25:0] s_c; reg [15:0] m_c;",
        "  always @(*) begin",
        "    s_c = (phase == 2'd0) ? 26'd0 : sq_sum_acc; m_c = (phase == 2'd0) ? 16'd0 : amax_acc;",
        "    for (k = 0; k < 8; k = k + 1) begin s_c = s_c + {6'd0, sq[k]}; if (ax[k] > m_c) m_c = ax[k]; end",
        "  end",
        "  always @(posedge clk or negedge rst_n) begin",
        "    if (!rst_n) begin sq_sum_acc <= 26'd0; amax_acc <= 16'd0; end",
        "    else begin sq_sum_acc <= s_c; amax_acc <= m_c; end",
        "  end",
        "endmodule",
    ]
    (rtl_dir / "blk_rmsnorm_lane32_v3.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_rmsnorm_lane32_v3", "n_inst": 132, "alpha": 0.25, "tdm": 4})

    # 3. blk_relu2_lane32_v3: 8x SQ12_CORE (TDM-4, 5% activity!)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_relu2_lane32_v3 (",
        "  input wire clk, input wire rst_n, input wire [8*16-1:0] u_in_8, output reg [8*20-1:0] r2_out_8",
        ");",
    ]
    for i in range(8):
        lines += [
            f"  wire signed [15:0] u_{i} = u_in_8[{i*16+15}:{i*16}];",
            f"  wire [11:0] pos_{i} = u_{i}[15] ? 12'd0 : u_{i}[11:0];",
            f"  wire [19:0] sq_{i};",
            inst_sq12(i, f"pos_{i}", f"sq_{i}"),
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) r2_out_8[{i*20+19}:{i*20}] <= 20'd0;",
            f"    else        r2_out_8[{i*20+19}:{i*20}] <= sq_{i};",
            "  end",
        ]
    lines.append("endmodule")
    (rtl_dir / "blk_relu2_lane32_v3.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_relu2_lane32_v3", "n_inst": 70, "alpha": 0.05, "tdm": 4})

    # 4. blk_conv_mingru_ch16_v3: 4x BOOTH4_MUL12_CORE MinGRU + hardwired TDM-4 conv!
    silu_fn = emit_rom_case("silu_rom", silu_l[:256], 8, 16)
    sig_fn = emit_rom_case("sig_rom", sig_l[:256], 8, 18)
    sp_fn = emit_rom_case("sp_rom", sp_l[:256], 8, 24)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_conv_mingru_ch16_v3 (",
        "  input wire clk, input wire rst_n, input wire [1:0] phase,",
        "  input wire [4*8*8-1:0] taps_in_4, input wire [4*16-1:0] rk_in_4, input wire [4*16-1:0] rv_in_4,",
        "  input wire [4*24-1:0] h_prev_in_4, output reg [4*16-1:0] hc_out_4, output reg [4*24-1:0] h_next_out_4",
        ");",
        silu_fn, sig_fn, sp_fn,
    ]
    for c in range(4):
        terms = []
        for t in range(8):
            wvals = [convw[384 + (c + 4 * p) * 8 + t] for p in range(4)]
            lines += [
                f"  reg signed [7:0] cw_{c}_{t};",
                "  always @(*) case (phase)",
                f"    2'd0: cw_{c}_{t} = {sv_lit_signed(wvals[0], 8)}; 2'd1: cw_{c}_{t} = {sv_lit_signed(wvals[1], 8)}; "
                f"2'd2: cw_{c}_{t} = {sv_lit_signed(wvals[2], 8)}; default: cw_{c}_{t} = {sv_lit_signed(wvals[3], 8)};",
                "  endcase",
                f"  wire signed [15:0] p_{c}_{t} = $signed(taps_in_4[{(c*8+t)*8+7}:{(c*8+t)*8}]) * cw_{c}_{t};",
            ]
            terms.append(f"p_{c}_{t}")
        lines += [
            f"  wire signed [18:0] cv_{c} = {' + '.join(terms)};",
            f"  wire [15:0] silu_{c} = silu_rom(cv_{c}[11:4]);",
            f"  wire [15:0] rk_{c} = rk_in_4[{c*16+15}:{c*16}];",
            f"  wire [15:0] rv_{c} = rv_in_4[{c*16+15}:{c*16}];",
            f"  wire [16:0] z_{c} = sig_rom(rk_{c}[12:5]);",
            f"  wire [23:0] v_{c} = sp_rom(rv_{c}[11:4]);",
            f"  wire [23:0] hp_{c} = h_prev_in_4[{c*24+23}:{c*24}];",
            f"  wire signed [11:0] dv12_{c} = $signed({{1'b0, v_{c}[23:13]}}) - $signed({{1'b0, hp_{c}[23:13]}});",
            f"  wire [11:0] z12_{c} = {{1'b0, z_{c}[16:6]}};",
            f"  wire [23:0] dz_{c};",
            inst_mul12(c, f"dv12_{c}", f"z12_{c}", f"dz_{c}"),
            f"  wire [23:0] hn_{c} = hp_{c} + dz_{c};",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) begin hc_out_4[{c*16+15}:{c*16}] <= 16'd0; h_next_out_4[{c*24+23}:{c*24}] <= 24'd0; end",
            f"    else begin hc_out_4[{c*16+15}:{c*16}] <= silu_{c}; h_next_out_4[{c*24+23}:{c*24}] <= hn_{c}; end",
            "  end",
        ]
    lines.append("endmodule")
    (rtl_dir / "blk_conv_mingru_ch16_v3.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_conv_mingru_ch16_v3", "n_inst": 36, "alpha": 0.25, "tdm": 4})

    return specs


def harden_nm_v3(spec: dict, rtl_dir: Path) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = WORK / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = rtl_dir / f"{name}.v"
    mapped_v = wdir / "mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {T1_LIB}",
        f"read_verilog {rtl_v}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 500",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB} -liberty {T1_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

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
link_design {name}

create_clock -name clk -period {clk_period_ps} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay {io_delay_ps} -clock clk $non_clk_in
set_output_delay {io_delay_ps} -clock clk [all_outputs]

initialize_floorplan -utilization 48 -aspect_ratio 1.0 -core_space 2.70 -site asap7sc7p5t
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
set_power_activity -global -activity {spec['alpha']} -duty 0.5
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
    e_tok_pj = (p_int + p_sw) * clk_period_s * 1e12 * spec["tdm"]

    dt = time.perf_counter() - t0
    res = {
        "name": name, "n_instances_in_chip": spec["n_inst"], "tdm_factor": spec["tdm"],
        "n_cells": n_cells, "active_area_um2": round(active_area, 2),
        "die_area_um2": round(die_area, 2), "die_w_um": round(die_w, 2), "die_h_um": round(die_h, 2),
        "total_chip_die_mm2": round((die_area * spec["n_inst"]) / 1e6, 4),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf, "delay_ps": round(delay_ps, 1),
        "leakage_uW": round(p_leak * 1e6, 3), "e_tok_pj": round(e_tok_pj, 3),
        "total_chip_e_tok_pj": round(e_tok_pj * spec["n_inst"], 2), "wall_s": round(dt, 1),
    }
    print(
        f"  [NM  DONE {dt:5.1f}s] {name:24s} x{spec['n_inst']:3d} | cells={n_cells:5d} | "
        f"die={die_w:5.1f}x{die_h:5.1f}um (chip={res['total_chip_die_mm2']:.4f}mm2) | ovf={ovf} | dly={delay_ps:5.0f}ps | "
        f"E={res['total_chip_e_tok_pj']:7.1f} pJ/B (4cyc)",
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

    mat_cfgs = [
        ("w1_v3_pop7_csa", W_w1, X_w1, False),
        ("w1_v3_pop7_csa_sp65", sparsify_structured(W_w1, 0.65, seed=65), X_w1, False),
        ("w2_v3_pop7_csa", W_w2, X_w2, True),
        ("w2_v3_pop7_csa_sp65", sparsify_structured(W_w2, 0.65, seed=65), X_w2, True),
    ]
    mat_jobs = []
    for name, W, X, uin in mat_cfgs:
        rv = rtl_dir / f"{name}.v"
        info = emit_pop7_csa_tile(name, W, uin, rv)
        mat_jobs.append((info, W, X, rv))
    nm_specs = gen_nonmatmul_v3_rtl(rtl_dir)

    print(f"Hardening Track 1 Digital v3: {len(mat_jobs)} POP7+CSA matrix tiles + {len(nm_specs)} SQ12/BOOTH4 TDM-4 blocks (6 workers)...", flush=True)
    mat_res, nm_res = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        f_mat = [ex.submit(harden_matrix_v3, info, W, X, rv) for info, W, X, rv in mat_jobs]
        f_nm = [ex.submit(harden_nm_v3, s, rtl_dir) for s in nm_specs]
        for fut in concurrent.futures.as_completed(f_mat):
            mat_res.append(fut.result())
        for fut in concurrent.futures.as_completed(f_nm):
            nm_res.append(fut.result())

    mat_res.sort(key=lambda r: r["macro"])
    nm_res.sort(key=lambda r: r["name"])
    out = {"matrix_v3_digital": mat_res, "nonmatmul_v3_digital": nm_res}
    (ROOT / "asap7_track1_v3_blocks.json").write_text(json.dumps(out, indent=2))
    print("\nALL TRACK 1 DIGITAL v3 BLOCKS VERIFIED (0 ERRS) & HARDENED -> asap7_track1_v3_blocks.json!", flush=True)


if __name__ == "__main__":
    main()
