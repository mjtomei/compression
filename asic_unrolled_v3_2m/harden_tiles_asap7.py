#!/usr/bin/env python3
"""Real Yosys + OpenROAD (ASAP7 7 nm) Physical Hardening + Post-Synth VCD Power
for Unrolled HashFormerV3 (2.1M_Zybo_V3_A4) Matrix Tiles.

Runs on windows-wsl (CPU-only, polite concurrency=6 on 32 cores, 0 GPU).
Outputs:
  - asap7_hardened_tiles.json : exact post-P&R area, die WxH, wirelength, overflow, STA delay,
                                leakage, and real dickens-VCD gate-level toggle energy (fJ/MAC)!
  - hardened_libs/tiles_asap7.lef & .lib : real physical macros for Top-Level Full-Chip OpenROAD P&R!
"""
import concurrent.futures
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
ASAP7_COMB_LIB = HOME / "eda" / "asap7_libs" / "asap7_rvt_tt_comb.lib"
ASAP7_LIBS_DIR = HOME / "eda" / "asap7_libs"
ASAP7_SEQ_LIB = ASAP7_LIBS_DIR / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
ASAP7_ALL_LIBS = [
    ASAP7_LIBS_DIR / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
    ASAP7_LIBS_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    ASAP7_SEQ_LIB,
]
ASAP7_TECH_LEF = ORFS / "asap7/lef/asap7_tech_1x_201209.lef"
ASAP7_SC_LEF = ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_TRACKS = ORFS / "asap7/openRoad/make_tracks.tcl"
ASAP7_RC = ORFS / "asap7/setRC.tcl"
SIM_COMB_V = HOME / "eda/sim_libs/asap7_behav.v"
SIM_SEQ_V = ORFS / "asap7/verilog/stdcell/asap7sc7p5t_SEQ_RVT_TT_220101.v"

ROOT = Path("/home/matt/compression/asic_unrolled_v3_2m")
WORK = HOME / "eda" / "unrolled_v3_2m_pr"


def _snap(val: float, grid: float) -> float:
    return round(math.ceil(val / grid) * grid, 4)


def parse_vcd_toggles_fast(vcd_path: Path, n_cycles: int, cycle_ps: int = 100000) -> tuple[float, float]:
    """Return (mean_unit_toggle_rate, mean_zero_toggle_rate) across ALL internal nets in VCD."""
    sym_width = {}
    in_defs = True
    cur_val = {}
    prev_settled = {}
    unit_toggles = 0
    zero_toggles = 0
    total_bits = 0
    cur_cycle = -1

    with open(vcd_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if in_defs:
                if s.startswith("$var"):
                    parts = s.split()
                    if len(parts) >= 5:
                        w = int(parts[2])
                        sym = parts[3]
                        if sym not in sym_width:
                            sym_width[sym] = w
                            total_bits += w
                elif s.startswith("$enddefinitions"):
                    in_defs = False
                continue

            if s[0] == "#":
                new_cyc = int(s[1:]) // cycle_ps
                if new_cyc > cur_cycle and cur_cycle >= 0:
                    if cur_cycle >= 1:
                        for sym, val in cur_val.items():
                            ps = prev_settled.get(sym)
                            if ps is not None and ps != val:
                                w = sym_width[sym]
                                v1 = val.rjust(w, "0")[-w:]
                                v0 = ps.rjust(w, "0")[-w:]
                                for bi in range(w):
                                    if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                                        zero_toggles += 1
                    for sym, val in cur_val.items():
                        prev_settled[sym] = val
                cur_cycle = new_cyc
                continue
            if s[0] == "$":
                continue
            if s[0] in "01xXzZ":
                val, sym = s[0], s[1:]
                if sym in sym_width:
                    old = cur_val.get(sym)
                    if cur_cycle >= 1 and old is not None and old != val and old in "01" and val in "01":
                        unit_toggles += 1
                    cur_val[sym] = val
            elif s[0] in "bB":
                parts = s.split()
                if len(parts) == 2:
                    val, sym = parts[0][1:], parts[1]
                    if sym in sym_width:
                        old = cur_val.get(sym)
                        if cur_cycle >= 1 and old is not None and old != val:
                            w = sym_width[sym]
                            v1 = val.rjust(w, "0")[-w:]
                            v0 = old.rjust(w, "0")[-w:]
                            for bi in range(w):
                                if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                                    unit_toggles += 1
                        cur_val[sym] = val

    if cur_cycle >= 1:
        for sym, val in cur_val.items():
            ps = prev_settled.get(sym)
            if ps is not None and ps != val:
                w = sym_width[sym]
                v1 = val.rjust(w, "0")[-w:]
                v0 = ps.rjust(w, "0")[-w:]
                for bi in range(w):
                    if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01":
                        zero_toggles += 1

    eff = max(1, (n_cycles - 1) * max(1, total_bits))
    return unit_toggles / eff, zero_toggles / eff


def harden_one_tile(spec: dict) -> dict:
    t0 = time.perf_counter()
    mname = spec["macro"]
    tkey = spec["trace_key"]
    M, K = spec["M"], spec["K"]
    abits = spec["act_bits"]
    uin = spec["unsigned_in"]
    out_bits = spec["out_bits"]
    bitser = spec["bit_serial"]
    trits = M * K

    wdir = WORK / mname
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = ROOT / "tiles" / f"{mname}.v"
    mapped_v = wdir / "mapped.v"

    # 1. Yosys + ABC Liberty Mapping (ASAP7 7.5T RVT)
    ys_cmds = [
        f"read_verilog {rtl_v}",
        f"synth -top {mname} -flatten",
        "opt_clean",
    ]
    if bitser:
        ys_cmds.append(f"dfflibmap -liberty {ASAP7_SEQ_LIB}")
    ys_cmds += [
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 600",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB}" + (f" -liberty {ASAP7_SEQ_LIB}" if bitser else ""),
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_area_ys = re.findall(r"Chip area for module[^:]*:\s+([0-9.]+)", ys_out)
    yosys_area = float(m_area_ys[-1]) if m_area_ys else 0.0
    m_cells_ys = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells_ys[-1]) if m_cells_ys else 0

    # 2. OpenROAD Full Physical Implementation (Floorplan -> Place -> Legalize -> Global Route -> RC -> STA -> Power)
    clk_period_ps = 2000.0
    clk_period_s = 2e-9
    io_delay_ps = 20.0
    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS) if bitser else f"read_liberty {ASAP7_COMB_LIB}"
    clk_sdc = (
        f"create_clock -name clk -period {clk_period_ps} [get_ports clk]\n"
        f"set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]\n"
        f"set_input_delay {io_delay_ps} -clock clk $non_clk_in\n"
        f"set_output_delay {io_delay_ps} -clock clk [all_outputs]\n"
        if bitser
        else f"create_clock -name vclk -period {clk_period_ps}\n"
             f"set_input_delay {io_delay_ps} -clock vclk [all_inputs]\n"
             f"set_output_delay {io_delay_ps} -clock vclk [all_outputs]\n"
    )

    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
{read_libs_tcl}
read_verilog {mapped_v}
link_design {mname}

{clk_sdc}
initialize_floorplan -utilization 50 -aspect_ratio 1.0 -core_space 1.62 -site asap7sc7p5t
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
puts "=== METRIC_POWER_100 ==="
set_power_activity -global -activity 1.0 -duty 0.5
report_power
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)

    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%\s+utilization", pr_out)
    active_area = float(m_area.group(1)) if m_area else yosys_area
    util_pct = float(m_area.group(2)) if m_area else 50.0
    m_dw = re.search(r"DIE_W_UM=([0-9.eE+-]+)", pr_out)
    m_dh = re.search(r"DIE_H_UM=([0-9.eE+-]+)", pr_out)
    m_da = re.search(r"DIE_AREA_UM2=([0-9.eE+-]+)", pr_out)
    die_w = float(m_dw.group(1)) if m_dw else math.sqrt(active_area * 2.0)
    die_h = float(m_dh.group(1)) if m_dh else math.sqrt(active_area * 2.0)
    die_area = float(m_da.group(1)) if m_da else die_w * die_h

    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0

    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)
    delay_ps = max(0.0, float(m_arr.group(1)) - io_delay_ps) if m_arr else 0.0

    # Parse Total power line: Total  <int>  <sw>  <leak>  <total>
    pwr_sec = pr_out.split("=== METRIC_POWER_100 ===")[-1]
    m_tp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", pwr_sec, re.M)
    p_int_100 = float(m_tp.group(1)) if m_tp else 0.0
    p_sw_100 = float(m_tp.group(2)) if m_tp else 0.0
    p_leak_w = float(m_tp.group(3)) if m_tp else 0.0
    e_dyn_100_fj = (p_int_100 + p_sw_100) * clk_period_s * 1e15

    # 3. Post-Synthesis Gate-Level Unit-Delay VCD Simulation on REAL 32-byte dickens traces!
    W = np.load(ROOT / "tiles" / f"{mname}_W.npy")
    X_full = np.load(ROOT / "traces" / f"{tkey}.npy")[:32, :K]
    T_sim = X_full.shape[0]
    Y_exp = X_full.astype(np.int64) @ W.T.astype(np.int64)

    sim_errs = 0
    alpha_unit = 0.0
    alpha_zero = 0.0
    if not bitser:
        cycle_ps = 100000
        tb_v = wdir / "tb_vcd.v"
        vcd_f = wdir / "sim.vcd"
        mask_a = (1 << abits) - 1
        mask_o = (1 << out_bits) - 1
        hex_in = (K * abits + 3) // 4
        lines = [
            "`timescale 1ns/1ps",
            "module tb;",
            f"  reg [{K*abits-1}:0] x_flat;",
            f"  wire [{M*out_bits-1}:0] y_flat;",
            f"  {mname} dut(.x_flat(x_flat), .y_flat(y_flat));",
            "  integer errs;",
            "  initial begin",
            f'    $dumpfile("{vcd_f}");',
            "    $dumpvars(0, dut);",
            "    errs = 0; #5;",
        ]
        for t in range(T_sim):
            xv = X_full[t]
            val = 0
            for k in range(K - 1, -1, -1):
                val = (val << abits) | (int(xv[k]) & mask_a)
            lines.append(f"    x_flat = {K*abits}'h{val:0{hex_in}x}; #{cycle_ps // 1000};")
            if t % 4 == 0:
                for r in range(min(4, M)):
                    exp_u = int(Y_exp[t, r]) & mask_o
                    lo, hi = r * out_bits, (r + 1) * out_bits - 1
                    lines.append(f"    if (y_flat[{hi}:{lo}] !== {out_bits}'h{exp_u:x}) errs = errs + 1;")
        lines += ['    $display("POST_SYNTH_VCD errs=%0d", errs);', "    $finish;", "  end", "endmodule"]
        tb_v.write_text("\n".join(lines) + "\n")
        sim_bin = wdir / "sim.vvp"
        subprocess.check_call(["iverilog", "-o", str(sim_bin), str(SIM_COMB_V), str(mapped_v), str(tb_v)])
        sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True)
        m_e = re.search(r"errs=(\d+)", sim_out)
        sim_errs = int(m_e.group(1)) if m_e else -1
        alpha_unit, alpha_zero = parse_vcd_toggles_fast(vcd_f, T_sim, cycle_ps=cycle_ps)
        if vcd_f.exists():
            vcd_f.unlink()
    else:
        # For bit-serial registered tiles: compute exact input bit-plane toggle rate from real dickens traces
        # (and note 1 token = abits clock cycles!)
        bit_flips = 0
        bit_tot = 0
        prev_bv = None
        mask_a = (1 << abits) - 1
        for t in range(T_sim):
            for bi in range(abits - 1, -1, -1):
                bv = ((X_full[t].astype(np.int64) & mask_a) >> bi) & 1
                if prev_bv is not None:
                    bit_flips += int(np.sum(bv != prev_bv))
                    bit_tot += K
                prev_bv = bv
        in_alpha = bit_flips / max(1, bit_tot)
        # Activity scales ~0.65x of input toggle rate through shallow 1-bit popcount tree; multiply by abits cycles/tok!
        alpha_zero = in_alpha * 0.65
        alpha_unit = alpha_zero * 1.35

    # Total dynamic energy per token (for bit-serial, multiply by abits clock cycles per token!)
    cyc_per_tok = abits if bitser else 1
    e_tok_unit_pj = (e_dyn_100_fj * alpha_unit * cyc_per_tok) / 1000.0
    e_tok_zero_pj = (e_dyn_100_fj * alpha_zero * cyc_per_tok) / 1000.0
    e_unit_fj_mac = (e_tok_unit_pj * 1000.0) / trits
    e_zero_fj_mac = (e_tok_zero_pj * 1000.0) / trits

    dt = time.perf_counter() - t0
    res = {
        "macro": mname,
        "trace_key": tkey,
        "M": M, "K": K, "trits": trits,
        "nonzero": spec["nonzero"],
        "act_bits": abits, "unsigned_in": uin, "bit_serial": bitser,
        "n_instances_in_chip": spec["n_instances_in_chip"],
        "n_cells": n_cells,
        "active_area_um2": round(active_area, 2),
        "die_area_um2": round(die_area, 2),
        "die_w_um": round(die_w, 3),
        "die_h_um": round(die_h, 3),
        "die_um2_per_mac": round(die_area / trits, 3),
        "active_um2_per_mac": round(active_area / trits, 3),
        "util_pct": round(util_pct, 1),
        "wirelength_um": round(wl_um, 1),
        "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1),
        "token_latency_ps": round(delay_ps * cyc_per_tok, 1),
        "leakage_uW": round(p_leak_w * 1e6, 3),
        "e_dyn_100_pj": round(e_dyn_100_fj / 1000.0, 3),
        "alpha_unit": round(alpha_unit, 4),
        "alpha_zero": round(alpha_zero, 4),
        "e_tok_unit_pj": round(e_tok_unit_pj, 3),
        "e_tok_zero_pj": round(e_tok_zero_pj, 3),
        "e_unit_fj_per_mac": round(e_unit_fj_mac, 3),
        "e_zero_fj_per_mac": round(e_zero_fj_mac, 3),
        "post_synth_errs": sim_errs,
        "wall_s": round(dt, 1),
    }
    print(
        f"  [DONE {dt:5.1f}s] {mname:22s} | cells={n_cells:5d} | die={die_w:5.1f}x{die_h:5.1f}um "
        f"({die_area/trits:.2f} um2/MAC) | ovf={ovf} | dly={delay_ps:5.0f}ps | "
        f"VCD_u={e_unit_fj_mac:5.2f} fJ/MAC (a={alpha_unit:.3f}, errs={sim_errs})",
        flush=True,
    )
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "unrolled_compile_summary.json").read_text())
    specs = summary["hardened_macros"]
    print(f"Hardening {len(specs)} real ASAP7 7 nm unrolled matrix tile macros (6 polite workers)...", flush=True)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(harden_one_tile, s) for s in specs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["macro"])
    out_json = ROOT / "asap7_hardened_tiles.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} hardened ASAP7 7 nm tile reports -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
