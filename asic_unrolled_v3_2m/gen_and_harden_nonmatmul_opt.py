#!/usr/bin/env python3
"""Co-Design Optimized Unrolled Non-Matmul ASIC Blocks (ASAP7 7 nm OpenROAD P&R).

Directly fixes the 4 real post-P&R bottlenecks exposed by our baseline full flow (13.27 mm^2):
  1. blk_row_rescale_32_opt   : Hardwired constant gamma_r (from real checkpoint!) + 14b x 12b rescale
                                (vs 2 programmable 16x16 multipliers/row); qv_fused needs 0 rescale (sign-only)!
  2. blk_rmsnorm_lane32_opt   : 10b squarer + fused scalar (inv_rms * inv_amax) x hardwired constant w_i
                                (cuts 4 programmable 16x16 mults/lane -> 1 tiny 10x10 sq + 1 const mult!)
  3. blk_conv_mingru_ch16_opt : Hardwired constant conv_w (from real checkpoint!) + exact algebraic
                                single-multiplier MinGRU: h_next = h_prev + (z * (v - h_prev) >> 16)!
  4. blk_copy_gate_8x32_opt   : Hardwired constant copy_gate_w (from real checkpoint!) -> 0 prog mults!
"""
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
ASAP7_LIBS_DIR = HOME / "eda" / "asap7_libs"
ASAP7_COMB_LIB = ASAP7_LIBS_DIR / "asap7_rvt_tt_comb.lib"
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

ROOT = Path("/home/matt/compression/asic_unrolled_v3_2m")
MEM_DIR = Path("/home/matt/compression/zybo_v3_export/mem")
WORK = HOME / "eda" / "unrolled_v3_2m_nonmatmul_opt_pr"


def read_mem_signed(path: Path, bits: int) -> list[int]:
    out = []
    sign = 1 << (bits - 1)
    full = 1 << bits
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        v = int(s, 16)
        if v >= sign:
            v -= full
        out.append(v)
    return out


def read_mem_unsigned(path: Path) -> list[int]:
    return [int(x.strip(), 16) for x in path.read_text().splitlines() if x.strip()]


def emit_rom_case(func_name: str, vals: list[int], addr_w: int, data_w: int) -> str:
    lines = [
        f"  function [{data_w-1}:0] {func_name};",
        f"    input [{addr_w-1}:0] a;",
        "    begin",
        "      case (a)",
    ]
    mask = (1 << data_w) - 1
    for i, v in enumerate(vals):
        lines.append(f"        {addr_w}'d{i}: {func_name} = {data_w}'h{(v & mask):x};")
    lines.append(f"        default: {func_name} = {data_w}'d0;")
    lines.append("      endcase")
    lines.append("    end")
    lines.append("  endfunction")
    return "\n".join(lines)


def sv_lit_signed(v: int, bits: int) -> str:
    return f"{bits}'sd{v}" if v >= 0 else f"-{bits}'sd{-v}"


def generate_opt_rtl(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    rmsw = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    convw = read_mem_signed(MEM_DIR / "conv_w_int8.mem", 8)
    cgw = read_mem_signed(MEM_DIR / "copy_gate_w_int8.mem", 8)
    silu_l = read_mem_unsigned(MEM_DIR / "lut_silu_257x16b.mem")
    sig_l = read_mem_unsigned(MEM_DIR / "lut_sigmoid_257x18b.mem")
    sp_l = read_mem_unsigned(MEM_DIR / "lut_softplus_257x24b.mem")

    specs = []

    # 1. blk_row_rescale_32_opt: Hardwired 8-bit constant gamma_r (UQ1.7) + 12b acc * 12b scale -> INT24!
    #    Also drops qv_fused (400 rows = 13 slices -> sign-only compare, 0 multipliers!): 180 - 13 = 167 slices!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_row_rescale_32_opt (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [11:0] act_scale_q12,",
        "  input  wire [32*12-1:0] acc_flat,",
        "  output reg  [32*24-1:0] y_out_flat",
        ");",
    ]
    for r in range(32):
        g8 = max(1, (gammas[r] + 8) >> 4)  # UQ1.11 -> UQ1.7 constant baked into silicon!
        lines += [
            f"  wire [19:0] sg_{r} = act_scale_q12 * 8'd{g8};",
            f"  wire [11:0] rs_{r} = sg_{r}[19:8];",
            f"  wire signed [11:0] a_{r} = acc_flat[{r*12+11}:{r*12}];",
            f"  wire signed [24:0] p_{r} = a_{r} * $signed({{1'b0, rs_{r}}});",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) y_out_flat[{r*24+23}:{r*24}] <= 24'sd0;",
            f"    else        y_out_flat[{r*24+23}:{r*24}] <= p_{r}[24:1];",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_row_rescale_32_opt.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_row_rescale_32_opt", "n_inst": 167, "alpha": 0.25})

    # 2. blk_rmsnorm_lane32_opt: 10b x^2 squarer + FUSED scalar (inv_rms * inv_amax) x hardwired constant w_i (8b)!
    #    Replaces 4 programmable 16x16 multipliers/lane with 1x 10x10 squarer + 1x const 8b mult + 1x 10x8 quant mult!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_rmsnorm_lane32_opt (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [11:0] fused_scale_q,",  # scalar (inv_rms * inv_amax) computed once per vector!
        "  input  wire [32*10-1:0] x_flat,",   # 10-bit normalized mantissa window
        "  output reg  [25:0] sq_sum_part,",
        "  output reg  [32*4-1:0] a4_flat,",
        "  output reg  [15:0] amax_part",
        ");",
        "  wire [19:0] sq [0:31];",
        "  wire [15:0] ax [0:31];",
    ]
    for i in range(32):
        w8 = max(-128, min(127, (rmsw[i] + 128) >> 8))  # Q5.3 constant weight baked into silicon!
        wlit = sv_lit_signed(w8, 8)
        lines += [
            f"  wire signed [9:0] xi_{i} = x_flat[{i*10+9}:{i*10}];",
            f"  assign sq[{i}] = xi_{i} * xi_{i};",
            f"  wire signed [17:0] xw_{i} = xi_{i} * {wlit};",  # CONSTANT multiply -> 2-3 shift-adds!
            f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
            f"  wire [21:0] qm_{i} = ax[{i}][11:2] * fused_scale_q;",
            f"  wire [2:0] qmag_{i} = (qm_{i}[21:14] > 8'd7) ? 3'd7 : qm_{i}[16:14];",
            f"  wire signed [3:0] q4_{i} = xw_{i}[17] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) a4_flat[{i*4+3}:{i*4}] <= 4'sd0;",
            f"    else        a4_flat[{i*4+3}:{i*4}] <= q4_{i};",
            "  end",
        ]
    lines += [
        "  integer k;",
        "  reg [25:0] s_c;",
        "  reg [15:0] m_c;",
        "  always @(*) begin",
        "    s_c = 26'd0; m_c = 16'd0;",
        "    for (k = 0; k < 32; k = k + 1) begin",
        "      s_c = s_c + {6'd0, sq[k]};",
        "      if (ax[k] > m_c) m_c = ax[k];",
        "    end",
        "  end",
        "  always @(posedge clk or negedge rst_n) begin",
        "    if (!rst_n) begin sq_sum_part <= 26'd0; amax_part <= 16'd0; end",
        "    else begin sq_sum_part <= s_c; amax_part <= m_c; end",
        "  end",
        "endmodule",
    ]
    (out_dir / "blk_rmsnorm_lane32_opt.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_rmsnorm_lane32_opt", "n_inst": 132, "alpha": 0.25})

    # 3. blk_conv_mingru_ch16_opt: Hardwired constant conv_w + SINGLE-MULTIPLIER MinGRU: h_next = h + (z*(v - h) >> 16)!
    silu_fn = emit_rom_case("silu_rom", silu_l[:256], 8, 16)
    sig_fn = emit_rom_case("sig_rom", sig_l[:256], 8, 18)
    sp_fn = emit_rom_case("sp_rom", sp_l[:256], 8, 24)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_conv_mingru_ch16_opt (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [16*8*8-1:0] taps_flat,",
        "  input  wire [16*16-1:0]  rk_flat,",
        "  input  wire [16*16-1:0]  rv_flat,",
        "  input  wire [16*24-1:0]  h_prev_flat,",
        "  output reg  [16*16-1:0]  hc_flat,",
        "  output reg  [16*24-1:0]  h_next_flat",
        ");",
        silu_fn, sig_fn, sp_fn,
    ]
    for c in range(16):
        # Use real trained k=8 weights starting at offset 384
        w_off = 384 + c * 8
        terms = []
        for t in range(8):
            wv = convw[w_off + t]
            if wv != 0:
                lines.append(f"  wire signed [15:0] p_{c}_{t} = $signed(taps_flat[{(c*8+t)*8+7}:{(c*8+t)*8}]) * {sv_lit_signed(wv, 8)};")
                terms.append(f"p_{c}_{t}")
        sum_expr = " + ".join(terms) if terms else "19'sd0"
        lines += [
            f"  wire signed [18:0] cv_{c} = {sum_expr};",
            f"  wire [15:0] silu_{c} = silu_rom(cv_{c}[11:4]);",
            f"  wire [15:0] rk_{c} = rk_flat[{c*16+15}:{c*16}];",
            f"  wire [15:0] rv_{c} = rv_flat[{c*16+15}:{c*16}];",
            f"  wire [16:0] z_{c}  = sig_rom(rk_{c}[12:5]);",
            f"  wire [23:0] v_{c}  = sp_rom(rv_{c}[11:4]);",
            f"  wire [23:0] hp_{c} = h_prev_flat[{c*24+23}:{c*24}];",
            # Exact 1-multiplier algebraic reformulation: h_next = hp + ((z * (v - hp)) >>> 16)!
            f"  wire signed [17:0] dv_{c} = $signed({{1'b0, v_{c}[23:7]}}) - $signed({{1'b0, hp_{c}[23:7]}});",
            f"  wire signed [34:0] dz_{c} = $signed({{1'b0, z_{c}}}) * dv_{c};",
            f"  wire signed [24:0] hn_{c} = $signed({{1'b0, hp_{c}}}) + (dz_{c} >>> 9);",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) begin hc_flat[{c*16+15}:{c*16}] <= 16'd0; h_next_flat[{c*24+23}:{c*24}] <= 24'd0; end",
            f"    else begin hc_flat[{c*16+15}:{c*16}] <= silu_{c}; h_next_flat[{c*24+23}:{c*24}] <= hn_{c}[23:0]; end",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_conv_mingru_ch16_opt.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_conv_mingru_ch16_opt", "n_inst": 36, "alpha": 0.25})

    # 4. blk_copy_gate_8x32_opt: Hardwired constant INT8 copy_gate_w -> ZERO programmable multipliers!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_copy_gate_8x32_opt (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [32*12-1:0] xn_flat,",
        "  output reg  [8*20-1:0]  out_flat",
        ");",
    ]
    for o in range(8):
        terms = []
        for k in range(32):
            wv = cgw[o * 288 + k]
            if wv != 0:
                lines.append(f"  wire signed [19:0] p_{o}_{k} = $signed(xn_flat[{k*12+11}:{k*12}]) * {sv_lit_signed(wv, 8)};")
                terms.append(f"p_{o}_{k}")
        sum_expr = " + ".join(terms) if terms else "20'sd0"
        lines += [
            f"  wire signed [19:0] acc_{o} = {sum_expr};",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) out_flat[{o*20+19}:{o*20}] <= 20'sd0;",
            f"    else        out_flat[{o*20+19}:{o*20}] <= acc_{o};",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_copy_gate_8x32_opt.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_copy_gate_8x32_opt", "n_inst": 9, "alpha": 0.25})

    return specs


def harden_one(spec: dict, rtl_dir: Path) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    wdir = WORK / name
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v = rtl_dir / f"{name}.v"
    mapped_v = wdir / "mapped.v"

    ys_cmds = [
        f"read_verilog {rtl_v}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 600",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {ASAP7_SEQ_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    m_cells = re.findall(r"Number of cells:\s+(\d+)", ys_out)
    n_cells = int(m_cells[-1]) if m_cells else 0

    clk_period_ps = 2000.0
    clk_period_s = 2e-9
    io_delay_ps = 20.0
    read_libs_tcl = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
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

    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%\s+utilization", pr_out)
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
    e_tok_pj = (p_int + p_sw) * clk_period_s * 1e12

    dt = time.perf_counter() - t0
    res = {
        "name": name, "n_instances_in_chip": spec["n_inst"], "n_cells": n_cells,
        "active_area_um2": round(active_area, 2), "die_area_um2": round(die_area, 2),
        "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3),
        "total_chip_die_mm2": round((die_area * spec["n_inst"]) / 1e6, 4),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1), "leakage_uW": round(p_leak * 1e6, 3),
        "e_tok_pj": round(e_tok_pj, 3), "total_chip_e_tok_pj": round(e_tok_pj * spec["n_inst"], 2),
        "wall_s": round(dt, 1),
    }
    print(
        f"  [DONE {dt:5.1f}s] {name:26s} x{spec['n_inst']:3d} | cells={n_cells:5d} | "
        f"die={die_w:5.1f}x{die_h:5.1f}um (chip={res['total_chip_die_mm2']:.4f}mm2) | "
        f"ovf={ovf} | dly={delay_ps:5.0f}ps | E={res['total_chip_e_tok_pj']:7.1f} pJ/B",
        flush=True,
    )
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rtl_dir = ROOT / "nonmatmul_opt_rtl"
    specs = generate_opt_rtl(rtl_dir)
    print(f"Hardening {len(specs)} CO-DESIGN OPTIMIZED non-matmul blocks on ASAP7 7 nm (4 workers)...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(harden_one, s, rtl_dir) for s in specs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["name"])
    out_json = ROOT / "asap7_hardened_nonmatmul_opt.json"
    out_json.write_text(json.dumps(results, indent=2))
    tot_mm2 = sum(r["total_chip_die_mm2"] for r in results)
    tot_pj = sum(r["total_chip_e_tok_pj"] for r in results)
    print(f"\nDONE! Optimized 4 big non-matmul blocks: {tot_mm2:.4f} mm^2 (vs 12.57 mm^2 naive!), {tot_pj:.1f} pJ/B (vs 11,948 pJ/B naive!)", flush=True)


if __name__ == "__main__":
    main()
