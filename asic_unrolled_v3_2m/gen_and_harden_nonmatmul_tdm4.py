#!/usr/bin/env python3
"""Experiment A: 4-Cycle Time-Multiplexed (TDM-4) Non-Matmul Blocks for Bit-Serial A4!

In our verified Bit-Serial A4 chip (`chip_bitser_2m`), each token takes 4 clock cycles (4 bit-planes),
leaving all token-rate non-matmul blocks (4.29 mm^2 = 57% of macro area!) sitting 75% idle!

This script generates & hardens 4:1 time-multiplexed (1/4 parallel lanes x 4 cycles/token) versions of
ALL 5 big non-matmul blocks on real ASAP7 7 nm OpenROAD P&R (with honest 4-cycle per-byte energy!):
  1. blk_row_rescale_32_tdm4   : 8 lanes/cyc x 4 cyc = 32 rows/tok  (x167 slices)
  2. blk_rmsnorm_lane32_tdm4   : 8 lanes/cyc x 4 cyc = 32 ch/tok    (x132 slices)
  3. blk_conv_mingru_ch16_tdm4 : 4 ch/cyc    x 4 cyc = 16 ch/tok    (x36 slices)
  4. blk_relu2_lane32_tdm4     : 8 lanes/cyc x 4 cyc = 32 ch/tok    (x70 slices, 5% active!)
  5. blk_copy_gate_8x32_tdm4   : 2 heads/cyc x 4 cyc = 8 heads/tok  (x9 slices)
  6. blk_bigram_emb_32_tdm4    : 8 lanes/cyc x 4 cyc = 32 ch/tok    (x9 slices)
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
WORK = HOME / "eda" / "unrolled_v3_2m_nonmatmul_tdm4_pr"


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


def generate_tdm4_rtl(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gammas = read_mem_unsigned(MEM_DIR / "gamma_uq1_11.mem")
    rmsw = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    convw = read_mem_signed(MEM_DIR / "conv_w_int8.mem", 8)
    cgw = read_mem_signed(MEM_DIR / "copy_gate_w_int8.mem", 8)
    silu_l = read_mem_unsigned(MEM_DIR / "lut_silu_257x16b.mem")
    sig_l = read_mem_unsigned(MEM_DIR / "lut_sigmoid_257x18b.mem")
    sp_l = read_mem_unsigned(MEM_DIR / "lut_softplus_257x24b.mem")

    specs = []

    # 1. blk_row_rescale_32_tdm4: 8 parallel rescalers x 4 cycles = 32 rows/tok!
    #    Each lane selects 1 of 4 hardwired 8-bit gamma_r constants via phase[1:0]!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_row_rescale_32_tdm4 (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [1:0]  phase,",
        "  input  wire [11:0] act_scale_q12,",
        "  input  wire [8*12-1:0] acc_in_8,",
        "  output reg  [8*24-1:0] y_out_8",
        ");",
    ]
    for r in range(8):
        g = [max(1, (gammas[r + 8 * p] + 8) >> 4) for p in range(4)]
        lines += [
            f"  reg [7:0] g_{r};",
            "  always @(*) case (phase)",
            f"    2'd0: g_{r} = 8'd{g[0]};",
            f"    2'd1: g_{r} = 8'd{g[1]};",
            f"    2'd2: g_{r} = 8'd{g[2]};",
            f"    default: g_{r} = 8'd{g[3]};",
            "  endcase",
            f"  wire [19:0] sg_{r} = act_scale_q12 * g_{r};",
            f"  wire [11:0] rs_{r} = sg_{r}[19:8];",
            f"  wire signed [11:0] a_{r} = acc_in_8[{r*12+11}:{r*12}];",
            f"  wire signed [24:0] p_{r} = a_{r} * $signed({{1'b0, rs_{r}}});",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) y_out_8[{r*24+23}:{r*24}] <= 24'sd0;",
            f"    else        y_out_8[{r*24+23}:{r*24}] <= p_{r}[24:1];",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_row_rescale_32_tdm4.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_row_rescale_32_tdm4", "n_inst": 167, "alpha": 0.25, "tdm": 4})

    # 2. blk_rmsnorm_lane32_tdm4: 8 lanes/cyc x 4 cyc = 32 channels/tok!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_rmsnorm_lane32_tdm4 (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [1:0]  phase,",
        "  input  wire [11:0] fused_scale_q,",
        "  input  wire [8*10-1:0] x_in_8,",
        "  output reg  [25:0] sq_sum_acc,",
        "  output reg  [8*4-1:0] a4_out_8,",
        "  output reg  [15:0] amax_acc",
        ");",
        "  wire [19:0] sq [0:7];",
        "  wire [15:0] ax [0:7];",
    ]
    for i in range(8):
        w = [max(-128, min(127, (rmsw[i + 8 * p] + 128) >> 8)) for p in range(4)]
        lines += [
            f"  reg signed [7:0] w_{i};",
            "  always @(*) case (phase)",
            f"    2'd0: w_{i} = {sv_lit_signed(w[0], 8)};",
            f"    2'd1: w_{i} = {sv_lit_signed(w[1], 8)};",
            f"    2'd2: w_{i} = {sv_lit_signed(w[2], 8)};",
            f"    default: w_{i} = {sv_lit_signed(w[3], 8)};",
            "  endcase",
            f"  wire signed [9:0] xi_{i} = x_in_8[{i*10+9}:{i*10}];",
            f"  assign sq[{i}] = xi_{i} * xi_{i};",
            f"  wire signed [17:0] xw_{i} = xi_{i} * w_{i};",
            f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
            f"  wire [21:0] qm_{i} = ax[{i}][11:2] * fused_scale_q;",
            f"  wire [2:0] qmag_{i} = (qm_{i}[21:14] > 8'd7) ? 3'd7 : qm_{i}[16:14];",
            f"  wire signed [3:0] q4_{i} = xw_{i}[17] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) a4_out_8[{i*4+3}:{i*4}] <= 4'sd0;",
            f"    else        a4_out_8[{i*4+3}:{i*4}] <= q4_{i};",
            "  end",
        ]
    lines += [
        "  integer k;",
        "  reg [25:0] s_c;",
        "  reg [15:0] m_c;",
        "  always @(*) begin",
        "    s_c = (phase == 2'd0) ? 26'd0 : sq_sum_acc;",
        "    m_c = (phase == 2'd0) ? 16'd0 : amax_acc;",
        "    for (k = 0; k < 8; k = k + 1) begin",
        "      s_c = s_c + {6'd0, sq[k]};",
        "      if (ax[k] > m_c) m_c = ax[k];",
        "    end",
        "  end",
        "  always @(posedge clk or negedge rst_n) begin",
        "    if (!rst_n) begin sq_sum_acc <= 26'd0; amax_acc <= 16'd0; end",
        "    else begin sq_sum_acc <= s_c; amax_acc <= m_c; end",
        "  end",
        "endmodule",
    ]
    (out_dir / "blk_rmsnorm_lane32_tdm4.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_rmsnorm_lane32_tdm4", "n_inst": 132, "alpha": 0.25, "tdm": 4})

    # 3. blk_conv_mingru_ch16_tdm4: 4 ch/cyc x 4 cyc = 16 ch/tok!
    silu_fn = emit_rom_case("silu_rom", silu_l[:256], 8, 16)
    sig_fn = emit_rom_case("sig_rom", sig_l[:256], 8, 18)
    sp_fn = emit_rom_case("sp_rom", sp_l[:256], 8, 24)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_conv_mingru_ch16_tdm4 (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [1:0] phase,",
        "  input  wire [4*8*8-1:0] taps_in_4,",
        "  input  wire [4*16-1:0]  rk_in_4,",
        "  input  wire [4*16-1:0]  rv_in_4,",
        "  input  wire [4*24-1:0]  h_prev_in_4,",
        "  output reg  [4*16-1:0]  hc_out_4,",
        "  output reg  [4*24-1:0]  h_next_out_4",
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
                f"    2'd0: cw_{c}_{t} = {sv_lit_signed(wvals[0], 8)};",
                f"    2'd1: cw_{c}_{t} = {sv_lit_signed(wvals[1], 8)};",
                f"    2'd2: cw_{c}_{t} = {sv_lit_signed(wvals[2], 8)};",
                f"    default: cw_{c}_{t} = {sv_lit_signed(wvals[3], 8)};",
                "  endcase",
                f"  wire signed [15:0] p_{c}_{t} = $signed(taps_in_4[{(c*8+t)*8+7}:{(c*8+t)*8}]) * cw_{c}_{t};",
            ]
            terms.append(f"p_{c}_{t}")
        lines += [
            f"  wire signed [18:0] cv_{c} = {' + '.join(terms)};",
            f"  wire [15:0] silu_{c} = silu_rom(cv_{c}[11:4]);",
            f"  wire [15:0] rk_{c} = rk_in_4[{c*16+15}:{c*16}];",
            f"  wire [15:0] rv_{c} = rv_in_4[{c*16+15}:{c*16}];",
            f"  wire [16:0] z_{c}  = sig_rom(rk_{c}[12:5]);",
            f"  wire [23:0] v_{c}  = sp_rom(rv_{c}[11:4]);",
            f"  wire [23:0] hp_{c} = h_prev_in_4[{c*24+23}:{c*24}];",
            f"  wire signed [17:0] dv_{c} = $signed({{1'b0, v_{c}[23:7]}}) - $signed({{1'b0, hp_{c}[23:7]}});",
            f"  wire signed [34:0] dz_{c} = $signed({{1'b0, z_{c}}}) * dv_{c};",
            f"  wire signed [24:0] hn_{c} = $signed({{1'b0, hp_{c}}}) + (dz_{c} >>> 9);",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) begin hc_out_4[{c*16+15}:{c*16}] <= 16'd0; h_next_out_4[{c*24+23}:{c*24}] <= 24'd0; end",
            f"    else begin hc_out_4[{c*16+15}:{c*16}] <= silu_{c}; h_next_out_4[{c*24+23}:{c*24}] <= hn_{c}[23:0]; end",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_conv_mingru_ch16_tdm4.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_conv_mingru_ch16_tdm4", "n_inst": 36, "alpha": 0.25, "tdm": 4})

    # 4. blk_relu2_lane32_tdm4: 8 squarers/cyc x 4 cyc = 32 ch/tok (95% zero-gated!)
    lines = [
        "`timescale 1ns/1ps",
        "module blk_relu2_lane32_tdm4 (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [8*16-1:0] u_in_8,",
        "  output reg  [8*20-1:0] r2_out_8",
        ");",
    ]
    for i in range(8):
        lines += [
            f"  wire signed [15:0] u_{i} = u_in_8[{i*16+15}:{i*16}];",
            f"  wire [11:0] pos_{i} = u_{i}[15] ? 12'd0 : u_{i}[11:0];",
            f"  wire [23:0] sq_{i}  = pos_{i} * pos_{i};",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) r2_out_8[{i*20+19}:{i*20}] <= 20'd0;",
            f"    else        r2_out_8[{i*20+19}:{i*20}] <= sq_{i}[23:4];",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_relu2_lane32_tdm4.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_relu2_lane32_tdm4", "n_inst": 70, "alpha": 0.05, "tdm": 4})

    # 5. blk_copy_gate_8x32_tdm4: 2 heads/cyc x 4 cyc = 8 heads/tok!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_copy_gate_8x32_tdm4 (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [1:0] phase,",
        "  input  wire [32*12-1:0] xn_flat,",
        "  output reg  [2*20-1:0]  out_2",
        ");",
    ]
    for o in range(2):
        terms = []
        for k in range(32):
            wvals = [cgw[(o + 2 * p) * 288 + k] for p in range(4)]
            lines += [
                f"  reg signed [7:0] gw_{o}_{k};",
                "  always @(*) case (phase)",
                f"    2'd0: gw_{o}_{k} = {sv_lit_signed(wvals[0], 8)};",
                f"    2'd1: gw_{o}_{k} = {sv_lit_signed(wvals[1], 8)};",
                f"    2'd2: gw_{o}_{k} = {sv_lit_signed(wvals[2], 8)};",
                f"    default: gw_{o}_{k} = {sv_lit_signed(wvals[3], 8)};",
                "  endcase",
                f"  wire signed [19:0] p_{o}_{k} = $signed(xn_flat[{k*12+11}:{k*12}]) * gw_{o}_{k};",
            ]
            terms.append(f"p_{o}_{k}")
        lines += [
            f"  wire signed [19:0] acc_{o} = {' + '.join(terms)};",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) out_2[{o*20+19}:{o*20}] <= 20'sd0;",
            f"    else        out_2[{o*20+19}:{o*20}] <= acc_{o};",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_copy_gate_8x32_tdm4.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_copy_gate_8x32_tdm4", "n_inst": 9, "alpha": 0.25, "tdm": 4})

    # 6. blk_bigram_emb_32_tdm4: 8 lanes/cyc x 4 cyc = 32 ch/tok!
    lines = [
        "`timescale 1ns/1ps",
        "module blk_bigram_emb_32_tdm4 (",
        "  input  wire clk,",
        "  input  wire rst_n,",
        "  input  wire [7:0] tok_cur,",
        "  input  wire [7:0] tok_prev,",
        "  input  wire [8*6-1:0] emb6_in_8,",
        "  input  wire [8*4-1:0] bi4_in_8,",
        "  input  wire [11:0] emb_scale,",
        "  input  wire [11:0] bi_scale,",
        "  output reg  [7:0] bi_addr,",
        "  output reg  [8*18-1:0] h0_out_8",
        ");",
        "  wire [7:0] bi_idx = ((tok_cur << 7) + (tok_cur << 1) + tok_cur + (tok_prev << 4) + tok_prev);",
        "  always @(posedge clk or negedge rst_n) begin",
        "    if (!rst_n) bi_addr <= 8'd0; else bi_addr <= bi_idx;",
        "  end",
    ]
    for i in range(8):
        lines += [
            f"  wire signed [5:0] e_{i} = emb6_in_8[{i*6+5}:{i*6}];",
            f"  wire signed [3:0] b_{i} = bi4_in_8[{i*4+3}:{i*4}];",
            f"  wire signed [18:0] es_{i} = e_{i} * $signed({{1'b0, emb_scale}});",
            f"  wire signed [16:0] bs_{i} = b_{i} * $signed({{1'b0, bi_scale}});",
            f"  wire signed [18:0] sm_{i} = es_{i} + $signed({{{{2{{bs_{i}[16]}}}}, bs_{i}}});",
            "  always @(posedge clk or negedge rst_n) begin",
            f"    if (!rst_n) h0_out_8[{i*18+17}:{i*18}] <= 18'sd0;",
            f"    else        h0_out_8[{i*18+17}:{i*18}] <= sm_{i}[18:1];",
            "  end",
        ]
    lines.append("endmodule")
    (out_dir / "blk_bigram_emb_32_tdm4.v").write_text("\n".join(lines) + "\n")
    specs.append({"name": "blk_bigram_emb_32_tdm4", "n_inst": 9, "alpha": 0.30, "tdm": 4})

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

    clk_period_ps = 1250.0  # 800 MHz Bit-Serial clock target!
    clk_period_s = 1.25e-9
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
    # HONEST 4-cycle per-byte energy (tdm = 4 clock cycles per token)!
    e_cyc_pj = (p_int + p_sw) * clk_period_s * 1e12
    e_tok_pj = e_cyc_pj * spec["tdm"]

    dt = time.perf_counter() - t0
    res = {
        "name": name, "n_instances_in_chip": spec["n_inst"], "tdm_factor": spec["tdm"],
        "n_cells": n_cells,
        "active_area_um2": round(active_area, 2), "die_area_um2": round(die_area, 2),
        "die_w_um": round(die_w, 3), "die_h_um": round(die_h, 3),
        "total_chip_die_mm2": round((die_area * spec["n_inst"]) / 1e6, 4),
        "wirelength_um": round(wl_um, 1), "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1), "leakage_uW": round(p_leak * 1e6, 3),
        "e_cyc_pj": round(e_cyc_pj, 3), "e_tok_pj": round(e_tok_pj, 3),
        "total_chip_e_tok_pj": round(e_tok_pj * spec["n_inst"], 2),
        "wall_s": round(dt, 1),
    }
    print(
        f"  [DONE {dt:5.1f}s] {name:26s} x{spec['n_inst']:3d} | cells={n_cells:5d} | "
        f"die={die_w:5.1f}x{die_h:5.1f}um (chip={res['total_chip_die_mm2']:.4f}mm2) | "
        f"ovf={ovf} | dly={delay_ps:5.0f}ps | E={res['total_chip_e_tok_pj']:7.1f} pJ/B (4cyc)",
        flush=True,
    )
    return res


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rtl_dir = ROOT / "nonmatmul_tdm4_rtl"
    specs = generate_tdm4_rtl(rtl_dir)
    print(f"Hardening {len(specs)} 4-CYCLE TDM non-matmul blocks on ASAP7 7 nm (5 workers)...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(harden_one, s, rtl_dir) for s in specs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["name"])
    out_json = ROOT / "asap7_hardened_nonmatmul_tdm4.json"
    out_json.write_text(json.dumps(results, indent=2))
    tot_mm2 = sum(r["total_chip_die_mm2"] for r in results)
    tot_pj = sum(r["total_chip_e_tok_pj"] for r in results)
    print(f"\nDONE! TDM-4 non-matmul blocks: {tot_mm2:.4f} mm^2 (vs 4.27 mm^2 opt / 13.25 mm^2 naive!), {tot_pj:.1f} pJ/B", flush=True)


if __name__ == "__main__":
    main()
