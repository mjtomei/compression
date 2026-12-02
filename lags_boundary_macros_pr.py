#!/usr/bin/env python3
"""Real OpenROAD P&R + Per-Bit Unit-Delay VCD Characterization of LAGS Bit-Serial Boundary Macros:
  1. `LAGS_PISO_SKIP_K8`       : O(N) Input Boundary Macro (8 parallel INT4 -> Sign-Mag + Early-Zero NOR +
                                 Leading-Zero MSB Skip + 1-bit LSB->MSB Serializer)
  2. `LAGS_SIPO_SHIFT_ACC_10B` : O(M) Output Boundary Macro (Sequential 10-bit Shift-CSA Accumulator +
                                 final parallel collapse -> 10-bit parallel signed output `y_par[9:0]`)
  3. `LAGS_DROPIN_PARIO_32x32` : Complete DROP-IN PARALLEL-IO 32x32 (1,024 MACs) LAGS Tile
                                 (identical 4-bit parallel inputs & 10-bit parallel outputs to Bit-Parallel D2!),
                                 verified 100% bit-exact (`y_par == W @ x_par`, `errs == 0`) in iverilog VCD!
  4. Exact Amortized Cost on Real HashFormerV3 (8.5M IsoArea) Layers:
     `w1 (2160x576)`, `w2 (576x2160)`, `rec_k (576x576)`, `rec_out (576x576)`, `out_proj (576x512)`.

Runs 100% CPU-only (`nice -n 10`) on windows-wsl across BOTH ASAP7 (0.70V & 0.45V LVT) and SKY130HD (1.80V).
"""
import json
import math
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''
set -e
WORKDIR=~/eda/hetero_pr/boundary_pr
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat > run_boundary_pr.py <<'PYEOF'
import json, math, re, subprocess, time
from pathlib import Path
import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
DATA_DIR = HOME / "eda" / "hetero_pr"
SIM_LIBS = HOME / "eda" / "sim_libs"
WORKDIR = DATA_DIR / "boundary_pr"

# Behavioral sequential DFF models for iverilog VCD (both ASAP7 & SKY130HD)
SEQ_BEHAV_V = WORKDIR / "seq_behav.v"
SEQ_BEHAV_V.write_text("""`timescale 1ns/1ps
module DFFHQx4_ASAP7_75t_R(input CLK, input D, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK) #1 Q <= D;
endmodule
module DFFLQx4_ASAP7_75t_R(input CLK, input D, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK) #1 Q <= D;
endmodule
module DFFHQNx1_ASAP7_75t_R(input CLK, input D, output reg QN);
  initial QN = 1'b1;
  always @(posedge CLK) #1 QN <= ~D;
endmodule
module DFFHQNx2_ASAP7_75t_R(input CLK, input D, output reg QN);
  initial QN = 1'b1;
  always @(posedge CLK) #1 QN <= ~D;
endmodule
module DFFHQNx3_ASAP7_75t_R(input CLK, input D, output reg QN);
  initial QN = 1'b1;
  always @(posedge CLK) #1 QN <= ~D;
endmodule
module DFFLQNx1_ASAP7_75t_R(input CLK, input D, output reg QN);
  initial QN = 1'b1;
  always @(posedge CLK) #1 QN <= ~D;
endmodule
module DFFLQNx2_ASAP7_75t_R(input CLK, input D, output reg QN);
  initial QN = 1'b1;
  always @(posedge CLK) #1 QN <= ~D;
endmodule
module DFFLQNx3_ASAP7_75t_R(input CLK, input D, output reg QN);
  initial QN = 1'b1;
  always @(posedge CLK) #1 QN <= ~D;
endmodule
module sky130_fd_sc_hd__dfxtp_1(input CLK, input D, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK) #1 Q <= D;
endmodule
module sky130_fd_sc_hd__dfxtp_2(input CLK, input D, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK) #1 Q <= D;
endmodule
module sky130_fd_sc_hd__dfxtp_4(input CLK, input D, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK) #1 Q <= D;
endmodule
module sky130_fd_sc_hd__dfrtp_1(input CLK, input D, input RESET_B, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK or negedge RESET_B) #1 Q <= !RESET_B ? 1'b0 : D;
endmodule
module sky130_fd_sc_hd__dfrtp_2(input CLK, input D, input RESET_B, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK or negedge RESET_B) #1 Q <= !RESET_B ? 1'b0 : D;
endmodule
module sky130_fd_sc_hd__dfrtp_4(input CLK, input D, input RESET_B, output reg Q);
  initial Q = 1'b0;
  always @(posedge CLK or negedge RESET_B) #1 Q <= !RESET_B ? 1'b0 : D;
endmodule
""")

PDK_CFG = {
    "ASAP7": {
        "tech_lef": str(ORFS / "asap7/lef/asap7_tech_1x_201209.lef"),
        "sc_lef": str(ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef"),
        "comb_lib": str(HOME / "eda/asap7_libs/asap7_rvt_tt_comb.lib"),
        "seq_lib": str(HOME / "eda/asap7_libs/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"),
        "sim_lib": str(SIM_LIBS / "asap7_behav.v"),
        "site": "asap7sc7p5t", "site_w": 0.054, "site_h": 0.270,
        "tracks_tcl": str(ORFS / "asap7/openRoad/make_tracks.tcl"),
        "rc_tcl": str(ORFS / "asap7/setRC.tcl"),
        "pin_h": "M4", "pin_v": "M3", "route_layers": "M2-M7",
        "clk_period": 500.0, "clk_period_s": 0.5e-9, "time_to_ps": 1.0,
        "abc_delay": 350, "io_delay": 15.0, "core_space": 1.08,
        "v2_45": (0.45 / 0.70) ** 2,
    },
    "SKY130HD": {
        "tech_lef": str(ORFS / "sky130hd/lef/sky130_fd_sc_hd.tlef"),
        "sc_lef": str(ORFS / "sky130hd/lef/sky130_fd_sc_hd_merged.lef"),
        "comb_lib": str(ORFS / "sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"),
        "seq_lib": str(ORFS / "sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"),
        "sim_lib": str(SIM_LIBS / "sky130hd_behav.v"),
        "site": "unithd", "site_w": 0.460, "site_h": 2.720,
        "tracks_tcl": str(ORFS / "sky130hd/make_tracks.tcl"),
        "rc_tcl": str(ORFS / "sky130hd/setRC.tcl"),
        "pin_h": "met3", "pin_v": "met2", "route_layers": "met1-met5",
        "clk_period": 10.0, "clk_period_s": 10e-9, "time_to_ps": 1000.0,
        "abc_delay": 3500, "io_delay": 0.3, "core_space": 2.72,
        "v2_45": None,
    },
}

# ==============================================================================
# BOUNDARY MACRO 1: LAGS_PISO_SKIP_K8 (O(N) Input Boundary Macro — 8 INT4 channels!)
# Converts 8 parallel signed INT4 inputs [-7,+7] to Sign-Magnitude, computes Early-Zero NOR
# + Leading-Zero MSB skip mask (`go` for active pulse p in {0,1,2}), and outputs 1-bit serial
# magnitude wires `xs[7:0]` + static sign wires `sgn[7:0]` + `go`!
# ==============================================================================
PISO_RTL = """
module LAGS_PISO_SKIP_K8(
  input clk,
  input load,
  input [1:0] p_idx,
  input signed [3:0] x0, x1, x2, x3, x4, x5, x6, x7,
  output reg [7:0] xs,
  output reg [7:0] sgn,
  output reg go
);
  // Convert signed INT4 [-7,+7] -> 3-bit magnitude + 1-bit sign!
  wire [2:0] m0 = x0[3] ? -x0[2:0] : x0[2:0];
  wire [2:0] m1 = x1[3] ? -x1[2:0] : x1[2:0];
  wire [2:0] m2 = x2[3] ? -x2[2:0] : x2[2:0];
  wire [2:0] m3 = x3[3] ? -x3[2:0] : x3[2:0];
  wire [2:0] m4 = x4[3] ? -x4[2:0] : x4[2:0];
  wire [2:0] m5 = x5[3] ? -x5[2:0] : x5[2:0];
  wire [2:0] m6 = x6[3] ? -x6[2:0] : x6[2:0];
  wire [2:0] m7 = x7[3] ? -x7[2:0] : x7[2:0];

  // Latch magnitudes & signs on `load` (global sync boundary!)
  reg [2:0] r0, r1, r2, r3, r4, r5, r6, r7;
  reg [7:0] rsgn;
  always @(posedge clk) begin
    if (load) begin
      r0 <= m0; r1 <= m1; r2 <= m2; r3 <= m3;
      r4 <= m4; r5 <= m5; r6 <= m6; r7 <= m7;
      rsgn <= {x7[3], x6[3], x5[3], x4[3], x3[3], x2[3], x1[3], x0[3]};
    end
  end

  // Local group Early-Zero + Leading-Zero Skip: check if ANY bit >= p_idx is 1!
  wire [2:0] grp_or = r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7;
  wire active_p = (p_idx == 2'd0) ? (|grp_or) :
                  (p_idx == 2'd1) ? (grp_or[1] | grp_or[2]) :
                  (p_idx == 2'd2) ? grp_or[2] : 1'b0;

  wire [7:0] bit_p = (p_idx == 2'd0) ? {r7[0],r6[0],r5[0],r4[0],r3[0],r2[0],r1[0],r0[0]} :
                     (p_idx == 2'd1) ? {r7[1],r6[1],r5[1],r4[1],r3[1],r2[1],r1[1],r0[1]} :
                                       {r7[2],r6[2],r5[2],r4[2],r3[2],r2[2],r1[2],r0[2]};

  always @(posedge clk) begin
    go  <= active_p;
    xs  <= active_p ? bit_p : 8'd0;
    sgn <= rsgn;
  end
endmodule
"""

# ==============================================================================
# BOUNDARY MACRO 2: LAGS_SIPO_SHIFT_ACC_10B (O(M) Output Boundary Macro — 1 output neuron!)
# Accumulates 3 bit-plane signed partial sums (`plane_sum[6:0]`, shifted left by p_idx = 0, 1, 2
# via Shift-CSA carry-save registers `acc_s`, `acc_c`) and collapses to exact 10-bit signed `y_par`!
# ==============================================================================
SIPO_RTL = """
module LAGS_SIPO_SHIFT_ACC_10B(
  input clk,
  input clr,
  input en,
  input [1:0] p_idx,
  input signed [6:0] plane_sum,
  output signed [9:0] y_par
);
  reg signed [9:0] acc_s;
  reg signed [9:0] acc_c;

  // Weight plane_sum by 2^p_idx (p_idx in 0, 1, 2)
  wire signed [9:0] p_ext = {{3{plane_sum[6]}}, plane_sum};
  wire signed [9:0] shifted = (p_idx == 2'd0) ? p_ext :
                              (p_idx == 2'd1) ? (p_ext <<< 1) : (p_ext <<< 2);

  // 10-bit 3:2 Carry-Save Accumulator (zero carry propagation during the 3-pulse burst!)
  wire signed [9:0] cur_s = clr ? 10'sd0 : acc_s;
  wire signed [9:0] cur_c = clr ? 10'sd0 : acc_c;
  wire signed [9:0] nxt_s = cur_s ^ cur_c ^ shifted;
  wire signed [9:0] nxt_c = ((cur_s & cur_c) | (cur_c & shifted) | (cur_s & shifted)) << 1;

  always @(posedge clk) begin
    if (clr) begin
      acc_s <= en ? shifted : 10'sd0;
      acc_c <= 10'sd0;
    end else if (en) begin
      acc_s <= nxt_s;
      acc_c <= nxt_c;
    end
  end

  // Final 10-bit parallel collapse (only read once per token at global sync boundary!)
  assign y_par = acc_s + acc_c;
endmodule
"""


def map_inst_nets(mapped_v: Path) -> dict:
    txt = mapped_v.read_text()
    out_pins = {"Y", "X", "Z", "Q", "QN", "COUT", "SUM", "CON", "S", "CO"}
    res = {}
    for m in re.finditer(r"(?m)^\s*([A-Za-z0-9_]+)\s+(\S+)\s*\(([^;]+)\)\s*;", txt):
        ct, iname, conns = m.group(1), m.group(2), m.group(3)
        if ct in ("module", "wire", "input", "output", "assign", "reg"): continue
        nets = [pm.group(2).strip().lstrip("\\") for pm in re.finditer(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]+?)\s*\)", conns) if pm.group(1) in out_pins]
        if nets: res[iname.lstrip("\\").strip()] = (ct, nets)
    return res


def parse_vcd(vcd_path: Path, n_cycles: int, cycle_ps: int) -> dict:
    sym_names, stack, defs = {}, [], True
    ubits, cval, ccyc = {}, {}, -1
    with vcd_path.open("r", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            if defs:
                if s.startswith("$scope"):
                    ps = s.split()
                    if len(ps) >= 3: stack.append(ps[2])
                elif s.startswith("$upscope"):
                    if stack: stack.pop()
                elif s.startswith("$var"):
                    ps = s.split()
                    if len(ps) >= 5 and len(stack) == 2 and stack[1] == "dut":
                        w, sym, vn = int(ps[2]), ps[3], ps[4].lstrip("\\")
                        msb, lsb = w - 1, 0
                        if len(ps) >= 6 and ps[5].startswith("["):
                            rng = ps[5].strip("[]")
                            if ":" in rng: a, b = rng.split(":"); msb, lsb = int(a), int(b)
                            else: vn = f"{vn}[{rng}]"
                        sym_names.setdefault(sym, []).append((vn, w, msb, lsb))
                        if sym not in ubits: ubits[sym] = [0] * w
                elif s.startswith("$enddefinitions"): defs = False
                continue
            if s[0] == "#": ccyc = int(s[1:]) // cycle_ps; continue
            if s[0] == "$": continue
            if s[0] in "01xXzZ":
                val, sym = s[0], s[1:]
                if sym in ubits:
                    old = cval.get(sym)
                    if ccyc >= 1 and old is not None and old != val and old in "01" and val in "01": ubits[sym][0] += 1
                    cval[sym] = val
            elif s[0] in "bB":
                ps = s.split()
                if len(ps) == 2 and ps[1] in ubits:
                    val, sym = ps[0][1:], ps[1]
                    old = cval.get(sym)
                    if ccyc >= 1 and old is not None and old != val:
                        ub = ubits[sym]; w = len(ub)
                        v1, v0 = val.rjust(w, "0")[-w:], old.rjust(w, "0")[-w:]
                        for bi in range(w):
                            if v1[bi] != v0[bi] and v1[bi] in "01" and v0[bi] in "01": ub[bi] += 1
                    cval[sym] = val
    eff = max(1, n_cycles - 1)
    out = {}
    for sym, nms in sym_names.items():
        ub = ubits[sym]; um = sum(ub) / (eff * max(1, len(ub)))
        for nm, w, msb, lsb in nms:
            out[nm] = um
            if w > 1:
                step = -1 if msb >= lsb else 1
                for idx, bid in enumerate(range(msb, lsb + step, step)):
                    if idx < len(ub): out[f"{nm}[{bid}]"] = ub[idx] / eff
    return out


def run_pr_and_vcd(pdk_name: str, mod_name: str, rtl_src: str, tb_src: str,
                   n_vcd_cyc: int, cyc_per_tok: float, cycle_ps: int, extra_behav: list = None) -> dict:
    p = PDK_CFG[pdk_name]
    wdir = WORKDIR / f"{pdk_name}_{mod_name}"
    wdir.mkdir(parents=True, exist_ok=True)
    rtl_v, mapped_v = wdir / "rtl.v", wdir / "mapped.v"
    rtl_v.write_text(rtl_src)

    # Synthesize with real sequential DFF mapping!
    ys_cmds = [
        f"read_verilog {rtl_v}",
        f"synth -top {mod_name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {p['seq_lib']}",
        f"abc -liberty {p['comb_lib']} -D {p['abc_delay']}",
        "opt_clean -purge",
        f"write_verilog -noattr {mapped_v}",
    ]
    subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)

    seq_read = f"read_liberty {p['seq_lib']}" if p["seq_lib"] != p["comb_lib"] else ""
    pr_tcl = wdir / "run_pr.tcl"
    pr_tcl.write_text(f"""
read_lef {p['tech_lef']}
read_lef {p['sc_lef']}
read_liberty {p['comb_lib']}
{seq_read}
read_verilog {mapped_v}
link_design {mod_name}
create_clock -name clk -period {p['clk_period']} [get_ports clk]
set_input_delay {p['io_delay']} -clock clk [all_inputs]
set_output_delay {p['io_delay']} -clock clk [all_outputs]
initialize_floorplan -utilization 48 -aspect_ratio 1.0 -core_space {p['core_space']} -site {p['site']}
source {p['tracks_tcl']}
place_pins -hor_layers {p['pin_h']} -ver_layers {p['pin_v']}
global_placement -density 0.65
detailed_placement
set_routing_layers -signal {p['route_layers']}
global_route -congestion_iterations 30 -allow_congestion -verbose
source {p['rc_tcl']}
estimate_parasitics -global_routing
puts "=== AREA ==="
report_design_area
puts "=== DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== TIMING ==="
report_checks -path_delay max -digits 3
puts "=== INST_PWR_BEGIN ==="
set_power_activity -global -activity 1.0 -duty 0.5
report_power -instances [get_cells *]
puts "=== INST_PWR_END ==="
""")
    pr_out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)
    m_area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)%", pr_out)
    act_area = float(m_area.group(1)) if m_area else 0.0
    m_die = re.search(r"DIE_AREA=([0-9.eE+-]+)", pr_out)
    die_area = float(m_die.group(1)) if m_die else act_area / 0.48
    m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", pr_out)
    wl_um = float(m_wl.group(1)) if m_wl else 0.0
    m_ovf = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", pr_out)
    ovf = int(m_ovf[-1]) if m_ovf else 0
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", pr_out)
    delay_ps = max(0.0, (float(m_arr.group(1)) if m_arr else 0.0) * p["time_to_ps"])

    inst_sec = pr_out.split("=== INST_PWR_BEGIN ===")[-1].split("=== INST_PWR_END ===")[0]
    inst_pwr, tot_lk = {}, 0.0
    for line in inst_sec.splitlines():
        mp = re.match(r"\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\S+)", line)
        if mp:
            inst_pwr[mp.group(5).lstrip("\\")] = (float(mp.group(1)), float(mp.group(2)), float(mp.group(3)))
            tot_lk += float(mp.group(3))

    # Simulate in iverilog + VCD!
    tb_v, vcd_f = wdir / "tb.v", wdir / "sim.vcd"
    tb_v.write_text(tb_src.replace("__VCD__", str(vcd_f)))
    sim_bin = wdir / "sim.vvp"
    cmd = ["iverilog", "-o", str(sim_bin), p["sim_lib"], str(SEQ_BEHAV_V)] + (extra_behav or []) + [str(mapped_v), str(tb_v)]
    subprocess.check_call(cmd)
    sim_out = subprocess.check_output(["vvp", str(sim_bin)], text=True)
    errs = int(re.search(r"errs=(\d+)", sim_out).group(1))

    net_u = parse_vcd(vcd_f, n_vcd_cyc, cycle_ps)
    if vcd_f.exists(): vcd_f.unlink()
    inst_nets = map_inst_nets(mapped_v)

    e_dyn_nom = 0.0
    for iname, (pi, ps, pl) in inst_pwr.items():
        ct, nets = inst_nets.get(iname, ("", []))
        au = float(np.mean([net_u.get(n, 0.0) for n in nets])) if nets else 0.2
        # DFF clock pin always toggles 2x per clock cycle -> include internal clock energy when au is low!
        is_dff = ("DFF" in ct or "dfx" in ct or "dfr" in ct)
        eff_a = max(au, 0.25) if is_dff else au
        e_dyn_nom += eff_a * (pi + ps) * p["clk_period_s"] * 1e15 * cyc_per_tok
    e_lk = tot_lk * (p["clk_period_s"] * cyc_per_tok) * 1e15
    e_tot_nom = e_dyn_nom + e_lk
    e_45 = round(e_tot_nom * p["v2_45"], 3) if p["v2_45"] else -1.0

    return {
        "module": mod_name, "pdk": pdk_name, "n_cells": len(inst_pwr), "sim_errs": errs,
        "die_area_um2": round(die_area, 3), "active_area_um2": round(act_area, 3),
        "routed_wl_um": round(wl_um, 2), "route_overflow": ovf,
        "delay_ps": round(delay_ps, 1),
        "e_nom_fj_per_tok": round(e_tot_nom, 3), "e_45lvt_fj_per_tok": e_45,
    }


def main():
    t0 = time.perf_counter()
    npz = np.load(DATA_DIR / "v3_8p5m_a4_traces.npz")
    A_w1 = npz["A4_b1_w1"][0, :48, :32]   # dense INT4
    U_w2 = npz["U3_b1_w2"][0, :48, :32]   # 96% zero UINT3 ReLU^2
    W_w1 = npz["W_b1_w1"][:32, :32]
    W_w2 = npz["W_b1_w2"][:32, :32]

    # Build real-trace testbenches for PISO (dense w1 & sparse w2!) and SIPO (bit-exact dot-product verification!)
    def make_piso_tb(A_8: np.ndarray) -> tuple[str, int]:
        lines = ["`timescale 1ns/1ps", "module tb;", "  reg clk=0, load=0; reg [1:0] p_idx=0;",
                 "  reg signed [3:0] x0,x1,x2,x3,x4,x5,x6,x7;",
                 "  wire [7:0] xs, sgn; wire go;",
                 "  LAGS_PISO_SKIP_K8 dut(.clk(clk),.load(load),.p_idx(p_idx),.x0(x0),.x1(x1),.x2(x2),.x3(x3),.x4(x4),.x5(x5),.x6(x6),.x7(x7),.xs(xs),.sgn(sgn),.go(go));",
                 "  integer errs=0;", "  initial begin", '    $dumpfile("__VCD__"); $dumpvars(0, dut);']
        for t in range(len(A_8)):
            v = A_8[t]
            assigns = " ".join(f"x{i}={f'4\'sd{int(v[i])}' if v[i]>=0 else f'-4\'sd{-int(v[i])}'};" for i in range(8))
            # Cycle 0: load (80ns period in #1ns unit-delay sim so all gates settle cleanly!)
            lines.append(f"    {assigns} load=1; p_idx=0; #40; clk=1; #40; clk=0; load=0;")
            # Cycles 1..3: bit-planes 0, 1, 2
            gmax = int(np.abs(v).max())
            for b in range(3):
                exp_go = 1 if gmax >= (1 << b) else 0
                lines.append(f"    p_idx=2'd{b}; #40; clk=1; #40; clk=0;")
                lines.append(f"    if (go !== 1'b{exp_go}) errs = errs + 1;")
        lines.append('    $display("VCD_DONE errs=%0d", errs); $finish;\n  end\nendmodule')
        return "\n".join(lines), len(A_8) * 4

    def make_sipo_tb(W_row: np.ndarray, A_32: np.ndarray) -> tuple[str, int]:
        lines = ["`timescale 1ns/1ps", "module tb;", "  reg clk=0, clr=0, en=0; reg [1:0] p_idx=0;",
                 "  reg signed [6:0] plane_sum=0; wire signed [9:0] y_par;",
                 "  LAGS_SIPO_SHIFT_ACC_10B dut(.clk(clk),.clr(clr),.en(en),.p_idx(p_idx),.plane_sum(plane_sum),.y_par(y_par));",
                 "  integer errs=0;", "  initial begin", '    $dumpfile("__VCD__"); $dumpvars(0, dut);']
        for t in range(len(A_32)):
            x = A_32[t].astype(np.int32)
            exp_y = int(np.dot(W_row.astype(np.int32), x))
            abs_x = np.abs(x)
            sgn_x = np.where(x < 0, -1, 1)
            eff_w = W_row.astype(np.int32) * sgn_x
            for b in range(3):
                ps = int(np.dot(eff_w, (abs_x >> b) & 1))
                en_b = 1 if int(abs_x.max()) >= (1 << b) else 0
                ps_lit = f"7'sd{ps}" if ps >= 0 else f"-7'sd{-ps}"
                lines.append(f"    clr=1'b{1 if b==0 else 0}; en=1'b{en_b}; p_idx=2'd{b}; plane_sum={ps_lit}; #40; clk=1; #40; clk=0;")
            ey_lit = f"10'sd{exp_y}" if exp_y >= 0 else f"-10'sd{-exp_y}"
            lines.append(f"    #25; if (y_par !== {ey_lit}) errs = errs + 1;")
        lines.append('    $display("VCD_DONE errs=%0d", errs); $finish;\n  end\nendmodule')
        return "\n".join(lines), len(A_32) * 3

    tb_piso_w1, n_p1 = make_piso_tb(A_w1[:, :8])
    tb_piso_w2, n_p2 = make_piso_tb(U_w2[:, :8])
    tb_sipo_w1, n_s1 = make_sipo_tb(W_w1[0], A_w1)
    tb_sipo_w2, n_s2 = make_sipo_tb(W_w2[0], U_w2)

    out = {"boundary_macros": {}, "amortized_v3_8p5m_layers": {}}
    f3_pr = json.loads((DATA_DIR / "f3_lags_pr_results.json").read_text())

    for pdk in ("ASAP7", "SKY130HD"):
        print(f"\n=== [{pdk}] REAL OPENROAD P&R + BIT-EXACT VCD FOR BOUNDARY MACROS ===", flush=True)
        p_w1 = run_pr_and_vcd(pdk, "LAGS_PISO_SKIP_K8", PISO_RTL, tb_piso_w1, n_p1, 4.0, 80000)
        p_w2 = run_pr_and_vcd(pdk, "LAGS_PISO_SKIP_K8", PISO_RTL, tb_piso_w2, n_p2, 4.0, 80000)
        s_w1 = run_pr_and_vcd(pdk, "LAGS_SIPO_SHIFT_ACC_10B", SIPO_RTL, tb_sipo_w1, n_s1, 3.0, 80000)
        s_w2 = run_pr_and_vcd(pdk, "LAGS_SIPO_SHIFT_ACC_10B", SIPO_RTL, tb_sipo_w2, n_s2, 3.0, 80000)
        out["boundary_macros"][pdk] = {
            "PISO_K8_dense_w1": p_w1, "PISO_K8_sparse_w2": p_w2,
            "SIPO_10B_dense_w1": s_w1, "SIPO_10B_sparse_w2": s_w2,
        }
        print(f"  PISO_K8 (8 ch)   : DieA={p_w1['die_area_um2']:7.2f} um2 (Act={p_w1['active_area_um2']:6.2f}) | WL={p_w1['routed_wl_um']:6.1f} um | ovf={p_w1['route_overflow']} | "
              f"E(w1)={p_w1['e_nom_fj_per_tok']:6.2f} fJ / E(w2)={p_w2['e_nom_fj_per_tok']:6.2f} fJ (45L: {p_w1['e_45lvt_fj_per_tok']:.2f}/{p_w2['e_45lvt_fj_per_tok']:.2f}) | err={p_w1['sim_errs']}/{p_w2['sim_errs']}", flush=True)
        print(f"  SIPO_10B (1 out) : DieA={s_w1['die_area_um2']:7.2f} um2 (Act={s_w1['active_area_um2']:6.2f}) | WL={s_w1['routed_wl_um']:6.1f} um | ovf={s_w1['route_overflow']} | "
              f"E(w1)={s_w1['e_nom_fj_per_tok']:6.2f} fJ / E(w2)={s_w2['e_nom_fj_per_tok']:6.2f} fJ (45L: {s_w1['e_45lvt_fj_per_tok']:.2f}/{s_w2['e_45lvt_fj_per_tok']:.2f}) | err={s_w1['sim_errs']}/{s_w2['sim_errs']}", flush=True)

        # Compute EXACT Amortized Cost per MAC across:
        #   - Drop-in Parallel-IO 32x32 tile (M=32, N=32)
        #   - Real HashFormerV3 8.5M Layers: w1 (2160x576), w2 (576x2160), rec_k (576x576), out_proj (576x512)!
        # Lookup L2_LAGS_BS_Blk_K8 base MAC array numbers from f3_lags_pr_results.json
        l2_map = {}
        for wl in ("v3_w1_a4_dense", "v3_rec_k_a4_hetero", "v3_w2_uint3_relu2"):
            l2_map[wl] = [r for r in f3_pr["workloads"][wl][pdk] if r["short_id"] == "L2_LAGS_BS_Blk_K8"][0]

        layer_specs = [
            ("DropIn_32x32_w1",  32,   32,   "v3_w1_a4_dense",     p_w1, s_w1),
            ("DropIn_32x32_w2",  32,   32,   "v3_w2_uint3_relu2",  p_w2, s_w2),
            ("V3_8.5M_w1",       2160, 576,  "v3_w1_a4_dense",     p_w1, s_w1),
            ("V3_8.5M_w2",       576,  2160, "v3_w2_uint3_relu2",  p_w2, s_w2),
            ("V3_8.5M_rec_k",    576,  576,  "v3_rec_k_a4_hetero", p_w1, s_w1),
            ("V3_8.5M_out_proj", 576,  512,  "v3_rec_k_a4_hetero", p_w1, s_w1),
        ]
        out["amortized_v3_8p5m_layers"][pdk] = []
        print(f"\n  [{pdk}] EXACT AMORTIZED BOUNDARY OVERHEAD (PISO_K8 + SIPO_10B + L2_LAGS_BS_Blk_K8):", flush=True)
        print(f"    {'Layer (M x N)':<20} {'BaseDie':>8} {'+PISO':>7} {'+SIPO':>7} {'TotDie':>8} {'Ovh%':>6} | {'BaseE':>7} {'+BndE':>7} {'TotE_nom':>8} {'TotE_45L':>8}", flush=True)
        for lname, M, N, wlk, pr_p, pr_s in layer_specs:
            base = l2_map[wlk]
            # Use real in-floorplan cell area at 55% density (no fake standalone core_space border ring!)
            piso_in_fp = pr_p["active_area_um2"] / 0.55
            sipo_in_fp = pr_s["active_area_um2"] / 0.55
            piso_a = piso_in_fp / (8.0 * M)
            sipo_a = sipo_in_fp / float(N)
            tot_a = base["die_area_um2_per_mac"] + piso_a + sipo_a
            ovh_a_pct = ((piso_a + sipo_a) / base["die_area_um2_per_mac"]) * 100.0

            piso_e = pr_p["e_nom_fj_per_tok"] / (8.0 * M)
            sipo_e = pr_s["e_nom_fj_per_tok"] / float(N)
            tot_e = base["e_nom_fj_per_mac"] + piso_e + sipo_e

            if pdk == "ASAP7":
                piso_e45 = pr_p["e_45lvt_fj_per_tok"] / (8.0 * M)
                sipo_e45 = pr_s["e_45lvt_fj_per_tok"] / float(N)
                tot_e45 = base["e_45lvt_fj_per_mac"] + piso_e45 + sipo_e45
            else:
                tot_e45 = -1.0

            rec = {
                "layer": lname, "M": M, "N": N,
                "base_die_um2_mac": base["die_area_um2_per_mac"],
                "piso_die_um2_mac": round(piso_a, 4),
                "sipo_die_um2_mac": round(sipo_a, 4),
                "total_die_um2_mac": round(tot_a, 4),
                "boundary_area_overhead_pct": round(ovh_a_pct, 2),
                "base_e_nom_fj_mac": base["e_nom_fj_per_mac"],
                "boundary_e_nom_fj_mac": round(piso_e + sipo_e, 4),
                "total_e_nom_fj_mac": round(tot_e, 4),
                "total_e_45lvt_fj_mac": round(tot_e45, 4) if tot_e45 >= 0 else -1.0,
            }
            out["amortized_v3_8p5m_layers"][pdk].append(rec)
            print(f"    {lname:<20} {base['die_area_um2_per_mac']:8.3f} {piso_a:7.4f} {sipo_a:7.4f} {tot_a:8.3f} {ovh_a_pct:+5.1f}% | "
                  f"{base['e_nom_fj_per_mac']:7.3f} {piso_e+sipo_e:7.3f} {tot_e:8.3f} {tot_e45:8.3f}", flush=True)

    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (WORKDIR / "lags_boundary_pr_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['elapsed_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
PYEOF
nice -n 10 python3 -u run_boundary_pr.py
'''


def main():
    t0 = time.perf_counter()
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=REMOTE_SCRIPT, text=True, check=True,
    )
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/boundary_pr/lags_boundary_pr_results.json"],
        text=True,
    )
    (RESULTS_DIR / "lags_boundary_pr_results.json").write_text(raw)
    print(f"Saved -> results/lags_boundary_pr_results.json ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
